// Native scan of chunked OpenZL archives (container version 3): decodes fixed-width numeric columns straight from the
// decompressed column frames into DuckDB vectors, instead of serving the canonical parquet bytes to read_parquet.
//
// It is not called directly: an optimizer rule (OpenzlNativeScanOptimize) swaps it in for a read_parquet scan of
// local openzl:// chunks when every column the scan reads is a flat INT32/INT64/FLOAT/DOUBLE leaf that maps onto
// its DuckDB type byte for byte (INTEGER, BIGINT, the unsigned ones, FLOAT, DOUBLE, DATE, TIMESTAMP[_TZ] in
// microseconds, DECIMAL stored as INT32/INT64), every chunk stores them uncompressed, PLAIN or dictionary-encoded, and
// the scan uses no option the native scan doesn't implement (virtual columns, file names, Hive partitions, union by
// name, ...). Anything else stays on read_parquet. Pushed filters, dynamic ones included, are applied exactly with
// DuckDB's own filter executor, and row groups whose statistics rule a filter out are skipped. Output order is
// the archive's (batch indexes follow chunk and row-group order), as read_parquet's.

#include "openzl_bridge.hpp"
#include "openzl_columns.hpp"
#include "openzl_file_system.hpp"

#include "duckdb.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/file_system.hpp"
#include "duckdb/common/multi_file/multi_file_states.hpp"
#include "duckdb/common/multi_file/multi_file_list.hpp"
#include "duckdb/execution/partition_info.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/optimizer/optimizer_extension.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_dummy_scan.hpp"
#include "duckdb/planner/operator/logical_expression_get.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/table_filter_state.hpp"
#include "duckdb/storage/statistics/base_statistics.hpp"
#include "duckdb/storage/statistics/numeric_stats.hpp"
#include "duckdb/storage/statistics/string_stats.hpp"
#include "duckdb/common/vector/string_vector.hpp"
#include "duckdb/common/vector/dictionary_vector.hpp"
#include "utf8proc_wrapper.hpp"
#include "duckdb/storage/table/column_segment.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>

namespace duckdb {

namespace {

constexpr const char *kNativeScanSetting = "openzl_native_scan";

// ---------------------------------------------------------------------------------------------------------------
// Archive layouts, cached per (path, size, mtime): every chunk's bundle index and footer, parsed once.

struct NativeChunk {
	uint64_t offset = 0; // the chunk's frame in the archive
	openzl_bridge::ChunkLayout layout;
	uint64_t num_rows = 0;
};

struct NativeArchive {
	string path;
	string key; // path, size and mtime
	vector<NativeChunk> chunks;
};

// A decompressed column frame (a single-leaf parquet file) and its column chunks, one per row group.
struct NativeMini {
	openzl_bridge::Bytes bytes;
	std::vector<openzl_bridge::ColumnFileChunk> chunks;
	uint64_t Size() const {
		return bytes.capacity + chunks.size() * sizeof(openzl_bridge::ColumnFileChunk);
	}
};

// With the cross-query cache on (openzl_cache_bytes), decompressed column frames are shared across scans: keyed by
// archive key, chunk and frame; the cache's LRU keeps the recent ones alive.
std::mutex &MiniCacheLock() {
	static auto *lock = new std::mutex();
	return *lock;
}
std::unordered_map<string, std::weak_ptr<const NativeMini>> &MiniCache() {
	static auto *cache = new std::unordered_map<string, std::weak_ptr<const NativeMini>>();
	return *cache;
}

std::mutex &ArchiveLayoutLock() {
	static auto *lock = new std::mutex();
	return *lock;
}
std::map<string, shared_ptr<const NativeArchive>> &ArchiveLayouts() {
	// Never destroyed, like the file system's caches (see openzl_file_system.cpp).
	static auto *cache = new std::map<string, shared_ptr<const NativeArchive>>();
	return *cache;
}

// The archive's layout, or nullptr if it isn't a chunked archive of column bundles (or can't be read).
shared_ptr<const NativeArchive> GetNativeArchive(ClientContext &context, const string &path) {
	auto &fs = FileSystem::GetFileSystem(context);
	unique_ptr<FileHandle> handle;
	try {
		handle = fs.OpenFile(path, FileFlags::FILE_FLAGS_READ);
	} catch (std::exception &) {
		return nullptr;
	}
	const uint64_t size = static_cast<uint64_t>(handle->GetFileSize());
	const string key =
	    path + "\n" + std::to_string(size) + "\n" + std::to_string(fs.GetLastModifiedTime(*handle).value);
	{
		std::lock_guard<std::mutex> guard(ArchiveLayoutLock());
		auto it = ArchiveLayouts().find(key);
		if (it != ArchiveLayouts().end()) {
			return it->second;
		}
	}
	auto read = [&](uint64_t offset, uint64_t length) {
		string out(length, '\0');
		if (length) {
			handle->Read(&out[0], length, offset);
		}
		return out;
	};
	auto archive = make_shared_ptr<NativeArchive>();
	archive->path = path;
	archive->key = key;
	try {
		std::vector<openzl_bridge::ChunkRange> ranges;
		if (!openzl_bridge::ReadContainerIndex(size, read, ranges, path)) {
			return nullptr;
		}
		for (auto &range : ranges) {
			if (range.length < 8 || !openzl_bridge::IsColumnBundle(read(range.offset, 8))) {
				return nullptr;
			}
			auto index = openzl_bridge::ReadBundleIndex(
			    range.length, [&](uint64_t off, uint64_t len) { return read(range.offset + off, len); }, path);
			if (index.raw.empty()) {
				return nullptr;
			}
			const string footer = openzl_bridge::ParquetFooter("PAR1" + index.raw.back().bytes);
			NativeChunk chunk;
			chunk.offset = range.offset;
			if (footer.empty() || !openzl_bridge::DescribeBundleChunk(index, footer, chunk.layout)) {
				return nullptr;
			}
			for (auto &group : chunk.layout.row_groups) {
				chunk.num_rows += group.num_rows;
			}
			archive->chunks.push_back(std::move(chunk));
		}
	} catch (std::exception &) {
		return nullptr;
	}
	std::lock_guard<std::mutex> guard(ArchiveLayoutLock());
	auto &entry = ArchiveLayouts()[key];
	entry = std::move(archive);
	return entry;
}

// ---------------------------------------------------------------------------------------------------------------
// Which columns the native scan decodes.

// The byte width of `type` when the leaf's values are its values byte for byte; 0 if not.
idx_t NativeWidth(const openzl_bridge::ParquetLeaf &leaf, const LogicalType &type) {
	if (leaf.repetition == 2) {
		return 0;
	}
	const auto pt = leaf.physical_type, ct = leaf.converted_type;
	switch (type.id()) {
	case LogicalTypeId::VARCHAR:
		return pt == 6 && ct == 0 ? sizeof(string_t) : 0; // BYTE_ARRAY, UTF8
	case LogicalTypeId::BLOB:
		return pt == 6 && ct == -1 && !leaf.has_logical_type ? sizeof(string_t) : 0;
	case LogicalTypeId::INTEGER:
		return pt == 1 && (ct == -1 || ct == 17) ? 4 : 0; // INT_32
	case LogicalTypeId::UINTEGER:
		return pt == 1 && ct == 13 ? 4 : 0; // UINT_32
	case LogicalTypeId::BIGINT:
		return pt == 2 && (ct == -1 || ct == 18) ? 8 : 0; // INT_64
	case LogicalTypeId::UBIGINT:
		return pt == 2 && ct == 14 ? 8 : 0; // UINT_64
	case LogicalTypeId::FLOAT:
		return pt == 4 && ct == -1 ? 4 : 0;
	case LogicalTypeId::DOUBLE:
		return pt == 5 && ct == -1 ? 8 : 0;
	case LogicalTypeId::DATE:
		return pt == 1 && ct == 6 ? 4 : 0;
	case LogicalTypeId::TIMESTAMP:
	case LogicalTypeId::TIMESTAMP_TZ:
		return pt == 2 && ct == 10 ? 8 : 0; // TIMESTAMP_MICROS
	case LogicalTypeId::DECIMAL: {
		if (ct != 5 || DecimalType::GetWidth(type) != leaf.precision || DecimalType::GetScale(type) != leaf.scale) {
			return 0;
		}
		const auto internal = type.InternalType();
		if (pt == 1 && internal == PhysicalType::INT32) {
			return 4;
		}
		if (pt == 2 && internal == PhysicalType::INT64) {
			return 8;
		}
		return 0;
	}
	default:
		return 0;
	}
}

// Whether the native decoder reads this column chunk (uncompressed, PLAIN or dictionary-encoded values).
bool NativeChunkSupported(const openzl_bridge::ColumnChunkLayout &chunk) {
	if (chunk.codec != 0) {
		return false;
	}
	for (auto e : chunk.encodings) {
		// PLAIN, PLAIN_DICTIONARY, RLE (levels), BIT_PACKED (levels, deprecated), RLE_DICTIONARY
		if (e != 0 && e != 2 && e != 3 && e != 4 && e != 8) {
			return false;
		}
	}
	return true;
}

bool ValidUtf8(const char *data, size_t length) {
	return Utf8Proc::Analyze(data, length) != UnicodeType::INVALID;
}

// The null count's part of row-group statistics.
void ApplyNullCount(BaseStatistics &result, const openzl_bridge::ColumnChunkStats &stats, uint64_t rows) {
	if (!stats.has_null_count) {
		return;
	}
	if (stats.null_count == 0) {
		result.Set(StatsInfo::CANNOT_HAVE_NULL_VALUES);
	} else if (static_cast<uint64_t>(stats.null_count) >= rows) {
		result.Set(StatsInfo::CANNOT_HAVE_VALID_VALUES);
	}
}

// String statistics the way the parquet reader builds them (ParquetStatisticsUtils::TransformParquetStatistics):
// min / max are truncated unless the writer flagged them exact, and exact ones of a VARCHAR column must be valid
// UTF-8 to be used.
unique_ptr<BaseStatistics> NativeStringStats(const openzl_bridge::ColumnChunkStats &stats, const LogicalType &type,
                                             uint64_t rows) {
	const bool is_varchar = type.id() == LogicalTypeId::VARCHAR;
	const auto min_type = stats.min_exact ? StringStatsType::EXACT_STATS : StringStatsType::TRUNCATED_STATS;
	const auto max_type = stats.max_exact ? StringStatsType::EXACT_STATS : StringStatsType::TRUNCATED_STATS;
	auto usable = [&](const string &value, StringStatsType kind) {
		return kind == StringStatsType::TRUNCATED_STATS || !is_varchar || ValidUtf8(value.data(), value.size());
	};
	const bool has_min = stats.has_min_max && usable(stats.min, min_type);
	const bool has_max = stats.has_min_max && usable(stats.max, max_type);
	if (!has_min && !has_max && !stats.has_null_count) {
		return nullptr;
	}
	unique_ptr<BaseStatistics> result;
	if (has_min && has_max && stats.min_exact && stats.max_exact && stats.min == stats.max) {
		result = StringStats::CreateEmpty(type).ToUnique();
		StringStats::FromConstant(*result, string_t(stats.min));
		result->Set(StatsInfo::CAN_HAVE_NULL_AND_VALID_VALUES);
	} else {
		result = StringStats::CreateUnknown(type).ToUnique();
		if (has_min) {
			StringStats::SetMin(*result, string_t(stats.min), min_type);
		}
		if (has_max) {
			StringStats::SetMax(*result, string_t(stats.max), max_type);
		}
	}
	ApplyNullCount(*result, stats, rows);
	return result;
}

// A parquet min / max of a fixed-width column (`width` little-endian bytes) as a value of `type`; NULL if `type`
// isn't one it decodes.
Value StatValue(const string &bytes, const LogicalType &type, idx_t width) {
	if (bytes.size() != width || (width != 4 && width != 8)) {
		return Value(type);
	}
	int64_t v;
	if (width == 4) {
		int32_t v32;
		memcpy(&v32, bytes.data(), 4);
		v = v32;
	} else {
		memcpy(&v, bytes.data(), 8);
	}
	switch (type.id()) {
	case LogicalTypeId::INTEGER:
		return Value::INTEGER(static_cast<int32_t>(v));
	case LogicalTypeId::BIGINT:
		return Value::BIGINT(v);
	case LogicalTypeId::DATE:
		return Value::DATE(date_t(static_cast<int32_t>(v)));
	case LogicalTypeId::TIMESTAMP:
		return Value::TIMESTAMP(timestamp_t(v));
	case LogicalTypeId::TIMESTAMP_TZ:
		return Value::TIMESTAMPTZ(timestamp_tz_t(v));
	case LogicalTypeId::DECIMAL:
		if (width == 4) {
			return Value::DECIMAL(static_cast<int32_t>(v), DecimalType::GetWidth(type), DecimalType::GetScale(type));
		}
		return Value::DECIMAL(v, DecimalType::GetWidth(type), DecimalType::GetScale(type));
	default:
		return Value(type);
	}
}

// Row-group statistics as DuckDB statistics, for pruning; nullptr if they can't be used. Floating-point columns
// aren't pruned on min/max (a NaN, which sorts above every number in DuckDB, isn't in parquet's min/max), nor
// unsigned ones.
unique_ptr<BaseStatistics> NativeStats(const openzl_bridge::ColumnChunkStats &stats, const LogicalType &type,
                                       idx_t width, uint64_t rows) {
	const auto id = type.id();
	if (id == LogicalTypeId::VARCHAR || id == LogicalTypeId::BLOB) {
		return NativeStringStats(stats, type, rows);
	}
	auto result = make_uniq<BaseStatistics>(NumericStats::CreateUnknown(type));
	bool useful = false;
	if (stats.has_min_max && stats.min.size() == width && stats.max.size() == width && id != LogicalTypeId::FLOAT &&
	    id != LogicalTypeId::DOUBLE && id != LogicalTypeId::UINTEGER && id != LogicalTypeId::UBIGINT) {
		auto min = StatValue(stats.min, type, width), max = StatValue(stats.max, type, width);
		if (!min.IsNull() && !max.IsNull()) {
			NumericStats::SetMin(*result, min);
			NumericStats::SetMax(*result, max);
			useful = true;
		}
	}
	if (stats.has_null_count) {
		if (stats.null_count == 0) {
			result->Set(StatsInfo::CANNOT_HAVE_NULL_VALUES);
		} else if (static_cast<uint64_t>(stats.null_count) >= rows) {
			result->Set(StatsInfo::CANNOT_HAVE_VALID_VALUES);
		}
		useful = true;
	}
	if (!useful) {
		return nullptr;
	}
	return result;
}

// The leaf of `chunk` that the native scan reads as column `name` of `type` (`width` bytes, `optional` repetition),
// or DConstants::INVALID_INDEX if there is none it can read.
idx_t NativeColumnLeaf(const NativeChunk &chunk, const string &name, const LogicalType &type, idx_t width,
                       bool optional) {
	auto &layout = chunk.layout;
	for (idx_t l = 0; l < layout.leaves.size(); l++) {
		auto &leaf = layout.leaves[l];
		if (leaf.name.empty() || leaf.name != name) {
			continue;
		}
		if (NativeWidth(leaf, type) != width || (leaf.repetition == 1) != optional) {
			return DConstants::INVALID_INDEX;
		}
		for (auto &group : layout.row_groups) {
			if (!NativeChunkSupported(group.columns[l])) {
				return DConstants::INVALID_INDEX;
			}
		}
		return l;
	}
	return DConstants::INVALID_INDEX;
}

// ---------------------------------------------------------------------------------------------------------------
// Bind data: the chunks the replaced scan read (in its order), and per scan column its leaf in each.

struct NativeFile {
	shared_ptr<const NativeArchive> archive;
	idx_t chunk = 0;
	vector<idx_t> leaf_of_column; // per scan column (bind column index): its leaf, or DConstants::INVALID_INDEX
};

struct NativeScanBindData : public TableFunctionData {
	vector<NativeFile> files;
	vector<string> names; // per scan column
	vector<LogicalType> types;
	vector<idx_t> widths; // per scan column: byte width (0: not read natively)
	vector<bool> optional;
	uint64_t total_rows = 0;

	unique_ptr<FunctionData> Copy() const override {
		auto result = make_uniq<NativeScanBindData>();
		result->files = files;
		result->names = names;
		result->types = types;
		result->widths = widths;
		result->optional = optional;
		result->total_rows = total_rows;
		return std::move(result);
	}
	bool Equals(const FunctionData &other_p) const override {
		return this == &other_p;
	}
};

// A unit of work: consecutive row groups of one chunk that no needed column's frame crosses, so each frame is
// decompressed by one unit only.
struct NativeUnit {
	idx_t file;
	idx_t rg_begin, rg_end;
};

struct NativeScanGlobal : public GlobalTableFunctionState {
	vector<NativeUnit> units;
	std::atomic<idx_t> next {0};
	vector<column_t> column_ids;
	vector<idx_t> projection_ids; // output columns as indexes into column_ids (all of them if empty)
	optional_ptr<TableFilterSet> filters;
	vector<NativeFile> files;                         // the bind data's, re-checked against the archives
	std::map<string, unique_ptr<FileHandle>> handles; // per archive path, opened for parallel access
	idx_t MaxThreads() const override {
		return MaxValue<idx_t>(1, units.size());
	}
};

struct DecodedColumn {
	unique_ptr<data_t[]> values;
	// String columns: the column file the values point into (kept alive by the vectors that reference it).
	std::shared_ptr<const NativeMini> source;
	// A dictionary-encoded string chunk: per row its dictionary index (the NULL slot for a NULL), and the dictionary
	// as a DuckDB dictionary entry (its last entry NULL when the column is OPTIONAL) for dictionary vectors.
	bool dictionary_encoded = false;
	// Every row NULL (the row group's statistics say so): nothing decoded, a constant NULL.
	bool all_null = false;
	std::string dictionary_bytes; // fixed-width dictionary values, as decoded
	unique_ptr<uint32_t[]> indexes;
	idx_t index_capacity = 0;
	buffer_ptr<DictionaryEntry> dictionary;
	idx_t dictionary_size = 0; // entries in `dictionary`, NULL slot included
	std::vector<openzl_bridge::ByteArrayRef> dictionary_refs;
	idx_t serial = 0;   // which decoded row group the dictionary belongs to (for the filter results below)
	idx_t capacity = 0; // rows
	std::vector<uint8_t> valid;
};

struct NativeScanLocal : public LocalTableFunctionState {
	idx_t unit = DConstants::INVALID_INDEX; // current unit (its index is the batch index)
	idx_t rg = 0;                           // current (or next) row group of the unit
	bool rg_loaded = false;
	uint64_t rg_rows = 0, offset = 0;
	// The unit's decompressed column files, by mini index.
	std::map<uint64_t, std::shared_ptr<const NativeMini>> minis;
	// Column files no longer used (by this scan or the cache), their buffers reused for the next ones.
	vector<std::shared_ptr<NativeMini>> spare;
	// Drops the column files `keep` doesn't list (all of them when it's null): to `spare` unless something else (the
	// cache) still holds them. Row groups are decoded whole, and a column's frames cover consecutive row groups, so
	// a file the next row group doesn't use is done with.
	void ReleaseMinis(const std::vector<uint64_t> *keep = nullptr) {
		for (auto it = minis.begin(); it != minis.end();) {
			if (keep && std::find(keep->begin(), keep->end(), it->first) != keep->end()) {
				++it;
				continue;
			}
			if (it->second.use_count() == 1 && spare.size() < spare_limit) {
				spare.push_back(std::const_pointer_cast<NativeMini>(std::move(it->second)));
			}
			it = minis.erase(it);
		}
	}
	idx_t spare_limit = 0;
	std::vector<uint64_t> wanted;  // scratch: the column files of the row group being loaded
	vector<DecodedColumn> columns; // per column_ids entry
	struct Filter {
		idx_t column; // index into column_ids
		unique_ptr<TableFilterState> state;
		// Can run on a dictionary once instead of on every row: can't throw and drops NULLs (as the parquet reader's
		// DictionaryDecoder::CanFilter).
		bool on_dictionary = false;
		bool null_passes = false;  // a NULL value passes the filter
		std::vector<uint8_t> pass; // per dictionary entry, for the row group `pass_serial`
		idx_t pass_serial = 0;
	};
	vector<Filter> filters;
	idx_t serial = 0;           // counts decoded row groups
	SelectionVector filter_sel; // owned buffer for selections the dictionary filters produce
	string frame;
};

// Statistics rule out the row group for some filter.
bool RowGroupExcluded(ClientContext &context, const NativeScanBindData &bind, const NativeScanGlobal &global,
                      const NativeFile &file, idx_t rg) {
	if (!global.filters || !global.filters->HasFilters()) {
		return false;
	}
	auto &group = file.archive->chunks[file.chunk].layout.row_groups[rg];
	for (auto &entry : *global.filters) {
		const idx_t p = entry.GetIndex().GetIndex();
		const column_t col = global.column_ids[p];
		const idx_t leaf = file.leaf_of_column[col];
		auto stats = NativeStats(group.columns[leaf].stats, bind.types[col], bind.widths[col], group.num_rows);
		if (!stats) {
			continue;
		}
		auto &filter = ExpressionFilter::GetExpressionFilter(entry.Filter(), "openzl native scan");
		const auto result = filter.CheckStatistics(context, *stats);
		if (result == FilterPropagateResult::FILTER_ALWAYS_FALSE ||
		    result == FilterPropagateResult::FILTER_FALSE_OR_NULL) {
			return true;
		}
	}
	return false;
}

unique_ptr<GlobalTableFunctionState> NativeScanInitGlobal(ClientContext &context, TableFunctionInitInput &input) {
	auto &bind = input.bind_data->Cast<NativeScanBindData>();
	auto result = make_uniq<NativeScanGlobal>();
	result->column_ids = input.column_ids;
	result->projection_ids = input.projection_ids;
	result->filters = input.filters;
	if (result->filters && result->filters->HasMultiColumnFilters()) {
		throw InternalException("openzl native scan: multi-column filters");
	}
	for (auto col : result->column_ids) {
		if (col >= bind.widths.size() || !bind.widths[col]) {
			throw InternalException("openzl native scan: column %llu is not read natively", (unsigned long long)col);
		}
	}
	// The plan may be older than the archives (a prepared statement): an archive rewritten since is re-read, and
	// the scan goes on only if it still has the columns the plan reads, in a form the native scan reads.
	result->files = bind.files;
	std::map<string, shared_ptr<const NativeArchive>> current;
	for (auto &file : result->files) {
		auto &path = file.archive->path;
		auto it = current.find(path);
		if (it == current.end()) {
			it = current.emplace(path, GetNativeArchive(context, path)).first;
		}
		auto &archive = it->second;
		if (archive && archive->key == file.archive->key) {
			continue;
		}
		if (!archive || file.chunk >= archive->chunks.size()) {
			throw IOException("openzl native scan: %s changed since the query was planned; run it again", path);
		}
		for (auto col : result->column_ids) {
			const idx_t leaf = NativeColumnLeaf(archive->chunks[file.chunk], bind.names[col], bind.types[col],
			                                    bind.widths[col], bind.optional[col]);
			if (leaf == DConstants::INVALID_INDEX) {
				throw IOException("openzl native scan: %s changed since the query was planned; run it again", path);
			}
			file.leaf_of_column[col] = leaf;
		}
		file.archive = archive;
	}
	auto &fs = FileSystem::GetFileSystem(context);
	for (idx_t f = 0; f < result->files.size(); f++) {
		auto &file = result->files[f];
		auto &path = file.archive->path;
		if (!result->handles.count(path)) {
			result->handles[path] =
			    fs.OpenFile(path, FileFlags::FILE_FLAGS_READ | FileFlags::FILE_FLAGS_PARALLEL_ACCESS);
		}
		auto &groups = file.archive->chunks[file.chunk].layout.row_groups;
		idx_t begin = 0;
		for (idx_t rg = 1; rg <= groups.size(); rg++) {
			bool boundary = rg == groups.size();
			if (!boundary) {
				// A unit ends where every needed column starts a new frame.
				boundary = true;
				for (auto col : result->column_ids) {
					const idx_t leaf = file.leaf_of_column[col];
					if (groups[rg].columns[leaf].mini == groups[rg - 1].columns[leaf].mini) {
						boundary = false;
						break;
					}
				}
			}
			if (boundary) {
				result->units.push_back({f, begin, rg});
				begin = rg;
			}
		}
	}
	return std::move(result);
}

unique_ptr<LocalTableFunctionState> NativeScanInitLocal(ExecutionContext &context, TableFunctionInitInput &input,
                                                        GlobalTableFunctionState *global_p) {
	auto &global = global_p->Cast<NativeScanGlobal>();
	auto result = make_uniq<NativeScanLocal>();
	result->columns.resize(global.column_ids.size());
	result->spare_limit = global.column_ids.size() + 2;
	result->filter_sel.Initialize(STANDARD_VECTOR_SIZE);
	if (global.filters) {
		auto &bind = input.bind_data->Cast<NativeScanBindData>();
		for (auto &entry : *global.filters) {
			NativeScanLocal::Filter filter;
			filter.column = entry.GetIndex().GetIndex();
			filter.state = TableFilterState::Initialize(context.client, entry.Filter());
			const auto &type = bind.types[global.column_ids[filter.column]];
			// Whether a NULL passes: decides an all-NULL column chunk at once, and dictionary filtering needs no.
			auto &expression = ExpressionFilter::GetExpressionFilter(entry.Filter(), "openzl native scan");
			auto &state = filter.state->Cast<ExpressionFilterState>();
			filter.null_passes = expression.EvaluateWithConstant(*state.executor, Value(type));
			filter.on_dictionary = !filter.state->can_throw && !filter.null_passes;
			result->filters.push_back(std::move(filter));
		}
	}
	return std::move(result);
}

std::shared_ptr<const NativeMini> DecompressMini(NativeScanGlobal &global, NativeScanLocal &local,
                                                 const NativeFile &file, uint64_t mini_index) {
	auto &chunk = file.archive->chunks[file.chunk];
	auto &frame = chunk.layout.minis[mini_index];
	local.frame.resize(frame.frame_length);
	if (frame.frame_length) {
		global.handles.at(file.archive->path)
		    ->Read(&local.frame[0], frame.frame_length, chunk.offset + frame.frame_offset);
	}
	std::shared_ptr<NativeMini> mini;
	if (!local.spare.empty()) {
		mini = std::move(local.spare.back());
		local.spare.pop_back();
	} else {
		mini = std::make_shared<NativeMini>();
	}
	try {
		openzl_bridge::DecompressFrameInto(local.frame, mini->bytes, file.archive->path);
	} catch (const openzl_bridge::Error &e) {
		throw IOException("openzl native scan: %s", e.what());
	}
	OpenzlCountDecompressedFrame();
	if (mini->bytes.size != frame.mini_size ||
	    !openzl_bridge::ParseColumnFile(reinterpret_cast<const char *>(mini->bytes.data.get()), mini->bytes.size,
	                                    mini->chunks)) {
		throw IOException("openzl native scan: %s: unreadable column frame", file.archive->path);
	}
	return mini;
}

// The row group's statistics say every row of this column chunk is NULL.
bool AllNull(const openzl_bridge::ColumnChunkLayout &layout, uint64_t rows) {
	return layout.stats.has_null_count && rows > 0 && static_cast<uint64_t>(layout.stats.null_count) == rows;
}

// Decompresses (or finds in the cross-query cache) the column files the row group needs that the unit hasn't yet.
void LoadMinis(NativeScanGlobal &global, NativeScanLocal &local, const NativeFile &file, idx_t rg) {
	auto &chunk = file.archive->chunks[file.chunk];
	auto &group = chunk.layout.row_groups[rg];
	const bool cache = OpenzlCacheEnabled();
	local.wanted.clear();
	for (auto col : global.column_ids) {
		auto &layout = group.columns[file.leaf_of_column[col]];
		if (!AllNull(layout, group.num_rows)) {
			local.wanted.push_back(layout.mini);
		}
	}
	local.ReleaseMinis(&local.wanted);
	for (auto col : global.column_ids) {
		auto &layout = group.columns[file.leaf_of_column[col]];
		if (AllNull(layout, group.num_rows) || local.minis.count(layout.mini)) {
			continue;
		}
		std::shared_ptr<const NativeMini> mini;
		string key;
		if (cache) {
			key = file.archive->key + "\n" + std::to_string(file.chunk) + "\n" + std::to_string(layout.mini);
			std::lock_guard<std::mutex> guard(MiniCacheLock());
			auto it = MiniCache().find(key);
			if (it != MiniCache().end()) {
				mini = it->second.lock();
			}
		}
		if (!mini) {
			mini = DecompressMini(global, local, file, layout.mini);
			if (cache) {
				std::lock_guard<std::mutex> guard(MiniCacheLock());
				auto &cached = MiniCache();
				if (cached.size() >= 4096) {
					for (auto it = cached.begin(); it != cached.end();) {
						it = it->second.expired() ? cached.erase(it) : std::next(it);
					}
				}
				cached[key] = mini;
			}
		}
		if (cache) {
			OpenzlCacheTouch(mini, mini->Size());
		}
		local.minis.emplace(layout.mini, std::move(mini));
	}
}

// Keeps a column file alive while a string vector points into it.
struct NativeMiniHolder : public AuxiliaryDataHolder {
	explicit NativeMiniHolder(std::shared_ptr<const NativeMini> mini_p) : mini(std::move(mini_p)) {
	}
	std::shared_ptr<const NativeMini> mini;
};

// Decodes every needed column of the row group.
void DecodeRowGroup(const NativeScanBindData &bind, NativeScanGlobal &global, NativeScanLocal &local,
                    const NativeFile &file, idx_t rg) {
	LoadMinis(global, local, file, rg);
	local.serial++;
	auto &group = file.archive->chunks[file.chunk].layout.row_groups[rg];
	for (idx_t p = 0; p < global.column_ids.size(); p++) {
		const column_t col = global.column_ids[p];
		auto &layout = group.columns[file.leaf_of_column[col]];
		auto &out = local.columns[p];
		out.serial = local.serial;
		out.all_null = AllNull(layout, group.num_rows);
		out.dictionary_encoded = false;
		out.source = nullptr;
		if (out.all_null) {
			continue;
		}
		auto &mini = *local.minis.at(layout.mini);
		if (layout.mini_row_group >= mini.chunks.size() ||
		    mini.chunks[layout.mini_row_group].num_rows != group.num_rows) {
			throw IOException("openzl native scan: %s: column frame doesn't match its row groups", file.archive->path);
		}
		auto &cf = mini.chunks[layout.mini_row_group];
		const idx_t width = bind.widths[col];
		if (out.capacity < group.num_rows) {
			out.values = unique_ptr<data_t[]>(new data_t[group.num_rows * width]);
			out.capacity = group.num_rows;
		}
		if (out.index_capacity < group.num_rows) {
			out.indexes = unique_ptr<uint32_t[]>(new uint32_t[group.num_rows]);
			out.index_capacity = group.num_rows;
		}
		string error;
		const char *chunk_bytes = reinterpret_cast<const char *>(mini.bytes.data.get()) + cf.offset;
		const auto &type = bind.types[col];
		const bool is_string = type.id() == LogicalTypeId::VARCHAR || type.id() == LogicalTypeId::BLOB;
		bool dictionary_encoded = false;
		idx_t entries = 0;
		if (is_string) {
			auto refs = reinterpret_cast<openzl_bridge::ByteArrayRef *>(out.values.get());
			if (!openzl_bridge::DecodeByteArrayChunk(chunk_bytes, cf.size, group.num_rows, bind.optional[col], refs,
			                                         out.indexes.get(),
			                                         type.id() == LogicalTypeId::VARCHAR ? ValidUtf8 : nullptr,
			                                         out.dictionary_refs, dictionary_encoded, out.valid, error)) {
				if (type.id() == LogicalTypeId::VARCHAR && error == "invalid UTF-8 in a string column") {
					throw InvalidInputException("Invalid string encoding found in Parquet file \"%s\": a value of "
					                            "column \"%s\" is not valid UTF8!",
					                            file.archive->path, bind.names[col]);
				}
				throw IOException("openzl native scan: %s: %s", file.archive->path, error);
			}
			entries = out.dictionary_refs.size();
		} else {
			if (!openzl_bridge::DecodeFixedWidthChunk(chunk_bytes, cf.size, group.num_rows, width, bind.optional[col],
			                                          reinterpret_cast<char *>(out.values.get()), out.indexes.get(),
			                                          out.dictionary_bytes, dictionary_encoded, out.valid, error)) {
				throw IOException("openzl native scan: %s: %s", file.archive->path, error);
			}
			entries = out.dictionary_bytes.size() / width;
		}
		out.dictionary_encoded = dictionary_encoded;
		if (dictionary_encoded) {
			// The dictionary as a DuckDB dictionary entry; the last entry is the NULL slot of an OPTIONAL column.
			out.dictionary_size = entries + (bind.optional[col] ? 1 : 0);
			out.dictionary = DictionaryVector::CreateReusableDictionary(type, out.dictionary_size);
			auto &data = out.dictionary->data;
			auto dst = FlatVector::GetDataMutable(data);
			auto &validity = FlatVector::ValidityMutable(data);
			validity.Reset(out.dictionary_size);
			if (is_string) {
				auto strings = reinterpret_cast<string_t *>(dst);
				for (idx_t e = 0; e < entries; e++) {
					const auto ref = out.dictionary_refs[e];
					strings[e] = ref.data ? string_t(ref.data, ref.length) : string_t();
				}
				StringVector::AddAuxiliaryData(data, make_uniq<NativeMiniHolder>(local.minis.at(layout.mini)));
			} else if (entries) {
				memcpy(dst, out.dictionary_bytes.data(), entries * width);
			}
			if (bind.optional[col]) {
				memset(dst + entries * width, 0, width);
				validity.SetInvalid(entries);
			}
		} else if (is_string) {
			// In place: each 16-byte reference becomes a 16-byte string_t (inlined when short).
			auto refs = reinterpret_cast<openzl_bridge::ByteArrayRef *>(out.values.get());
			auto strings = reinterpret_cast<string_t *>(out.values.get());
			for (idx_t r = 0; r < group.num_rows; r++) {
				const auto ref = refs[r];
				strings[r] = ref.data ? string_t(ref.data, ref.length) : string_t();
			}
			out.source = local.minis.at(layout.mini);
		}
	}
}

// Loads the next row group with rows to read, from local.rg on (claiming units as needed); false when the scan is
// done.
bool NextRowGroup(ClientContext &context, const NativeScanBindData &bind, NativeScanGlobal &global,
                  NativeScanLocal &local) {
	while (true) {
		if (local.unit != DConstants::INVALID_INDEX && local.unit < global.units.size()) {
			auto &unit = global.units[local.unit];
			auto &file = global.files[unit.file];
			while (local.rg < unit.rg_end) {
				const idx_t rg = local.rg;
				if (RowGroupExcluded(context, bind, global, file, rg)) {
					local.rg++;
					continue;
				}
				DecodeRowGroup(bind, global, local, file, rg);
				local.rg_rows = file.archive->chunks[file.chunk].layout.row_groups[rg].num_rows;
				local.offset = 0;
				local.rg_loaded = true;
				return true;
			}
		}
		local.ReleaseMinis();
		local.unit = global.next.fetch_add(1);
		if (local.unit >= global.units.size()) {
			local.unit = global.units.size(); // past the end: the batch index of the empty tail
			return false;
		}
		local.rg = global.units[local.unit].rg_begin;
	}
}

template <class T>
void Gather(data_ptr_t dst, const_data_ptr_t src, const SelectionVector &sel, idx_t count) {
	auto d = reinterpret_cast<T *>(dst);
	auto s = reinterpret_cast<const T *>(src);
	for (idx_t i = 0; i < count; i++) {
		d[i] = s[sel.get_index(i)];
	}
}

void NativeScanFunction(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
	auto &bind = data.bind_data->Cast<NativeScanBindData>();
	auto &global = data.global_state->Cast<NativeScanGlobal>();
	auto &local = data.local_state->Cast<NativeScanLocal>();
	const idx_t n_out = global.projection_ids.empty() ? global.column_ids.size() : global.projection_ids.size();
	while (true) {
		if (!local.rg_loaded || local.offset >= local.rg_rows) {
			if (local.rg_loaded) {
				local.rg++;
				local.rg_loaded = false;
			}
			if (!NextRowGroup(context, bind, global, local)) {
				output.SetCardinality(0);
				return;
			}
		}
		const idx_t n = MinValue<idx_t>(STANDARD_VECTOR_SIZE, local.rg_rows - local.offset);
		const idx_t start = local.offset;
		local.offset += n;
		// Filters, evaluated on the decoded values in place.
		SelectionVector sel;
		sel.Initialize(nullptr);
		idx_t approved = n;
		vector<unique_ptr<Vector>> views(global.column_ids.size());
		auto view = [&](idx_t p) -> Vector & {
			if (!views[p]) {
				const column_t col = global.column_ids[p];
				auto &decoded = local.columns[p];
				if (decoded.dictionary_encoded) {
					// A flat copy of the slice's values (strings point into the column file, alive meanwhile).
					views[p] = make_uniq<Vector>(bind.types[col], n);
					auto dst = FlatVector::GetDataMutable(*views[p]);
					auto dict = FlatVector::GetData(decoded.dictionary->data);
					auto &dict_validity = FlatVector::Validity(decoded.dictionary->data);
					auto &validity = FlatVector::ValidityMutable(*views[p]);
					const uint32_t *ix = decoded.indexes.get() + start;
					const idx_t width = bind.widths[col];
					for (idx_t r = 0; r < n; r++) {
						memcpy(dst + r * width, dict + static_cast<idx_t>(ix[r]) * width, width);
						if (!dict_validity.RowIsValid(ix[r])) {
							validity.SetInvalid(r);
						}
					}
					return *views[p];
				}
				views[p] = make_uniq<Vector>(bind.types[col], decoded.values.get() + start * bind.widths[col], n);
				if (!decoded.valid.empty()) {
					auto &validity = FlatVector::ValidityMutable(*views[p]);
					for (idx_t r = 0; r < n; r++) {
						if (!decoded.valid[start + r]) {
							validity.SetInvalid(r);
						}
					}
				}
			}
			return *views[p];
		};
		for (auto &filter : local.filters) {
			if (approved == 0) {
				break;
			}
			auto &decoded = local.columns[filter.column];
			if (decoded.all_null) {
				if (!filter.null_passes) {
					approved = 0;
				}
				continue;
			}
			if (decoded.dictionary_encoded && filter.on_dictionary && decoded.dictionary_size > 0) {
				if (filter.pass_serial != decoded.serial) {
					// Once per row group: which dictionary entries pass.
					SelectionVector dictionary_sel;
					idx_t passing = decoded.dictionary_size;
					ColumnSegment::FilterSelection(dictionary_sel, decoded.dictionary->data, *filter.state,
					                               decoded.dictionary_size, passing);
					filter.pass.assign(decoded.dictionary_size, 0);
					for (idx_t i = 0; i < passing; i++) {
						filter.pass[dictionary_sel.get_index(i)] = 1;
					}
					filter.pass_serial = decoded.serial;
				}
				const uint32_t *ix = decoded.indexes.get() + start;
				idx_t kept = 0;
				for (idx_t i = 0; i < approved; i++) {
					const idx_t r = sel.get_index(i);
					if (filter.pass[ix[r]]) {
						local.filter_sel.set_index(kept++, r);
					}
				}
				sel.Initialize(local.filter_sel);
				approved = kept;
				continue;
			}
			ColumnSegment::FilterSelection(sel, view(filter.column), *filter.state, n, approved);
		}
		if (approved == 0) {
			continue;
		}
		for (idx_t o = 0; o < n_out; o++) {
			const idx_t p = global.projection_ids.empty() ? o : global.projection_ids[o];
			const column_t col = global.column_ids[p];
			const idx_t width = bind.widths[col];
			auto &decoded = local.columns[p];
			auto &vec = output.data[o];
			if (decoded.all_null) {
				vec.SetVectorType(VectorType::CONSTANT_VECTOR);
				ConstantVector::SetNull(vec, true);
				continue;
			}
			if (decoded.dictionary_encoded) {
				SelectionVector rows(approved);
				const uint32_t *ix = decoded.indexes.get() + start;
				if (approved == n) {
					for (idx_t i = 0; i < n; i++) {
						rows.set_index(i, ix[i]);
					}
				} else {
					for (idx_t i = 0; i < approved; i++) {
						rows.set_index(i, ix[sel.get_index(i)]);
					}
				}
				vec.Dictionary(decoded.dictionary, rows, approved);
				continue;
			}
			auto dst = FlatVector::GetDataMutable(vec);
			if (decoded.source) {
				StringVector::AddAuxiliaryData(vec, make_uniq<NativeMiniHolder>(decoded.source));
			}
			const_data_ptr_t src = decoded.values.get() + start * width;
			if (approved == n) {
				memcpy(dst, src, n * width);
				if (!decoded.valid.empty()) {
					auto &validity = FlatVector::ValidityMutable(vec);
					for (idx_t r = 0; r < n; r++) {
						if (!decoded.valid[start + r]) {
							validity.SetInvalid(r);
						}
					}
				}
			} else {
				if (width == 4) {
					Gather<uint32_t>(dst, src, sel, approved);
				} else if (width == 8) {
					Gather<uint64_t>(dst, src, sel, approved);
				} else {
					Gather<string_t>(dst, src, sel, approved);
				}
				if (!decoded.valid.empty()) {
					auto &validity = FlatVector::ValidityMutable(vec);
					for (idx_t r = 0; r < approved; r++) {
						if (!decoded.valid[start + sel.get_index(r)]) {
							validity.SetInvalid(r);
						}
					}
				}
			}
		}
		output.SetCardinality(approved);
		return;
	}
}

OperatorPartitionData NativeScanPartitionData(ClientContext &context, TableFunctionGetPartitionInput &input) {
	if (input.partition_info.RequiresPartitionColumns()) {
		throw InternalException("openzl native scan: partition columns");
	}
	auto &local = input.local_state->Cast<NativeScanLocal>();
	return OperatorPartitionData(local.unit == DConstants::INVALID_INDEX ? 0 : local.unit);
}

unique_ptr<NodeStatistics> NativeScanCardinality(ClientContext &context, const FunctionData *bind_p) {
	auto &bind = bind_p->Cast<NativeScanBindData>();
	return make_uniq<NodeStatistics>(bind.total_rows, bind.total_rows);
}

const TableFunction &NativeScanFunctionDefinition() {
	static auto *fn = []() {
		auto f = new TableFunction("openzl_native_scan", {}, NativeScanFunction, nullptr, NativeScanInitGlobal,
		                           NativeScanInitLocal);
		f->projection_pushdown = true;
		f->filter_pushdown = true;
		f->filter_prune = true;
		f->get_partition_data = NativeScanPartitionData;
		f->cardinality = NativeScanCardinality;
		return f;
	}();
	return *fn;
}

// ---------------------------------------------------------------------------------------------------------------
// The optimizer rule.

// "openzl://<archive>#chunk=<n>" -> archive and chunk number.
bool SplitChunkPath(const string &path, string &archive, idx_t &chunk) {
	const string scheme = "openzl://";
	if (!StringUtil::StartsWith(path, scheme)) {
		return false;
	}
	const auto hash = path.rfind("#chunk=");
	if (hash == string::npos || hash + 7 >= path.size()) {
		return false;
	}
	chunk = 0;
	for (idx_t i = hash + 7; i < path.size(); i++) {
		if (!StringUtil::CharacterIsDigit(path[i])) {
			return false;
		}
		chunk = chunk * 10 + static_cast<idx_t>(path[i] - '0');
	}
	archive = path.substr(scheme.size(), hash - scheme.size());
	return true;
}

// The native bind data for `get`, or nullptr when the scan must stay on read_parquet.
unique_ptr<NativeScanBindData> TryNativeBind(ClientContext &context, LogicalGet &get) {
	const string name = get.function.GetName().GetIdentifierName();
	if (name != "read_parquet" && name != "parquet_scan") {
		return nullptr;
	}
	auto multi = dynamic_cast<MultiFileBindData *>(get.bind_data.get());
	if (!multi || !multi->file_list) {
		return nullptr;
	}
	// Only the options read_openzl passes on (each handled below or by the type checks); anything else given to
	// read_parquet (UTF-8 repair, encryption, a schema, ...) may change what it returns.
	static const char *const kHandled[] = {"hive_partitioning",   "filename",        "union_by_name", "file_row_number",
	                                       "hive_types_autocast", "binary_as_string"};
	auto &signature = get.function.GetSignature();
	for (auto &kv : get.named_parameters) {
		bool handled = false;
		for (auto name : kHandled) {
			handled = handled || kv.first.GetIdentifierName() == name;
		}
		if (handled) {
			continue;
		}
		// The binder fills in every keyword parameter's default: one still at its default isn't an option given.
		auto index = signature.GetParameterIndexByName(kv.first);
		if (!index.IsValid()) {
			return nullptr;
		}
		auto &parameter = signature.GetParameter(index.GetIndex());
		if (!parameter.HasDefaultValue()) {
			return nullptr;
		}
		Value fallback = *parameter.GetDefaultValue();
		try {
			if (!fallback.IsNull() && fallback.type() != kv.second.type()) {
				fallback = fallback.DefaultCastAs(kv.second.type());
			}
		} catch (std::exception &) {
			return nullptr;
		}
		if (!Value::NotDistinctFrom(fallback, kv.second)) {
			return nullptr;
		}
	}
	auto &options = multi->file_options;
	if (options.filename || options.hive_partitioning || options.union_by_name || options.file_row_number ||
	    !options.schema.empty() || !options.bound_schema.empty() || !multi->table_columns.empty()) {
		return nullptr;
	}
	if (get.table_filters.HasMultiColumnFilters() || get.row_group_order_options ||
	    !get.scan_partition_indices.empty() || get.ordinality_idx.IsValid() ||
	    get.source_ordinality != OrdinalityType::WITHOUT_ORDINALITY) {
		return nullptr;
	}
	auto &column_ids = get.GetColumnIds();
	if (column_ids.empty()) {
		return nullptr;
	}
	for (auto &id : column_ids) {
		if (id.IsVirtualColumn() || id.HasChildren() || id.GetPrimaryIndex() >= multi->names.size() ||
		    multi->IsGeneratedColumn(id.GetPrimaryIndex())) {
			return nullptr;
		}
	}
	auto result = make_uniq<NativeScanBindData>();
	result->types = multi->types;
	for (auto &name : multi->names) {
		result->names.push_back(name.GetIdentifierName());
	}
	if (result->types.size() != multi->names.size() || result->types.size() != get.returned_types.size()) {
		return nullptr;
	}
	for (idx_t c = 0; c < result->types.size(); c++) {
		if (result->types[c] != get.returned_types[c]) {
			return nullptr;
		}
	}
	result->widths.assign(result->types.size(), 0);
	result->optional.assign(result->types.size(), true);
	vector<bool> seen_optional(result->types.size(), false);
	std::map<string, shared_ptr<const NativeArchive>> archives;
	for (auto &file : multi->file_list->Files()) {
		string archive_path;
		idx_t chunk;
		if (!SplitChunkPath(file.path, archive_path, chunk) || FileSystem::IsRemoteFile(archive_path)) {
			return nullptr;
		}
		auto &archive = archives[archive_path];
		if (!archive) {
			archive = GetNativeArchive(context, archive_path);
			if (!archive) {
				return nullptr;
			}
		}
		if (chunk >= archive->chunks.size()) {
			return nullptr;
		}
		auto &layout = archive->chunks[chunk].layout;
		NativeFile native;
		native.archive = archive;
		native.chunk = chunk;
		native.leaf_of_column.assign(result->types.size(), DConstants::INVALID_INDEX);
		for (auto &id : column_ids) {
			const idx_t col = id.GetPrimaryIndex();
			const string col_name = multi->names[col].GetIdentifierName();
			idx_t leaf = DConstants::INVALID_INDEX;
			for (idx_t l = 0; l < layout.leaves.size(); l++) {
				if (!layout.leaves[l].name.empty() && layout.leaves[l].name == col_name) {
					leaf = l;
					break;
				}
			}
			if (leaf == DConstants::INVALID_INDEX) {
				return nullptr;
			}
			const idx_t width = NativeWidth(layout.leaves[leaf], result->types[col]);
			if (!width || (result->widths[col] && result->widths[col] != width)) {
				return nullptr;
			}
			// Repetition must agree across files: it decides whether pages carry definition levels.
			const bool is_optional = layout.leaves[leaf].repetition == 1;
			if (seen_optional[col] && result->optional[col] != is_optional) {
				return nullptr;
			}
			seen_optional[col] = true;
			result->optional[col] = is_optional;
			result->widths[col] = width;
			for (auto &group : layout.row_groups) {
				if (!NativeChunkSupported(group.columns[leaf])) {
					return nullptr;
				}
			}
			native.leaf_of_column[col] = leaf;
		}
		result->total_rows += archive->chunks[chunk].num_rows;
		result->files.push_back(std::move(native));
	}
	if (result->files.empty()) {
		return nullptr;
	}
	return result;
}

// ---------------------------------------------------------------------------------------------------------------
// Ungrouped count(*) / count(column) / min / max over an archive, answered from the row-group statistics in its chunk
// footers without decompressing anything. DuckDB does this itself for one parquet file, but not for the chunk files
// an archive scan reads (only once the metadata of every file is in its parquet metadata cache).

enum class StatsAggregateKind { COUNT_STAR, COUNT, MIN, MAX };

struct StatsAggregate {
	StatsAggregateKind kind;
	column_t column = 0; // the scan's column (not for COUNT_STAR)
};

// The aggregate's result from the row-group statistics of every chunk the scan reads; false if they can't give it
// exactly. min / max need exact statistics (as the parquet reader's own rewrite does) in every row group that has a
// value, and aren't taken from floating-point columns (parquet's min / max leave NaN out; DuckDB orders it above
// every number) nor unsigned ones (whose statistics may follow signed order).
bool StatsAggregateValue(const NativeScanBindData &bind, const StatsAggregate &aggregate,
                         const LogicalType &result_type, Value &result) {
	if (aggregate.kind == StatsAggregateKind::COUNT_STAR) {
		result = Value::BIGINT(NumericCast<int64_t>(bind.total_rows));
	} else {
		const auto col = aggregate.column;
		const auto &type = bind.types[col];
		const auto id = type.id();
		const bool is_min = aggregate.kind == StatsAggregateKind::MIN;
		if (aggregate.kind != StatsAggregateKind::COUNT &&
		    (id == LogicalTypeId::FLOAT || id == LogicalTypeId::DOUBLE || id == LogicalTypeId::UINTEGER ||
		     id == LogicalTypeId::UBIGINT)) {
			return false;
		}
		int64_t count = 0;
		Value best;
		bool have = false;
		for (auto &file : bind.files) {
			auto &chunk = file.archive->chunks[file.chunk];
			const idx_t leaf = file.leaf_of_column[col];
			for (auto &group : chunk.layout.row_groups) {
				auto &stats = group.columns[leaf].stats;
				const auto rows = static_cast<int64_t>(group.num_rows);
				if (!stats.has_null_count || stats.null_count < 0 || stats.null_count > rows) {
					return false;
				}
				if (aggregate.kind == StatsAggregateKind::COUNT) {
					count += rows - stats.null_count;
					continue;
				}
				if (stats.null_count == rows) {
					continue; // no value in this row group
				}
				if (!stats.has_min_max || !stats.min_exact || !stats.max_exact) {
					return false;
				}
				const string &bytes = is_min ? stats.min : stats.max;
				Value value;
				if (id == LogicalTypeId::VARCHAR) {
					if (!ValidUtf8(bytes.data(), bytes.size())) {
						return false;
					}
					value = Value(bytes);
				} else if (id == LogicalTypeId::BLOB) {
					value = Value::BLOB(const_data_ptr_cast(bytes.data()), bytes.size());
				} else {
					value = StatValue(bytes, type, bind.widths[col]);
				}
				if (value.IsNull()) {
					return false;
				}
				if (!have || (is_min ? value < best : value > best)) {
					best = std::move(value);
					have = true;
				}
			}
		}
		if (aggregate.kind == StatsAggregateKind::COUNT) {
			result = Value::BIGINT(count);
		} else {
			result = have ? std::move(best) : Value(type);
		}
	}
	if (result.type() != result_type) {
		auto cast = result.DefaultTryCastAs(result_type);
		if (!cast) {
			return false;
		}
		result = std::move(*cast);
	}
	return true;
}

// Replaces an ungrouped aggregate of only count(*), count(column), min and max over an archive scan (through
// column-only projections, with no filter) by its result. True if it did.
bool TryStatsAggregates(ClientContext &context, unique_ptr<LogicalOperator> &op) {
	if (op->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
		return false;
	}
	auto &aggr = op->Cast<LogicalAggregate>();
	if (!aggr.groups.empty() || !aggr.grouping_functions.empty() || aggr.expressions.empty()) {
		return false;
	}
	vector<reference<LogicalProjection>> projections;
	reference<LogicalOperator> child = *aggr.children[0];
	while (child.get().type == LogicalOperatorType::LOGICAL_PROJECTION) {
		projections.push_back(child.get().Cast<LogicalProjection>());
		child = *child.get().children[0];
	}
	if (child.get().type != LogicalOperatorType::LOGICAL_GET) {
		return false;
	}
	auto &get = child.get().Cast<LogicalGet>();
	if (get.table_filters.HasFilters() || get.extra_info.sample_options) {
		return false;
	}
	vector<StatsAggregate> aggregates;
	bool needs_column = false;
	for (auto &expr : aggr.expressions) {
		if (expr->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
			return false;
		}
		auto &aggregate = expr->Cast<BoundAggregateExpression>();
		if (aggregate.GetFilter() || aggregate.GetOrderBys() ||
		    aggregate.StateExportMode() == AggregateStateExportMode::STATE_EXPORT) {
			return false;
		}
		const string name = aggregate.Function().GetName().GetIdentifierName();
		StatsAggregate item;
		if (name == "count_star" && aggregate.GetChildren().empty()) {
			item.kind = StatsAggregateKind::COUNT_STAR;
			aggregates.push_back(item);
			continue;
		}
		if (name == "count" && !aggregate.IsDistinct()) {
			item.kind = StatsAggregateKind::COUNT;
		} else if (name == "min") {
			item.kind = StatsAggregateKind::MIN;
		} else if (name == "max") {
			item.kind = StatsAggregateKind::MAX;
		} else {
			return false;
		}
		if (aggregate.GetChildren().size() != 1 ||
		    aggregate.GetChildren()[0]->GetExpressionType() != ExpressionType::BOUND_COLUMN_REF) {
			return false;
		}
		// Follow the column through the projections down to the scan.
		const auto *ref = &aggregate.GetChildren()[0]->Cast<BoundColumnRefExpression>();
		for (auto &projection : projections) {
			auto &projected = projection.get().GetExpression(ref->Binding());
			if (projected.GetExpressionType() != ExpressionType::BOUND_COLUMN_REF ||
			    projected.GetReturnType() != ref->GetReturnType()) {
				return false;
			}
			ref = &projected.Cast<BoundColumnRefExpression>();
		}
		if (ref->Binding().table_index != get.table_index) {
			return false;
		}
		auto &column_index = get.GetColumnIndex(ref->Binding());
		if (column_index.IsVirtualColumn() || column_index.HasChildren() ||
		    column_index.GetPrimaryIndex() >= get.returned_types.size() ||
		    get.returned_types[column_index.GetPrimaryIndex()] != ref->GetReturnType()) {
			return false;
		}
		item.column = column_index.GetPrimaryIndex();
		needs_column = true;
		aggregates.push_back(item);
	}
	if (!needs_column) {
		return false; // count(*) alone: read_parquet already counts from the footers
	}
	auto bind = TryNativeBind(context, get);
	if (!bind) {
		return false;
	}
	vector<LogicalType> types;
	vector<unique_ptr<Expression>> values;
	for (idx_t i = 0; i < aggregates.size(); i++) {
		auto &expr = *aggr.expressions[i];
		Value value;
		if (!StatsAggregateValue(*bind, aggregates[i], expr.GetReturnType(), value)) {
			return false;
		}
		types.push_back(expr.GetReturnType());
		auto constant = make_uniq<BoundConstantExpression>(std::move(value));
		constant->SetAlias(expr.GetAlias());
		values.push_back(std::move(constant));
	}
	// As DuckDB's own rewrite (StatisticsPropagator::TryExecuteAggregates): one row of constants under the
	// aggregate's table indexes, so nothing above needs rebinding.
	vector<vector<unique_ptr<Expression>>> rows;
	rows.push_back(std::move(values));
	auto result = make_uniq<LogicalExpressionGet>(aggr.aggregate_index, std::move(types), std::move(rows));
	result->children.push_back(make_uniq<LogicalDummyScan>(aggr.group_index));
	op = std::move(result);
	return true;
}

void NativeScanRewrite(ClientContext &context, unique_ptr<LogicalOperator> &op) {
	if (TryStatsAggregates(context, op)) {
		return;
	}
	for (auto &child : op->children) {
		NativeScanRewrite(context, child);
	}
	if (op->type != LogicalOperatorType::LOGICAL_GET) {
		return;
	}
	auto &get = op->Cast<LogicalGet>();
	auto bind = TryNativeBind(context, get);
	if (!bind) {
		return;
	}
	get.function = BoundTableFunction(NativeScanFunctionDefinition());
	get.bind_data = std::move(bind);
	get.virtual_columns.clear();
}

void OpenzlNativeScanOptimize(OptimizerExtensionInput &input, unique_ptr<LogicalOperator> &plan) {
	Value enabled;
	if (input.context.TryGetCurrentSetting(kNativeScanSetting, enabled) && !enabled.IsNull() &&
	    !enabled.GetValue<bool>()) {
		return;
	}
	NativeScanRewrite(input.context, plan);
}

} // namespace

void RegisterOpenzlNativeScan(DBConfig &config) {
	config.AddExtensionOption(kNativeScanSetting,
	                          "Read numeric and string columns of local chunked archives with the native scan instead "
	                          "of read_parquet (read_openzl and read_parquet('openzl://...')), and answer ungrouped "
	                          "count / min / max from the archive's statistics; scans it doesn't cover stay on "
	                          "read_parquet.",
	                          LogicalType::BOOLEAN, Value::BOOLEAN(true));
	OptimizerExtension extension;
	extension.optimize_function = OpenzlNativeScanOptimize;
	OptimizerExtension::Register(config, extension);
}

} // namespace duckdb
