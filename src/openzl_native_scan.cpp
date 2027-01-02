// Native scan of chunked OpenZL archives (container version 3): decodes fixed-width numeric columns straight from the
// decompressed column frames into DuckDB vectors, instead of serving the canonical parquet bytes to read_parquet.
//
// It is not called directly: an optimizer rule (OpenzlNativeScanOptimize) swaps it in for a read_parquet scan of
// local openzl:// chunks when every column the scan reads is a flat INT32/INT64/FLOAT/DOUBLE leaf that maps onto
// its DuckDB type byte for byte (INTEGER, BIGINT, the unsigned ones, FLOAT, DOUBLE, DATE, TIME and TIMESTAMP[_TZ] in
// microseconds, DECIMAL stored as INT32/INT64), every chunk stores them uncompressed, PLAIN or dictionary-encoded, and
// the scan uses no option the native scan doesn't implement (virtual columns, file names, Hive partitions, union by
// name, ...). Anything else stays on read_parquet. Pushed filters, dynamic ones included, are applied exactly with
// DuckDB's own filter executor, and row groups whose statistics rule a filter out are skipped. Output order is
// the archive's (batch indexes follow chunk and row-group order), as read_parquet's.
//
// DuckLake tables whose data files are local openzl:// chunks get the same decoding per file: in a read-only plan the
// rule wraps the DuckLake scan's MultiFileReader so that each chunk is opened with OpenzlNativeFileReader, which
// applies DuckLake's deletes and the file row number (rowid) itself and hands the file back to the parquet reader when
// the scan needs something it doesn't implement (casts pushed into the reader, nested columns, other virtual columns).

#include "openzl_bridge.hpp"
#include "openzl_columns.hpp"
#include "openzl_file_system.hpp"

#include "duckdb.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/file_system.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/common/multi_file/multi_file_states.hpp"
#include "duckdb/common/multi_file/multi_file_list.hpp"
#include "duckdb/common/multi_file/multi_file_reader.hpp"
#include "duckdb/common/multi_file/base_file_reader.hpp"
#include "duckdb/common/multi_file/multi_file_function.hpp"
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
#include <condition_variable>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>

namespace duckdb {

namespace {

constexpr const char *kNativeScanSetting = "openzl_native_scan";

// ---------------------------------------------------------------------------------------------------------------
// Archive layouts, cached per (path, size, mtime): every chunk's bundle index and footer, parsed once.

struct NativeChunk {
	uint64_t offset = 0; // the chunk's frame in the archive
	// Local archives: the whole layout. Remote archives: described from the stored footer (no frames; see framed).
	openzl_bridge::ChunkLayout layout;
	uint64_t num_rows = 0;
	string footer; // remote: the stored footer `layout` was described from
};

struct NativeArchive {
	string path;
	string key; // path, size and mtime
	vector<NativeChunk> chunks;
	// Remote archives: the file system's state of each chunk (its open source, bundle index and read-ahead), through
	// which column frames are fetched -- merged into ranges, in parallel parts, with the next chunk prefetched -- the
	// way the parquet reader's reads of the archive are.
	bool remote = false;
	vector<std::shared_ptr<OpenzlChunkData>> chunk_data;
	// Remote archives: a chunk's whole layout (with its frames, from its bundle index -- the chunk's header, a request
	// of its own) is read only once a scan reads the chunk (FrameChunks): a query whose filters rule most chunks out
	// on their statistics fetches only the others' headers. Unframable: not a column bundle (read whole by the file
	// system), or its bundle index and stored footer disagree.
	mutable std::mutex framing_lock;
	mutable vector<shared_ptr<const openzl_bridge::ChunkLayout>> framed;
	mutable vector<char> unframable;
};

// A decompressed column frame (a single-leaf parquet file) and its column chunks, one per row group.
struct NativeMini {
	openzl_bridge::Bytes bytes; // decompressed here (local archives)
	// or by the file system (remote archives)
	std::shared_ptr<const openzl_bridge::Bytes> external;
	std::vector<openzl_bridge::ColumnFileChunk> chunks;
	const char *Data() const {
		return external ? external->data.get() : bytes.data.get();
	}
	size_t Length() const {
		return external ? external->size : bytes.size;
	}
	uint64_t Size() const {
		return (external ? external->capacity : bytes.capacity) +
		       chunks.size() * sizeof(openzl_bridge::ColumnFileChunk);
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

// Keeps `archive` as the layout of its path's current version; older versions of the path are dropped (a remote
// one holds open file handles).
shared_ptr<const NativeArchive> CacheNativeArchive(shared_ptr<NativeArchive> archive) {
	std::lock_guard<std::mutex> guard(ArchiveLayoutLock());
	auto &layouts = ArchiveLayouts();
	for (auto it = layouts.begin(); it != layouts.end();) {
		it = it->second->path == archive->path && it->first != archive->key ? layouts.erase(it) : std::next(it);
	}
	if (layouts.size() >= 256) {
		layouts.clear();
	}
	auto &entry = layouts[archive->key];
	entry = std::move(archive);
	return entry;
}

// Runs work(i) for i in [0, n) on up to 16 threads: remote reads, each a round trip, overlap.
void ParallelFor(idx_t n, const std::function<void(idx_t)> &work) {
	std::atomic<idx_t> next {0};
	auto run = [&]() {
		for (idx_t i = next++; i < n; i = next++) {
			work(i);
		}
	};
	vector<std::thread> threads;
	for (idx_t w = 1; w < MinValue<idx_t>(n, 16); w++) {
		threads.emplace_back(run);
	}
	run();
	for (auto &thread : threads) {
		thread.join();
	}
}

// Remote chunk `c`'s whole layout, from its bundle index (probing the chunk, which reads its header unless the file
// system's header prefetch has), or nullptr if it can't be read natively. `footer` (if not empty) must be the footer
// in the bundle.
shared_ptr<openzl_bridge::ChunkLayout> ReadFramedLayout(OpenzlChunkData &data, const string &footer) {
	try {
		if (!data.IsBundle()) {
			return nullptr;
		}
		auto &index = data.GetBundleIndex();
		if (index.raw.empty()) {
			return nullptr;
		}
		const string bundle_footer = openzl_bridge::ParquetFooter("PAR1" + index.raw.back().bytes);
		auto layout = make_shared_ptr<openzl_bridge::ChunkLayout>();
		if (bundle_footer.empty() || (!footer.empty() && bundle_footer != footer) ||
		    !openzl_bridge::DescribeBundleChunk(index, bundle_footer, *layout)) {
			return nullptr;
		}
		return layout;
	} catch (std::exception &) {
		return nullptr;
	}
}

// The chunk's whole layout: local archives always have it; remote ones once FrameChunks read it (else nullptr).
const openzl_bridge::ChunkLayout *FramedLayout(const NativeArchive &archive, idx_t chunk) {
	if (!archive.remote) {
		return &archive.chunks[chunk].layout;
	}
	std::lock_guard<std::mutex> guard(archive.framing_lock);
	return archive.framed[chunk].get();
}

// Reads the whole layouts of these chunks of a remote archive (in parallel) if not yet read. False if one can't be read
// natively.
bool FrameChunks(const NativeArchive &archive, vector<idx_t> chunks) {
	if (!archive.remote) {
		return true;
	}
	std::sort(chunks.begin(), chunks.end());
	chunks.erase(std::unique(chunks.begin(), chunks.end()), chunks.end());
	vector<idx_t> todo;
	{
		std::lock_guard<std::mutex> guard(archive.framing_lock);
		for (auto c : chunks) {
			if (archive.unframable[c]) {
				return false;
			}
			if (!archive.framed[c]) {
				todo.push_back(c);
			}
		}
	}
	std::atomic<bool> ok {true};
	ParallelFor(todo.size(), [&](idx_t i) {
		const idx_t c = todo[i];
		auto layout = ReadFramedLayout(*archive.chunk_data[c], archive.chunks[c].footer);
		std::lock_guard<std::mutex> guard(archive.framing_lock);
		if (layout) {
			archive.framed[c] = std::move(layout);
		} else {
			archive.unframable[c] = 1;
			ok = false;
		}
	});
	return ok;
}

// A remote archive's layout, from the file system's state of each chunk: its container index comes from the file
// system's cache (one parallel head + tail fetch for the archive), which holds every chunk's stored footer too. The
// chunks are described from those; their frames are read later, for the chunks a scan reads (FrameChunks).
bool DescribeRemoteArchive(FileSystem &fs, NativeArchive &archive) {
	vector<OpenFileInfo> chunk_files;
	try {
		chunk_files = fs.Glob("openzl://" + archive.path);
	} catch (std::exception &) {
		return false;
	}
	const idx_t n = chunk_files.size();
	if (n == 0) {
		return false;
	}
	archive.chunks.resize(n);
	archive.chunk_data.resize(n);
	archive.framed.resize(n);
	archive.unframable.assign(n, 0);
	std::atomic<bool> failed {false};
	ParallelFor(n, [&](idx_t i) {
		if (failed) {
			return;
		}
		try {
			string chunk_archive;
			idx_t chunk_number;
			if (!SplitChunkPath(chunk_files[i].path, chunk_archive, chunk_number) || chunk_number != i) {
				failed = true;
				return;
			}
			auto handle = fs.OpenFile(chunk_files[i].path, FileFlags::FILE_FLAGS_READ);
			auto openzl_handle = dynamic_cast<OpenzlFileHandle *>(handle.get());
			if (!openzl_handle || !openzl_handle->chunk) {
				failed = true;
				return;
			}
			auto data = openzl_handle->chunk;
			auto &chunk = archive.chunks[i];
			chunk.offset = data->frame_offset;
			chunk.footer = data->footer.empty() ? string() : openzl_bridge::ParquetFooter("PAR1" + data->footer);
			if (chunk.footer.empty()) {
				// No stored footer (an older container): the chunk's bundle has it, so read its whole layout now.
				auto layout = ReadFramedLayout(*data, string());
				if (!layout) {
					failed = true;
					return;
				}
				chunk.layout = *layout;
				archive.framed[i] = std::move(layout);
			} else if (!openzl_bridge::DescribeChunkFooter(chunk.footer, chunk.layout)) {
				failed = true;
				return;
			}
			for (auto &group : chunk.layout.row_groups) {
				chunk.num_rows += group.num_rows;
			}
			archive.chunk_data[i] = std::move(data);
		} catch (std::exception &) {
			failed = true;
		}
	});
	archive.remote = true;
	return !failed;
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
	if (FileSystem::IsRemoteFile(path)) {
		handle.reset();
		if (!DescribeRemoteArchive(fs, *archive)) {
			return nullptr;
		}
		return CacheNativeArchive(std::move(archive));
	}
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
	return CacheNativeArchive(std::move(archive));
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
	case LogicalTypeId::TIME:
		// INT64 TIME_MICROS: DuckDB's dtime_t is microseconds since midnight. (The parquet reader binds a UTC-adjusted
		// time as TIME_TZ, and TIME_MILLIS / nanosecond times need converting, so those never reach this case.)
		return pt == 2 && ct == 8 ? 8 : 0;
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
	// ASCII (no byte with the high bit set) is valid UTF-8: check 8 bytes at a time, and analyze only the rest.
	size_t i = 0;
	uint64_t high = 0;
	for (; i + 8 <= length; i += 8) {
		uint64_t word;
		memcpy(&word, data + i, 8);
		high |= word;
	}
	for (; i < length; i++) {
		high |= static_cast<uint8_t>(data[i]);
	}
	if (!(high & 0x8080808080808080ULL)) {
		return true;
	}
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
	case LogicalTypeId::TIME:
		return Value::TIME(dtime_t(v));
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
	// Scan state only: the chunk's whole layout (kept alive by `archive`), or null if the filters rule it out.
	const openzl_bridge::ChunkLayout *layout = nullptr;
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

// Remote archives: column frames fetched ahead of the units that need them (see PrefetchUnits).
// Most compressed bytes fetched (or in flight) for units no thread has claimed yet: kNativePrefetchBytes, or two units
// per scan thread if more (every thread then finds its next unit fetched), up to kNativePrefetchMaxBytes. On a range
// server with 20ms per request, fetching each unit's frames when a thread claimed it cost a round trip per chunk.
constexpr uint64_t kNativePrefetchBytes = 64ULL << 20;
constexpr uint64_t kNativePrefetchMaxBytes = 256ULL << 20;

struct NativePrefetchState {
	std::mutex lock;
	std::condition_variable done;
	idx_t outstanding = 0; // submitted fetches not finished
	std::atomic<bool> cancelled {false};
};

struct NativeScanGlobal : public GlobalTableFunctionState {
	vector<NativeUnit> units;
	std::atomic<idx_t> next {0};
	// Per unit, the frames (minis of its file's chunk) its row groups need -- those statistics don't rule out, not all
	// NULL -- and the running total of their sizes (unit_bytes[u] for units before u): compressed for a remote archive,
	// decompressed for a local one. Set when frames are read ahead: always for remote archives, for local ones when
	// ahead_workers_max > 0.
	bool remote = false;
	vector<std::vector<size_t>> unit_frames;
	vector<uint64_t> unit_bytes;
	std::mutex prefetch_lock;
	idx_t prefetch_next = 0; // first unit not fetched ahead
	idx_t claimed_end = 0;   // one past the highest unit claimed
	uint64_t prefetch_budget = kNativePrefetchBytes;
	// Local archives: frames of the units after the claimed ones decompressed ahead on the fetch pool's threads, by
	// (file, mini) -- by at most ahead_workers_max workers at once, some of the physical cores the scan's threads leave
	// idle (none when they use them all, where the extra threads would only compete with the scan's). Under
	// prefetch_lock.
	idx_t ahead_workers_max = 0;
	idx_t ahead_workers = 0;
	std::deque<std::pair<idx_t, std::pair<idx_t, uint64_t>>> ahead_queue; // (unit, (file, mini)) to decompress
	std::map<std::pair<idx_t, uint64_t>, std::shared_ptr<NativeMini>> ahead;
	std::set<std::pair<idx_t, uint64_t>> in_flight;
	std::condition_variable ahead_ready;
	vector<bool> unit_done; // units whose thread has moved on: their frames still here (row groups skipped on dynamic
	                        // filters, say) are dropped, those still being decompressed discarded
	void FinishUnit(idx_t u) {
		std::lock_guard<std::mutex> guard(prefetch_lock);
		unit_done[u] = true;
		const idx_t f = units[u].file;
		for (auto mini : unit_frames[u]) {
			ahead.erase(std::make_pair(f, static_cast<uint64_t>(mini)));
		}
	}
	// Column file buffers to reuse (a fresh buffer per frame costs page faults), handed back by the scan's threads.
	vector<std::shared_ptr<NativeMini>> recycled;
	void Recycle(std::shared_ptr<NativeMini> mini) {
		std::lock_guard<std::mutex> guard(prefetch_lock);
		if (recycled.size() < 64) {
			recycled.push_back(std::move(mini));
		}
	}
	std::shared_ptr<NativePrefetchState> prefetch = std::make_shared<NativePrefetchState>();
	vector<column_t> column_ids;
	vector<idx_t> projection_ids; // output columns as indexes into column_ids (all of them if empty)
	optional_ptr<TableFilterSet> filters;
	vector<NativeFile> files;                         // the bind data's, re-checked against the archives
	std::map<string, unique_ptr<FileHandle>> handles; // per local archive path, opened for parallel access
	// A DuckLake data file read by OpenzlNativeFileReader (one file): a unit per claim (TryInitializeScan hands one
	// out, NextRowGroup stops at its end), the reader's output positions and rows, the rows DuckLake deleted.
	bool single_unit = false;
	vector<idx_t> output_pos;                         // per column_ids entry, its output vector (identity if empty)
	idx_t row_number_out = DConstants::INVALID_INDEX; // output vector of the file row number, if read
	optional_ptr<DeleteFilter> deletion_filter;
	vector<uint64_t> rg_row_start; // per row group of the (one) file: its first row in the file
	idx_t MaxThreads() const override {
		return MaxValue<idx_t>(1, units.size());
	}
	~NativeScanGlobal() override {
		// Remote frames fetched ahead for this scan and never used (a LIMIT, row groups skipped on statistics) aren't
		// kept with the cached layout: fetches not started are called off, those in flight waited for. (Likewise local
		// frames being decompressed ahead.)
		if (!remote && !ahead_workers_max) {
			return;
		}
		prefetch->cancelled = true;
		{
			std::unique_lock<std::mutex> guard(prefetch->lock);
			prefetch->done.wait(guard, [&]() { return prefetch->outstanding == 0; });
		}
		for (auto &file : files) {
			if (file.archive->remote && file.layout) {
				file.archive->chunk_data[file.chunk]->DropReadAhead();
			}
		}
	}
};

// One column of the row group being read. The row group's column chunk is read a vector at a time (DecodeVector):
// `values` / `indexes` / `valid` hold the rows of the vector last decoded, from row `vector_start` of the row group.
struct DecodedColumn {
	openzl_bridge::ColumnChunkReader reader;
	idx_t reader_row = 0;                           // rows of the row group the reader has gone past
	idx_t vector_start = DConstants::INVALID_INDEX; // the decoded vector's first row (INVALID_INDEX: none yet)
	unique_ptr<data_t[]> values; // STANDARD_VECTOR_SIZE values (strings: ByteArrayRef, then string_t)
	// String columns: the column file the values point into (kept alive by the vectors that reference it).
	std::shared_ptr<const NativeMini> source;
	// A dictionary-encoded chunk: per row its dictionary index (the NULL slot for a NULL), and the dictionary as a
	// DuckDB dictionary entry (its last entry NULL when the column is OPTIONAL) for dictionary vectors.
	bool dictionary_encoded = false;
	// Every row NULL (the row group's statistics say so): nothing decoded, a constant NULL.
	bool all_null = false;
	unique_ptr<uint32_t[]> indexes; // STANDARD_VECTOR_SIZE
	buffer_ptr<DictionaryEntry> dictionary;
	idx_t dictionary_size = 0;  // entries in `dictionary`, NULL slot included
	idx_t serial = 0;           // which decoded row group the dictionary belongs to (for the filter results below)
	std::vector<uint8_t> valid; // per row of the vector; empty when none is NULL
	std::vector<uint8_t> valid_scratch;
};

struct NativeScanLocal : public LocalTableFunctionState {
	idx_t unit = DConstants::INVALID_INDEX; // current unit (its index is the batch index)
	idx_t rg = 0;                           // current (or next) row group of the unit
	bool claimed = false;                   // single_unit: `unit` was just handed out, not started
	idx_t unit_end = 0;                     // single_unit: the claimed units are [unit, unit_end)
	// single_unit, local archives: the claimed unit's frames, decompressed on the async pool by the reader's
	// ScheduleIO tasks before the unit is scanned (null where a task failed: read here then).
	std::map<uint64_t, std::shared_ptr<NativeMini>> preloaded;
	bool rg_loaded = false;
	uint64_t rg_rows = 0, offset = 0;
	// The unit's decompressed column files, by mini index.
	std::map<uint64_t, std::shared_ptr<const NativeMini>> minis;
	// Column files no longer used (by this scan or the cache), their buffers reused for the next ones.
	vector<std::shared_ptr<NativeMini>> spare;
	// Drops the column files `keep` doesn't list (all of them when it's null): to `spare` unless something else (the
	// cache) still holds them. A row group's column chunks are read before the next row group's, and a column's frames
	// cover consecutive row groups, so a file the next row group doesn't use is done with.
	void ReleaseMinis(NativeScanGlobal &global, const std::vector<uint64_t> *keep = nullptr) {
		for (auto it = minis.begin(); it != minis.end();) {
			if (keep && std::find(keep->begin(), keep->end(), it->first) != keep->end()) {
				++it;
				continue;
			}
			if (it->second.use_count() == 1) {
				auto mini = std::const_pointer_cast<NativeMini>(std::move(it->second));
				if (spare.size() < spare_limit) {
					spare.push_back(std::move(mini));
				} else if (global.ahead_workers_max && !mini->external) {
					global.Recycle(std::move(mini)); // for the ahead workers
				}
			}
			it = minis.erase(it);
		}
	}
	idx_t spare_limit = 0;
	std::vector<uint64_t> wanted;  // scratch: the column files of the row group being loaded
	std::vector<uint64_t> keep;    // scratch: those and the loaded files of columns all NULL in it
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

// The row group's statistics say every row of this column chunk is NULL.
bool AllNull(const openzl_bridge::ColumnChunkLayout &layout, uint64_t rows) {
	return layout.stats.has_null_count && rows > 0 && static_cast<uint64_t>(layout.stats.null_count) == rows;
}

// Statistics rule out the row group for some filter (filters keyed by position in column_ids).
bool RowGroupExcluded(ClientContext &context, const NativeScanBindData &bind,
                      optional_ptr<const TableFilterSet> filters, const vector<column_t> &column_ids,
                      const NativeFile &file, idx_t rg) {
	if (!filters || !filters->HasFilters()) {
		return false;
	}
	auto &group = file.archive->chunks[file.chunk].layout.row_groups[rg];
	for (auto &entry : *filters) {
		const idx_t p = entry.GetIndex().GetIndex();
		const column_t col = column_ids[p];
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

bool RowGroupExcluded(ClientContext &context, const NativeScanBindData &bind, const NativeScanGlobal &global,
                      const NativeFile &file, idx_t rg) {
	return RowGroupExcluded(context, bind, global.filters.get(), global.column_ids, file, rg);
}

// Some row group of the file's chunk may pass the filters.
bool ChunkMayMatch(ClientContext &context, const NativeScanBindData &bind, optional_ptr<const TableFilterSet> filters,
                   const vector<column_t> &column_ids, const NativeFile &file) {
	auto &groups = file.archive->chunks[file.chunk].layout.row_groups;
	for (idx_t rg = 0; rg < groups.size(); rg++) {
		if (!RowGroupExcluded(context, bind, filters, column_ids, file, rg)) {
			return true;
		}
	}
	return false;
}

unique_ptr<NativeScanGlobal> MakeNativeGlobal(ClientContext &context, const NativeScanBindData &bind,
                                              vector<column_t> column_ids, vector<idx_t> projection_ids,
                                              optional_ptr<TableFilterSet> filters, bool single_unit) {
	auto result = make_uniq<NativeScanGlobal>();
	result->column_ids = std::move(column_ids);
	result->projection_ids = std::move(projection_ids);
	result->filters = filters;
	result->single_unit = single_unit;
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
	// The chunks some row group of which may pass the filters, with their whole layouts (a remote chunk's read now if
	// the bind hasn't).
	std::map<const NativeArchive *, vector<idx_t>> to_frame;
	vector<bool> may_match(result->files.size());
	for (idx_t f = 0; f < result->files.size(); f++) {
		auto &file = result->files[f];
		may_match[f] = ChunkMayMatch(context, bind, result->filters.get(), result->column_ids, file);
		if (may_match[f]) {
			to_frame[file.archive.get()].push_back(file.chunk);
		}
	}
	for (auto &entry : to_frame) {
		if (!FrameChunks(*entry.first, entry.second)) {
			throw IOException(
			    "openzl native scan: %s has a chunk the native scan can't read; SET %s = false to read it "
			    "with read_parquet",
			    entry.first->path, kNativeScanSetting);
		}
	}
	for (idx_t f = 0; f < result->files.size(); f++) {
		auto &file = result->files[f];
		file.layout = may_match[f] ? FramedLayout(*file.archive, file.chunk) : nullptr;
		if (may_match[f] && !file.layout) {
			throw InternalException("openzl native scan: chunk layout missing");
		}
		result->remote = result->remote || (file.layout && file.archive->remote);
	}
	auto &fs = FileSystem::GetFileSystem(context);
	for (idx_t f = 0; f < result->files.size(); f++) {
		auto &file = result->files[f];
		if (!file.layout) {
			continue; // the filters rule out every row group
		}
		auto &path = file.archive->path;
		if (!file.archive->remote && !result->handles.count(path)) {
			result->handles[path] =
			    fs.OpenFile(path, FileFlags::FILE_FLAGS_READ | FileFlags::FILE_FLAGS_PARALLEL_ACCESS);
		}
		auto &groups = file.layout->row_groups;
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
	const uint64_t threads = MaxValue<uint64_t>(1, TaskScheduler::GetScheduler(context).NumberOfThreads());
	bool any_local = false;
	for (auto &file : result->files) {
		any_local = any_local || (file.layout && !file.archive->remote);
	}
	if (any_local && !single_unit) {
		// Hardware threads come in pairs per physical core (SMT); without SMT this leaves some cores idle.
		const uint64_t cores = std::thread::hardware_concurrency() / 2;
		// Half the idle cores: measured on 12 cores, more workers than that cost more (the scan's threads then decode
		// frames another core decompressed, out of their caches) than the overlap gains. A one-column scan decodes so
		// little per frame that any worker costs it time once it has more than a quarter of the cores (on 12 cores:
		// one worker took sum(Bid_Price) from 0.024s to 0.028s with 4 threads); with fewer threads the workers more
		// than make up for it (1 thread: 0.087s -> 0.037s).
		const bool workers_pay = result->column_ids.size() > 1 || threads * 4 <= cores;
		result->ahead_workers_max = workers_pay && cores > threads ? (cores - threads + 1) / 2 : 0;
	}
	result->unit_done.assign(result->units.size(), false);
	if (result->remote || result->ahead_workers_max) {
		result->unit_frames.resize(result->units.size());
		result->unit_bytes.assign(result->units.size() + 1, 0);
		for (idx_t u = 0; u < result->units.size(); u++) {
			auto &unit = result->units[u];
			auto &file = result->files[unit.file];
			auto &frames = result->unit_frames[u];
			uint64_t bytes = 0;
			if (file.layout) {
				const bool remote = file.archive->remote;
				auto &layout = *file.layout;
				for (idx_t rg = unit.rg_begin; rg < unit.rg_end; rg++) {
					if (RowGroupExcluded(context, bind, *result, file, rg)) {
						continue;
					}
					auto &group = layout.row_groups[rg];
					for (auto col : result->column_ids) {
						auto &column = group.columns[file.leaf_of_column[col]];
						if (!AllNull(column, group.num_rows) && (!remote || layout.minis[column.mini].frame_length)) {
							frames.push_back(column.mini);
						}
					}
				}
				std::sort(frames.begin(), frames.end());
				frames.erase(std::unique(frames.begin(), frames.end()), frames.end());
				for (auto mini : frames) {
					bytes += remote ? layout.minis[mini].frame_length : layout.minis[mini].mini_size;
				}
			}
			result->unit_bytes[u + 1] = result->unit_bytes[u] + bytes;
			result->prefetch_budget = MaxValue(result->prefetch_budget, 2 * bytes * threads);
		}
		result->prefetch_budget = MinValue(result->prefetch_budget, kNativePrefetchMaxBytes);
	}
	return result;
}

unique_ptr<GlobalTableFunctionState> NativeScanInitGlobal(ClientContext &context, TableFunctionInitInput &input) {
	auto &bind = input.bind_data->Cast<NativeScanBindData>();
	return MakeNativeGlobal(context, bind, input.column_ids, input.projection_ids, input.filters, false);
}

// Local archives: reads frame `mini_index` of the file's chunk (through `frame`, a scratch buffer) and decompresses
// it into `mini`, checked against the layout.
void ReadLocalFrame(const NativeScanGlobal &global, const NativeFile &file, uint64_t mini_index, string &frame,
                    NativeMini &mini) {
	auto &layout = file.layout->minis[mini_index];
	frame.resize(layout.frame_length);
	if (layout.frame_length) {
		global.handles.at(file.archive->path)
		    ->Read(&frame[0], layout.frame_length, file.archive->chunks[file.chunk].offset + layout.frame_offset);
	}
	mini.external.reset();
	try {
		openzl_bridge::DecompressFrameInto(frame, mini.bytes, file.archive->path);
	} catch (const openzl_bridge::Error &e) {
		throw IOException("openzl native scan: %s", e.what());
	}
	OpenzlCountDecompressedFrame();
	if (mini.Length() != layout.mini_size || !openzl_bridge::ParseColumnFile(mini.Data(), mini.Length(), mini.chunks)) {
		throw IOException("openzl native scan: %s: unreadable column frame", file.archive->path);
	}
}

// Local archives: an ahead worker, on a fetch pool thread. Decompresses queued frames into global.ahead until the
// queue runs dry -- skipping those of units already claimed, whose threads decompress them themselves. Called with
// global.prefetch_lock held (and global.ahead_workers counting this worker).
void StartAheadWorker(NativeScanGlobal &global) {
	auto state = global.prefetch;
	{
		std::lock_guard<std::mutex> guard(state->lock);
		state->outstanding++;
	}
	NativeScanGlobal *g = &global;
	OpenzlSubmitFetch([state, g]() {
		// (The scan's global state outlives this: its destructor waits for every task.)
		string frame;
		while (true) {
			idx_t unit;
			std::pair<idx_t, uint64_t> key;
			std::shared_ptr<NativeMini> mini;
			{
				std::lock_guard<std::mutex> guard(g->prefetch_lock);
				auto &queue = g->ahead_queue;
				const idx_t claimed = g->next.load();
				while (!queue.empty() && (queue.front().first < claimed || g->ahead.count(queue.front().second) ||
				                          g->in_flight.count(queue.front().second))) {
					queue.pop_front();
				}
				if (state->cancelled || queue.empty()) {
					g->ahead_workers--;
					break;
				}
				unit = queue.front().first;
				key = queue.front().second;
				queue.pop_front();
				g->in_flight.insert(key);
				if (!g->recycled.empty()) {
					mini = std::move(g->recycled.back());
					g->recycled.pop_back();
				}
			}
			bool ok = true;
			try {
				if (!mini) {
					mini = std::make_shared<NativeMini>();
				}
				ReadLocalFrame(*g, g->files[key.first], key.second, frame, *mini);
			} catch (...) {
				ok = false; // the unit's thread reads the frame itself (and reports the error)
			}
			std::lock_guard<std::mutex> guard(g->prefetch_lock);
			g->in_flight.erase(key);
			if (ok && !g->unit_done[unit]) {
				g->ahead[key] = std::move(mini);
			}
			g->ahead_ready.notify_all();
		}
		std::lock_guard<std::mutex> guard(state->lock);
		if (--state->outstanding == 0) {
			state->done.notify_all();
		}
	});
}

// Unit `claimed` was claimed. Keeps the frames of the units after the claimed ones on their way, up to
// global.prefetch_budget of them. Remote: fetched in the background -- per chunk in one request plan, adjacent frames
// in one range, ranges in parallel parts -- and decompressed by the chunk, where the unit's thread takes them. Local
// (when global.ahead_workers_max > 0): queued for the ahead workers, which decompress them into global.ahead.
void PrefetchUnits(NativeScanGlobal &global, idx_t claimed) {
	struct Fetch {
		std::shared_ptr<OpenzlChunkData> chunk;
		std::vector<std::pair<idx_t, size_t>> frames; // (unit, frame)
	};
	std::vector<Fetch> fetches;
	{
		std::lock_guard<std::mutex> guard(global.prefetch_lock);
		const idx_t n = global.units.size();
		global.claimed_end = MaxValue(global.claimed_end, claimed + 1);
		global.prefetch_next = MaxValue(global.prefetch_next, global.claimed_end);
		const uint64_t base = global.unit_bytes[global.claimed_end];
		// Top up in batches: wait until half the budget has been used.
		if (global.unit_bytes[global.prefetch_next] - base > global.prefetch_budget / 2) {
			return;
		}
		const bool cache = OpenzlCacheEnabled();
		bool progressed = false;
		while (global.prefetch_next < n &&
		       (!progressed || global.unit_bytes[global.prefetch_next + 1] - base <= global.prefetch_budget)) {
			const idx_t u = global.prefetch_next++;
			progressed = true;
			auto &frames = global.unit_frames[u];
			if (frames.empty()) {
				continue;
			}
			const idx_t f = global.units[u].file;
			auto &file = global.files[f];
			if (!file.archive->remote) {
				for (auto mini : frames) {
					global.ahead_queue.emplace_back(u, std::make_pair(f, static_cast<uint64_t>(mini)));
				}
				continue;
			}
			auto &chunk = file.archive->chunk_data[file.chunk];
			if (fetches.empty() || fetches.back().chunk != chunk) {
				fetches.push_back(Fetch {chunk, {}});
			}
			for (auto mini : frames) {
				if (cache) {
					// Already decompressed in the cross-query cache: nothing to fetch.
					std::lock_guard<std::mutex> cache_guard(MiniCacheLock());
					auto it = MiniCache().find(file.archive->key + "\n" + std::to_string(file.chunk) + "\n" +
					                           std::to_string(mini));
					if (it != MiniCache().end() && !it->second.expired()) {
						continue;
					}
				}
				fetches.back().frames.emplace_back(u, mini);
			}
		}
		while (global.ahead_workers < global.ahead_workers_max && !global.ahead_queue.empty()) {
			global.ahead_workers++;
			StartAheadWorker(global);
		}
	}
	for (auto &fetch : fetches) {
		if (fetch.frames.empty()) {
			continue;
		}
		auto state = global.prefetch;
		{
			std::lock_guard<std::mutex> guard(state->lock);
			state->outstanding++;
		}
		auto &next = global.next;
		OpenzlSubmitFetch([state, fetch, &next]() {
			// (The scan's global state, and so `next`, outlives this: its destructor waits for every fetch.)
			std::vector<size_t> frames;
			const idx_t claimed = next.load();
			for (auto &frame : fetch.frames) {
				// A unit claimed meanwhile reads its frames itself (and may already have taken them from the chunk).
				if (frame.first >= claimed) {
					frames.push_back(frame.second);
				}
			}
			if (!state->cancelled && !frames.empty()) {
				try {
					// Decompressed here too: the pool's threads, not only the scan's, do that work.
					fetch.chunk->LoadColumns(frames, false, true);
				} catch (...) {
					// The unit's own read fetches the frame again (and reports the error).
				}
			}
			std::lock_guard<std::mutex> guard(state->lock);
			if (--state->outstanding == 0) {
				state->done.notify_all();
			}
		});
	}
}

unique_ptr<NativeScanLocal> MakeNativeLocal(ClientContext &client, const NativeScanBindData &bind,
                                            const NativeScanGlobal &global) {
	auto result = make_uniq<NativeScanLocal>();
	result->columns.resize(global.column_ids.size());
	result->spare_limit = global.column_ids.size() + 2;
	result->filter_sel.Initialize(STANDARD_VECTOR_SIZE);
	if (global.filters) {
		for (auto &entry : *global.filters) {
			NativeScanLocal::Filter filter;
			filter.column = entry.GetIndex().GetIndex();
			filter.state = TableFilterState::Initialize(client, entry.Filter());
			const auto &type = bind.types[global.column_ids[filter.column]];
			// Whether a NULL passes: decides an all-NULL column chunk at once, and dictionary filtering needs no.
			auto &expression = ExpressionFilter::GetExpressionFilter(entry.Filter(), "openzl native scan");
			auto &state = filter.state->Cast<ExpressionFilterState>();
			filter.null_passes = expression.EvaluateWithConstant(*state.executor, Value(type));
			filter.on_dictionary = !filter.state->can_throw && !filter.null_passes;
			result->filters.push_back(std::move(filter));
		}
	}
	return result;
}

unique_ptr<LocalTableFunctionState> NativeScanInitLocal(ExecutionContext &context, TableFunctionInitInput &input,
                                                        GlobalTableFunctionState *global_p) {
	return MakeNativeLocal(context.client, input.bind_data->Cast<NativeScanBindData>(),
	                       global_p->Cast<NativeScanGlobal>());
}

std::shared_ptr<const NativeMini> DecompressMini(NativeScanGlobal &global, NativeScanLocal &local,
                                                 const NativeFile &file, uint64_t mini_index) {
	auto &frame = file.layout->minis[mini_index];
	std::shared_ptr<NativeMini> mini;
	if (!local.spare.empty()) {
		mini = std::move(local.spare.back());
		local.spare.pop_back();
	} else {
		mini = std::make_shared<NativeMini>();
	}
	mini->external.reset();
	if (file.archive->remote) {
		// Fetched (with the other frames LoadMinis asked for) and decompressed by the file system.
		mini->external = file.archive->chunk_data[file.chunk]->TakeColumn(mini_index);
	} else {
		auto pre = local.preloaded.find(mini_index);
		if (pre != local.preloaded.end() && pre->second) {
			auto ready = std::move(pre->second);
			local.preloaded.erase(pre);
			if (local.spare.size() < local.spare_limit) {
				local.spare.push_back(std::move(mini));
			}
			return ready;
		}
		if (global.ahead_workers_max) {
			// Decompressed ahead (or under way: wait for it rather than do it twice)?
			const auto key = std::make_pair(static_cast<idx_t>(&file - global.files.data()), mini_index);
			std::unique_lock<std::mutex> guard(global.prefetch_lock);
			global.ahead_ready.wait(guard, [&]() { return !global.in_flight.count(key); });
			auto it = global.ahead.find(key);
			if (it != global.ahead.end()) {
				auto ready = std::move(it->second);
				global.ahead.erase(it);
				guard.unlock();
				if (local.spare.size() < local.spare_limit) {
					local.spare.push_back(std::move(mini));
				}
				return ready;
			}
		}
		ReadLocalFrame(global, file, mini_index, local.frame, *mini);
		return mini;
	}
	if (mini->Length() != frame.mini_size ||
	    !openzl_bridge::ParseColumnFile(mini->Data(), mini->Length(), mini->chunks)) {
		throw IOException("openzl native scan: %s: unreadable column frame", file.archive->path);
	}
	return mini;
}

// Decompresses (or finds in the cross-query cache) the column files the row group needs that the unit hasn't yet.
void LoadMinis(NativeScanGlobal &global, NativeScanLocal &local, const NativeFile &file, idx_t rg) {
	auto &group = file.layout->row_groups[rg];
	const bool cache = OpenzlCacheEnabled();
	local.wanted.clear();
	local.keep.clear();
	for (auto col : global.column_ids) {
		auto &layout = group.columns[file.leaf_of_column[col]];
		if (!AllNull(layout, group.num_rows)) {
			local.wanted.push_back(layout.mini);
			local.keep.push_back(layout.mini);
		} else if (local.minis.count(layout.mini)) {
			// All NULL in this row group (so not read here), but the column's frame also covers later row groups,
			// where it may have values: keep it rather than read it again there (remotely, a round trip).
			local.keep.push_back(layout.mini);
		}
	}
	local.ReleaseMinis(global, &local.keep);
	// The frames this row group still needs: from the cross-query cache, or else read.
	auto cache_key = [&](uint64_t mini_index) {
		return file.archive->key + "\n" + std::to_string(file.chunk) + "\n" + std::to_string(mini_index);
	};
	std::map<uint64_t, std::shared_ptr<const NativeMini>> found;
	std::vector<size_t> fetch;
	for (auto mini_index : local.wanted) {
		if (local.minis.count(mini_index) || found.count(mini_index)) {
			continue;
		}
		std::shared_ptr<const NativeMini> mini;
		if (cache) {
			std::lock_guard<std::mutex> guard(MiniCacheLock());
			auto it = MiniCache().find(cache_key(mini_index));
			if (it != MiniCache().end()) {
				mini = it->second.lock();
			}
		}
		if (!mini) {
			fetch.push_back(mini_index);
		}
		found[mini_index] = std::move(mini);
	}
	if (file.archive->remote && !fetch.empty() && local.unit < global.units.size() &&
	    rg == global.units[local.unit].rg_begin) {
		// The unit's first row group, and its frames weren't fetched ahead (the unit was claimed before PrefetchUnits
		// got to it, as the first units of a scan are): fetch its later row groups' frames with them, rather than a
		// round trip per row group. Those already loaded or in flight are skipped.
		std::set<uint64_t> later;
		for (idx_t r = rg + 1; r < global.units[local.unit].rg_end; r++) {
			auto &later_group = file.layout->row_groups[r];
			for (auto col : global.column_ids) {
				auto &layout = later_group.columns[file.leaf_of_column[col]];
				if (!AllNull(layout, later_group.num_rows) && !local.minis.count(layout.mini) &&
				    !found.count(layout.mini)) {
					later.insert(layout.mini);
				}
			}
		}
		fetch.insert(fetch.end(), later.begin(), later.end());
	}
	if (file.archive->remote && fetch.size() > 1) {
		// Remote: every missing frame in one go -- adjacent ones in one range, ranges in parallel parts. No read-ahead:
		// PrefetchUnits fetches the next units' frames.
		file.archive->chunk_data[file.chunk]->LoadColumns(fetch, false, true);
	}
	for (auto col : global.column_ids) {
		auto &layout = group.columns[file.leaf_of_column[col]];
		if (AllNull(layout, group.num_rows) || local.minis.count(layout.mini)) {
			continue;
		}
		std::shared_ptr<const NativeMini> mini = found[layout.mini];
		string key;
		if (cache) {
			key = cache_key(layout.mini);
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
[[noreturn]] void ThrowDecodeError(const NativeScanBindData &bind, const NativeFile &file, column_t col,
                                   const string &error) {
	if (bind.types[col].id() == LogicalTypeId::VARCHAR && error == "invalid UTF-8 in a string column") {
		throw InvalidInputException("Invalid string encoding found in Parquet file \"%s\": a value of "
		                            "column \"%s\" is not valid UTF8!",
		                            file.archive->path, bind.names[col]);
	}
	throw IOException("openzl native scan: %s: %s", file.archive->path, error);
}

// Opens the row group's column chunks (page headers and dictionaries); their rows are decoded a vector at a time by
// DecodeVector.
void DecodeRowGroup(const NativeScanBindData &bind, NativeScanGlobal &global, NativeScanLocal &local,
                    const NativeFile &file, idx_t rg) {
	LoadMinis(global, local, file, rg);
	local.serial++;
	auto &group = file.layout->row_groups[rg];
	for (idx_t p = 0; p < global.column_ids.size(); p++) {
		const column_t col = global.column_ids[p];
		auto &layout = group.columns[file.leaf_of_column[col]];
		auto &out = local.columns[p];
		out.serial = local.serial;
		out.all_null = AllNull(layout, group.num_rows);
		out.dictionary_encoded = false;
		out.source = nullptr;
		out.reader_row = 0;
		out.vector_start = DConstants::INVALID_INDEX;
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
		if (!out.values) {
			out.values = unique_ptr<data_t[]>(new data_t[STANDARD_VECTOR_SIZE * MaxValue<idx_t>(width, 16)]);
			out.indexes = unique_ptr<uint32_t[]>(new uint32_t[STANDARD_VECTOR_SIZE]);
			out.valid_scratch.resize(STANDARD_VECTOR_SIZE);
		}
		string error;
		const auto &type = bind.types[col];
		const bool is_string = type.id() == LogicalTypeId::VARCHAR || type.id() == LogicalTypeId::BLOB;
		if (!out.reader.Open(mini.Data() + cf.offset, cf.size, group.num_rows, is_string ? 0 : width,
		                     bind.optional[col], type.id() == LogicalTypeId::VARCHAR ? ValidUtf8 : nullptr, error)) {
			ThrowDecodeError(bind, file, col, error);
		}
		if (is_string) {
			out.source = local.minis.at(layout.mini);
		}
		out.dictionary_encoded = out.reader.DictionaryEncoded();
		if (out.dictionary_encoded) {
			// The dictionary as a DuckDB dictionary entry; the last entry is the NULL slot of an OPTIONAL column.
			const idx_t entries = out.reader.DictionaryCount();
			out.dictionary_size = entries + (bind.optional[col] ? 1 : 0);
			out.dictionary = DictionaryVector::CreateReusableDictionary(type, out.dictionary_size);
			auto &data = out.dictionary->data;
			auto dst = FlatVector::GetDataMutable(data);
			auto &validity = FlatVector::ValidityMutable(data);
			validity.Reset(out.dictionary_size);
			if (is_string) {
				auto strings = reinterpret_cast<string_t *>(dst);
				auto &refs = out.reader.ByteDictionary();
				for (idx_t e = 0; e < entries; e++) {
					const auto ref = refs[e];
					strings[e] = ref.data ? string_t(ref.data, ref.length) : string_t();
				}
				StringVector::AddAuxiliaryData(data, make_uniq<NativeMiniHolder>(local.minis.at(layout.mini)));
			} else if (entries) {
				memcpy(dst, out.reader.FixedDictionary().data(), entries * width);
			}
			if (bind.optional[col]) {
				memset(dst + entries * width, 0, width);
				validity.SetInvalid(entries);
			}
		}
	}
}

// Decodes rows [start, start + n) of the row group's column p (its reader moving past rows not asked for).
void DecodeVector(const NativeScanBindData &bind, NativeScanGlobal &global, NativeScanLocal &local, idx_t p,
                  idx_t start, idx_t n) {
	auto &out = local.columns[p];
	if (out.vector_start == start || out.all_null) {
		return;
	}
	const column_t col = global.column_ids[p];
	auto &file = global.files[global.units[local.unit].file];
	string error;
	if (out.reader_row < start) {
		if (!out.reader.Skip(start - out.reader_row, error)) {
			ThrowDecodeError(bind, file, col, error);
		}
		out.reader_row = start;
	}
	D_ASSERT(out.reader_row == start);
	void *dst = out.dictionary_encoded ? static_cast<void *>(out.indexes.get()) : static_cast<void *>(out.values.get());
	bool any_null = false;
	if (!out.reader.Read(n, dst, out.valid_scratch.data(), any_null, error)) {
		ThrowDecodeError(bind, file, col, error);
	}
	out.reader_row = start + n;
	out.vector_start = start;
	if (any_null) {
		out.valid.assign(out.valid_scratch.begin(), out.valid_scratch.begin() + n);
	} else {
		out.valid.clear();
	}
	const auto &type = bind.types[col];
	if (!out.dictionary_encoded && (type.id() == LogicalTypeId::VARCHAR || type.id() == LogicalTypeId::BLOB)) {
		// In place: each 16-byte reference becomes a 16-byte string_t (inlined when short).
		auto refs = reinterpret_cast<openzl_bridge::ByteArrayRef *>(out.values.get());
		auto strings = reinterpret_cast<string_t *>(out.values.get());
		for (idx_t r = 0; r < n; r++) {
			const auto ref = refs[r];
			strings[r] = ref.data ? string_t(ref.data, ref.length) : string_t();
		}
	}
}

// Loads the next row group with rows to read, from local.rg on (claiming units as needed); false when the scan is
// done.
bool NextRowGroup(ClientContext &context, const NativeScanBindData &bind, NativeScanGlobal &global,
                  NativeScanLocal &local) {
	while (true) {
		if (global.single_unit && local.claimed) {
			local.claimed = false;
			if (global.remote) {
				PrefetchUnits(global, local.unit);
			}
		}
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
				local.rg_rows = file.layout->row_groups[rg].num_rows;
				local.offset = 0;
				local.rg_loaded = true;
				return true;
			}
		}
		local.ReleaseMinis(global);
		if (global.ahead_workers_max && local.unit < global.units.size()) {
			global.FinishUnit(local.unit);
		}
		if (global.single_unit) {
			if (local.unit + 1 < local.unit_end) {
				local.unit++;
				local.rg = global.units[local.unit].rg_begin;
				continue;
			}
			local.preloaded.clear();
			return false; // the claimed units are done: the reader hands out the next ones
		}
		local.unit = global.next.fetch_add(1);
		if (local.unit >= global.units.size()) {
			local.unit = global.units.size(); // past the end: the batch index of the empty tail
			return false;
		}
		local.rg = global.units[local.unit].rg_begin;
		if (global.remote || global.ahead_workers_max) {
			PrefetchUnits(global, local.unit);
		}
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

void NativeScanChunk(ClientContext &context, const NativeScanBindData &bind, NativeScanGlobal &global,
                     NativeScanLocal &local, DataChunk &output) {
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
		if (global.deletion_filter) {
			// As the parquet reader: the rows DuckLake deleted go first (the filter keeps its own buffer in `sel`).
			approved =
			    global.deletion_filter->Filter(static_cast<row_t>(global.rg_row_start[local.rg] + start), n, sel);
			if (approved == 0) {
				continue;
			}
		}
		vector<unique_ptr<Vector>> views(global.column_ids.size());
		auto view = [&](idx_t p) -> Vector & {
			if (!views[p]) {
				const column_t col = global.column_ids[p];
				auto &decoded = local.columns[p];
				DecodeVector(bind, global, local, p, start, n);
				if (decoded.dictionary_encoded) {
					// A flat copy of the slice's values (strings point into the column file, alive meanwhile).
					views[p] = make_uniq<Vector>(bind.types[col], n);
					auto dst = FlatVector::GetDataMutable(*views[p]);
					auto dict = FlatVector::GetData(decoded.dictionary->data);
					auto &dict_validity = FlatVector::Validity(decoded.dictionary->data);
					auto &validity = FlatVector::ValidityMutable(*views[p]);
					const uint32_t *ix = decoded.indexes.get();
					const idx_t width = bind.widths[col];
					for (idx_t r = 0; r < n; r++) {
						memcpy(dst + r * width, dict + static_cast<idx_t>(ix[r]) * width, width);
						if (!dict_validity.RowIsValid(ix[r])) {
							validity.SetInvalid(r);
						}
					}
					return *views[p];
				}
				views[p] = make_uniq<Vector>(bind.types[col], decoded.values.get(), n);
				if (!decoded.valid.empty()) {
					auto &validity = FlatVector::ValidityMutable(*views[p]);
					for (idx_t r = 0; r < n; r++) {
						if (!decoded.valid[r]) {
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
				DecodeVector(bind, global, local, filter.column, start, n);
				const uint32_t *ix = decoded.indexes.get();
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
			auto &vec = output.data[global.output_pos.empty() ? o : global.output_pos[o]];
			if (decoded.all_null) {
				vec.SetVectorType(VectorType::CONSTANT_VECTOR);
				ConstantVector::SetNull(vec, true);
				continue;
			}
			DecodeVector(bind, global, local, p, start, n);
			if (decoded.dictionary_encoded) {
				const uint32_t *ix = decoded.indexes.get();
				if (approved == n && n > 0 && vec.GetType().InternalType() != PhysicalType::VARCHAR) {
					// Every row the same entry (a constant or nearly constant column): a constant vector, which what
					// reads it handles once instead of per row. Not for strings: DuckDB hashes a string dictionary
					// vector's entries once per dictionary (and caches them), but a constant string again for every
					// row it's combined with (CombineHash).
					bool constant = true;
					for (idx_t i = 1; i < n && constant; i++) {
						constant = ix[i] == ix[0];
					}
					if (constant) {
						vec.Reference(decoded.dictionary->data.GetValue(ix[0]), count_t(n));
						continue;
					}
				}
				SelectionVector rows(approved);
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
			const_data_ptr_t src = decoded.values.get();
			if (approved == n) {
				memcpy(dst, src, n * width);
				if (!decoded.valid.empty()) {
					auto &validity = FlatVector::ValidityMutable(vec);
					for (idx_t r = 0; r < n; r++) {
						if (!decoded.valid[r]) {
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
						if (!decoded.valid[sel.get_index(r)]) {
							validity.SetInvalid(r);
						}
					}
				}
			}
		}
		if (global.row_number_out != DConstants::INVALID_INDEX) {
			auto &vec = output.data[global.row_number_out];
			auto dst = FlatVector::GetDataMutable<int64_t>(vec);
			const int64_t first = static_cast<int64_t>(global.rg_row_start[local.rg] + start);
			for (idx_t i = 0; i < approved; i++) {
				dst[i] = first + static_cast<int64_t>(sel.get_index(i));
			}
		}
		output.SetCardinality(approved);
		return;
	}
}

void NativeScanFunction(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
	NativeScanChunk(context, data.bind_data->Cast<NativeScanBindData>(), data.global_state->Cast<NativeScanGlobal>(),
	                data.local_state->Cast<NativeScanLocal>(), output);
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
// DuckLake data files. A DuckLake table scan (ducklake_scan) is read_parquet's scan with DuckLake's MultiFileReader,
// which opens every data file with the parquet reader. For a read-only plan the rule wraps that MultiFileReader:
// each local openzl:// chunk it opens is read with OpenzlNativeFileReader, which decodes natively what the native
// scan can and otherwise hands the whole file to the parquet reader DuckLake made for it.

class OpenzlNativeFileReader : public BaseFileReader {
public:
	OpenzlNativeFileReader(shared_ptr<BaseFileReader> delegate_p, shared_ptr<const NativeArchive> archive_p,
	                       idx_t chunk_p, idx_t jobs_p)
	    : BaseFileReader(delegate_p->file), delegate(std::move(delegate_p)), archive(std::move(archive_p)),
	      chunk(chunk_p), jobs(jobs_p) {
		file_list_idx = delegate->file_list_idx;
		columns = delegate->columns;
		column_name_index.Build(columns);
	}

	bool UseCastMap() const override {
		return delegate->UseCastMap();
	}
	void AddVirtualColumn(column_t virtual_column_id) override {
		// The mapper appended the column to `columns` first, which the delegate's AddVirtualColumn expects of its own.
		delegate->columns = columns;
		delegate->column_name_index.Build(delegate->columns);
		delegate->AddVirtualColumn(virtual_column_id);
		virtual_ids.push_back(virtual_column_id);
	}
	shared_ptr<BaseUnionData> GetUnionData(idx_t file_idx) override {
		return delegate->GetUnionData(file_idx);
	}
	unique_ptr<BaseStatistics> GetStatistics(ClientContext &context, const Identifier &name) override {
		return delegate->GetStatistics(context, name);
	}
	unique_ptr<BaseStatistics> GetVirtualColumnStatistics(ClientContext &context, column_t virtual_column_id) override {
		return delegate->GetVirtualColumnStatistics(context, virtual_column_id);
	}
	void PrepareReader(ClientContext &context, GlobalTableFunctionState &gstate) override {
		if (!Decide(context)) {
			delegate->PrepareReader(context, gstate);
		}
	}
	void PrepareReadAhead(ClientContext &context, GlobalTableFunctionState &gstate) override {
		if (!Decide(context)) {
			delegate->PrepareReadAhead(context, gstate);
		}
	}
	bool TryInitializeScan(ClientContext &context, GlobalTableFunctionState &gstate,
	                       LocalTableFunctionState &lstate) override {
		if (!Decide(context)) {
			return delegate->TryInitializeScan(context, gstate, lstate);
		}
		std::lock_guard<std::mutex> guard(lock);
		if (next_unit >= global->units.size()) {
			return false;
		}
		auto &local = locals[&lstate];
		if (!local) {
			local = MakeNativeLocal(context, *bind, *global);
		}
		if (!claim_rows) {
			idx_t file_rows = 0;
			for (auto &unit : global->units) {
				auto &rgs = global->files[unit.file].layout->row_groups;
				for (idx_t rg = unit.rg_begin; rg < unit.rg_end; rg++) {
					file_rows += rgs[rg].num_rows;
				}
			}
			claim_rows = MaxValue<idx_t>(1, MinValue<idx_t>(kMaxClaimRows, (file_rows + jobs - 1) / jobs));
			if (Preloading(context)) {
				// A unit a job, each preloaded while earlier jobs are scanned (claims of many units preloaded as a
				// whole measured slower: 0.89s against 0.72s), and with few threads the cost per job matters little.
				claim_rows = 1;
			}
		}
		const idx_t target = claim_rows;
		local->unit = next_unit;
		idx_t rows = 0;
		do {
			auto &u = global->units[next_unit];
			auto &rgs = global->files[u.file].layout->row_groups;
			for (idx_t rg = u.rg_begin; rg < u.rg_end; rg++) {
				rows += rgs[rg].num_rows;
			}
			next_unit++;
		} while (next_unit < global->units.size() && rows < target);
		local->unit_end = next_unit;
		local->rg = global->units[local->unit].rg_begin;
		local->rg_loaded = false;
		local->claimed = true;
		return true;
	}
	void PrepareScan(ClientContext &context, GlobalTableFunctionState &gstate,
	                 LocalTableFunctionState &lstate) override {
		if (!native) {
			delegate->PrepareScan(context, gstate, lstate);
		}
	}
	AsyncResult ScheduleIO(ClientContext &context, GlobalTableFunctionState &gstate,
	                       LocalTableFunctionState &lstate) override {
		if (!native) {
			return delegate->ScheduleIO(context, gstate, lstate);
		}
		return PreloadUnit(context, lstate);
	}
	AsyncResult Scan(ClientContext &context, GlobalTableFunctionState &gstate, LocalTableFunctionState &lstate,
	                 DataChunk &chunk) override {
		if (!native) {
			return delegate->Scan(context, gstate, lstate, chunk);
		}
		NativeScanLocal *local;
		{
			std::lock_guard<std::mutex> guard(lock);
			local = locals.at(&lstate).get();
		}
		NativeScanChunk(context, *bind, *global, *local, chunk);
		// An empty chunk: the claimed units are done.
		return chunk.size() == 0 ? SourceResultType::FINISHED : SourceResultType::HAVE_MORE_OUTPUT;
	}
	void FinishFile(ClientContext &context, GlobalTableFunctionState &gstate) override {
		if (!native) {
			delegate->FinishFile(context, gstate);
		}
	}
	double GetProgressInFile(ClientContext &context) override {
		if (!native) {
			return delegate->GetProgressInFile(context);
		}
		std::lock_guard<std::mutex> guard(lock);
		return global->units.empty() ? 100.0 : 100.0 * double(next_unit) / double(global->units.size());
	}
	InsertionOrderPreservingMap<Value> GetMetadata() const override {
		return delegate->GetMetadata();
	}
	string GetReaderType() const override {
		return delegate->GetReaderType();
	}

	// Whether the file is read natively (decided once, when the scan's columns, filters and deletes are known).
	bool Decide(ClientContext &context) {
		std::lock_guard<std::mutex> guard(lock);
		if (!decided) {
			decided = true;
			native = TryNative(context);
			if (native) {
				OpenzlCountNativeScanFile();
			} else {
				HandOver();
			}
		}
		return native;
	}

private:
	// Decompresses one column frame of a claimed unit on the async pool, into the local state's slot for it.
	class FrameTask : public AsyncTask {
	public:
		FrameTask(const NativeScanGlobal &global_p, const NativeFile &file_p, uint64_t mini_p,
		          std::shared_ptr<NativeMini> &slot_p)
		    : global(global_p), file(file_p), mini(mini_p), slot(slot_p) {
		}
		void Execute() override {
			try {
				auto result = std::make_shared<NativeMini>();
				string frame;
				ReadLocalFrame(global, file, mini, frame, *result);
				slot = std::move(result);
			} catch (...) {
				slot = nullptr; // the scan reads the frame itself (and reports the error)
			}
		}
		idx_t GetIOSize() const override {
			return file.layout->minis[mini].mini_size;
		}

	private:
		const NativeScanGlobal &global;
		const NativeFile &file;
		uint64_t mini;
		std::shared_ptr<NativeMini> &slot;
	};

	// The claimed unit's frames, decompressed by tasks for the async pool before the unit is scanned. The multi-file
	// scan schedules the I/O of the jobs it claims ahead of the threads that scan them (across files), so a chunk's
	// frames are decompressed while the scan's threads decode earlier ones -- as the native scan's ahead workers do.
	// Only with few scan threads: measured on 12 cores (847M rows), preloading took narrow scans from 1.08s to 0.72s
	// with 4 threads, but cost 20-80% with 8 or 24, where the scan's own threads already keep the cores busy.
	static bool Preloading(ClientContext &context) {
		const uint64_t threads = MaxValue<uint64_t>(1, TaskScheduler::GetScheduler(context).NumberOfThreads());
		return threads * 3 <= std::thread::hardware_concurrency() / 2 && !OpenzlCacheEnabled();
	}

	AsyncResult PreloadUnit(ClientContext &context, LocalTableFunctionState &lstate) {
		NativeScanLocal *local;
		{
			std::lock_guard<std::mutex> guard(lock);
			local = locals.at(&lstate).get();
		}
		if (!Preloading(context)) {
			return SourceResultType::HAVE_MORE_OUTPUT;
		}
		if (!local->claimed || local->unit >= global->units.size()) {
			return SourceResultType::HAVE_MORE_OUTPUT;
		}
		auto &file = global->files[global->units[local->unit].file];
		if (!file.layout || file.archive->remote) {
			return SourceResultType::HAVE_MORE_OUTPUT;
		}
		std::set<uint64_t> frames;
		const idx_t rg_begin = global->units[local->unit].rg_begin;
		const idx_t rg_end = global->units[local->unit_end - 1].rg_end;
		for (idx_t rg = rg_begin; rg < rg_end; rg++) {
			if (RowGroupExcluded(context, *bind, *global, file, rg)) {
				continue;
			}
			auto &group = file.layout->row_groups[rg];
			for (auto col : global->column_ids) {
				auto &column = group.columns[file.leaf_of_column[col]];
				if (!AllNull(column, group.num_rows)) {
					frames.insert(column.mini);
				}
			}
		}
		local->preloaded.clear();
		vector<unique_ptr<AsyncTask>> tasks;
		for (auto mini : frames) {
			tasks.push_back(make_uniq<FrameTask>(*global, file, mini, local->preloaded[mini]));
		}
		return AsyncResult::FromTasks(std::move(tasks), TaskSchedulerType::ASYNC);
	}

	bool TryNative(ClientContext &context) {
		if (archive->remote || chunk >= archive->chunks.size() || UseCastMap() || !expression_map.empty() ||
		    !cast_map.empty() || (filters && filters->HasMultiColumnFilters())) {
			return false;
		}
		// The virtual columns the mapper added to `columns`, last: only the file row number is read natively.
		if (virtual_ids.size() > columns.size()) {
			return false;
		}
		const idx_t first_virtual = columns.size() - virtual_ids.size();
		idx_t row_number_col = DConstants::INVALID_INDEX;
		for (idx_t v = 0; v < virtual_ids.size(); v++) {
			if (virtual_ids[v] != MultiFileReader::COLUMN_IDENTIFIER_FILE_ROW_NUMBER ||
			    row_number_col != DConstants::INVALID_INDEX) {
				return false;
			}
			row_number_col = first_virtual + v;
		}
		auto &layout = archive->chunks[chunk].layout;
		auto result = make_uniq<NativeScanBindData>();
		result->types.reserve(columns.size());
		for (auto &column : columns) {
			result->names.push_back(column.name.GetIdentifierName());
			result->types.push_back(column.type);
		}
		result->widths.assign(columns.size(), 0);
		result->optional.assign(columns.size(), true);
		NativeFile native_file;
		native_file.archive = archive;
		native_file.chunk = chunk;
		native_file.leaf_of_column.assign(columns.size(), DConstants::INVALID_INDEX);
		vector<column_t> native_ids;
		vector<idx_t> output_pos;
		vector<idx_t> native_pos(column_ids.size(), DConstants::INVALID_INDEX); // per reader position
		idx_t row_number_out = DConstants::INVALID_INDEX;
		for (idx_t i = 0; i < column_ids.size(); i++) {
			const idx_t col = column_ids[MultiFileLocalIndex(i)].GetId();
			if (col >= columns.size() || i >= column_indexes.size() || column_indexes[i].HasChildren() ||
			    column_indexes[i].IsRowIdColumn()) {
				return false;
			}
			// The scan may want the column in another type (a cast pushed into the reader): the parquet reader's.
			if (column_indexes[i].HasType() && column_indexes[i].GetScanType() != columns[col].type) {
				return false;
			}
			if (col == row_number_col) {
				if (row_number_out != DConstants::INVALID_INDEX || columns[col].type.id() != LogicalTypeId::BIGINT) {
					return false;
				}
				row_number_out = i;
				continue;
			}
			if (col >= first_virtual) {
				return false;
			}
			if (native_file.leaf_of_column[col] == DConstants::INVALID_INDEX) {
				idx_t leaf = DConstants::INVALID_INDEX;
				for (idx_t l = 0; l < layout.leaves.size(); l++) {
					if (!layout.leaves[l].name.empty() && layout.leaves[l].name == result->names[col]) {
						leaf = l;
						break;
					}
				}
				if (leaf == DConstants::INVALID_INDEX) {
					return false;
				}
				const idx_t width = NativeWidth(layout.leaves[leaf], result->types[col]);
				if (!width) {
					return false;
				}
				for (auto &group : layout.row_groups) {
					if (!NativeChunkSupported(group.columns[leaf])) {
						return false;
					}
				}
				result->widths[col] = width;
				result->optional[col] = layout.leaves[leaf].repetition == 1;
				native_file.leaf_of_column[col] = leaf;
			}
			native_pos[i] = native_ids.size();
			native_ids.push_back(col);
			output_pos.push_back(i);
		}
		// The filters, keyed by reader position, re-keyed by native position (none may be on the row number).
		if (filters && filters->HasFilters()) {
			native_filters = make_uniq<TableFilterSet>();
			for (auto &entry : *filters) {
				const idx_t p = entry.GetIndex().GetIndex();
				if (p >= native_pos.size() || native_pos[p] == DConstants::INVALID_INDEX) {
					return false;
				}
				native_filters->PushFilter(ProjectionIndex(native_pos[p]),
				                           entry.Filter().Cast<ExpressionFilter>().Copy());
			}
		}
		result->total_rows = archive->chunks[chunk].num_rows;
		result->files.push_back(std::move(native_file));
		bind = std::move(result);
		global = MakeNativeGlobal(context, *bind, std::move(native_ids), {}, native_filters.get(), true);
		global->output_pos = std::move(output_pos);
		global->row_number_out = row_number_out;
		global->deletion_filter = deletion_filter.get();
		uint64_t start = 0;
		for (auto &group : layout.row_groups) {
			global->rg_row_start.push_back(start);
			start += group.num_rows;
		}
		return true;
	}

	// Not read natively: the parquet reader gets what the scan set up on this reader, and reads the file.
	void HandOver() {
		delegate->file_list_idx = file_list_idx;
		delegate->columns = columns;
		delegate->column_name_index.Build(delegate->columns);
		delegate->column_ids = column_ids;
		delegate->column_indexes = column_indexes;
		// Copies: the scan goes on reading these from this reader (the decode chunk's types, for one).
		delegate->filters = filters ? filters->Copy() : nullptr;
		delegate->expression_map.clear();
		for (auto &entry : expression_map) {
			delegate->expression_map.emplace(
			    entry.first, BaseFileReaderExpression(entry.second.expression->Copy(), entry.second.column_indexes));
		}
		delegate->cast_map = cast_map;
		if (deletion_filter) {
			delegate->deletion_filter = make_uniq<BorrowedDeleteFilter>(*deletion_filter);
		}
		delegate->filter_global_indices = filter_global_indices;
	}

	shared_ptr<BaseFileReader> delegate;
	shared_ptr<const NativeArchive> archive;
	idx_t chunk;
	// The multi-file scan has a fixed cost per job it hands out (claim, scheduling, a thread handoff): with a job
	// per row group (~123K rows), a narrow scan of 763 chunks took 0.60s against 0.29s for the native scan. So a job
	// here claims consecutive units: `jobs` of them per file (the reader's share of the scan's parallelism), of at most
	// kMaxClaimRows rows. Measured: 0.60s (a unit a job) / 0.41 (500K rows) / 0.38 (1M) / 0.34 (the whole file).
	static constexpr idx_t kMaxClaimRows = 8000000;
	idx_t jobs;
	idx_t claim_rows = 0;
	vector<column_t> virtual_ids;

	std::mutex lock;
	bool decided = false;
	std::atomic<bool> native {false};
	unique_ptr<NativeScanBindData> bind;
	unique_ptr<TableFilterSet> native_filters;
	unique_ptr<NativeScanGlobal> global;
	idx_t next_unit = 0;
	std::unordered_map<const LocalTableFunctionState *, unique_ptr<NativeScanLocal>> locals;
};

// DuckLake's MultiFileReader, with every call passed on to it, except that openzl:// chunks get the reader above.
class OpenzlDuckLakeMultiFileReader : public MultiFileReader {
public:
	explicit OpenzlDuckLakeMultiFileReader(unique_ptr<MultiFileReader> inner_p) : inner(std::move(inner_p)) {
	}
	unique_ptr<MultiFileReader> inner;
	std::once_flag jobs_once;
	idx_t jobs_per_file = 1;
	// Jobs per file: enough for about 3 per scan thread over the scan's files.
	idx_t JobsPerFile(ClientContext &context, const MultiFileBindData &bind_data) {
		std::call_once(jobs_once, [&]() {
			const idx_t target = 3 * MaxValue<idx_t>(1, TaskScheduler::GetScheduler(context).NumberOfThreads());
			idx_t files = target;
			if (bind_data.file_list) {
				auto count = bind_data.file_list->GetFileCount(target);
				files = MaxValue<idx_t>(1, count.count);
			}
			jobs_per_file = (target + files - 1) / files;
		});
		return jobs_per_file;
	}

	vector<OpenFileInfo> ParseFileList(const Value &input) override {
		return inner->ParseFileList(input);
	}
	shared_ptr<MultiFileList> CreateFileList(ClientContext &context, const vector<string> &paths,
	                                         const FileGlobInput &glob_input) override {
		return inner->CreateFileList(context, paths, glob_input);
	}
	shared_ptr<MultiFileList> CreateFileList(ClientContext &context, vector<OpenFileInfo> files,
	                                         const FileGlobInput &glob_input) override {
		return inner->CreateFileList(context, std::move(files), glob_input);
	}
	bool ParseCopyOption(const Identifier &key, const vector<Value> &values, MultiFileOptions &options) override {
		return inner->ParseCopyOption(key, values, options);
	}
	bool ParseOption(const Identifier &key, const Value &val, MultiFileOptions &options,
	                 ClientContext &context) override {
		return inner->ParseOption(key, val, options, context);
	}
	unique_ptr<MultiFileList> ComplexFilterPushdown(ClientContext &context, MultiFileList &files,
	                                                const MultiFileOptions &options, MultiFilePushdownInfo &info,
	                                                vector<unique_ptr<Expression>> &filters) override {
		return inner->ComplexFilterPushdown(context, files, options, info, filters);
	}
	unique_ptr<MultiFileList> DynamicFilterPushdown(const MultiFileList &files,
	                                                MultiFileDynamicPushdownInfo &pushdown_info) override {
		return inner->DynamicFilterPushdown(files, pushdown_info);
	}
	bool Bind(MultiFileOptions &options, MultiFileList &files, vector<LogicalType> &return_types,
	          vector<Identifier> &names, MultiFileReaderBindData &bind_data) override {
		return inner->Bind(options, files, return_types, names, bind_data);
	}
	void BindOptions(MultiFileOptions &options, MultiFileList &files, vector<LogicalType> &return_types,
	                 vector<Identifier> &names, MultiFileReaderBindData &bind_data) override {
		inner->BindOptions(options, files, return_types, names, bind_data);
	}
	unique_ptr<MultiFileReaderGlobalState>
	InitializeGlobalState(ClientContext &context, const MultiFileOptions &file_options,
	                      const MultiFileReaderBindData &bind_data, const MultiFileList &file_list,
	                      const vector<MultiFileColumnDefinition> &global_columns,
	                      const vector<ColumnIndex> &global_column_ids) override {
		return inner->InitializeGlobalState(context, file_options, bind_data, file_list, global_columns,
		                                    global_column_ids);
	}
	void FinalizeBind(MultiFileReaderData &reader_data, const MultiFileOptions &file_options,
	                  const MultiFileReaderBindData &options, const vector<MultiFileColumnDefinition> &global_columns,
	                  const vector<ColumnIndex> &global_column_ids, ClientContext &context,
	                  optional_ptr<MultiFileReaderGlobalState> global_state) override {
		inner->FinalizeBind(reader_data, file_options, options, global_columns, global_column_ids, context,
		                    global_state);
	}
	ReaderInitializeType CreateMapping(ClientContext &context, MultiFileReaderData &reader_data,
	                                   const vector<MultiFileColumnDefinition> &global_columns,
	                                   const vector<ColumnIndex> &global_column_ids,
	                                   optional_ptr<TableFilterSet> filters, MultiFileList &multi_file_list,
	                                   const MultiFileReaderBindData &bind_data,
	                                   const virtual_column_map_t &virtual_columns,
	                                   MultiFileColumnMappingMode mapping_mode) override {
		return inner->CreateMapping(context, reader_data, global_columns, global_column_ids, filters, multi_file_list,
		                            bind_data, virtual_columns, mapping_mode);
	}
	ReaderInitializeType CreateMapping(ClientContext &context, MultiFileReaderData &reader_data,
	                                   const vector<MultiFileColumnDefinition> &global_columns,
	                                   const vector<ColumnIndex> &global_column_ids,
	                                   optional_ptr<TableFilterSet> filters, MultiFileList &multi_file_list,
	                                   const MultiFileReaderBindData &bind_data,
	                                   const virtual_column_map_t &virtual_columns) override {
		return inner->CreateMapping(context, reader_data, global_columns, global_column_ids, filters, multi_file_list,
		                            bind_data, virtual_columns);
	}
	void FinalizeChunk(ClientContext &context, const MultiFileBindData &bind_data, BaseFileReader &reader,
	                   const MultiFileReaderData &reader_data, DataChunk &input_chunk, DataChunk &output_chunk,
	                   ExpressionExecutor &executor, optional_ptr<MultiFileReaderGlobalState> global_state) override {
		inner->FinalizeChunk(context, bind_data, reader, reader_data, input_chunk, output_chunk, executor,
		                     global_state);
	}
	void GetPartitionData(ClientContext &context, const MultiFileReaderBindData &bind_data,
	                      const MultiFileReaderData &reader_data, optional_ptr<MultiFileReaderGlobalState> global_state,
	                      const OperatorPartitionInfo &partition_info, OperatorPartitionData &partition_data) override {
		inner->GetPartitionData(context, bind_data, reader_data, global_state, partition_info, partition_data);
	}
	ReaderInitializeType InitializeReader(MultiFileReaderData &reader_data, const MultiFileBindData &bind_data,
	                                      const vector<MultiFileColumnDefinition> &global_columns,
	                                      const vector<ColumnIndex> &global_column_ids,
	                                      optional_ptr<TableFilterSet> table_filters, ClientContext &context,
	                                      MultiFileGlobalState &gstate) override {
		return inner->InitializeReader(reader_data, bind_data, global_columns, global_column_ids, table_filters,
		                               context, gstate);
	}
	shared_ptr<BaseFileReader> CreateReader(ClientContext &context, GlobalTableFunctionState &gstate,
	                                        BaseUnionData &union_data, const MultiFileBindData &bind_data) override {
		return inner->CreateReader(context, gstate, union_data, bind_data);
	}
	shared_ptr<BaseFileReader> CreateReader(ClientContext &context, GlobalTableFunctionState &gstate,
	                                        const OpenFileInfo &file, idx_t file_idx,
	                                        const MultiFileBindData &bind_data) override {
		auto reader = inner->CreateReader(context, gstate, file, file_idx, bind_data);
		string archive_path;
		idx_t chunk;
		if (!reader || reader->GetReaderType() != "Parquet" ||
		    !SplitChunkPath(reader->GetFileName(), archive_path, chunk)) {
			return reader;
		}
		auto archive = GetNativeArchive(context, archive_path);
		if (!archive || archive->remote || chunk >= archive->chunks.size()) {
			return reader;
		}
		return make_shared_ptr<OpenzlNativeFileReader>(std::move(reader), std::move(archive), chunk,
		                                               JobsPerFile(context, bind_data));
	}
	shared_ptr<BaseFileReader> CreateReader(ClientContext &context, const OpenFileInfo &file,
	                                        BaseFileReaderOptions &options, const MultiFileOptions &file_options,
	                                        MultiFileReaderInterface &interface) override {
		return inner->CreateReader(context, file, options, file_options, interface);
	}
	TablePartitionInfo GetPartitionInfo(ClientContext &context, const MultiFileReaderBindData &bind_data,
	                                    TableFunctionPartitionInput &input) override {
		return inner->GetPartitionInfo(context, bind_data, input);
	}
	unique_ptr<Expression> GetConstantVirtualColumn(MultiFileReaderData &reader_data, idx_t column_id,
	                                                const LogicalType &type) override {
		return inner->GetConstantVirtualColumn(reader_data, column_id, type);
	}
	MultiFileReaderVirtualColumnBinding
	GetVirtualColumnExpression(ClientContext &context, MultiFileReaderData &reader_data,
	                           const vector<MultiFileColumnDefinition> &local_columns, const idx_t column_id,
	                           const LogicalType &type, MultiFileLocalIndex local_index) override {
		return inner->GetVirtualColumnExpression(context, reader_data, local_columns, column_id, type, local_index);
	}
	unique_ptr<MultiFileReader> Copy() const override {
		return make_uniq<OpenzlDuckLakeMultiFileReader>(inner->Copy());
	}
	FileGlobInput GetGlobInput(MultiFileReaderInterface &interface) override {
		return inner->GetGlobInput(interface);
	}
};

// A read-only plan's DuckLake scan of some local openzl:// chunk: its MultiFileReader wrapped. (DuckLake's DELETE
// casts the scan's MultiFileReader to its own, so plans that delete, update or merge keep it.)
void TryWrapDuckLakeScan(ClientContext &context, LogicalGet &get) {
	if (get.function.GetName().GetIdentifierName() != "ducklake_scan") {
		return;
	}
	auto multi = dynamic_cast<MultiFileBindData *>(get.bind_data.get());
	if (!multi || !multi->file_list || !multi->multi_file_reader ||
	    dynamic_cast<OpenzlDuckLakeMultiFileReader *>(multi->multi_file_reader.get())) {
		return;
	}
	bool any = false;
	for (auto &file : multi->file_list->Files()) {
		string archive_path;
		idx_t chunk;
		if (SplitChunkPath(file.path, archive_path, chunk)) {
			any = true;
			break;
		}
	}
	if (any) {
		multi->multi_file_reader = make_uniq<OpenzlDuckLakeMultiFileReader>(std::move(multi->multi_file_reader));
	}
}

bool PlanWrites(const LogicalOperator &op) {
	switch (op.type) {
	case LogicalOperatorType::LOGICAL_DELETE:
	case LogicalOperatorType::LOGICAL_UPDATE:
	case LogicalOperatorType::LOGICAL_MERGE_INTO:
		return true;
	default:
		break;
	}
	for (auto &child : op.children) {
		if (PlanWrites(*child)) {
			return true;
		}
	}
	return false;
}

// ---------------------------------------------------------------------------------------------------------------
// The optimizer rule.

// The native bind data for `get`, or nullptr when the scan must stay on read_parquet. Without `scan`, only the
// chunks' footers are needed (answering from statistics): a remote chunk's frames aren't read.
unique_ptr<NativeScanBindData> TryNativeBind(ClientContext &context, LogicalGet &get, bool scan = true) {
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
		if (!SplitChunkPath(file.path, archive_path, chunk)) {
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
	// Remote archives: read the whole layouts of the chunks the filters leave (their headers, in parallel), which
	// decides whether the native scan can read them; chunks the filters rule out are never read from.
	vector<column_t> scan_columns;
	for (auto &id : column_ids) {
		scan_columns.push_back(id.GetPrimaryIndex());
	}
	std::map<const NativeArchive *, vector<idx_t>> to_frame;
	for (auto &file : result->files) {
		if (scan && file.archive->remote && ChunkMayMatch(context, *result, &get.table_filters, scan_columns, file)) {
			to_frame[file.archive.get()].push_back(file.chunk);
		}
	}
	for (auto &entry : to_frame) {
		if (!FrameChunks(*entry.first, entry.second)) {
			return nullptr;
		}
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
	auto bind = TryNativeBind(context, get, false);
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

void NativeScanRewrite(ClientContext &context, unique_ptr<LogicalOperator> &op, bool read_only) {
	if (TryStatsAggregates(context, op)) {
		return;
	}
	for (auto &child : op->children) {
		NativeScanRewrite(context, child, read_only);
	}
	if (op->type != LogicalOperatorType::LOGICAL_GET) {
		return;
	}
	auto &get = op->Cast<LogicalGet>();
	if (read_only) {
		TryWrapDuckLakeScan(context, get);
	}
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
	NativeScanRewrite(input.context, plan, !PlanWrites(*plan));
}

} // namespace

void RegisterOpenzlNativeScan(DBConfig &config) {
	config.AddExtensionOption(
	    kNativeScanSetting,
	    "Read numeric and string columns of chunked archives (local or remote) with the native scan instead "
	    "of read_parquet (read_openzl and read_parquet('openzl://...')), and answer ungrouped "
	    "count / min / max from the archive's statistics; scans it doesn't cover stay on "
	    "read_parquet.",
	    LogicalType::BOOLEAN, Value::BOOLEAN(true));
	OptimizerExtension extension;
	extension.optimize_function = OpenzlNativeScanOptimize;
	OptimizerExtension::Register(config, extension);
}

} // namespace duckdb
