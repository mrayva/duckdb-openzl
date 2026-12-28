// PROTOTYPE: openzl_scan_plain(path, column [, zero_copy := true]) -- reads one plain, non-null, fixed-width column of a
// container-version-3 archive straight into DuckDB vectors, without read_parquet: each scan thread claims the column's
// next frame, reads it with one positioned read, decompresses it on the scan thread and walks its parquet pages
// itself. No projection, filters, statistics, NULLs, dictionaries or strings. It exists to measure how much skipping
// read_parquet's copy chain (ReadBundle, the Thrift transport, the page buffer) gains on plain numeric scans.

#include "openzl_bridge.hpp"
#include "openzl_columns.hpp"

#include "duckdb.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/file_system.hpp"
#include "duckdb/common/types/vector_buffer.hpp"
#include "duckdb/function/table_function.hpp"

#include <atomic>
#include <cstring>
#include <map>
#include <mutex>

namespace duckdb {

namespace {

struct ScanPlainWork {
	uint64_t offset;
	uint64_t length;
};

struct ScanPlainBindData : public TableFunctionData {
	string path;
	vector<ScanPlainWork> work;
	LogicalType type;
	idx_t width = 0;
	bool zero_copy = true;
};

struct ScanPlainGlobal : public GlobalTableFunctionState {
	unique_ptr<FileHandle> handle;
	std::atomic<idx_t> next {0};
	idx_t n = 0;
	idx_t MaxThreads() const override {
		return MaxValue<idx_t>(1, n);
	}
};

struct FrameHolder : public AuxiliaryDataHolder {
	explicit FrameHolder(shared_ptr<openzl_bridge::Bytes> bytes_p) : bytes(std::move(bytes_p)) {
	}
	shared_ptr<openzl_bridge::Bytes> bytes;
};

struct ScanPlainLocal : public LocalTableFunctionState {
	string frame;
	shared_ptr<openzl_bridge::Bytes> bytes;
	std::vector<openzl_bridge::PlainValues> pages;
	idx_t page = 0;
	uint64_t in_page = 0;
	uint64_t dense = 0; // values of the current page already emitted (NULLs take none)
};

// Bind results per (path, size, mtime, column): re-reading and parsing every chunk's bundle index and footer cost
// ~10ms per query on a 40-chunk archive.
struct ScanPlainCached {
	vector<ScanPlainWork> work;
	LogicalType type;
	idx_t width = 0;
};
std::mutex &ScanPlainCacheLock() {
	static std::mutex lock;
	return lock;
}
std::map<string, ScanPlainCached> &ScanPlainCache() {
	static std::map<string, ScanPlainCached> cache;
	return cache;
}

LogicalType PlainLeafType(const openzl_bridge::ParquetLeaf &leaf, idx_t &width) {
	const auto pt = leaf.physical_type;
	switch (leaf.converted_type) {
	case 5: // DECIMAL
		if (pt == 2 && leaf.precision > 9 && leaf.precision <= 18) {
			width = 8;
			return LogicalType::DECIMAL(NumericCast<uint8_t>(leaf.precision), NumericCast<uint8_t>(leaf.scale));
		}
		if (pt == 1 && leaf.precision > 4 && leaf.precision <= 9) {
			width = 4;
			return LogicalType::DECIMAL(NumericCast<uint8_t>(leaf.precision), NumericCast<uint8_t>(leaf.scale));
		}
		break;
	case 6: // DATE
		if (pt == 1) {
			width = 4;
			return LogicalType::DATE;
		}
		break;
	case 10: // TIMESTAMP_MICROS
		if (pt == 2) {
			width = 8;
			return LogicalType::TIMESTAMP;
		}
		break;
	case -1:
	case 17: // INT_32
	case 18: // INT_64
		if (pt == 1) {
			width = 4;
			return LogicalType::INTEGER;
		}
		if (pt == 2) {
			width = 8;
			return LogicalType::BIGINT;
		}
		if (pt == 4 && leaf.converted_type == -1) {
			width = 4;
			return LogicalType::FLOAT;
		}
		if (pt == 5 && leaf.converted_type == -1) {
			width = 8;
			return LogicalType::DOUBLE;
		}
		break;
	default:
		break;
	}
	throw NotImplementedException("openzl_scan_plain: column type not supported (parquet type %lld, converted %lld)",
	                              (long long)pt, (long long)leaf.converted_type);
}

unique_ptr<FunctionData> ScanPlainBind(ClientContext &context, TableFunctionBindInput &input,
                                       vector<LogicalType> &return_types, vector<Identifier> &names) {
	auto result = make_uniq<ScanPlainBindData>();
	result->path = input.inputs[0].ToString();
	const string column = input.inputs[1].ToString();
	auto zc = input.named_parameters.find("zero_copy");
	if (zc != input.named_parameters.end() && !zc->second.IsNull()) {
		result->zero_copy = zc->second.GetValue<bool>();
	}
	auto &fs = FileSystem::GetFileSystem(context);
	auto handle = fs.OpenFile(result->path, FileFlags::FILE_FLAGS_READ);
	const uint64_t size = static_cast<uint64_t>(handle->GetFileSize());
	const string cache_key = result->path + "\n" + std::to_string(size) + "\n" +
	                         std::to_string(fs.GetLastModifiedTime(*handle).value) + "\n" + StringUtil::Lower(column);
	{
		std::lock_guard<std::mutex> guard(ScanPlainCacheLock());
		auto it = ScanPlainCache().find(cache_key);
		if (it != ScanPlainCache().end()) {
			result->work = it->second.work;
			result->type = it->second.type;
			result->width = it->second.width;
			return_types.push_back(result->type);
			names.emplace_back(column);
			return std::move(result);
		}
	}
	auto read = [&](uint64_t offset, uint64_t length) {
		string out(length, '\0');
		if (length) {
			handle->Read(&out[0], length, offset);
		}
		return out;
	};
	std::vector<openzl_bridge::ChunkRange> chunks;
	try {
		if (!openzl_bridge::ReadContainerIndex(size, read, chunks, result->path)) {
			throw InvalidInputException("openzl_scan_plain: %s is not a multi-chunk archive", result->path);
		}
		bool typed = false;
		for (auto &chunk : chunks) {
			auto index = openzl_bridge::ReadBundleIndex(
			    chunk.length, [&](uint64_t off, uint64_t len) { return read(chunk.offset + off, len); }, result->path);
			if (index.raw.empty()) {
				throw InvalidInputException("openzl_scan_plain: chunk without a parquet footer");
			}
			const string footer = openzl_bridge::ParquetFooter("PAR1" + index.raw.back().bytes);
			std::vector<openzl_bridge::ParquetLeaf> leaves;
			if (footer.empty() || !openzl_bridge::ParquetLeaves(footer, leaves)) {
				throw InvalidInputException("openzl_scan_plain: unreadable chunk footer");
			}
			uint64_t leaf_index = leaves.size();
			for (uint64_t l = 0; l < leaves.size(); l++) {
				if (StringUtil::CIEquals(leaves[l].name, column)) {
					leaf_index = l;
				}
			}
			if (leaf_index == leaves.size()) {
				throw BinderException("openzl_scan_plain: no flat column \"%s\"", column);
			}
			if (!typed) {
				result->type = PlainLeafType(leaves[leaf_index], result->width);
				typed = true;
			}
			auto mini_leaves = openzl_bridge::BundleColumnLeaves(index, footer);
			if (mini_leaves.size() != index.columns.size()) {
				throw InvalidInputException("openzl_scan_plain: bundle doesn't match its footer");
			}
			for (size_t m = 0; m < index.columns.size(); m++) {
				if (mini_leaves[m] == leaf_index) {
					result->work.push_back({chunk.offset + index.columns[m].frame_offset, index.columns[m].frame_length});
				}
			}
		}
	} catch (const openzl_bridge::Error &e) {
		throw IOException("openzl_scan_plain: %s", e.what());
	}
	{
		std::lock_guard<std::mutex> guard(ScanPlainCacheLock());
		auto &entry = ScanPlainCache()[cache_key];
		entry.work = result->work;
		entry.type = result->type;
		entry.width = result->width;
	}
	return_types.push_back(result->type);
	names.emplace_back(column);
	return std::move(result);
}

unique_ptr<GlobalTableFunctionState> ScanPlainInitGlobal(ClientContext &context, TableFunctionInitInput &input) {
	auto &bind = input.bind_data->Cast<ScanPlainBindData>();
	auto result = make_uniq<ScanPlainGlobal>();
	result->handle = FileSystem::GetFileSystem(context).OpenFile(
	    bind.path, FileFlags::FILE_FLAGS_READ | FileFlags::FILE_FLAGS_PARALLEL_ACCESS);
	result->n = bind.work.size();
	return std::move(result);
}

unique_ptr<LocalTableFunctionState> ScanPlainInitLocal(ExecutionContext &context, TableFunctionInitInput &input,
                                                       GlobalTableFunctionState *global_state) {
	return make_uniq<ScanPlainLocal>();
}

void ScanPlainFunction(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
	auto &bind = data.bind_data->Cast<ScanPlainBindData>();
	auto &global = data.global_state->Cast<ScanPlainGlobal>();
	auto &local = data.local_state->Cast<ScanPlainLocal>();
	while (local.page >= local.pages.size()) {
		const idx_t w = global.next.fetch_add(1);
		if (w >= global.n) {
			output.SetCardinality(0);
			return;
		}
		auto &work = bind.work[w];
		local.frame.resize(work.length);
		global.handle->Read(&local.frame[0], work.length, work.offset);
		try {
			local.bytes = make_shared_ptr<openzl_bridge::Bytes>(
			    openzl_bridge::DecompressFrameToBytes(local.frame, bind.path));
		} catch (const openzl_bridge::Error &e) {
			throw IOException("openzl_scan_plain: %s", e.what());
		}
		local.pages.clear();
		local.page = 0;
		local.in_page = 0;
		local.dense = 0;
		if (!openzl_bridge::PlainFixedWidthPages(local.bytes->data.get(), local.bytes->size, bind.width,
		                                         local.pages)) {
			throw NotImplementedException("openzl_scan_plain: the column has pages other than plain fixed-width "
			                              "values (dictionary pages, ...)");
		}
	}
	auto &page = local.pages[local.page];
	const idx_t n = MinValue<idx_t>(STANDARD_VECTOR_SIZE, page.count - local.in_page);
	const char *src = page.data + local.dense * bind.width;
	auto &vec = output.data[0];
	if (!page.valid.empty()) {
		// Rows with NULLs: scatter the dense values, mark the rest invalid.
		auto dst = FlatVector::GetDataMutable(vec);
		auto &validity = FlatVector::ValidityMutable(vec);
		for (idx_t r = 0; r < n; r++) {
			if (page.valid[local.in_page + r]) {
				memcpy(dst + r * bind.width, page.data + local.dense * bind.width, bind.width);
				local.dense++;
			} else {
				validity.SetInvalid(r);
			}
		}
	} else if (bind.zero_copy && reinterpret_cast<uintptr_t>(src) % bind.width == 0) {
		FlatVector::SetData(vec, reinterpret_cast<data_ptr_t>(const_cast<char *>(src)), count_t(n));
		vec.BufferMutable().AddAuxiliaryData(make_uniq<FrameHolder>(local.bytes));
	} else {
		memcpy(FlatVector::GetDataMutable(vec), src, n * bind.width);
	}
	if (page.valid.empty()) {
		local.dense += n;
	}
	output.SetCardinality(n);
	local.in_page += n;
	if (local.in_page >= page.count) {
		local.page++;
		local.in_page = 0;
		local.dense = 0;
	}
}

} // namespace

TableFunction GetOpenzlScanPlainFunction() {
	TableFunction fn("openzl_scan_plain", {LogicalType::VARCHAR, LogicalType::VARCHAR}, ScanPlainFunction,
	                 ScanPlainBind, ScanPlainInitGlobal, ScanPlainInitLocal);
	fn.GetSignature().AddKeywordOnly("zero_copy", LogicalType::BOOLEAN, Value(LogicalType::BOOLEAN));
	return fn;
}

} // namespace duckdb
