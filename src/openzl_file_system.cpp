#include "openzl_file_system.hpp"
#include "openzl_columns.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>

#include <atomic>
#include <list>
#include <mutex>
#include <thread>
#include <unordered_map>
#ifdef _WIN32
#include <sys/stat.h>
#else
#include <sys/stat.h>
#endif

#include "duckdb/common/exception.hpp"
#include "duckdb/common/error_data.hpp"
#include "duckdb/common/file_opener.hpp"
#include "duckdb/common/types/timestamp.hpp"

#include "openzl_bridge.hpp"

namespace duckdb {

namespace {
constexpr const char *SCHEME = "openzl://";
constexpr size_t SCHEME_LEN = 9; // strlen("openzl://")

constexpr const char *BUFFER_SCHEME = "openzl-buffer://";
constexpr size_t BUFFER_SCHEME_LEN = 16; // strlen("openzl-buffer://")
} // namespace

OpenzlFileHandle::OpenzlFileHandle(FileSystem &file_system, string path, FileOpenFlags flags,
                                   std::shared_ptr<OpenzlChunkData> chunk_p)
    : FileHandle(file_system, std::move(path), flags), chunk(std::move(chunk_p)) {
}

namespace {
std::atomic<uint64_t> g_decompressed_chunks {0};

// Cross-query cache: strong references to the most recently decompressed chunks, up to a byte budget
// (openzl_cache_bytes; 0 = off). Without it a chunk lives only while some handle holds it.
struct ChunkLru {
	std::mutex lock;
	uint64_t budget = 0;
	uint64_t bytes = 0;
	// front = most recent; each with the bytes it was last accounted at
	std::list<std::pair<std::shared_ptr<OpenzlChunkData>, uint64_t>> order;
};
ChunkLru &Lru() {
	static ChunkLru lru;
	return lru;
}
void LruTrim(ChunkLru &lru) {
	while (lru.bytes > lru.budget && !lru.order.empty()) {
		lru.bytes -= lru.order.back().second;
		lru.order.pop_back();
	}
}
void LruTouch(const std::shared_ptr<OpenzlChunkData> &chunk) {
	auto &lru = Lru();
	std::lock_guard<std::mutex> guard(lru.lock);
	if (lru.budget == 0) {
		return;
	}
	const uint64_t bytes = chunk->CachedBytes();
	if (bytes == 0) {
		return;
	}
	for (auto it = lru.order.begin(); it != lru.order.end(); ++it) {
		if (it->first.get() == chunk.get()) {
			lru.bytes = lru.bytes - it->second + bytes;
			it->second = bytes;
			lru.order.splice(lru.order.begin(), lru.order, it);
			LruTrim(lru);
			return;
		}
	}
	lru.order.emplace_front(chunk, bytes);
	lru.bytes += bytes;
	LruTrim(lru);
}

// One shared OpenzlChunkData per archive chunk, while any handle (or the LRU) holds it. Keyed by the
// archive's size + mtime too, so a rewritten archive is never served from stale state.
struct ArchiveCacheEntry {
	std::weak_ptr<OpenzlChunkData> chunk;
	int64_t size = -1;
	int64_t mtime = -1;
};
std::mutex &ArchiveCacheMutex() {
	static std::mutex m;
	return m;
}
std::unordered_map<string, ArchiveCacheEntry> &ArchiveCache() {
	static std::unordered_map<string, ArchiveCacheEntry> cache;
	return cache;
}
} // namespace

uint64_t OpenzlDecompressedChunks() {
	return g_decompressed_chunks.load();
}

void OpenzlSetCacheBytes(uint64_t bytes) {
	auto &lru = Lru();
	std::lock_guard<std::mutex> guard(lru.lock);
	lru.budget = bytes;
	LruTrim(lru);
}

const string &OpenzlChunkData::Data() {
	std::lock_guard<std::mutex> guard(lock);
	if (!data) {
		string frame(frame_length, '\0');
		if (frame_length) {
			src->Read(&frame[0], frame_length, frame_offset);
		}
		try {
			data = std::make_shared<const string>(openzl_bridge::DecompressFrame(frame, label));
		} catch (const openzl_bridge::Error &e) {
			throw IOException("OpenzlFileSystem: %s", e.what());
		}
		g_decompressed_chunks++;
		if (!bundle) {
			src.reset(); // a column bundle keeps reading columns from it
		}
		if (raw_size && raw_size != data->size()) {
			throw IOException("OpenzlFileSystem: %s decompressed to %llu bytes, but its index says %llu", label,
			                  (unsigned long long)data->size(), (unsigned long long)raw_size);
		}
		raw_size = data->size();
	}
	return *data;
}

uint64_t OpenzlChunkData::Size() {
	{
		std::lock_guard<std::mutex> guard(lock);
		if (raw_size) {
			return raw_size;
		}
	}
	return Data().size();
}

struct OpenzlChunkData::Bundle {
	openzl_bridge::BundleIndex index;
	struct Span {
		uint64_t start, length;
		bool raw;
		size_t item; // index into index.raw or index.segments
	};
	std::vector<Span> spans; // tiles [0, total), sorted
	std::vector<std::unique_ptr<std::mutex>> column_locks;
	std::vector<std::shared_ptr<const string>> columns;
	std::atomic<uint64_t> cached_bytes {0};
};

bool OpenzlChunkData::IsBundle() {
	std::lock_guard<std::mutex> guard(lock);
	if (probed) {
		return bundle != nullptr;
	}
	probed = true;
	if (data || !src || frame_length < 8) {
		return false; // already decompressed whole (or nothing to probe)
	}
	string magic(8, '\0');
	src->Read(&magic[0], 8, frame_offset);
	if (!openzl_bridge::IsColumnBundle(magic)) {
		return false;
	}
	auto b = std::make_shared<Bundle>();
	try {
		b->index = openzl_bridge::ReadBundleIndex(
		    frame_length,
		    [&](uint64_t off, uint64_t len) {
			    string out(len, '\0');
			    if (len) {
				    src->Read(&out[0], len, frame_offset + off);
			    }
			    return out;
		    },
		    label);
	} catch (const openzl_bridge::Error &e) {
		throw IOException("OpenzlFileSystem: %s", e.what());
	}
	if (raw_size && raw_size != b->index.total_size) {
		throw IOException("OpenzlFileSystem: %s: column bundle is %llu bytes, but its index says %llu", label,
		                  (unsigned long long)b->index.total_size, (unsigned long long)raw_size);
	}
	raw_size = b->index.total_size;
	for (size_t k = 0; k < b->index.raw.size(); k++) {
		b->spans.push_back({b->index.raw[k].logical_start, b->index.raw[k].bytes.size(), true, k});
	}
	for (size_t k = 0; k < b->index.segments.size(); k++) {
		b->spans.push_back({b->index.segments[k].logical_start, b->index.segments[k].length, false, k});
	}
	std::sort(b->spans.begin(), b->spans.end(),
	          [](const Bundle::Span &x, const Bundle::Span &y) { return x.start < y.start; });
	for (size_t c = 0; c < b->index.columns.size(); c++) {
		b->column_locks.push_back(std::unique_ptr<std::mutex>(new std::mutex()));
	}
	b->columns.resize(b->index.columns.size());
	bundle = std::move(b);
	return true;
}

void OpenzlChunkData::ReadBundle(char *out, uint64_t n, uint64_t location) {
	auto &b = *bundle;
	auto it = std::upper_bound(b.spans.begin(), b.spans.end(), location,
	                           [](uint64_t loc, const Bundle::Span &sp) { return loc < sp.start; });
	if (it == b.spans.begin()) {
		throw IOException("OpenzlFileSystem: %s: read outside the column bundle", label);
	}
	--it;
	while (n > 0) {
		if (it == b.spans.end() || location < it->start || location >= it->start + it->length) {
			throw IOException("OpenzlFileSystem: %s: read outside the column bundle", label);
		}
		const uint64_t within = location - it->start;
		const uint64_t take = std::min<uint64_t>(n, it->length - within);
		if (it->raw) {
			memcpy(out, b.index.raw[it->item].bytes.data() + within, take);
		} else {
			auto &seg = b.index.segments[it->item];
			std::shared_ptr<const string> column;
			{
				std::lock_guard<std::mutex> column_guard(*b.column_locks[seg.column]);
				column = b.columns[seg.column];
				if (!column) {
					auto &col = b.index.columns[seg.column];
					string frame(col.frame_length, '\0');
					{
						std::lock_guard<std::mutex> guard(lock); // src is shared
						if (col.frame_length) {
							src->Read(&frame[0], col.frame_length, frame_offset + col.frame_offset);
						}
					}
					try {
						column = std::make_shared<const string>(openzl_bridge::DecompressFrame(frame, label));
					} catch (const openzl_bridge::Error &e) {
						throw IOException("OpenzlFileSystem: %s", e.what());
					}
					if (column->size() != col.mini_size) {
						throw IOException("OpenzlFileSystem: %s: a column decompressed to the wrong size", label);
					}
					g_decompressed_chunks++;
					b.columns[seg.column] = column;
					b.cached_bytes += column->size();
				}
			}
			memcpy(out, column->data() + seg.mini_offset + within, take);
		}
		out += take;
		location += take;
		n -= take;
		++it;
	}
}

uint64_t OpenzlChunkData::CachedBytes() {
	std::lock_guard<std::mutex> guard(lock);
	uint64_t bytes = data ? data->size() : 0;
	if (bundle) {
		bytes += bundle->cached_bytes.load();
	}
	return bytes;
}

void OpenzlFileHandle::ReadAt(char *out, uint64_t n, uint64_t location) {
	if (write_buffer) {
		if (location + n > write_buffer->size()) {
			throw IOException("OpenzlFileSystem: attempted to read past the end of \"%s\"", GetPath());
		}
		memcpy(out, write_buffer->data() + location, n);
		return;
	}
	const uint64_t size = chunk->Size();
	if (location + n > size) {
		throw IOException("OpenzlFileSystem: attempted to read past the end of decompressed archive \"%s\"", GetPath());
	}
	const uint64_t footer_start = size - chunk->footer.size();
	if (!chunk->footer.empty() && location >= footer_start) {
		memcpy(out, chunk->footer.data() + (location - footer_start), n); // metadata: no decompression
		return;
	}
	if (chunk->IsBundle()) {
		chunk->ReadBundle(out, n, location);
		LruTouch(chunk);
		return;
	}
	auto &bytes = chunk->Data();
	memcpy(out, bytes.data() + location, n);
	LruTouch(chunk);
}

string OpenzlFileSystem::StripScheme(const string &fpath) {
	return fpath.substr(SCHEME_LEN);
}

namespace {
// "<archive>#chunk=N" addresses chunk N of a multi-chunk archive. Glob()
// expands a chunked archive into one such path per chunk, so read_parquet
// scans the chunks as ordinary separate files. Returns false (and leaves the
// outputs untouched) if `real_path` has no such suffix.
bool SplitChunkSuffix(const string &real_path, string &archive, idx_t &chunk) {
	static const string marker = "#chunk=";
	auto pos = real_path.rfind(marker);
	if (pos == string::npos) {
		return false;
	}
	auto digits = real_path.substr(pos + marker.size());
	if (digits.empty() || digits.size() > 15 || digits.find_first_not_of("0123456789") != string::npos) {
		return false;
	}
	archive = real_path.substr(0, pos);
	chunk = static_cast<idx_t>(std::stoull(digits));
	return true;
}
} // namespace

bool OpenzlFileSystem::CanHandleFile(const string &fpath) {
	return fpath.compare(0, SCHEME_LEN, SCHEME) == 0;
}

unique_ptr<FileHandle> OpenzlFileSystem::OpenFile(const string &path, FileOpenFlags flags,
                                                  optional_ptr<FileOpener> opener) {
	string real_path = StripScheme(path);
	string archive_path = real_path;
	idx_t chunk = 0;
	bool is_chunk = SplitChunkSuffix(real_path, archive_path, chunk);
	if (flags.OpenForWriting()) {
		if (is_chunk || flags.OpenForAppending() || flags.OpenForReading()) {
			throw NotImplementedException("OpenzlFileSystem: \"%s\" can only be opened write-only to create a new "
			                              "archive (no append, no read+write, no single-chunk paths)",
			                              path);
		}
		auto handle = make_uniq<OpenzlFileHandle>(*this, path, flags, nullptr);
		handle->write_buffer = std::make_shared<string>();
		handle->real_path = real_path;
		// Local: compress into a sibling temp file and rename it into place on Close, so a reader never sees
		// a half-written archive. Remote stores (s3://, ...) publish an object only when its upload completes.
		handle->dest_path = FileSystem::IsRemoteFile(real_path) ? real_path : real_path + ".openzl_tmp";
		handle->dest = parent.OpenFile(handle->dest_path,
		                               FileFlags::FILE_FLAGS_WRITE | FileFlags::FILE_FLAGS_FILE_CREATE_NEW, opener);
		auto &s = handle->write_settings;
		Value v;
		if (FileOpener::TryGetCurrentSetting(opener, "openzl_compression_level", v) && !v.IsNull()) {
			s.compression_level = static_cast<int>(v.GetValue<int64_t>());
		}
		if (FileOpener::TryGetCurrentSetting(opener, "openzl_max_compress_bytes", v) && !v.IsNull()) {
			s.max_compress_bytes = static_cast<size_t>(v.GetValue<uint64_t>());
		}
		if (FileOpener::TryGetCurrentSetting(opener, "openzl_format_version", v) && !v.IsNull()) {
			s.graph.format_version = static_cast<int>(v.GetValue<int64_t>());
		}
		if (FileOpener::TryGetCurrentSetting(opener, "openzl_profile", v) && !v.IsNull()) {
			s.graph.profile = v.ToString();
		}
		if (FileOpener::TryGetCurrentSetting(opener, "openzl_permissive_compression", v) && !v.IsNull()) {
			s.graph.permissive = v.GetValue<bool>() ? 1 : 0;
		}
		if (FileOpener::TryGetCurrentSetting(opener, "openzl_container_version", v) && !v.IsNull()) {
			s.container_version = static_cast<int>(v.GetValue<int64_t>());
		}
		if (FileOpener::TryGetCurrentSetting(opener, "openzl_compress_threads", v) && !v.IsNull() &&
		    v.GetValue<int64_t>() > 0) {
			s.compress_threads = static_cast<size_t>(v.GetValue<int64_t>());
		}
		if (FileOpener::TryGetCurrentSetting(opener, "openzl_column_frame_bytes", v) && !v.IsNull() &&
		    v.GetValue<int64_t>() >= 0) {
			s.column_frame_bytes = static_cast<size_t>(v.GetValue<int64_t>());
		}
		if (FileOpener::TryGetCurrentSetting(opener, "openzl_parquet_chunk_bytes", v) && !v.IsNull()) {
			auto bytes = v.GetValue<int64_t>();
			s.graph.parquet_chunk_bytes =
			    bytes < 0 ? openzl_bridge::kAutoParquetChunkBytes : static_cast<size_t>(bytes);
		}
		return std::move(handle);
	}
	unique_ptr<FileHandle> src;
	try {
		src = parent.OpenFile(archive_path, FileFlags::FILE_FLAGS_READ, opener);
	} catch (std::exception &e) {
		ErrorData err(e);
		throw IOException("OpenzlFileSystem: openzl_bridge: input file not found: %s (%s)", archive_path,
		                  err.RawMessage());
	}
	const auto size = static_cast<int64_t>(src->GetFileSize());
	const auto mtime = parent.GetLastModifiedTime(*src).value;

	std::lock_guard<std::mutex> lock(ArchiveCacheMutex());
	auto &entry = ArchiveCache()[real_path];
	std::shared_ptr<OpenzlChunkData> data = entry.chunk.lock();
	if (!data || entry.size != size || entry.mtime != mtime) {
		auto read = [&](uint64_t offset, uint64_t length) {
			string buf(length, '\0');
			if (length) {
				src->Read(&buf[0], length, offset);
			}
			return buf;
		};
		data = std::make_shared<OpenzlChunkData>();
		try {
			std::vector<openzl_bridge::ChunkRange> ranges;
			const bool chunked =
			    openzl_bridge::ReadContainerIndex(static_cast<uint64_t>(size), read, ranges, archive_path);
			data->label = archive_path;
			if (chunked && !is_chunk && ranges.size() == 1) {
				is_chunk = true; // a single-chunk (version 2) container reads as a plain file
				chunk = 0;
			}
			if (is_chunk) {
				if (!chunked) {
					throw openzl_bridge::Error("openzl_bridge: not a chunked archive: " + archive_path);
				}
				if (chunk >= ranges.size()) {
					throw openzl_bridge::Error("openzl_bridge: chunk " + std::to_string(chunk) +
					                           " out of range (archive has " + std::to_string(ranges.size()) +
					                           ") : " + archive_path);
				}
				auto &r = ranges[chunk];
				data->frame_offset = r.offset;
				data->frame_length = r.length;
				data->raw_size = r.raw_size;
				if (r.footer_length) {
					data->footer = read(r.footer_offset, r.footer_length);
				}
				if (ranges.size() > 1) {
					data->label = "chunk " + std::to_string(chunk) + " of " + archive_path;
				}
			} else {
				if (chunked) {
					throw openzl_bridge::Error(
					    "openzl_bridge: " + archive_path + " is a chunked archive (" + std::to_string(ranges.size()) +
					    " independent parquet chunks), which can't be a single parquet file. Read it with "
					    "read_openzl(), or write it out with COPY (SELECT * FROM read_openzl('...')) TO "
					    "'out.parquet'.");
				}
				data->frame_offset = 0;
				data->frame_length = static_cast<uint64_t>(size);
			}
		} catch (const openzl_bridge::Error &e) {
			throw IOException("OpenzlFileSystem: %s", e.what());
		}
		data->src = std::move(src);
		entry.chunk = data;
		entry.size = size;
		entry.mtime = mtime;
	}
	return make_uniq<OpenzlFileHandle>(*this, path, flags, std::move(data));
}

void OpenzlFileHandle::Close() {
	if (!write_buffer || closed) {
		return;
	}
	closed = true;
	auto &fs = file_system.Cast<OpenzlFileSystem>();
	auto drop_dest = [&]() {
		if (dest) {
			try {
				dest->Close();
			} catch (...) {
			}
			dest.reset();
		}
		try {
			fs.parent.TryRemoveFile(dest_path);
		} catch (...) {
		}
	};
	string compressed;
	bool bundled = false;
	if (write_settings.container_version == 3) {
		// Container version 3: one frame per parquet column (see openzl_columns.hpp); anything that can't be split
		// (not parquet, encrypted, ...) is stored as one frame below.
		openzl_bridge::ColumnSplit split;
		if (openzl_bridge::SplitParquetColumns(*write_buffer, split, write_settings.column_frame_bytes)) {
			// Checked before the try below: a column the serial graph must take but can't (MinGW, FLOAT/DOUBLE, a frame
			// format older than 24) is an error, not a fall back to the single parquet-graph frame that crashes there.
			try {
				for (size_t c = 0; c < split.minis.size(); c++) {
					openzl_bridge::ColumnUsesSerialGraph(split.has_dictionary[c], split.has_float[c],
					                                     write_settings.graph.format_version);
				}
			} catch (const openzl_bridge::Error &e) {
				drop_dest();
				throw IOException("OpenzlFileSystem: cannot write \"%s\": %s", GetPath(), e.what());
			}
			try {
				size_t threads = write_settings.compress_threads;
				if (threads == 0) {
					threads = std::max<size_t>(1, std::min<size_t>(4, std::thread::hardware_concurrency()));
				}
				compressed = openzl_bridge::CompressColumnsToBundle(
				    split, threads, [&](const string &mini, bool has_dictionary, bool has_float) {
					    // A column with dictionary pages (or, on MinGW, floating-point values) compresses with the
					    // serial graph instead of sending the whole file down the generic path.
					    auto graph = write_settings.graph;
					    if (openzl_bridge::ColumnUsesSerialGraph(has_dictionary, has_float, graph.format_version)) {
						    graph.profile = "serial";
					    }
					    return openzl_bridge::CompressParquetBytesToString(
					        mini, string(), write_settings.compression_level, write_settings.max_compress_bytes, graph);
				    });
				bundled = true;
			} catch (const openzl_bridge::Error &) {
				// fall through to a single frame
			}
		}
	}
	try {
		try {
			if (!bundled) {
				compressed = openzl_bridge::CompressParquetBytesToString(
				    *write_buffer, string(), write_settings.compression_level, write_settings.max_compress_bytes,
				    write_settings.graph);
			}
		} catch (const openzl_bridge::Error &) {
			// Hosts write some small side files that are not canonical parquet (DuckLake's delete files): store those
			// with the generic graph rather than failing the write. A LARGE non-canonical file is still an error --
			// silently storing it generically would cost most of OpenZL's gain and hide a misconfiguration.
			constexpr size_t kSmallFallbackBytes = 64000000ULL;
			if (write_settings.graph.profile == "serial" || write_buffer->size() > kSmallFallbackBytes) {
				throw;
			}
			auto generic = write_settings.graph;
			generic.profile = "serial";
			generic.parquet_chunk_bytes = 0;
			compressed = openzl_bridge::CompressParquetBytesToString(
			    *write_buffer, string(), write_settings.compression_level, write_settings.max_compress_bytes, generic);
		}
	} catch (const openzl_bridge::Error &e) {
		drop_dest();
		throw IOException(
		    "OpenzlFileSystem: cannot write \"%s\": %s (files written through openzl:// must be canonical "
		    "parquet -- uncompressed, plain-encoded, no dictionary -- unless SET openzl_profile = 'serial')",
		    GetPath(), e.what());
	}
	if (write_settings.container_version >= 2) {
		// A single-chunk version-2 (or 3) container: the parquet footer stays readable without decompressing (DuckLake
		// and read_parquet read footers far more often than data). Non-parquet side files stay plain frames.
		auto footer = openzl_bridge::ParquetFooter(*write_buffer);
		if (!footer.empty()) {
			struct StringSink : openzl_bridge::ByteSink {
				explicit StringSink(string &out) : out(out) {
				}
				void Write(const char *data, size_t n) override {
					out.append(data, n);
				}
				void Close() override {
				}
				void Abort() override {
				}
				string &out;
			};
			string container;
			openzl_bridge::ChunkedArchiveWriter writer(GetPath(), [&container]() {
				return std::unique_ptr<openzl_bridge::ByteSink>(new StringSink(container));
			});
			writer.SetContainerVersion(write_settings.container_version);
			writer.Append(compressed, write_buffer->size(), footer);
			writer.Finish();
			compressed = std::move(container);
		}
	}
	write_buffer.reset();
	try {
		dest->Write(&compressed[0], compressed.size());
		dest->Sync();
		dest->Close();
		dest.reset();
		if (dest_path != real_path) {
			fs.parent.MoveFile(dest_path, real_path);
		}
	} catch (std::exception &e) {
		drop_dest();
		throw IOException("OpenzlFileSystem: cannot write the finished archive to \"%s\": %s", real_path, e.what());
	}
}

void OpenzlFileSystem::Read(FileHandle &handle, void *buffer, int64_t nr_bytes, idx_t location) {
	handle.Cast<OpenzlFileHandle>().ReadAt(static_cast<char *>(buffer), static_cast<uint64_t>(nr_bytes), location);
}

int64_t OpenzlFileSystem::Read(FileHandle &handle, void *buffer, int64_t nr_bytes) {
	auto &h = handle.Cast<OpenzlFileHandle>();
	const uint64_t size = h.Size();
	idx_t remaining = size > h.position ? size - h.position : 0;
	idx_t to_read = std::min<idx_t>(remaining, static_cast<idx_t>(nr_bytes));
	if (to_read > 0) {
		h.ReadAt(static_cast<char *>(buffer), to_read, h.position);
		h.position += to_read;
	}
	return static_cast<int64_t>(to_read);
}

void OpenzlFileSystem::Write(FileHandle &handle, void *buffer, int64_t nr_bytes, idx_t location) {
	auto &h = handle.Cast<OpenzlFileHandle>();
	if (!h.write_buffer) {
		throw IOException("OpenzlFileSystem: \"%s\" was not opened for writing", handle.GetPath());
	}
	if (location + nr_bytes > h.write_buffer->size()) {
		h.write_buffer->resize(location + static_cast<idx_t>(nr_bytes));
	}
	memcpy(&(*h.write_buffer)[location], buffer, static_cast<size_t>(nr_bytes));
}

int64_t OpenzlFileSystem::Write(FileHandle &handle, void *buffer, int64_t nr_bytes) {
	auto &h = handle.Cast<OpenzlFileHandle>();
	Write(handle, buffer, nr_bytes, h.position);
	h.position += static_cast<idx_t>(nr_bytes);
	return nr_bytes;
}

void OpenzlFileSystem::Truncate(FileHandle &handle, int64_t new_size) {
	auto &h = handle.Cast<OpenzlFileHandle>();
	if (!h.write_buffer) {
		throw IOException("OpenzlFileSystem: \"%s\" was not opened for writing", handle.GetPath());
	}
	h.write_buffer->resize(static_cast<size_t>(new_size));
}

void OpenzlFileSystem::CreateDirectory(const string &directory, optional_ptr<FileOpener> opener) {
	parent.CreateDirectory(StripScheme(directory), opener);
}

bool OpenzlFileSystem::DirectoryExists(const string &directory, optional_ptr<FileOpener> opener) {
	return CanHandleFile(directory) && parent.DirectoryExists(StripScheme(directory), opener);
}

void OpenzlFileSystem::RemoveDirectory(const string &directory, optional_ptr<FileOpener> opener) {
	parent.RemoveDirectory(StripScheme(directory), opener);
}

void OpenzlFileSystem::MoveFile(const string &source, const string &target, optional_ptr<FileOpener> opener) {
	parent.MoveFile(CanHandleFile(source) ? StripScheme(source) : source,
	                CanHandleFile(target) ? StripScheme(target) : target, opener);
}

bool OpenzlFileSystem::ListFiles(const string &directory, const std::function<void(const string &, bool)> &callback,
                                 FileOpener *opener) {
	return parent.ListFiles(StripScheme(directory), callback, opener);
}

int64_t OpenzlFileSystem::GetFileSize(FileHandle &handle) {
	return static_cast<int64_t>(handle.Cast<OpenzlFileHandle>().Size());
}

timestamp_t OpenzlFileSystem::GetLastModifiedTime(FileHandle &handle) {
	return Timestamp::GetCurrentTimestamp();
}

void OpenzlFileSystem::Seek(FileHandle &handle, idx_t location) {
	handle.Cast<OpenzlFileHandle>().position = location;
}

void OpenzlFileSystem::Reset(FileHandle &handle) {
	handle.Cast<OpenzlFileHandle>().position = 0;
}

idx_t OpenzlFileSystem::SeekPosition(FileHandle &handle) {
	return handle.Cast<OpenzlFileHandle>().position;
}

bool OpenzlFileSystem::FileExists(const string &filename, optional_ptr<FileOpener> opener) {
	if (!CanHandleFile(filename)) {
		return false;
	}
	// Cheap existence check on the real archive, without paying for a full
	// decompress -- OpenFile() (called for the real read) will surface a
	// clear decompression error separately if the archive is corrupt.
	string archive_path = StripScheme(filename);
	idx_t chunk = 0;
	SplitChunkSuffix(StripScheme(filename), archive_path, chunk);
	// A directory also opens fine as an ifstream on Linux, so check for a regular file explicitly.
	return parent.FileExists(archive_path, opener);
}

bool OpenzlFileSystem::TryRemoveFile(const string &filename, optional_ptr<FileOpener> opener) {
	if (!CanHandleFile(filename)) {
		return false;
	}
	string archive_path = StripScheme(filename);
	idx_t chunk = 0;
	if (SplitChunkSuffix(archive_path, archive_path, chunk)) {
		throw IOException(
		    "OpenzlFileSystem: cannot remove \"%s\": it is one chunk of a multi-chunk archive; remove the "
		    "whole archive instead",
		    filename);
	}
	return parent.TryRemoveFile(archive_path, opener);
}

void OpenzlFileSystem::RemoveFile(const string &filename, optional_ptr<FileOpener> opener) {
	if (!TryRemoveFile(filename, opener)) {
		throw IOException("OpenzlFileSystem: could not remove \"%s\"", filename);
	}
}

vector<OpenFileInfo> OpenzlFileSystem::Glob(const string &path, FileOpener *opener) {
	// read_parquet() calls Glob() to expand its input before opening files. The archive part may itself be a
	// glob (openzl://dir/*.zl, openzl://s3://bucket/*.zl), expanded by DuckDB's own file system; then every
	// plain archive expands to itself and every multi-chunk archive to one "<path>#chunk=N" per chunk (each
	// decompressed independently on open, so memory is bounded by the chunk size, not the table size).
	string archive_path = StripScheme(path);
	idx_t chunk = 0;
	if (SplitChunkSuffix(archive_path, archive_path, chunk)) {
		return {OpenFileInfo(path)};
	}
	vector<string> archives;
	if (FileSystem::HasGlob(archive_path)) {
		for (auto &f : parent.Glob(archive_path, opener)) {
			archives.push_back(f.path);
		}
	} else {
		archives.push_back(archive_path);
	}
	vector<OpenFileInfo> result;
	for (auto &archive : archives) {
		const string zl_path = SCHEME + archive;
		std::vector<openzl_bridge::ChunkRange> ranges;
		bool chunked = false;
		if (parent.FileExists(archive, opener)) {
			auto src = parent.OpenFile(archive, FileFlags::FILE_FLAGS_READ, opener);
			auto read = [&](uint64_t offset, uint64_t length) {
				string buf(length, '\0');
				if (length) {
					src->Read(&buf[0], length, offset);
				}
				return buf;
			};
			try {
				chunked = openzl_bridge::ReadContainerIndex(src->GetFileSize(), read, ranges, archive);
			} catch (const openzl_bridge::Error &e) {
				throw IOException("OpenzlFileSystem: %s", e.what());
			}
		}
		// Tell the parquet reader each version-2 chunk's footer size: it then reads exactly the stored footer
		// instead of prefetching a guessed tail (up to 256KB) that would reach into the compressed data.
		auto with_footer = [](string p, const openzl_bridge::ChunkRange &r) {
			OpenFileInfo info(std::move(p));
			if (r.footer_length > 8) {
				info.extended_info = make_shared_ptr<ExtendedOpenFileInfo>();
				info.extended_info->options["footer_size"] = Value::UBIGINT(r.footer_length - 8);
			}
			return info;
		};
		if (chunked && ranges.size() > 1) {
			for (idx_t i = 0; i < ranges.size(); i++) {
				result.push_back(with_footer(zl_path + "#chunk=" + std::to_string(i), ranges[i]));
			}
		} else if (chunked) {
			result.push_back(with_footer(zl_path, ranges[0]));
		} else {
			result.emplace_back(zl_path);
		}
	}
	return result;
}

// ---- OpenzlBufferFileSystem: writable in-memory staging buffers ----

OpenzlBufferFileHandle::OpenzlBufferFileHandle(FileSystem &file_system, string path, FileOpenFlags flags,
                                               std::shared_ptr<string> buffer_p)
    : FileHandle(file_system, std::move(path), flags), buffer(std::move(buffer_p)) {
}

std::mutex &OpenzlBufferFileSystem::Mutex() {
	static std::mutex mutex;
	return mutex;
}

std::unordered_map<string, std::shared_ptr<string>> &OpenzlBufferFileSystem::Buffers() {
	static std::unordered_map<string, std::shared_ptr<string>> buffers;
	return buffers;
}

string OpenzlBufferFileSystem::GenerateUniquePath() {
	static std::atomic<uint64_t> counter {0};
	return string(BUFFER_SCHEME) + std::to_string(counter.fetch_add(1, std::memory_order_relaxed));
}

size_t OpenzlBufferFileSystem::PeekSize(const string &path) {
	std::lock_guard<std::mutex> lock(Mutex());
	auto it = Buffers().find(path);
	return it == Buffers().end() ? 0 : it->second->size();
}

string OpenzlBufferFileSystem::TakeBuffer(const string &path) {
	std::lock_guard<std::mutex> lock(Mutex());
	auto it = Buffers().find(path);
	if (it == Buffers().end()) {
		throw InternalException("OpenzlBufferFileSystem: no buffer registered for \"%s\"", path);
	}
	string result = std::move(*it->second);
	Buffers().erase(it);
	return result;
}

bool OpenzlBufferFileSystem::CanHandleFile(const string &fpath) {
	return fpath.compare(0, BUFFER_SCHEME_LEN, BUFFER_SCHEME) == 0;
}

unique_ptr<FileHandle> OpenzlBufferFileSystem::OpenFile(const string &path, FileOpenFlags flags,
                                                        optional_ptr<FileOpener> opener) {
	std::shared_ptr<string> buffer;
	{
		std::lock_guard<std::mutex> lock(Mutex());
		auto &buffers = Buffers();
		auto it = buffers.find(path);
		if (it != buffers.end()) {
			buffer = it->second;
		} else {
			buffer = std::make_shared<string>();
			buffers.emplace(path, buffer);
		}
	}
	return make_uniq<OpenzlBufferFileHandle>(*this, path, flags, std::move(buffer));
}

void OpenzlBufferFileSystem::Write(FileHandle &handle, void *buffer, int64_t nr_bytes, idx_t location) {
	auto &h = handle.Cast<OpenzlBufferFileHandle>();
	if (location + nr_bytes > h.buffer->size()) {
		h.buffer->resize(location + nr_bytes);
	}
	memcpy(&(*h.buffer)[location], buffer, static_cast<size_t>(nr_bytes));
}

int64_t OpenzlBufferFileSystem::Write(FileHandle &handle, void *buffer, int64_t nr_bytes) {
	auto &h = handle.Cast<OpenzlBufferFileHandle>();
	Write(handle, buffer, nr_bytes, h.position);
	h.position += nr_bytes;
	return nr_bytes;
}

void OpenzlBufferFileSystem::Read(FileHandle &handle, void *buffer, int64_t nr_bytes, idx_t location) {
	auto &h = handle.Cast<OpenzlBufferFileHandle>();
	if (location + nr_bytes > h.buffer->size()) {
		throw IOException("OpenzlBufferFileSystem: attempted to read past the end of buffer \"%s\"", handle.GetPath());
	}
	memcpy(buffer, h.buffer->data() + location, static_cast<size_t>(nr_bytes));
}

int64_t OpenzlBufferFileSystem::Read(FileHandle &handle, void *buffer, int64_t nr_bytes) {
	auto &h = handle.Cast<OpenzlBufferFileHandle>();
	idx_t remaining = h.buffer->size() > h.position ? h.buffer->size() - h.position : 0;
	idx_t to_read = std::min<idx_t>(remaining, static_cast<idx_t>(nr_bytes));
	if (to_read > 0) {
		memcpy(buffer, h.buffer->data() + h.position, to_read);
		h.position += to_read;
	}
	return static_cast<int64_t>(to_read);
}

int64_t OpenzlBufferFileSystem::GetFileSize(FileHandle &handle) {
	return static_cast<int64_t>(handle.Cast<OpenzlBufferFileHandle>().buffer->size());
}

timestamp_t OpenzlBufferFileSystem::GetLastModifiedTime(FileHandle &handle) {
	return Timestamp::GetCurrentTimestamp();
}

void OpenzlBufferFileSystem::Truncate(FileHandle &handle, int64_t new_size) {
	handle.Cast<OpenzlBufferFileHandle>().buffer->resize(static_cast<size_t>(new_size));
}

void OpenzlBufferFileSystem::Seek(FileHandle &handle, idx_t location) {
	handle.Cast<OpenzlBufferFileHandle>().position = location;
}

void OpenzlBufferFileSystem::Reset(FileHandle &handle) {
	handle.Cast<OpenzlBufferFileHandle>().position = 0;
}

idx_t OpenzlBufferFileSystem::SeekPosition(FileHandle &handle) {
	return handle.Cast<OpenzlBufferFileHandle>().position;
}

bool OpenzlBufferFileSystem::FileExists(const string &filename, optional_ptr<FileOpener> opener) {
	if (!CanHandleFile(filename)) {
		return false;
	}
	std::lock_guard<std::mutex> lock(Mutex());
	return Buffers().find(filename) != Buffers().end();
}

} // namespace duckdb
