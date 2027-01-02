// Copyright (c) 2026.
//
// A virtual DuckDB filesystem for the "openzl://" scheme: opening
// "openzl://<path-to-archive>.zl" decompresses that archive into memory
// (openzl_bridge::DecompressToBuffer) and serves reads directly from that
// buffer -- no intermediate .parquet file ever touches disk. This is what
// read_openzl() is built on; see openzl_extension.cpp.
//
// Registered the same way extensions like httpfs register "s3://"/"https://":
// FileSystem::RegisterSubSystem on the database's top-level (virtual)
// filesystem, which dispatches to us by CanHandleFile/prefix match.
#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include "duckdb/common/file_system.hpp"

#include "openzl_bridge.hpp"
#include "openzl_columns.hpp"

namespace duckdb {

// How a file opened for WRITING through openzl:// is compressed when it is closed (taken from the openzl_* settings
// when the file is opened).
struct OpenzlWriteSettings {
	int compression_level = openzl_bridge::kDefaultCompressionLevel;
	size_t max_compress_bytes = openzl_bridge::kDefaultMaxCompressBytes;
	openzl_bridge::GraphOptions graph;
	int container_version = openzl_bridge::kDefaultContainerVersion;
	// Container version 3: how many columns compress at once (openzl_compress_threads; 0 = automatic).
	size_t compress_threads = 0;
	// Container version 3: bytes per column frame (openzl_column_frame_bytes; 0 = the whole file).
	size_t column_frame_bytes = openzl_bridge::kDefaultColumnFrameBytes;
};

// One archive chunk (or a whole single-frame archive) as a readable parquet file, shared by every handle
// open on it (DuckDB opens one per scan thread). Decompressed lazily: a container-version-2 chunk carries its
// parquet footer, so DuckDB can read the metadata -- and skip the chunk entirely when its statistics rule it
// out -- without paying for decompression.
struct OpenzlArchiveHeads; // remote chunk-header prefetch shared by an archive's chunks (openzl_file_system.cpp)

struct OpenzlChunkData {
	std::mutex lock;
	// Kept open until the chunk is decompressed (then released).
	// (shared: a remote archive's header prefetch keeps fetching through it; see OpenzlArchiveHeads)
	std::shared_ptr<FileHandle> src;
	uint64_t frame_offset = 0;
	uint64_t frame_length = 0;
	// Decompressed size; 0 if unknown before decompression (container version 1 / single frame).
	uint64_t raw_size = 0;
	// The stored parquet tail (version 2), served for reads at offsets >= raw_size - footer.size().
	string footer;
	string label;
	std::shared_ptr<const string> data;
	// The archive is on remote storage (s3://, https://, ...): each read is a round trip, so the bundle probe reads
	// ahead and one read's missing column frames are fetched in parallel.
	bool remote = false;
	// Remote chunks of a multi-chunk archive: the archive's shared header prefetch, and this chunk's index in it.
	std::shared_ptr<OpenzlArchiveHeads> heads;
	size_t chunk_index = 0;

	// Container version 3: the chunk may be a column bundle (openzl_columns.hpp). Probed on the first data read;
	// then each column decompresses on its own, the first time a read touches it.
	bool probed = false;
	struct Bundle;
	std::shared_ptr<Bundle> bundle;

	uint64_t Size();
	const string &Data();
	// True if this chunk is a column bundle (probing it on first call).
	bool IsBundle();
	void ReadBundle(char *out, uint64_t n, uint64_t location);
	// Fetches and decompresses column (mini) `column` of the bundle if no other read has; returns it. Remote with
	// `ahead`: fetches the same field's next frames with it and starts the next chunk's (see LoadColumn); a reader
	// that plans its own fetches (the native scan) passes false.
	std::shared_ptr<const openzl_bridge::Bytes> LoadColumn(size_t column, bool ahead = true);
	// Remote: fetches and decompresses several columns (minis) at once (with read-ahead as LoadColumn's `ahead`).
	// Frames that lie close together in the archive come in one range, and every range in parallel parts (see
	// ReadBundle). Without `decompress`, the frames are kept compressed for a later LoadColumn (fetching ahead of use).
	void LoadColumns(const std::vector<size_t> &columns, bool ahead = true, bool decompress = true);
	// Decompresses `frame` as column `column` and keeps it (the caller holds that column's lock).
	std::shared_ptr<const openzl_bridge::Bytes> StoreColumn(size_t column, const string &frame);
	// After IsBundle() returned true: the bundle's index (its columns, raw pieces and stored footer).
	const openzl_bridge::BundleIndex &GetBundleIndex();
	// LoadColumn without `ahead`, and the chunk doesn't keep the column (for a reader that keeps it itself, the native
	// scan).
	std::shared_ptr<const openzl_bridge::Bytes> TakeColumn(size_t column);
	// Drops the compressed frames fetched ahead of use that no read has taken.
	void DropReadAhead();
	// Decompressed bytes this chunk holds (whole chunk or columns), for the cross-query cache.
	uint64_t CachedBytes();
};

class OpenzlFileHandle : public FileHandle {
public:
	OpenzlFileHandle(FileSystem &file_system, string path, FileOpenFlags flags, std::shared_ptr<OpenzlChunkData> chunk);

	// Read handles: nothing to do. Write handles: OpenZL-compresses everything written and moves the archive into place
	// (see OpenzlFileSystem::OpenFile). Throws if the bytes can't be compressed (e.g. non-canonical parquet).
	void Close() override;

	// Read mode: the chunk this handle reads (shared, see OpenzlChunkData).
	std::shared_ptr<OpenzlChunkData> chunk;
	idx_t position = 0;

	// Write mode only (null for read handles): the file's uncompressed bytes so far, the archive's real path, and how
	// to compress them on Close().
	std::shared_ptr<string> write_buffer;
	string real_path;
	// Write mode: the destination, opened through DuckDB's file layer at OpenFile time (when the FileOpener --
	// e.g. S3 credentials -- is at hand). For a local path it is a sibling temp file renamed into place on Close.
	unique_ptr<FileHandle> dest;
	string dest_path;
	OpenzlWriteSettings write_settings;
	bool closed = false;

	uint64_t Size() const {
		return write_buffer ? write_buffer->size() : chunk->Size();
	}
	// Copies [location, location + n) of the (decompressed) file into `out`.
	void ReadAt(char *out, uint64_t n, uint64_t location);
};

// Process-wide count of chunk decompressions (reads served by a stored footer or the cache don't count).
uint64_t OpenzlDecompressedChunks();
// Counts a frame decompressed outside the file system (the native scan's column frames).
void OpenzlCountDecompressedFrame();
// Process-wide count of files of multi-file scans (DuckLake tables) read with the native scan.
uint64_t OpenzlNativeScanFiles();
void OpenzlCountNativeScanFile();
// Runs `task` on the remote fetch pool's threads, without waiting for it. `task` must not throw.
void OpenzlSubmitFetch(std::function<void()> task);
// The cross-query cache's LRU for objects other than chunks (the native scan's decompressed column frames): keeps
// `object` alive as most recently used, accounted at `bytes`. No-op when the cache is off.
void OpenzlCacheTouch(const std::shared_ptr<const void> &object, uint64_t bytes);
bool OpenzlCacheEnabled();
// Cross-query cache of decompressed chunks, most recently used kept, up to `bytes` (0 = off, the default).
void OpenzlSetCacheBytes(uint64_t bytes);

class OpenzlFileSystem : public FileSystem {
public:
	// `parent` is the database's own (virtual) file system: archives are read and written through it, so
	// openzl:// wraps any path DuckDB can open -- local, s3://, https://, ...
	explicit OpenzlFileSystem(FileSystem &parent) : parent(parent) {
	}
	FileSystem &parent;

	std::string GetName() const override {
		return "OpenzlFileSystem";
	}

	bool CanHandleFile(const string &fpath) override;

	unique_ptr<FileHandle> OpenFile(const string &path, FileOpenFlags flags,
	                                optional_ptr<FileOpener> opener = nullptr) override;

	void Read(FileHandle &handle, void *buffer, int64_t nr_bytes, idx_t location) override;
	int64_t Read(FileHandle &handle, void *buffer, int64_t nr_bytes) override;
	// Writing: a file opened for writing is buffered in memory and OpenZL-compressed on Close() (so DuckLake, COPY ...
	// TO 'openzl://...' etc. can write straight into archives). The bytes must be canonical parquet unless the
	// openzl_profile setting is 'serial'.
	void Write(FileHandle &handle, void *buffer, int64_t nr_bytes, idx_t location) override;
	int64_t Write(FileHandle &handle, void *buffer, int64_t nr_bytes) override;
	void Truncate(FileHandle &handle, int64_t new_size) override;
	void FileSync(FileHandle &handle) override {
	}
	void CreateDirectory(const string &directory, optional_ptr<FileOpener> opener = nullptr) override;
	bool DirectoryExists(const string &directory, optional_ptr<FileOpener> opener = nullptr) override;
	void RemoveDirectory(const string &directory, optional_ptr<FileOpener> opener = nullptr) override;
	void MoveFile(const string &source, const string &target, optional_ptr<FileOpener> opener = nullptr) override;
	bool ListFiles(const string &directory, const std::function<void(const string &, bool)> &callback,
	               FileOpener *opener = nullptr) override;

	int64_t GetFileSize(FileHandle &handle) override;
	// The buffer is decompressed fresh whenever no handle is holding one, so
	// there's no on-disk staleness to report: this (and GetVersionTag() below)
	// just report "always current" rather than tracking the archive's mtime.
	timestamp_t GetLastModifiedTime(FileHandle &handle) override;
	string GetVersionTag(FileHandle &handle) override {
		return string();
	}
	void Seek(FileHandle &handle, idx_t location) override;
	void Reset(FileHandle &handle) override;
	idx_t SeekPosition(FileHandle &handle) override;
	bool CanSeek() override {
		return true;
	}
	// A decompressed-in-memory buffer has no seek penalty -- at least as
	// cheap as a real on-disk file, unlike e.g. a network file.
	bool OnDiskFile(FileHandle &handle) override {
		return true;
	}

	bool FileExists(const string &filename, optional_ptr<FileOpener> opener = nullptr) override;
	// Deletes the archive file (DuckLake's cleanup_old_files / expire_snapshots delete data files through the
	// filesystem that owns their path). A "<archive>#chunk=N" path names only part of a file, so it can't be removed.
	void RemoveFile(const string &filename, optional_ptr<FileOpener> opener = nullptr) override;
	bool TryRemoveFile(const string &filename, optional_ptr<FileOpener> opener = nullptr) override;
	vector<OpenFileInfo> Glob(const string &path, FileOpener *opener = nullptr) override;

	// Strips the "openzl://" prefix to recover the real path to the .zl
	// archive on the actual filesystem.
	static string StripScheme(const string &fpath);
};

// A writable, in-memory-only filesystem for the "openzl-buffer://" scheme:
// used as the staging target for COPY ... FORMAT OPENZL's IN_MEMORY option,
// so DuckDB's own parquet writer (which opens its output via
// FileSystem::GetFileSystem(context) -- the database's normal dispatching
// filesystem -- same as any real file) writes the canonical parquet bytes
// straight into a std::string instead of a temp file on disk. Nothing about
// the parquet writer needs to change: it just thinks it opened a file.
//
// Buffers are held in a process-wide registry keyed by path (there's no
// FileHandle-level way for the caller that chose the path to get the bytes
// back later -- copy_to_finalize only has the path string, not our
// FileHandle object) until explicitly reclaimed via TakeBuffer(), which the
// OPENZL copy function's finalize step calls once parquet's own writer has
// closed the file. GenerateUniquePath() ensures concurrent COPYs (even
// across connections) never collide on the same key.
class OpenzlBufferFileHandle : public FileHandle {
public:
	OpenzlBufferFileHandle(FileSystem &file_system, string path, FileOpenFlags flags, std::shared_ptr<string> buffer);

	void Close() override {
	}

	// Points at the same object held in OpenzlBufferFileSystem's registry
	// (keyed by path), so writes here are what TakeBuffer() sees after this
	// handle is closed and destroyed.
	std::shared_ptr<string> buffer;
	idx_t position = 0;
};

class OpenzlBufferFileSystem : public FileSystem {
public:
	std::string GetName() const override {
		return "OpenzlBufferFileSystem";
	}

	bool CanHandleFile(const string &fpath) override;

	unique_ptr<FileHandle> OpenFile(const string &path, FileOpenFlags flags,
	                                optional_ptr<FileOpener> opener = nullptr) override;

	void Write(FileHandle &handle, void *buffer, int64_t nr_bytes, idx_t location) override;
	int64_t Write(FileHandle &handle, void *buffer, int64_t nr_bytes) override;
	void Read(FileHandle &handle, void *buffer, int64_t nr_bytes, idx_t location) override;
	int64_t Read(FileHandle &handle, void *buffer, int64_t nr_bytes) override;

	int64_t GetFileSize(FileHandle &handle) override;
	timestamp_t GetLastModifiedTime(FileHandle &handle) override;
	void Truncate(FileHandle &handle, int64_t new_size) override;
	void Seek(FileHandle &handle, idx_t location) override;
	void Reset(FileHandle &handle) override;
	idx_t SeekPosition(FileHandle &handle) override;
	bool CanSeek() override {
		return true;
	}
	bool OnDiskFile(FileHandle &handle) override {
		return true;
	}
	void FileSync(FileHandle &handle) override {
	}

	bool FileExists(const string &filename, optional_ptr<FileOpener> opener = nullptr) override;

	// A fresh, never-before-used "openzl-buffer://..." path, for a caller
	// about to open+write a new staging buffer.
	static string GenerateUniquePath();
	// Removes and returns the accumulated bytes for `path`. Throws if no
	// such buffer exists (e.g. called twice, or before OpenFile was ever
	// called for it).
	static string TakeBuffer(const string &path);
	// Current size in bytes of the buffer at `path` (0 if none).
	static size_t PeekSize(const string &path);

private:
	static std::mutex &Mutex();
	static std::unordered_map<string, std::shared_ptr<string>> &Buffers();
};

} // namespace duckdb
