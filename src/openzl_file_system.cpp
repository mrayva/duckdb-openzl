#include "openzl_file_system.hpp"
#include "openzl_columns.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <list>
#include <map>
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

// Remote reads of a multi-chunk archive: every chunk's first data read probes its bundle header -- one round trip per
// chunk, before its frames can be fetched. The first probe in a window instead fetches the headers of the next
// kHeadPrefetchChunks chunks in parallel; each chunk takes its own (then dropped) when its probe comes.
struct OpenzlArchiveHeads {
	struct Slot {
		bool claimed = false;
		bool done = false;
		bool failed = false;
		// Taken by its chunk's probe. Stays claimed, so later windows of the same scan don't fetch it again; a probe
		// that finds its own chunk taken (a later query) resets the window.
		bool taken = false;
		string bytes;
	};
	std::mutex lock;
	std::condition_variable ready;
	std::vector<Slot> slots;
	// A handle for background refills (any chunk's source handle; opened for parallel access).
	std::shared_ptr<FileHandle> src;
	std::vector<std::pair<uint64_t, uint64_t>> spans; // per chunk: where its probe read starts, and how long it is
	uint64_t held_bytes = 0;                          // fetched but not yet taken

	// Cross-chunk frame prefetch (see PrefetchNextFrames): while a scan reads chunk N, the frames of the columns it
	// reads in chunk N+1 are fetched in the background and wait here, keyed by archive offset, until that chunk's
	// LoadColumn takes them.
	struct Ahead {
		size_t chunk;
		uint64_t leaf;
		uint64_t offset; // within the chunk
		uint64_t length;
		bool done = false;
		bool failed = false;
		string bytes;
	};
	std::vector<uint64_t> chunk_lengths;              // per chunk: its frame's length (spans[k].first is its offset)
	std::vector<string> footers;                      // per chunk: its parquet footer ("" = unknown: no prefetch)
	std::map<uint64_t, std::shared_ptr<Ahead>> ahead; // by archive offset of the frame
	std::deque<uint64_t> ahead_order;                 // insertion order, for eviction
	// (chunk, leaf) prefetched and not yet taken or evicted, and how far: queued or planning (a LoadColumn of that leaf
	// cancels it and reads the frame itself: waiting could cost a header round trip, and on a queued task could
	// deadlock the fetch pool) or planned (its frames are in `ahead`, fetched or in flight: a LoadColumn waits for
	// them).
	enum AheadState : uint8_t { QUEUED, PLANNING, PLANNED };
	std::map<std::pair<size_t, uint64_t>, AheadState> ahead_requested;
	uint64_t ahead_bytes = 0;
	// Per chunk: its parsed bundle index and column leaves, shared by the prefetches of all its columns (parsed once).
	struct Parsed {
		openzl_bridge::BundleIndex index;
		std::vector<uint64_t> leaves;
	};
	std::vector<std::shared_ptr<const Parsed>> parsed;
	std::vector<char> parsing; // a prefetch is parsing this chunk's header
	// One past the highest chunk a scan has started reading. Several scan threads read consecutive chunks at once,
	// so the chunk after the one starting is usually starting too: prefetches go to the first chunks past this.
	size_t frontier = 0;
};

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
	// front = most recent; each with the bytes it was last accounted at. Chunks of the file system and the native
	// scan's decompressed column frames share the budget.
	std::list<std::pair<std::shared_ptr<const void>, uint64_t>> order;
};
ChunkLru &Lru() {
	// Never destroyed: its chunks hold source file handles (see ArchiveCache).
	static auto *lru = new ChunkLru();
	return *lru;
}
void LruTrim(ChunkLru &lru) {
	while (lru.bytes > lru.budget && !lru.order.empty()) {
		lru.bytes -= lru.order.back().second;
		lru.order.pop_back();
	}
}
// With lru.lock held.
void LruTouchLocked(ChunkLru &lru, const std::shared_ptr<const void> &object, uint64_t bytes) {
	if (lru.budget == 0 || bytes == 0) {
		return;
	}
	for (auto it = lru.order.begin(); it != lru.order.end(); ++it) {
		if (it->first.get() == object.get()) {
			lru.bytes = lru.bytes - it->second + bytes;
			it->second = bytes;
			lru.order.splice(lru.order.begin(), lru.order, it);
			LruTrim(lru);
			return;
		}
	}
	lru.order.emplace_front(object, bytes);
	lru.bytes += bytes;
	LruTrim(lru);
}
void LruTouch(const std::shared_ptr<OpenzlChunkData> &chunk) {
	auto &lru = Lru();
	std::lock_guard<std::mutex> guard(lru.lock);
	if (lru.budget == 0) {
		return;
	}
	LruTouchLocked(lru, chunk, chunk->CachedBytes());
}

// One shared OpenzlChunkData per archive chunk, while any handle (or the LRU) holds it. Keyed by the
// archive's size + mtime too, so a rewritten archive is never served from stale state.
struct ArchiveCacheEntry {
	std::weak_ptr<OpenzlChunkData> chunk;
	int64_t size = -1;
	int64_t mtime = -1;
};
// The process-wide caches below are allocated once and never destroyed (like FetchPool): at exit their entries would
// otherwise be destroyed after other extensions' statics, and a cached remote archive holds an httpfs file handle
// whose destructor then waits on a mutex httpfs has already torn down (a hang at exit, seen under AddressSanitizer).
std::mutex &ArchiveCacheMutex() {
	static auto *m = new std::mutex();
	return *m;
}
std::unordered_map<string, ArchiveCacheEntry> &ArchiveCache() {
	static auto *cache = new std::unordered_map<string, ArchiveCacheEntry>();
	return *cache;
}

// One parsed container index per archive (keyed by path, size and mtime), shared by Glob() and every chunk open:
// opening the N chunks of a chunked archive then reads its index once instead of N times, which on remote storage
// is N x 3 round trips. The chunk footers of a version-2/3 archive sit together near its end, so they are read in
// one request too when they are dense enough (footers.size() == ranges.size() then; empty if not prefetched).
struct ArchiveIndex {
	int64_t size = -1;
	int64_t mtime = -1;
	bool chunked = false;
	std::vector<openzl_bridge::ChunkRange> ranges;
	std::vector<string> footers;
	// Remote multi-chunk archives: shared header prefetch (see OpenzlArchiveHeads).
	std::shared_ptr<OpenzlArchiveHeads> heads;
};
// Remote bundle probe (see IsBundle): bytes read from the start of a chunk beyond its parquet footer, which the
// bundle header carries as a raw piece. Covers the header tables of ~2000 column segments; a larger header takes one
// more read.
constexpr uint64_t kRemoteProbeSlackBytes = 64ULL << 10;
constexpr uint64_t kFooterPrefetchMaxSpan = 32ULL << 20;
// Remote header prefetch (OpenzlArchiveHeads): chunks per window, and most fetched-but-untaken bytes per archive. On a
// range server with 20ms per request, 8 matched 16 on scans (4: 12% slower) and cost a selective query (one chunk read)
// 7 small background requests instead of 15.
constexpr size_t kHeadPrefetchChunks = 8;
constexpr uint64_t kHeadPrefetchMaxHeldBytes = 4ULL << 20;
constexpr size_t kArchiveIndexCacheEntries = 256;
std::mutex &ArchiveIndexMutex() {
	static auto *m = new std::mutex();
	return *m;
}
std::unordered_map<string, std::shared_ptr<const ArchiveIndex>> &ArchiveIndexCache() {
	static auto *cache = new std::unordered_map<string, std::shared_ptr<const ArchiveIndex>>();
	return *cache;
}

// Runs work(i) for i in [0, n) on the remote fetch pool (defined below).
void RunFetches(size_t n, const std::function<void(size_t)> &work);
// Remote archives: bytes read from the end together with the head (see GetArchiveIndex).
constexpr uint64_t kRemoteTailBytes = 1ULL << 20;

// Reads (or returns the cached) index of `archive`, open as `src`. No lock is held during the reads.
std::shared_ptr<const ArchiveIndex> GetArchiveIndex(const string &archive, FileHandle &src, int64_t size,
                                                    int64_t mtime) {
	{
		std::lock_guard<std::mutex> lock(ArchiveIndexMutex());
		auto it = ArchiveIndexCache().find(archive);
		if (it != ArchiveIndexCache().end() && it->second->size == size && it->second->mtime == mtime) {
			return it->second;
		}
	}
	// Remote: the index reader's head, trailer, index and footer reads would be four round trips one after another.
	// Fetch the head and the archive's last kRemoteTailBytes (trailer, index and, usually, every chunk footer) at once,
	// and serve those reads from them.
	string head, tail;
	uint64_t tail_start = static_cast<uint64_t>(size);
	if (FileSystem::IsRemoteFile(archive) && size >= 24) {
		tail_start = static_cast<uint64_t>(size) - std::min<uint64_t>(static_cast<uint64_t>(size), kRemoteTailBytes);
		head.assign(8, '\0');
		tail.assign(static_cast<uint64_t>(size) - tail_start, '\0');
		RunFetches(2, [&](size_t i) {
			if (i == 0) {
				src.Read(&head[0], head.size(), 0);
			} else {
				src.Read(&tail[0], tail.size(), tail_start);
			}
		});
	}
	auto read = [&](uint64_t offset, uint64_t length) {
		if (!tail.empty() && offset >= tail_start && offset + length <= tail_start + tail.size()) {
			return tail.substr(offset - tail_start, length);
		}
		if (!head.empty() && offset + length <= head.size()) {
			return head.substr(offset, length);
		}
		string buf(length, '\0');
		if (length) {
			src.Read(&buf[0], length, offset);
		}
		return buf;
	};
	auto index = std::make_shared<ArchiveIndex>();
	index->size = size;
	index->mtime = mtime;
	try {
		index->chunked = openzl_bridge::ReadContainerIndex(static_cast<uint64_t>(size), read, index->ranges, archive);
	} catch (const openzl_bridge::Error &e) {
		throw IOException("OpenzlFileSystem: %s", e.what());
	}
	if (index->chunked && index->ranges.size() > 1) {
		uint64_t lo = UINT64_MAX, hi = 0, total = 0;
		bool all = true;
		for (auto &r : index->ranges) {
			if (!r.footer_length) {
				all = false;
				break;
			}
			lo = std::min(lo, r.footer_offset);
			hi = std::max(hi, r.footer_offset + r.footer_length);
			total += r.footer_length;
		}
		if (all && hi > lo && hi <= static_cast<uint64_t>(size) && hi - lo <= kFooterPrefetchMaxSpan &&
		    total * 2 >= hi - lo) {
			const string span = read(lo, hi - lo);
			for (auto &r : index->ranges) {
				index->footers.push_back(span.substr(r.footer_offset - lo, r.footer_length));
			}
		}
	}
	if (index->chunked && index->ranges.size() > 1 && FileSystem::IsRemoteFile(archive)) {
		index->heads = std::make_shared<OpenzlArchiveHeads>();
		index->heads->slots.resize(index->ranges.size());
		for (auto &r : index->ranges) {
			index->heads->spans.emplace_back(r.offset,
			                                 std::min<uint64_t>(r.length, r.footer_length + kRemoteProbeSlackBytes));
			index->heads->chunk_lengths.push_back(r.length);
		}
		index->heads->footers = index->footers;
		index->heads->parsed.resize(index->ranges.size());
		index->heads->parsing.resize(index->ranges.size());
		index->heads->footers.resize(index->ranges.size());
	}
	std::lock_guard<std::mutex> lock(ArchiveIndexMutex());
	auto &cache = ArchiveIndexCache();
	if (cache.size() >= kArchiveIndexCacheEntries) {
		cache.clear();
	}
	cache[archive] = index;
	return index;
}

// The source archive opened for reading. Column frames of one chunk are fetched concurrently (see ReadBundle), so
// ask for a handle that allows that -- as the parquet reader does for its own scans.
unique_ptr<FileHandle> OpenSource(FileSystem &parent, const string &archive, optional_ptr<FileOpener> opener) {
	auto flags = FileFlags::FILE_FLAGS_READ | FileFlags::FILE_FLAGS_PARALLEL_ACCESS;
	if (FileSystem::IsRemoteFile(archive)) {
		flags |= FileFlags::FILE_FLAGS_DIRECT_IO;
	}
	return parent.OpenFile(archive, flags, opener);
}
} // namespace

uint64_t OpenzlDecompressedChunks() {
	return g_decompressed_chunks.load();
}
void OpenzlCountDecompressedFrame() {
	g_decompressed_chunks++;
}
static std::atomic<uint64_t> g_native_scan_files {0};
uint64_t OpenzlNativeScanFiles() {
	return g_native_scan_files.load();
}
void OpenzlCountNativeScanFile() {
	g_native_scan_files++;
}

void OpenzlCacheTouch(const std::shared_ptr<const void> &object, uint64_t bytes) {
	auto &lru = Lru();
	std::lock_guard<std::mutex> guard(lru.lock);
	LruTouchLocked(lru, object, bytes);
}
bool OpenzlCacheEnabled() {
	auto &lru = Lru();
	std::lock_guard<std::mutex> guard(lru.lock);
	return lru.budget > 0;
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

namespace {
// Remote read-ahead (see LoadColumn): most bytes one request fetches for a column and its next frames.
constexpr uint64_t kReadAheadBytes = 8ULL << 20;
// Remote: threads fetching (and decompressing) the column frames of reads that touch several at once (see
// ReadBundle), shared by every scan. On a range server with 20ms per request a full scan of the NBBO day (2090 frames,
// 4 DuckDB threads) took 2.3s with 32 and 2.1s with 64 (7.7s fetching one frame at a time); idle threads cost nothing
// but address space, and each keeps an OpenZL decompression context once used.
constexpr size_t kRemoteFetchThreads = 64;

// Persistent threads for remote frame fetches: spawning threads for every read cost ~0.4s over a 2090-frame scan.
// Started on first use and never stopped (the threads sleep when idle; the pool outlives static destruction on purpose,
// so a late read can't find it gone).
class FetchPool {
public:
	static FetchPool &Get() {
		static FetchPool *pool = new FetchPool(kRemoteFetchThreads - 1);
		return *pool;
	}
	// Runs work(i) for i in [0, n): the calling thread takes part, the pool's threads take the rest. Rethrows the
	// first exception once every item has finished. The caller runs only this batch's items, never another's: those
	// may be remote reads (a scan's prefetch, say), and a scan thread that took one would wait out its round trip.
	void Run(size_t n, const std::function<void(size_t)> &work) {
		struct Batch {
			std::mutex lock;
			std::condition_variable done;
			size_t total;
			size_t pending;
			std::atomic<size_t> next {0};
			std::exception_ptr error;
		};
		auto batch = std::make_shared<Batch>();
		batch->total = n;
		batch->pending = n;
		// Claims and runs the batch's next item; false once none is left. `work` is only touched for a claimed item,
		// and Run returns only once every item has finished, so a pool thread that comes later leaves it alone.
		auto run_next = [batch, &work]() {
			const size_t i = batch->next.fetch_add(1);
			if (i >= batch->total) {
				return false;
			}
			std::exception_ptr error;
			try {
				work(i);
			} catch (...) {
				error = std::current_exception();
			}
			std::lock_guard<std::mutex> guard(batch->lock);
			if (error && !batch->error) {
				batch->error = error;
			}
			if (--batch->pending == 0) {
				batch->done.notify_all();
			}
			return true;
		};
		{
			std::lock_guard<std::mutex> guard(lock);
			for (size_t i = 1; i < n; i++) {
				queue.emplace_back([run_next]() { run_next(); });
			}
		}
		wake.notify_all();
		while (run_next()) {
		}
		std::unique_lock<std::mutex> guard(batch->lock);
		batch->done.wait(guard, [&]() { return batch->pending == 0; });
		if (batch->error) {
			std::rethrow_exception(batch->error);
		}
	}

	// Queues `task` for a pool thread without waiting for it. `task` must not throw.
	void Submit(std::function<void()> task) {
		{
			std::lock_guard<std::mutex> guard(lock);
			queue.push_back(std::move(task));
		}
		wake.notify_one();
	}

private:
	explicit FetchPool(size_t threads) {
		for (size_t t = 0; t < threads; t++) {
			std::thread([this]() { Worker(); }).detach();
		}
	}
	void Worker() {
		while (true) {
			std::function<void()> task;
			{
				std::unique_lock<std::mutex> guard(lock);
				wake.wait(guard, [&]() { return !queue.empty(); });
				task = std::move(queue.front());
				queue.pop_front();
			}
			task();
		}
	}
	std::mutex lock;
	std::condition_variable wake;
	std::deque<std::function<void()>> queue;
};
} // namespace

namespace {
// Fetches the headers of chunks `claimed` (already claimed) through `src` and publishes them. A failed fetch is marked
// so its chunk's probe reads it again itself (and reports the real error).
void FetchHeads(OpenzlArchiveHeads &heads, FileHandle &src, const std::vector<size_t> &claimed) {
	std::vector<string> got(claimed.size());
	std::vector<char> ok(claimed.size(), 0);
	FetchPool::Get().Run(claimed.size(), [&](size_t i) {
		try {
			got[i].assign(heads.spans[claimed[i]].second, '\0');
			src.Read(&got[i][0], got[i].size(), heads.spans[claimed[i]].first);
			ok[i] = 1;
		} catch (...) {
		}
	});
	std::lock_guard<std::mutex> guard(heads.lock);
	for (size_t i = 0; i < claimed.size(); i++) {
		auto &slot = heads.slots[claimed[i]];
		slot.done = true;
		slot.failed = !ok[i];
		slot.bytes = std::move(got[i]);
	}
	heads.ready.notify_all();
}

// Chunk `chunk`'s probe bytes (see OpenzlArchiveHeads), read through `src`. Claims the unclaimed chunks of the window
// starting at `chunk`, fetches the others in the background and waits only for this chunk's header (fetched here if
// it was unclaimed, else in flight or already there).
string TakeHead(const std::shared_ptr<OpenzlArchiveHeads> &heads_ptr, size_t chunk, FileHandle &src) {
	auto &heads = *heads_ptr;
	std::vector<size_t> claimed;
	bool own = false;
	std::shared_ptr<FileHandle> refill_src;
	{
		std::lock_guard<std::mutex> guard(heads.lock);
		const size_t end = std::min(heads.slots.size(), chunk + kHeadPrefetchChunks);
		if (heads.slots[chunk].taken) {
			for (size_t k = chunk; k < end; k++) {
				if (heads.slots[k].taken) {
					heads.slots[k] = OpenzlArchiveHeads::Slot();
				}
			}
		}
		for (size_t k = chunk; k < end; k++) {
			auto &slot = heads.slots[k];
			if (slot.claimed) {
				continue;
			}
			if (k != chunk && heads.held_bytes + heads.spans[k].second > kHeadPrefetchMaxHeldBytes) {
				break;
			}
			slot.claimed = true;
			heads.held_bytes += heads.spans[k].second;
			claimed.push_back(k);
			own = own || k == chunk;
		}
		refill_src = heads.src;
	}
	if (!claimed.empty()) {
		// This chunk's own header (if claimed here) is fetched now; the rest of the window in the background, so the
		// probe costs one request's latency, not a whole wave's.
		std::vector<size_t> rest(claimed.begin() + (own ? 1 : 0), claimed.end());
		if (!rest.empty()) {
			if (refill_src) {
				FetchPool::Get().Submit([heads_ptr, refill_src, rest]() { FetchHeads(*heads_ptr, *refill_src, rest); });
			} else {
				FetchHeads(heads, src, rest);
			}
		}
		if (own) {
			FetchHeads(heads, src, {chunk});
		}
	}
	string head;
	bool failed;
	{
		std::unique_lock<std::mutex> guard(heads.lock);
		auto &slot = heads.slots[chunk];
		heads.ready.wait(guard, [&]() { return slot.done; });
		failed = slot.failed;
		head = std::move(slot.bytes);
		slot.bytes = string();
		slot.taken = true;
		heads.held_bytes -= heads.spans[chunk].second;
	}
	if (failed) {
		head.assign(heads.spans[chunk].second, '\0');
		src.Read(&head[0], head.size(), heads.spans[chunk].first); // throws the real error
	}
	return head;
}
} // namespace

namespace {
void RunFetches(size_t n, const std::function<void(size_t)> &work) {
	FetchPool::Get().Run(n, work);
}
} // namespace

void OpenzlSubmitFetch(std::function<void()> task) {
	FetchPool::Get().Submit(std::move(task));
}

namespace {

// Remote: most bytes one request fetches. A longer read is cut into equal parts fetched in parallel: one connection
// to object storage delivers well under its bandwidth (S3: roughly 50-100MB/s per GET), so a scan reading 8MiB of
// one column in one request waited on one connection. About the size of a parquet row-group read.
constexpr uint64_t kRemotePartBytes = 2ULL << 20;
// Remote: two frames needed at once merge into one fetch when at most this many bytes (of frames nobody needs now)
// lie between them.
constexpr uint64_t kCoalesceGapBytes = 64ULL << 10;

// Reads [location, location + n) of a remote source into `out`, in parallel parts of at most kRemotePartBytes.
void ReadRemoteParts(FileHandle &src, char *out, uint64_t n, uint64_t location) {
	const uint64_t parts = n <= kRemotePartBytes ? 1 : (n + kRemotePartBytes - 1) / kRemotePartBytes;
	if (parts <= 1) {
		if (n) {
			src.Read(out, n, location);
		}
		return;
	}
	const uint64_t each = (n + parts - 1) / parts;
	FetchPool::Get().Run(parts, [&](size_t i) {
		const uint64_t start = i * each;
		if (start < n) {
			src.Read(out + start, std::min(each, n - start), location + start);
		}
	});
}
} // namespace

namespace {
// Cross-chunk frame prefetch: most bytes waiting per archive (fetched or in flight, not yet taken), and how far ahead.
constexpr uint64_t kFramePrefetchMaxHeldBytes = 32ULL << 20;
// Columns one read of a chunk may touch for the chunk to still prefetch the next chunks' frames. On a range server with
// 20ms per request, prefetching sped up one- and two-column scans by 7-15% and slowed a 30-column scan by 4%; merged
// into a few requests per chunk, it still left the 30-column scan no faster.
constexpr size_t kFramePrefetchMaxLeaves = 8;

// Drops the oldest finished prefetches until `need` more bytes fit; false if they don't (in-flight ones can't go).
// Caller holds heads.lock.
bool MakeAheadRoom(OpenzlArchiveHeads &heads, uint64_t need) {
	while (heads.ahead_bytes + need > kFramePrefetchMaxHeldBytes && !heads.ahead_order.empty()) {
		auto it = heads.ahead.find(heads.ahead_order.front());
		if (it == heads.ahead.end()) {
			heads.ahead_order.pop_front(); // already taken
			continue;
		}
		if (!it->second->done) {
			return false;
		}
		heads.ahead_bytes -= it->second->length;
		heads.ahead_requested.erase({it->second->chunk, it->second->leaf});
		heads.ahead.erase(it);
		heads.ahead_order.pop_front();
	}
	return heads.ahead_bytes + need <= kFramePrefetchMaxHeldBytes;
}

void PrefetchNextFrames(const std::shared_ptr<OpenzlArchiveHeads> &heads_ptr, size_t chunk,
                        std::vector<uint64_t> leaves_in);

// Chunks prefetched past the frontier (see OpenzlArchiveHeads::frontier).
constexpr size_t kFramePrefetchChunksAhead = 2;

// Chunk `chunk` starts reading `leaves`: prefetch those leaves' frames in the next chunks no scan has started yet.
void PrefetchAhead(const std::shared_ptr<OpenzlArchiveHeads> &heads_ptr, size_t chunk,
                   const std::vector<uint64_t> &leaves) {
	size_t first;
	{
		std::lock_guard<std::mutex> guard(heads_ptr->lock);
		heads_ptr->frontier = std::max(heads_ptr->frontier, chunk + 1);
		first = heads_ptr->frontier;
	}
	for (size_t k = 0; k < kFramePrefetchChunksAhead; k++) {
		PrefetchNextFrames(heads_ptr, first + k, leaves);
	}
}

// Fetches, in the background, chunk `chunk`'s frames of each parquet leaf in `leaves`: per leaf, the first run of them
// that one read covers (contiguous, up to kReadAheadBytes). Called when a scan starts reading those leaves in the chunk
// before, so the next chunk's frames are on their way while this one decompresses. A chunk the scan then skips costs
// bytes, not time. The leaves' runs merge across small gaps and come in parallel parts (one plan for several columns,
// not a request per column).
void PrefetchNextFrames(const std::shared_ptr<OpenzlArchiveHeads> &heads_ptr, size_t chunk,
                        std::vector<uint64_t> leaves_in) {
	auto &heads = *heads_ptr;
	std::shared_ptr<FileHandle> src;
	std::vector<uint64_t> queued;
	{
		std::lock_guard<std::mutex> guard(heads.lock);
		if (chunk >= heads.slots.size() || !heads.src || heads.footers[chunk].empty()) {
			return;
		}
		for (auto leaf : leaves_in) {
			if (heads.ahead_requested.emplace(std::make_pair(chunk, leaf), OpenzlArchiveHeads::QUEUED).second) {
				queued.push_back(leaf);
			}
		}
		if (queued.empty()) {
			return;
		}
		src = heads.src;
	}
	FetchPool::Get().Submit([heads_ptr, src, chunk, queued]() {
		auto &heads = *heads_ptr;
		const uint64_t chunk_offset = heads.spans[chunk].first;
		// Leaves still ours (not cancelled by the chunk reading them itself).
		std::vector<uint64_t> mine;
		auto forget = [&]() {
			std::lock_guard<std::mutex> guard(heads.lock);
			for (auto leaf : mine) {
				heads.ahead_requested.erase({chunk, leaf});
			}
			heads.ready.notify_all();
		};
		{
			std::lock_guard<std::mutex> guard(heads.lock);
			for (auto leaf : queued) {
				auto r = heads.ahead_requested.find({chunk, leaf});
				if (r != heads.ahead_requested.end() && r->second == OpenzlArchiveHeads::QUEUED) {
					r->second = OpenzlArchiveHeads::PLANNING;
					mine.push_back(leaf);
				}
			}
			if (mine.empty()) {
				return; // cancelled: the chunk got there first
			}
		}
		struct Run {
			uint64_t leaf;
			uint64_t start, end;
			std::vector<uint64_t> offsets;
			std::vector<std::shared_ptr<OpenzlArchiveHeads::Ahead>> entries;
		};
		std::vector<Run> runs;
		try {
			// The chunk's bundle index, parsed once for all its columns' prefetches: from its prefetched probe bytes
			// if they are there, else from a read of our own.
			std::shared_ptr<const OpenzlArchiveHeads::Parsed> parsed;
			bool parse_here = false;
			string head;
			{
				std::unique_lock<std::mutex> guard(heads.lock);
				heads.ready.wait(guard, [&]() { return heads.parsed[chunk] || !heads.parsing[chunk]; });
				parsed = heads.parsed[chunk];
				if (!parsed) {
					parse_here = true;
					heads.parsing[chunk] = 1;
					// Its probe bytes, if the header prefetch has them or has them in flight (one round trip at most).
					auto &slot = heads.slots[chunk];
					// Bounded: that fetch runs on the same pool, so never wait on it indefinitely.
					heads.ready.wait_for(guard, std::chrono::milliseconds(100),
					                     [&]() { return !slot.claimed || slot.done || slot.taken; });
					if (slot.done && !slot.failed && !slot.taken) {
						head = slot.bytes;
					}
				}
			}
			if (parse_here) {
				auto done_parsing = [&](std::shared_ptr<const OpenzlArchiveHeads::Parsed> p) {
					std::lock_guard<std::mutex> guard(heads.lock);
					heads.parsed[chunk] = std::move(p);
					heads.parsing[chunk] = 0;
					heads.ready.notify_all();
				};
				try {
					if (head.empty()) {
						head.assign(heads.spans[chunk].second, '\0');
						src->Read(&head[0], head.size(), chunk_offset);
						// Hand it to the chunk's own probe too, unless the header prefetch has it in hand.
						std::lock_guard<std::mutex> guard(heads.lock);
						auto &slot = heads.slots[chunk];
						if (!slot.claimed) {
							slot.claimed = true;
							slot.done = true;
							slot.bytes = head;
							heads.held_bytes += heads.spans[chunk].second;
							heads.ready.notify_all();
						}
					}
					auto p = std::make_shared<OpenzlArchiveHeads::Parsed>();
					if (openzl_bridge::IsColumnBundle(head.substr(0, 8))) {
						p->index = openzl_bridge::ReadBundleIndex(
						    heads.chunk_lengths[chunk],
						    [&](uint64_t off, uint64_t len) {
							    if (off + len <= head.size()) {
								    return head.substr(off, len);
							    }
							    string out(len, '\0');
							    if (len) {
								    src->Read(&out[0], len, chunk_offset + off);
							    }
							    return out;
						    },
						    "prefetch");
						p->leaves = openzl_bridge::BundleColumnLeaves(p->index, heads.footers[chunk]);
					}
					parsed = p;
					done_parsing(p);
				} catch (...) {
					done_parsing(nullptr);
					throw;
				}
			}
			if (!parsed) {
				return forget();
			}
			auto &index = parsed->index;
			auto &leaves = parsed->leaves;
			for (auto leaf : mine) {
				size_t k = 0;
				while (k < leaves.size() && leaves[k] != leaf) {
					k++;
				}
				if (k == leaves.size()) {
					continue;
				}
				Run run;
				run.leaf = leaf;
				run.start = run.end = index.columns[k].frame_offset;
				for (; k < leaves.size() && leaves[k] == leaf; k++) {
					auto &col = index.columns[k];
					if (col.frame_offset != run.end || run.end + col.frame_length - run.start > kReadAheadBytes) {
						break;
					}
					run.offsets.push_back(col.frame_offset);
					run.end += col.frame_length;
				}
				runs.push_back(std::move(run));
			}
			std::lock_guard<std::mutex> guard(heads.lock);
			// Keep the runs of leaves still planning (not cancelled meanwhile by the chunk reading them itself);
			// release the rest (cancelled, or not in this chunk).
			std::vector<Run> kept;
			uint64_t need = 0;
			for (auto &run : runs) {
				auto r = heads.ahead_requested.find({chunk, run.leaf});
				if (r != heads.ahead_requested.end() && r->second == OpenzlArchiveHeads::PLANNING) {
					need += run.end - run.start;
					kept.push_back(std::move(run));
				}
			}
			runs = std::move(kept);
			const bool room = !runs.empty() && MakeAheadRoom(heads, need);
			for (auto leaf : mine) {
				bool keep = false;
				for (auto &run : runs) {
					keep |= room && run.leaf == leaf;
				}
				auto r = heads.ahead_requested.find({chunk, leaf});
				if (!keep && r != heads.ahead_requested.end() && r->second == OpenzlArchiveHeads::PLANNING) {
					heads.ahead_requested.erase(r);
				}
			}
			mine.clear();
			if (!room) {
				heads.ready.notify_all();
				return;
			}
			for (auto &run : runs) {
				for (size_t i = 0; i < run.offsets.size(); i++) {
					auto e = std::make_shared<OpenzlArchiveHeads::Ahead>();
					e->chunk = chunk;
					e->leaf = run.leaf;
					e->offset = run.offsets[i];
					e->length = (i + 1 < run.offsets.size() ? run.offsets[i + 1] : run.end) - run.offsets[i];
					if (!heads.ahead.emplace(chunk_offset + run.offsets[i], e).second) {
						continue; // already held (fetched by an earlier prefetch)
					}
					heads.ahead_order.push_back(chunk_offset + run.offsets[i]);
					heads.ahead_bytes += e->length;
					run.entries.push_back(e);
				}
				heads.ahead_requested[{chunk, run.leaf}] = OpenzlArchiveHeads::PLANNED;
			}
			heads.ready.notify_all();
		} catch (...) {
			return forget();
		}
		// Merge the runs across small gaps, fetch every merged range in parallel parts, hand out the frames.
		std::sort(runs.begin(), runs.end(), [](const Run &x, const Run &y) { return x.start < y.start; });
		struct Range {
			uint64_t start, end;
			std::vector<size_t> runs;
			string bytes;
			bool ok;
		};
		std::vector<Range> ranges;
		for (size_t j = 0; j < runs.size(); j++) {
			if (ranges.empty() || runs[j].start < ranges.back().end ||
			    runs[j].start - ranges.back().end > kCoalesceGapBytes) {
				ranges.push_back(Range {runs[j].start, runs[j].end, {}, string(), true});
			}
			ranges.back().end = std::max(ranges.back().end, runs[j].end);
			ranges.back().runs.push_back(j);
		}
		FetchPool::Get().Run(ranges.size(), [&](size_t r) {
			auto &range = ranges[r];
			try {
				range.bytes.resize(range.end - range.start);
				ReadRemoteParts(*src, &range.bytes[0], range.bytes.size(), chunk_offset + range.start);
			} catch (...) {
				range.ok = false;
			}
		});
		std::lock_guard<std::mutex> guard(heads.lock);
		for (auto &range : ranges) {
			for (auto j : range.runs) {
				for (auto &e : runs[j].entries) {
					if (range.ok) {
						e->bytes = range.bytes.substr(e->offset - range.start, e->length);
					} else {
						e->failed = true;
					}
					e->done = true;
				}
			}
		}
		heads.ready.notify_all();
	});
}

// Takes the prefetched frame at `offset` (archive offset), waiting for it if it is in flight. False if there is none
// (or its fetch failed): the caller reads it itself.
bool TakeAheadFrame(OpenzlArchiveHeads &heads, size_t chunk, uint64_t leaf, uint64_t offset, string &out) {
	std::unique_lock<std::mutex> guard(heads.lock);
	auto r = heads.ahead_requested.find({chunk, leaf});
	if (r != heads.ahead_requested.end() && r->second != OpenzlArchiveHeads::PLANNED) {
		heads.ahead_requested.erase(r); // cancel: it sees that before fetching any frame
		return false;
	}
	auto it = heads.ahead.find(offset);
	if (it == heads.ahead.end()) {
		return false;
	}
	auto e = it->second;
	heads.ready.wait(guard, [&]() { return e->done; });
	it = heads.ahead.find(offset);
	if (it == heads.ahead.end() || it->second != e) {
		return false; // evicted meanwhile
	}
	heads.ahead.erase(it);
	heads.ahead_bytes -= e->length;
	heads.ahead_requested.erase({e->chunk, e->leaf});
	if (e->failed) {
		return false;
	}
	out = std::move(e->bytes);
	return true;
}
} // namespace

struct OpenzlChunkData::Bundle {
	openzl_bridge::BundleIndex index;
	struct Span {
		uint64_t start, length;
		bool raw;
		size_t item; // index into index.raw or index.segments
	};
	std::vector<Span> spans; // tiles [0, total), sorted
	std::vector<std::unique_ptr<std::mutex>> column_locks;
	std::vector<std::shared_ptr<const openzl_bridge::Bytes>> columns;
	std::atomic<uint64_t> cached_bytes {0};
	// Remote read-ahead (see LoadColumn): each column's parquet leaf (BundleColumnLeaves; empty: no read-ahead), and
	// the compressed frames fetched ahead of use, each under its column's lock.
	std::vector<uint64_t> leaves;
	std::vector<string> pending;
	// A read touched more than kFramePrefetchMaxLeaves columns: a wide scan, already fetching many frames in
	// parallel and bound by bandwidth, which prefetching the next chunk only slows down.
	std::atomic<bool> wide {false};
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
	// Remote: one read covers the magic and (usually) the whole header with its raw pieces, instead of three round
	// trips.
	string head;
	if (remote && heads && chunk_index < heads->slots.size() && heads->spans[chunk_index].first == frame_offset) {
		head = TakeHead(heads, chunk_index, *src);
	} else {
		head.assign(remote ? std::min<uint64_t>(frame_length, footer.size() + kRemoteProbeSlackBytes) : 8, '\0');
		src->Read(&head[0], head.size(), frame_offset);
	}
	if (!openzl_bridge::IsColumnBundle(head.substr(0, 8))) {
		return false;
	}
	auto b = std::make_shared<Bundle>();
	try {
		b->index = openzl_bridge::ReadBundleIndex(
		    frame_length,
		    [&](uint64_t off, uint64_t len) {
			    if (off + len <= head.size()) {
				    return head.substr(off, len);
			    }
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
	b->pending.resize(b->index.columns.size());
	if (remote) {
		b->leaves = openzl_bridge::BundleColumnLeaves(b->index, footer);
	}
	bundle = std::move(b);
	return true;
}

std::shared_ptr<const openzl_bridge::Bytes> OpenzlChunkData::StoreColumn(size_t column_index, const string &frame) {
	auto &b = *bundle;
	std::shared_ptr<const openzl_bridge::Bytes> column;
	try {
		column = std::make_shared<const openzl_bridge::Bytes>(openzl_bridge::DecompressFrameToBytes(frame, label));
	} catch (const openzl_bridge::Error &e) {
		throw IOException("OpenzlFileSystem: %s", e.what());
	}
	if (column->size != b.index.columns[column_index].mini_size) {
		throw IOException("OpenzlFileSystem: %s: a column decompressed to the wrong size", label);
	}
	g_decompressed_chunks++;
	b.columns[column_index] = column;
	b.cached_bytes += column->size;
	return column;
}

std::shared_ptr<const openzl_bridge::Bytes> OpenzlChunkData::LoadColumn(size_t column_index, bool read_ahead) {
	auto &b = *bundle;
	std::lock_guard<std::mutex> column_guard(*b.column_locks[column_index]);
	if (b.columns[column_index]) {
		return b.columns[column_index];
	}
	if (!b.pending[column_index].empty()) {
		string frame = std::move(b.pending[column_index]);
		b.pending[column_index].clear();
		b.cached_bytes -= frame.size();
		return StoreColumn(column_index, frame);
	}
	auto &col = b.index.columns[column_index];
	// The first frame of a leaf in this chunk: a scan is starting on that column here, so send for the next chunk's.
	if (read_ahead && heads && !b.leaves.empty() && !b.wide &&
	    (column_index == 0 || b.leaves[column_index - 1] != b.leaves[column_index])) {
		PrefetchAhead(heads, chunk_index, {b.leaves[column_index]});
	}
	{
		string ahead;
		if (heads && !b.leaves.empty() &&
		    TakeAheadFrame(*heads, chunk_index, b.leaves[column_index], frame_offset + col.frame_offset, ahead) &&
		    ahead.size() == col.frame_length) {
			return StoreColumn(column_index, ahead);
		}
	}
	// Remote read-ahead: the same field's next frames (its later runs of row groups) follow this one in the bundle and
	// are usually read next, by this scan thread or another. Fetch them in the same request, up to kReadAheadBytes, and
	// keep them compressed until a read needs them (a row group skipped on its statistics costs bytes, not CPU). Each
	// is claimed with try_lock, so a frame another read is loading ends the run instead of waiting or fetching it
	// twice.
	std::vector<std::unique_lock<std::mutex>> ahead;
	uint64_t end = col.frame_offset + col.frame_length;
	if (read_ahead && !b.leaves.empty()) {
		for (size_t k = column_index + 1; k < b.index.columns.size() && b.leaves[k] == b.leaves[column_index]; k++) {
			auto &next = b.index.columns[k];
			if (next.frame_offset != end || end + next.frame_length - col.frame_offset > kReadAheadBytes) {
				break;
			}
			std::unique_lock<std::mutex> lock(*b.column_locks[k], std::try_to_lock);
			if (!lock.owns_lock() || b.columns[k] || !b.pending[k].empty()) {
				break;
			}
			end += next.frame_length;
			ahead.push_back(std::move(lock));
		}
	}
	string bytes(end - col.frame_offset, '\0');
	if (!bytes.empty()) {
		// No chunk lock: src is opened for parallel access (OpenSource) and a bundle never releases it.
		if (remote) {
			ReadRemoteParts(*src, &bytes[0], bytes.size(), frame_offset + col.frame_offset);
		} else {
			src->Read(&bytes[0], bytes.size(), frame_offset + col.frame_offset);
		}
	}
	for (size_t i = 0; i < ahead.size(); i++) {
		auto &next = b.index.columns[column_index + 1 + i];
		b.pending[column_index + 1 + i] = bytes.substr(next.frame_offset - col.frame_offset, next.frame_length);
		b.cached_bytes += next.frame_length;
	}
	ahead.clear();
	bytes.resize(col.frame_length);
	return StoreColumn(column_index, bytes);
}

const openzl_bridge::BundleIndex &OpenzlChunkData::GetBundleIndex() {
	if (!IsBundle()) {
		throw InternalException("OpenzlFileSystem: %s is not a column bundle", label);
	}
	return bundle->index;
}

std::shared_ptr<const openzl_bridge::Bytes> OpenzlChunkData::TakeColumn(size_t column_index) {
	auto column = LoadColumn(column_index, false);
	auto &b = *bundle;
	std::lock_guard<std::mutex> column_guard(*b.column_locks[column_index]);
	if (b.columns[column_index]) {
		b.cached_bytes -= b.columns[column_index]->size;
		b.columns[column_index].reset();
	}
	return column;
}

void OpenzlChunkData::DropReadAhead() {
	if (!IsBundle()) {
		return;
	}
	auto &b = *bundle;
	for (size_t c = 0; c < b.pending.size(); c++) {
		std::unique_lock<std::mutex> column_guard(*b.column_locks[c], std::try_to_lock);
		if (column_guard.owns_lock() && !b.pending[c].empty()) {
			b.cached_bytes -= b.pending[c].size();
			string().swap(b.pending[c]);
		}
	}
}

void OpenzlChunkData::LoadColumns(const std::vector<size_t> &wanted, bool read_ahead, bool decompress) {
	auto &b = *bundle;
	// A read of many leaves at once is a wide scan (as ReadBundle decides for the parquet reader's reads): it doesn't
	// prefetch the next chunk.
	if (read_ahead && !b.leaves.empty() && !b.wide) {
		std::vector<uint64_t> wanted_leaves;
		for (auto c : wanted) {
			wanted_leaves.push_back(b.leaves[c]);
		}
		std::sort(wanted_leaves.begin(), wanted_leaves.end());
		if (std::unique(wanted_leaves.begin(), wanted_leaves.end()) - wanted_leaves.begin() >
		    static_cast<std::ptrdiff_t>(kFramePrefetchMaxLeaves)) {
			b.wide = true;
		}
	}
	// Claim each wanted frame not loaded or being loaded by another read, then the same field's next frames as in
	// LoadColumn (read-ahead, kept compressed). Frames another read holds are skipped: the caller's LoadColumn waits.
	struct Item {
		size_t column;
		bool wanted;
		string bytes; // compressed frame, once fetched (or taken from a prefetch / earlier read-ahead)
	};
	std::vector<std::unique_lock<std::mutex>> locks;
	std::vector<Item> items;
	std::vector<char> claimed(b.index.columns.size(), 0);
	// The first frame of a leaf in this chunk: a scan is starting on that column here, so send for the next chunk's
	// (all such leaves in one plan, as LoadColumn does for one).
	if (read_ahead && heads && !b.leaves.empty() && !b.wide) {
		std::vector<uint64_t> starting;
		for (auto c : wanted) {
			if (c == 0 || b.leaves[c - 1] != b.leaves[c]) {
				starting.push_back(b.leaves[c]);
			}
		}
		if (!starting.empty()) {
			PrefetchAhead(heads, chunk_index, starting);
		}
	}
	for (auto c : wanted) {
		if (claimed[c]) {
			continue;
		}
		std::unique_lock<std::mutex> lock(*b.column_locks[c], std::try_to_lock);
		if (!lock.owns_lock() || b.columns[c] || (!decompress && !b.pending[c].empty())) {
			continue;
		}
		claimed[c] = 1;
		locks.push_back(std::move(lock));
		Item item {c, true, string()};
		auto &col = b.index.columns[c];
		if (!b.pending[c].empty()) {
			item.bytes = std::move(b.pending[c]);
			b.pending[c].clear();
			b.cached_bytes -= item.bytes.size();
			items.push_back(std::move(item));
			continue;
		}
		if (heads && !b.leaves.empty() &&
		    TakeAheadFrame(*heads, chunk_index, b.leaves[c], frame_offset + col.frame_offset, item.bytes) &&
		    item.bytes.size() == col.frame_length) {
			items.push_back(std::move(item));
			continue;
		}
		item.bytes.clear();
		items.push_back(std::move(item));
		if (!read_ahead || b.leaves.empty()) {
			continue;
		}
		uint64_t end = col.frame_offset + col.frame_length;
		for (size_t k = c + 1; k < b.index.columns.size() && b.leaves[k] == b.leaves[c]; k++) {
			auto &next = b.index.columns[k];
			if (claimed[k] || next.frame_offset != end ||
			    end + next.frame_length - col.frame_offset > kReadAheadBytes) {
				break;
			}
			std::unique_lock<std::mutex> next_lock(*b.column_locks[k], std::try_to_lock);
			if (!next_lock.owns_lock() || b.columns[k] || !b.pending[k].empty()) {
				break;
			}
			claimed[k] = 1;
			end += next.frame_length;
			locks.push_back(std::move(next_lock));
			items.push_back(Item {k, false, string()});
		}
	}
	// The frames to fetch, in archive order, merged into ranges across small gaps; each range is fetched in parts.
	std::vector<size_t> fetch;
	for (size_t i = 0; i < items.size(); i++) {
		if (items[i].bytes.empty() && b.index.columns[items[i].column].frame_length) {
			fetch.push_back(i);
		}
	}
	std::sort(fetch.begin(), fetch.end(), [&](size_t x, size_t y) {
		return b.index.columns[items[x].column].frame_offset < b.index.columns[items[y].column].frame_offset;
	});
	struct Range {
		uint64_t start, end;
		std::vector<size_t> items;
		string bytes;
	};
	std::vector<Range> ranges;
	for (auto i : fetch) {
		auto &col = b.index.columns[items[i].column];
		const uint64_t start = col.frame_offset, end = col.frame_offset + col.frame_length;
		if (ranges.empty() || start < ranges.back().end || start - ranges.back().end > kCoalesceGapBytes) {
			ranges.push_back(Range {start, end, {}, string()});
		}
		ranges.back().end = std::max(ranges.back().end, end);
		ranges.back().items.push_back(i);
	}
	struct Part {
		size_t range;
		uint64_t start, length;
	};
	std::vector<Part> parts;
	for (size_t r = 0; r < ranges.size(); r++) {
		auto &range = ranges[r];
		const uint64_t n = range.end - range.start;
		range.bytes.resize(n);
		const uint64_t count = n <= kRemotePartBytes ? 1 : (n + kRemotePartBytes - 1) / kRemotePartBytes;
		const uint64_t each = (n + count - 1) / count;
		for (uint64_t start = 0; start < n; start += each) {
			parts.push_back(Part {r, start, std::min(each, n - start)});
		}
	}
	// A failed fetch throws out of here with nothing kept (the locks drop; a later read fetches the frames again).
	FetchPool::Get().Run(parts.size(), [&](size_t p) {
		auto &part = parts[p];
		auto &range = ranges[part.range];
		src->Read(&range.bytes[part.start], part.length, frame_offset + range.start + part.start);
	});
	for (auto &range : ranges) {
		for (auto i : range.items) {
			auto &col = b.index.columns[items[i].column];
			items[i].bytes = range.bytes.substr(col.frame_offset - range.start, col.frame_length);
		}
		string().swap(range.bytes);
	}
	std::vector<size_t> to_decompress;
	for (size_t i = 0; i < items.size(); i++) {
		if (items[i].wanted && decompress) {
			to_decompress.push_back(i);
		} else {
			b.cached_bytes += items[i].bytes.size();
			b.pending[items[i].column] = std::move(items[i].bytes);
		}
	}
	// In parallel: each column's lock is held by this thread, and StoreColumn touches only that column (and atomics).
	FetchPool::Get().Run(to_decompress.size(),
	                     [&](size_t i) { StoreColumn(items[to_decompress[i]].column, items[to_decompress[i]].bytes); });
}

void OpenzlChunkData::ReadBundle(char *out, uint64_t n, uint64_t location) {
	auto &b = *bundle;
	auto first = std::upper_bound(b.spans.begin(), b.spans.end(), location,
	                              [](uint64_t loc, const Bundle::Span &sp) { return loc < sp.start; });
	if (first == b.spans.begin()) {
		throw IOException("OpenzlFileSystem: %s: read outside the column bundle", label);
	}
	--first;
	if (remote) {
		// The parquet reader prefetches a row group's projected columns with one read; on remote storage fetch the
		// column frames it touches in parallel, not one round trip after another.
		std::vector<size_t> touched;
		for (auto it = first; it != b.spans.end() && it->start < location + n; ++it) {
			if (!it->raw) {
				touched.push_back(b.index.segments[it->item].column);
			}
		}
		std::sort(touched.begin(), touched.end());
		touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
		if (!b.leaves.empty() && !b.wide) {
			std::vector<uint64_t> touched_leaves;
			for (auto c : touched) {
				touched_leaves.push_back(b.leaves[c]);
			}
			std::sort(touched_leaves.begin(), touched_leaves.end());
			if (std::unique(touched_leaves.begin(), touched_leaves.end()) - touched_leaves.begin() >
			    static_cast<std::ptrdiff_t>(kFramePrefetchMaxLeaves)) {
				b.wide = true;
			}
		}
		if (touched.size() > 1) {
			// One task per missing frame; each locks only its own column, so a concurrent read of the next row group
			// waits for a frame in flight instead of fetching it again.
			std::vector<size_t> missing;
			for (auto c : touched) {
				std::lock_guard<std::mutex> column_guard(*b.column_locks[c]);
				if (!b.columns[c]) {
					missing.push_back(c);
				}
			}
			if (missing.size() > 1) {
				LoadColumns(missing);
			}
		}
	}
	auto it = first;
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
			auto column = LoadColumn(seg.column);
			memcpy(out, column->data.get() + seg.mini_offset + within, take);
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
		src = OpenSource(parent, archive_path, opener);
	} catch (std::exception &e) {
		ErrorData err(e);
		throw IOException("OpenzlFileSystem: openzl_bridge: input file not found: %s (%s)", archive_path,
		                  err.RawMessage());
	}
	const auto size = static_cast<int64_t>(src->GetFileSize());
	const auto mtime = parent.GetLastModifiedTime(*src).value;

	// Reuse the chunk's shared state if another handle has it. No lock is held while reading below: on remote
	// storage every read is a round trip, and DuckDB opens the chunks of an archive from several threads at once.
	auto cached = [&]() -> std::shared_ptr<OpenzlChunkData> {
		auto it = ArchiveCache().find(real_path);
		if (it == ArchiveCache().end() || it->second.size != size || it->second.mtime != mtime) {
			return nullptr;
		}
		return it->second.chunk.lock();
	};
	{
		std::lock_guard<std::mutex> lock(ArchiveCacheMutex());
		if (auto data = cached()) {
			return make_uniq<OpenzlFileHandle>(*this, path, flags, std::move(data));
		}
	}
	auto index = GetArchiveIndex(archive_path, *src, size, mtime);
	auto data = std::make_shared<OpenzlChunkData>();
	data->remote = FileSystem::IsRemoteFile(archive_path);
	try {
		const auto &ranges = index->ranges;
		const bool chunked = index->chunked;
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
			data->heads = index->heads;
			data->chunk_index = chunk;
			data->frame_offset = r.offset;
			data->frame_length = r.length;
			data->raw_size = r.raw_size;
			if (!index->footers.empty()) {
				data->footer = index->footers[chunk];
			} else if (r.footer_length) {
				data->footer.assign(r.footer_length, '\0');
				src->Read(&data->footer[0], r.footer_length, r.footer_offset);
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
	if (data->heads) {
		std::lock_guard<std::mutex> guard(data->heads->lock);
		if (!data->heads->src) {
			data->heads->src = data->src;
		}
	}
	std::lock_guard<std::mutex> lock(ArchiveCacheMutex());
	if (auto other = cached()) {
		data = std::move(other); // another thread opened the same chunk meanwhile: share its state
	} else {
		auto &entry = ArchiveCache()[real_path];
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
			try {
				size_t threads = write_settings.compress_threads;
				if (threads == 0) {
					threads = std::max<size_t>(1, std::min<size_t>(4, std::thread::hardware_concurrency()));
				}
				compressed = openzl_bridge::CompressColumnsToBundle(
				    split, threads, [&](const string &mini, bool has_dictionary) {
					    // A column with dictionary pages compresses with the serial graph instead of sending the whole
					    // file down the generic path.
					    auto graph = write_settings.graph;
					    if (openzl_bridge::ColumnUsesSerialGraph(has_dictionary)) {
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
			auto src = OpenSource(parent, archive, opener);
			// Cached for the chunk opens that follow (see GetArchiveIndex).
			auto index = GetArchiveIndex(archive, *src, static_cast<int64_t>(src->GetFileSize()),
			                             parent.GetLastModifiedTime(*src).value);
			chunked = index->chunked;
			ranges = index->ranges;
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
			// DuckDB sorts a glob's files by name, so chunk numbers are zero-padded to the width of the largest one
			// (#chunk=00 .. #chunk=39): unpadded, chunk 10 sorted before chunk 2 and archives of more than 10 chunks
			// lost their insertion order. Archives of up to 10 chunks keep their unpadded names.
			const size_t width = std::to_string(ranges.size() - 1).size();
			for (idx_t i = 0; i < ranges.size(); i++) {
				string number = std::to_string(i);
				number.insert(0, width - number.size(), '0');
				result.push_back(with_footer(zl_path + "#chunk=" + number, ranges[i]));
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
