#include "openzl_bridge.hpp"
#include "openzl_columns.hpp"

#include <cstdio>
#include <limits>
#include <cstring>
#include <memory>

#include "openzl/cpp/CCtx.hpp"
#include "openzl/cpp/CParam.hpp"
#include "openzl/cpp/Compressor.hpp"
#include "openzl/cpp/DCtx.hpp"
#include "openzl/cpp/FrameInfo.hpp"
#include "openzl/cpp/Exception.hpp"
#include "openzl/zl_decompress.h"
#include "openzl/zl_version.h"

#include "custom_parsers/dependency_registration.h"

#include "openzl_internal_io.hpp"

namespace openzl_bridge {

using internal::BuildParquetCompressor;
using internal::BuildSerialCompressor;
using internal::FileExists;
using internal::ReadFile;
using internal::WriteFile;

// ---- multi-chunk container ----

namespace {

constexpr char kContainerMagic[8] = {'O', 'Z', 'L', 'C', 'H', 'N', 'K', '1'};
constexpr char kContainerMagic2[8] = {'O', 'Z', 'L', 'C', 'H', 'N', 'K', '2'};
// Version 3: the version-2 layout, but a chunk may be a column bundle (openzl_columns.hpp) instead of one frame.
constexpr char kContainerMagic3[8] = {'O', 'Z', 'L', 'C', 'H', 'N', 'K', '3'};
constexpr uint64_t kMagicLen = 8;

void PutLE64(std::string &s, uint64_t v) {
	for (int i = 0; i < 8; i++) {
		s.push_back(static_cast<char>((v >> (8 * i)) & 0xff));
	}
}

uint64_t GetLE64(const char *p) {
	uint64_t v = 0;
	for (int i = 0; i < 8; i++) {
		v |= static_cast<uint64_t>(static_cast<unsigned char>(p[i])) << (8 * i);
	}
	return v;
}

// OpenZL frames start with this little-endian 32-bit magic plus their format version (OpenZL's wire_format.h).
constexpr uint32_t kOpenzlMagicBase = 0xD7B1A5C0u;
// How far past this build's newest OpenZL format version a magic still reads as "a newer version" (not garbage).
constexpr uint32_t kNewerFormatWindow = 64;

// Throws if `prefix` (the first bytes of an archive or frame) carries a magic this build doesn't know but a newer
// build would write: a newer container or column-bundle layout, or a newer OpenZL format version. Older builds used to
// report such archives as a "Corrupt OpenZL compressed frame". Returns normally otherwise.
void ThrowIfNewer(const std::string &prefix, const std::string &label) {
	auto newer = [&](const std::string &what, const std::string &supported) {
		return Error("openzl_bridge: " + label + " was written by a newer version of the openzl extension (" + what +
		             "; this build reads " + supported + "). Upgrade the extension to read it.");
	};
	if (prefix.size() >= 8 && prefix.compare(0, 7, "OZLCHNK") == 0 && !(prefix[7] >= '1' && prefix[7] <= '3')) {
		throw newer(std::string("container version ") + prefix[7], "container versions 1-3");
	}
	if (prefix.size() >= 8 && prefix.compare(0, 7, "OZLCOLS") == 0 && prefix[7] != '1') {
		throw newer(std::string("column bundle version ") + prefix[7], "column bundle version 1");
	}
	if (prefix.size() >= 4) {
		uint32_t magic = 0;
		for (int i = 0; i < 4; i++) {
			magic |= static_cast<uint32_t>(static_cast<unsigned char>(prefix[i])) << (8 * i);
		}
		const uint32_t newest = kOpenzlMagicBase + ZL_MAX_FORMAT_VERSION;
		if (magic > newest && magic <= newest + kNewerFormatWindow) {
			throw newer("OpenZL format version " + std::to_string(magic - kOpenzlMagicBase),
			            "OpenZL format versions up to " + std::to_string(ZL_MAX_FORMAT_VERSION));
		}
	}
}

} // namespace

bool ReadContainerIndex(uint64_t size, const RangeReader &read, std::vector<ChunkRange> &out,
                        const std::string &label) {
	out.clear();
	if (size < kMagicLen + 16) {
		return false;
	}
	const std::string head = read(0, kMagicLen);
	if (head.size() != kMagicLen) {
		return false;
	}
	int version;
	const char *magic;
	if (std::memcmp(head.data(), kContainerMagic, kMagicLen) == 0) {
		version = 1;
		magic = kContainerMagic;
	} else if (std::memcmp(head.data(), kContainerMagic2, kMagicLen) == 0) {
		version = 2;
		magic = kContainerMagic2;
	} else if (std::memcmp(head.data(), kContainerMagic3, kMagicLen) == 0) {
		version = 3;
		magic = kContainerMagic3;
	} else {
		ThrowIfNewer(head, label);
		return false;
	}
	const uint64_t entry = version == 1 ? 16 : 40;
	const std::string tail = read(size - 16, 16);
	if (tail.size() != 16 || std::memcmp(tail.data() + 8, magic, kMagicLen) != 0) {
		throw Error("openzl_bridge: corrupt chunked archive (missing trailer): " + label);
	}
	const uint64_t count = GetLE64(tail.data());
	if (count == 0 || count > (size - kMagicLen - 16) / entry) {
		throw Error("openzl_bridge: corrupt chunked archive (bad chunk count): " + label);
	}
	const uint64_t index_bytes = count * entry;
	const uint64_t index_start = size - 16 - index_bytes;
	const std::string index = read(index_start, index_bytes);
	if (index.size() != index_bytes) {
		throw Error("openzl_bridge: corrupt chunked archive (unreadable index): " + label);
	}
	auto in_range = [&](uint64_t off, uint64_t len) {
		return off >= kMagicLen && off <= index_start && len <= index_start - off;
	};
	for (uint64_t i = 0; i < count; i++) {
		const char *e = index.data() + entry * i;
		ChunkRange r {GetLE64(e), GetLE64(e + 8)};
		if (version >= 2) {
			r.raw_size = GetLE64(e + 16);
			r.footer_offset = GetLE64(e + 24);
			r.footer_length = GetLE64(e + 32);
			if (r.footer_length > r.raw_size || (r.footer_length && !in_range(r.footer_offset, r.footer_length))) {
				throw Error("openzl_bridge: corrupt chunked archive (footer out of range): " + label);
			}
		}
		if (!in_range(r.offset, r.length)) {
			throw Error("openzl_bridge: corrupt chunked archive (chunk out of range): " + label);
		}
		out.push_back(r);
	}
	return true;
}

std::string ParquetFooter(const std::string &bytes) {
	if (bytes.size() < 12 || std::memcmp(bytes.data() + bytes.size() - 4, "PAR1", 4) != 0 ||
	    std::memcmp(bytes.data(), "PAR1", 4) != 0) {
		return std::string();
	}
	const auto *p = reinterpret_cast<const unsigned char *>(bytes.data() + bytes.size() - 8);
	const uint64_t meta = uint64_t(p[0]) | uint64_t(p[1]) << 8 | uint64_t(p[2]) << 16 | uint64_t(p[3]) << 24;
	if (meta + 12 > bytes.size()) {
		return std::string();
	}
	return bytes.substr(bytes.size() - 8 - meta);
}

bool ReadContainerIndex(const std::string &path, std::vector<ChunkRange> &out) {
	std::ifstream f(path, std::ios::binary | std::ios::ate);
	if (!f) {
		throw Error("openzl_bridge: could not open archive: " + path);
	}
	const uint64_t size = static_cast<uint64_t>(f.tellg());
	auto read = [&](uint64_t offset, uint64_t length) {
		std::string buf(length, '\0');
		f.clear();
		f.seekg(static_cast<std::streamoff>(offset));
		f.read(&buf[0], static_cast<std::streamsize>(length));
		buf.resize(static_cast<size_t>(f.gcount()));
		return buf;
	};
	return ReadContainerIndex(size, read, out, path);
}

namespace {
// Decompressed frames up to this size reuse one decompression context per thread. OpenZL's context keeps its stream
// buffers between calls, so a scan decompressing thousands of ~1MiB column frames doesn't allocate and page-fault them
// afresh for each (a fresh context per frame spent about as much time in the kernel as in decompression). Larger frames
// (whole v1/v2 chunks) take a fresh context, so a thread never keeps a big chunk's buffers.
constexpr size_t kReusedContextMaxBytes = 4u << 20;

// Runs `work` with this thread's reused decompression context when the frame is small enough, else a fresh one.
template <class T, class F>
T WithDCtx(const std::string &frame, F work) {
#if !defined(__MINGW32__) // MinGW's thread_local destructors are unreliable in DLLs
	ZL_Report size = ZL_getDecompressedSize(frame.data(), frame.size());
	if (!ZL_isError(size) && ZL_validResult(size) <= kReusedContextMaxBytes) {
		thread_local std::unique_ptr<openzl::DCtx> dctx;
		if (!dctx) {
			dctx.reset(new openzl::DCtx());
		}
		try {
			return work(*dctx);
		} catch (...) {
			dctx.reset(); // don't reuse a context that failed midway
			throw;
		}
	}
#endif
	openzl::DCtx dctx;
	return work(dctx);
}

std::string DecompressSerialFrame(const std::string &frame) {
	return WithDCtx<std::string>(frame, [&](openzl::DCtx &dctx) { return dctx.decompressSerial(frame); });
}
} // namespace

std::string DecompressFrame(const std::string &frame, const std::string &label) {
	if (IsColumnBundle(frame)) {
		return ReassembleBundle(frame, label);
	}
	try {
		return DecompressSerialFrame(frame);
	} catch (const std::exception &e) {
		ThrowIfNewer(frame.substr(0, 8), label);
		throw Error("openzl_bridge: decompress failed for " + label + ": " + e.what());
	}
}

Bytes DecompressFrameToBytes(const std::string &frame, const std::string &label) {
	Bytes out;
	if (IsColumnBundle(frame)) {
		auto whole = ReassembleBundle(frame, label);
		out.size = whole.size();
		out.data.reset(new char[out.size ? out.size : 1]);
		memcpy(out.data.get(), whole.data(), out.size);
		return out;
	}
	try {
		const size_t capacity = openzl::FrameInfo(frame).outputContentSize(0);
		out.data.reset(new char[capacity ? capacity : 1]); // default-initialized: no zero-fill
		out.capacity = capacity ? capacity : 1;
		out.size = WithDCtx<size_t>(frame, [&](openzl::DCtx &dctx) {
			return dctx.decompressSerial(openzl::poly::span<char>(out.data.get(), capacity), frame);
		});
	} catch (const std::exception &e) {
		ThrowIfNewer(frame.substr(0, 8), label);
		throw Error("openzl_bridge: decompress failed for " + label + ": " + e.what());
	}
	return out;
}

void DecompressFrameInto(const std::string &frame, Bytes &out, const std::string &label) {
	if (IsColumnBundle(frame)) {
		out = DecompressFrameToBytes(frame, label);
		return;
	}
	try {
		const size_t capacity = openzl::FrameInfo(frame).outputContentSize(0);
		if (!out.data || out.capacity < capacity) {
			const size_t grown = capacity + capacity / 8 + 1; // a little slack: frames of a column vary in size
			out.data.reset(new char[grown]);
			out.capacity = grown;
		}
		out.size = WithDCtx<size_t>(frame, [&](openzl::DCtx &dctx) {
			return dctx.decompressSerial(openzl::poly::span<char>(out.data.get(), capacity), frame);
		});
	} catch (const std::exception &e) {
		ThrowIfNewer(frame.substr(0, 8), label);
		throw Error("openzl_bridge: decompress failed for " + label + ": " + e.what());
	}
}

size_t ChunkCount(const std::string &path) {
	if (!FileExists(path)) {
		throw Error("openzl_bridge: input file not found: " + path);
	}
	std::vector<ChunkRange> ranges;
	return ReadContainerIndex(path, ranges) ? ranges.size() : 1;
}

std::string DecompressChunkToBuffer(const std::string &path, size_t index) {
	if (!FileExists(path)) {
		throw Error("openzl_bridge: input file not found: " + path);
	}
	std::vector<ChunkRange> ranges;
	if (!ReadContainerIndex(path, ranges)) {
		throw Error("openzl_bridge: not a chunked archive: " + path);
	}
	if (index >= ranges.size()) {
		throw Error("openzl_bridge: chunk " + std::to_string(index) + " out of range (archive has " +
		            std::to_string(ranges.size()) + ") : " + path);
	}
	std::string frame(ranges[index].length, '\0');
	{
		std::ifstream f(path, std::ios::binary);
		f.seekg(static_cast<std::streamoff>(ranges[index].offset));
		f.read(&frame[0], static_cast<std::streamsize>(frame.size()));
		if (!f) {
			throw Error("openzl_bridge: error reading chunk " + std::to_string(index) + " of " + path);
		}
	}
	return DecompressFrame(frame, "chunk " + std::to_string(index) + " of " + path);
}

namespace {
// Local-file sink: the bridge's own default, for callers that pass a plain path.
struct LocalFileSink : ByteSink {
	explicit LocalFileSink(std::string path) : path_(std::move(path)) {
		out_.open(path_, std::ios::binary | std::ios::trunc);
		if (!out_) {
			throw Error("openzl_bridge: could not open file for writing: " + path_);
		}
	}
	void Write(const char *data, size_t n) override {
		out_.write(data, static_cast<std::streamsize>(n));
		if (!out_) {
			throw Error("openzl_bridge: error writing file: " + path_);
		}
	}
	void Close() override {
		out_.close();
		if (!out_) {
			throw Error("openzl_bridge: error writing file: " + path_);
		}
	}
	void Abort() override {
		if (out_.is_open()) {
			out_.close();
		}
		std::remove(path_.c_str());
	}
	std::string path_;
	std::ofstream out_;
};
} // namespace

ChunkedArchiveWriter::ChunkedArchiveWriter(std::string path) : path_(path) {
	open_sink_ = [path]() {
		return std::unique_ptr<ByteSink>(new LocalFileSink(path));
	};
}

ChunkedArchiveWriter::ChunkedArchiveWriter(std::string label, SinkFactory open_sink)
    : path_(std::move(label)), open_sink_(std::move(open_sink)) {
}

ChunkedArchiveWriter::~ChunkedArchiveWriter() {
	if (!finished_) {
		try {
			Abort();
		} catch (...) {
		}
	}
}

void ChunkedArchiveWriter::SetContainerVersion(int version) {
	if (version < 1 || version > 3) {
		throw Error("openzl_bridge: container version must be 1, 2 or 3, got " + std::to_string(version));
	}
	if (num_chunks_) {
		throw Error("openzl_bridge: container version must be set before the first chunk");
	}
	version_ = version;
}

void ChunkedArchiveWriter::Append(const std::string &compressed_frame, uint64_t raw_size, const std::string &footer) {
	if (version_ == 1) {
		Append(compressed_frame);
		return;
	}
	// Version 2: always a container; footers follow the frames, the index follows the footers.
	if (!sink_) {
		sink_ = open_sink_();
		sink_->Write(version_ == 3 ? kContainerMagic3 : kContainerMagic2, kMagicLen);
		pos_ = kMagicLen;
	}
	num_chunks_++;
	ChunkRange r {pos_, compressed_frame.size()};
	r.raw_size = raw_size;
	r.footer_length = footer.size();
	ranges_.push_back(r);
	footers_.push_back(footer);
	sink_->Write(compressed_frame.data(), compressed_frame.size());
	pos_ += compressed_frame.size();
}

void ChunkedArchiveWriter::Append(const std::string &compressed_frame) {
	if (version_ >= 2) {
		throw Error("openzl_bridge: container versions 2 and 3 need each chunk's size and parquet footer");
	}
	num_chunks_++;
	if (num_chunks_ == 1) {
		first_ = compressed_frame;
		return;
	}
	if (num_chunks_ == 2) {
		sink_ = open_sink_();
		sink_->Write(kContainerMagic, kMagicLen);
		pos_ = kMagicLen;
		ranges_.push_back({pos_, first_.size()});
		sink_->Write(first_.data(), first_.size());
		pos_ += first_.size();
		first_.clear();
		first_.shrink_to_fit();
	}
	ranges_.push_back({pos_, compressed_frame.size()});
	sink_->Write(compressed_frame.data(), compressed_frame.size());
	pos_ += compressed_frame.size();
}

void ChunkedArchiveWriter::Finish() {
	if (num_chunks_ == 0) {
		throw Error("openzl_bridge: cannot finish an archive with no chunks: " + path_);
	}
	if (version_ >= 2) {
		std::string tail;
		for (size_t i = 0; i < ranges_.size(); i++) {
			ranges_[i].footer_offset = ranges_[i].footer_length ? pos_ : 0;
			tail += footers_[i];
			pos_ += footers_[i].size();
		}
		for (const auto &r : ranges_) {
			PutLE64(tail, r.offset);
			PutLE64(tail, r.length);
			PutLE64(tail, r.raw_size);
			PutLE64(tail, r.footer_offset);
			PutLE64(tail, r.footer_length);
		}
		PutLE64(tail, ranges_.size());
		tail.append(version_ == 3 ? kContainerMagic3 : kContainerMagic2, kMagicLen);
		sink_->Write(tail.data(), tail.size());
	} else if (num_chunks_ == 1) {
		// A one-chunk table stays a plain single-frame archive (no container).
		sink_ = open_sink_();
		sink_->Write(first_.data(), first_.size());
	} else {
		std::string trailer;
		for (const auto &r : ranges_) {
			PutLE64(trailer, r.offset);
			PutLE64(trailer, r.length);
		}
		PutLE64(trailer, ranges_.size());
		trailer.append(kContainerMagic, kMagicLen);
		sink_->Write(trailer.data(), trailer.size());
	}
	sink_->Close();
	sink_.reset();
	finished_ = true;
}

void ChunkedArchiveWriter::Abort() {
	finished_ = true;
	if (sink_) {
		auto sink = std::move(sink_);
		sink->Abort();
	}
}

// ---- decompress ----

std::string DecompressToBuffer(const std::string &input_path) {
	if (!FileExists(input_path)) {
		throw Error("openzl_bridge: input file not found: " + input_path);
	}
	std::vector<ChunkRange> ranges;
	if (ReadContainerIndex(input_path, ranges) && ranges.size() == 1) {
		return DecompressChunkToBuffer(input_path, 0); // a single-chunk (version 2) container
	}
	if (!ranges.empty()) {
		throw Error("openzl_bridge: " + input_path + " is a chunked archive (" + std::to_string(ranges.size()) +
		            " independent parquet chunks), which can't be a single parquet file. Read it with "
		            "read_openzl(), or write it out with COPY (SELECT * FROM read_openzl('...')) TO "
		            "'out.parquet'.");
	}
	try {
		std::string input = ReadFile(input_path);
		openzl::DCtx dctx;
		return dctx.decompressSerial(input);
	} catch (const Error &) {
		throw;
	} catch (const std::exception &e) {
		throw Error(std::string("openzl_bridge: decompress failed for ") + input_path + ": " + e.what());
	}
}

void Decompress(const std::string &input_path, const std::string &output_path) {
	WriteFile(output_path, DecompressToBuffer(input_path));
}

size_t ResolveParquetChunkBytes(const GraphOptions &g) {
	if (g.parquet_chunk_bytes != kAutoParquetChunkBytes) {
		return g.parquet_chunk_bytes;
	}
	const int effective = g.format_version == 0 ? ZL_MAX_FORMAT_VERSION : g.format_version;
	return effective >= ZL_CHUNK_VERSION_MIN ? kDefaultParquetChunkBytes : 0;
}

void ValidateGraphOptions(const GraphOptions &g) {
	if (g.profile != "parquet" && g.profile != "serial") {
		throw Error("openzl_bridge: unknown profile '" + g.profile + "' (expected 'parquet' or 'serial')");
	}
	if (g.format_version != 0 &&
	    (g.format_version < ZL_MIN_FORMAT_VERSION || g.format_version > ZL_MAX_FORMAT_VERSION)) {
		throw Error("openzl_bridge: format version " + std::to_string(g.format_version) +
		            " is outside the supported range " + std::to_string(ZL_MIN_FORMAT_VERSION) + ".." +
		            std::to_string(ZL_MAX_FORMAT_VERSION) + " (0 = newest)");
	}
	const int effective = g.format_version == 0 ? ZL_MAX_FORMAT_VERSION : g.format_version;
	if (g.parquet_chunk_bytes != kAutoParquetChunkBytes && g.parquet_chunk_bytes > 0 && g.profile == "parquet" &&
	    effective < ZL_CHUNK_VERSION_MIN) {
		throw Error("openzl_bridge: parquet chunking needs format version >= " + std::to_string(ZL_CHUNK_VERSION_MIN) +
		            " (got " + std::to_string(effective) + "); raise the format version or set the chunk size to 0");
	}
	if (g.parquet_chunk_bytes != kAutoParquetChunkBytes &&
	    g.parquet_chunk_bytes > static_cast<size_t>(std::numeric_limits<int>::max())) {
		throw Error("openzl_bridge: parquet chunk size is too large (max " +
		            std::to_string(std::numeric_limits<int>::max()) + " bytes)");
	}
}

// ---- compress ----

namespace {

// Shared by every public Compress* entry point below: `input` is already the
// full canonical-parquet bytes in memory (a public wrapper either read it
// from a file or was handed it directly), and `compressor_bytes` empty means
// "use the generic graph", non-empty means "deserialize this trained
// compressor instead". `error_label` names the input in error messages (a
// path when there is one, else something like "<in-memory input>"). Returns
// the compressed OpenZL frame; callers decide where it goes.
[[noreturn]] void ThrowTooLarge(size_t size, size_t max_input_bytes) {
	throw Error(
	    "openzl_bridge: input parquet too large for one compress call (" + std::to_string(size) + " bytes, limit " +
	    std::to_string(max_input_bytes) +
	    "): compression needs roughly 4x its input in RAM. COPY ... (FORMAT OPENZL) splits large "
	    "tables into chunks automatically (see CHUNK_SIZE_BYTES / openzl_chunk_size_bytes); to "
	    "compress this one file whole, raise the limit with SET openzl_max_compress_bytes (note: OpenZL documents "
	    "payloads over 500MB as undefined behavior).");
}

std::string CompressBytesImpl(const std::string &input, const std::string &error_label,
                              const std::string &compressor_bytes, int compression_level, size_t max_input_bytes,
                              const GraphOptions &graph) {
	ValidateGraphOptions(graph);
	if (!compressor_bytes.empty() && graph.profile != "parquet") {
		throw Error("openzl_bridge: a trained compressor is built on the parquet profile; it can't be combined with "
		            "profile '" +
		            graph.profile + "'");
	}
	if (input.size() > max_input_bytes) {
		ThrowTooLarge(input.size(), max_input_bytes);
	}
	try {
		// A trained compressor's serialized graph already encodes its own
		// column layout/clustering decisions; createCompressorFromSerialized
		// re-registers whatever custom dependencies it references (e.g. the
		// "Parquet Parser" graph) automatically, the same way it's built fresh
		// for the generic path below.
		std::unique_ptr<openzl::Compressor> trained_compressor;
		openzl::Compressor generic_compressor;
		openzl::Compressor *compressor;
		if (!compressor_bytes.empty()) {
			trained_compressor = openzl::custom_parsers::createCompressorFromSerialized(compressor_bytes, "");
			compressor = trained_compressor.get();
		} else {
			generic_compressor = graph.profile == "serial" ? BuildSerialCompressor()
			                                               : BuildParquetCompressor(ResolveParquetChunkBytes(graph));
			compressor = &generic_compressor;
		}

		openzl::CCtx cctx;
		// zli's CLI sets this implicitly to the newest format the linked
		// OpenZL build supports; we must set it explicitly when driving the
		// C++ API directly, or compression fails with "Format version is not
		// set" (ZL_CParam_formatVersion, gcparams.c).
		cctx.setParameter(openzl::CParam::FormatVersion,
		                  graph.format_version == 0 ? ZL_MAX_FORMAT_VERSION : graph.format_version);
		cctx.setParameter(openzl::CParam::CompressionLevel, compression_level);
		const bool permissive = graph.permissive < 0 ? !compressor_bytes.empty() : graph.permissive != 0;
		if (permissive) {
			cctx.setParameter(openzl::CParam::PermissiveCompression, 1); // ZL_TernaryParam_enable
		}
		cctx.refCompressor(*compressor);
		return cctx.compressSerial(input);
	} catch (const Error &) {
		throw;
	} catch (const std::exception &e) {
		if (std::string(e.what()).find("incompatible with requested format version") != std::string::npos) {
			throw Error("openzl_bridge: format version " +
			            std::to_string(graph.format_version == 0 ? ZL_MAX_FORMAT_VERSION : graph.format_version) +
			            " is too old for this data with the '" + graph.profile +
			            "' profile: the graph picked a codec that "
			            "needs a newer format (which codecs it needs depends on the data; e.g. the serial profile "
			            "needs roughly 24+). Raise openzl_format_version / FORMAT_VERSION.");
		}
		throw Error(std::string("openzl_bridge: compress failed for ") + error_label +
		            " (is it canonical parquet? uncompressed, plain-encoded, no dictionary): " + e.what());
	}
}

std::string LoadCompressorFile(const std::string &trained_compressor_path) {
	if (trained_compressor_path.empty()) {
		return std::string();
	}
	if (!FileExists(trained_compressor_path)) {
		throw Error("openzl_bridge: trained compressor file not found: " + trained_compressor_path);
	}
	return ReadFile(trained_compressor_path);
}

} // namespace

void CompressParquet(const std::string &input_parquet_path, const std::string &output_zl_path,
                     const std::string &trained_compressor_path, int compression_level, size_t max_input_bytes,
                     const GraphOptions &graph) {
	if (!FileExists(input_parquet_path)) {
		throw Error("openzl_bridge: input parquet file not found: " + input_parquet_path);
	}
	std::string compressor_bytes = LoadCompressorFile(trained_compressor_path);
	// Check the size before reading the file, so a too-large input is rejected
	// without first allocating a buffer the size of the input.
	if (internal::FileSize(input_parquet_path) > max_input_bytes) {
		ThrowTooLarge(internal::FileSize(input_parquet_path), max_input_bytes);
	}
	WriteFile(output_zl_path, CompressBytesImpl(ReadFile(input_parquet_path), input_parquet_path, compressor_bytes,
	                                            compression_level, max_input_bytes, graph));
}

void CompressParquetWithCompressorBytes(const std::string &input_parquet_path, const std::string &output_zl_path,
                                        const std::string &compressor_bytes, int compression_level,
                                        size_t max_input_bytes, const GraphOptions &graph) {
	if (!FileExists(input_parquet_path)) {
		throw Error("openzl_bridge: input parquet file not found: " + input_parquet_path);
	}
	if (compressor_bytes.empty()) {
		throw Error("openzl_bridge: compressor_bytes must be non-empty (use CompressParquet() for the generic graph)");
	}
	if (internal::FileSize(input_parquet_path) > max_input_bytes) {
		ThrowTooLarge(internal::FileSize(input_parquet_path), max_input_bytes);
	}
	WriteFile(output_zl_path, CompressBytesImpl(ReadFile(input_parquet_path), input_parquet_path, compressor_bytes,
	                                            compression_level, max_input_bytes, graph));
}

void CompressParquetBytes(const std::string &canonical_parquet_bytes, const std::string &output_zl_path,
                          const std::string &trained_compressor_path, int compression_level, size_t max_input_bytes,
                          const GraphOptions &graph) {
	WriteFile(output_zl_path, CompressParquetBytesToString(canonical_parquet_bytes, trained_compressor_path,
	                                                       compression_level, max_input_bytes, graph));
}

std::string CompressParquetBytesToString(const std::string &canonical_parquet_bytes,
                                         const std::string &trained_compressor_path, int compression_level,
                                         size_t max_input_bytes, const GraphOptions &graph) {
	return CompressBytesImpl(canonical_parquet_bytes, "<in-memory input>", LoadCompressorFile(trained_compressor_path),
	                         compression_level, max_input_bytes, graph);
}

} // namespace openzl_bridge
