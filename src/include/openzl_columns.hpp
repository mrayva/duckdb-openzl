#pragma once

// Per-column storage of a canonical parquet chunk ("column bundle", container version 3).
//
// A chunk is split into one single-column parquet file per top-level column: the column's chunks (for a nested
// column, all its leaves' chunks) from every row group,
// byte for byte, behind "PAR1" and in front of a generated one-column footer. Each of those compresses separately
// with OpenZL's parquet graph, so a reader that needs a few columns decompresses only those. Every byte of the
// original file maps either into one of the single-column files or into a stored "raw" piece (magic, page indexes,
// footer), so the original is served -- and can be reassembled -- exactly.
//
// Bundle layout (all integers u64 little-endian; offsets relative to the bundle's first byte):
//   "OZLCOLS1" | header_len | n_cols | n_segs | n_raw
//   | n_cols x (frame_off, frame_len, mini_size)
//   | n_segs x (logical_start, length, column, mini_offset)
//   | n_raw  x (logical_start, length, data_off)
//   | raw piece bytes                                  <- header_len ends here
//   | column frames
// No DuckDB dependency, like the rest of the bridge.

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "openzl_bridge.hpp"

namespace openzl_bridge {

struct ColumnSegment {
	uint64_t logical_start = 0;
	uint64_t length = 0;
	uint64_t column = 0;
	uint64_t mini_offset = 0; // where these bytes sit in the column's single-column parquet file
};

struct RawPiece {
	uint64_t logical_start = 0;
	std::string bytes;
};

struct ColumnSplit {
	std::vector<std::string> minis;   // one single-column parquet file per top-level column (and run of row groups)
	std::vector<bool> has_dictionary; // per mini: some of its column chunks have dictionary pages
	std::vector<bool> has_float;      // per mini: some of its column chunks hold FLOAT or DOUBLE values
	std::vector<ColumnSegment> segments;
	std::vector<RawPiece> raw;
	uint64_t total_size = 0;
};

// Splits a canonical parquet file per top-level column (a struct, list or map column keeps all its leaves in one
// single-column file). Returns false -- leave the chunk whole -- for anything it doesn't handle: encryption, a
// malformed footer or schema, overlapping or out-of-range column chunks.
// column_frame_bytes: each single-column file covers consecutive row groups until that column's bytes reach this size
// (0 = all row groups in one file), so a query whose filter rules out row groups decompresses only the frames of the
// ones it reads, while small columns and small row groups still compress in large frames.
constexpr size_t kDefaultColumnFrameBytes = 1 << 20;
bool SplitParquetColumns(const std::string &parquet, ColumnSplit &out, size_t column_frame_bytes = 0);

// Lays out a bundle from a split and the compressed frame of each single-column file (same order as split.minis).
std::string BuildColumnBundle(const ColumnSplit &split, const std::vector<std::string> &frames);

bool IsColumnBundle(const std::string &prefix);

struct BundleColumn {
	uint64_t frame_offset = 0;
	uint64_t frame_length = 0;
	uint64_t mini_size = 0;
};

struct BundleIndex {
	std::vector<BundleColumn> columns;
	std::vector<ColumnSegment> segments; // sorted by logical_start
	std::vector<RawPiece> raw;           // sorted by logical_start
	uint64_t header_length = 0;
	uint64_t total_size = 0; // logical (original parquet) size
};

// Reads a bundle's header and raw pieces with two range reads (offsets relative to the bundle). Throws Error.
BundleIndex ReadBundleIndex(uint64_t bundle_length, const std::function<std::string(uint64_t, uint64_t)> &read,
                            const std::string &label);

// For each column (mini) of a bundle, the parquet leaf its first column chunk belongs to, read from the chunk's stored
// parquet footer (`footer`: FileMetaData, its 4-byte length and "PAR1"). A top-level field's minis are consecutive and
// all start at the field's first leaf, so equal neighbours are runs of one field, laid out back to back -- what a
// reader can fetch ahead together. Empty if the footer doesn't describe the bundle's column chunks.
std::vector<uint64_t> BundleColumnLeaves(const BundleIndex &index, const std::string &footer);

// Runs work(i) for i in [0, n) on up to `threads` threads (the caller's included), larger `sizes` first; rethrows the
// first exception. Helper threads get a 16MB stack, like the COPY compression pool: OpenZL's graph compression nests
// deeply.
void ParallelFor(size_t n, size_t threads, const std::vector<size_t> &sizes, const std::function<void(size_t)> &work);

// Compresses a split's single-column files with compress(mini) on up to `threads` threads and lays out the bundle.
// The compress callback gets each mini with its has_dictionary and has_float flags; see ColumnUsesSerialGraph.
std::string CompressColumnsToBundle(const ColumnSplit &split, size_t threads,
                                    const std::function<std::string(const std::string &, bool, bool)> &compress);

// MinGW builds: OpenZL's parquet graph segfaults compressing non-integer DOUBLE columns there (not on Linux or macOS,
// clean under AddressSanitizer; independent of threads, stack size and container version), while the serial graph
// compresses the same data fine. So FLOAT/DOUBLE columns take the serial graph on MinGW.
#if defined(__MINGW32__)
constexpr bool kFloatsUseSerialGraph = true;
#else
constexpr bool kFloatsUseSerialGraph = false;
#endif

// Whether a mini compresses with the serial graph instead of the parquet graph: always with dictionary pages (the
// parquet graph rejects them), and on MinGW for FLOAT/DOUBLE columns. The serial graph needs frame format 24+: on
// MinGW, a FLOAT/DOUBLE column with an older pinned format is an error rather than the parquet graph's crash.
inline bool ColumnUsesSerialGraph(bool has_dictionary, bool has_float, int format_version) {
	if (has_dictionary) {
		return true;
	}
	if (!kFloatsUseSerialGraph || !has_float) {
		return false;
	}
	if (format_version != 0 && format_version < 24) {
		throw Error("openzl_bridge: format version " + std::to_string(format_version) +
		            " is too old for this data on this build: FLOAT/DOUBLE columns compress with the serial graph on "
		            "MinGW (the parquet graph crashes on them there), which needs format version 24 or later. Raise "
		            "FORMAT_VERSION, or store the column as DECIMAL.");
	}
	return true;
}

// Rebuilds the original parquet bytes from a whole bundle (decompresses every column). Throws Error.
std::string ReassembleBundle(const std::string &bundle, const std::string &label);

} // namespace openzl_bridge
