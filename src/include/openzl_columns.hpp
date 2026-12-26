#pragma once

// Per-column storage of a canonical parquet chunk ("column bundle", container version 3).
//
// A chunk is split into one single-column parquet file per leaf column: the column's chunks from every row group,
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
	std::vector<std::string> minis; // one single-column canonical parquet file per leaf column
	std::vector<ColumnSegment> segments;
	std::vector<RawPiece> raw;
	uint64_t total_size = 0;
};

// Splits a canonical parquet file per column. Returns false -- leave the chunk whole -- for anything it doesn't
// handle: nested schemas, encryption, a malformed footer, overlapping or out-of-range column chunks.
bool SplitParquetColumns(const std::string &parquet, ColumnSplit &out);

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

// Rebuilds the original parquet bytes from a whole bundle (decompresses every column). Throws Error.
std::string ReassembleBundle(const std::string &bundle, const std::string &label);

} // namespace openzl_bridge
