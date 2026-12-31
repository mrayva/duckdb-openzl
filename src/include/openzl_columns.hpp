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

// Merges parquet files staged from disjoint sets of top-level columns of the same rows into one parquet file. Each
// part must have the same row groups (same row counts). order[i] = {part, top-level field within that part} gives the
// merged file's i-th top-level column; a field may appear at most once, and a part's fields may be left out (so two
// parts can hold alternative encodings of the same columns). Column chunks are copied as they
// are (with their offsets rebased); bloom filters, page indexes and sorting columns are dropped, as
// SplitParquetColumns drops them. The footer's other fields come from part 0. Returns false -- the caller can't use
// the parts -- for anything it doesn't handle: mismatched row groups, encryption, a malformed footer.
bool MergeParquetColumns(const std::vector<const std::string *> &parts,
                         const std::vector<std::pair<size_t, size_t>> &order, std::string &out);

// A parquet leaf column as its footer's schema describes it (native scan).
struct ParquetLeaf {
	std::string name;            // the top-level field's name ("" for a leaf nested inside a group)
	int64_t physical_type = -1;  // parquet Type: 1 INT32, 2 INT64, 4 FLOAT, 5 DOUBLE, ...
	int64_t converted_type = -1; // parquet ConvertedType, -1 if absent (5 = DECIMAL)
	int64_t scale = 0, precision = 0;
	int64_t repetition = 0; // 0 REQUIRED, 1 OPTIONAL, 2 REPEATED
	bool has_logical_type = false;
};
// The leaves of a parquet footer (FileMetaData, its 4-byte length and "PAR1"), depth-first. False if malformed.
bool ParquetLeaves(const std::string &footer, std::vector<ParquetLeaf> &out);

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

// The native scan's view of a column bundle (one chunk of an archive): per row group and leaf, which column file
// (mini) holds the column chunk, which of that file's row groups it is, and the chunk's encodings and statistics.
struct ColumnChunkStats {
	bool has_min_max = false;
	std::string min, max;                      // plain-encoded min_value / max_value
	bool min_exact = false, max_exact = false; // is_min_value_exact / is_max_value_exact (else possibly truncated)
	bool has_null_count = false;
	int64_t null_count = 0;
};
struct ColumnChunkLayout {
	uint64_t mini = 0;           // index into the bundle's columns (BundleIndex::columns)
	uint64_t mini_row_group = 0; // row group within that column file
	int64_t codec = 0;           // parquet CompressionCodec (0 = uncompressed)
	std::vector<int64_t> encodings;
	ColumnChunkStats stats;
};
struct RowGroupLayout {
	uint64_t num_rows = 0;
	std::vector<ColumnChunkLayout> columns; // per leaf
};
struct ChunkLayout {
	std::vector<ParquetLeaf> leaves;
	std::vector<RowGroupLayout> row_groups;
	std::vector<BundleColumn> minis; // frame offset / length / decompressed size, relative to the bundle
};
// From a bundle's index and its stored parquet footer (FileMetaData, its 4-byte length and "PAR1"). False if they
// don't describe each other.
bool DescribeBundleChunk(const BundleIndex &index, const std::string &footer, ChunkLayout &out);
// The same from the footer alone: leaves, row groups, encodings and statistics, but no frames (minis empty, every
// ColumnChunkLayout's mini and mini_row_group 0).
bool DescribeChunkFooter(const std::string &footer, ChunkLayout &out);

// The column chunks of a decompressed single-leaf column file (mini), one per row group: where they start (the
// dictionary page if any) and how many bytes and rows they hold. False if it isn't one.
struct ColumnFileChunk {
	uint64_t offset = 0, size = 0, num_rows = 0;
};
bool ParseColumnFile(const char *file, size_t size, std::vector<ColumnFileChunk> &out);

// Decodes one uncompressed column chunk of a flat leaf of fixed-width values (`width` bytes: INT32, INT64, FLOAT,
// DOUBLE) -- PLAIN or dictionary-encoded (PLAIN dictionary), V1 or V2 data pages -- into values[0..rows * width):
// row i's value at i * width, zero for a NULL. `valid` stays empty when no row is NULL, else gets one byte per row
// (1 = has a value). `optional`: the leaf is OPTIONAL (has definition levels). False with `error` set for anything
// else.
bool DecodeFixedWidthChunk(const char *chunk, size_t size, uint64_t rows, size_t width, bool optional, char *values,
                           std::vector<uint8_t> &valid, std::string &error);
// With `indexes` (rows entries), a chunk whose data pages are all dictionary-encoded comes back as
// `dictionary_encoded`: indexes[i] into `dictionary` (plain values, width bytes each; its entry count for a NULL), and
// `values` untouched.
bool DecodeFixedWidthChunk(const char *chunk, size_t size, uint64_t rows, size_t width, bool optional, char *values,
                           uint32_t *indexes, std::string &dictionary, bool &dictionary_encoded,
                           std::vector<uint8_t> &valid, std::string &error);

// A BYTE_ARRAY value inside a decoded buffer: 16 bytes (also with 32-bit pointers, as on wasm), so a caller can turn
// an array of them into its own 16-byte string type in place. {nullptr, 0} for a NULL.
struct alignas(8) ByteArrayRef {
	const char *data = nullptr;
	uint32_t length = 0;
	uint32_t unused = 0;
};
static_assert(sizeof(ByteArrayRef) == 16, "ByteArrayRef is 16 bytes");
// The same for a flat BYTE_ARRAY leaf: values[i] refers into `chunk` (which must outlive them). `validate`, if given,
// checks each distinct value (each dictionary entry once, each plain value) and fails the decode on false.
// With `indexes` (rows entries), a chunk whose data pages are all dictionary-encoded comes back as
// `dictionary_encoded`: indexes[i] into `dictionary` (dictionary.size() for a NULL) and `values` untouched; otherwise
// as references in `values`.
bool DecodeByteArrayChunk(const char *chunk, size_t size, uint64_t rows, bool optional, ByteArrayRef *values,
                          uint32_t *indexes, bool (*validate)(const char *, size_t),
                          std::vector<ByteArrayRef> &dictionary, bool &dictionary_encoded, std::vector<uint8_t> &valid,
                          std::string &error);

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
// The compress callback gets each mini with its has_dictionary flag; see ColumnUsesSerialGraph.
std::string CompressColumnsToBundle(const ColumnSplit &split, size_t threads,
                                    const std::function<std::string(const std::string &, bool)> &compress);

// Whether a mini compresses with the serial graph instead of the parquet graph: with dictionary pages, which the
// parquet graph rejects.
inline bool ColumnUsesSerialGraph(bool has_dictionary) {
	return has_dictionary;
}

// Rebuilds the original parquet bytes from a whole bundle (decompresses every column). Throws Error.
std::string ReassembleBundle(const std::string &bundle, const std::string &label);

} // namespace openzl_bridge
