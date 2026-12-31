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

// A BYTE_ARRAY value inside a decoded buffer: 16 bytes (also with 32-bit pointers, as on wasm), so a caller can turn
// an array of them into its own 16-byte string type in place. {nullptr, 0} for a NULL.
struct alignas(8) ByteArrayRef {
	const char *data = nullptr;
	uint32_t length = 0;
	uint32_t unused = 0;
};
static_assert(sizeof(ByteArrayRef) == 16, "ByteArrayRef is 16 bytes");

// An RLE / bit-packed hybrid run sequence read a few values at a time (Parquet's definition levels and dictionary
// indexes), resuming where the last read stopped.
class HybridReader {
public:
	void Init(const uint8_t *begin, const uint8_t *end, uint32_t bit_width);
	// The next `count` values into out[0..count); false if the bytes run out or are malformed.
	bool Next(uint64_t count, uint32_t *out);

private:
	const uint8_t *p = nullptr, *end = nullptr;
	uint32_t bit_width = 0;
	uint64_t rle_left = 0; // values left in the current RLE run
	uint32_t rle_value = 0;
	const uint8_t *groups = nullptr; // the current bit-packed run's next group
	uint64_t groups_left = 0;
	uint32_t buffered[8];
	uint32_t buffered_pos = 8; // values of a group unpacked but not yet returned: buffered[buffered_pos..8)
};

// Reads one uncompressed column chunk of a flat leaf -- fixed-width values (`width` 4 or 8: INT32, INT64, FLOAT,
// DOUBLE) or BYTE_ARRAY (`width` 0) -- PLAIN or dictionary-encoded (PLAIN dictionary), V1 or V2 data pages, a
// vector's worth of rows at a time. Open reads the page headers and the dictionary; Read and Skip then go through the
// rows in order. BYTE_ARRAY references point into `chunk`, which must outlive them; `validate`, if given, checks each
// distinct value (each dictionary entry once, each plain value read) and fails on false. False with `error` set for
// anything else (malformed pages, an index out of range, ...).
class ColumnChunkReader {
public:
	bool Open(const char *chunk, size_t size, uint64_t rows, size_t width, bool optional,
	          bool (*validate)(const char *, size_t), std::string &error);
	// A dictionary page, and every data page dictionary-encoded: Read gives dictionary indexes.
	bool DictionaryEncoded() const {
		return dictionary_encoded;
	}
	uint64_t DictionaryCount() const {
		return dictionary_count;
	}
	const std::string &FixedDictionary() const { // fixed width: DictionaryCount() values, `width` bytes each
		return fixed_dictionary;
	}
	const std::vector<ByteArrayRef> &ByteDictionary() const { // BYTE_ARRAY
		return byte_dictionary;
	}
	// The next `count` rows. DictionaryEncoded(): out is uint32_t indexes, DictionaryCount() for a NULL. Otherwise
	// values: fixed width, `width` bytes per row, zero for a NULL; BYTE_ARRAY, a ByteArrayRef per row, {} for a NULL.
	// valid[k] = 0 for a NULL row, 1 otherwise; `any_null` tells whether any row was NULL.
	bool Read(uint64_t count, void *out, uint8_t *valid, bool &any_null, std::string &error);
	// Moves past `count` rows (checked as Read checks them).
	bool Skip(uint64_t count, std::string &error);

private:
	struct Page {
		int64_t encoding;
		uint64_t num_values;
		const uint8_t *def_begin, *def_end; // definition levels (OPTIONAL only)
		const uint8_t *values_begin, *values_end;
		bool dictionary_before; // a dictionary page came before it
	};
	bool StartPage(std::string &error);
	size_t width = 0;
	bool optional = false;
	bool (*validate)(const char *, size_t) = nullptr;
	std::vector<Page> pages;
	size_t next_page = 0;
	uint64_t page_left = 0; // rows of the current page not yet read
	bool page_dictionary = false;
	bool page_bit_width_read = false; // a dictionary page's index bit width (its first value byte) read
	const uint8_t *plain = nullptr;   // a plain page's next value
	HybridReader levels, indexes;
	bool dictionary_encoded = false;
	bool has_dictionary = false;
	uint64_t dictionary_count = 0;
	std::string fixed_dictionary;
	std::vector<ByteArrayRef> byte_dictionary;
	std::vector<uint32_t> level_buffer, index_buffer; // per Read: levels, non-NULL rows' indexes
	std::vector<char> skip_buffer;
	std::vector<uint8_t> skip_valid;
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
