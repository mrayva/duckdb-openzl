#include "openzl_columns.hpp"

#include "openzl_bridge.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#if defined(__MINGW32__) || defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#define OPENZL_COLUMNS_PTHREAD 1
#endif

namespace openzl_bridge {

namespace {

// ---------------------------------------------------------------------------------------------------------------
// A minimal Thrift compact-protocol codec: parses any struct into a generic tree and writes it back, so the parquet
// footer can be edited field by field without generated code. Only what parquet footers use is supported (no maps
// of maps etc. -- maps are parsed and written generically all the same).
// ---------------------------------------------------------------------------------------------------------------

enum CType : uint8_t {
	CT_STOP = 0,
	CT_TRUE = 1,
	CT_FALSE = 2,
	CT_BYTE = 3,
	CT_I16 = 4,
	CT_I32 = 5,
	CT_I64 = 6,
	CT_DOUBLE = 7,
	CT_BINARY = 8,
	CT_LIST = 9,
	CT_SET = 10,
	CT_MAP = 11,
	CT_STRUCT = 12
};

struct TValue;
using TField = std::pair<int16_t, TValue>;

struct TValue {
	uint8_t type = CT_STOP; // for booleans: CT_TRUE / CT_FALSE
	int64_t i = 0;
	std::string bin; // BINARY; also the raw 8 bytes of a DOUBLE
	uint8_t elem_type = 0, key_type = 0;
	std::vector<TValue> elems;  // LIST/SET elements; MAP keys and values interleaved
	std::vector<TField> fields; // STRUCT

	TValue *Field(int16_t id) {
		for (auto &f : fields) {
			if (f.first == id) {
				return &f.second;
			}
		}
		return nullptr;
	}
	void Remove(int16_t id) {
		fields.erase(std::remove_if(fields.begin(), fields.end(), [id](const TField &f) { return f.first == id; }),
		             fields.end());
	}
	void SetInt(int16_t id, uint8_t type_p, int64_t v) {
		if (auto f = Field(id)) {
			f->type = type_p;
			f->i = v;
			return;
		}
		TValue n;
		n.type = type_p;
		n.i = v;
		fields.emplace_back(id, std::move(n));
		std::sort(fields.begin(), fields.end(), [](const TField &a, const TField &b) { return a.first < b.first; });
	}
};

struct Malformed {};

class TReader {
public:
	TReader(const uint8_t *p, size_t n) : p_(p), end_(p + n) {
	}
	const uint8_t *Pos() const {
		return p_;
	}
	TValue ReadStruct(int depth = 0) {
		if (depth > 32) {
			throw Malformed();
		}
		TValue v;
		v.type = CT_STRUCT;
		int16_t last = 0;
		while (true) {
			uint8_t b = Byte();
			uint8_t t = b & 0x0F;
			if (t == CT_STOP) {
				break;
			}
			int16_t id;
			uint8_t delta = b >> 4;
			if (delta) {
				id = static_cast<int16_t>(last + delta);
			} else {
				id = static_cast<int16_t>(Zig(Varint()));
			}
			last = id;
			v.fields.emplace_back(id, ReadValue(t, depth + 1));
		}
		return v;
	}

private:
	uint8_t Byte() {
		if (p_ >= end_) {
			throw Malformed();
		}
		return *p_++;
	}
	uint64_t Varint() {
		uint64_t r = 0;
		for (int shift = 0; shift < 64; shift += 7) {
			uint8_t b = Byte();
			r |= uint64_t(b & 0x7F) << shift;
			if (!(b & 0x80)) {
				return r;
			}
		}
		throw Malformed();
	}
	static int64_t Zig(uint64_t n) {
		return static_cast<int64_t>(n >> 1) ^ -static_cast<int64_t>(n & 1);
	}
	TValue ReadValue(uint8_t t, int depth) {
		TValue v;
		v.type = t;
		switch (t) {
		case CT_TRUE:
		case CT_FALSE:
			break;
		case CT_BYTE:
			v.i = static_cast<int8_t>(Byte());
			break;
		case CT_I16:
		case CT_I32:
		case CT_I64:
			v.i = Zig(Varint());
			break;
		case CT_DOUBLE:
			if (end_ - p_ < 8) {
				throw Malformed();
			}
			v.bin.assign(reinterpret_cast<const char *>(p_), 8);
			p_ += 8;
			break;
		case CT_BINARY: {
			uint64_t n = Varint();
			if (n > static_cast<uint64_t>(end_ - p_)) {
				throw Malformed();
			}
			v.bin.assign(reinterpret_cast<const char *>(p_), n);
			p_ += n;
			break;
		}
		case CT_LIST:
		case CT_SET: {
			uint8_t h = Byte();
			uint64_t n = h >> 4;
			if (n == 15) {
				n = Varint();
			}
			v.elem_type = h & 0x0F;
			if (n > static_cast<uint64_t>(end_ - p_)) {
				throw Malformed(); // every element takes at least one byte
			}
			for (uint64_t k = 0; k < n; k++) {
				v.elems.push_back(ReadElem(v.elem_type, depth));
			}
			break;
		}
		case CT_MAP: {
			uint64_t n = Varint();
			if (n) {
				uint8_t kv = Byte();
				v.key_type = kv >> 4;
				v.elem_type = kv & 0x0F;
				if (n > static_cast<uint64_t>(end_ - p_)) {
					throw Malformed();
				}
				for (uint64_t k = 0; k < n; k++) {
					v.elems.push_back(ReadElem(v.key_type, depth));
					v.elems.push_back(ReadElem(v.elem_type, depth));
				}
			}
			break;
		}
		case CT_STRUCT:
			return ReadStruct(depth);
		default:
			throw Malformed();
		}
		return v;
	}
	TValue ReadElem(uint8_t t, int depth) {
		if (t == CT_TRUE || t == CT_FALSE) { // a boolean element is one byte: 1 = true, 2 (or 0) = false
			TValue v;
			v.type = Byte() == CT_TRUE ? CT_TRUE : CT_FALSE;
			return v;
		}
		return ReadValue(t, depth);
	}

	const uint8_t *p_;
	const uint8_t *end_;
};

class TWriter {
public:
	std::string out;
	void WriteStruct(const TValue &v) {
		int16_t last = 0;
		for (auto &f : v.fields) {
			uint8_t t = f.second.type;
			int delta = f.first - last;
			if (delta > 0 && delta <= 15) {
				out.push_back(static_cast<char>((delta << 4) | t));
			} else {
				out.push_back(static_cast<char>(t));
				Varint(Zag(f.first));
			}
			last = f.first;
			WriteValue(f.second);
		}
		out.push_back(static_cast<char>(CT_STOP));
	}

private:
	void Varint(uint64_t n) {
		while (n >= 0x80) {
			out.push_back(static_cast<char>((n & 0x7F) | 0x80));
			n >>= 7;
		}
		out.push_back(static_cast<char>(n));
	}
	static uint64_t Zag(int64_t n) {
		return (static_cast<uint64_t>(n) << 1) ^ static_cast<uint64_t>(n >> 63);
	}
	void WriteValue(const TValue &v) {
		switch (v.type) {
		case CT_TRUE:
		case CT_FALSE:
			break; // encoded in the field header
		case CT_BYTE:
			out.push_back(static_cast<char>(v.i));
			break;
		case CT_I16:
		case CT_I32:
		case CT_I64:
			Varint(Zag(v.i));
			break;
		case CT_DOUBLE:
			out += v.bin;
			break;
		case CT_BINARY:
			Varint(v.bin.size());
			out += v.bin;
			break;
		case CT_LIST:
		case CT_SET:
			if (v.elems.size() < 15) {
				out.push_back(static_cast<char>((v.elems.size() << 4) | v.elem_type));
			} else {
				out.push_back(static_cast<char>(0xF0 | v.elem_type));
				Varint(v.elems.size());
			}
			for (auto &e : v.elems) {
				WriteElem(e);
			}
			break;
		case CT_MAP:
			Varint(v.elems.size() / 2);
			if (!v.elems.empty()) {
				out.push_back(static_cast<char>((v.key_type << 4) | v.elem_type));
				for (auto &e : v.elems) {
					WriteElem(e);
				}
			}
			break;
		case CT_STRUCT:
			WriteStruct(v);
			break;
		}
	}
	void WriteElem(const TValue &e) {
		if (e.type == CT_TRUE || e.type == CT_FALSE) {
			out.push_back(static_cast<char>(e.type));
			return;
		}
		WriteValue(e);
	}
};

// Parquet thrift field ids used below.
namespace fmd { // FileMetaData
constexpr int16_t SCHEMA = 2, NUM_ROWS = 3, ROW_GROUPS = 4, KEY_VALUE_METADATA = 5, COLUMN_ORDERS = 7,
                  ENCRYPTION_ALGORITHM = 8, FOOTER_SIGNING_KEY = 9;
}
namespace se { // SchemaElement
constexpr int16_t NUM_CHILDREN = 5;
}
namespace rg { // RowGroup
constexpr int16_t NUM_ROWS = 3;
constexpr int16_t COLUMNS = 1, TOTAL_BYTE_SIZE = 2, SORTING_COLUMNS = 4, FILE_OFFSET = 5, TOTAL_COMPRESSED_SIZE = 6;
} // namespace rg
namespace cc { // ColumnChunk
constexpr int16_t FILE_PATH = 1, FILE_OFFSET = 2, META_DATA = 3, OFFSET_INDEX_OFFSET = 4, OFFSET_INDEX_LENGTH = 5,
                  COLUMN_INDEX_OFFSET = 6, COLUMN_INDEX_LENGTH = 7, CRYPTO = 8, ENCRYPTED_METADATA = 9;
}
namespace cmd { // ColumnMetaData
constexpr int16_t ENCODINGS = 2, TOTAL_UNCOMPRESSED_SIZE = 6, TOTAL_COMPRESSED_SIZE = 7, DATA_PAGE_OFFSET = 9,
                  INDEX_PAGE_OFFSET = 10, DICTIONARY_PAGE_OFFSET = 11, BLOOM_FILTER_OFFSET = 14,
                  BLOOM_FILTER_LENGTH = 15;
constexpr int16_t TYPE = 1;
constexpr int64_t ENCODING_PLAIN_DICTIONARY = 2, ENCODING_RLE_DICTIONARY = 8, TYPE_FLOAT = 4, TYPE_DOUBLE = 5;
} // namespace cmd

const char kBundleMagic[8] = {'O', 'Z', 'L', 'C', 'O', 'L', 'S', '1'};
constexpr uint64_t kBundleFixed = 8 + 4 * 8;

void PutU64(std::string &s, uint64_t v) {
	for (int k = 0; k < 8; k++) {
		s.push_back(static_cast<char>((v >> (8 * k)) & 0xFF));
	}
}
uint64_t GetU64(const std::string &s, size_t at) {
	uint64_t v = 0;
	for (int k = 7; k >= 0; k--) {
		v = (v << 8) | static_cast<uint8_t>(s[at + k]);
	}
	return v;
}

} // namespace

namespace {
// A top-level field of a parquet schema: its subtree in the depth-first schema list and its leaves (column chunks).
struct SchemaField {
	size_t schema_begin, schema_end; // [begin, end) in the schema list
	size_t leaf_begin, leaf_end;     // [begin, end) among the leaves
};

// Parses a parquet file's footer. False if it isn't a plain (unencrypted) parquet file with a footer.
bool ReadParquetFooter(const std::string &parquet, TValue &meta, size_t &footer_start) {
	const size_t n = parquet.size();
	if (n < 12 || parquet.compare(0, 4, "PAR1") != 0 || parquet.compare(n - 4, 4, "PAR1") != 0) {
		return false;
	}
	uint32_t footer_len = 0;
	memcpy(&footer_len, parquet.data() + n - 8, 4); // little-endian hosts only, like the rest of the bridge
	if (footer_len == 0 || footer_len > n - 12) {
		return false;
	}
	footer_start = n - 8 - footer_len;
	try {
		TReader reader(reinterpret_cast<const uint8_t *>(parquet.data()) + footer_start, footer_len);
		meta = reader.ReadStruct();
	} catch (const Malformed &) {
		return false;
	}
	return !meta.Field(fmd::ENCRYPTION_ALGORITHM) && !meta.Field(fmd::FOOTER_SIGNING_KEY);
}

// The top-level fields of a depth-first schema list (root first). False if the list is malformed.
bool SchemaFields(const TValue &schema, std::vector<SchemaField> &fields, size_t &n_leaves) {
	fields.clear();
	n_leaves = 0;
	if (schema.type != CT_LIST || schema.elems.size() < 2) {
		return false;
	}
	auto root_children = const_cast<TValue &>(schema.elems[0]).Field(se::NUM_CHILDREN);
	if (!root_children || root_children->i <= 0) {
		return false;
	}
	size_t pos = 1;
	for (int64_t f = 0; f < root_children->i; f++) {
		SchemaField field {pos, pos, n_leaves, n_leaves};
		size_t pending = 1; // schema elements still to visit in this subtree
		while (pending > 0) {
			if (pos >= schema.elems.size()) {
				return false;
			}
			auto nc = const_cast<TValue &>(schema.elems[pos]).Field(se::NUM_CHILDREN);
			const int64_t children = nc ? nc->i : 0;
			if (children < 0 || children > 100000) {
				return false;
			}
			pending--;
			if (children == 0) {
				n_leaves++;
			} else {
				pending += static_cast<size_t>(children);
			}
			pos++;
		}
		field.schema_end = pos;
		field.leaf_end = n_leaves;
		fields.push_back(field);
	}
	return pos == schema.elems.size() && n_leaves > 0;
}
} // namespace

bool ParquetLeaves(const std::string &footer, std::vector<ParquetLeaf> &out) {
	out.clear();
	if (footer.size() < 12 || footer.compare(footer.size() - 4, 4, "PAR1") != 0) {
		return false;
	}
	TValue meta;
	try {
		TReader reader(reinterpret_cast<const uint8_t *>(footer.data()), footer.size() - 8);
		meta = reader.ReadStruct();
	} catch (const Malformed &) {
		return false;
	}
	auto schema = meta.Field(fmd::SCHEMA);
	std::vector<SchemaField> fields;
	size_t n_leaves = 0;
	if (!schema || !SchemaFields(*schema, fields, n_leaves)) {
		return false;
	}
	for (auto &field : fields) {
		for (size_t e = field.schema_begin; e < field.schema_end; e++) {
			auto &element = schema->elems[e];
			auto nc = element.Field(se::NUM_CHILDREN);
			if (nc && nc->i > 0) {
				continue;
			}
			ParquetLeaf leaf;
			if (field.schema_end - field.schema_begin == 1) {
				if (auto name = element.Field(4)) {
					leaf.name = name->bin;
				}
			}
			auto get = [&](int16_t id, int64_t dflt) {
				auto f = element.Field(id);
				return f ? f->i : dflt;
			};
			leaf.physical_type = get(1, -1);
			leaf.repetition = get(3, 0);
			leaf.converted_type = get(6, -1);
			leaf.scale = get(7, 0);
			leaf.precision = get(8, 0);
			leaf.has_logical_type = element.Field(10) != nullptr;
			out.push_back(std::move(leaf));
		}
	}
	return out.size() == n_leaves;
}

namespace {
// Parquet thrift field ids of the page headers and statistics the native scan reads.
namespace ph { // PageHeader
constexpr int16_t TYPE = 1, COMPRESSED_PAGE_SIZE = 3, DATA_PAGE_HEADER = 5, DICTIONARY_PAGE_HEADER = 7,
                  DATA_PAGE_HEADER_V2 = 8;
constexpr int64_t DATA_PAGE = 0, DICTIONARY_PAGE = 2, DATA_PAGE_V2 = 3;
} // namespace ph
namespace dph { // DataPageHeader
constexpr int16_t NUM_VALUES = 1, ENCODING = 2;
}
namespace dph2 { // DataPageHeaderV2
constexpr int16_t NUM_VALUES = 1, NUM_NULLS = 2, NUM_ROWS = 3, ENCODING = 4, DEF_LENGTH = 5, REP_LENGTH = 6,
                  IS_COMPRESSED = 7;
}
namespace dictph { // DictionaryPageHeader
constexpr int16_t NUM_VALUES = 1, ENCODING = 2;
}
namespace st { // Statistics
constexpr int16_t NULL_COUNT = 3, MAX_VALUE = 5, MIN_VALUE = 6, IS_MAX_VALUE_EXACT = 7, IS_MIN_VALUE_EXACT = 8;
}
constexpr int64_t ENC_PLAIN = 0, ENC_PLAIN_DICTIONARY = 2, ENC_RLE = 3, ENC_BIT_PACKED = 4, ENC_RLE_DICTIONARY = 8;

// Unpacks one bit-packed group of 8 values of `bit_width` (<= 32) bits, LSB first. `in` must have bit_width + 8
// readable bytes (the 64-bit loads read past the group).
inline void Unpack8(const uint8_t *in, uint32_t bit_width, uint32_t *out) {
	const uint64_t mask = (uint64_t(1) << bit_width) - 1;
	for (uint32_t k = 0; k < 8; k++) {
		const uint32_t bit = k * bit_width;
		uint64_t w;
		memcpy(&w, in + (bit >> 3), 8);
		out[k] = static_cast<uint32_t>((w >> (bit & 7)) & mask);
	}
}

// Reads an RLE / bit-packed hybrid run sequence of `count` values of `bit_width` bits into out[0..count). False if
// the bytes run out or are malformed.
bool DecodeHybrid(const uint8_t *&p, const uint8_t *end, uint32_t bit_width, uint64_t count, uint32_t *out) {
	if (bit_width > 32) {
		return false;
	}
	const uint32_t value_bytes = (bit_width + 7) / 8;
	uint64_t done = 0;
	while (done < count) {
		uint64_t header = 0;
		int shift = 0;
		while (true) {
			if (p >= end || shift > 56) {
				return false;
			}
			const uint8_t b = *p++;
			header |= static_cast<uint64_t>(b & 0x7F) << shift;
			if (!(b & 0x80)) {
				break;
			}
			shift += 7;
		}
		if (header & 1) {
			// Bit-packed: groups of 8 values, bit_width bytes per group.
			const uint64_t groups = header >> 1;
			if (bit_width && groups > static_cast<uint64_t>(end - p) / bit_width) {
				return false;
			}
			const uint8_t *g = p;
			for (uint64_t grp = 0; grp < groups && done < count; grp++, g += bit_width) {
				uint32_t tmp[8];
				uint32_t *dst = done + 8 <= count ? out + done : tmp;
				if (static_cast<uint64_t>(end - g) >= bit_width + 8) {
					Unpack8(g, bit_width, dst);
				} else {
					uint8_t pad[48] = {0};
					memcpy(pad, g, bit_width);
					Unpack8(pad, bit_width, dst);
				}
				if (dst == tmp) {
					memcpy(out + done, tmp, (count - done) * sizeof(uint32_t));
					done = count;
				} else {
					done += 8;
				}
			}
			p += groups * bit_width;
		} else {
			const uint64_t run = header >> 1;
			if (static_cast<uint64_t>(end - p) < value_bytes) {
				return false;
			}
			uint32_t v = 0;
			for (uint32_t b = 0; b < value_bytes; b++) {
				v |= static_cast<uint32_t>(p[b]) << (8 * b);
			}
			p += value_bytes;
			const uint64_t n = std::min<uint64_t>(run, count - done);
			std::fill(out + done, out + done + n, v);
			done += n;
		}
	}
	return true;
}

// dst[k] = dict[idx[k]] for the rows with a value (levels[k] != 0, or all when levels is null), zero for the rest.
// False if an index is out of range.
template <class T>
bool GatherDictionary(const char *dict_bytes, uint64_t dict_count, const uint32_t *idx, const uint32_t *levels,
                      uint64_t num_values, char *dst_bytes, std::vector<uint8_t> &valid, uint64_t row) {
	const T *dict = reinterpret_cast<const T *>(dict_bytes);
	T *dst = reinterpret_cast<T *>(dst_bytes);
	if (!levels) {
		if (dict_count == 0) {
			return num_values == 0;
		}
		uint32_t bad = 0;
		for (uint64_t k = 0; k < num_values; k++) {
			const uint32_t i = idx[k];
			bad |= i >= dict_count;
			dst[k] = dict[i < dict_count ? i : 0];
		}
		return !bad;
	}
	uint64_t next = 0;
	for (uint64_t k = 0; k < num_values; k++) {
		if (!levels[k]) {
			dst[k] = T();
			valid[row + k] = 0;
			continue;
		}
		const uint32_t i = idx[next++];
		if (i >= dict_count) {
			return false;
		}
		dst[k] = dict[i];
	}
	return true;
}

bool StatsOf(TValue &md, ColumnChunkStats &out) {
	auto stats = md.Field(12);
	if (!stats) {
		return true;
	}
	if (auto nc = stats->Field(st::NULL_COUNT)) {
		out.has_null_count = true;
		out.null_count = nc->i;
	}
	auto mn = stats->Field(st::MIN_VALUE);
	auto mx = stats->Field(st::MAX_VALUE);
	if (mn && mx) {
		out.has_min_max = true;
		out.min = mn->bin;
		out.max = mx->bin;
	}
	if (auto e = stats->Field(st::IS_MIN_VALUE_EXACT)) {
		out.min_exact = e->type == CT_TRUE;
	}
	if (auto e = stats->Field(st::IS_MAX_VALUE_EXACT)) {
		out.max_exact = e->type == CT_TRUE;
	}
	return true;
}
} // namespace

namespace {
bool DescribeChunk(const BundleIndex *index, const std::string &footer, ChunkLayout &out) {
	out = ChunkLayout();
	if (!ParquetLeaves(footer, out.leaves)) {
		return false;
	}
	TValue meta;
	try {
		TReader reader(reinterpret_cast<const uint8_t *>(footer.data()), footer.size() - 8);
		meta = reader.ReadStruct();
	} catch (const Malformed &) {
		return false;
	}
	auto row_groups = meta.Field(fmd::ROW_GROUPS);
	if (!row_groups) {
		return false;
	}
	const size_t n_minis = index ? index->columns.size() : 0;
	if (index) {
		out.minis = index->columns;
	}
	// Row groups per mini so far: a mini holds its column's chunks of consecutive row groups, in order.
	std::vector<uint64_t> seen(n_minis, 0);
	for (auto &group : row_groups->elems) {
		RowGroupLayout layout;
		auto nr = group.Field(rg::NUM_ROWS);
		auto cols = group.Field(rg::COLUMNS);
		if (!nr || nr->i < 0 || !cols || cols->elems.size() != out.leaves.size()) {
			return false;
		}
		layout.num_rows = static_cast<uint64_t>(nr->i);
		std::vector<char> counted(n_minis, 0);
		for (auto &chunk : cols->elems) {
			ColumnChunkLayout c;
			auto md = chunk.Field(cc::META_DATA);
			if (!md) {
				return false;
			}
			auto dpo = md->Field(cmd::DATA_PAGE_OFFSET);
			auto dio = md->Field(cmd::DICTIONARY_PAGE_OFFSET);
			if (!dpo || dpo->i < 0) {
				return false;
			}
			if (index) {
				const uint64_t start = (dio && dio->i > 0 && dio->i < dpo->i) ? static_cast<uint64_t>(dio->i)
				                                                              : static_cast<uint64_t>(dpo->i);
				auto seg = std::upper_bound(index->segments.begin(), index->segments.end(), start,
				                            [](uint64_t loc, const ColumnSegment &s) { return loc < s.logical_start; });
				if (seg == index->segments.begin()) {
					return false;
				}
				--seg;
				if (start >= seg->logical_start + seg->length || seg->column >= n_minis) {
					return false;
				}
				c.mini = seg->column;
				if (!counted[c.mini]) {
					counted[c.mini] = 1;
					seen[c.mini]++;
				}
				c.mini_row_group = seen[c.mini] - 1;
			}
			if (auto codec = md->Field(4)) {
				c.codec = codec->i;
			}
			if (auto encodings = md->Field(cmd::ENCODINGS)) {
				for (auto &e : encodings->elems) {
					c.encodings.push_back(e.i);
				}
			}
			StatsOf(*md, c.stats);
			layout.columns.push_back(std::move(c));
		}
		out.row_groups.push_back(std::move(layout));
	}
	return true;
}
} // namespace

bool DescribeBundleChunk(const BundleIndex &index, const std::string &footer, ChunkLayout &out) {
	return DescribeChunk(&index, footer, out);
}

bool DescribeChunkFooter(const std::string &footer, ChunkLayout &out) {
	return DescribeChunk(nullptr, footer, out);
}

bool ParseColumnFile(const char *file, size_t size, std::vector<ColumnFileChunk> &out) {
	out.clear();
	if (size < 12 || memcmp(file, "PAR1", 4) != 0 || memcmp(file + size - 4, "PAR1", 4) != 0) {
		return false;
	}
	uint32_t footer_len = 0;
	memcpy(&footer_len, file + size - 8, 4);
	if (footer_len == 0 || footer_len > size - 12) {
		return false;
	}
	const size_t footer_start = size - 8 - footer_len;
	TValue meta;
	try {
		TReader reader(reinterpret_cast<const uint8_t *>(file) + footer_start, footer_len);
		meta = reader.ReadStruct();
	} catch (const Malformed &) {
		return false;
	}
	auto row_groups = meta.Field(fmd::ROW_GROUPS);
	if (!row_groups) {
		return false;
	}
	for (auto &group : row_groups->elems) {
		auto cols = group.Field(rg::COLUMNS);
		auto nr = group.Field(rg::NUM_ROWS);
		if (!cols || cols->elems.size() != 1 || !nr || nr->i < 0) {
			return false; // single-leaf files only
		}
		auto md = cols->elems[0].Field(cc::META_DATA);
		if (!md) {
			return false;
		}
		auto dpo = md->Field(cmd::DATA_PAGE_OFFSET);
		auto dio = md->Field(cmd::DICTIONARY_PAGE_OFFSET);
		auto tcs = md->Field(cmd::TOTAL_COMPRESSED_SIZE);
		if (!dpo || !tcs || dpo->i < 4 || tcs->i < 0) {
			return false;
		}
		ColumnFileChunk chunk;
		chunk.offset =
		    (dio && dio->i >= 4 && dio->i < dpo->i) ? static_cast<uint64_t>(dio->i) : static_cast<uint64_t>(dpo->i);
		chunk.size = static_cast<uint64_t>(tcs->i);
		chunk.num_rows = static_cast<uint64_t>(nr->i);
		if (chunk.offset + chunk.size > footer_start) {
			return false;
		}
		out.push_back(chunk);
	}
	return true;
}

namespace {
// A per-thread scratch array of uint32_t, kept between calls: a page's levels or indices (a row group's worth, often
// megabytes) neither zero-filled nor given back to the heap each time.
class ScratchU32 {
public:
	uint32_t *Get(uint64_t n) {
		if (n > capacity) {
			data.reset(new uint32_t[n]);
			capacity = n;
		}
		return data.get();
	}

private:
	std::unique_ptr<uint32_t[]> data;
	uint64_t capacity = 0;
};

// Walks the pages of one uncompressed column chunk of a flat leaf (dictionary page, V1 / V2 data pages; definition
// levels for an OPTIONAL leaf) and hands the values to `values`:
//   bool Dictionary(const uint8_t *data, const uint8_t *end, uint64_t count, std::string &error)
//   bool Plain(const uint8_t *data, const uint8_t *end, uint64_t row, uint64_t num_values, const uint32_t *levels,
//              std::vector<uint8_t> &valid, std::string &error)       -- levels null: no NULL in the page
//   bool HasDictionary() const
//   bool Gather(const uint32_t *indexes, const uint32_t *levels, uint64_t row, uint64_t num_values,
//               std::vector<uint8_t> &valid, std::string &error)
// Plain and Gather mark NULL rows in `valid` (allocated here, one byte per row, when the chunk has a NULL).
template <class Values>
bool DecodeChunkPages(const char *chunk, size_t size, uint64_t rows, bool optional, Values &values,
                      std::vector<uint8_t> &valid, std::string &error) {
	valid.clear();
	const uint8_t *p = reinterpret_cast<const uint8_t *>(chunk);
	const uint8_t *chunk_end = p + size;
	uint64_t row = 0;
	static thread_local ScratchU32 level_scratch, index_scratch;
	auto fail = [&](const char *why) {
		error = why;
		return false;
	};
	while (row < rows) {
		if (p >= chunk_end) {
			return fail("column chunk ends before its rows");
		}
		TValue header;
		const uint8_t *data;
		try {
			TReader reader(p, static_cast<size_t>(chunk_end - p));
			header = reader.ReadStruct();
			data = reader.Pos();
		} catch (const Malformed &) {
			return fail("malformed page header");
		}
		auto type = header.Field(ph::TYPE);
		auto csize = header.Field(ph::COMPRESSED_PAGE_SIZE);
		if (!type || !csize || csize->i < 0 ||
		    static_cast<uint64_t>(chunk_end - data) < static_cast<uint64_t>(csize->i)) {
			return fail("malformed page header");
		}
		const uint8_t *page_end = data + csize->i;
		p = page_end;
		if (type->i == ph::DICTIONARY_PAGE) {
			auto dh = header.Field(ph::DICTIONARY_PAGE_HEADER);
			auto nv = dh ? dh->Field(dictph::NUM_VALUES) : nullptr;
			auto enc = dh ? dh->Field(dictph::ENCODING) : nullptr;
			if (!nv || nv->i < 0 || (enc && enc->i != ENC_PLAIN && enc->i != ENC_PLAIN_DICTIONARY)) {
				return fail("unsupported dictionary page");
			}
			if (!values.Dictionary(data, page_end, static_cast<uint64_t>(nv->i), error)) {
				return false;
			}
			continue;
		}
		uint64_t num_values;
		int64_t encoding;
		const uint8_t *def_begin = nullptr, *def_end = nullptr, *values_begin;
		if (type->i == ph::DATA_PAGE) {
			auto dh = header.Field(ph::DATA_PAGE_HEADER);
			auto nv = dh ? dh->Field(dph::NUM_VALUES) : nullptr;
			auto enc = dh ? dh->Field(dph::ENCODING) : nullptr;
			if (!nv || nv->i < 0 || !enc) {
				return fail("malformed data page header");
			}
			num_values = static_cast<uint64_t>(nv->i);
			encoding = enc->i;
			values_begin = data;
			if (optional) {
				if (page_end - data < 4) {
					return fail("short definition levels");
				}
				uint32_t def_len = 0;
				memcpy(&def_len, data, 4);
				if (static_cast<uint64_t>(page_end - data - 4) < def_len) {
					return fail("short definition levels");
				}
				def_begin = data + 4;
				def_end = def_begin + def_len;
				values_begin = def_end;
			}
		} else if (type->i == ph::DATA_PAGE_V2) {
			auto dh = header.Field(ph::DATA_PAGE_HEADER_V2);
			auto nv = dh ? dh->Field(dph2::NUM_VALUES) : nullptr;
			auto nr = dh ? dh->Field(dph2::NUM_ROWS) : nullptr;
			auto enc = dh ? dh->Field(dph2::ENCODING) : nullptr;
			auto dl = dh ? dh->Field(dph2::DEF_LENGTH) : nullptr;
			auto rl = dh ? dh->Field(dph2::REP_LENGTH) : nullptr;
			if (!nv || nv->i < 0 || !enc || !dl || dl->i < 0 || (rl && rl->i != 0) || (nr && nr->i != nv->i)) {
				return fail("unsupported V2 data page");
			}
			// is_compressed defaults to true, but the archive's column chunks are uncompressed (codec checked by the
			// caller): the flag carries no meaning then.
			num_values = static_cast<uint64_t>(nv->i);
			encoding = enc->i;
			if (static_cast<uint64_t>(page_end - data) < static_cast<uint64_t>(dl->i)) {
				return fail("short definition levels");
			}
			if (optional) {
				def_begin = data;
				def_end = data + dl->i;
			} else if (dl->i != 0) {
				return fail("definition levels in a required column");
			}
			values_begin = data + dl->i;
		} else {
			return fail("unsupported page type");
		}
		if (num_values > rows - row) {
			return fail("page has more values than its row group");
		}
		// Definition levels (max level 1): which rows have values.
		uint64_t non_null = num_values;
		const uint32_t *lv = nullptr;
		if (optional) {
			uint32_t *levels = level_scratch.Get(num_values);
			const uint8_t *q = def_begin;
			if (!DecodeHybrid(q, def_end, 1, num_values, levels)) {
				return fail("malformed definition levels");
			}
			non_null = 0;
			for (uint64_t k = 0; k < num_values; k++) {
				non_null += levels[k] != 0;
			}
			if (non_null != num_values) {
				if (valid.empty()) {
					valid.assign(rows, 1);
				}
				lv = levels;
			}
		}
		if (encoding == ENC_PLAIN) {
			if (!values.Plain(values_begin, page_end, row, num_values, lv, valid, error)) {
				return false;
			}
		} else if (encoding == ENC_RLE_DICTIONARY || encoding == ENC_PLAIN_DICTIONARY) {
			if (!values.HasDictionary() && non_null > 0) {
				return fail("dictionary-encoded page without a dictionary");
			}
			const uint8_t *q = values_begin;
			if (q >= page_end && non_null > 0) {
				return fail("short dictionary indices");
			}
			const uint32_t bit_width = non_null > 0 ? *q++ : 0;
			uint32_t *indices = index_scratch.Get(non_null);
			if (non_null > 0 && !DecodeHybrid(q, page_end, bit_width, non_null, indices)) {
				return fail("malformed dictionary indices");
			}
			if (!values.Gather(indices, lv, row, num_values, valid, error)) {
				return false;
			}
		} else {
			return fail("unsupported value encoding");
		}
		row += num_values;
	}
	return true;
}

// Index mode: out[row + k] = the row's dictionary index, `count` (the NULL slot) for a NULL.
bool GatherIndexes(const uint32_t *idx, const uint32_t *levels, uint64_t row, uint64_t num_values,
                   std::vector<uint8_t> &valid, uint32_t count, uint32_t *out, std::string &error) {
	uint32_t *dst = out + row;
	uint64_t next = 0;
	uint32_t bad = 0;
	for (uint64_t k = 0; k < num_values; k++) {
		if (levels && !levels[k]) {
			dst[k] = count;
			valid[row + k] = 0;
			continue;
		}
		const uint32_t i = idx[next++];
		bad |= i >= count;
		dst[k] = i;
	}
	if (bad) {
		error = "dictionary index out of range";
		return false;
	}
	return true;
}

// Fixed-width values (`width` bytes each, plain-encoded) into values[row * width].
struct FixedWidthValues {
	size_t width;
	char *values;
	std::string &dictionary;
	uint64_t dictionary_count = 0;
	// Index mode, as ByteArrayValues.
	uint32_t *indexes = nullptr;

	void MaterializeIndexes(uint64_t rows, const std::vector<uint8_t> &valid) {
		for (uint64_t r = 0; r < rows; r++) {
			const bool is_null = !valid.empty() && !valid[r];
			if (is_null) {
				memset(values + r * width, 0, width);
			} else {
				memcpy(values + r * width, dictionary.data() + static_cast<uint64_t>(indexes[r]) * width, width);
			}
		}
		indexes = nullptr;
	}

	bool has_dictionary = false;
	bool Dictionary(const uint8_t *data, const uint8_t *end, uint64_t count, std::string &error) {
		if (static_cast<uint64_t>(end - data) / width < count) {
			error = "short dictionary page";
			return false;
		}
		dictionary.assign(reinterpret_cast<const char *>(data), count * width);
		dictionary_count = count;
		has_dictionary = true;
		return true;
	}
	bool HasDictionary() const {
		return has_dictionary;
	}
	bool Plain(const uint8_t *data, const uint8_t *end, uint64_t row, uint64_t num_values, const uint32_t *levels,
	           std::vector<uint8_t> &valid, std::string &error) {
		if (indexes) {
			MaterializeIndexes(row, valid);
		}
		char *dst = values + row * width;
		uint64_t non_null = num_values;
		if (levels) {
			non_null = 0;
			for (uint64_t k = 0; k < num_values; k++) {
				non_null += levels[k] != 0;
			}
		}
		if (static_cast<uint64_t>(end - data) / width < non_null) {
			error = "short plain values";
			return false;
		}
		if (!levels) {
			memcpy(dst, data, non_null * width);
			return true;
		}
		const char *src = reinterpret_cast<const char *>(data);
		for (uint64_t k = 0; k < num_values; k++) {
			if (levels[k]) {
				memcpy(dst + k * width, src, width);
				src += width;
			} else {
				memset(dst + k * width, 0, width);
				valid[row + k] = 0;
			}
		}
		return true;
	}
	bool Gather(const uint32_t *idx, const uint32_t *levels, uint64_t row, uint64_t num_values,
	            std::vector<uint8_t> &valid, std::string &error) {
		if (indexes) {
			return GatherIndexes(idx, levels, row, num_values, valid, static_cast<uint32_t>(dictionary_count), indexes,
			                     error);
		}
		const uint32_t *indexes = idx;
		char *dst = values + row * width;
		const bool ok = width == 4   ? GatherDictionary<uint32_t>(dictionary.data(), dictionary_count, indexes, levels,
                                                                num_values, dst, valid, row)
		                : width == 8 ? GatherDictionary<uint64_t>(dictionary.data(), dictionary_count, indexes, levels,
		                                                          num_values, dst, valid, row)
		                             : false;
		if (!ok) {
			error = "dictionary index out of range";
		}
		return ok;
	}
};

// Variable-length values (BYTE_ARRAY: a 4-byte length, then the bytes) as references into the chunk.
struct ByteArrayValues {
	ByteArrayRef *out;
	bool (*validate)(const char *, size_t);
	std::vector<ByteArrayRef> &dictionary;
	// Index mode (indexes not null): dictionary-encoded pages give indexes[row] (dictionary.size() for a NULL) instead
	// of references, until a page that isn't dictionary-encoded turns it off.
	uint32_t *indexes;
	bool has_dictionary = false;

	// Leaves index mode: rows [0, rows) become references.
	void MaterializeIndexes(uint64_t rows, const std::vector<uint8_t> &valid) {
		for (uint64_t r = 0; r < rows; r++) {
			const bool is_null = !valid.empty() && !valid[r];
			out[r] = is_null ? ByteArrayRef() : dictionary[indexes[r]];
		}
		indexes = nullptr;
	}

	// Reads `count` length-prefixed values from [data, end) into dst (NULL rows per `levels` get {nullptr, 0}).
	bool ReadPlain(const uint8_t *data, const uint8_t *end, uint64_t count, const uint32_t *levels, ByteArrayRef *dst,
	               std::vector<uint8_t> *valid, uint64_t row, std::string &error) {
		const uint8_t *q = data;
		for (uint64_t k = 0; k < count; k++) {
			if (levels && !levels[k]) {
				dst[k] = ByteArrayRef();
				(*valid)[row + k] = 0;
				continue;
			}
			if (end - q < 4) {
				error = "short plain values";
				return false;
			}
			uint32_t length;
			memcpy(&length, q, 4);
			q += 4;
			if (static_cast<uint64_t>(end - q) < length) {
				error = "short plain values";
				return false;
			}
			const char *bytes = reinterpret_cast<const char *>(q);
			if (validate && !validate(bytes, length)) {
				error = "invalid UTF-8 in a string column";
				return false;
			}
			dst[k].data = bytes;
			dst[k].length = length;
			q += length;
		}
		return true;
	}
	bool Dictionary(const uint8_t *data, const uint8_t *end, uint64_t count, std::string &error) {
		if (static_cast<uint64_t>(end - data) / 4 < count) {
			error = "short dictionary page";
			return false;
		}
		dictionary.resize(count);
		has_dictionary = true;
		return ReadPlain(data, end, count, nullptr, dictionary.data(), nullptr, 0, error);
	}
	bool HasDictionary() const {
		return has_dictionary;
	}
	bool Plain(const uint8_t *data, const uint8_t *end, uint64_t row, uint64_t num_values, const uint32_t *levels,
	           std::vector<uint8_t> &valid, std::string &error) {
		if (indexes) {
			MaterializeIndexes(row, valid);
		}
		return ReadPlain(data, end, num_values, levels, out + row, &valid, row, error);
	}
	bool Gather(const uint32_t *idx, const uint32_t *levels, uint64_t row, uint64_t num_values,
	            std::vector<uint8_t> &valid, std::string &error) {
		if (indexes) {
			return GatherIndexes(idx, levels, row, num_values, valid, static_cast<uint32_t>(dictionary.size()), indexes,
			                     error);
		}
		if (!GatherDictionary<ByteArrayRef>(reinterpret_cast<const char *>(dictionary.data()), dictionary.size(), idx,
		                                    levels, num_values, reinterpret_cast<char *>(out + row), valid, row)) {
			error = "dictionary index out of range";
			return false;
		}
		return true;
	}
};
} // namespace

bool DecodeFixedWidthChunk(const char *chunk, size_t size, uint64_t rows, size_t width, bool optional, char *values,
                           std::vector<uint8_t> &valid, std::string &error) {
	std::string dictionary;
	bool dictionary_encoded;
	return DecodeFixedWidthChunk(chunk, size, rows, width, optional, values, nullptr, dictionary, dictionary_encoded,
	                             valid, error);
}

bool DecodeFixedWidthChunk(const char *chunk, size_t size, uint64_t rows, size_t width, bool optional, char *values,
                           uint32_t *indexes, std::string &dictionary, bool &dictionary_encoded,
                           std::vector<uint8_t> &valid, std::string &error) {
	dictionary_encoded = false;
	dictionary.clear();
	if (width != 4 && width != 8) {
		error = "unsupported value width";
		return false;
	}
	FixedWidthValues decoder {width, values, dictionary, 0, indexes};
	if (!DecodeChunkPages(chunk, size, rows, optional, decoder, valid, error)) {
		return false;
	}
	dictionary_encoded = decoder.indexes != nullptr && decoder.has_dictionary;
	if (decoder.indexes && !decoder.has_dictionary) {
		decoder.MaterializeIndexes(rows, valid); // all-NULL "dictionary" pages without a dictionary
	}
	return true;
}

bool DecodeByteArrayChunk(const char *chunk, size_t size, uint64_t rows, bool optional, ByteArrayRef *values,
                          uint32_t *indexes, bool (*validate)(const char *, size_t),
                          std::vector<ByteArrayRef> &dictionary, bool &dictionary_encoded, std::vector<uint8_t> &valid,
                          std::string &error) {
	dictionary.clear();
	ByteArrayValues decoder {values, validate, dictionary, indexes, false};
	if (!DecodeChunkPages(chunk, size, rows, optional, decoder, valid, error)) {
		return false;
	}
	dictionary_encoded = decoder.indexes != nullptr && decoder.has_dictionary;
	if (decoder.indexes && !decoder.has_dictionary) {
		// No dictionary page: only all-NULL pages were "dictionary-encoded"; give every row its (NULL) reference.
		decoder.MaterializeIndexes(rows, valid);
	}
	return true;
}

bool MergeParquetColumns(const std::vector<const std::string *> &parts,
                         const std::vector<std::pair<size_t, size_t>> &order, std::string &out) {
	struct Part {
		TValue meta;
		size_t footer_start = 0;
		std::vector<SchemaField> fields;
		size_t n_leaves = 0;
		TValue *schema = nullptr;
		TValue *row_groups = nullptr;
	};
	if (parts.empty()) {
		return false;
	}
	std::vector<Part> p(parts.size());
	size_t total_fields = 0;
	for (size_t k = 0; k < parts.size(); k++) {
		if (!ReadParquetFooter(*parts[k], p[k].meta, p[k].footer_start)) {
			return false;
		}
		p[k].schema = p[k].meta.Field(fmd::SCHEMA);
		p[k].row_groups = p[k].meta.Field(fmd::ROW_GROUPS);
		if (!p[k].schema || !p[k].row_groups || p[k].row_groups->type != CT_LIST ||
		    !SchemaFields(*p[k].schema, p[k].fields, p[k].n_leaves)) {
			return false;
		}
		if (p[k].row_groups->elems.size() != p[0].row_groups->elems.size()) {
			return false;
		}
		total_fields += p[k].fields.size();
	}
	// Each field at most once (a part may hold alternatives that are left out).
	if (order.empty() || order.size() > total_fields) {
		return false;
	}
	{
		std::vector<std::vector<char>> seen(parts.size());
		for (size_t k = 0; k < parts.size(); k++) {
			seen[k].assign(p[k].fields.size(), 0);
		}
		for (auto &o : order) {
			if (o.first >= parts.size() || o.second >= p[o.first].fields.size() || seen[o.first][o.second]) {
				return false;
			}
			seen[o.first][o.second] = 1;
		}
	}
	const size_t n_groups = p[0].row_groups->elems.size();
	std::string merged = "PAR1";
	TValue groups;
	groups.type = CT_LIST;
	groups.elem_type = CT_STRUCT;
	for (size_t r = 0; r < n_groups; r++) {
		auto rows0 = p[0].row_groups->elems[r].Field(rg::NUM_ROWS);
		for (size_t k = 0; k < parts.size(); k++) {
			auto rows = p[k].row_groups->elems[r].Field(rg::NUM_ROWS);
			auto cols = p[k].row_groups->elems[r].Field(rg::COLUMNS);
			if (!rows || !rows0 || rows->i != rows0->i || !cols || cols->elems.size() != p[k].n_leaves) {
				return false;
			}
		}
		// The row group's other fields (num_rows, ordinal) from part 0.
		TValue group;
		group.type = p[0].row_groups->elems[r].type;
		for (const auto &f : p[0].row_groups->elems[r].fields) {
			if (f.first == rg::COLUMNS) {
				TValue cols;
				cols.type = f.second.type;
				cols.elem_type = f.second.elem_type;
				group.fields.emplace_back(f.first, std::move(cols));
			} else {
				group.fields.push_back(f);
			}
		}
		auto out_cols = group.Field(rg::COLUMNS);
		int64_t byte_size = 0, compressed_size = 0;
		const uint64_t first_start = merged.size();
		for (auto &o : order) {
			auto &part = p[o.first];
			const std::string &bytes = *parts[o.first];
			const SchemaField &field = part.fields[o.second];
			auto cols = part.row_groups->elems[r].Field(rg::COLUMNS);
			for (size_t leaf = field.leaf_begin; leaf < field.leaf_end; leaf++) {
				TValue chunk = cols->elems[leaf];
				if (chunk.Field(cc::FILE_PATH) || chunk.Field(cc::CRYPTO) || chunk.Field(cc::ENCRYPTED_METADATA)) {
					return false;
				}
				auto md = chunk.Field(cc::META_DATA);
				if (!md) {
					return false;
				}
				auto dpo = md->Field(cmd::DATA_PAGE_OFFSET);
				auto dio = md->Field(cmd::DICTIONARY_PAGE_OFFSET);
				auto tcs = md->Field(cmd::TOTAL_COMPRESSED_SIZE);
				if (!dpo || !tcs || tcs->i < 0) {
					return false;
				}
				const int64_t start = (dio && dio->i > 0 && dio->i < dpo->i) ? dio->i : dpo->i;
				if (start < 4 || static_cast<uint64_t>(start) + static_cast<uint64_t>(tcs->i) > part.footer_start) {
					return false;
				}
				const int64_t shift = static_cast<int64_t>(merged.size()) - start;
				merged.append(bytes, static_cast<size_t>(start), static_cast<size_t>(tcs->i));
				for (int16_t id : {cmd::DATA_PAGE_OFFSET, cmd::DICTIONARY_PAGE_OFFSET, cmd::INDEX_PAGE_OFFSET}) {
					if (auto f = md->Field(id)) {
						if (f->i > 0) {
							f->i += shift;
						}
					}
				}
				md->Remove(cmd::BLOOM_FILTER_OFFSET);
				md->Remove(cmd::BLOOM_FILTER_LENGTH);
				if (auto f = chunk.Field(cc::FILE_OFFSET)) {
					if (f->i > 0) {
						f->i += shift;
					}
				}
				for (int16_t id : {cc::OFFSET_INDEX_OFFSET, cc::OFFSET_INDEX_LENGTH, cc::COLUMN_INDEX_OFFSET,
				                   cc::COLUMN_INDEX_LENGTH}) {
					chunk.Remove(id);
				}
				auto tus = md->Field(cmd::TOTAL_UNCOMPRESSED_SIZE);
				byte_size += tus ? tus->i : tcs->i;
				compressed_size += tcs->i;
				out_cols->elems.push_back(std::move(chunk));
			}
		}
		group.Remove(rg::SORTING_COLUMNS);
		group.SetInt(rg::TOTAL_BYTE_SIZE, CT_I64, byte_size);
		if (group.Field(rg::FILE_OFFSET)) {
			group.SetInt(rg::FILE_OFFSET, CT_I64, static_cast<int64_t>(first_start));
		}
		if (group.Field(rg::TOTAL_COMPRESSED_SIZE)) {
			group.SetInt(rg::TOTAL_COMPRESSED_SIZE, CT_I64, compressed_size);
		}
		groups.elems.push_back(std::move(group));
	}
	// Footer: part 0's, with the merged schema, row groups and column orders.
	TValue meta = p[0].meta;
	auto schema = meta.Field(fmd::SCHEMA);
	TValue root = p[0].schema->elems[0];
	root.SetInt(se::NUM_CHILDREN, CT_I32, static_cast<int64_t>(order.size()));
	schema->elems.clear();
	schema->elems.push_back(std::move(root));
	bool all_orders = true;
	for (auto &part : p) {
		auto mo = part.meta.Field(fmd::COLUMN_ORDERS);
		all_orders &= mo != nullptr && mo->elems.size() == part.n_leaves;
	}
	TValue column_orders;
	if (all_orders) {
		column_orders = *p[0].meta.Field(fmd::COLUMN_ORDERS);
		column_orders.elems.clear();
	}
	for (auto &o : order) {
		auto &part = p[o.first];
		const SchemaField &field = part.fields[o.second];
		for (size_t e = field.schema_begin; e < field.schema_end; e++) {
			schema->elems.push_back(part.schema->elems[e]);
		}
		if (all_orders) {
			auto mo = part.meta.Field(fmd::COLUMN_ORDERS);
			for (size_t leaf = field.leaf_begin; leaf < field.leaf_end; leaf++) {
				column_orders.elems.push_back(mo->elems[leaf]);
			}
		}
	}
	*meta.Field(fmd::ROW_GROUPS) = std::move(groups);
	// Key-value metadata: part 0's, plus any key only a later part has (DuckDB's per-column entries, such as "geo"
	// for GEOMETRY columns, are written only by the part holding those columns).
	for (size_t k = 1; k < p.size(); k++) {
		auto kv = p[k].meta.Field(fmd::KEY_VALUE_METADATA);
		if (!kv || kv->type != CT_LIST) {
			continue;
		}
		auto out_kv = meta.Field(fmd::KEY_VALUE_METADATA);
		if (!out_kv) {
			meta.fields.emplace_back(fmd::KEY_VALUE_METADATA, *kv);
			std::sort(meta.fields.begin(), meta.fields.end(),
			          [](const TField &a, const TField &b) { return a.first < b.first; });
			continue;
		}
		for (auto &entry : kv->elems) {
			auto key = const_cast<TValue &>(entry).Field(1);
			bool present = false;
			for (auto &existing : out_kv->elems) {
				auto existing_key = existing.Field(1);
				present |= key && existing_key && existing_key->bin == key->bin;
			}
			if (!present) {
				out_kv->elems.push_back(entry);
			}
		}
	}
	if (all_orders) {
		*meta.Field(fmd::COLUMN_ORDERS) = std::move(column_orders);
	} else {
		meta.Remove(fmd::COLUMN_ORDERS);
	}
	TWriter writer;
	writer.WriteStruct(meta);
	merged += writer.out;
	const uint32_t len = static_cast<uint32_t>(writer.out.size());
	merged.append(reinterpret_cast<const char *>(&len), 4);
	merged += "PAR1";
	out = std::move(merged);
	return true;
}

bool SplitParquetColumns(const std::string &parquet, ColumnSplit &out, size_t column_frame_bytes) {
	const size_t n = parquet.size();
	if (n < 12 || parquet.compare(0, 4, "PAR1") != 0 || parquet.compare(n - 4, 4, "PAR1") != 0) {
		return false;
	}
	uint32_t footer_len = 0;
	memcpy(&footer_len, parquet.data() + n - 8, 4); // little-endian hosts only, like the rest of the bridge
	if (footer_len == 0 || footer_len > n - 12) {
		return false;
	}
	const size_t footer_start = n - 8 - footer_len;
	TValue meta;
	try {
		TReader reader(reinterpret_cast<const uint8_t *>(parquet.data()) + footer_start, footer_len);
		meta = reader.ReadStruct();
	} catch (const Malformed &) {
		return false;
	}
	if (meta.Field(fmd::ENCRYPTION_ALGORITHM) || meta.Field(fmd::FOOTER_SIGNING_KEY)) {
		return false;
	}
	auto schema = meta.Field(fmd::SCHEMA);
	auto row_groups = meta.Field(fmd::ROW_GROUPS);
	if (!schema || schema->type != CT_LIST || schema->elems.size() < 2 || !row_groups || row_groups->type != CT_LIST ||
	    row_groups->elems.empty()) {
		return false;
	}
	// The schema is a depth-first list: the root, then each top-level field's subtree. Each top-level field becomes
	// one single-column file holding its whole subtree (a flat column is a one-leaf subtree; a struct, list or map
	// keeps all its leaves together). Column chunks are per leaf, in the same depth-first order.
	struct Field {
		size_t schema_begin, schema_end; // [begin, end) in the schema list
		size_t leaf_begin, leaf_end;     // [begin, end) among the leaves
	};
	std::vector<Field> fields;
	size_t n_leaves = 0;
	{
		auto root_children = schema->elems[0].Field(se::NUM_CHILDREN);
		if (!root_children || root_children->i <= 0) {
			return false;
		}
		size_t pos = 1;
		for (int64_t f = 0; f < root_children->i; f++) {
			Field field {pos, pos, n_leaves, n_leaves};
			size_t pending = 1; // schema elements still to visit in this subtree
			while (pending > 0) {
				if (pos >= schema->elems.size()) {
					return false;
				}
				auto nc = schema->elems[pos].Field(se::NUM_CHILDREN);
				const int64_t children = nc ? nc->i : 0;
				if (children < 0 || children > 100000) {
					return false;
				}
				pending--;
				if (children == 0) {
					n_leaves++;
				} else {
					pending += static_cast<size_t>(children);
				}
				pos++;
			}
			field.schema_end = pos;
			field.leaf_end = n_leaves;
			fields.push_back(field);
		}
		if (pos != schema->elems.size() || n_leaves == 0) {
			return false;
		}
	}
	const size_t n_cols = fields.size();
	auto orders = meta.Field(fmd::COLUMN_ORDERS);
	if (orders && orders->elems.size() != n_leaves) {
		return false;
	}

	struct Range {
		uint64_t start, length;
		size_t leaf;
		size_t row_group;
	};
	std::vector<Range> ranges; // row-group major, leaves in schema order (the order parquet writers lay them out)
	std::vector<std::vector<TValue>> leaf_chunks(n_leaves); // per leaf: its ColumnChunk in each row group
	size_t row_group_index = 0;
	for (auto &group : row_groups->elems) {
		auto cols = group.Field(rg::COLUMNS);
		if (!cols || cols->elems.size() != n_leaves) {
			return false;
		}
		for (size_t c = 0; c < n_leaves; c++) {
			auto &chunk = cols->elems[c];
			if (chunk.Field(cc::FILE_PATH) || chunk.Field(cc::CRYPTO) || chunk.Field(cc::ENCRYPTED_METADATA)) {
				return false;
			}
			auto md = chunk.Field(cc::META_DATA);
			if (!md) {
				return false;
			}
			auto dpo = md->Field(cmd::DATA_PAGE_OFFSET);
			auto dio = md->Field(cmd::DICTIONARY_PAGE_OFFSET);
			auto tcs = md->Field(cmd::TOTAL_COMPRESSED_SIZE);
			if (!dpo || !tcs || tcs->i < 0) {
				return false;
			}
			int64_t start = (dio && dio->i > 0 && dio->i < dpo->i) ? dio->i : dpo->i;
			if (start < 4 || static_cast<uint64_t>(start) + static_cast<uint64_t>(tcs->i) > footer_start) {
				return false;
			}
			ranges.push_back({static_cast<uint64_t>(start), static_cast<uint64_t>(tcs->i), c, row_group_index});
			leaf_chunks[c].push_back(chunk);
		}
		row_group_index++;
	}
	// Column chunks must not overlap.
	std::vector<Range> sorted = ranges;
	std::sort(sorted.begin(), sorted.end(), [](const Range &a, const Range &b) { return a.start < b.start; });
	for (size_t k = 1; k < sorted.size(); k++) {
		if (sorted[k - 1].start + sorted[k - 1].length > sorted[k].start) {
			return false;
		}
	}

	ColumnSplit split;
	split.total_size = n;
	const size_t n_groups = row_groups->elems.size();
	// Each mini's footer starts from these skeletons: the file footer without its row groups, and each row group
	// without its column chunks. Copying the full footer (every row group with every column chunk) for each mini made
	// splitting quadratic in the chunk's size -- several seconds for a 2.6GB chunk, on one thread.
	TValue meta_skeleton = meta;
	meta_skeleton.Field(fmd::ROW_GROUPS)->elems.clear();
	std::vector<TValue> group_skeletons;
	group_skeletons.reserve(n_groups);
	for (size_t r = 0; r < n_groups; r++) {
		const auto &source = row_groups->elems[r];
		TValue group;
		group.type = source.type;
		for (const auto &f : source.fields) {
			if (f.first == rg::COLUMNS) {
				TValue cols;
				cols.type = f.second.type;
				cols.elem_type = f.second.elem_type;
				group.fields.emplace_back(f.first, std::move(cols));
			} else {
				group.fields.push_back(f);
			}
		}
		group_skeletons.push_back(std::move(group));
	}
	for (size_t c = 0; c < n_cols; c++) {
		const Field &field = fields[c];
		// Runs of row groups, one frame each: a run takes row groups while this field's bytes in it stay within
		// column_frame_bytes (0 = one run for the whole file), and always at least one. Capping the frame rather than
		// closing it once it reaches the limit keeps frames cache-sized: a ~1MB row group of a numeric column used to
		// pair up into a ~2MB frame, and decompressing frames that fit in L2 read such a column about 1.6x faster. A
		// short tail joins the run before it.
		std::vector<std::pair<size_t, size_t>> runs;
		uint64_t run_bytes = 0;
		size_t run_start = 0;
		for (size_t r = 0; r < n_groups; r++) {
			uint64_t group_bytes = 0;
			for (size_t leaf = field.leaf_begin; leaf < field.leaf_end; leaf++) {
				group_bytes += ranges[r * n_leaves + leaf].length;
			}
			if (column_frame_bytes != 0 && r > run_start && run_bytes + group_bytes > column_frame_bytes) {
				runs.emplace_back(run_start, r);
				run_start = r;
				run_bytes = 0;
			}
			run_bytes += group_bytes;
		}
		if (!runs.empty() && run_bytes < column_frame_bytes / 2) {
			runs.back().second = n_groups;
		} else if (n_groups > 0) {
			runs.emplace_back(run_start, n_groups);
		}
		for (const auto &run : runs) {
			const size_t run_begin = run.first, run_end = run.second;
			const size_t mini_index = split.minis.size();
			std::string mini = "PAR1";
			TValue groups;
			groups.type = CT_LIST;
			groups.elem_type = CT_STRUCT;
			int64_t run_rows = 0;
			bool run_has_dictionary = false;
			for (size_t r = run_begin; r < run_end; r++) {
				TValue group = group_skeletons[r];
				auto cols = group.Field(rg::COLUMNS);
				int64_t byte_size = 0, compressed_size = 0;
				uint64_t first_start = 0;
				for (size_t leaf = field.leaf_begin; leaf < field.leaf_end; leaf++) {
					const Range &range = ranges[r * n_leaves + leaf];
					const uint64_t new_start = mini.size();
					if (leaf == field.leaf_begin) {
						first_start = new_start;
					}
					const int64_t shift = static_cast<int64_t>(new_start) - static_cast<int64_t>(range.start);
					split.segments.push_back({range.start, range.length, mini_index, new_start});
					mini.append(parquet, range.start, range.length);

					TValue chunk = leaf_chunks[leaf][r];
					auto md = chunk.Field(cc::META_DATA);
					if (auto dict = md->Field(cmd::DICTIONARY_PAGE_OFFSET)) {
						run_has_dictionary |= dict->i > 0;
					}
					if (auto encodings = md->Field(cmd::ENCODINGS)) {
						for (auto &e : encodings->elems) {
							run_has_dictionary |=
							    e.i == cmd::ENCODING_PLAIN_DICTIONARY || e.i == cmd::ENCODING_RLE_DICTIONARY;
						}
					}
					for (int16_t id : {cmd::DATA_PAGE_OFFSET, cmd::DICTIONARY_PAGE_OFFSET, cmd::INDEX_PAGE_OFFSET}) {
						if (auto f = md->Field(id)) {
							if (f->i > 0) {
								f->i += shift;
							}
						}
					}
					md->Remove(cmd::BLOOM_FILTER_OFFSET);
					md->Remove(cmd::BLOOM_FILTER_LENGTH);
					if (auto f = chunk.Field(cc::FILE_OFFSET)) {
						if (f->i > 0) {
							f->i += shift;
						}
					}
					for (int16_t id : {cc::OFFSET_INDEX_OFFSET, cc::OFFSET_INDEX_LENGTH, cc::COLUMN_INDEX_OFFSET,
					                   cc::COLUMN_INDEX_LENGTH}) {
						chunk.Remove(id);
					}
					auto tus = md->Field(cmd::TOTAL_UNCOMPRESSED_SIZE);
					byte_size += tus ? tus->i : static_cast<int64_t>(range.length);
					compressed_size += static_cast<int64_t>(range.length);
					cols->elems.push_back(std::move(chunk));
				}
				if (auto rows = group.Field(rg::NUM_ROWS)) {
					run_rows += rows->i;
				}
				group.Remove(rg::SORTING_COLUMNS);
				group.SetInt(rg::TOTAL_BYTE_SIZE, CT_I64, byte_size);
				if (group.Field(rg::FILE_OFFSET)) {
					group.SetInt(rg::FILE_OFFSET, CT_I64, static_cast<int64_t>(first_start));
				}
				if (group.Field(rg::TOTAL_COMPRESSED_SIZE)) {
					group.SetInt(rg::TOTAL_COMPRESSED_SIZE, CT_I64, compressed_size);
				}
				groups.elems.push_back(std::move(group));
			}
			TValue m = meta_skeleton;
			m.SetInt(fmd::NUM_ROWS, CT_I64, run_rows);
			auto ms = m.Field(fmd::SCHEMA);
			TValue root = ms->elems[0];
			root.SetInt(se::NUM_CHILDREN, CT_I32, 1);
			std::vector<TValue> subtree(ms->elems.begin() + static_cast<std::ptrdiff_t>(field.schema_begin),
			                            ms->elems.begin() + static_cast<std::ptrdiff_t>(field.schema_end));
			ms->elems.clear();
			ms->elems.push_back(std::move(root));
			for (auto &element : subtree) {
				ms->elems.push_back(std::move(element));
			}
			*m.Field(fmd::ROW_GROUPS) = std::move(groups);
			if (auto mo = m.Field(fmd::COLUMN_ORDERS)) {
				std::vector<TValue> kept(mo->elems.begin() + static_cast<std::ptrdiff_t>(field.leaf_begin),
				                         mo->elems.begin() + static_cast<std::ptrdiff_t>(field.leaf_end));
				mo->elems = std::move(kept);
			}
			TWriter writer;
			writer.WriteStruct(m);
			mini += writer.out;
			uint32_t len = static_cast<uint32_t>(writer.out.size());
			mini.append(reinterpret_cast<const char *>(&len), 4);
			mini += "PAR1";
			split.minis.push_back(std::move(mini));
			split.has_dictionary.push_back(run_has_dictionary);
		}
	}
	// Everything not inside a column chunk is a raw piece.
	uint64_t pos = 0;
	for (auto &range : sorted) {
		if (range.start > pos) {
			split.raw.push_back({pos, parquet.substr(pos, range.start - pos)});
		}
		pos = range.start + range.length;
	}
	if (pos < n) {
		split.raw.push_back({pos, parquet.substr(pos)});
	}
	std::sort(split.segments.begin(), split.segments.end(),
	          [](const ColumnSegment &a, const ColumnSegment &b) { return a.logical_start < b.logical_start; });
	out = std::move(split);
	return true;
}

std::string BuildColumnBundle(const ColumnSplit &split, const std::vector<std::string> &frames) {
	if (frames.size() != split.minis.size()) {
		throw Error("openzl_bridge: column bundle: frame count does not match the split");
	}
	uint64_t raw_bytes = 0;
	for (auto &piece : split.raw) {
		raw_bytes += piece.bytes.size();
	}
	const uint64_t tables = frames.size() * 24 + split.segments.size() * 32 + split.raw.size() * 24;
	const uint64_t header_len = kBundleFixed + tables + raw_bytes;
	std::string out(kBundleMagic, 8);
	PutU64(out, header_len);
	PutU64(out, frames.size());
	PutU64(out, split.segments.size());
	PutU64(out, split.raw.size());
	uint64_t frame_off = header_len;
	for (size_t c = 0; c < frames.size(); c++) {
		PutU64(out, frame_off);
		PutU64(out, frames[c].size());
		PutU64(out, split.minis[c].size());
		frame_off += frames[c].size();
	}
	for (auto &seg : split.segments) {
		PutU64(out, seg.logical_start);
		PutU64(out, seg.length);
		PutU64(out, seg.column);
		PutU64(out, seg.mini_offset);
	}
	uint64_t data_off = kBundleFixed + tables;
	for (auto &piece : split.raw) {
		PutU64(out, piece.logical_start);
		PutU64(out, piece.bytes.size());
		PutU64(out, data_off);
		data_off += piece.bytes.size();
	}
	for (auto &piece : split.raw) {
		out += piece.bytes;
	}
	for (auto &frame : frames) {
		out += frame;
	}
	return out;
}

std::vector<uint64_t> BundleColumnLeaves(const BundleIndex &index, const std::string &footer) {
	const size_t n = footer.size();
	if (n < 8 || footer.compare(n - 4, 4, "PAR1") != 0) {
		return {};
	}
	uint32_t meta_len = 0;
	memcpy(&meta_len, footer.data() + n - 8, 4); // little-endian hosts only, like the rest of the bridge
	if (meta_len == 0 || meta_len > n - 8) {
		return {};
	}
	TValue meta;
	try {
		TReader reader(reinterpret_cast<const uint8_t *>(footer.data()) + (n - 8 - meta_len), meta_len);
		meta = reader.ReadStruct();
	} catch (const Malformed &) {
		return {};
	}
	auto row_groups = meta.Field(fmd::ROW_GROUPS);
	if (!row_groups || row_groups->type != CT_LIST) {
		return {};
	}
	// Each column chunk's start (as SplitParquetColumns computes it) -> its leaf index.
	std::unordered_map<uint64_t, uint64_t> leaf_at;
	for (auto &group : row_groups->elems) {
		auto cols = group.Field(rg::COLUMNS);
		if (!cols) {
			return {};
		}
		for (size_t c = 0; c < cols->elems.size(); c++) {
			auto md = cols->elems[c].Field(cc::META_DATA);
			auto dpo = md ? md->Field(cmd::DATA_PAGE_OFFSET) : nullptr;
			if (!dpo) {
				return {};
			}
			auto dio = md->Field(cmd::DICTIONARY_PAGE_OFFSET);
			const int64_t start = (dio && dio->i > 0 && dio->i < dpo->i) ? dio->i : dpo->i;
			leaf_at[static_cast<uint64_t>(start)] = c;
		}
	}
	std::vector<uint64_t> first_start(index.columns.size(), UINT64_MAX);
	for (auto &seg : index.segments) {
		if (seg.column >= first_start.size()) {
			return {};
		}
		first_start[seg.column] = std::min(first_start[seg.column], seg.logical_start);
	}
	std::vector<uint64_t> leaves(index.columns.size());
	for (size_t m = 0; m < leaves.size(); m++) {
		auto it = leaf_at.find(first_start[m]);
		if (it == leaf_at.end()) {
			return {};
		}
		leaves[m] = it->second;
	}
	return leaves;
}

bool IsColumnBundle(const std::string &prefix) {
	return prefix.size() >= 8 && memcmp(prefix.data(), kBundleMagic, 8) == 0;
}

BundleIndex ReadBundleIndex(uint64_t bundle_length, const std::function<std::string(uint64_t, uint64_t)> &read,
                            const std::string &label) {
	auto bad = [&](const std::string &why) {
		return Error("openzl_bridge: corrupt column bundle in " + label + ": " + why);
	};
	if (bundle_length < kBundleFixed) {
		throw bad("too short");
	}
	std::string fixed = read(0, kBundleFixed);
	if (fixed.size() != kBundleFixed || !IsColumnBundle(fixed)) {
		throw bad("bad magic");
	}
	BundleIndex index;
	index.header_length = GetU64(fixed, 8);
	const uint64_t n_cols = GetU64(fixed, 16), n_segs = GetU64(fixed, 24), n_raw = GetU64(fixed, 32);
	if (index.header_length > bundle_length || index.header_length < kBundleFixed || n_cols > (1u << 20) ||
	    n_segs > (1u << 26) || n_raw > (1u << 26)) {
		throw bad("bad header");
	}
	const uint64_t tables = n_cols * 24 + n_segs * 32 + n_raw * 24;
	if (kBundleFixed + tables > index.header_length) {
		throw bad("tables overrun the header");
	}
	std::string head = read(kBundleFixed, index.header_length - kBundleFixed);
	if (head.size() != index.header_length - kBundleFixed) {
		throw bad("short read");
	}
	size_t at = 0;
	for (uint64_t k = 0; k < n_cols; k++, at += 24) {
		BundleColumn col {GetU64(head, at), GetU64(head, at + 8), GetU64(head, at + 16)};
		if (col.frame_offset < index.header_length || col.frame_offset > bundle_length ||
		    col.frame_length > bundle_length - col.frame_offset) {
			throw bad("column frame out of range");
		}
		index.columns.push_back(col);
	}
	for (uint64_t k = 0; k < n_segs; k++, at += 32) {
		ColumnSegment seg {GetU64(head, at), GetU64(head, at + 8), GetU64(head, at + 16), GetU64(head, at + 24)};
		if (seg.column >= n_cols || seg.mini_offset > index.columns[seg.column].mini_size ||
		    seg.length > index.columns[seg.column].mini_size - seg.mini_offset) {
			throw bad("segment out of range");
		}
		index.segments.push_back(seg);
	}
	for (uint64_t k = 0; k < n_raw; k++, at += 24) {
		uint64_t start = GetU64(head, at), length = GetU64(head, at + 8), data_off = GetU64(head, at + 16);
		if (data_off < kBundleFixed + tables || data_off > index.header_length ||
		    length > index.header_length - data_off) {
			throw bad("raw piece out of range");
		}
		index.raw.push_back({start, head.substr(data_off - kBundleFixed, length)});
	}
	// The segments and raw pieces must tile [0, total) exactly.
	struct Span {
		uint64_t start, length;
	};
	std::vector<Span> spans;
	for (auto &s : index.segments) {
		spans.push_back({s.logical_start, s.length});
	}
	for (auto &r : index.raw) {
		spans.push_back({r.logical_start, r.bytes.size()});
	}
	std::sort(spans.begin(), spans.end(), [](const Span &a, const Span &b) { return a.start < b.start; });
	uint64_t pos = 0;
	for (auto &s : spans) {
		if (s.start != pos) {
			throw bad("byte ranges do not tile the file");
		}
		pos += s.length;
	}
	index.total_size = pos;
	std::sort(index.segments.begin(), index.segments.end(),
	          [](const ColumnSegment &a, const ColumnSegment &b) { return a.logical_start < b.logical_start; });
	std::sort(index.raw.begin(), index.raw.end(),
	          [](const RawPiece &a, const RawPiece &b) { return a.logical_start < b.logical_start; });
	return index;
}

namespace {
struct ParallelState {
	std::vector<size_t> order;
	std::atomic<size_t> next {0};
	const std::function<void(size_t)> *work = nullptr;
	std::mutex lock;
	std::exception_ptr error;

	void Run() {
		while (true) {
			size_t k = next.fetch_add(1);
			if (k >= order.size()) {
				return;
			}
			{
				std::lock_guard<std::mutex> guard(lock);
				if (error) {
					return;
				}
			}
			try {
				(*work)(order[k]);
			} catch (...) {
				std::lock_guard<std::mutex> guard(lock);
				if (!error) {
					error = std::current_exception();
				}
			}
		}
	}
};
} // namespace

void ParallelFor(size_t n, size_t threads, const std::vector<size_t> &sizes, const std::function<void(size_t)> &work) {
	ParallelState state;
	state.work = &work;
	for (size_t i = 0; i < n; i++) {
		state.order.push_back(i);
	}
	if (sizes.size() == n) {
		std::stable_sort(state.order.begin(), state.order.end(),
		                 [&](size_t a, size_t b) { return sizes[a] > sizes[b]; });
	}
	const size_t helpers = std::min(threads, n) > 1 ? std::min(threads, n) - 1 : 0;
#ifdef OPENZL_COLUMNS_PTHREAD
	std::vector<pthread_t> started;
	for (size_t t = 0; t < helpers; t++) {
		pthread_attr_t attr;
		pthread_attr_init(&attr);
		pthread_attr_setstacksize(&attr, 16u << 20);
		pthread_t id;
		if (pthread_create(
		        &id, &attr,
		        [](void *arg) -> void * {
			        static_cast<ParallelState *>(arg)->Run();
			        return nullptr;
		        },
		        &state) == 0) {
			started.push_back(id);
		}
		pthread_attr_destroy(&attr);
	}
	state.Run();
	for (auto &id : started) {
		pthread_join(id, nullptr);
	}
#else
	std::vector<std::thread> started;
	for (size_t t = 0; t < helpers; t++) {
		started.emplace_back([&state]() { state.Run(); });
	}
	state.Run();
	for (auto &th : started) {
		th.join();
	}
#endif
	if (state.error) {
		std::rethrow_exception(state.error);
	}
}

std::string CompressColumnsToBundle(const ColumnSplit &split, size_t threads,
                                    const std::function<std::string(const std::string &, bool)> &compress) {
	std::vector<std::string> frames(split.minis.size());
	std::vector<size_t> sizes;
	for (auto &mini : split.minis) {
		sizes.push_back(mini.size());
	}
	ParallelFor(split.minis.size(), threads, sizes,
	            [&](size_t c) { frames[c] = compress(split.minis[c], split.has_dictionary[c]); });
	return BuildColumnBundle(split, frames);
}

std::string ReassembleBundle(const std::string &bundle, const std::string &label) {
	auto index = ReadBundleIndex(
	    bundle.size(), [&](uint64_t off, uint64_t len) { return bundle.substr(off, len); }, label);
	std::string out(index.total_size, '\0');
	for (auto &piece : index.raw) {
		memcpy(&out[piece.logical_start], piece.bytes.data(), piece.bytes.size());
	}
	for (size_t c = 0; c < index.columns.size(); c++) {
		auto &col = index.columns[c];
		std::string mini = DecompressFrame(bundle.substr(col.frame_offset, col.frame_length), label);
		if (mini.size() != col.mini_size) {
			throw Error("openzl_bridge: corrupt column bundle in " + label + ": column " + std::to_string(c) +
			            " decompressed to the wrong size");
		}
		for (auto &seg : index.segments) {
			if (seg.column == c) {
				memcpy(&out[seg.logical_start], mini.data() + seg.mini_offset, seg.length);
			}
		}
	}
	return out;
}

} // namespace openzl_bridge
