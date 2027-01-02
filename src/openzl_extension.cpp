#define DUCKDB_EXTENSION_MAIN

#include "openzl_extension.hpp"
#include "openzl_bridge.hpp"
#include "openzl_columns.hpp"
#include <future>
#if defined(__MINGW32__) || defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#endif
#include <functional>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <thread>
#include "openzl_file_system.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/opener_file_system.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/statement/select_statement.hpp"
#include "duckdb/parser/tableref/subqueryref.hpp"
#include "duckdb/parser/tableref/table_function_ref.hpp"
#include "duckdb/parser/expression/constant_expression.hpp"
#include "duckdb/parser/expression/function_expression.hpp"
#include "openzl_train_bridge.hpp"

#include "duckdb.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/copy_function_catalog_entry.hpp"
#include "duckdb/main/query_result_stream.hpp"
#include "duckdb/catalog/default/default_table_functions.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/function/copy_function.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/parser/parsed_data/copy_info.hpp"

#include <atomic>
#include <cstdio>
#include <fstream>

namespace duckdb {

// Runtime settings (registered in LoadInternal):
//   openzl_max_compress_bytes -- refuse to compress one canonical-parquet
//     input bigger than this in a single call (memory guard; compression peaks
//     at ~4x input in RAM).
//   openzl_chunk_size_bytes   -- COPY ... (FORMAT OPENZL) starts a new
//     independent chunk once the staged parquet reaches this size; 0 disables.
static size_t OpenzlSizeSetting(ClientContext &context, const char *name, size_t fallback) {
	Value v;
	if (context.TryGetCurrentSetting(name, v) && !v.IsNull()) {
		return static_cast<size_t>(v.GetValue<uint64_t>());
	}
	return fallback;
}

static size_t OpenzlMaxCompressBytes(ClientContext &context) {
	return OpenzlSizeSetting(context, "openzl_max_compress_bytes", openzl_bridge::kDefaultMaxCompressBytes);
}

// openzl_compression_level (1-9, default openzl_bridge::kDefaultCompressionLevel): used wherever a call doesn't pass
// an explicit level (openzl_compress's short forms, COPY without
// COMPRESSION_LEVEL, openzl_train without compression_level).
static int OpenzlDefaultCompressionLevel(ClientContext &context) {
	Value v;
	if (context.TryGetCurrentSetting("openzl_compression_level", v) && !v.IsNull()) {
		return static_cast<int>(v.GetValue<int64_t>());
	}
	return openzl_bridge::kDefaultCompressionLevel;
}

// openzl_format_version / openzl_profile / openzl_parquet_chunk_bytes: the
// graph-shaping defaults, overridable per COPY (FORMAT_VERSION, PROFILE,
// PARQUET_CHUNK_SIZE_BYTES). See GraphOptions in openzl_bridge.hpp.
static openzl_bridge::GraphOptions OpenzlDefaultGraphOptions(ClientContext &context) {
	openzl_bridge::GraphOptions g;
	Value v;
	if (context.TryGetCurrentSetting("openzl_format_version", v) && !v.IsNull()) {
		g.format_version = static_cast<int>(v.GetValue<int64_t>());
	}
	if (context.TryGetCurrentSetting("openzl_profile", v) && !v.IsNull()) {
		g.profile = v.ToString();
	}
	if (context.TryGetCurrentSetting("openzl_permissive_compression", v) && !v.IsNull()) {
		g.permissive = v.GetValue<bool>() ? 1 : 0;
	}
	if (context.TryGetCurrentSetting("openzl_parquet_chunk_bytes", v) && !v.IsNull()) {
		auto bytes = v.GetValue<int64_t>();
		g.parquet_chunk_bytes = bytes < 0 ? openzl_bridge::kAutoParquetChunkBytes : static_cast<size_t>(bytes);
	}
	return g;
}

static size_t OpenzlDefaultChunkBytes(ClientContext &context) {
	return OpenzlSizeSetting(context, "openzl_chunk_size_bytes", openzl_bridge::kDefaultChunkBytes);
}

// openzl_decompress(input_zl, output_parquet) -> output_parquet
//
// Decompresses an OpenZL archive back into a plain, directly queryable
// parquet file. Typical usage:
//   SELECT openzl_decompress('data.zl', 'data.parquet');
//   SELECT * FROM read_parquet('data.parquet');
inline void OpenzlDecompressFun(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &input_vec = args.data[0];
	auto &output_vec = args.data[1];
	BinaryExecutor::Execute<string_t, string_t, string_t>(
	    input_vec, output_vec, result, args.size(), [&](string_t input_path, string_t output_path) {
		    try {
			    openzl_bridge::Decompress(input_path.GetString(), output_path.GetString());
		    } catch (const openzl_bridge::Error &e) {
			    throw IOException(e.what());
		    }
		    return StringVector::AddString(result, output_path);
	    });
}

// openzl_compress(input_parquet, output_zl) -> output_zl
//
// Canonicalizes and OpenZL-compresses a parquet file. Does not delete the
// source file. Typical usage:
//   COPY tbl TO 'staging.parquet' (FORMAT PARQUET);
//   SELECT openzl_compress('staging.parquet', 'data.zl');
inline void OpenzlCompressFun(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &input_vec = args.data[0];
	auto &output_vec = args.data[1];
	BinaryExecutor::Execute<string_t, string_t, string_t>(
	    input_vec, output_vec, result, args.size(), [&](string_t input_path, string_t output_path) {
		    try {
			    openzl_bridge::CompressParquet(input_path.GetString(), output_path.GetString(), string(),
			                                   OpenzlDefaultCompressionLevel(state.GetContext()),
			                                   OpenzlMaxCompressBytes(state.GetContext()),
			                                   OpenzlDefaultGraphOptions(state.GetContext()));
		    } catch (const openzl_bridge::Error &e) {
			    throw IOException(e.what());
		    }
		    return StringVector::AddString(result, output_path);
	    });
}

// openzl_compress(input_parquet, output_zl, trained_compressor[, compression_level]) -> output_zl
//
// Same as openzl_compress/2, but compresses with a compressor previously
// produced by openzl_train() instead of the generic "parquet" graph.
// `trained_compressor` may be '' or NULL to fall back to the generic graph
// (useful when a caller wants a single code path that conditionally trains).
// `compression_level` (1-9, default 9) applies either way.
//
// Implemented with plain per-row Value access rather than a vectorized
// executor: this function does real file I/O and OpenZL compression work per
// call, so the row-boxing overhead here is immaterial.
inline void OpenzlCompressWithOptionsFun(DataChunk &args, ExpressionState &state, Vector &result) {
	auto count = args.size();
	result.SetVectorType(VectorType::FLAT_VECTOR);
	for (idx_t i = 0; i < count; i++) {
		auto input_path = args.data[0].GetValue(i).ToString();
		auto output_path = args.data[1].GetValue(i).ToString();
		auto trained_value = args.data[2].GetValue(i);
		string trained_path = trained_value.IsNull() ? string() : trained_value.ToString();
		int compression_level = OpenzlDefaultCompressionLevel(state.GetContext());
		if (args.ColumnCount() > 3) {
			auto level_value = args.data[3].GetValue(i);
			if (!level_value.IsNull()) {
				compression_level = level_value.GetValue<int32_t>();
			}
		}
		try {
			openzl_bridge::CompressParquet(input_path, output_path, trained_path, compression_level,
			                               OpenzlMaxCompressBytes(state.GetContext()),
			                               OpenzlDefaultGraphOptions(state.GetContext()));
		} catch (const openzl_bridge::Error &e) {
			throw IOException(e.what());
		}
		result.SetValue(i, Value(output_path));
	}
}

// openzl_compress(input_parquet, output_zl, trained_compressor_bytes[, compression_level]) -> output_zl
//
// Same as the VARCHAR trained_compressor overload above, except the trained
// compressor is passed as already-in-memory bytes -- e.g. a BLOB column read
// back from a table, for callers who keep trained compressors "inside the
// database" instead of as standalone files (see openzl_train's
// compressor_bytes output column). Unlike the path-based overload, an empty/
// NULL blob is an error, not a generic-graph fallback: use the VARCHAR
// overload with '' for that.
inline void OpenzlCompressWithBlobOptionsFun(DataChunk &args, ExpressionState &state, Vector &result) {
	auto count = args.size();
	result.SetVectorType(VectorType::FLAT_VECTOR);
	for (idx_t i = 0; i < count; i++) {
		auto input_path = args.data[0].GetValue(i).ToString();
		auto output_path = args.data[1].GetValue(i).ToString();
		auto trained_value = args.data[2].GetValue(i);
		if (trained_value.IsNull()) {
			throw IOException("openzl_compress: trained_compressor_bytes must not be NULL");
		}
		string compressor_bytes = StringValue::Get(trained_value);
		int compression_level = OpenzlDefaultCompressionLevel(state.GetContext());
		if (args.ColumnCount() > 3) {
			auto level_value = args.data[3].GetValue(i);
			if (!level_value.IsNull()) {
				compression_level = level_value.GetValue<int32_t>();
			}
		}
		try {
			openzl_bridge::CompressParquetWithCompressorBytes(
			    input_path, output_path, compressor_bytes, compression_level,
			    OpenzlMaxCompressBytes(state.GetContext()), OpenzlDefaultGraphOptions(state.GetContext()));
		} catch (const openzl_bridge::Error &e) {
			throw IOException(e.what());
		}
		result.SetValue(i, Value(output_path));
	}
}

// openzl_chunk_count(path) -> BIGINT: number of independent parquet chunks in
// an archive (1 for an ordinary single-frame archive).
inline void OpenzlChunkCountFun(DataChunk &args, ExpressionState &state, Vector &result) {
	UnaryExecutor::Execute<string_t, int64_t>(args.data[0], result, args.size(), [&](string_t path) {
		try {
			return static_cast<int64_t>(openzl_bridge::ChunkCount(path.GetString()));
		} catch (const openzl_bridge::Error &e) {
			throw IOException(e.what());
		}
	});
}

// read_openzl(path) -> table
//
// Single-call read: decompresses the archive straight into memory and reads
// it back through DuckDB's own parquet reader, with no intermediate
// .parquet file ever touching disk. Typical usage:
//   SELECT * FROM read_openzl('data.zl');
//
// Built on the "openzl://" virtual filesystem (openzl_file_system.hpp),
// registered below: read_parquet('openzl://data.zl') opens that scheme,
// which decompresses "data.zl" into an in-memory buffer
// (openzl_bridge::DecompressToBuffer) and serves reads directly from it --
// the same mechanism extensions like httpfs use for "s3://"/"https://".
// Each call re-decompresses (no cross-call caching), so repeated reads of
// the same archive cost repeated decompression, not repeated disk I/O.
//
// read_openzl takes one path or a list; each may be a glob (data/*.zl, s3://bucket/x/*.zl) and may be
// remote. It forwards to read_parquet, with the read_parquet options below passed through. Implemented as a
// bind_replace table function that rewrites itself to `SELECT * FROM read_parquet([...], ...)`.
static const char *const kReadOpenzlPassThrough[] = {
    "hive_partitioning", "filename", "union_by_name", "file_row_number", "hive_types_autocast", "binary_as_string"};

static unique_ptr<TableRef> ReadOpenzlBindReplace(ClientContext &context, TableFunctionBindInput &input) {
	auto &arg = input.inputs[0];
	if (arg.IsNull()) {
		throw BinderException("read_openzl: path must not be NULL");
	}
	vector<string> paths;
	if (arg.type().id() == LogicalTypeId::LIST) {
		for (auto &v : ListValue::GetChildren(arg)) {
			if (v.IsNull()) {
				throw BinderException("read_openzl: paths must not be NULL");
			}
			paths.push_back(v.ToString());
		}
		if (paths.empty()) {
			throw BinderException("read_openzl: the path list is empty");
		}
	} else {
		paths.push_back(arg.ToString());
	}
	// read_parquet(['openzl://...', ...], <named options>), built directly: going through SQL text and the parser cost
	// about 70us a query, half the cost of a count(*) on a small archive.
	vector<Value> full_paths;
	for (auto &p : paths) {
		full_paths.emplace_back(StringUtil::StartsWith(p, "openzl://") ? p : "openzl://" + p);
	}
	vector<FunctionArgument> children;
	children.emplace_back(ConstantExpression::FromValue(Value::LIST(LogicalType::VARCHAR, std::move(full_paths))));
	for (auto &kv : input.named_parameters) {
		if (kv.second.IsNull()) {
			continue; // not given (keyword-only parameters default to NULL)
		}
		auto value = ConstantExpression::FromValue(kv.second);
		value->SetAlias(kv.first);
		children.emplace_back(kv.first, std::move(value));
	}
	auto ref = make_uniq<TableFunctionRef>();
	ref->function = make_uniq<FunctionExpression>("read_parquet", std::move(children));
	return std::move(ref);
}

static TableFunctionSet GetReadOpenzlFunctions() {
	TableFunctionSet set("read_openzl");
	vector<LogicalType> types {LogicalType::VARCHAR, LogicalType::LIST(LogicalType::VARCHAR)};
	for (auto &type : types) {
		TableFunction f("read_openzl", vector<LogicalType> {type}, nullptr);
		f.bind_replace = ReadOpenzlBindReplace;
		for (auto name : kReadOpenzlPassThrough) {
			// filename takes a BOOLEAN or a column name, as in read_parquet
			auto t = string(name) == "filename" ? LogicalType::ANY : LogicalType::BOOLEAN;
			f.GetSignature().AddKeywordOnly(name, t, Value(string(name) == "filename" ? LogicalType::SQLNULL : t));
		}
		set.AddFunction(f);
	}
	return set;
}

// openzl_train(sample_paths, output_path[, named options...]) -> table
//
// Trains a compressor against a batch of representative canonical-parquet
// sample files (same schema as the table(s) it'll later compress) and writes
// the result to output_path, for reuse via openzl_compress's or
// COPY ... FORMAT OPENZL's trained-compressor argument. Typical usage:
//   SELECT * FROM openzl_train(
//     ['sample1.parquet', 'sample2.parquet'], 'nbbo.compressor',
//     clustering_trainer := 'bottom_up', dict_training := true);
//
// output_path may be NULL to skip writing a file entirely: every result row
// still carries the trained compressor's raw bytes in compressor_bytes, for
// the caller to persist "inside the database" instead -- e.g.
// CREATE TABLE compressors AS SELECT * FROM openzl_train([...], NULL);
// stores it in an ordinary table (a BLOB column), rather than as a
// standalone file. Both may be used together (write a file AND get the
// bytes back) -- output_path only controls on-disk persistence.
//
// Returns one row per candidate. Normally that's a single row --
// pareto_frontier := true instead returns one row per point on the
// ratio/speed trade-off curve, letting the caller pick one.
//
// All options below are optional; see openzl_train_bridge.hpp for what each
// one does to OpenZL's training search.
struct OpenzlTrainBindData : public TableFunctionData {
	vector<openzl_bridge::TrainedOutput> outputs;
};

static Value GetNamedParameter(TableFunctionBindInput &input, const string &name) {
	auto it = input.named_parameters.find(Identifier(name));
	if (it == input.named_parameters.end()) {
		return Value();
	}
	return it->second;
}

static string GetNamedString(TableFunctionBindInput &input, const string &name, const string &default_value) {
	auto value = GetNamedParameter(input, name);
	return value.IsNull() ? default_value : value.ToString();
}

static int64_t GetNamedBigint(TableFunctionBindInput &input, const string &name, int64_t default_value) {
	auto value = GetNamedParameter(input, name);
	return value.IsNull() ? default_value : value.GetValue<int64_t>();
}

static bool GetNamedBool(TableFunctionBindInput &input, const string &name, bool default_value) {
	auto value = GetNamedParameter(input, name);
	return value.IsNull() ? default_value : value.GetValue<bool>();
}

static openzl_bridge::ClusteringTrainer ParseClusteringTrainer(const string &value) {
	if (value == "greedy") {
		return openzl_bridge::ClusteringTrainer::Greedy;
	}
	if (value == "bottom_up") {
		return openzl_bridge::ClusteringTrainer::BottomUp;
	}
	if (value == "full_split") {
		return openzl_bridge::ClusteringTrainer::FullSplit;
	}
	throw BinderException("openzl_train: clustering_trainer must be 'greedy', 'bottom_up', or 'full_split', got '" +
	                      value + "'");
}

static unique_ptr<FunctionData> OpenzlTrainBind(ClientContext &context, TableFunctionBindInput &input,
                                                vector<LogicalType> &return_types, vector<Identifier> &names) {
	if (input.inputs[0].IsNull() || input.inputs[0].type().id() != LogicalTypeId::LIST) {
		throw BinderException(
		    "openzl_train: first argument must be a list of sample file paths, e.g. ['a.parquet', 'b.parquet']");
	}
	vector<string> sample_paths;
	for (auto &child : ListValue::GetChildren(input.inputs[0])) {
		sample_paths.push_back(StringValue::Get(child));
	}
	// NULL means "don't write a file, just return the bytes" -- see the
	// comment on OpenzlTrainBindData above.
	string output_path = input.inputs[1].IsNull() ? string() : StringValue::Get(input.inputs[1]);

	openzl_bridge::TrainOptions opts;
	opts.threads = static_cast<unsigned int>(GetNamedBigint(input, "threads", 0));
	opts.clustering_trainer = ParseClusteringTrainer(GetNamedString(input, "clustering_trainer", "greedy"));
	opts.num_samples = static_cast<size_t>(GetNamedBigint(input, "num_samples", 0));
	opts.no_ace_successors = GetNamedBool(input, "no_ace_successors", false);
	opts.no_clustering = GetNamedBool(input, "no_clustering", false);
	opts.dict_training = GetNamedBool(input, "dict_training", false);
	opts.max_time_secs = static_cast<size_t>(GetNamedBigint(input, "max_time_secs", 0));
	opts.max_file_size_mb = static_cast<size_t>(GetNamedBigint(input, "max_file_size_mb", 0));
	opts.max_total_size_mb = static_cast<size_t>(GetNamedBigint(input, "max_total_size_mb", 0));
	opts.pareto_frontier = GetNamedBool(input, "pareto_frontier", false);
	opts.max_num_candidates = static_cast<size_t>(GetNamedBigint(input, "max_num_candidates", 0));
	opts.compression_level =
	    static_cast<int>(GetNamedBigint(input, "compression_level", OpenzlDefaultCompressionLevel(context)));
	opts.verbose = GetNamedBool(input, "verbose", false);
	{
		auto g = OpenzlDefaultGraphOptions(context);
		opts.format_version = static_cast<int>(GetNamedBigint(input, "format_version", g.format_version));
		auto chunk = GetNamedBigint(input, "parquet_chunk_bytes", -1);
		opts.parquet_chunk_bytes = chunk < 0 ? g.parquet_chunk_bytes : static_cast<size_t>(chunk);
	}
	{
		auto bench_it = input.named_parameters.find("benchmark");
		if (bench_it != input.named_parameters.end() && !bench_it->second.IsNull()) {
			opts.benchmark_set = true;
			opts.benchmark = bench_it->second.GetValue<bool>();
		}
		auto bench_files_it = input.named_parameters.find("benchmark_files");
		if (bench_files_it != input.named_parameters.end() && !bench_files_it->second.IsNull()) {
			for (auto &child : ListValue::GetChildren(bench_files_it->second)) {
				opts.benchmark_paths.push_back(StringValue::Get(child));
			}
		}
	}

	auto result = make_uniq<OpenzlTrainBindData>();
	try {
		result->outputs = openzl_bridge::Train(sample_paths, output_path, opts);
	} catch (const openzl_bridge::Error &e) {
		throw IOException(e.what());
	}

	return_types.push_back(LogicalType::BIGINT);
	names.push_back("candidate_index");
	return_types.push_back(LogicalType::VARCHAR);
	names.push_back("output_path");
	return_types.push_back(LogicalType::BLOB);
	names.push_back("compressor_bytes");
	// NULL unless benchmarking ran (default on for pareto_frontier; see the
	// benchmark / benchmark_files parameters).
	return_types.push_back(LogicalType::DOUBLE);
	names.push_back("compression_ratio");
	return_types.push_back(LogicalType::DOUBLE);
	names.push_back("compress_mb_s");
	return_types.push_back(LogicalType::DOUBLE);
	names.push_back("decompress_mb_s");
	return std::move(result);
}

struct OpenzlTrainGlobalState : public GlobalTableFunctionState {
	idx_t offset = 0;
};

static unique_ptr<GlobalTableFunctionState> OpenzlTrainInitGlobal(ClientContext &context,
                                                                  TableFunctionInitInput &input) {
	return make_uniq<OpenzlTrainGlobalState>();
}

// The actual training work already happened in Bind (it's a one-shot,
// non-streaming search over a fixed, already-in-hand sample set, not
// something that benefits from the scan-style init/execute split) -- this
// just emits the small number of already-computed result rows.
static void OpenzlTrainFunction(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
	auto &bind_data = data.bind_data->Cast<OpenzlTrainBindData>();
	auto &gstate = data.global_state->Cast<OpenzlTrainGlobalState>();
	idx_t count = 0;
	while (gstate.offset < bind_data.outputs.size() && count < STANDARD_VECTOR_SIZE) {
		auto &out = bind_data.outputs[gstate.offset];
		output.SetValue(0, count, Value::BIGINT(static_cast<int64_t>(gstate.offset)));
		output.SetValue(1, count, out.path.empty() ? Value(LogicalType::VARCHAR) : Value(out.path));
		output.SetValue(2, count, Value::BLOB_RAW(out.compressor_bytes));
		output.SetValue(3, count,
		                out.has_benchmark ? Value::DOUBLE(out.compression_ratio) : Value(LogicalType::DOUBLE));
		output.SetValue(4, count, out.has_benchmark ? Value::DOUBLE(out.compress_mb_s) : Value(LogicalType::DOUBLE));
		output.SetValue(5, count, out.has_benchmark ? Value::DOUBLE(out.decompress_mb_s) : Value(LogicalType::DOUBLE));
		gstate.offset++;
		count++;
	}
	output.SetCardinality(count);
}

static TableFunction GetOpenzlTrainFunction() {
	TableFunction function("openzl_train",
	                       FunctionSignature()
	                           .AddPositionalOnly("sample_paths", LogicalType::LIST(LogicalType::VARCHAR))
	                           .AddPositionalOnly("output_path", LogicalType::VARCHAR),
	                       OpenzlTrainFunction, OpenzlTrainBind, OpenzlTrainInitGlobal);
	// All keyword-only params default to a typed NULL rather than a hardcoded value: the bind
	// function already does its own (sometimes context-dependent, e.g. compression_level's
	// OpenzlDefaultCompressionLevel(context)) IsNull()-gated fallback via GetNamed*/find(), and
	// DuckDB 2.0 requires an explicit default for a keyword-only param to be optional at all --
	// unlike 1.x, omitting default_value here makes the param mandatory on every call.
	function.GetSignature().AddKeywordOnly("threads", LogicalType::BIGINT, Value(LogicalType::BIGINT));
	function.GetSignature().AddKeywordOnly("clustering_trainer", LogicalType::VARCHAR, Value(LogicalType::VARCHAR));
	function.GetSignature().AddKeywordOnly("num_samples", LogicalType::BIGINT, Value(LogicalType::BIGINT));
	function.GetSignature().AddKeywordOnly("no_ace_successors", LogicalType::BOOLEAN, Value(LogicalType::BOOLEAN));
	function.GetSignature().AddKeywordOnly("no_clustering", LogicalType::BOOLEAN, Value(LogicalType::BOOLEAN));
	function.GetSignature().AddKeywordOnly("dict_training", LogicalType::BOOLEAN, Value(LogicalType::BOOLEAN));
	function.GetSignature().AddKeywordOnly("max_time_secs", LogicalType::BIGINT, Value(LogicalType::BIGINT));
	function.GetSignature().AddKeywordOnly("max_file_size_mb", LogicalType::BIGINT, Value(LogicalType::BIGINT));
	function.GetSignature().AddKeywordOnly("max_total_size_mb", LogicalType::BIGINT, Value(LogicalType::BIGINT));
	function.GetSignature().AddKeywordOnly("pareto_frontier", LogicalType::BOOLEAN, Value(LogicalType::BOOLEAN));
	function.GetSignature().AddKeywordOnly("max_num_candidates", LogicalType::BIGINT, Value(LogicalType::BIGINT));
	function.GetSignature().AddKeywordOnly("compression_level", LogicalType::BIGINT, Value(LogicalType::BIGINT));
	function.GetSignature().AddKeywordOnly("verbose", LogicalType::BOOLEAN, Value(LogicalType::BOOLEAN));
	function.GetSignature().AddKeywordOnly("format_version", LogicalType::BIGINT, Value(LogicalType::BIGINT));
	function.GetSignature().AddKeywordOnly("parquet_chunk_bytes", LogicalType::BIGINT, Value(LogicalType::BIGINT));
	function.GetSignature().AddKeywordOnly("benchmark", LogicalType::BOOLEAN, Value(LogicalType::BOOLEAN));
	function.GetSignature().AddKeywordOnly("benchmark_files", LogicalType::LIST(LogicalType::VARCHAR),
	                                       Value(LogicalType::LIST(LogicalType::VARCHAR)));
	return function;
}

// openzl_promote(table[, max_int_digits := 18, decimal_int_digits := 12,
//                 decimal_scale := 6, promote_decimal := true]) -> table
//
// Streams `table` with its all-VARCHAR columns promoted to numeric types --
// but only where that is lossless. A raw mirror often stores every column as
// VARCHAR (DuckDB's CSV type sniffing silently drops non-conforming rows under
// ignore_errors=true, so loading as text is the safe default), and numbers as
// text compress noticeably worse than typed columns. This runs one analysis
// pass at bind time, then reads the table again with the casts applied:
//
//   COPY (SELECT * FROM openzl_promote('tbl')) TO 'tbl.zl' (FORMAT OPENZL);
//
// A VARCHAR column becomes BIGINT if EVERY non-null value is an exact integer
// (`0` or `-?[1-9]` followed by at most max_int_digits-1 digits: no leading
// zeros, no '+', no spaces), else DECIMAL(decimal_int_digits + decimal_scale,
// decimal_scale) if every non-null value is a plain decimal that fits (only
// formatting can differ, e.g. 9.30 -> 9.3, .5 -> 0.5). Anything else, all-NULL
// columns and non-VARCHAR columns pass through unchanged. `table` is the name
// of a table or view, optionally qualified/quoted ("schema"."name").
//
// The table is read through a second connection, so it sees committed data
// only. The scan is single-threaded (a nested streaming query).
struct OpenzlPromoteBindData : public TableFunctionData {
	string select_sql;
	vector<string> promoted; // "column:TYPE" for each promoted column (informational)
};

static string OpenzlPromoteIdent(const string &name) {
	return KeywordHelper::WriteQuoted(name, '"');
}

static unique_ptr<FunctionData> OpenzlPromoteBind(ClientContext &context, TableFunctionBindInput &input,
                                                  vector<LogicalType> &return_types, vector<Identifier> &names) {
	if (input.inputs[0].IsNull()) {
		throw BinderException("openzl_promote: table name must not be NULL");
	}
	string table = StringValue::Get(input.inputs[0]);
	if (table.empty() || table.find(';') != string::npos) {
		throw BinderException("openzl_promote: expected a table or view name, got '%s'", table);
	}
	int64_t max_int_digits = GetNamedBigint(input, "max_int_digits", 18);
	int64_t dec_int_digits = GetNamedBigint(input, "decimal_int_digits", 12);
	int64_t dec_scale = GetNamedBigint(input, "decimal_scale", 6);
	bool promote_decimal = GetNamedBool(input, "promote_decimal", true);
	// fixed_width: an all-digit column whose values all have the SAME length (zero-padded codes such as HHMMSSnnnnnnnnn
	// timestamps) but which can't be a BIGINT because some values start with '0' becomes DECIMAL(L,0), L = that length.
	// Parquet stores it as a plain 64-bit integer (which is what compresses well), and the precision L IS the width, so
	// the change is reversible with openzl_restore(). Opt-in.
	bool fixed_width = GetNamedBool(input, "fixed_width", false);
	if (max_int_digits < 1 || max_int_digits > 18) {
		throw BinderException("openzl_promote: max_int_digits must be between 1 and 18");
	}
	if (dec_scale < 1 || dec_int_digits < 1 || dec_int_digits + dec_scale > 18) {
		throw BinderException(
		    "openzl_promote: decimal_scale and decimal_int_digits must be >= 1 and sum to at most 18");
	}

	Connection con(DatabaseInstance::GetDatabase(context));
	auto desc = con.Query("DESCRIBE SELECT * FROM " + table);
	if (desc->HasError()) {
		throw BinderException("openzl_promote: cannot read '%s': %s", table, desc->GetError());
	}
	vector<string> col_names;
	vector<bool> is_varchar;
	for (auto &row : *desc) {
		col_names.push_back(row.GetBaseValue(0).ToString());
		is_varchar.push_back(row.GetBaseValue(1).ToString() == "VARCHAR");
	}

	string int_re = "(0|-?[1-9][0-9]{0," + std::to_string(max_int_digits - 1) + "})";
	string frac = "[0-9]{1," + std::to_string(dec_scale) + "}";
	string dec_re =
	    "-?((0|[1-9][0-9]{0," + std::to_string(dec_int_digits - 1) + "})(\\." + frac + ")?|\\." + frac + ")";
	string dec_type = "DECIMAL(" + std::to_string(dec_int_digits + dec_scale) + "," + std::to_string(dec_scale) + ")";

	string aggs;
	vector<idx_t> agg_col; // column index for each aggregate triple
	for (idx_t i = 0; i < col_names.size(); i++) {
		if (!is_varchar[i]) {
			continue;
		}
		string c = OpenzlPromoteIdent(col_names[i]);
		if (!aggs.empty()) {
			aggs += ", ";
		}
		aggs += "count(" + c + "), bool_and(" + c + " IS NULL OR regexp_full_match(" + c + ", '" + int_re + "')), " +
		        "bool_and(" + c + " IS NULL OR regexp_full_match(" + c + ", '" + dec_re + "'))";
		if (fixed_width) {
			aggs += ", bool_and(" + c + " IS NULL OR regexp_full_match(" + c + ", '[0-9]+')), min(length(" + c +
			        ")), max(length(" + c + "))";
		}
		agg_col.push_back(i);
	}

	vector<string> verdict(col_names.size());
	auto result = make_uniq<OpenzlPromoteBindData>();
	if (!aggs.empty()) {
		auto stats = con.Query("SELECT " + aggs + " FROM " + table);
		if (stats->HasError()) {
			throw IOException("openzl_promote: analysis of '%s' failed: %s", table, stats->GetError());
		}
		const idx_t stride = fixed_width ? 6 : 3;
		auto stats_row = *stats->begin();
		for (idx_t k = 0; k < agg_col.size(); k++) {
			idx_t i = agg_col[k];
			auto nonnull = stats_row.GetBaseValue(stride * k);
			if (nonnull.IsNull() || nonnull.GetValue<int64_t>() == 0) {
				continue;
			}
			auto all_int = stats_row.GetBaseValue(stride * k + 1);
			auto all_dec = stats_row.GetBaseValue(stride * k + 2);
			bool digits_fixed = false;
			int64_t width = 0;
			if (fixed_width) {
				auto all_digits = stats_row.GetBaseValue(stride * k + 3);
				auto min_len = stats_row.GetBaseValue(stride * k + 4);
				auto max_len = stats_row.GetBaseValue(stride * k + 5);
				if (!all_digits.IsNull() && all_digits.GetValue<bool>() && !min_len.IsNull() && !max_len.IsNull() &&
				    min_len.GetValue<int64_t>() == max_len.GetValue<int64_t>()) {
					width = min_len.GetValue<int64_t>();
					digits_fixed = width >= 2 && width <= 18;
				}
			}
			if (!all_int.IsNull() && all_int.GetValue<bool>()) {
				verdict[i] = "BIGINT";
			} else if (digits_fixed) {
				verdict[i] = "DECIMAL(" + std::to_string(width) + ",0)";
			} else if (promote_decimal && !all_dec.IsNull() && all_dec.GetValue<bool>()) {
				verdict[i] = dec_type;
			}
			if (!verdict[i].empty()) {
				result->promoted.push_back(col_names[i] + ":" + verdict[i]);
			}
		}
	}

	string select_list;
	for (idx_t i = 0; i < col_names.size(); i++) {
		string c = OpenzlPromoteIdent(col_names[i]);
		if (i > 0) {
			select_list += ", ";
		}
		select_list += verdict[i].empty() ? c : "CAST(" + c + " AS " + verdict[i] + ") AS " + c;
	}
	result->select_sql = "SELECT " + select_list + " FROM " + table;

	auto schema = con.Query(result->select_sql + " LIMIT 0");
	if (schema->HasError()) {
		throw IOException("openzl_promote: %s", schema->GetError());
	}
	return_types = schema->GetTypes();
	names = schema->GetNames();
	return std::move(result);
}

struct OpenzlPromoteGlobalState : public GlobalTableFunctionState {
	unique_ptr<Connection> con;
	unique_ptr<QueryResult> stream;
	idx_t MaxThreads() const override {
		return 1;
	}
};

static unique_ptr<GlobalTableFunctionState> OpenzlPromoteInitGlobal(ClientContext &context,
                                                                    TableFunctionInitInput &input) {
	auto &bind_data = input.bind_data->Cast<OpenzlPromoteBindData>();
	auto state = make_uniq<OpenzlPromoteGlobalState>();
	state->con = make_uniq<Connection>(DatabaseInstance::GetDatabase(context));
	state->stream = state->con->Submit(bind_data.select_sql);
	if (state->stream->HasError()) {
		throw IOException("openzl_promote: %s", state->stream->GetError());
	}
	return std::move(state);
}

static void OpenzlPromoteFunction(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
	auto &state = data.global_state->Cast<OpenzlPromoteGlobalState>();
	auto chunk = state.stream->FetchRaw(); // throws on an execution error
	if (!chunk || chunk->size() == 0) {
		output.SetCardinality(0);
		return;
	}
	output.Reference(*chunk);
}

static TableFunction GetOpenzlPromoteFunction() {
	TableFunction function("openzl_promote", {LogicalType::VARCHAR}, OpenzlPromoteFunction, OpenzlPromoteBind,
	                       OpenzlPromoteInitGlobal);
	// See GetOpenzlTrainFunction() for why these default to a typed NULL rather than a literal.
	function.GetSignature().AddKeywordOnly("max_int_digits", LogicalType::BIGINT, Value(LogicalType::BIGINT));
	function.GetSignature().AddKeywordOnly("decimal_int_digits", LogicalType::BIGINT, Value(LogicalType::BIGINT));
	function.GetSignature().AddKeywordOnly("decimal_scale", LogicalType::BIGINT, Value(LogicalType::BIGINT));
	function.GetSignature().AddKeywordOnly("promote_decimal", LogicalType::BOOLEAN, Value(LogicalType::BOOLEAN));
	function.GetSignature().AddKeywordOnly("fixed_width", LogicalType::BOOLEAN, Value(LogicalType::BOOLEAN));
	return function;
}

// openzl_restore(path) -> table
//
// The inverse of openzl_promote(..., fixed_width := true): reads an archive (or any parquet, via read_openzl) and turns
// every DECIMAL(L,0) column, with 2 <= L <= 18, back into a zero-padded VARCHAR of width L (`lpad(CAST(c AS VARCHAR),
// L, '0')`), restoring e.g. '093000123456789' from 93000123456789. Other columns pass through unchanged. Only use it on
// data that was written with fixed_width promotion: a genuine DECIMAL(L,0) column would be padded too.
static unique_ptr<FunctionData> OpenzlRestoreBind(ClientContext &context, TableFunctionBindInput &input,
                                                  vector<LogicalType> &return_types, vector<Identifier> &names) {
	if (input.inputs[0].IsNull()) {
		throw BinderException("openzl_restore: path must not be NULL");
	}
	string path = StringValue::Get(input.inputs[0]);
	string source = "read_openzl(" + KeywordHelper::WriteQuoted(path, '\'') + ")";
	Connection con(DatabaseInstance::GetDatabase(context));
	auto desc = con.Query("DESCRIBE SELECT * FROM " + source);
	if (desc->HasError()) {
		throw IOException("openzl_restore: cannot read '%s': %s", path, desc->GetError());
	}
	auto result = make_uniq<OpenzlPromoteBindData>();
	string select_list;
	bool first = true;
	for (auto &row : *desc) {
		string name = row.GetBaseValue(0).ToString();
		string type = row.GetBaseValue(1).ToString();
		string c = OpenzlPromoteIdent(name);
		if (!first) {
			select_list += ", ";
		}
		first = false;
		int width = 0;
		if (type.size() > 11 && type.compare(0, 8, "DECIMAL(") == 0 && type.compare(type.size() - 3, 3, ",0)") == 0) {
			width = std::atoi(type.substr(8, type.size() - 11).c_str());
		}
		if (width >= 2 && width <= 18) {
			select_list += "lpad(CAST(" + c + " AS VARCHAR), " + std::to_string(width) + ", '0') AS " + c;
			result->promoted.push_back(name + ":VARCHAR(" + std::to_string(width) + ")");
		} else {
			select_list += c;
		}
	}
	result->select_sql = "SELECT " + select_list + " FROM " + source;
	auto schema = con.Query(result->select_sql + " LIMIT 0");
	if (schema->HasError()) {
		throw IOException("openzl_restore: %s", schema->GetError());
	}
	return_types = schema->GetTypes();
	names = schema->GetNames();
	return std::move(result);
}

static TableFunction GetOpenzlRestoreFunction() {
	return TableFunction("openzl_restore", {LogicalType::VARCHAR}, OpenzlPromoteFunction, OpenzlRestoreBind,
	                     OpenzlPromoteInitGlobal);
}

// Process-wide count of chunks that fell back from a trained compressor to the generic graph (COPY option
// FALLBACK_TO_GENERIC). Cumulative; read the difference around a COPY to see how many chunks of it fell back.
static std::atomic<int64_t> g_fallback_chunks {0};

inline void OpenzlFallbackChunksFun(DataChunk &args, ExpressionState &state, Vector &result) {
	result.SetVectorType(VectorType::CONSTANT_VECTOR);
	ConstantVector::GetData<int64_t>(result)[0] = g_fallback_chunks.load();
}

// Process-wide count of files of multi-file scans (DuckLake tables) read with the native scan; the others went through
// read_parquet. Cumulative, like openzl_decompressed_chunks.
inline void OpenzlNativeScanFilesFun(DataChunk &args, ExpressionState &state, Vector &result) {
	result.SetVectorType(VectorType::CONSTANT_VECTOR);
	ConstantVector::GetData<int64_t>(result)[0] = static_cast<int64_t>(OpenzlNativeScanFiles());
}

// Process-wide count of archive chunks decompressed by openzl:// reads (stored-footer and cache hits excluded).
inline void OpenzlDecompressedChunksFun(DataChunk &args, ExpressionState &state, Vector &result) {
	result.SetVectorType(VectorType::CONSTANT_VECTOR);
	ConstantVector::GetData<int64_t>(result)[0] = static_cast<int64_t>(OpenzlDecompressedChunks());
}

// COPY tbl TO 'data.zl' (FORMAT OPENZL)
//
// Delegates entirely to the catalog's registered "parquet" CopyFunction to do
// the actual writing -- staged into a canonical (uncompressed, plain-encoded,
// no dictionary) temp parquet file next to the real destination -- then
// OpenZL-compresses that temp file into the real destination on finalize and
// removes it. This avoids reimplementing a parquet writer: we only own the
// bind/global-state bookkeeping and forward every row batch straight through
// to parquet's own sink/combine/finalize.
struct OpenzlCopyBindData : public FunctionData {
	OpenzlCopyBindData() : parquet_copy_function("parquet") {
	}

	CopyFunction parquet_copy_function;
	// The staging parquet writers. Usually one, for every column. With container version 3 and the automatic
	// dictionary limit, a table with both string and other columns stages two (see OpenzlCopyBind): string columns
	// with a high dictionary limit (dictionary-encoded strings compress smaller and decode faster than plain ones) and
	// the rest with the automatic one (OpenZL compresses plain numbers far better than dictionary indices). Each
	// chunk's parts are merged back into one parquet file in the COPY's column order (MergeParquetColumns).
	struct StagingPart {
		unique_ptr<FunctionData> bind;
		vector<column_t> columns; // the COPY's column indexes this part stages, ascending
		vector<LogicalType> types;
	};
	vector<StagingPart> parts;
	// The merged file's top-level columns, in the COPY's order: {part, column within the part}.
	vector<std::pair<size_t, size_t>> merge_order;
	// When string columns get the higher limit: the same string columns again at the other columns' limit, staged
	// only while a chunk has fewer than alt_max_rows rows (five times the string limit: one full row group by
	// default) and less than kOpenzlAltMaxBytes staged. In a full row group the string limit lets only columns with
	// at most a fifth distinct values take a dictionary; a shorter one (a small table, a table's tail) can take one for
	// mostly unique values, which only makes the column larger. So at the end of such a chunk each string column
	// keeps whichever encoding compresses smaller. `alt.columns` equals parts[alt_source].columns.
	bool has_alt = false;
	StagingPart alt;
	size_t alt_source = 0;
	idx_t alt_max_rows = 0;
	// '' = use the generic "parquet" graph (default).
	string trained_compressor_path;
	int compression_level = openzl_bridge::kDefaultCompressionLevel; // set from openzl_compression_level at bind time
	// If true (the default), parquet's own writer stages into an in-memory
	// buffer (OpenzlBufferFileSystem) instead of a real temp file on disk, so
	// no intermediate file ever exists -- see OpenzlStartChunk/OpenzlEndChunk.
	// Only the current chunk is ever held (bounded by chunk_size_bytes);
	// IN_MEMORY false stages it in <target>.openzl_staging.parquet instead.
	bool in_memory = true;
	// Start a new independent chunk once the staged parquet reaches this many
	// bytes (0 = never: one chunk, subject to openzl_max_compress_bytes).
	// Bounds peak memory to ~4x chunk size regardless of table size. Defaults
	// to the openzl_chunk_size_bytes setting; the CHUNK_SIZE_BYTES option
	// overrides it per COPY.
	size_t chunk_size_bytes = 0;
	size_t max_compress_bytes = openzl_bridge::kDefaultMaxCompressBytes;
	openzl_bridge::GraphOptions graph;
	// If the trained compressor fails on a chunk (even in permissive mode), compress that chunk with the generic graph
	// instead of failing the COPY. Chunks are independent frames, so mixing is valid. Counted in
	// openzl_fallback_chunks().
	bool fallback_to_generic = false;
	// Archive container version (openzl_container_version / CONTAINER_VERSION): 2 stores each chunk's parquet footer
	// so readers can plan without decompressing; 1 is the previous layout, for older readers.
	int container_version = openzl_bridge::kDefaultContainerVersion;
	// Chunks compressed concurrently (openzl_compress_threads / COMPRESS_THREADS), while the next chunk stages.
	idx_t compress_threads = 1;
	// Container version 3: a column frame covers row groups until it holds this many bytes (0 = the whole chunk).
	idx_t column_frame_bytes = openzl_bridge::kDefaultColumnFrameBytes;
	// Container version 3: the staged parquet's dictionary_size_limit (entries per column chunk; 0 = no dictionaries).
	// Columns with dictionary pages compress with the serial graph (the parquet graph takes plain pages only).
	idx_t dictionary_size_limit = 0;
	// The dictionary limit of the string-column part when the staging is split (see parts); 0 = not split.
	idx_t string_dictionary_size_limit = 0;

	unique_ptr<FunctionData> Copy() const override {
		auto result = make_uniq<OpenzlCopyBindData>();
		result->parquet_copy_function = parquet_copy_function;
		for (auto &part : parts) {
			StagingPart copy;
			copy.bind = part.bind->Copy();
			copy.columns = part.columns;
			copy.types = part.types;
			result->parts.push_back(std::move(copy));
		}
		result->merge_order = merge_order;
		result->string_dictionary_size_limit = string_dictionary_size_limit;
		result->has_alt = has_alt;
		result->alt_source = alt_source;
		result->alt_max_rows = alt_max_rows;
		if (has_alt) {
			result->alt.bind = alt.bind->Copy();
			result->alt.columns = alt.columns;
			result->alt.types = alt.types;
		}
		result->trained_compressor_path = trained_compressor_path;
		result->compression_level = compression_level;
		result->in_memory = in_memory;
		result->chunk_size_bytes = chunk_size_bytes;
		result->max_compress_bytes = max_compress_bytes;
		result->graph = graph;
		result->fallback_to_generic = fallback_to_generic;
		result->container_version = container_version;
		result->compress_threads = compress_threads;
		result->column_frame_bytes = column_frame_bytes;
		result->dictionary_size_limit = dictionary_size_limit;
		return std::move(result);
	}
	bool Equals(const FunctionData &other_p) const override {
		auto &other = other_p.Cast<OpenzlCopyBindData>();
		if (parts.size() != other.parts.size()) {
			return false;
		}
		for (size_t k = 0; k < parts.size(); k++) {
			if (!parts[k].bind->Equals(*other.parts[k].bind) || parts[k].columns != other.parts[k].columns) {
				return false;
			}
		}
		if (has_alt != other.has_alt || (has_alt && !alt.bind->Equals(*other.alt.bind))) {
			return false;
		}
		return string_dictionary_size_limit == other.string_dictionary_size_limit &&
		       trained_compressor_path == other.trained_compressor_path &&
		       compression_level == other.compression_level && in_memory == other.in_memory &&
		       chunk_size_bytes == other.chunk_size_bytes && max_compress_bytes == other.max_compress_bytes &&
		       graph.format_version == other.graph.format_version && graph.profile == other.graph.profile &&
		       graph.parquet_chunk_bytes == other.graph.parquet_chunk_bytes &&
		       graph.permissive == other.graph.permissive && fallback_to_generic == other.fallback_to_generic &&
		       container_version == other.container_version && compress_threads == other.compress_threads &&
		       column_frame_bytes == other.column_frame_bytes && dictionary_size_limit == other.dictionary_size_limit;
	}
};

struct OpenzlCopyGlobalState : public GlobalFunctionData {
	// Per staging part (see OpenzlCopyBindData::parts): its staging target and parquet writer state.
	vector<string> tmp_parquet_paths;
	string final_zl_path;
	vector<unique_ptr<GlobalFunctionData>> parquet_global_states;
	// Set once the sink has started the parquet writer's first chunk; chunks
	// are appended here as each one is compressed (see OpenzlRotateChunk).
	unique_ptr<openzl_bridge::ChunkedArchiveWriter> archive;
	// Parquet-staging state for the chunk currently being written. Only ever
	// touched from the single sink thread (a null execution_mode makes DuckDB
	// use the non-parallel COPY sink), except the very first init.
	idx_t chunk_index = 0;
	bool current_chunk_open = false;
	// Whether the open chunk has rows: a chunk is only rotated out once it has some. A fresh parquet writer has
	// already staged its 4-byte header, so with a CHUNK_SIZE_BYTES that small the first write used to rotate out an
	// empty chunk.
	bool current_chunk_has_rows = false;
	idx_t current_chunk_rows = 0;
	// Chunks being compressed in the background, appended to the archive in order.
	struct PendingChunk {
		std::future<std::string> frame;
		uint64_t raw_size;
		std::string footer;
	};
	std::deque<PendingChunk> pending;
	// For FILE_SIZE_BYTES: compressed and canonical bytes of the chunks appended so far.
	uint64_t appended_compressed = 0;
	uint64_t appended_raw = 0;
	// Batch mode: a parquet writer used only to prepare (encode) row groups, in parallel on DuckDB's threads, so the
	// serial flush just appends them to the current chunk's writer. A prepared row group carries its own layout and
	// can be flushed into any writer of the same schema -- DuckDB's batch COPY prepares against one file's state and
	// flushes into rotated files the same way. Nothing is ever flushed into this writer: it stages to an in-memory
	// buffer holding parquet's 4-byte header, discarded with the state.
	vector<unique_ptr<GlobalFunctionData>> prepare_parquet_states; // per staging part
	vector<string> prepare_parquet_paths;
	// The alternative string staging (OpenzlCopyBindData::alt) of the open chunk, while it is small.
	string alt_path;
	unique_ptr<GlobalFunctionData> alt_global;
	std::atomic<bool> alt_active {false};
	unique_ptr<GlobalFunctionData> alt_prepare_state;
	string alt_prepare_path;

	~OpenzlCopyGlobalState() override {
		prepare_parquet_states.clear();
		alt_prepare_state.reset();
		alt_global.reset();
		if (!alt_prepare_path.empty()) {
			prepare_parquet_paths.push_back(alt_prepare_path);
		}
		if (!alt_path.empty() && StringUtil::StartsWith(alt_path, "openzl-buffer://")) {
			prepare_parquet_paths.push_back(alt_path);
		}
		for (auto &path : prepare_parquet_paths) {
			try {
				OpenzlBufferFileSystem::TakeBuffer(path);
			} catch (...) { // NOLINT: nothing to discard
			}
		}
	}
};

struct OpenzlCopyLocalState : public LocalFunctionData {
	vector<unique_ptr<LocalFunctionData>> parquet_local_states; // per staging part
	unique_ptr<LocalFunctionData> alt_local;
};

// The alternative string staging (OpenzlCopyBindData::alt) also stops once a chunk has staged this much: it doubles
// the staged string columns and compresses them twice more at the chunk's end.
static constexpr size_t kOpenzlAltMaxBytes = 64 << 20;

// Parquet writer options COPY ... FORMAT OPENZL passes through to the staging parquet writer. The others don't apply:
// the archive always stages uncompressed V1 pages, and it drops page indexes and bloom filters when it builds the
// container.
static constexpr const char *kOpenzlForwardedParquetOptions[] = {"row_group_size", "row_group_size_bytes", "field_ids",
                                                                 "kv_metadata", "timestamp_is_adjusted_to_utc"};

// Lists the options COPY ... FORMAT OPENZL accepts, so the binder rejects anything else (typos included) with
// suggestions instead of ignoring it.
static void OpenzlCopyOptions(ClientContext &context, CopyOptionsInput &input) {
	auto &options = input.options;
	const auto w = CopyOptionMode::WRITE_ONLY;
	options["compression_level"] = CopyOption(LogicalType::BIGINT, w);
	options["trained_compressor"] = CopyOption(LogicalType::VARCHAR, w);
	options["in_memory"] = CopyOption(LogicalType::BOOLEAN, w);
	options["chunk_size_bytes"] = CopyOption(LogicalType::BIGINT, w);
	options["compress_threads"] = CopyOption(LogicalType::BIGINT, w);
	options["format_version"] = CopyOption(LogicalType::BIGINT, w);
	options["profile"] = CopyOption(LogicalType::VARCHAR, w);
	options["permissive"] = CopyOption(LogicalType::BOOLEAN, w);
	options["container_version"] = CopyOption(LogicalType::BIGINT, w);
	options["column_frame_bytes"] = CopyOption(LogicalType::BIGINT, w);
	options["fallback_to_generic"] = CopyOption(LogicalType::BOOLEAN, w);
	options["parquet_chunk_size_bytes"] = CopyOption(LogicalType::BIGINT, w);
	options["dictionary_size_limit"] = CopyOption(LogicalType::BIGINT, w);
	options["string_dictionary_size_limit"] = CopyOption(LogicalType::BIGINT, w);
	// Listed so the bind can explain that OpenZL replaces the parquet codec.
	options["compression"] = CopyOption(LogicalType::ANY, w);
	options["codec"] = CopyOption(LogicalType::ANY, w);
	// Passed through to the parquet writer; take the parquet writer's types.
	options["row_group_size"] = CopyOption(LogicalType::UBIGINT, w);
	options["row_group_size_bytes"] = CopyOption(LogicalType::ANY, w);
	options["field_ids"] = CopyOption(LogicalType::ANY, w);
	options["kv_metadata"] = CopyOption(LogicalType::ANY, w);
	options["timestamp_is_adjusted_to_utc"] = CopyOption(LogicalType::ANY, w);
}

static unique_ptr<FunctionData> OpenzlCopyBind(ClientContext &context, CopyFunctionBindInput &input,
                                               const vector<Identifier> &names, const vector<LogicalType> &sql_types) {
	auto &parquet_entry =
	    Catalog::GetEntry<CopyFunctionCatalogEntry>(context, SYSTEM_CATALOG, DEFAULT_SCHEMA, "parquet");

	auto result = make_uniq<OpenzlCopyBindData>();
	result->parquet_copy_function = parquet_entry.function;

	// Stage uncompressed parquet regardless of what the user passed. Pages are plain-encoded (the form OpenZL's parquet
	// graph requires), except that container version 3 lets low-cardinality columns keep dictionary pages -- see
	// DICTIONARY_SIZE_LIMIT below.
	CopyInfo parquet_info;
	parquet_info.format = "parquet";
	// The binder only lets through the options OpenzlCopyOptions lists. Of those, the parquet writer options pass
	// straight through: row-group size shapes how large a chunk can overshoot its target and how much the parquet
	// writer buffers, and FIELD_IDS keeps the parquet column ids (DuckLake identifies columns by them when repacking
	// its data files).
	for (const char *opt : kOpenzlForwardedParquetOptions) {
		auto rg_it = input.info.options.find(opt);
		if (rg_it != input.info.options.end() && !rg_it->second.empty()) {
			parquet_info.options[opt] = rg_it->second;
		}
	}
	for (const char *opt : {"compression", "codec"}) {
		if (input.info.options.find(opt) != input.info.options.end()) {
			throw BinderException("COPY ... FORMAT OPENZL compresses with OpenZL; it takes no %s option (set "
			                      "COMPRESSION_LEVEL instead, or use FORMAT PARQUET for a parquet codec)",
			                      StringUtil::Upper(opt));
		}
	}
	{
		Value v;
		int64_t threads = 0;
		if (context.TryGetCurrentSetting("openzl_compress_threads", v) && !v.IsNull()) {
			threads = v.GetValue<int64_t>();
		}
		auto ct_it = input.info.options.find("compress_threads");
		if (ct_it != input.info.options.end() && !ct_it->second.empty()) {
			threads = ct_it->second[0].GetValue<int64_t>();
		}
		if (threads < 0) {
			throw BinderException("COMPRESS_THREADS must be >= 0 (0 = automatic)");
		}
		if (threads == 0) {
			threads = std::max<int64_t>(1, std::min<int64_t>(4, std::thread::hardware_concurrency()));
		}
		result->compress_threads = static_cast<idx_t>(threads);
	}
	parquet_info.file_path = input.info.file_path;
	parquet_info.options["compression"] = {Value("uncompressed")};

	auto trained_it = input.info.options.find("trained_compressor");
	if (trained_it != input.info.options.end() && !trained_it->second.empty()) {
		result->trained_compressor_path = trained_it->second[0].ToString();
	}
	result->compression_level = OpenzlDefaultCompressionLevel(context);
	auto level_it = input.info.options.find("compression_level");
	if (level_it != input.info.options.end() && !level_it->second.empty()) {
		result->compression_level = level_it->second[0].GetValue<int32_t>();
	}
	auto in_memory_it = input.info.options.find("in_memory");
	if (in_memory_it != input.info.options.end() && !in_memory_it->second.empty()) {
		result->in_memory = in_memory_it->second[0].GetValue<bool>();
	}
	result->chunk_size_bytes = OpenzlDefaultChunkBytes(context);
	auto chunk_it = input.info.options.find("chunk_size_bytes");
	if (chunk_it != input.info.options.end() && !chunk_it->second.empty()) {
		auto v = chunk_it->second[0].GetValue<int64_t>();
		if (v < 0) {
			throw BinderException("CHUNK_SIZE_BYTES must be >= 0 (0 disables chunking)");
		}
		result->chunk_size_bytes = static_cast<size_t>(v);
	}
	result->max_compress_bytes = OpenzlMaxCompressBytes(context);
	result->graph = OpenzlDefaultGraphOptions(context);
	auto fv_it = input.info.options.find("format_version");
	if (fv_it != input.info.options.end() && !fv_it->second.empty()) {
		result->graph.format_version = fv_it->second[0].GetValue<int32_t>();
	}
	auto profile_it = input.info.options.find("profile");
	if (profile_it != input.info.options.end() && !profile_it->second.empty()) {
		result->graph.profile = profile_it->second[0].ToString();
	}
	auto perm_it = input.info.options.find("permissive");
	if (perm_it != input.info.options.end() && !perm_it->second.empty()) {
		result->graph.permissive = perm_it->second[0].GetValue<bool>() ? 1 : 0;
	}
	{
		Value v;
		if (context.TryGetCurrentSetting("openzl_container_version", v) && !v.IsNull()) {
			result->container_version = static_cast<int>(v.GetValue<int64_t>());
		}
		auto cv_it = input.info.options.find("container_version");
		if (cv_it != input.info.options.end() && !cv_it->second.empty()) {
			result->container_version = static_cast<int>(cv_it->second[0].GetValue<int64_t>());
		}
		if (result->container_version < 1 || result->container_version > 3) {
			throw BinderException("CONTAINER_VERSION must be 1, 2 or 3");
		}
	}
	{
		Value v;
		int64_t frame_bytes = static_cast<int64_t>(openzl_bridge::kDefaultColumnFrameBytes);
		if (context.TryGetCurrentSetting("openzl_column_frame_bytes", v) && !v.IsNull()) {
			frame_bytes = v.GetValue<int64_t>();
		}
		auto cfb_it = input.info.options.find("column_frame_bytes");
		if (cfb_it != input.info.options.end() && !cfb_it->second.empty()) {
			frame_bytes = cfb_it->second[0].GetValue<int64_t>();
		}
		if (frame_bytes < 0) {
			throw BinderException("COLUMN_FRAME_BYTES must be >= 0 (0 = one frame per column per chunk)");
		}
		result->column_frame_bytes = static_cast<idx_t>(frame_bytes);
	}
	auto fb_it = input.info.options.find("fallback_to_generic");
	if (fb_it != input.info.options.end() && !fb_it->second.empty()) {
		result->fallback_to_generic = fb_it->second[0].GetValue<bool>();
	}
	auto pchunk_it = input.info.options.find("parquet_chunk_size_bytes");
	if (pchunk_it != input.info.options.end() && !pchunk_it->second.empty()) {
		auto v = pchunk_it->second[0].GetValue<int64_t>();
		if (v < 0) {
			throw BinderException("PARQUET_CHUNK_SIZE_BYTES must be >= 0 (0 = no internal chunking)");
		}
		result->graph.parquet_chunk_bytes = static_cast<size_t>(v);
	}
	try {
		openzl_bridge::ValidateGraphOptions(result->graph);
	} catch (const openzl_bridge::Error &e) {
		throw BinderException(e.what());
	}
	if (!result->trained_compressor_path.empty() && result->graph.profile != "parquet") {
		throw BinderException("COPY ... FORMAT OPENZL: TRAINED_COMPRESSOR is built on the parquet profile and can't "
		                      "be combined with PROFILE '%s'",
		                      result->graph.profile);
	}
	// Dictionary pages (container version 3 without a trained compressor, where each column is its own frame): DuckDB
	// decodes dictionary-encoded strings several times faster than plain ones and keeps them as dictionary vectors,
	// while OpenZL's parquet graph compresses plain numbers far better than dictionary indices. A small entry limit
	// gets both: code-like columns (exchanges, conditions, symbols within a row group) take dictionaries, while
	// high-cardinality columns such as prices exceed it and stay plain. -1 (default) = automatic: one entry per 30
	// rows of a row group (4096 at the default 122880 rows); 0 = no dictionaries. Until v0.2.7 one per 120 (1024):
	// on NYSE short-sale data, whose sizes run to ~1500 distinct values per row group, 4096 made numeric aggregates
	// 1.4-2.5x faster for 3.4% more size; 8192 added size for no more speed.
	bool automatic_dictionary = false;
	int64_t row_group_rows = DEFAULT_ROW_GROUP_SIZE;
	{
		auto rgs_it = input.info.options.find("row_group_size");
		if (rgs_it != input.info.options.end() && !rgs_it->second.empty()) {
			row_group_rows = rgs_it->second[0].GetValue<int64_t>();
		}
	}
	{
		Value v;
		int64_t limit = -1;
		if (context.TryGetCurrentSetting("openzl_dictionary_size_limit", v) && !v.IsNull()) {
			limit = v.GetValue<int64_t>();
		}
		auto dsl_it = input.info.options.find("dictionary_size_limit");
		if (dsl_it != input.info.options.end() && !dsl_it->second.empty()) {
			limit = dsl_it->second[0].GetValue<int64_t>();
		}
		if (limit < -1) {
			throw BinderException("DICTIONARY_SIZE_LIMIT must be >= -1 (-1 = automatic, 0 = no dictionaries)");
		}
		automatic_dictionary = limit == -1;
		// The serial graph (for dictionary columns) needs frame format version 24 or later: automatic mode stays plain
		// when an older version is pinned.
		const bool old_format = result->graph.format_version != 0 && result->graph.format_version < 24;
		if (limit == -1 && old_format) {
			limit = 0;
		}
		if (limit == -1) {
			limit = std::max<int64_t>(1, row_group_rows / 30);
		}
		if (result->container_version != 3 || !result->trained_compressor_path.empty()) {
			limit = 0;
		}
		result->dictionary_size_limit = static_cast<idx_t>(limit);
	}
	// String columns: with the automatic limit, a higher one of their own (STRING_DICTIONARY_SIZE_LIMIT /
	// openzl_string_dictionary_size_limit; -1 = automatic, a fifth of the row group's rows as in DuckDB's parquet
	// writer -- 24576 at the default 122880; 0 = the same limit as the other columns). The writer has no size check:
	// a row group with fewer distinct values than the limit gets a dictionary even when every value is unique, which
	// a limit in proportion to the row group keeps to short tails. On the NYSE reference and TAQ tables,
	// whose many VARCHAR columns run to a few thousand distinct values per row group, string dictionaries made the
	// archive up to 25% smaller and full scans about 2x faster, while the same limit on numeric columns made those
	// tables up to 60% larger. DuckDB's parquet writer takes one limit for all columns, so a table with both kinds
	// stages them in two writers, merged per chunk. FIELD_IDS (numbered per writer) and ROW_GROUP_SIZE_BYTES (which
	// could cut the writers' row groups at different rows) keep one writer.
	{
		Value v;
		int64_t string_limit = -1;
		if (context.TryGetCurrentSetting("openzl_string_dictionary_size_limit", v) && !v.IsNull()) {
			string_limit = v.GetValue<int64_t>();
		}
		auto sdl_it = input.info.options.find("string_dictionary_size_limit");
		if (sdl_it != input.info.options.end() && !sdl_it->second.empty()) {
			string_limit = sdl_it->second[0].GetValue<int64_t>();
		}
		if (string_limit < -1) {
			throw BinderException("STRING_DICTIONARY_SIZE_LIMIT must be >= -1 (-1 = automatic, 0 = same limit as "
			                      "other columns)");
		}
		if (string_limit == -1) {
			string_limit = std::max<int64_t>(1, row_group_rows / 5);
		}
		const bool can_split = automatic_dictionary && result->dictionary_size_limit > 0 && string_limit > 0 &&
		                       static_cast<idx_t>(string_limit) != result->dictionary_size_limit &&
		                       input.info.options.find("field_ids") == input.info.options.end() &&
		                       input.info.options.find("row_group_size_bytes") == input.info.options.end();
		vector<column_t> string_columns, other_columns;
		for (column_t c = 0; c < sql_types.size(); c++) {
			const auto id = sql_types[c].id();
			(can_split && (id == LogicalTypeId::VARCHAR || id == LogicalTypeId::BLOB) ? string_columns : other_columns)
			    .push_back(c);
		}
		auto make_part = [&](const vector<column_t> &columns, idx_t limit) {
			OpenzlCopyBindData::StagingPart part;
			part.columns = columns;
			vector<Identifier> part_names;
			for (auto c : columns) {
				part_names.push_back(names[c]);
				part.types.push_back(sql_types[c]);
			}
			parquet_info.options["dictionary_size_limit"] = {Value::BIGINT(static_cast<int64_t>(limit))};
			CopyFunctionBindInput parquet_bind_input(parquet_info);
			part.bind = result->parquet_copy_function.copy_to_bind(context, parquet_bind_input, part_names, part.types);
			return part;
		};
		auto add_part = [&](const vector<column_t> &columns, idx_t limit) {
			result->parts.push_back(make_part(columns, limit));
		};
		const idx_t base_limit = result->dictionary_size_limit;
		if (string_columns.empty() || other_columns.empty()) {
			// One writer: every column is a string (it takes the string limit) or none is (or no split applies).
			vector<column_t> all;
			for (column_t c = 0; c < sql_types.size(); c++) {
				all.push_back(c);
			}
			if (!string_columns.empty()) {
				result->dictionary_size_limit = static_cast<idx_t>(string_limit);
				result->has_alt = true;
				result->alt = make_part(all, base_limit);
				result->alt_source = 0;
				result->alt_max_rows = static_cast<idx_t>(string_limit) * 5;
			}
			add_part(all, result->dictionary_size_limit);
		} else {
			result->string_dictionary_size_limit = static_cast<idx_t>(string_limit);
			add_part(string_columns, result->string_dictionary_size_limit);
			add_part(other_columns, result->dictionary_size_limit);
			result->has_alt = true;
			result->alt = make_part(string_columns, base_limit);
			result->alt_source = 0;
			result->alt_max_rows = static_cast<idx_t>(string_limit) * 5;
			result->merge_order.resize(sql_types.size());
			for (size_t k = 0; k < result->parts.size(); k++) {
				for (size_t i = 0; i < result->parts[k].columns.size(); i++) {
					result->merge_order[result->parts[k].columns[i]] = {k, i};
				}
			}
		}
	}
	return std::move(result);
}

// Starts a fresh parquet staging target + global state for the next chunk.
static void OpenzlStartChunk(ClientContext &context, OpenzlCopyBindData &bind_data, OpenzlCopyGlobalState &gstate) {
	// `final_zl_path` is whatever the framework decided the real output path
	// is for this run (it may be a "tmp_"-prefixed sibling if it plans to
	// rename over an existing file atomically after we return successfully).
	// Stage parquet's own output under a distinct suffix next to it. Chunks
	// are staged one at a time, so the same staging path is reused.
	// IN_MEMORY: stage into a buffer under the "openzl-buffer://" scheme
	// instead of a real file -- parquet's writer doesn't know the difference,
	// since it opens whatever path we hand it via the database's normal
	// (dispatching) filesystem either way.
	gstate.tmp_parquet_paths.clear();
	gstate.parquet_global_states.clear();
	for (size_t k = 0; k < bind_data.parts.size(); k++) {
		gstate.tmp_parquet_paths.push_back(bind_data.in_memory ? OpenzlBufferFileSystem::GenerateUniquePath()
		                                                       : gstate.final_zl_path + ".openzl_staging" +
		                                                             (k ? std::to_string(k) : "") + ".parquet");
		gstate.parquet_global_states.push_back(bind_data.parquet_copy_function.copy_to_initialize_global(
		    context, *bind_data.parts[k].bind, gstate.tmp_parquet_paths[k]));
	}
	if (bind_data.has_alt) {
		gstate.alt_path = bind_data.in_memory ? OpenzlBufferFileSystem::GenerateUniquePath()
		                                      : gstate.final_zl_path + ".openzl_staging_alt.parquet";
		gstate.alt_global =
		    bind_data.parquet_copy_function.copy_to_initialize_global(context, *bind_data.alt.bind, gstate.alt_path);
		gstate.alt_active = true;
	}
	gstate.current_chunk_open = true;
	gstate.current_chunk_has_rows = false;
	gstate.current_chunk_rows = 0;
}

// Compresses one staged chunk; with FALLBACK_TO_GENERIC a failing trained compressor is retried with the generic graph.
static std::string CompressChunkWithFallback(const OpenzlCopyBindData &bind_data, const std::string &canonical_bytes) {
	try {
		return openzl_bridge::CompressParquetBytesToString(canonical_bytes, bind_data.trained_compressor_path,
		                                                   bind_data.compression_level, bind_data.max_compress_bytes,
		                                                   bind_data.graph);
	} catch (const openzl_bridge::Error &) {
		if (!bind_data.fallback_to_generic || bind_data.trained_compressor_path.empty()) {
			throw;
		}
	}
	g_fallback_chunks++;
	return openzl_bridge::CompressParquetBytesToString(canonical_bytes, "", bind_data.compression_level,
	                                                   bind_data.max_compress_bytes, bind_data.graph);
}

// Compresses one single-column file of a column bundle: dictionary columns with the serial graph, the rest with the
// parquet graph.
static std::string CompressColumnFile(const OpenzlCopyBindData &bind_data, const std::string &mini,
                                      bool has_dictionary) {
	if (openzl_bridge::ColumnUsesSerialGraph(has_dictionary)) {
		auto graph = bind_data.graph;
		graph.profile = "serial";
		return openzl_bridge::CompressParquetBytesToString(mini, "", bind_data.compression_level,
		                                                   bind_data.max_compress_bytes, graph);
	}
	return CompressChunkWithFallback(bind_data, mini);
}

// Container version 3: one frame per top-level parquet column (a column bundle), so readers decompress only the
// columns they read. Falls back to one frame for chunks it can't split and with a trained compressor,
// which is trained on the whole schema and wouldn't fit single-column files.
static std::string CompressChunk(const OpenzlCopyBindData &bind_data, const std::string &canonical_bytes) {
	if (bind_data.container_version == 3 && bind_data.trained_compressor_path.empty()) {
		openzl_bridge::ColumnSplit split;
		if (openzl_bridge::SplitParquetColumns(canonical_bytes, split, bind_data.column_frame_bytes)) {
			// The columns compress in parallel (compress_threads at a time): a single chunk -- or the last one, with
			// nothing left to overlap with -- doesn't wait on one core.
			return openzl_bridge::CompressColumnsToBundle(
			    split, bind_data.compress_threads, [&](const std::string &mini, bool has_dictionary) {
				    return CompressColumnFile(bind_data, mini, has_dictionary);
			    });
		}
	}
	return CompressChunkWithFallback(bind_data, canonical_bytes);
}

// Long-lived threads for background chunk compression: they start on first use and stay for the life of the process
// (the pool is never destroyed, so no worker exits). Each gets an explicit 16MB stack, since OpenZL's graph
// compression nests deeply (100+ frames at level 1).
class OpenzlCompressPool {
public:
	static OpenzlCompressPool &Get() {
		static auto *pool = new OpenzlCompressPool(); // NOLINT: intentionally leaked, see above
		return *pool;
	}

	std::future<std::string> Submit(std::function<std::string()> work, idx_t want_threads) {
		auto task = std::make_shared<std::packaged_task<std::string()>>(std::move(work));
		auto result = task->get_future();
		{
			std::lock_guard<std::mutex> guard(lock_);
			while (workers_ < want_threads && workers_ < kMaxWorkers) {
				StartWorker();
				workers_++;
			}
			queue_.emplace_back([task]() { (*task)(); });
		}
		ready_.notify_one();
		return result;
	}

private:
	static constexpr idx_t kMaxWorkers = 16;
	static constexpr size_t kStackBytes = 16 * 1024 * 1024;

	void StartWorker() {
#if defined(__MINGW32__) || defined(__unix__) || defined(__APPLE__)
		pthread_attr_t attr;
		pthread_attr_init(&attr);
		pthread_attr_setstacksize(&attr, kStackBytes);
		pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
		pthread_t thread;
		auto rc = pthread_create(
		    &thread, &attr,
		    [](void *self) -> void * {
			    static_cast<OpenzlCompressPool *>(self)->Run();
			    return nullptr;
		    },
		    this);
		pthread_attr_destroy(&attr);
		if (rc != 0) {
			throw IOException("openzl: could not start a compression thread (pthread_create returned %d)", rc);
		}
#else
		std::thread([this]() { Run(); }).detach();
#endif
	}

	void Run() {
		while (true) {
			std::function<void()> next;
			{
				std::unique_lock<std::mutex> guard(lock_);
				ready_.wait(guard, [this]() { return !queue_.empty(); });
				next = std::move(queue_.front());
				queue_.pop_front();
			}
			next();
		}
	}

	std::mutex lock_;
	std::condition_variable ready_;
	std::deque<std::function<void()>> queue_;
	idx_t workers_ = 0;
};

// Appends finished background compressions to the archive, in chunk order, until at most `keep` are pending.
static void OpenzlDrainChunks(OpenzlCopyGlobalState &gstate, size_t keep) {
	while (gstate.pending.size() > keep) {
		auto chunk = std::move(gstate.pending.front());
		gstate.pending.pop_front();
		try {
			auto frame = chunk.frame.get();
			gstate.appended_compressed += frame.size();
			gstate.appended_raw += chunk.raw_size;
			gstate.archive->Append(frame, chunk.raw_size, chunk.footer);
		} catch (const openzl_bridge::Error &e) {
			throw IOException(e.what());
		}
	}
}

// Finishes the current chunk's parquet file and starts OpenZL-compressing it on a background thread (up to
// compress_threads at once, so the next chunk stages meanwhile); removes the staging file/buffer either way.
// Reads (and removes) one staged parquet part.
static std::string OpenzlTakeStaged(ClientContext &context, OpenzlCopyBindData &bind_data, const string &path) {
	std::string bytes;
	try {
		if (bind_data.in_memory) {
			// TakeBuffer() removes the entry regardless of what happens next.
			return OpenzlBufferFileSystem::TakeBuffer(path);
		}
		// Read the staged file, refusing an oversized one before allocating.
		auto f = FileSystem::GetFileSystem(context).OpenFile(path, FileFlags::FILE_FLAGS_READ);
		auto size = static_cast<size_t>(f->GetFileSize());
		if (size > bind_data.max_compress_bytes) {
			throw openzl_bridge::Error("openzl: staged parquet chunk is " + std::to_string(size) + " bytes, over the " +
			                           std::to_string(bind_data.max_compress_bytes) +
			                           "-byte compress limit; lower CHUNK_SIZE_BYTES / openzl_chunk_size_bytes, or "
			                           "raise SET openzl_max_compress_bytes.");
		}
		bytes.resize(size);
		if (size) {
			f->Read(&bytes[0], size, 0);
		}
	} catch (const openzl_bridge::Error &e) {
		FileSystem::GetFileSystem(context).TryRemoveFile(path);
		throw IOException(e.what());
	}
	FileSystem::GetFileSystem(context).TryRemoveFile(path);
	return bytes;
}

// Stops staging the alternative string encoding for the open chunk (past its row or byte limit, or it missed
// a batch) and discards what it staged.
static void OpenzlDropAlt(ClientContext &context, OpenzlCopyBindData &bind_data, OpenzlCopyGlobalState &gstate) {
	gstate.alt_active = false;
	if (!gstate.alt_global) {
		return;
	}
	bind_data.parquet_copy_function.copy_to_finalize(context, *bind_data.alt.bind, *gstate.alt_global);
	gstate.alt_global.reset();
	auto path = std::move(gstate.alt_path);
	gstate.alt_path.clear();
	OpenzlTakeStaged(context, bind_data, path);
}

// For a small chunk staged both ways: compresses each string column of parts[alt_source] and of the alternative
// staging, and returns the merge order taking the smaller of each (empty: the alternative wins nowhere). The
// alternative is part index `alt_index` of the merge.
static vector<std::pair<size_t, size_t>> OpenzlChooseStringEncodings(const OpenzlCopyBindData &bind_data,
                                                                     const std::string &source, const std::string &alt,
                                                                     size_t alt_index) {
	openzl_bridge::ColumnSplit a, b;
	if (!openzl_bridge::SplitParquetColumns(source, a, 0) || !openzl_bridge::SplitParquetColumns(alt, b, 0) ||
	    a.minis.size() != bind_data.alt.columns.size() || b.minis.size() != a.minis.size()) {
		return {};
	}
	const size_t n = a.minis.size();
	std::vector<size_t> compressed(2 * n), sizes(2 * n);
	for (size_t i = 0; i < n; i++) {
		sizes[i] = a.minis[i].size();
		sizes[n + i] = b.minis[i].size();
	}
	openzl_bridge::ParallelFor(2 * n, bind_data.compress_threads, sizes, [&](size_t i) {
		const auto &split = i < n ? a : b;
		const size_t f = i % n;
		compressed[i] = CompressColumnFile(bind_data, split.minis[f], split.has_dictionary[f]).size();
	});
	vector<bool> take_alt(n);
	bool any = false;
	for (size_t f = 0; f < n; f++) {
		take_alt[f] = compressed[n + f] < compressed[f];
		any |= take_alt[f];
	}
	if (!any) {
		return {};
	}
	vector<std::pair<size_t, size_t>> order = bind_data.merge_order;
	if (order.empty()) { // one writer: its columns in order
		for (size_t i = 0; i < bind_data.parts[0].columns.size(); i++) {
			order.emplace_back(0, i);
		}
	}
	for (auto &entry : order) {
		if (entry.first == bind_data.alt_source && take_alt[entry.second]) {
			entry.first = alt_index;
		}
	}
	return order;
}

static void OpenzlEndChunk(ClientContext &context, OpenzlCopyBindData &bind_data, OpenzlCopyGlobalState &gstate) {
	for (size_t k = 0; k < bind_data.parts.size(); k++) {
		bind_data.parquet_copy_function.copy_to_finalize(context, *bind_data.parts[k].bind,
		                                                 *gstate.parquet_global_states[k]);
	}
	gstate.parquet_global_states.clear();
	gstate.current_chunk_open = false;
	const bool have_alt = gstate.alt_active && gstate.alt_global;
	if (gstate.alt_global) {
		bind_data.parquet_copy_function.copy_to_finalize(context, *bind_data.alt.bind, *gstate.alt_global);
		gstate.alt_global.reset();
	}
	gstate.alt_active = false;
	std::vector<std::string> staged;
	std::string alt_bytes;
	std::exception_ptr failed;
	for (auto &path : gstate.tmp_parquet_paths) {
		try {
			staged.push_back(OpenzlTakeStaged(context, bind_data, path));
		} catch (...) { // take (and so discard) every part before throwing
			failed = std::current_exception();
		}
	}
	if (!gstate.alt_path.empty()) {
		auto path = std::move(gstate.alt_path);
		gstate.alt_path.clear();
		try {
			alt_bytes = OpenzlTakeStaged(context, bind_data, path);
		} catch (...) {
			failed = std::current_exception();
		}
	}
	if (failed) {
		std::rethrow_exception(failed);
	}
	auto merge_order = bind_data.merge_order;
	if (have_alt) {
		try {
			auto order = OpenzlChooseStringEncodings(bind_data, staged[bind_data.alt_source], alt_bytes, staged.size());
			if (!order.empty()) {
				merge_order = std::move(order);
				staged.push_back(std::move(alt_bytes));
			}
		} catch (const openzl_bridge::Error &e) {
			throw IOException(e.what());
		}
	}
	std::string canonical_bytes;
	if (staged.size() == 1) {
		canonical_bytes = std::move(staged[0]);
	} else {
		std::vector<const std::string *> parts;
		for (auto &part : staged) {
			parts.push_back(&part);
		}
		if (!openzl_bridge::MergeParquetColumns(parts, merge_order, canonical_bytes)) {
			throw IOException("openzl: internal error: the string and other columns' staged parquet parts don't line "
			                  "up (different row groups); set DICTIONARY_SIZE_LIMIT or STRING_DICTIONARY_SIZE_LIMIT 0 "
			                  "to stage in one writer");
		}
	}
	OpenzlDrainChunks(gstate, bind_data.compress_threads - 1);
	OpenzlCopyGlobalState::PendingChunk chunk;
	chunk.raw_size = canonical_bytes.size();
	chunk.footer = openzl_bridge::ParquetFooter(canonical_bytes);
	const OpenzlCopyBindData *bd = &bind_data;
	if (bind_data.compress_threads <= 1) {
		// Serial: compress here, on the COPY's own thread.
		std::promise<std::string> done;
		try {
			done.set_value(CompressChunk(bind_data, canonical_bytes));
		} catch (const openzl_bridge::Error &e) {
			throw IOException(e.what());
		}
		chunk.frame = done.get_future();
		gstate.pending.push_back(std::move(chunk));
		gstate.chunk_index++;
		return;
	}
	auto bytes = std::make_shared<std::string>(std::move(canonical_bytes));
	chunk.frame = OpenzlCompressPool::Get().Submit(
	    [bd, bytes]() {
		    try {
			    return CompressChunk(*bd, *bytes);
		    } catch (const openzl_bridge::Error &e) {
			    throw IOException(e.what());
		    }
	    },
	    bd->compress_threads);
	gstate.pending.push_back(std::move(chunk));
	gstate.chunk_index++;
}

// ChunkedArchiveWriter sink over a DuckDB file handle (local, s3://, ... -- whatever the file system resolves).
struct DuckFileSink : openzl_bridge::ByteSink {
	DuckFileSink(FileSystem &fs, string path) : fs(fs), path(std::move(path)) {
		handle = fs.OpenFile(this->path, FileFlags::FILE_FLAGS_WRITE | FileFlags::FILE_FLAGS_FILE_CREATE_NEW);
	}
	void Write(const char *data, size_t n) override {
		handle->Write(const_cast<char *>(data), n);
	}
	void Close() override {
		handle->Sync();
		handle->Close();
		handle.reset();
	}
	void Abort() override {
		if (handle) {
			try {
				handle->Close();
			} catch (...) {
			}
			handle.reset();
		}
		try {
			fs.TryRemoveFile(path);
		} catch (...) {
		}
	}
	FileSystem &fs;
	string path;
	unique_ptr<FileHandle> handle;
};

// Current staged size of the chunk in progress. The parquet writer's own count (file_size_bytes, which DuckDB's
// FILE_SIZE_BYTES rotation uses) includes bytes still in flight: DuckDB 2.0 writes row groups through a batched
// writer, so the staging file itself lags behind -- by most of a chunk once row groups are prepared in parallel
// and flushed back to back. Otherwise, the bytes that reached the staging file or buffer.
static size_t OpenzlStagedBytes(OpenzlCopyBindData &bind_data, OpenzlCopyGlobalState &gstate) {
	size_t total = 0;
	for (size_t k = 0; k < gstate.tmp_parquet_paths.size(); k++) {
		if (bind_data.parquet_copy_function.file_size_bytes && k < gstate.parquet_global_states.size() &&
		    gstate.parquet_global_states[k]) {
			total += bind_data.parquet_copy_function.file_size_bytes(*gstate.parquet_global_states[k]);
		} else if (bind_data.in_memory) {
			total += OpenzlBufferFileSystem::PeekSize(gstate.tmp_parquet_paths[k]);
		} else {
			std::ifstream f(gstate.tmp_parquet_paths[k], std::ios::binary | std::ios::ate);
			total += f ? static_cast<size_t>(f.tellg()) : 0;
		}
	}
	return total;
}

static unique_ptr<GlobalFunctionData> OpenzlCopyInitGlobal(ClientContext &context, FunctionData &bind_data_p,
                                                           const string &file_path) {
	auto &bind_data = bind_data_p.Cast<OpenzlCopyBindData>();
	auto result = make_uniq<OpenzlCopyGlobalState>();
	result->final_zl_path = file_path;
	if (!bind_data.in_memory && FileSystem::IsRemoteFile(file_path)) {
		throw NotImplementedException("COPY ... (FORMAT OPENZL, IN_MEMORY false) stages next to the destination, so it "
		                              "needs a local destination; use the default IN_MEMORY true for \"%s\"",
		                              file_path);
	}
	// Write through DuckDB's file layer, so COPY ... TO 's3://bucket/x.zl' (FORMAT OPENZL) works like parquet's.
	auto &fs = FileSystem::GetFileSystem(context);
	result->archive = make_uniq<openzl_bridge::ChunkedArchiveWriter>(file_path, [&fs, file_path]() {
		return std::unique_ptr<openzl_bridge::ByteSink>(new DuckFileSink(fs, file_path));
	});
	result->archive->SetContainerVersion(bind_data.container_version);
	OpenzlStartChunk(context, bind_data, *result);
	for (auto &part : bind_data.parts) {
		result->prepare_parquet_paths.push_back(OpenzlBufferFileSystem::GenerateUniquePath());
		result->prepare_parquet_states.push_back(bind_data.parquet_copy_function.copy_to_initialize_global(
		    context, *part.bind, result->prepare_parquet_paths.back()));
	}
	if (bind_data.has_alt) {
		result->alt_prepare_path = OpenzlBufferFileSystem::GenerateUniquePath();
		result->alt_prepare_state = bind_data.parquet_copy_function.copy_to_initialize_global(
		    context, *bind_data.alt.bind, result->alt_prepare_path);
	}
	return std::move(result);
}

static unique_ptr<LocalFunctionData> OpenzlCopyInitLocal(ExecutionContext &context, FunctionData &bind_data_p) {
	auto &bind_data = bind_data_p.Cast<OpenzlCopyBindData>();
	auto result = make_uniq<OpenzlCopyLocalState>();
	for (auto &part : bind_data.parts) {
		result->parquet_local_states.push_back(
		    bind_data.parquet_copy_function.copy_to_initialize_local(context, *part.bind));
	}
	if (bind_data.has_alt) {
		result->alt_local = bind_data.parquet_copy_function.copy_to_initialize_local(context, *bind_data.alt.bind);
	}
	return std::move(result);
}

static void OpenzlCopySink(ExecutionContext &context, FunctionData &bind_data_p, GlobalFunctionData &gstate_p,
                           LocalFunctionData &lstate_p, DataChunk &input) {
	auto &bind_data = bind_data_p.Cast<OpenzlCopyBindData>();
	auto &gstate = gstate_p.Cast<OpenzlCopyGlobalState>();
	auto &lstate = lstate_p.Cast<OpenzlCopyLocalState>();
	// Rotate to a new chunk *before* writing rows, so a chunk is never empty.
	// Sinking is single-threaded (see OpenzlCopyGlobalState), so swapping the
	// parquet global/local state here is safe.
	auto &pq = bind_data.parquet_copy_function;
	if (input.size() == 0) {
		return;
	}
	if (bind_data.chunk_size_bytes > 0 && gstate.current_chunk_has_rows &&
	    OpenzlStagedBytes(bind_data, gstate) >= bind_data.chunk_size_bytes) {
		for (size_t k = 0; k < bind_data.parts.size(); k++) {
			pq.copy_to_combine(context, *bind_data.parts[k].bind, *gstate.parquet_global_states[k],
			                   *lstate.parquet_local_states[k]);
		}
		if (gstate.alt_active) {
			pq.copy_to_combine(context, *bind_data.alt.bind, *gstate.alt_global, *lstate.alt_local);
		}
		OpenzlEndChunk(context.client, bind_data, gstate);
		OpenzlStartChunk(context.client, bind_data, gstate);
		for (size_t k = 0; k < bind_data.parts.size(); k++) {
			lstate.parquet_local_states[k] = pq.copy_to_initialize_local(context, *bind_data.parts[k].bind);
		}
		if (bind_data.has_alt) {
			lstate.alt_local = pq.copy_to_initialize_local(context, *bind_data.alt.bind);
		}
	}
	gstate.current_chunk_has_rows = true;
	auto sink_columns = [&](const OpenzlCopyBindData::StagingPart &part, GlobalFunctionData &global,
	                        LocalFunctionData &local) {
		if (part.columns.size() == input.ColumnCount()) {
			pq.copy_to_sink(context, *part.bind, global, local, input);
			return;
		}
		DataChunk columns;
		columns.InitializeEmpty(part.types);
		for (size_t i = 0; i < part.columns.size(); i++) {
			columns.data[i].Reference(input.data[part.columns[i]]);
		}
		columns.SetCardinality(input.size());
		pq.copy_to_sink(context, *part.bind, global, local, columns);
	};
	for (size_t k = 0; k < bind_data.parts.size(); k++) {
		sink_columns(bind_data.parts[k], *gstate.parquet_global_states[k], *lstate.parquet_local_states[k]);
	}
	gstate.current_chunk_rows += input.size();
	if (gstate.alt_active) {
		if (gstate.current_chunk_rows >= bind_data.alt_max_rows) {
			OpenzlDropAlt(context.client, bind_data, gstate);
		} else {
			sink_columns(bind_data.alt, *gstate.alt_global, *lstate.alt_local);
			if (OpenzlStagedBytes(bind_data, gstate) >= kOpenzlAltMaxBytes) {
				OpenzlDropAlt(context.client, bind_data, gstate);
			}
		}
	}
}

// Batch mode (DuckDB's ordered batch COPY, used when insertion order is preserved): the operator collects
// row-group-sized batches -- honouring ROW_GROUP_SIZE / ROW_GROUP_SIZE_BYTES, which DuckDB 2.0 applies only here
// -- prepares them in parallel and flushes them in order on one thread. Each batch becomes one parquet row group of
// the current chunk. Parquet's prepare step (encoding the row group, most of the staging work) runs in prepare_batch
// against prepare_parquet_states, so it no longer serializes behind the flush; see OpenzlCopyGlobalState.
struct OpenzlPreparedBatch : public PreparedBatchData {
	vector<unique_ptr<PreparedBatchData>> prepared; // per staging part; empty for an empty batch
	unique_ptr<PreparedBatchData> alt;              // the alternative string staging, if it was active
	idx_t rows = 0;
};

static CopyFunctionExecutionMode OpenzlCopyExecutionMode(bool preserve_insertion_order, bool supports_batch_index) {
	return preserve_insertion_order && supports_batch_index ? CopyFunctionExecutionMode::BATCH_COPY_TO_FILE
	                                                        : CopyFunctionExecutionMode::REGULAR_COPY_TO_FILE;
}

static unique_ptr<PreparedBatchData> OpenzlCopyPrepareBatch(ClientContext &context, FunctionData &bind_data,
                                                            GlobalFunctionData &gstate,
                                                            unique_ptr<ColumnDataCollection> collection) {
	auto &bd = bind_data.Cast<OpenzlCopyBindData>();
	auto &state = gstate.Cast<OpenzlCopyGlobalState>();
	auto result = make_uniq<OpenzlPreparedBatch>();
	if (!collection || collection->Count() == 0) {
		return std::move(result);
	}
	result->rows = collection->Count();
	if (bd.has_alt && state.alt_active && collection->Count() < bd.alt_max_rows) {
		// Prepared ahead of the flushes, so a few batches past a chunk's small-size limit are prepared for nothing.
		auto columns = make_uniq<ColumnDataCollection>(context, bd.alt.types);
		for (auto &chunk : collection->Chunks(bd.alt.columns)) {
			columns->Append(chunk);
		}
		result->alt =
		    bd.parquet_copy_function.prepare_batch(context, *bd.alt.bind, *state.alt_prepare_state, std::move(columns));
	}
	if (bd.parts.size() == 1) {
		result->prepared.push_back(bd.parquet_copy_function.prepare_batch(
		    context, *bd.parts[0].bind, *state.prepare_parquet_states[0], std::move(collection)));
		return std::move(result);
	}
	// Each part gets its columns of the batch: one row group per batch in every part, so they line up.
	for (size_t k = 0; k < bd.parts.size(); k++) {
		auto &part = bd.parts[k];
		auto columns = make_uniq<ColumnDataCollection>(context, part.types);
		for (auto &chunk : collection->Chunks(part.columns)) {
			columns->Append(chunk);
		}
		result->prepared.push_back(bd.parquet_copy_function.prepare_batch(
		    context, *part.bind, *state.prepare_parquet_states[k], std::move(columns)));
	}
	return std::move(result);
}

static void OpenzlCopyFlushBatch(ClientContext &context, FunctionData &bind_data_p, GlobalFunctionData &gstate_p,
                                 PreparedBatchData &batch_p) {
	auto &bind_data = bind_data_p.Cast<OpenzlCopyBindData>();
	auto &gstate = gstate_p.Cast<OpenzlCopyGlobalState>();
	auto &batch = batch_p.Cast<OpenzlPreparedBatch>();
	if (batch.prepared.empty()) {
		return;
	}
	if (bind_data.chunk_size_bytes > 0 && gstate.current_chunk_has_rows &&
	    OpenzlStagedBytes(bind_data, gstate) >= bind_data.chunk_size_bytes) {
		OpenzlEndChunk(context, bind_data, gstate);
		OpenzlStartChunk(context, bind_data, gstate);
	}
	gstate.current_chunk_has_rows = true;
	for (size_t k = 0; k < bind_data.parts.size(); k++) {
		bind_data.parquet_copy_function.flush_batch(context, *bind_data.parts[k].bind, *gstate.parquet_global_states[k],
		                                            *batch.prepared[k]);
	}
	gstate.current_chunk_rows += batch.rows;
	if (gstate.alt_active) {
		if (!batch.alt || gstate.current_chunk_rows >= bind_data.alt_max_rows) {
			// Not prepared (too large, or prepared while inactive), or the chunk is past the row limit.
			OpenzlDropAlt(context, bind_data, gstate);
		} else {
			bind_data.parquet_copy_function.flush_batch(context, *bind_data.alt.bind, *gstate.alt_global, *batch.alt);
			if (OpenzlStagedBytes(bind_data, gstate) >= kOpenzlAltMaxBytes) {
				OpenzlDropAlt(context, bind_data, gstate);
			}
		}
	}
}

// FILE_SIZE_BYTES: the archive's size so far -- compressed bytes already appended, plus the chunks still being
// compressed and the chunk being staged, estimated at the archive's compression ratio so far (1/3 before the
// first chunk is done).
static idx_t OpenzlCopyFileSizeBytes(GlobalFunctionData &gstate_p) {
	auto &gstate = gstate_p.Cast<OpenzlCopyGlobalState>();
	uint64_t unfinished = 0;
	for (auto &chunk : gstate.pending) {
		unfinished += chunk.raw_size;
	}
	if (gstate.current_chunk_open) {
		for (auto &path : gstate.tmp_parquet_paths) {
			unfinished += OpenzlBufferFileSystem::PeekSize(path);
		}
	}
	const double ratio =
	    gstate.appended_raw ? double(gstate.appended_compressed) / double(gstate.appended_raw) : 1.0 / 3.0;
	return gstate.appended_compressed + static_cast<idx_t>(double(unfinished) * ratio);
}

static optional_idx OpenzlCopyDesiredBatchSize(ClientContext &context, FunctionData &bind_data_p) {
	auto &bind_data = bind_data_p.Cast<OpenzlCopyBindData>();
	auto &pq = bind_data.parquet_copy_function;
	// Every part's batches must be the same rows; DuckDB's batch size comes from the row-group settings they share.
	return pq.desired_batch_size ? pq.desired_batch_size(context, *bind_data.parts[0].bind) : optional_idx();
}

static void OpenzlCopyCombine(ExecutionContext &context, FunctionData &bind_data_p, GlobalFunctionData &gstate_p,
                              LocalFunctionData &lstate_p) {
	auto &bind_data = bind_data_p.Cast<OpenzlCopyBindData>();
	auto &gstate = gstate_p.Cast<OpenzlCopyGlobalState>();
	auto &lstate = lstate_p.Cast<OpenzlCopyLocalState>();
	for (size_t k = 0; k < bind_data.parts.size(); k++) {
		bind_data.parquet_copy_function.copy_to_combine(
		    context, *bind_data.parts[k].bind, *gstate.parquet_global_states[k], *lstate.parquet_local_states[k]);
	}
	if (gstate.alt_active && lstate.alt_local) {
		bind_data.parquet_copy_function.copy_to_combine(context, *bind_data.alt.bind, *gstate.alt_global,
		                                                *lstate.alt_local);
	}
}

static void OpenzlCopyFinalize(ClientContext &context, FunctionData &bind_data_p, GlobalFunctionData &gstate_p) {
	auto &bind_data = bind_data_p.Cast<OpenzlCopyBindData>();
	auto &gstate = gstate_p.Cast<OpenzlCopyGlobalState>();
	OpenzlEndChunk(context, bind_data, gstate);
	OpenzlDrainChunks(gstate, 0);
	try {
		gstate.archive->Finish();
	} catch (const openzl_bridge::Error &e) {
		throw IOException(e.what());
	}
}

static CopyFunction GetOpenzlCopyFunction() {
	CopyFunction function("openzl");
	function.copy_to_bind = OpenzlCopyBind;
	function.copy_options = OpenzlCopyOptions;
	function.copy_to_initialize_global = OpenzlCopyInitGlobal;
	function.execution_mode = OpenzlCopyExecutionMode;
	function.prepare_batch = OpenzlCopyPrepareBatch;
	function.flush_batch = OpenzlCopyFlushBatch;
	function.desired_batch_size = OpenzlCopyDesiredBatchSize;
	function.file_size_bytes = OpenzlCopyFileSizeBytes;
	function.copy_to_initialize_local = OpenzlCopyInitLocal;
	function.copy_to_sink = OpenzlCopySink;
	function.copy_to_combine = OpenzlCopyCombine;
	function.copy_to_finalize = OpenzlCopyFinalize;
	function.extension = "zl";
	return function;
}

void RegisterOpenzlNativeScan(DBConfig &config); // openzl_native_scan.cpp

static void LoadInternal(ExtensionLoader &loader) {
	loader.RegisterFunction(ScalarFunction("openzl_decompress", {LogicalType::VARCHAR, LogicalType::VARCHAR},
	                                       LogicalType::VARCHAR, OpenzlDecompressFun));

	ScalarFunctionSet openzl_compress_set("openzl_compress");
	openzl_compress_set.AddFunction(
	    ScalarFunction({LogicalType::VARCHAR, LogicalType::VARCHAR}, LogicalType::VARCHAR, OpenzlCompressFun));

	// The 3/4-arg overloads below all take SPECIAL_HANDLING: DuckDB's default
	// null handling makes a scalar function itself a no-op returning NULL
	// (never invoking our code at all) if ANY argument is NULL, which would
	// silently skip compression entirely instead of falling back to the
	// generic graph ('' or NULL, per the doc comments below) or erroring
	// (a NULL trained_compressor_bytes blob) the way we actually want.
	ScalarFunction compress_trained_path({LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR},
	                                     LogicalType::VARCHAR, OpenzlCompressWithOptionsFun);
	compress_trained_path.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	openzl_compress_set.AddFunction(compress_trained_path);

	ScalarFunction compress_trained_path_level(
	    {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::BIGINT}, LogicalType::VARCHAR,
	    OpenzlCompressWithOptionsFun);
	compress_trained_path_level.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	openzl_compress_set.AddFunction(compress_trained_path_level);

	// BLOB overloads: trained compressor as in-memory bytes (e.g. from a
	// table column) instead of a file path.
	ScalarFunction compress_trained_blob({LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::BLOB},
	                                     LogicalType::VARCHAR, OpenzlCompressWithBlobOptionsFun);
	compress_trained_blob.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	openzl_compress_set.AddFunction(compress_trained_blob);

	ScalarFunction compress_trained_blob_level(
	    {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::BLOB, LogicalType::BIGINT}, LogicalType::VARCHAR,
	    OpenzlCompressWithBlobOptionsFun);
	compress_trained_blob_level.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	openzl_compress_set.AddFunction(compress_trained_blob_level);
	loader.RegisterFunction(openzl_compress_set);

	// Registers the "openzl://" scheme (see openzl_file_system.hpp) that
	// read_openzl's macro body opens -- same mechanism httpfs uses for
	// "s3://"/"https://" -- and "openzl-buffer://", the writable in-memory
	// scheme COPY ... FORMAT OPENZL's IN_MEMORY option stages into.
	auto &fs = loader.GetDatabaseInstance().GetFileSystem();
	// The archive layer reads/writes through the *underlying* virtual file system: the database-level wrapper
	// (an OpenerFileSystem) refuses explicit openers, and openzl:// passes on the opener it is called with.
	auto opener_fs = dynamic_cast<OpenerFileSystem *>(&fs);
	FileSystem &inner_fs = opener_fs ? opener_fs->GetFileSystem() : fs;
	fs.RegisterSubSystem(make_uniq<OpenzlFileSystem>(inner_fs));
	fs.RegisterSubSystem(make_uniq<OpenzlBufferFileSystem>());

	auto &config = DBConfig::GetConfig(loader.GetDatabaseInstance());
	RegisterOpenzlNativeScan(config);
	config.AddExtensionOption("openzl_max_compress_bytes",
	                          "Refuse to OpenZL-compress a single canonical-parquet input larger than this many bytes "
	                          "(memory guard: compression peaks at ~4x the input in RAM). Default 500000000 (OpenZL's "
	                          "documented per-payload limit; raising it is unsupported upstream).",
	                          LogicalType::UBIGINT, Value::UBIGINT(openzl_bridge::kDefaultMaxCompressBytes));
	config.AddExtensionOption(
	    "openzl_compression_level",
	    "Default OpenZL compression level (1-9; default 1, 9 compresses most) for openzl_compress, COPY "
	    "... (FORMAT OPENZL) and openzl_train when the call doesn't pass its own level.",
	    LogicalType::BIGINT, Value::BIGINT(openzl_bridge::kDefaultCompressionLevel),
	    [](ClientContext &context, SetScope scope, Value &parameter) {
		    auto level = parameter.GetValue<int64_t>();
		    if (level < 1 || level > 9) {
			    throw InvalidInputException("openzl_compression_level must be between 1 and 9");
		    }
	    });
	config.AddExtensionOption("openzl_format_version",
	                          "OpenZL frame format version to write (8..27); 0 (default) = the newest this build "
	                          "supports. Pin it to make archives readable by an older OpenZL.",
	                          LogicalType::BIGINT, Value::BIGINT(0));
	config.AddExtensionOption("openzl_profile",
	                          "Compression graph: 'parquet' (default, parquet-aware, canonical parquet only) or "
	                          "'serial' (generic bytes, a baseline for what the parquet graph buys).",
	                          LogicalType::VARCHAR, Value("parquet"));
	config.AddExtensionOption(
	    "openzl_permissive_compression",
	    "Permissive mode: when one stage of a (trained) graph rejects its input, only that stage falls "
	    "back to generic compression instead of the whole compression failing. NULL (default) = auto: permissive "
	    "when a trained compressor is used, strict for the generic graph; true/false force it.",
	    LogicalType::BOOLEAN, Value(LogicalType::BOOLEAN));
	loader.RegisterFunction(ScalarFunction("openzl_fallback_chunks", {}, LogicalType::BIGINT, OpenzlFallbackChunksFun));
	loader.RegisterFunction(
	    ScalarFunction("openzl_decompressed_chunks", {}, LogicalType::BIGINT, OpenzlDecompressedChunksFun));
	loader.RegisterFunction(
	    ScalarFunction("openzl_native_scan_files", {}, LogicalType::BIGINT, OpenzlNativeScanFilesFun));
	config.AddExtensionOption(
	    "openzl_container_version",
	    "Archive layout written by COPY ... (FORMAT OPENZL) and openzl:// writes: 3 (default) "
	    "compresses each parquet column separately, so a query decompresses only the columns it "
	    "reads; 2 = one frame per chunk (about 1% smaller); both store each chunk's parquet footer "
	    "uncompressed, so reading metadata or skipping a chunk by its statistics needs no "
	    "decompression. 1 = the earliest layout, for older readers of this extension.",
	    LogicalType::BIGINT, Value::BIGINT(openzl_bridge::kDefaultContainerVersion),
	    [](ClientContext &context, SetScope scope, Value &parameter) {
		    auto v = parameter.GetValue<int64_t>();
		    if (v < 1 || v > 3) {
			    throw InvalidInputException("openzl_container_version must be 1, 2 or 3");
		    }
	    });
	config.AddExtensionOption("openzl_compress_threads",
	                          "COPY ... (FORMAT OPENZL): how many chunks are OpenZL-compressed at once, on background "
	                          "threads, while the next chunk is staged. 0 (default) = automatic (up to 4). Each one "
	                          "in flight holds about 4x CHUNK_SIZE_BYTES of memory.",
	                          LogicalType::BIGINT, Value::BIGINT(0));
	config.AddExtensionOption(
	    "openzl_column_frame_bytes",
	    "Container version 3: each column's OpenZL frame covers consecutive parquet row groups "
	    "until it holds this many bytes, so a query whose filter rules out row groups skips their "
	    "frames. Default 1MiB; 0 = one frame per column per chunk.",
	    LogicalType::BIGINT, Value::BIGINT(static_cast<int64_t>(openzl_bridge::kDefaultColumnFrameBytes)));
	config.AddExtensionOption("openzl_dictionary_size_limit",
	                          "COPY ... (FORMAT OPENZL), container version 3: low-cardinality columns keep parquet "
	                          "dictionary pages up to this many entries (faster to read, often smaller). -1 (default) "
	                          "= automatic (row group rows / 30); 0 = plain pages only, as in v0.1.0.",
	                          LogicalType::BIGINT, Value::BIGINT(-1));
	config.AddExtensionOption("openzl_string_dictionary_size_limit",
	                          "COPY ... (FORMAT OPENZL), container version 3 with the automatic dictionary limit: "
	                          "VARCHAR and BLOB columns keep dictionary pages up to this many entries. -1 (default) "
	                          "= automatic (row group rows / 5); 0 = the same limit as other columns.",
	                          LogicalType::BIGINT, Value::BIGINT(-1));
	config.AddExtensionOption("openzl_cache_bytes",
	                          "Keep the most recently decompressed archive chunks in memory across queries, up to "
	                          "this many bytes (process-wide). 0 (default) = no cache: each query decompresses again.",
	                          LogicalType::UBIGINT, Value::UBIGINT(0),
	                          [](ClientContext &context, SetScope scope, Value &parameter) {
		                          OpenzlSetCacheBytes(parameter.GetValue<uint64_t>());
	                          });
	config.AddExtensionOption("openzl_parquet_chunk_bytes",
	                          "Parquet profile: split the input into independently compressed chunks of about this "
	                          "many bytes inside each frame. -1 (default) = auto: 20000000 when the format version "
	                          "allows it (>= 21), else none; 0 = never; other values need format version >= 21.",
	                          LogicalType::BIGINT, Value::BIGINT(-1),
	                          [](ClientContext &context, SetScope scope, Value &parameter) {
		                          if (parameter.GetValue<int64_t>() < -1) {
			                          throw InvalidInputException("openzl_parquet_chunk_bytes must be >= -1");
		                          }
	                          });
	config.AddExtensionOption("openzl_chunk_size_bytes",
	                          "COPY ... (FORMAT OPENZL) starts a new independent chunk once the staged parquet reaches "
	                          "this many bytes, bounding peak memory regardless of table size; 0 disables chunking. "
	                          "Default 32000000. Overridable per COPY with CHUNK_SIZE_BYTES.",
	                          LogicalType::UBIGINT, Value::UBIGINT(openzl_bridge::kDefaultChunkBytes));

	loader.RegisterFunction(
	    ScalarFunction("openzl_chunk_count", {LogicalType::VARCHAR}, LogicalType::BIGINT, OpenzlChunkCountFun));

	loader.RegisterFunction(GetReadOpenzlFunctions());

	loader.RegisterFunction(GetOpenzlCopyFunction());
	loader.RegisterFunction(GetOpenzlTrainFunction());
	loader.RegisterFunction(GetOpenzlPromoteFunction());
	loader.RegisterFunction(GetOpenzlRestoreFunction());
}

void OpenzlExtension::Load(ExtensionLoader &loader) {
	LoadInternal(loader);
}
std::string OpenzlExtension::Name() {
	return "openzl";
}

std::string OpenzlExtension::Version() const {
#ifdef EXT_VERSION_OPENZL
	return EXT_VERSION_OPENZL;
#else
	return "";
#endif
}

} // namespace duckdb

extern "C" {

DUCKDB_CPP_EXTENSION_ENTRY(openzl, loader) {
	duckdb::LoadInternal(loader);
}
}
