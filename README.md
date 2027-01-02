# duckdb-openzl

A DuckDB extension bridging [OpenZL](https://github.com/meta/openzl) (Meta's
format-aware compression framework) into SQL, for compressing/decompressing
Parquet files.

This repository is based on https://github.com/duckdb/extension-template.

> **Download:** prebuilt extensions for DuckDB v2.0.1 (linux_amd64, linux_arm64, osx_arm64, windows_amd64_mingw) are
> attached to each [release](https://github.com/mrayva/duckdb-openzl/releases); the latest is
> [v0.2.7](https://github.com/mrayva/duckdb-openzl/releases/tag/v0.2.7). Start DuckDB with `-unsigned`, then
> `LOAD '/path/to/openzl.v0.2.7-duckdb-v2.0.1-<platform>.duckdb_extension';` (keep the file name starting with `openzl.`).

> **Branch `duckdb-2.0`** (the default branch): the DuckDB 2.x line, on DuckDB `v2.0.1` and OpenZL `dev` (`ecf4375`).
> `main` stays on DuckDB 1.5.x (`v1.5.6`) and is maintenance-only: bug fixes and 1.5.x patch bumps, no new features.
> API changes handled: `Identifier` for column and option names,
> `Connection::Submit` + `QueryResultStream` instead of `SendQuery`, `BaseQueryResult::GetTypes()/GetNames()`. CI (format, tidy
> and the extension build on every platform) passes.

## Status: native-linked

`src/openzl_bridge.{hpp,cpp}` links OpenZL's C++ library directly
(`openzl::CCtx` / `openzl::DCtx` / `openzl::Compressor`, plus the "parquet"
graph builders from OpenZL's `custom_parsers`) -- there is no runtime
dependency on the `zli` CLI binary or any subprocess call. OpenZL is vendored
as a git submodule (`third_party/openzl`) and built as part of this
extension's own CMake configuration.

The bridge has **no DuckDB dependency** on purpose: the same translation unit
is meant to be reusable as-is by a future Postgres extension. Callers only
see `openzl_bridge::Decompress(...)` / `DecompressToBuffer(...)` /
`CompressParquet(...)`.

(An earlier revision of this extension shelled out to the `zli` CLI tool as a
proof of concept, mirroring how the `wireduck` extension shells out to
`tshark`. See git history if that's of interest -- it's been fully replaced.)

## Why this shape

OpenZL doesn't slot into Parquet's own compression codec enum (SNAPPY, GZIP,
ZSTD, ...) -- no Parquet reader anywhere would know how to decode an
OpenZL-compressed column chunk inside a real `.parquet` file. Instead,
OpenZL's `parquet` profile takes a *canonicalized* (decoded: uncompressed,
plain-encoded) parquet file's bytes and produces a separate `.zl` archive in
its own container format. That `.zl` file is not a valid parquet file, but
decompressing it yields the canonical bytes back, which *are* directly valid,
queryable parquet -- no re-encoding step needed.

So this extension wraps rather than replaces Parquet: compress a `.parquet`
file down to a much smaller `.zl` archive for storage, decompress it back to
a `.parquet` file whenever you actually need to query it.

**Canonicalization is DuckDB's job, not this extension's.** OpenZL's `parquet`
profile only accepts *canonical* parquet: uncompressed, plain-encoded, no
dictionary pages. Rather than linking Arrow's `make_canonical_parquet` tool
(which drags in Arrow/Parquet/Thrift/Snappy as a dependency), DuckDB's own
Parquet writer produces this form directly -- verified byte-for-byte
round-trip correct against real project data:

```sql
COPY tbl TO 'staging.parquet'
  (FORMAT PARQUET, COMPRESSION 'uncompressed', DICTIONARY_SIZE_LIMIT 0);
```

That keeps Arrow out of this project's dependency graph entirely.

## Functions

```sql
LOAD 'openzl';

-- Single-call write: canonicalizes (via the catalog's own "parquet" copy
-- function, staged to a sibling temp file) and OpenZL-compresses in one COPY.
COPY tbl TO 'data.zl' (FORMAT OPENZL);

-- Single-call read: decompresses straight into memory and reads it back --
-- no intermediate .parquet file ever touches disk (see "How the ergonomics
-- functions work" below for how).
SELECT * FROM read_openzl('data.zl');
```

Lower-level, two-step equivalents are also available (what `FORMAT OPENZL` is
built on top of, and what `read_openzl` used to be built on before it moved
to the in-memory approach above), useful when you want an actual `.parquet`
file on disk to inspect or hand to something else:

```sql
-- Write already-canonical parquet, then OpenZL-compress it.
-- Does not delete the source.
COPY tbl TO 'staging.parquet'
  (FORMAT PARQUET, COMPRESSION 'uncompressed', DICTIONARY_SIZE_LIMIT 0);
SELECT openzl_compress('staging.parquet', 'data.zl');

-- Decompress an OpenZL archive into a real, plain, queryable parquet file
-- on disk (unlike read_openzl, this one actually writes a file, at
-- whatever exact path you give it).
SELECT openzl_decompress('data.zl', 'data.parquet');
SELECT * FROM read_parquet('data.parquet');
```

All four throw an `IOException` on failure (missing input, input not
canonical, OpenZL error, etc). `COPY ... (FORMAT OPENZL)` writes no
intermediate file by default (it stages in memory, see `IN_MEMORY` below); with
`IN_MEMORY false` it cleans up its staging file
(`<path>.openzl_staging.parquet`) unconditionally, including on error.

`openzl_compress` and `COPY ... FORMAT OPENZL` both take an optional trained
compressor (see [Training](#training) below) and an explicit compression
level. The trained compressor can be given either as a file path (a
compressor kept "outside the database") or, for `openzl_compress` only, as a
`BLOB` (a compressor kept "inside the database" -- see below):

```sql
-- 2-arg: generic graph, the default compression level (1; 9 compresses most).
SELECT openzl_compress('staging.parquet', 'data.zl');
-- 3-arg: compress with a compressor produced by openzl_train(), as a file path.
SELECT openzl_compress('staging.parquet', 'data.zl', 'nbbo.compressor');
-- 4-arg: trained compressor + explicit level (1-9). '' or NULL for the
-- trained-compressor argument falls back to the generic graph.
SELECT openzl_compress('staging.parquet', 'data.zl', 'nbbo.compressor', 9);
-- BLOB overload: trained compressor as in-memory bytes instead of a path,
-- e.g. read back from a table (NULL is an error here, not a fallback --
-- there's no ambiguity to resolve the way there is with a possibly-empty path).
SELECT openzl_compress('staging.parquet', 'data.zl',
    (SELECT compressor_bytes FROM my_compressors WHERE name = 'nbbo'));

COPY tbl TO 'data.zl' (FORMAT OPENZL, TRAINED_COMPRESSOR 'nbbo.compressor', COMPRESSION_LEVEL 9);
```

(`COPY`'s `TRAINED_COMPRESSOR` option is file-path-only: `COPY` options must
be literal/constant at bind time, so there's no clean way to reference a
per-query BLOB value there the way a scalar function argument can.)

`COPY ... FORMAT OPENZL` also takes `IN_MEMORY` (boolean, default `true`):
the uncompressed parquet that parquet's own writer produces is staged in an
in-memory buffer, so nothing but the final `.zl` archive ever touches disk.
Only the current chunk is held (see
[Large tables](#large-tables-automatic-chunking)), so it's bounded by the
chunk size (32MB by default), not the table size. `IN_MEMORY false` stages to
a real temp file next to the destination (`<path>.openzl_staging.parquet`,
cleaned up automatically) instead, streaming through the OS a row group at a
time -- useful if you set a very large chunk size and want the staging data
off the heap:

```sql
COPY tbl TO 'data.zl' (FORMAT OPENZL, IN_MEMORY false);
```

See "How the ergonomics functions work" below for the mechanism.

## Training

OpenZL's generic "parquet" graph (what every call above uses by default) is
untuned -- the same graph regardless of what's actually in the data. OpenZL
separately ships an offline **training** pipeline that searches for a better
compressor given representative sample data: per-column clustering choices,
optional codec exploration (ACE), and an optional shared dictionary. Since
this project's mirror has a small number of recurring table *shapes* (NBBO,
BBO, admin/CTS, ...) repeated across thousands of daily files, training once
per shape and reusing the result is a real, bounded win -- benchmarked on a
held-out day (not used in training) of one real table, a trained compressor
came out **37% smaller than the generic graph and 30% smaller than zstd at
its own maximum effort level (`COMPRESSION_LEVEL 19`)**.

```sql
-- Train against a batch of same-schema canonical parquet samples.
SELECT * FROM openzl_train(
    ['sample_2025-01.parquet', 'sample_2025-02.parquet', 'sample_2025-03.parquet'],
    'nbbo.compressor',
    clustering_trainer := 'bottom_up',
    dict_training := true
);
-- ┌─────────────────┬─────────────────┬──────────────────┐
-- │ candidate_index │   output_path   │ compressor_bytes │
-- ├─────────────────┼─────────────────┼──────────────────┤
-- │               0 │ nbbo.compressor │ <binary data>    │
-- └─────────────────┴─────────────────┴──────────────────┘

-- Then compress with it, same as any other file:
COPY tbl TO 'data.zl' (FORMAT OPENZL, TRAINED_COMPRESSOR 'nbbo.compressor');
```

`openzl_train`'s first two arguments are positional (sample file list, output
path); everything else is an optional named parameter mirroring OpenZL's own
`openzl::training::TrainParams` field-for-field (see
`src/include/openzl_train_bridge.hpp` for the authoritative doc comments):

| Parameter | Type | Default | What it does |
|---|---|---|---|
| `threads` | BIGINT | hardware concurrency | Parallelism for the training search itself (compress calls stay single-threaded). |
| `clustering_trainer` | VARCHAR | `'greedy'` | Search strategy: `'greedy'` (fastest), `'bottom_up'`, or `'full_split'` (most thorough, slowest). |
| `num_samples` | BIGINT | all | Caps how many of the sample files are actually used. |
| `no_ace_successors` | BOOLEAN | `false` | Skips ACE (Automated Compressor Explorer) codec search -- faster, potentially worse. |
| `no_clustering` | BOOLEAN | `false` | Skips per-column clustering search entirely. |
| `dict_training` | BOOLEAN | `false` | Also trains a shared zstd dictionary -- helps when samples share repeated short strings (symbol codes, venue codes) beyond what clustering alone exploits. |
| `max_time_secs` | BIGINT | no limit | Wall-clock budget for the search. |
| `max_file_size_mb` | BIGINT | 150 | Skips individual sample files larger than this. |
| `max_total_size_mb` | BIGINT | 300 | Stops accumulating samples once their total size crosses this. |
| `pareto_frontier` | BOOLEAN | `false` | Returns a ratio/speed trade-off curve (one row + one output file per point) instead of a single best candidate. |
| `max_num_candidates` | BIGINT | no cap | Caps candidates kept per trainer before combining results. |
| `compression_level` | BIGINT | 9 | Applied to the base graph before training explores variations of it. |
| `benchmark` | BOOLEAN | `true` with `pareto_frontier`, else `false` | Measures each returned candidate and fills the `compression_ratio`, `compress_mb_s` and `decompress_mb_s` columns (NULL otherwise) -- the same numbers `zli train --pareto-frontier` writes to `benchmark.csv`. Costs one extra compress+decompress pass per candidate. |
| `benchmark_files` | VARCHAR[] | the training samples | Canonical parquet files to benchmark on. The default flatters the ratio because the compressor was fit to those samples; pass held-out files for honest numbers. |
| `verbose` | BOOLEAN | `false` | OpenZL's training internals print CLI-style progress bars via a process-global logger; off by default since this runs from SQL, not a terminal. |

Choosing from a Pareto frontier: run with `pareto_frontier := true` and
`benchmark_files := [<held-out files>]`, then `ORDER BY` / `WHERE` on the metric
columns and use the `candidate_index` (or its `compressor_bytes`) that fits,
e.g. `SELECT candidate_index FROM openzl_train(...) WHERE decompress_mb_s > 500 ORDER BY compression_ratio DESC LIMIT 1`.

A trained compressor is tied to the schema it was trained on (same columns,
same types) -- compressing differently-shaped data with it throws an OpenZL
error, not silent misbehavior. Decompression needs no awareness of training
at all: `openzl_decompress`/`read_openzl` work identically either way, since
OpenZL archives are self-describing.

### Where trained compressors live: outside the database, or inside it

Trained compressors are tiny (a serialized graph description, typically a
few KB -- not a copy of any data), so storing one per recurring table shape
costs essentially nothing. `openzl_train`'s `output_path` argument controls
whether one is written to disk at all:

```sql
-- "Outside": write a file (as shown above). output_path is required and
-- non-NULL; this is what every example above does.

-- "Inside": pass NULL for output_path -- no file is written, but every
-- result row still carries the trained compressor's raw bytes in the
-- compressor_bytes column, for storing however you like via ordinary SQL:
CREATE TABLE openzl_compressors AS
SELECT candidate_index, compressor_bytes
FROM openzl_train(['sample1.parquet', 'sample2.parquet'], NULL);

-- Later, compress with it via the BLOB overload of openzl_compress:
SELECT openzl_compress('staging.parquet', 'data.zl',
    (SELECT compressor_bytes FROM openzl_compressors WHERE candidate_index = 0));
```

Nothing stops using both at once (a real output_path *and* reading
compressor_bytes back to also insert into a table) -- `output_path` only
controls on-disk file persistence; the `compressor_bytes` column is always
populated either way. There's no built-in "inside the database" mechanism
beyond that: it's just an ordinary table with a `BLOB` column, so it gets
whatever indexing, backup, and querying behavior any other table would.

## How native linking works

- Building the "parquet" compression graph only needs
  `ZS2_createGraph_genericClustering` (`custom_parsers/shared_components`)
  and `ZL_Parquet_registerGraph` (`custom_parsers/parquet/parquet_graph.h`)
  -- both plain C APIs whose libraries (`shared_components`, `parquet_graph`)
  depend only on core `openzl`, not on the CLI's `tools/arg`
  argument-parsing machinery (`cli/utils/compress_profiles.cpp`, where
  `zli`'s `--profile parquet` flag is wired up, is a separate `utils`
  library that this extension does not link).
- Compression: build an `openzl::Compressor`, call the two functions above to
  register the graph, `selectStartingGraph`, then create an `openzl::CCtx`,
  set `CParam::FormatVersion` to `ZL_MAX_FORMAT_VERSION` (required when
  driving the C++ API directly -- `zli`'s CLI sets this implicitly), and call
  `compressSerial(bytes)`.
- Decompression: `openzl::DCtx().decompressSerial(bytes)` -- self-describing,
  no profile/graph/format-version setup needed on the way back.
- CMakeLists.txt vendors OpenZL via `add_subdirectory(third_party/openzl)`
  with everything except `OPENZL_BUILD_CPP`/`OPENZL_BUILD_CUSTOM_PARSERS`
  turned off (no CLI, no generic tools, no tests, no parquet-tools/Arrow),
  and links `openzl` + `openzl_cpp` + `parquet_graph` + `shared_components` +
  `custom_parsers` (needed for `createCompressorFromSerialized`, used to load
  a trained compressor -- see [Training](#training)) -- all in-tree OpenZL
  static libs, no Arrow, no `ExternalProject_Add`, no CLI arg-parser.
- Training (`src/openzl_train_bridge.cpp`) needs OpenZL's `tools/training/`
  subsystem, which normally only builds when `OPENZL_BUILD_TOOLS` or
  `OPENZL_BUILD_CLI` is on -- both plain (non-`CACHE`) `set()` calls inside
  OpenZL's own `tools/CMakeLists.txt`, so they can't be overridden from
  outside once that file runs, and turning either on would also pull in
  arg-parsing tools, SDDL tools, and (worse) the ml_selector's xgboost
  dependency. Instead of fighting that, our `CMakeLists.txt` compiles the
  handful of source directories training actually needs
  (`tools/training/**/*.cpp`, plus its small `tools/io`/`tools/logger` deps)
  itself, as a separate `openzl_training` static library, bypassing OpenZL's
  own `tools/` gating entirely.

Two build gotchas worth knowing if you touch this again:
- DuckDB's own top-level `CMakeLists.txt` pins `CMAKE_CXX_STANDARD` to `11`
  as a CACHE variable, which is set *before* this extension's own
  (non-`FORCE`) attempt to set it to `17` -- a plain cache `set()` never
  overwrites an existing entry, so ours was silently ignored. OpenZL's C++
  headers require C++17 (`poly::string_view`/`poly::optional` silently
  degrade to bogus fallback types under C++11 with no compile error until
  you try to call something), but only `src/openzl_bridge.cpp` and
  `src/openzl_train_bridge.cpp` (plus the `openzl_training` library's own
  sources) touch them. Forcing C++17 on the *whole extension target* (via
  `CXX_STANDARD`) builds fine but fails to **link**:
  `duckdb/catalog/catalog_entry/copy_function_catalog_entry.hpp`
  declares `static constexpr const char *Name`, which is implicitly `inline`
  under C++17 but not C++11 -- compiling `openzl_extension.cpp` (which needs
  that header for the `COPY ... FORMAT OPENZL` support below) at a different
  standard than the rest of DuckDB disagrees on that symbol's linkage,
  producing a "multiple definition" error at final link time. Fixed by
  scoping the flag to only the files that need it:
  `set_source_files_properties(src/openzl_bridge.cpp src/openzl_train_bridge.cpp PROPERTIES COMPILE_OPTIONS "-std=c++17")`
  (and equivalently for `openzl_training`'s own globbed sources).
- DuckDB's build adds its own (older) vendored `zstd/include` to the
  directory-scoped include path, inherited by everything added via
  `add_subdirectory` afterward -- including OpenZL's. Left alone, OpenZL's C
  sources resolved `#include "zstd.h"` to DuckDB's copy instead of its own,
  missing symbols DuckDB's older/partial vendored copy doesn't declare
  (`ZSTD_reset_session_and_parameters`, etc). Fixed with
  `include_directories(BEFORE third_party/openzl/deps/zstd/lib)` before
  `add_subdirectory(third_party/openzl ...)`.

## How the ergonomics functions work

- `read_openzl(path)` is a DuckDB table macro
  (`DefaultTableFunctionGenerator::CreateTableMacroInfo`) whose body is
  literally `SELECT * FROM read_parquet('openzl://' || path)`.
  `openzl://` is a virtual filesystem this extension registers
  (`src/openzl_file_system.{hpp,cpp}`, `OpenzlFileSystem` /
  `OpenzlFileHandle`) via `FileSystem::RegisterSubSystem` on the database's
  top-level filesystem at load time -- the same mechanism extensions like
  `httpfs` use to handle `s3://`/`https://`. Opening `openzl://data.zl`
  strips the scheme, decompresses `data.zl` into an in-memory buffer
  (`openzl_bridge::DecompressToBuffer`), and serves all subsequent
  reads/seeks directly against that buffer (`OpenzlFileHandle::data`) --
  DuckDB's own parquet reader has no idea it isn't reading a real file.
  No intermediate `.parquet` file is ever written: an earlier revision did
  exactly that (decompress to a sibling file, then `read_parquet` it back)
  and paid for a real disk round-trip on every read; see git history if
  that's of interest. DuckDB opens one file handle per scan thread, so
  the decompressed buffer is shared between all concurrently-open handles
  on the same archive (a `weak_ptr` cache keyed by path + size + mtime in
  `OpenzlFileSystem::OpenFile`): the first handle decompresses, the rest
  wait and reuse it, and it's freed when the last handle closes. There's no
  cross-query cache, so each query still pays one decompression. An earlier
  revision gave every handle a private copy, which multiplied peak RAM by
  the thread count -- 3.2 / 9.8 / 35.6GB at 1 / 4 / 16 threads for a ~1GB
  archive, and an OOM-killed machine on a 7.4GB one. Now it's flat (2.2GB at
  every thread count for that same ~1GB archive). Peak RAM is still roughly
  2x the decompressed size (compressed bytes + decompressed bytes are both
  resident during decompression), so a multi-GB archive needs multi-GB RAM.
- `COPY ... (FORMAT OPENZL)` is a real `CopyFunction`, but it doesn't
  reimplement a parquet writer: its bind looks up the catalog's own
  registered `"parquet"` `CopyFunctionCatalogEntry`
  (`Catalog::GetEntry<CopyFunctionCatalogEntry>`), copies out its
  `CopyFunction` struct (forcing `compression=uncompressed`,
  `dictionary_size_limit=0` in the `CopyInfo` passed to *its* bind), and then
  forwards every `copy_to_initialize_global/local/sink/combine` call straight
  through to parquet's own function pointers, writing into a staging target
  next to the real destination. Only `copy_to_finalize` differs: after
  letting parquet's own finalize close out the staging target, it
  OpenZL-compresses it into the real destination and cleans it up.
  `execution_mode` is left null, which defaults to `REGULAR_COPY_TO_FILE` --
  the same single-threaded bind/sink/combine/finalize sequence every simple
  copy function supports, regardless of what other parallel/batch modes
  parquet's own copy function also implements.
- The staging target is a path under the
  `"openzl-buffer://"` scheme (or, with `IN_MEMORY false`, a real file
  `<path>.openzl_staging.parquet`) -- a second virtual filesystem this
  extension registers (`OpenzlBufferFileSystem` / `OpenzlBufferFileHandle`,
  same file as `OpenzlFileSystem` above), this one writable. Parquet's
  `ParquetWriter` gets its `FileSystem` via `FileSystem::GetFileSystem(context)`
  -- the database's own dispatching filesystem, the exact same one that
  resolves `s3://`/`openzl://`/every other registered scheme -- so pointing
  it at an `openzl-buffer://` path makes it write into an in-memory
  `std::string` instead of a real file with zero changes to parquet's own
  code; it has no idea the difference exists. Buffers live in a
  process-wide registry keyed by path (`OpenzlBufferFileSystem::Buffers()`)
  until `copy_to_finalize` reclaims them with `TakeBuffer()`, since
  `copy_to_finalize` only has the path string parquet's `CopyFunction`
  struct was given, not a handle to the buffer object itself;
  `GenerateUniquePath()` keys each COPY's buffer uniquely so concurrent
  copies (even across connections) can't collide. The reclaimed bytes go
  straight to `openzl_bridge::CompressParquetBytes()` (bytes in, no file
  read) instead of `CompressParquet()` (path in) -- otherwise identical.
- The real destination passed to `copy_to_initialize_global` is whatever
  DuckDB's planner decided it should be for this run -- which may itself be a
  `tmp_`-prefixed sibling that DuckDB renames into place after we return
  successfully, when the true target file already exists (`use_tmp_file`).
  Reading that argument at `copy_to_initialize_global` time rather than
  capturing the user's literal path at bind time makes overwriting an
  existing `.zl` archive behave correctly too.

## Known limitations

- **Windows (MinGW): built without AVX2.** GCC on 64-bit Windows doesn't align the stack to 32 bytes for AVX values
  (GCC bug 54412) yet emits aligned 32-byte moves to them, and DuckDB builds Windows GCC targets with
  `-march=haswell`, so OpenZL's AVX2 kernels segfaulted there (at every level but 9, in training, and on DOUBLE
  columns). The MinGW build compiles the extension and OpenZL with `-mno-avx2`, so it compresses with OpenZL's
  non-AVX2 kernels and may be somewhat slower than other platforms; it has the same defaults and features as them,
  and its archives are the same. (Earlier releases worked around the crash with a level-9 default, the serial graph
  for FLOAT/DOUBLE columns and no training on Windows.)
- **OpenZL parquet graph overrun (patched).** A one-element heap overrun when a parquet segment holds only data pages
  (meta/openzl#1447) is fixed by `patches/openzl-parquet-graph-tags-bound.patch`, applied like the patch below.
- **Compression size ceiling (root-caused, patched, guard still conservative).**
  Unpatched OpenZL segfaulted on canonical parquet inputs past roughly 2GB.
  The cause is *not* a 32-bit size limit (an early guess): a gdb backtrace
  showed a NULL dereference in the parquet lexer. `ZL_ParquetLexer_maxNumTokens()`
  assumed one token per input **byte**, and the segmenter multiplies that by
  `sizeof(ZL_ParquetToken)` (40 bytes) to size one upfront scratch allocation
  -- 40x the input, i.e. ~104GB for a 2.6GB file -- whose failure went
  unchecked. Real parquet emits two tokens per data page, not per byte.
  `patches/openzl-parquet-token-bound.patch` (applied to the vendored OpenZL
  by `CMakeLists.txt` at configure time, since we can't push to upstream and
  a submodule-local commit wouldn't be fetchable) bounds tokens by a
  realistic minimum page size and adds the missing NULL check. With it, a
  2.59GB input that used to crash compresses and round-trips correctly.
  `git status` shows the submodule as modified once the patch is applied;
  that's expected. What remains is a *memory* limit, not a format one:
  compression peaks at roughly 4x its input in RAM (7.46GB in -> 30.7GB
  peak; upstream documents up to ~10x). Separately, **OpenZL documents
  payloads over 500MB as undefined behavior and says to chunk them first**
  ([library limitations](https://openzl.org/getting-started/library-limitations/)).
  Inputs up to 7.46GB round-tripped correctly in our tests, but that is
  outside the supported range. So `openzl_max_compress_bytes` defaults to
  500MB (raising it is opt-in), and chunking (next section) keeps every
  compress call inside it for tables of any size.

## COPY options

`COPY ... (FORMAT OPENZL)` takes the options in this README (`COMPRESSION_LEVEL`, `CHUNK_SIZE_BYTES`, `COMPRESS_THREADS`,
`TRAINED_COMPRESSOR`, `IN_MEMORY`, `CONTAINER_VERSION`, `COLUMN_FRAME_BYTES`, `DICTIONARY_SIZE_LIMIT`,
`STRING_DICTIONARY_SIZE_LIMIT`, `FORMAT_VERSION`, `PROFILE`, `PERMISSIVE`, `PARQUET_CHUNK_SIZE_BYTES`, `FALLBACK_TO_GENERIC`), DuckDB's generic COPY options
(`PARTITION_BY`, `FILE_SIZE_BYTES`, `OVERWRITE`, ...) and these parquet writer options, passed through unchanged:
`ROW_GROUP_SIZE`, `ROW_GROUP_SIZE_BYTES`, `FIELD_IDS`, `KV_METADATA`, `TIMESTAMP_IS_ADJUSTED_TO_UTC`. Anything else is an
error with suggestions, as with `FORMAT PARQUET`. That includes `COMPRESSION` / `CODEC` (OpenZL replaces the codec), and
`WRITE_PAGE_INDEX`, `WRITE_BLOOM_FILTER` and `PARQUET_VERSION`, which an archive can't honour: it stages uncompressed V1
pages and drops page indexes and bloom filters. v0.2.0 and earlier silently ignored unknown options.

## Graph and format options

Three knobs shape which OpenZL graph compresses the parquet bytes and how the
frame is written. Each is a `SET` default plus a per-COPY option; the scalar
`openzl_compress` follows the settings, and `openzl_train` takes
`format_version` / `parquet_chunk_bytes` as named parameters.

| `SET` (default) | COPY option | Meaning |
|---|---|---|
| `openzl_format_version` (0 = newest, 27) | `FORMAT_VERSION` | Frame format version to write (8-27). Pin it so an older OpenZL can read the archive. Decompression needs no setting. |
| `openzl_profile` (`'parquet'`) | `PROFILE` | `parquet`: the parquet-aware graph (canonical parquet only). `serial`: generic byte compression, a baseline for what the parquet graph buys. A trained compressor is parquet-only. |
| `openzl_parquet_chunk_bytes` (-1 = auto) | `PARQUET_CHUNK_SIZE_BYTES` | Split the input into independently compressed chunks of about this size *inside* each frame. -1 (default) = auto: 20MB when the format version allows it (>= 21), else none. 0 = never. Other values need format version >= 21. |

```sql
COPY tbl TO 'a.zl' (FORMAT OPENZL, FORMAT_VERSION 21);           -- readable by older OpenZL builds
COPY tbl TO 'b.zl' (FORMAT OPENZL, PARQUET_CHUNK_SIZE_BYTES 0);  -- turn internal chunking off
COPY tbl TO 'c.zl' (FORMAT OPENZL, PROFILE 'serial');            -- no parquet awareness
```

Measured on Hacker News data (canonical parquet, single call):

| Input | Setting | Size | Peak RSS |
|---|---|---|---|
| 163MB | no internal chunking (default) | 48.74MB | 747MB |
| 163MB | `PARQUET_CHUNK_SIZE_BYTES 20000000` | 49.01MB (+0.6%) | 434MB |
| 163MB | `PROFILE 'serial'` | 53.35MB (+9.5%) | 388MB |
| 1.06GB | no internal chunking | 310.0MB | 4.45GB |
| 1.06GB | `PARQUET_CHUNK_SIZE_BYTES 20000000` | 312.97MB (+1.0%) | 2.20GB |

Internal chunking roughly halves compress memory for about 1% of ratio on that data. Upstream's own
`zli --profile parquet` uses 20MB chunks, and so does this extension by default. Across 7 promoted NYSE
tables (BBO, short volume, openbook, integrated feed, admin, fractional trade) 20MB chunking cut peak RSS by
12-27% (average about 19%), with size between -2.3% and +2.3% (average about -0.1%) and the same speed; a
5MB chunk saved about a point more memory but wasn't more consistent on size. It's
separate from `openzl_chunk_size_bytes` above, which splits a *table* into independent parquet files; this
splits one parquet file's data inside a single frame. A trained compressor carries the chunk size it was
trained with (pass `parquet_chunk_bytes` to `openzl_train`).

### Trained compressors that don't fit every chunk: `PERMISSIVE` and `FALLBACK_TO_GENERIC`

A trained compressor (especially one from the fuller ACE search, `no_ace_successors := false`) can contain stages with
strict data-dependent preconditions -- e.g. OpenZL's `bitunpack` requires its input to be *exactly* a bit-packed array.
OpenZL's default is **strict** mode: one stage rejecting one chunk aborts the whole compression. On real data this hit
163 of 21,483 mirror tables even though the same compressors had scored -13% and -3% on held-out samples; on a
30.7M-row table only 1 of 14 chunks tripped it, and strict mode discarded the gain on all 14.

| SET (default) | COPY option | Meaning |
|---|---|---|
| `openzl_permissive_compression` (NULL = auto) | `PERMISSIVE` | OpenZL's permissive mode: a stage that rejects its input falls back to generic compression for **that stream only**; every other stream keeps the trained graph. Output is byte-identical to strict mode wherever strict mode succeeds. **Default is auto: permissive whenever a trained compressor is used** (as in upstream's `zli`, which is permissive unless `--strict`), strict for the generic graph so a non-canonical parquet input is still reported instead of being silently compressed as opaque bytes. `true`/`false` force it. |
| -- | `FALLBACK_TO_GENERIC` | If the trained compressor still fails on a chunk (e.g. a corrupt compressor file), compress that chunk with the generic graph instead of failing the COPY. Chunks are independent frames, so mixing is valid. |

`SELECT openzl_fallback_chunks()` returns the process-wide count of chunks that fell back; read it before and after a COPY
to see how many of its chunks did. On the failing table above: generic 383.6MB, trained+strict *failed*,
trained+`PERMISSIVE` **332.1MB (-13.4%, 0 chunks fell back)**, trained+`FALLBACK_TO_GENERIC` only 335.3MB (1 of 14 chunks fell
back). With a trained compressor `PERMISSIVE` now happens automatically; keep `FALLBACK_TO_GENERIC` as the safety net.

What a format version supports depends on the codecs the graph picks for your data: a small table works down to
version 10, while the serial profile needs roughly 24+. Too old a version fails with an error that says so, not
with corrupt output.

## Typed columns from text: `openzl_promote`

A raw mirror often keeps every CSV column as VARCHAR (DuckDB's type sniffing
silently drops non-conforming rows under `ignore_errors=true`, so text is the
safe way to load). Numbers stored as text compress noticeably worse -- on a
13M-row market-data table, 193.3MB -> 166.1MB (-14%) once its numeric columns
were typed. `openzl_promote` gives you the typed version without altering the
source table and without risking data loss:

```sql
COPY (SELECT * FROM openzl_promote('tbl')) TO 'tbl.zl' (FORMAT OPENZL);
```

It scans the table once to decide, then streams it with the casts applied. A
VARCHAR column becomes `BIGINT` only if **every** non-null value is an exact
integer (`0`, or `-?[1-9]` and up to 17 more digits: no leading zeros, `+`
signs or spaces), else `DECIMAL(18,6)` if every non-null value is a plain
decimal that fits (only formatting can differ: `9.30` reads back as `9.3`,
`.5` as `0.5`). Everything else -- text, codes like `007`, all-NULL columns,
non-VARCHAR columns -- passes through unchanged.

| Parameter | Default | Meaning |
|---|---|---|
| `max_int_digits` | 18 | Longest integer promoted to `BIGINT` (1-18). |
| `decimal_int_digits` | 12 | Integer-part digits allowed in the decimal form. |
| `decimal_scale` | 6 | Fractional digits allowed; the type is `DECIMAL(decimal_int_digits + decimal_scale, decimal_scale)`, at most 18 total. |
| `promote_decimal` | `true` | `false` = only ever promote to `BIGINT`. |
| `fixed_width` | `false` | Also promote all-digit, same-length columns with leading zeros to `DECIMAL(L,0)` (see below); reverse with `openzl_restore`. |

### Zero-padded digit columns: `fixed_width := true` and `openzl_restore`

Some columns are digit strings of one fixed length that *start with zeros*, such as TAQ timestamps `HHMMSSnnnnnnnnn`
(`093000123456789` = 09:30:00.123456789). Under the strict rule above they can't be `BIGINT` (the leading zero would be lost),
so they stay text -- and as text OpenZL compresses them far worse than zstd (about 46-49% worse on a 5M-row BBO slice), because
it cannot use its numeric codecs on nearly-sorted timestamps.

```sql
COPY (SELECT * FROM openzl_promote('tbl', fixed_width := true)) TO 'tbl.zl' (FORMAT OPENZL);
SELECT * FROM openzl_restore('tbl.zl');   -- the DECIMAL(L,0) columns come back as the original zero-padded text
```

With `fixed_width := true`, a VARCHAR column whose non-null values are all digits of the *same length* L (2 <= L <= 18) but
which isn't already a lossless `BIGINT` becomes `DECIMAL(L,0)`. Parquet stores that as a plain 64-bit integer -- the same
stream as `BIGINT`, which is what compresses well -- and **the precision L is the width**, so the archive is self-describing
and no side metadata is needed. `openzl_restore(path)` reads an archive and turns every `DECIMAL(L,0)` column back into
`lpad(CAST(c AS VARCHAR), L, '0')`. Use it only on data written with `fixed_width`: a genuine `DECIMAL(L,0)` column would be
padded too. Columns with mixed lengths, non-digits or more than 18 digits stay text; NULLs pass through; exact integers still
become `BIGINT`. Off by default.

Measured on a 5M-row slice of a BBO table (23 columns; `Time` and `Participant_Timestamp` are 15-digit zero-padded strings):
OpenZL 64.3MB (text) -> **45.5MB** (`fixed_width`), against zstd-19 parquet 52.5MB: from 22.5% worse to **13.4% better**.
`DECIMAL(15,0)` compresses within 0.02% of `BIGINT`. Restoring is exact: 5,000,000 rows, 0 multiset mismatches, 0 row-order
mismatches, including the 753,784 rows that start with `0`. On a 100-table stratified sample of the NYSE mirror generic OpenZL
went from +1.9% to **-5.8%** versus zstd-19 parquet (23 tables changed, none got larger).

The table is read through a second connection (committed data only) and the
scan is single-threaded. Narrower integer widths (`TINYINT`, `INTEGER`, ...)
measured no smaller in OpenZL -- it narrows integers itself -- and would make
column types vary per table, so they are not offered.

## Large tables: automatic chunking

`COPY ... (FORMAT OPENZL)` bounds its memory by *chunk*, not table: once the
staged canonical parquet reaches `openzl_chunk_size_bytes` (default 32MB, well under the 500MB limit) it
compresses that chunk as its own OpenZL frame, drops the staging data, and
starts the next. The chunks live in **one** `.zl` file (a small container: a
magic, the frames, an index of offsets, a trailer). Peak compress RAM is
~4x the chunk size whatever the table size (measured: 90M rows / ~5GB of
canonical parquet -> 5 chunks, 5.7GB peak RSS end to end). A table that fits
in one chunk still produces a plain single-frame archive, byte-identical to
before, so existing archives and small outputs are unchanged.

Measured on a 48.3M-row Hacker News table (6.4GB parquet), `COPY ... FORMAT
OPENZL`, then a read-back aggregate: chunk size barely matters for time or
ratio -- ~385-395s and a 5.91-5.96GB archive whether chunks are 10MB or
2.7GB -- so small chunks are free. Peak RSS with `threads=1`,
`memory_limit=256MB`: ~0.66-0.70GB write (a floor set by DuckDB and the
parquet writer, reached at 42MB chunks) and ~0.32GB read, versus ~30GB to
compress the same table whole. With 4 threads and chunks of budget/6: peak
RSS 1.4 / 2.1 / 4.2 / 6.5 / 12.3GB writing at 1 / 2 / 4 / 8 / 16GB budgets.

Reading is transparent: `read_openzl('data.zl')` expands a chunked archive
into its chunks and DuckDB scans them like separate files, decompressing each
on demand (peak read RAM is ~2.3x the chunk size per concurrently scanned
chunk, i.e. it scales with `threads`, not table size).

```sql
SET openzl_chunk_size_bytes = 100000000;       -- default 32000000; 0 = never chunk
COPY big TO 'big.zl' (FORMAT OPENZL);            -- uses the setting
COPY big TO 'big.zl' (FORMAT OPENZL, CHUNK_SIZE_BYTES 250000000);  -- per-COPY override
SELECT openzl_chunk_count('big.zl');             -- 1 for a plain archive
SET openzl_max_compress_bytes = 2000000000;      -- one-shot compress guard (default 500000000, upstream's limit; higher is unsupported)
SET openzl_compression_level = 9;                -- default level (1-9, default 1) for any call that doesn't pass its own
COPY big TO 'big.zl' (FORMAT OPENZL, ROW_GROUP_SIZE 50000);  -- row groups of ~50000 rows
```

`openzl_compression_level` is used by `openzl_compress`, `COPY ... FORMAT OPENZL`
and `openzl_train` whenever the call doesn't give its own level (an explicit
`COMPRESSION_LEVEL` / `compression_level` always wins). The default is level 1 (after v0.1.0; v0.1.0 used 9):
levels 7-9 spend about 3x the CPU of level 1 -- in OpenZL's zstd backend and its per-frame numeric selector -- for
archives 1-2% smaller, and read at the same speed. `COMPRESSION_LEVEL 9` is the maximum-compression option. With 12
threads (`COMPRESS_THREADS 8`):

| Level | NBBO day: write | CPU | size | lineitem (6M rows): write | CPU | size |
|---|---|---|---|---|---|---|
| 1 (default) | **2.10s** | **19.2s** | 310.7MB | **0.82s** | **3.3s** | 195.4MB |
| 6 | 2.53s | 32.9s | 309.3MB | 0.97s | 7.2s | 197.7MB |
| 9 (maximum compression) | 3.72s | 61.6s | **306.6MB** | 1.50s | 12.2s | **191.2MB** |
| zstd parquet | 1.90s | 19.3s | 394.7MB | 0.44s | 4.0s | 205.3MB |

Levels 7 and 8 cost as much as 9. With the default 4 threads the NBBO day writes in 3.5s at level 1, 4.3s at level 9
and 4.4s as zstd parquet. Higher is not always smaller per column (level 1 makes `Bid_Price` alone 39% larger, other
columns make up for it), so it's worth measuring on your data. `ROW_GROUP_SIZE` and
`ROW_GROUP_SIZE_BYTES` size the parquet row groups, which sets how
far a chunk can overshoot `CHUNK_SIZE_BYTES` and how much the writer buffers.

Notes: chunk boundaries fall on parquet row-group boundaries, so a chunk can
overshoot the target by up to a row group; each chunk is compressed
independently (a trained compressor applies to every chunk, but there's no
cross-chunk redundancy, so ratios are marginally lower than one whole-table
frame); `openzl_compress()` / `openzl_decompress()` operate on a single
parquet file and don't chunk -- `openzl_decompress` on a chunked archive
errors and points to `read_openzl` instead.

## Reading like parquet: remote files, globs, metadata without decompression

`openzl://` reads and writes through DuckDB's own file system, so it wraps any path DuckDB can open -- with
`httpfs` loaded, `s3://`, `https://`, ... included -- and `read_openzl` takes what `read_parquet` takes:

```sql
SELECT * FROM read_openzl('s3://bucket/trades/*.zl');                         -- globs, remote
SELECT * FROM read_openzl(['a.zl', 'https://host/b.zl']);                      -- lists
SELECT * FROM read_openzl('lake/*/*.zl', hive_partitioning := true, filename := true);
COPY t TO 's3://bucket/t.zl' (FORMAT OPENZL);                                  -- remote writes
```

Pass-through options: `hive_partitioning`, `filename`, `union_by_name`, `file_row_number`, `hive_types_autocast`,
`binary_as_string`. For a chunked archive, `filename` names the chunk (`<archive>#chunk=N`, zero-padded to the width
of the last chunk's number -- `#chunk=00` .. `#chunk=39` for 40 chunks -- so DuckDB, which sorts the files it expands by
name, reads them in archive order). Reading one chunk of a remote archive fetches only the container's head, trailer
and index (three small range reads) plus that chunk's bytes.

**Remote reads** (after v0.1.0). What a remote read does differently:
- The archive's head and its last 1MiB (trailer, index and, usually, every chunk footer) come in one parallel request
  pair, once per query, not once per chunk. Chunks open in parallel.
- Probing a chunk's bundle header also fetches the next 7 chunks' headers in the background.
- The column frames one row-group read needs are fetched by a pool of up to 64 threads started on the first remote
  read. Each frame comes with the same column's next frames in that chunk (up to 8MiB), kept compressed until a read
  needs them. Frames that lie next to each other in the archive (at most 64KiB apart) come in one range -- a scan of
  every column fetches each chunk's frames in a few requests, not one per column -- and every range is fetched in
  parallel parts of at most 2MiB, so neither a wide read nor one column's 8MiB waits on a single connection.
- When a scan starts reading columns in one chunk, those columns' frames in the next two chunks no scan has started
  yet are fetched in the background (merged the same way; at most 32MiB waiting per archive), so they are there when
  a scan gets to them. Several scan threads read consecutive chunks at once, so the chunk right after the one starting
  is usually starting too. Reads that touch more than 8 columns skip this: they fetch a whole chunk at once anyway.

Measured against a local range server answering each request after 20ms (about an S3 first-byte latency), cold, 4
threads, the NBBO day (level 1, 310MB vs 395MB zstd parquet). The v0.2.0 and older columns were measured on a
single-process Python server, which itself became the bottleneck under the archive's many small requests (1.6s of
server CPU in a 1.3s full scan); the others on a multi-process one, which serves parquet as fast as before. The last
two columns cap each connection at 100MB/s, roughly what one S3 GET delivers:

| Query | zstd parquet | v0.2.0 | v0.2.1 | v0.2.2 | requests (v0.2.2 / parquet) | parquet, 100MB/s | v0.2.1, 100MB/s | v0.2.2, 100MB/s |
|---|---|---|---|---|---|---|---|---|
| `count(*)` | 0.07s | 0.12s | 0.06s | **0.06s** | 3 / 3 | 0.07s | 0.07s | **0.07s** |
| `WHERE Symbol = 'AAPL'` | 0.12s | 0.16s | 0.10s | **0.10s** | 20 / 7 | 0.12s | 0.11s | **0.11s** |
| `WHERE Symbol BETWEEN 'MA' AND 'MZ'` | 0.12s | 0.20s | 0.15s | 0.15s | 28 / 23 | 0.12s | 0.16s | 0.16s |
| `sum(Bid_Price)` | 0.29s | 0.56s | 0.28s | **0.26s** | 89 / 163 | 0.30s | 0.28s | **0.27s** |
| `GROUP BY Exchange` | 0.29s | 0.54s | 0.26s | **0.26s** | 86 / 163 | 0.29s | 0.27s | **0.27s** |
| `WHERE Time BETWEEN ...` (most chunks) | 0.35s | 0.62s | 0.35s | **0.34s** | 138 / 179 | 0.43s | 0.59s | 0.44s |
| all 30 columns hashed | 0.92s | 2.1s | 1.06s | 0.98s | 229 / 322 | 0.98s | 1.09s | 1.02s |

(v0.2.1 and v0.2.2: best of 3, the same archive written by the current writer; v0.2.2: two rounds, which agreed within
0.01s except the full scan, 0.975-0.982s. These read through `read_parquet`; see the native scan of remote archives
below for what changed after v0.2.2.) The archive fetches 20% fewer bytes than parquet (314MB vs 392MB for the
full scan) and now fewer requests for every scan; lookups take a few more, smaller ones. A full scan now fetches each
chunk's frames in a few ranges instead of one request per column (1246 requests before), and a one-column scan no
longer waits on one connection for 8MiB: the `WHERE Time` scan at 100MB/s per connection went from 0.59s to 0.44s
(parquet 0.43s). The full scan still takes about 1.05-1.07x parquet's time; most of that is CPU, not waiting: with no
added latency it took 0.88s vs 0.82s (read locally: 0.81s vs 0.79s).

**Native scan of remote archives** (after v0.2.2). The native scan (see faster numeric column reads) now reads remote
archives too, and plans its reads from the archive's layout instead of reacting to each read:

- Chunks are described from the footers that come with the archive's index (the head + tail request pair above). A
  chunk's bundle header, one request, is fetched only if the query's filters leave one of its row groups to read: a
  lookup fetches the headers of the chunks it reads, not of every chunk.
- When a scan thread claims a run of row groups, the frames of the next runs are fetched in the background -- per chunk
  merged into ranges and fetched in parallel parts, as above -- up to 64MiB ahead (two runs per thread, if more; at
  most 256MiB), and decompressed on the fetch pool: a scan thread usually finds its frames decompressed. Frames of row
  groups the filters rule out aren't fetched. Frames fetched ahead that a query doesn't use (a `LIMIT`) are dropped when
  it ends.
- count / min / max from statistics works on remote archives: the footers are all it needs, so the whole query is the
  index's requests.

Same server and archive (20ms per request, 4 threads, best of 3); `read_parquet` is the same build with
`SET openzl_native_scan = false`:

| Query | zstd parquet | `read_parquet` | native | requests (native / `read_parquet`) | zstd parquet, 100MB/s | `read_parquet`, 100MB/s | native, 100MB/s |
|---|---|---|---|---|---|---|---|
| `count(*)` | 0.07s | 0.06s | **0.06s** | 3 / 3 | 0.08s | 0.06s | **0.07s** |
| `WHERE Symbol = 'AAPL'` | 0.12s | 0.10s | **0.10s** | 16 / 16 | 0.12s | 0.11s | **0.11s** |
| `WHERE Symbol BETWEEN 'MA' AND 'MZ'` | 0.12s | 0.15s | **0.11s** | 22 / 28 | 0.12s | 0.15s | **0.11s** |
| `sum(Bid_Price)` | 0.29s | 0.26s | **0.17s** | 84 / 100 | 0.30s | 0.27s | **0.18s** |
| `GROUP BY Exchange` | 0.29s | 0.26s | **0.16s** | 83 / 85 | 0.29s | 0.27s | **0.18s** |
| `WHERE Time BETWEEN ...` (most chunks) | 0.35s | 0.34s | **0.30s** | 171 / 138 | 0.44s | 0.44s | **0.34s** |
| all 30 columns hashed | **0.89s** | 0.99s | 1.17s (see below) | 240 / 212 | **0.91s** | 1.01s | 1.22s |
| `min(Bid_Price), max(Symbol), count(Offer_Size)` | 0.32s | 0.27s | **0.06s** | 3 / 133 | 0.35s | 0.29s | **0.07s** |

Hashing all 30 columns was the native scan's slower case remotely. After v0.2.5 most of that gap is gone. A column
whose row group was all NULL (statistics say so, so nothing is read there) dropped its frame, which also covers the next
row groups, and the next row group fetched the frame again: a round trip each time, 37 of them in this scan. Now the
frame is kept across the gap. Also, a scan thread waiting for its own frames no longer takes on another scan's queued
range reads, and the first units of a scan, claimed before any read-ahead, fetch all their row groups' frames at once.
On the official v2.0.1 CLI (the table above used a development build, slower on this query), all 30 columns at 20ms
per request and 4 threads now take 0.72s natively (0.79s before; 203 requests, 240 before), against 0.71s for
`read_parquet` and about 0.70s for zstd parquet. Scans of up to about five string columns are faster natively (five:
0.36s vs 0.39s, 8 threads).
The native scan's results were checked against `read_parquet` over HTTP with the differential test (about 2,100 queries
over synthetic and NBBO archives and every container layout, about 1,100 of them on the native scan, 1 and 8 threads:
no difference), under AddressSanitizer too, and on an archive rewritten between two queries of one session.

**Container version 2** (`CONTAINER_VERSION 2`; `CONTAINER_VERSION 1` writes the earliest layout) keeps each chunk's
parquet footer uncompressed in the archive and hands its size to DuckDB's parquet reader.
DuckDB then plans from the metadata -- schema, row counts, row-group statistics -- without decompressing anything, and
decompresses a chunk only when it reads that chunk's data pages. `openzl://` writes (DuckLake's data files) are
single-chunk containers too. Measured on a 19.6M-row NBBO day (30 columns, 310MB archive, 4 threads):

| Query | zstd parquet | version 1, 256MB chunks | version 2, 32MB chunks |
|---|---|---|---|
| `count(*)` | 0.04s | 1.31s | **0.08s** (0 chunks decompressed) |
| `WHERE Symbol = 'AAPL'` (file sorted by symbol) | 0.04s | 1.33s | **0.10s** (2 of 78 chunks) |
| `WHERE Time > '195500'` (every chunk qualifies) | 0.19s | 1.34s | 1.35s |
| all 30 columns hashed | 1.1s | 3.4s | 2.7s |

Smaller chunks are what let row-group statistics skip work and let scan threads decompress different chunks in parallel,
so `openzl_chunk_size_bytes` now defaults to 32MB (was 256MB): +0.75% size on that table. `SELECT
openzl_decompressed_chunks()` returns the process-wide count of chunk decompressions, to see what a query really touched.

**Container version 3: per-column reads** (the default since v0.1.0; `openzl_container_version` /
`CONTAINER_VERSION 2` writes one frame per chunk instead, about 1% smaller). Each
chunk is split into one single-column parquet file per column -- that column's chunks from every row group, byte for byte,
behind a generated one-column footer -- and each is compressed separately, so a query decompresses only the columns it
reads. The original parquet bytes are served (and `openzl_decompress` reassembles them) exactly. Same NBBO day with
typed columns (`openzl_promote(..., fixed_width := true)`), 32MB chunks, 4 threads, best of 3:

| Query | version 2 | version 3 |
|---|---|---|
| `count(*)` | 0.008s | 0.008s |
| `WHERE Symbol = 'AAPL'` | 0.083s | **0.030s** |
| `sum(Bid_Price)` | 1.04s | **0.071s** |
| `WHERE Time > '195500'` (every chunk qualifies) | 1.03s | **0.19s** |
| 3 columns, `GROUP BY Symbol` | 1.07s | **0.19s** |
| all 30 columns hashed | 2.59s | 2.54s |
| size | 308.5MB | 312.2MB (+1.2%) |
| write | 13.1s | 7.5s |

The columns of a chunk compress in parallel (`openzl_compress_threads` at a time), which is why version 3 writes faster;
a single-chunk write (an `openzl://` file, a DuckLake data file, `CHUNK_SIZE_BYTES 0`) of 2M NBBO rows took 2.2s instead
of 4.6s. Nested columns split per top-level column: a struct, list or map keeps all its leaves in one frame, so reading
`s.x` decompresses the struct `s` and nothing else. On a 54MB table of per-symbol lists and structs (+1.35% size):
`count(DISTINCT Symbol)` 0.23s -> 0.04s, `sum(info.n)` (one struct field) 0.23s -> 0.13s, `sum(list_sum(bids))` 0.63s ->
0.28s. (DuckDB registers no prefetch range for some nested readers, so a nested column chunk under 1MB can also pull in
its neighbour's frame through DuckDB's 1MB read-ahead.) Chunks written with `TRAINED_COMPRESSOR` are stored as one
frame, as in version 2.
Version 3 archives need v0.1.0 or later to read. `openzl_decompressed_chunks()` counts one per column frame.

**Column frames per run of row groups** (after v0.1.0; `openzl_column_frame_bytes` / `COLUMN_FRAME_BYTES`, default 1MiB).
A column's frame covers consecutive row groups only while it stays within about 1MiB, so when row-group statistics rule out
most of a chunk, a query decompresses only the frames of the row groups it reads -- the same skipping parquet does. Small
columns and small row groups still compress in large frames (the size is counted per column), and `0` gives one frame per
column per chunk as in v0.1.0. Same typed NBBO day (sorted by symbol, 160 row groups of 122880 rows), 4 threads, best
of 3:

| Query | one frame per column per chunk | 1MiB frames (default) | zstd parquet |
|---|---|---|---|
| `WHERE Symbol = 'AAPL'` | 0.015s | **0.012s** | 0.006s |
| `WHERE Symbol BETWEEN 'MA' AND 'MZ'` (6% of rows) | 0.020s | **0.018s** | 0.007s |
| `WHERE Time BETWEEN ...` (no row group skipped) | 0.231s | **0.156s** | 0.150s |
| `sum(Bid_Price)` | 0.058s | **0.046s** | 0.021s |
| all 30 columns hashed | 2.66s | 2.53s | 0.78s |
| size | 312.3MB | **307.6MB** (-1.5%) | 394.7MB |
| write | 8.6s | 8.0s | 3.8s |

Smaller frames also spread a single column over more scan threads, which is most of the gain on the unfiltered queries.
(These numbers predate the read-path changes below; see there for current ones.)
With 2048-row row groups (2M rows), the size-based runs keep the archive as small as whole-chunk frames (36.7MB vs
37.3MB) at the same write speed, where one frame per row group would be 27% larger and 17x slower to write. The archive
layout is unchanged, so v0.1.0 reads these archives.

**Dictionary pages for low-cardinality columns** (after v0.1.0; `openzl_dictionary_size_limit` /
`DICTIONARY_SIZE_LIMIT`, default automatic). Full scans used to be slow not because of OpenZL -- a warm cache didn't
help -- but because DuckDB decodes plain-encoded strings about 6x slower than dictionary-encoded ones, and keeps the
latter as dictionary vectors that `GROUP BY`, filters and `hash()` process once per distinct value. OpenZL's parquet graph
only takes plain pages, so with container version 3 each column now chooses: the staged parquet gets a small dictionary
limit (one entry per 30 rows of a row group: 4096 at the default 122880 rows; one per 120 until v0.2.7), so code-like columns (exchanges,
conditions, symbols within a row group) take dictionary pages and compress with OpenZL's serial graph, while
high-cardinality columns such as prices exceed the limit, stay plain and keep the parquet graph -- which compresses plain
numbers about 2x better than dictionary indices, the reason for not simply turning dictionaries on. Same typed NBBO day,
4 threads, best of 3:

| Query | v0.1.0 | dictionary columns (default) | zstd parquet |
|---|---|---|---|
| all 30 columns hashed | 2.55s | **1.05s** | 0.95s |
| `GROUP BY Exchange` | 0.159s | **0.030s** | 0.032s |
| `WHERE Symbol BETWEEN 'MA' AND 'MZ'` | 0.017s | **0.006s** | 0.008s |
| `WHERE Symbol = 'AAPL'` | 0.011s | **0.007s** | 0.006s |
| `WHERE Time BETWEEN ...` | 0.142s | **0.121s** | 0.152s |
| `sum(Bid_Price)` | 0.045s | 0.046s | 0.020s |
| size | 308.0MB | **304.0MB** | 394.7MB |

A synthetic 6M-row TPC-H-style `lineitem` (random keys, prices and comments; low-cardinality flags, modes and discounts):
full scan 0.46s -> 0.23s (zstd parquet 0.23s), 170.4MB -> 163.3MB, written faster (1.89s -> 1.48s). With small row groups
the limit shrinks with them (17 entries for 2048-row groups at the old one-per-120 limit; 68 now): full scan 0.42s -> 0.23s, but +4% size there, from a
dictionary page per tiny row group. `DICTIONARY_SIZE_LIMIT 0` (or the setting) writes plain pages only, as v0.1.0 did;
an explicit number is the parquet writer's entry limit. Automatic mode stays plain for container versions 1 and 2, with a
trained compressor, and when `FORMAT_VERSION` is pinned below 24 (the serial graph needs 24+). The archive layout is
unchanged, so v0.1.0 reads these archives. `openzl://` writes of dictionary-encoded parquet now compress per column the
same way (dictionary columns with the serial graph) instead of falling back to one generic frame.

**A higher automatic limit for numeric columns** (after v0.2.7: one entry per 30 rows of a row group, 4096 at the default
122880; was one per 120, 1024). Numeric columns just above 1024 distinct values per row group stayed plain, and summing
or filtering them was the largest remaining gap to zstd parquet. On a 201M-row slice of NYSE short-sale data (TAQ SHO;
`Size` and `Short Size` run to ~1460 distinct values per row group, `Price` ~11700), 12 cores, best of 3:

| Query | threads | 1024 (v0.2.7) | 4096 (default) | 8192 | zstd-19 parquet |
|---|---|---|---|---|---|
| `sum("Short Size")` | 24 | 0.145s | **0.096s** | 0.097s | 0.094s |
| `sum("Size") WHERE "Short Size" > 500` | 24 | 0.341s | **0.148s** | 0.147s | 0.148s |
| `GROUP BY "Short Type"` | 24 | 0.200s | **0.140s** | 0.142s | 0.144s |
| `WHERE "Time" BETWEEN ...` | 24 | 0.522s | **0.392s** | 0.390s | 0.271s |
| all 9 columns hashed | 24 | 0.929s | **0.716s** | 0.702s | 0.555s |
| `sum("Short Size")` | 4 | 0.325s | **0.159s** | 0.168s | 0.200s |
| `sum("Size") WHERE "Short Size" > 500` | 4 | 0.459s | **0.185s** | 0.186s | 0.405s |
| all 9 columns hashed | 4 | 0.953s | **0.890s** | 0.874s | 1.538s |
| size | | 997.5MB | **1031.3MB** (+3.4%) | 1045.8MB | 1189.3MB |

Prices stay plain at 4096. On a 3M-row NBBO sample the new limit added 0.5%. String columns keep their own automatic
limit; an explicit `DICTIONARY_SIZE_LIMIT` still sets one limit for every column, strings included.

**Their own dictionary limit for string columns** (after v0.2.0; `openzl_string_dictionary_size_limit` /
`STRING_DICTIONARY_SIZE_LIMIT`, default automatic). Strings gain from dictionaries well past 1024 entries -- the NYSE
reference and TAQ tables have many VARCHAR columns with a few thousand distinct values per row group -- while the same
limit on numeric columns makes them up to 60% larger. DuckDB's parquet writer takes one limit for every column, so in
automatic mode a table with both string (VARCHAR, BLOB) and other columns stages each chunk in two parquet writers and
merges them back into one file in the table's column order: strings at a fifth of the row group's rows (24576 at the
default 122880, DuckDB's own default), the rest at the usual one per 120 rows. A table of only strings takes the string
limit in one writer. 125 NYSE tables loaded since 2026-10-01 (524M rows, 4 threads, best of 3):

| | zstd parquet | v0.2.0 (one limit, 1024) | one limit, 100000 | per type | per type, small chunks choose (default) |
|---|---|---|---|---|---|
| size | 6.468GB | 6.255GB (0.967x) | 6.255GB (0.967x) | 5.895GB (0.912x) | **5.890GB (0.911x)** |
| 87 tables under 1MB | 8.43MB | 8.29MB | | 11.78MB | **8.03MB** |
| full scans (sum of all tables) | 9.88s | 15.81s | 7.55s | 7.83s | 8.02s |
| writes | 109s | 91s | 133s | 108s | 124s (one table 9s in a rerun, 20s here) |
| smaller than parquet (38 tables of 1MB+) | | 28 | 19 | 34 | **35** |
| smaller than parquet (87 tables under 1MB) | | 24 | | 14 | **25** |

The writer has no size check, so a row group with fewer distinct values than the limit gets a dictionary even when every
value is unique. In a full row group the proportional limit allows that only for columns with at most a fifth distinct
values, but a shorter one -- a small table, or a chunk that is a table's tail -- can give mostly unique strings a
dictionary that only makes them larger. So a chunk with fewer rows than one row group also stages its string columns at
the other columns' limit, and each string column keeps whichever encoding compresses smaller (the archive's row groups
are the same either way; tables of full row groups pay nothing). Strings that hold numbers can do better plain (one 22M-row table of 16 numeric VARCHAR columns: 196.5MB plain,
251.9MB with string dictionaries, zstd parquet 266.2MB): use `STRING_DICTIONARY_SIZE_LIMIT 0` (the same limit as other
columns) or cast them. An explicit `DICTIONARY_SIZE_LIMIT`, `FIELD_IDS` (numbered per writer) or `ROW_GROUP_SIZE_BYTES`
(which could cut the two writers' row groups at different rows) keeps one writer and one limit for every column.

**Faster numeric column reads** (after v0.1.0). Reading one plain numeric column (`sum(Bid_Price)`) used to take twice
as long as from zstd parquet. A warm cache showed it was all decompression: with frames already decompressed the archive
read it in 0.016s, faster than parquet. Two changes:

- *One decompression context per thread.* A fresh OpenZL context per frame re-allocated and page-faulted its stream
  buffers every time, which cost as much kernel time as decompression itself. Frames up to 4MiB now reuse one context per
  thread (larger ones, whole v1/v2 chunks, still take a fresh context, so no thread keeps a big chunk's buffers).
- *Frames capped at the frame size instead of closed once they reach it.* A run of row groups now takes row groups while
  the column's bytes stay within `COLUMN_FRAME_BYTES` (and always at least one). A numeric column's ~1MB row groups used
  to pair up into ~2MB frames; frames that fit in L2 decompress much faster. It costs about 1% in size.

Same typed NBBO day, best of 6:

| Query | before, 1 thread | after, 1 thread | zstd parquet, 1 thread | before, 4 threads | after, 4 threads | zstd parquet, 4 threads |
|---|---|---|---|---|---|---|
| `sum(Bid_Price)` | 0.108s | **0.047s** | 0.060s | 0.045-0.050s | **0.034s** | 0.020s |

With 4 threads the whole suite stays level or improves: all 30 columns hashed 0.802s -> 0.787s (zstd parquet 0.783s),
`WHERE Time BETWEEN ...` 0.108s -> 0.105s (0.139s); size 303.5MB -> 306.6MB (zstd parquet 394.7MB), write time unchanged
(8.4s at the time; see faster writes below). What remains on 4 threads is memory bandwidth: OpenZL's parquet graph takes
plain pages only, so the column is 157MB of plain 8-byte values where zstd parquet's dictionary-encoded column is 16.7MB,
and those 157MB pass through memory several times on the way to DuckDB (OpenZL's decoders, the copy into DuckDB's read
buffer, the parquet reader's own copy). DuckDB's decoding of plain values is not the bottleneck: with the frames already
decompressed (a warm `openzl_cache_bytes`) the scan takes 0.014s on the two numeric columns, as fast as uncompressed
parquet. With one thread that costs about 20%; from 4 threads on, decompression stops scaling. Decompressing straight
into an uninitialized buffer (no zero-fill first, after v0.2.0) took 5-10% off reads with 4-8 threads. Smaller row
groups don't help (slower and 23% larger). Compression level made no difference to read speed (levels 1,
5 and 9 all about 0.035s). Where speed matters more than size, a higher `DICTIONARY_SIZE_LIMIT` gives
numeric columns dictionary pages too: `Bid_Price` alone (archived as a one-column table) then sums in 0.016s with 4
threads instead of 0.026s, level with zstd parquet's 0.015s, but takes 19.5MB instead of 10.4MB (zstd parquet: 16.6MB).
(With `SET threads = 1` the plain archive sums fastest of the three by the clock, 0.040s vs 0.045s and 0.057s, but
only because its decompression runs on DuckDB's read-ahead I/O threads, which that setting doesn't limit: see the
note under "Where it stands now".) Pick
the limit above the column's distinct values per row group (4096 for the NBBO prices, which have about 1900 and up to
2277 per 122880 rows, so 2048 would leave some row groups plain): on the whole day `sum(Bid_Price)` then takes 0.021s
instead of 0.028s with 4 threads (zstd parquet 0.019s), and the archive grows 14%, 310.7MB to 353.2MB. A very high one (say 1000000) also dictionary-encodes unique columns such as sequence numbers, which only makes
them larger (34.3MB to 169.5MB for `Bid_Price` and `Sequence_Number` together).

**Cross-query cache.** `SET openzl_cache_bytes = 4000000000` keeps the most recently used decompressed chunks across queries
(process-wide, default 0 = off), so repeated queries over the same archives skip decompression.

**Native scan of numeric and string columns** (after v0.2.1; `openzl_native_scan`, default on). Scans of
container-version-3 archives (local, and after v0.2.2 remote: see Remote reads) no longer go through `read_parquet` when every column they read is one the native scan
takes: an optimizer rule swaps in a scan that decodes the decompressed column frames straight into DuckDB vectors. It
reads INTEGER, BIGINT, UINTEGER, UBIGINT, FLOAT, DOUBLE, DATE, TIMESTAMP / TIMESTAMPTZ (microseconds), DECIMAL up to 18
digits, VARCHAR and BLOB, PLAIN or dictionary-encoded, with or without NULLs; `EXPLAIN` shows `OPENZL_NATIVE_SCAN`.
Anything else (a nested column in the projection or a filter, DECIMAL above 18 digits, SMALLINT / TINYINT, JSON / ENUM
strings, `filename`, `union_by_name`, Hive partitions, `binary_as_string`, any other `read_parquet` option set away from
its default, ...) stays on `read_parquet` exactly as before, and so does everything with
`SET openzl_native_scan = false`. What it does that
the parquet path over an archive doesn't:

- *No parquet decoding in between.* Plain pages are one copy from the decompressed frame into the vector; dictionary pages
  are unpacked eight indexes at a time. Strings aren't copied at all: the vectors point into the decompressed frame,
  which they keep alive. After v0.2.4 each column chunk is decoded one vector (2,048 rows) at a time, as each vector is
  output, instead of a whole row group up front: what a scan thread decodes stays in its cache, and a vector a filter
  rules out entirely isn't decoded for the other columns.
- *Dictionary vectors.* A column chunk whose pages are all dictionary-encoded comes out as DuckDB dictionary vectors
  over the chunk's dictionary (as the parquet reader does), so grouping, hashing and joins work per dictionary entry; a
  filter on such a column runs once per dictionary entry instead of once per row. A column chunk that is NULL throughout
  (by its statistics) isn't decompressed at all.
- *Decompression mostly on DuckDB's threads* (local archives; a remote archive's frames are decompressed on the fetch
  pool as they arrive), one frame per column at a time, into reused buffers, so it doesn't page-fault in a fresh buffer
  per frame. After v0.2.3, when DuckDB's threads leave physical cores idle (`SET threads` below half the hardware
  threads) and the scan reads more than one column, up to half the idle cores decompress the frames of the next row
  groups ahead; after v0.2.5 a one-column scan does too, but only with `SET threads` at most a quarter of the physical
  cores (with more threads the workers cost it more than they gain). With all the cores DuckDB's, `SET threads` is the
  CPU the scan takes. (The parquet path always decompresses on its read-ahead threads as well.)
- *Filters in the scan, and row groups skipped on statistics.* Pushed-down filters (also the dynamic ones from joins and
  top-N) run on the decoded values with DuckDB's own filter code, so results are exactly those of `read_parquet`; a row
  group whose min / max / null count rule a filter out isn't decompressed at all (not on FLOAT / DOUBLE, whose NaNs the
  statistics leave out, nor on unsigned columns; string statistics are used under the parquet reader's rules for
  truncated and exact values). VARCHAR values are checked for valid UTF-8, each dictionary entry once, and invalid ones
  fail the query with the parquet reader's error.

Output keeps the archive's row order, and `openzl_cache_bytes` caches its decompressed frames too. A differential test
(random projections, filters, joins and top-N queries over synthetic archives with every supported type, NULLs, NaN and
infinities, and over the NBBO archives of each writer version; native and `read_parquet` must agree exactly, with 1 and 8
threads) found no difference in about 2,600 queries the native scan took, nor, with string columns added (dictionary,
plain, a chunk switching from dictionary to plain, empty and non-ASCII values, all-NULL, BLOB, prefix / LIKE / length
filters), in about 2,800 more. The NBBO day (`p_now.zl`, 19.6M rows), best of
7, against `read_parquet` over the same archive and zstd parquet:

| Query | native, 1 thread | `read_parquet`, 1 thread | zstd parquet, 1 thread | native, 8 threads | `read_parquet`, 8 threads | zstd parquet, 8 threads |
|---|---|---|---|---|---|---|
| `sum(Bid_Price)` | 0.087s | 0.045s* | 0.062s | **0.013s** | 0.033s | 0.015s |
| `sum(Bid_Size), sum(Offer_Size)` (dictionary) | 0.083s | 0.059s* | 0.081s | **0.014s** | 0.014s | 0.017s |
| `WHERE Sequence_Number = 50000000` | **0.062s** | 0.054s* | 0.132s | **0.012s** | 0.051s | 0.025s |
| `WHERE Sequence_Number BETWEEN ...` | 0.145s | 0.079s* | 0.179s | **0.030s** | 0.084s | 0.034s |
| `ORDER BY Bid_Price DESC LIMIT 10` | **0.005s** | 0.011s | 0.009s | **0.004s** | 0.008s | 0.007s |
| 4 columns, `WHERE Bid_Size > 5` | 0.226s | 0.121s* | 0.180s | 0.043s | 0.068s | **0.032s** |
| 10 numeric columns hashed | 0.893s | 0.534s* | 0.850s | 0.209s | 0.263s | **0.133s** |

\* With one DuckDB thread the parquet path still decompresses on its read-ahead threads (about twice the CPU time of the
native scan for `sum(Bid_Price)`). Where zstd parquet stays ahead it's the archive's layout, not the scan: OpenZL stores
the NBBO prices as plain 8-byte values (they compress smaller that way) where zstd parquet keeps them as dictionaries,
so the archive decompresses 157MB per price column against parquet's ~16MB of dictionary indexes, and DuckDB hashes a
dictionary vector per dictionary entry. A higher `DICTIONARY_SIZE_LIMIT` (above) trades size for that speed. With the
frames already decompressed (`openzl_cache_bytes` warm), the native scan is ahead of zstd parquet on every one of these
with 8 threads: 0.006s / 0.012s / 0.005s / 0.009s / 0.002s / 0.015s / 0.096s (zstd parquet 0.014s / 0.016s / 0.025s /
0.032s / 0.007s / 0.030s / 0.131s; `read_parquet` over the warm archive 0.017s / 0.011s / 0.017s / 0.035s / 0.005s /
0.037s / 0.148s).

String queries on the same day (8 threads, best of 3, frames not cached): native / `read_parquet` over the archive /
zstd parquet.

| Query | native | `read_parquet` | zstd parquet |
|---|---|---|---|
| `WHERE Symbol = 'AAPL'` | **0.003s** | 0.004s | 0.006s |
| `WHERE Symbol ^@ 'MS'` | **0.002s** | 0.004s | 0.006s |
| `count(DISTINCT Symbol)` | **0.006s** | 0.009s | 0.011s |
| `GROUP BY Exchange` | **0.011s** | 0.012s | 0.014s |
| 4 string columns grouped, filtered on a fifth | **0.019s** | 0.019s | 0.022s |
| all 30 columns hashed | 0.616s | 0.535s | **0.414s** |

The all-columns hash is the prices-as-plain-values layout again. The native scan also takes the least CPU there: 4.4s
against `read_parquet`'s 6.5s with 8 threads, whose read-ahead threads put it ahead on wall time until DuckDB has all the
cores (24 threads: native 0.41s, `read_parquet` 0.47s).

Wide scans after v0.2.4 (official v2.0.1 CLI, 12 cores / 24 hardware threads, best of 3, frames not cached), with
each column decoded a vector at a time (above). v0.2.4 itself kept a string column whose vector holds one value as a
dictionary vector (DuckDB hashes a dictionary's entries once, but a constant string again for every row it combines
with) and added the decompress-ahead (above). `read_parquet` is the current build with `SET openzl_native_scan = false`.

| Query | threads | native, v0.2.4 | native, now | `read_parquet` | zstd parquet |
|---|---|---|---|---|---|
| 10 string columns hashed | 4 | 0.17s | **0.13s** | 0.16s | 0.21s |
| 10 string columns hashed | 8 | 0.13s | **0.09s** | 0.11s | 0.12s |
| 10 string columns hashed | 24 | 0.15s | **0.07s** | 0.13s | 0.08s |
| 10 numeric columns hashed | 4 | 0.18s | **0.15s** | 0.26s | 0.21s |
| 10 numeric columns hashed | 8 | 0.20s | 0.14s | 0.27s | **0.13s** |
| 10 numeric columns hashed | 24 | 0.22s | 0.13s | 0.31s | **0.08s** |
| all 30 columns hashed | 4 | 0.59s | **0.48s** | 0.51s | 0.58s |
| all 30 columns hashed | 8 | 0.42s | **0.31s** | 0.39s | 0.34s |
| all 30 columns hashed | 24 | 0.43s | 0.27s | 0.48s | **0.22s** |
| `sum(Bid_Price)` | 24 | 0.018s | **0.008s** | 0.038s | 0.012s |

The native scan is now ahead of `read_parquet` on each of these. Where zstd parquet stays ahead (the numeric and
all-columns hashes with 8 or more threads) it's the prices-as-plain-values layout again.

One-column scans with few threads after v0.2.5 (same setup, best of 4). The native scan now decompresses ahead for
them too while `SET threads` is at most a quarter of the cores (above), as `read_parquet` does on its read-ahead
threads; from 4 threads on (here) nothing changes:

| Query | threads | native, v0.2.5 | native, now | `read_parquet` |
|---|---|---|---|---|
| `sum(Bid_Price)` | 1 | 0.091s | **0.037s** | 0.045s |
| `sum(Bid_Price)` | 2 | 0.045s | **0.021s** | 0.029s |
| `sum(Bid_Price)` | 3 | 0.031s | **0.023s** | 0.028s |
| `sum(Sequence_Number)` | 1 | 0.069s | **0.038s** | 0.056s |
| `sum(Sequence_Number)` | 2 | 0.035s | **0.021s** | 0.041s |
| `sum(Bid_Size)` (dictionary) | 1 | 0.042s | **0.036s** | 0.038s |

With that the native scan is ahead of `read_parquet` on each one-column NBBO scan measured, at 1 to 24 threads.

**count / min / max from statistics** (after v0.2.2; with `openzl_native_scan`). An ungrouped aggregate of only
`count(*)`, `count(column)`, `min` and `max` over an archive, with no `WHERE`, is answered from the row-group
statistics in the chunk footers: nothing is decompressed, and the plan is a one-row constant. A remote archive's footers
come with its index (after v0.2.2): 0.06s instead of 0.27s over HTTP at 20ms per request (see Remote reads). DuckDB does this itself
for a single parquet file, but a chunked archive reads as one parquet file per chunk, and DuckDB 2.0 doesn't use column
statistics for a multi-file scan. The columns must be ones the native scan reads; `min` / `max` also need statistics the
writer marked exact in every row group that has a value (DuckDB's writer does), and aren't taken from FLOAT / DOUBLE
columns (parquet's min / max leave NaN out, which DuckDB orders above every number) or unsigned ones. Anything else
scans as before. NBBO day, 8 threads, frames not cached:

| Query | before | now | zstd parquet |
|---|---|---|---|
| `count(Bid_Price), count(FINRA_ADF_Timestamp)` | 0.013s | **0.001s** | 0.014s |
| `min(Bid_Price), max(Bid_Price)` | 0.016s | **0.001s** | 0.005s |
| `min(Symbol), max(Symbol)` | 0.024s | **0.001s** | 0.005s |
| `min(Participant_Timestamp), max(Sequence_Number)` | 0.059s | **0.001s** | 0.005s |
| `min(Bid_Price), max(Offer_Price), count(*), min(Time), max(Time)` | 0.125s | **0.001s** | 0.005s |

**Faster writes.** COPY ... (FORMAT OPENZL) compresses finished chunks on background threads while the next chunk is
staged: `openzl_compress_threads` / `COMPRESS_THREADS` (0 = automatic, up to 4; each in flight holds ~4x the chunk size).
The NBBO day above wrote in 8.8s instead of 30.3s. `PARTITION_BY` and `FILE_SIZE_BYTES` work as with parquet
(`FILE_SIZE_BYTES` is approximate: files rotate on chunk boundaries, sized from the archive's compression ratio so far).

After v0.1.0, writes take about half as long again: the NBBO day writes in 4.0s instead of 8.4s with 4 threads, the
same as zstd parquet (4.2s). Profiling showed two serial steps:

- *Parquet's row-group encoding ran on one thread.* In DuckDB's order-preserving batch COPY, row groups are meant to be
  prepared (encoded) in parallel and only flushed in order. The extension prepared them at flush time, because a
  prepared row group seemed tied to one chunk's parquet writer. It isn't -- it carries its own layout, and DuckDB's
  batch COPY itself prepares against one file's writer and flushes into rotated files -- so row groups are now encoded
  in parallel against a writer kept for that, and the flush only appends them to the current chunk.
- *Splitting a chunk into columns was quadratic in its size.* Each column frame's footer started as a copy of the whole
  chunk footer, every row group with every column chunk. Footers now start from skeletons without them: a 2.6GB
  single-chunk write (`CHUNK_SIZE_BYTES 0`) went from 17.2s to 13.0s.

Chunks now also rotate on the parquet writer's own byte count: DuckDB 2.0 writes row groups asynchronously, so the
staging file lags behind what was written, and the archive's 40 chunks are now closer to `CHUNK_SIZE_BYTES` (33 before).
With more threads the write was bound by OpenZL's compression at level 9 (about 60s of CPU for the day): 4.0s with
12 threads and `COMPRESS_THREADS 8`, where zstd parquet takes 1.75s. The default is now level 1, which takes 2.1s there
(see the level table under automatic chunking).

**Compatibility.** v0.1.0 (the first tagged release) reads archives written by every earlier build: the tests read
fixtures written by the untagged `duckdb-2.0` build before it (`49fdbe8fb1`; chunked, plain and `openzl://` files) and by
`main` (`6810e4859b`, DuckDB 1.5.6), from `test/data/`. The other way round:

| Written by v0.1.0 | untagged `duckdb-2.0` build (`49fdbe8fb1`) | `main` (DuckDB 1.5.x) |
|---|---|---|
| default (container version 3) | no | no |
| `CONTAINER_VERSION 2` | no | no |
| `CONTAINER_VERSION 1` | yes | no |
| `CONTAINER_VERSION 1, FORMAT_VERSION 27` | yes | yes |

(`main`'s older OpenZL reads frame format versions up to 27; this one writes 28 by default.) Checked by hand against both
builds: older builds reject newer archives with an error (a misleading "Corrupt OpenZL compressed frame"), never a crash.

v0.1.0 and v0.2.0 read each other's archives at every container version (checked with the v0.1.0 release binary,
including dictionary and multi-frame columns), and so do v0.2.0 and v0.2.1 (checked with both release binaries,
including string-dictionary columns and 19-chunk archives), and so do v0.2.1 and v0.2.2 (checked with both release
binaries on DuckDB v2.0.1, single-chunk and 13-chunk archives), and each later release and the one before it (v0.2.2
and v0.2.3, v0.2.3 and v0.2.4, v0.2.4 and v0.2.5, v0.2.5 and v0.2.6: both release binaries on DuckDB v2.0.1,
single-chunk and 4-chunk archives). From after v0.2.0 on, an archive from a newer build -- a newer container
or column-bundle layout, or an OpenZL format version newer than the linked OpenZL reads -- fails with "... was written
by a newer version of the openzl extension (container version 4; this build reads container versions 1-3). Upgrade the
extension to read it." instead of a corruption error (`test/sql/openzl_newer_version.test`).

**Where it stands now** (after v0.2.0, commit `541a1e2de4`). The NBBO day (19.6M rows, 30 columns, sorted by symbol)
as a default archive (310.7MB) and as zstd parquet (394.7MB), local disk, each query in a fresh process, best of 7 (best
of 15 for the numeric rows):

| Query | archive, 1 thread | zstd parquet, 1 thread | archive, 4 threads | zstd parquet, 4 threads |
|---|---|---|---|---|
| `count(*)` | 0.012s | 0.010s | 0.009s | 0.009s |
| `WHERE Symbol = 'AAPL'` | 0.010s | 0.011s | **0.009s** | 0.011s |
| `WHERE Symbol = 'AAPL' AND Time BETWEEN ...` (one minute) | 0.017s | 0.015s | **0.011s** | 0.015s |
| `WHERE Symbol BETWEEN 'MA' AND 'MZ'` | 0.015s | 0.015s | **0.012s** | 0.014s |
| `WHERE Sequence_Number = 50000000` (plain numeric, no row group skipped) | **0.105s** | 0.139s | 0.054s | 0.045s |
| `sum(Bid_Price)` (plain numeric) | 0.078s | 0.065s | 0.038s | 0.024s |
| `GROUP BY Exchange` | 0.071s | 0.064s | **0.024s** | 0.026s |
| `WHERE Time BETWEEN ...` (one hour) | **0.307s** | 0.539s | **0.122s** | 0.155s |
| all 30 columns hashed | 3.01s | 3.06s | 0.81s | 0.78s |

The 1-thread columns flatter the archive: it decompresses inside DuckDB's read-ahead I/O tasks, which run on DuckDB's
I/O threads and aren't limited by `SET threads`, so a "1-thread" archive scan keeps about 3 cores busy where parquet
uses one. Counting all CPU, `sum(Bid_Price)` costs 0.159s per query for the archive vs 0.068s for zstd parquet at
`threads = 1` (0.328s vs 0.069s at 4 threads). Compare the 4-thread columns for wall time on a busy machine.

Writes: 3.5s with 4 threads (zstd parquet 4.2s), about 2.3s with 12 (2.2s). A zstd parquet file written with
`WRITE_PAGE_INDEX true` read no faster on any of these queries, page-selective ones included, so DuckDB's parquet reader
gets nothing from page-level skipping that the archive's per-row-group frames lack.

What still differs from plain parquet: every reader needs this extension; a query decompresses each column it reads in
frames of up to about 1MiB (whole row groups); writes match zstd parquet (at the default level 1: 3.5s vs 4.2s with 4
threads, about 2.3s vs 2.2s with 12); scanning a single plain numeric column is up to 1.6x slower with 4 threads (1.2x with
1; see faster numeric column reads above), unless `DICTIONARY_SIZE_LIMIT 4096` turns on dictionaries for the price columns
too (archive 14% larger: 353.2MB); full scans match; remote reads
match or beat parquet's at 20ms per request except a scan of every column (1.17s vs 0.89s, or 0.99s with
`openzl_native_scan` off; see Remote reads); and no engine
besides DuckDB-with-this-extension reads `.zl`. An ungrouped `count` / `min` / `max` over a chunked archive, local or
remote, is answered from its statistics (see count / min / max from statistics); DuckDB 2.0 itself uses only row
counts, not column statistics, for a multi-file scan (plain parquet split into files scans the column).

## Storing a DuckLake as OpenZL archives

[DuckLake](https://ducklake.select) only writes Parquet, but its data files are opened through DuckDB's filesystem layer,
so `openzl://` paths work there. Two routes, both measured on a 30M-row BBO slice with `fixed_width` promoted types
(zstd-19 parquet 299MB, parquet V2 + zstd-19 282MB):

- **Route A -- repack afterwards** (`scripts/ducklake_pack.py --meta <catalog.ducklake>`): rewrites each parquet data file as
  canonical parquet (keeping the parquet `field_id`s and the row order DuckLake's row ids and delete files depend on),
  OpenZL-compresses it, verifies the rows are identical, repoints the catalog row (`path`, `file_size_bytes`, `footer_size`)
  and deletes the original. Works with any DuckLake. 256MB on the slice. Compaction (`merge_adjacent_files`) writes plain
  parquet again, so re-run it afterwards.
- **Route B -- DuckLake writes into archives directly**: `ATTACH 'ducklake:...' (DATA_PATH 'openzl://<dir>/')`. The
  `openzl://` filesystem is writable: a file opened for writing is buffered and OpenZL-compressed when it is closed
  (temp file + rename), and directories, `MoveFile` and `RemoveFile` are supported, so merge, expire and cleanup all work
  and merged output stays OpenZL. 255MB on the slice. Set `CALL lk.set_option('parquet_compression', 'uncompressed')` and
  `SET openzl_max_compress_bytes` above the file size (DuckLake files run up to ~540MB). Stock DuckLake works since
  dictionary pages are compressed per column (after v0.1.0): on 4M NBBO rows its files came to 71.8MB (zstd parquet
  80.2MB). Smaller still with a small dictionary limit, which stock DuckLake can't set:
  `patches/ducklake-parquet-dictionary-size-limit.patch` adds `parquet_dictionary_size_limit` (proposed as
  duckdb/ducklake#2149); `CALL lk.set_option('parquet_dictionary_size_limit', 1024)` made the same files 63.2MB and
  faster to write (`0`, no dictionaries, is 65.5MB but makes full scans 3x slower). Small files that are not canonical
  parquet (DuckLake's delete files, up to 64MB) fall back to the generic graph instead of failing; a larger non-canonical
  file is an error.

**Keep DuckLake files small, and use container version 3.** DuckLake addresses whole data files, so Route A packs each file
as one chunk; with container version 2 a query that reads any of a file's data decompresses all of it, and only metadata
(`count(*)` comes from the catalog, and footers are stored uncompressed) is free. Container version 3 (the
default, for both `ducklake_pack.py` and Route B) decompresses only the columns a query reads, and smaller files let DuckLake prune *files* by their statistics. Measured on the NBBO day (19.6M rows, 4
threads, Route A, stock DuckLake on DuckDB v2.0.1; frames decompressed in parentheses):

| Query | zstd parquet | default files (540MB + 55MB), untagged build `49fdbe8fb1` | same, version 2 | same, version 3 | `target_file_size '16MB'` (32 files), version 2 | 32 files, version 3 |
|---|---|---|---|---|---|---|
| `count(*)` | 0.03s | 0.02s | 0.03s (0) | 0.03s (0) | 0.03s (0) | 0.02s (0) |
| `WHERE Symbol = 'AAPL'` | 0.04s | 3.2s | 3.1s (2) | 0.46s (4) | 0.16s (2) | **0.05s** (4) |
| `WHERE Time > '195500'` (every file qualifies) | 0.14s | 3.3s | 3.3s (2) | 0.68s (2) | 1.3s (32) | **0.30s** (32) |
| `sum(Bid_Price)` | 0.05s | | 3.1s (2) | 0.27s (2) | 1.3s (32) | **0.12s** (32) |
| all 30 columns hashed | 0.6s | 4.6s | 5.4s | 5.9s | 2.7s | 2.7s |
| size | 572MB | 307MB | 308MB | 298MB | 299MB | 300MB |

So keep the default container version, and set `CALL lk.set_option('target_file_size', '16MB')` (or similar) on a DuckLake
you'll pack. Repacking the 32 files took 17s with `--workers 4`. Stock DuckLake rejects
`set_option('parquet_dictionary_size_limit', ...)` (`Unsupported option`); only the patched DuckLake can set it.

Every reader of such a DuckLake needs this extension loaded, and DuckLake itself only supports Parquet officially
(duckdb/ducklake#1289). `COPY ... (FORMAT OPENZL)` also passes `FIELD_IDS` through to the parquet writer (see [COPY options](#copy-options)).

**Native scans of DuckLake tables** (since v0.2.7). A DuckLake table whose data files are chunks of local archives
(`CALL ducklake_add_data_files('lk', 't', 'openzl://<dir>/t.zl*')`) is read with the native scan, with DuckLake's deletes,
row ids and file row numbers, and the same filter pushdown as `read_openzl`. Plans that write (DELETE, UPDATE, MERGE),
remote archives, columns whose table type differs from the files' (after `ALTER COLUMN ... TYPE`), nested columns and
multi-column filters go through `read_parquet`, as does everything with `SET openzl_native_scan = false`. `SELECT
openzl_native_scan_files()` returns the process-wide count of DuckLake data files read with the native scan.

## Deliberately not yet implemented

- **A Postgres extension** reusing `openzl_bridge.{hpp,cpp}` as-is.

## Building

```sh
git submodule update --init --recursive
make set_duckdb_version DUCKDB_GIT_VERSION=v2.0.1   # match your target DuckDB
make
```

Produces `./build/release/extension/openzl/openzl.duckdb_extension`, loadable
via `LOAD '<path>';` in an `-unsigned`-launched DuckDB (it isn't signed). Prebuilt binaries are on the
[releases page](https://github.com/mrayva/duckdb-openzl/releases).

Tests: `./build/release/test/unittest "test/sql/*"`. `test/sql/openzl_fuzz.test` corrupts archives (single overwritten
bytes in the headers, the index and footers or anywhere, and truncations) and requires every read to either succeed or
fail with a clean error -- never a crash or an internal error. A larger run of the same mutations (400 archives, 2000
reads) gave no wrong results either: every read that succeeded returned the original data. The suite also passes under
AddressSanitizer (`make debug`, then run with `ASAN_OPTIONS=detect_leaks=0`).
