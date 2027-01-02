# This file is included by DuckDB's build system. It specifies which extension to load

# Extension from this repo
duckdb_extension_load(openzl
    SOURCE_DIR ${CMAKE_CURRENT_LIST_DIR}
)

# Any extra extensions that should be built
# e.g.: duckdb_extension_load(json)
# DuckLake, for the tests of DuckLake tables over OpenZL chunks (test/sql/openzl_ducklake.test): the revision and
# patches DuckDB v2.0.1 itself builds. The openzl extension doesn't link it.
duckdb_extension_load(ducklake
    GIT_URL https://github.com/duckdb/ducklake
    GIT_TAG 08089b16dc8a18ce04abb6efd87e25cb4d64803a
    APPLY_PATCHES
)
