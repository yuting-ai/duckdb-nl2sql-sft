# Training Data

This is the current training dataset for the DuckDB single-table NL2SQL adapter.

Files kept in this directory:

```text
duckdb_sql_sft_train.jsonl
duckdb_sql_sft_validation.jsonl
```

The training split combines the earlier mixed DuckDB SQL data with targeted single-table hard cases. The validation split is kept separate for token-level SFT monitoring during training.
