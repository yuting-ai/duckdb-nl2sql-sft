# Evaluation Data

This folder keeps the fixed single-table Spider execution benchmark used for the current project line.

Main file:

```text
data/eval/spider_dev_single_table_execution.jsonl
```

Each example contains its own DuckDB database path in metadata, so evaluation executes both the predicted SQL and the gold SQL against the correct local database.

Run the current final adapter:

```bash
python scripts/evaluate.py \
  --dataset data/eval/spider_dev_single_table_execution.jsonl \
  --prompt-version v4 \
  --model HuggingFaceTB/SmolLM2-1.7B-Instruct \
  --adapter outputs/adapter \
  --local-only \
  --local-output outputs/eval/final_matrix.jsonl
```

Summarize the matrix:

```bash
python scripts/analyze.py \
  --input outputs/eval/final_matrix.csv \
  --report-output outputs/eval/final_report.txt \
  --failure-output outputs/eval/final_failures.csv
```

