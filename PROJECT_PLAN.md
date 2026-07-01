# DuckDB NL2SQL SFT Project

## Final SFT Route

```text
Schema + natural-language question
  -> SmolLM2 LoRA adapter
  -> DuckDB SQL
  -> execution evaluation
```

Final result:

```text
result_match: 92/100 = 0.920
ordered_result_match: 82/100 = 0.820
pred_execution_ok: 98/100 = 0.980
```

## Final Files

Training-data lineage:

```text
data/train
```

Fixed evaluation set:

```text
data/eval/spider_dev_single_table_execution.jsonl
```

Final adapter:

```text
outputs/adapter
```

Final evaluation record:

```text
outputs/eval/final_report.txt
```

## Commands

Evaluate:

```bash
python scripts/evaluate.py \
  --dataset data/eval/spider_dev_single_table_execution.jsonl \
  --prompt-version v4 \
  --model HuggingFaceTB/SmolLM2-1.7B-Instruct \
  --adapter outputs/adapter \
  --local-only \
  --local-output outputs/eval/final_matrix.jsonl
```

Analyze:

```bash
python scripts/analyze.py \
  --input outputs/eval/final_matrix.csv \
  --report-output outputs/eval/final_report.txt \
  --failure-output outputs/eval/final_failures.csv
```

View:

```bash
python scripts/dashboard.py \
  --input outputs/eval/final_matrix.csv
```

Train again from the kept data if needed:

```bash
python scripts/train.py \
  --model HuggingFaceTB/SmolLM2-1.7B-Instruct \
  --train-file data/train/duckdb_sql_sft_train.jsonl \
  --validation-file data/train/duckdb_sql_sft_validation.jsonl \
  --output-dir outputs/adapter \
  --run-name smollm2-1.7b-duckdb-sql-final \
  --wandb-mode online \
  --num-train-epochs 1
```

## Metric Semantics

`result_match` is execution-result equivalence and ignores row order and column order.

`ordered_result_match` is stricter and keeps output order sensitivity.
