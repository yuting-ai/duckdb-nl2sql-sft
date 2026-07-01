# DuckDB NL2SQL SFT

A small learning project for fine-tuning and evaluating a DuckDB NL2SQL model with LoRA SFT.

The current scope is intentionally narrow:

- single-table NL2SQL
- DuckDB-compatible SQL
- LoRA adapter fine-tuning
- execution-based evaluation

## Current Result

Final adapter:

```text
outputs/adapter
```

Evaluation set:

```text
data/eval/spider_dev_single_table_execution.jsonl
```

Current execution result:

```text
result_match: 92/100 = 0.920
ordered_result_match: 82/100 = 0.820
pred_execution_ok: 98/100 = 0.980
```

`result_match` compares executed SQL results and ignores row order and column order. `ordered_result_match` is stricter.

## Setup

```bash
conda create -n duckdb-nl2sql-sft python=3.10
conda activate duckdb-nl2sql-sft
pip install -r requirements.txt
```

Optional:

```bash
cp .env.example .env
```

Fill `.env` only if you want Hugging Face, W&B, LangSmith, or Langfuse integration. Do not commit `.env`.

## Evaluate The Adapter

```bash
python scripts/evaluate.py \
  --dataset data/eval/spider_dev_single_table_execution.jsonl \
  --prompt-version v4 \
  --model HuggingFaceTB/SmolLM2-1.7B-Instruct \
  --adapter outputs/adapter \
  --local-only \
  --local-output outputs/eval/final_matrix.jsonl
```

Analyze the result:

```bash
python scripts/analyze.py \
  --input outputs/eval/final_matrix.csv \
  --report-output outputs/eval/final_report.txt \
  --failure-output outputs/eval/final_failures.csv
```

Open the local dashboard:

```bash
python scripts/dashboard.py \
  --input outputs/eval/final_matrix.csv
```

## Train Again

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

## Project Layout

```text
configs/        Prompt config
data/train/     SFT train and validation data
data/eval/      Fixed single-table execution benchmark
outputs/adapter Final LoRA adapter
outputs/eval/   Final evaluation matrix and reports
scripts/        Train, evaluate, analyze, and dashboard scripts
```

## Notes

This is a learning project, not a production SQL agent. The main lesson from the current experiments is that prompt-only changes had limited impact after the adapter reached the low-90% range; further gains should come from targeted training data and stronger evaluation design.

