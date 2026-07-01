from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import re
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import torch
import yaml
from dotenv import load_dotenv
from langsmith import Client, traceable
from langsmith.evaluation import evaluate
from langsmith.schemas import Example, Run
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

load_dotenv()
if os.getenv("LANGFUSE_BASE_URL") and not os.getenv("LANGFUSE_HOST"):
    os.environ["LANGFUSE_HOST"] = os.environ["LANGFUSE_BASE_URL"]

try:
    from langfuse import get_client as get_langfuse_client
    from langfuse import Evaluation
except ImportError:
    get_langfuse_client = None
    Evaluation = None


DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
DEFAULT_LANGSMITH_DATASET = "c2d-sql-agent-demo"
DEFAULT_LANGFUSE_DATASET = "c2d-sql-agent-execution"
DEFAULT_LOCAL_OUTPUT = Path("outputs/eval/final_matrix.jsonl")


def load_jsonl_examples(path: Path) -> list[dict[str, Any]]:
    examples = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                examples.append(json.loads(line))
    return examples


def load_prompt(path: Path, version: str) -> dict[str, str]:
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    prompts = config["prompts"]
    if version not in prompts:
        available = ", ".join(sorted(prompts))
        raise ValueError(f"Unknown prompt version: {version}. Available: {available}")
    return prompts[version]


def get_user_prompt(example: dict[str, Any]) -> str:
    for message in example["messages"]:
        if message["role"] == "user":
            return message["content"]
    raise ValueError("Example does not contain a user message.")


def get_gold_sql(example: dict[str, Any]) -> str:
    return example["messages"][-1]["content"].strip()


def get_question(user_prompt: str) -> str:
    return user_prompt.split("Question:", 1)[-1].strip()


def to_langsmith_examples(examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for example in examples:
        user_prompt = get_user_prompt(example)
        metadata = example.get("metadata", {})
        inputs = {
            "question": get_question(user_prompt),
            "user_prompt": user_prompt,
        }
        if metadata.get("db_path"):
            inputs["db_path"] = metadata["db_path"]

        rows.append(
            {
                "inputs": inputs,
                "outputs": {
                    "gold_sql": get_gold_sql(example),
                },
            }
        )
    return rows


def ensure_dataset(client: Client, dataset_name: str, examples: list[dict[str, Any]]) -> str:
    if client.has_dataset(dataset_name=dataset_name):
        print(f"Using existing LangSmith dataset: {dataset_name}")
        return dataset_name

    print(f"Creating LangSmith dataset: {dataset_name}")
    dataset = client.create_dataset(
        dataset_name=dataset_name,
        description="Minimal DuckDB NL2SQL evaluation dataset.",
    )
    client.create_examples(
        dataset_id=dataset.id,
        examples=to_langsmith_examples(examples),
    )
    return dataset_name


def extract_sql(text: str) -> str:
    text = (text or "").strip()

    match = re.search(r"\b(WITH|SELECT)\b", text, flags=re.IGNORECASE)
    if match:
        text = text[match.start() :].strip()

    if ";" in text:
        text = text.split(";", 1)[0].strip() + ";"

    return text


def execute_sql(db_path: str, sql: str) -> dict[str, Any]:
    sql = extract_sql(sql)
    if not sql.upper().lstrip().startswith(("SELECT", "WITH")):
        return {"ok": False, "error": "Only SELECT/WITH SQL is allowed.", "rows": []}

    try:
        with duckdb.connect(db_path, read_only=True) as conn:
            rows = conn.execute(sql).fetchall()
        return {"ok": True, "error": None, "rows": normalize_rows(rows)}
    except Exception as error:
        return {"ok": False, "error": str(error), "rows": []}


def normalize_rows(rows: list[tuple[Any, ...]]) -> list[tuple[str, ...]]:
    normalized = []
    for row in rows:
        normalized.append(tuple(str(value) for value in row))
    return normalized


def sorted_rows(rows: list[tuple[str, ...]]) -> list[tuple[str, ...]]:
    return sorted(rows)


def column_order_insensitive_match(
    pred_rows: list[tuple[str, ...]],
    gold_rows: list[tuple[str, ...]],
    max_columns: int = 8,
) -> bool:
    if sorted_rows(pred_rows) == sorted_rows(gold_rows):
        return True
    if len(pred_rows) != len(gold_rows):
        return False
    if not pred_rows and not gold_rows:
        return True
    if not pred_rows or not gold_rows:
        return False

    pred_width = len(pred_rows[0])
    gold_width = len(gold_rows[0])
    if pred_width != gold_width or pred_width > max_columns:
        return False
    if any(len(row) != pred_width for row in pred_rows):
        return False
    if any(len(row) != gold_width for row in gold_rows):
        return False

    sorted_gold_rows = sorted_rows(gold_rows)
    for column_order in itertools.permutations(range(pred_width)):
        permuted_rows = [
            tuple(row[index] for index in column_order)
            for row in pred_rows
        ]
        if sorted_rows(permuted_rows) == sorted_gold_rows:
            return True
    return False


def classify_error(error: str | None) -> str:
    if not error:
        return "none"

    error_lower = error.lower()
    if "only select/with sql is allowed" in error_lower:
        return "not_select_or_with"
    if "parser error" in error_lower or "syntax error" in error_lower:
        return "syntax_error"
    if "table with name" in error_lower or "referenced table" in error_lower:
        return "table_not_found"
    if (
        "referenced column" in error_lower
        or "does not have a column" in error_lower
        or "column" in error_lower
        and "not found" in error_lower
    ):
        return "column_not_found"
    if "must appear in the group by clause" in error_lower:
        return "group_by_error"
    if "no function matches" in error_lower or "scalar function" in error_lower:
        return "unsupported_function"
    if "conversion error" in error_lower:
        return "type_conversion_error"
    if "binder error" in error_lower:
        return "binder_error"
    return "duckdb_execution_error"


def build_execution_diagnosis(run: Run, example: Example, default_db_path: str) -> dict[str, Any]:
    pred_sql = run.outputs["pred_sql"]
    gold_sql = example.outputs["gold_sql"]
    db_path = example.inputs.get("db_path") or default_db_path

    pred_result = execute_sql(db_path, pred_sql)
    gold_result = execute_sql(db_path, gold_sql)

    ordered_match = (
        pred_result["ok"]
        and gold_result["ok"]
        and pred_result["rows"] == gold_result["rows"]
    )
    unordered_match = (
        pred_result["ok"]
        and gold_result["ok"]
        and column_order_insensitive_match(pred_result["rows"], gold_result["rows"])
    )

    return {
        "pred_sql": pred_sql,
        "gold_sql": gold_sql,
        "db_path": db_path,
        "pred_ok": pred_result["ok"],
        "gold_ok": gold_result["ok"],
        "pred_error": pred_result["error"],
        "gold_error": gold_result["error"],
        "pred_error_type": classify_error(pred_result["error"]),
        "gold_error_type": classify_error(gold_result["error"]),
        "pred_row_count": len(pred_result["rows"]),
        "gold_row_count": len(gold_result["rows"]),
        "ordered_match": ordered_match,
        "unordered_match": unordered_match,
    }


def compact_comment(diagnosis: dict[str, Any]) -> str:
    return json.dumps(diagnosis, ensure_ascii=False)


def clipped_comment(value: Any, max_length: int = 4000) -> str:
    text = json.dumps(value, ensure_ascii=False)
    if len(text) <= max_length:
        return text
    return text[: max_length - 3] + "..."


def langfuse_credentials_configured() -> bool:
    return bool(
        os.getenv("LANGFUSE_PUBLIC_KEY")
        and os.getenv("LANGFUSE_SECRET_KEY")
        and (os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL"))
    )


def resolve_langfuse_client(enabled: bool | None) -> Any | None:
    if enabled is False:
        return None

    if get_langfuse_client is None:
        message = "Langfuse SDK is not installed. Run: pip install langfuse"
        if enabled:
            raise RuntimeError(message)
        print(f"Langfuse disabled: {message}")
        return None

    if not langfuse_credentials_configured():
        message = (
            "Langfuse credentials are missing. Set LANGFUSE_PUBLIC_KEY, "
            "LANGFUSE_SECRET_KEY, and LANGFUSE_BASE_URL in .env."
        )
        if enabled:
            raise RuntimeError(message)
        print(f"Langfuse disabled: {message}")
        return None

    return get_langfuse_client()


def score_observation(
    *,
    observation: Any,
    name: str,
    value: bool,
    comment: str,
) -> None:
    observation.score(
        name=name,
        value=1.0 if value else 0.0,
        data_type="BOOLEAN",
        comment=comment,
    )


def trace_langfuse_row(
    *,
    langfuse_client: Any | None,
    row: dict[str, Any],
    metadata: dict[str, Any],
    max_new_tokens: int,
    langfuse_session_id: str | None,
    langfuse_user_id: str | None,
) -> None:
    if langfuse_client is None:
        return

    diagnosis = row["diagnosis"]
    trace_input = {
        "question": row["inputs"]["question"],
        "db_path": diagnosis["db_path"],
    }
    trace_output = {
        "pred_sql": diagnosis["pred_sql"],
        "result_match": diagnosis["unordered_match"],
        "pred_execution_ok": diagnosis["pred_ok"],
        "pred_error_type": diagnosis["pred_error_type"],
    }
    trace_metadata = {
        **metadata,
        "index": row["index"],
        "session_id": langfuse_session_id,
        "user_id": langfuse_user_id,
    }
    score_comment = clipped_comment(diagnosis)
    level = "DEFAULT" if diagnosis["unordered_match"] else "WARNING"
    if not diagnosis["pred_ok"]:
        level = "ERROR"

    with langfuse_client.start_as_current_observation(
        name="sql-eval-example",
        as_type="chain",
        input=trace_input,
        output=trace_output,
        metadata=trace_metadata,
        level=level,
    ) as root_observation:
        with langfuse_client.start_as_current_observation(
            name="sql-generation",
            as_type="generation",
            input={
                "question": row["inputs"]["question"],
                "user_prompt": row["inputs"]["user_prompt"],
            },
            output=row["outputs"],
            model=metadata["model"],
            model_parameters={
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
            },
            metadata={
                "adapter": metadata["adapter"],
                "prompt_version": metadata["prompt_version"],
                "prompt_name": metadata["prompt_name"],
                "no_system_prompt": metadata["no_system_prompt"],
            },
        ):
            pass

        row_count_match = (
            diagnosis["pred_ok"]
            and diagnosis["gold_ok"]
            and diagnosis["pred_row_count"] == diagnosis["gold_row_count"]
        )
        with langfuse_client.start_as_current_observation(
            name="execution-eval",
            as_type="evaluator",
            input={
                "pred_sql": diagnosis["pred_sql"],
                "gold_sql": diagnosis["gold_sql"],
                "db_path": diagnosis["db_path"],
            },
            output={
                "result_match": diagnosis["unordered_match"],
                "ordered_result_match": diagnosis["ordered_match"],
                "row_count_match": row_count_match,
                "pred_execution_ok": diagnosis["pred_ok"],
                "gold_execution_ok": diagnosis["gold_ok"],
            },
            metadata={
                "pred_error": diagnosis["pred_error"],
                "gold_error": diagnosis["gold_error"],
                "pred_error_type": diagnosis["pred_error_type"],
                "gold_error_type": diagnosis["gold_error_type"],
                "pred_row_count": diagnosis["pred_row_count"],
                "gold_row_count": diagnosis["gold_row_count"],
            },
            level=level,
        ):
            pass

        score_observation(
            observation=root_observation,
            name="result_match",
            value=diagnosis["unordered_match"],
            comment=score_comment,
        )
        score_observation(
            observation=root_observation,
            name="ordered_result_match",
            value=diagnosis["ordered_match"],
            comment=score_comment,
        )
        score_observation(
            observation=root_observation,
            name="pred_execution_ok",
            value=diagnosis["pred_ok"],
            comment=score_comment,
        )
        score_observation(
            observation=root_observation,
            name="gold_execution_ok",
            value=diagnosis["gold_ok"],
            comment=score_comment,
        )
        score_observation(
            observation=root_observation,
            name="row_count_match",
            value=row_count_match,
            comment=score_comment,
        )
        root_observation.score(
            name="pred_error_type",
            value=diagnosis["pred_error_type"],
            data_type="CATEGORICAL",
            comment=score_comment,
        )


def stable_langfuse_dataset_item_id(
    dataset_name: str,
    index: int,
    example: dict[str, Any],
) -> str:
    payload = {
        "dataset_name": dataset_name,
        "index": index,
        "question": example["inputs"]["question"],
        "gold_sql": example["outputs"]["gold_sql"],
        "db_path": example["inputs"].get("db_path"),
    }
    seed = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return str(uuid.uuid5(uuid.NAMESPACE_URL, seed))


def get_or_create_langfuse_dataset(
    *,
    langfuse_client: Any,
    dataset_name: str,
    examples: list[dict[str, Any]],
    source_path: Path,
    metadata: dict[str, Any],
) -> Any:
    description = "DuckDB NL2SQL execution evaluation dataset."
    try:
        langfuse_client.get_dataset(dataset_name)
    except Exception:
        langfuse_client.create_dataset(
            name=dataset_name,
            description=description,
            metadata={
                "source_path": str(source_path),
                **metadata,
            },
        )

    langsmith_examples = to_langsmith_examples(examples)
    for index, example in enumerate(langsmith_examples, start=1):
        item_id = stable_langfuse_dataset_item_id(dataset_name, index, example)
        item_metadata = {
            "index": index,
            "source_path": str(source_path),
            "db_path": example["inputs"].get("db_path"),
            **metadata,
        }
        langfuse_client.create_dataset_item(
            dataset_name=dataset_name,
            id=item_id,
            input=example["inputs"],
            expected_output=example["outputs"],
            metadata=item_metadata,
        )

    return langfuse_client.get_dataset(dataset_name)


def make_langfuse_sql_task(
    *,
    langfuse_client: Any,
    tokenizer: Any,
    model: Any,
    system_prompt: str,
    max_new_tokens: int,
    no_system_prompt: bool,
    metadata: dict[str, Any],
):
    def task(*, item: Any, **_: Any) -> dict[str, str]:
        inputs = item.input
        with langfuse_client.start_as_current_observation(
            name="sql-generation",
            as_type="generation",
            input={
                "question": inputs["question"],
                "user_prompt": inputs["user_prompt"],
            },
            model=metadata["model"],
            model_parameters={
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
            },
            metadata={
                "adapter": metadata["adapter"],
                "prompt_version": metadata["prompt_version"],
                "prompt_name": metadata["prompt_name"],
                "no_system_prompt": metadata["no_system_prompt"],
            },
        ):
            outputs = generate_sql(
                tokenizer=tokenizer,
                model=model,
                inputs=inputs,
                system_prompt=system_prompt,
                max_new_tokens=max_new_tokens,
                no_system_prompt=no_system_prompt,
            )
            langfuse_client.update_current_generation(output=outputs)
            return outputs

    return task


def make_langfuse_execution_evaluator(
    *,
    langfuse_client: Any,
    default_db_path: str,
):
    def execution_evaluator(
        *,
        input: dict[str, Any],
        output: dict[str, str],
        expected_output: dict[str, str],
        metadata: dict[str, Any] | None,
        **_: Any,
    ) -> list[Any]:
        run = SimpleNamespace(outputs=output)
        reference = SimpleNamespace(inputs=input, outputs=expected_output)
        diagnosis = build_execution_diagnosis(run, reference, default_db_path)
        row_count_match = (
            diagnosis["pred_ok"]
            and diagnosis["gold_ok"]
            and diagnosis["pred_row_count"] == diagnosis["gold_row_count"]
        )
        level = "DEFAULT" if diagnosis["unordered_match"] else "WARNING"
        if not diagnosis["pred_ok"]:
            level = "ERROR"

        with langfuse_client.start_as_current_observation(
            name="execution-eval",
            as_type="evaluator",
            input={
                "pred_sql": diagnosis["pred_sql"],
                "gold_sql": diagnosis["gold_sql"],
                "db_path": diagnosis["db_path"],
            },
            output={
                "result_match": diagnosis["unordered_match"],
                "ordered_result_match": diagnosis["ordered_match"],
                "row_count_match": row_count_match,
                "pred_execution_ok": diagnosis["pred_ok"],
                "gold_execution_ok": diagnosis["gold_ok"],
            },
            metadata={
                "dataset_item_metadata": metadata,
                "pred_error": diagnosis["pred_error"],
                "gold_error": diagnosis["gold_error"],
                "pred_error_type": diagnosis["pred_error_type"],
                "gold_error_type": diagnosis["gold_error_type"],
                "pred_row_count": diagnosis["pred_row_count"],
                "gold_row_count": diagnosis["gold_row_count"],
            },
            level=level,
        ):
            pass

        comment = clipped_comment(diagnosis)
        return [
            Evaluation(
                name="result_match",
                value=diagnosis["unordered_match"],
                data_type="BOOLEAN",
                comment=comment,
            ),
            Evaluation(
                name="ordered_result_match",
                value=diagnosis["ordered_match"],
                data_type="BOOLEAN",
                comment=comment,
            ),
            Evaluation(
                name="pred_execution_ok",
                value=diagnosis["pred_ok"],
                data_type="BOOLEAN",
                comment=comment,
            ),
            Evaluation(
                name="gold_execution_ok",
                value=diagnosis["gold_ok"],
                data_type="BOOLEAN",
                comment=comment,
            ),
            Evaluation(
                name="row_count_match",
                value=row_count_match,
                data_type="BOOLEAN",
                comment=comment,
            ),
            Evaluation(
                name="pred_error_type",
                value=diagnosis["pred_error_type"],
                data_type="CATEGORICAL",
                comment=comment,
            ),
        ]

    return execution_evaluator


def make_langfuse_run_summary_evaluator():
    def run_summary(*, item_results: list[Any], **_: Any) -> list[Any]:
        if not item_results:
            return []

        metric_values: dict[str, list[float]] = {}
        for item_result in item_results:
            for evaluation in item_result.evaluations:
                if isinstance(evaluation.value, bool):
                    metric_values.setdefault(evaluation.name, []).append(
                        1.0 if evaluation.value else 0.0
                    )
                elif isinstance(evaluation.value, (int, float)):
                    metric_values.setdefault(evaluation.name, []).append(
                        float(evaluation.value)
                    )

        summaries = []
        for name, values in metric_values.items():
            summaries.append(
                Evaluation(
                    name=f"avg_{name}",
                    value=sum(values) / len(values),
                    data_type="NUMERIC",
                    comment=f"Average {name} across {len(values)} items.",
                )
            )
        return summaries

    return run_summary


def write_langfuse_experiment_matrix(
    *,
    output_path: Path,
    result: Any,
    default_db_path: str,
    metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for index, item_result in enumerate(result.item_results, start=1):
        inputs = item_result.item.input
        reference_outputs = item_result.item.expected_output
        outputs = item_result.output
        diagnosis = build_execution_diagnosis(
            SimpleNamespace(outputs=outputs),
            SimpleNamespace(inputs=inputs, outputs=reference_outputs),
            default_db_path,
        )
        rows.append(
            {
                "index": index,
                "inputs": inputs,
                "reference_outputs": reference_outputs,
                "outputs": outputs,
                "diagnosis": diagnosis,
                "metadata": {
                    **metadata,
                    "langfuse_trace_id": item_result.trace_id,
                    "langfuse_dataset_run_id": item_result.dataset_run_id,
                },
            }
        )

    write_local_matrix_jsonl(output_path, rows)
    csv_path = output_path.with_suffix(".csv")
    write_local_matrix_csv(csv_path, rows)
    print(f"Saved local matrix JSONL to {output_path}")
    print(f"Saved local matrix CSV to {csv_path}")
    return rows


def run_langfuse_dataset_experiment(
    *,
    examples: list[dict[str, Any]],
    tokenizer: Any,
    model: Any,
    system_prompt: str,
    max_new_tokens: int,
    no_system_prompt: bool,
    default_db_path: str,
    output_path: Path,
    metadata: dict[str, Any],
    langfuse_client: Any,
    dataset_name: str,
    run_name: str | None,
    max_concurrency: int,
    source_path: Path,
) -> list[dict[str, Any]]:
    if Evaluation is None:
        raise RuntimeError("Langfuse Evaluation class is unavailable.")

    dataset = get_or_create_langfuse_dataset(
        langfuse_client=langfuse_client,
        dataset_name=dataset_name,
        examples=examples,
        source_path=source_path,
        metadata=metadata,
    )
    print(f"Using Langfuse dataset: {dataset_name} ({len(dataset.items)} items)")

    result = dataset.run_experiment(
        name=f"nl2sql-{metadata['prompt_version']}",
        run_name=run_name,
        description="DuckDB NL2SQL execution evaluation.",
        task=make_langfuse_sql_task(
            langfuse_client=langfuse_client,
            tokenizer=tokenizer,
            model=model,
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens,
            no_system_prompt=no_system_prompt,
            metadata=metadata,
        ),
        evaluators=[
            make_langfuse_execution_evaluator(
                langfuse_client=langfuse_client,
                default_db_path=default_db_path,
            )
        ],
        run_evaluators=[make_langfuse_run_summary_evaluator()],
        max_concurrency=max_concurrency,
        metadata=metadata,
    )

    print(result.format())
    if result.dataset_run_url:
        print(f"Langfuse dataset run: {result.dataset_run_url}")

    rows = write_langfuse_experiment_matrix(
        output_path=output_path,
        result=result,
        default_db_path=default_db_path,
        metadata=metadata,
    )
    langfuse_client.flush()
    print("Flushed Langfuse dataset run.")
    return rows


def make_predict_sql(
    tokenizer: Any,
    model: Any,
    system_prompt: str,
    max_new_tokens: int,
    no_system_prompt: bool,
):
    @traceable(name="predict_sql", run_type="chain")
    def predict_sql(inputs: dict[str, Any]) -> dict[str, str]:
        if no_system_prompt:
            messages = [
                {"role": "user", "content": inputs["user_prompt"]},
            ]
        else:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": inputs["user_prompt"]},
            ]
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        model_inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        output_ids = generated_ids[0][model_inputs.input_ids.shape[-1] :]
        raw_output = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        return {
            "pred_sql": extract_sql(raw_output),
            "raw_output": raw_output,
        }

    return predict_sql


def generate_sql(
    *,
    tokenizer: Any,
    model: Any,
    inputs: dict[str, Any],
    system_prompt: str,
    max_new_tokens: int,
    no_system_prompt: bool,
) -> dict[str, str]:
    if no_system_prompt:
        messages = [
            {"role": "user", "content": inputs["user_prompt"]},
        ]
    else:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": inputs["user_prompt"]},
        ]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    model_inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    output_ids = generated_ids[0][model_inputs.input_ids.shape[-1] :]
    raw_output = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
    return {
        "pred_sql": extract_sql(raw_output),
        "raw_output": raw_output,
    }


def write_local_matrix_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_local_matrix_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "index",
        "question",
        "db_path",
        "result_match",
        "ordered_result_match",
        "pred_execution_ok",
        "gold_execution_ok",
        "row_count_match",
        "pred_error_type",
        "pred_row_count",
        "gold_row_count",
        "pred_sql",
        "gold_sql",
        "pred_error",
        "gold_error",
        "raw_output",
    ]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            diagnosis = row["diagnosis"]
            writer.writerow(
                {
                    "index": row["index"],
                    "question": row["inputs"]["question"],
                    "db_path": diagnosis["db_path"],
                    "result_match": int(diagnosis["unordered_match"]),
                    "ordered_result_match": int(diagnosis["ordered_match"]),
                    "pred_execution_ok": int(diagnosis["pred_ok"]),
                    "gold_execution_ok": int(diagnosis["gold_ok"]),
                    "row_count_match": int(
                        diagnosis["pred_ok"]
                        and diagnosis["gold_ok"]
                        and diagnosis["pred_row_count"] == diagnosis["gold_row_count"]
                    ),
                    "pred_error_type": diagnosis["pred_error_type"],
                    "pred_row_count": diagnosis["pred_row_count"],
                    "gold_row_count": diagnosis["gold_row_count"],
                    "pred_sql": diagnosis["pred_sql"],
                    "gold_sql": diagnosis["gold_sql"],
                    "pred_error": diagnosis["pred_error"],
                    "gold_error": diagnosis["gold_error"],
                    "raw_output": row["outputs"]["raw_output"],
                }
            )


def run_local_experiment(
    *,
    examples: list[dict[str, Any]],
    tokenizer: Any,
    model: Any,
    system_prompt: str,
    max_new_tokens: int,
    no_system_prompt: bool,
    default_db_path: str,
    output_path: Path,
    metadata: dict[str, Any],
    langfuse_client: Any | None,
    langfuse_session_id: str | None,
    langfuse_user_id: str | None,
) -> list[dict[str, Any]]:
    rows = []
    langsmith_examples = to_langsmith_examples(examples)
    for index, example in enumerate(langsmith_examples, start=1):
        inputs = example["inputs"]
        outputs = generate_sql(
            tokenizer=tokenizer,
            model=model,
            inputs=inputs,
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens,
            no_system_prompt=no_system_prompt,
        )
        run = SimpleNamespace(outputs=outputs)
        reference = SimpleNamespace(inputs=inputs, outputs=example["outputs"])
        diagnosis = build_execution_diagnosis(run, reference, default_db_path)
        row = {
            "index": index,
            "inputs": inputs,
            "reference_outputs": example["outputs"],
            "outputs": outputs,
            "diagnosis": diagnosis,
            "metadata": metadata,
        }
        rows.append(row)
        try:
            trace_langfuse_row(
                langfuse_client=langfuse_client,
                row=row,
                metadata=metadata,
                max_new_tokens=max_new_tokens,
                langfuse_session_id=langfuse_session_id,
                langfuse_user_id=langfuse_user_id,
            )
        except Exception as error:
            print(f"Warning: failed to send Langfuse trace for example {index}: {error}")
        print(
            f"[{index}/{len(langsmith_examples)}] "
            f"match={int(diagnosis['unordered_match'])} "
            f"exec={int(diagnosis['pred_ok'])} "
            f"error={diagnosis['pred_error_type']} "
            f"{outputs['pred_sql'][:160]}"
        )

    write_local_matrix_jsonl(output_path, rows)
    csv_path = output_path.with_suffix(".csv")
    write_local_matrix_csv(csv_path, rows)
    print(f"Saved local matrix JSONL to {output_path}")
    print(f"Saved local matrix CSV to {csv_path}")
    if langfuse_client is not None:
        langfuse_client.flush()
        print("Flushed Langfuse traces.")
    return rows


def make_execution_evaluators(default_db_path: str):
    def result_match(run: Run, example: Example) -> dict[str, Any]:
        diagnosis = build_execution_diagnosis(run, example, default_db_path)

        return {
            "key": "result_match",
            "score": diagnosis["unordered_match"],
            "comment": compact_comment(diagnosis),
        }

    def ordered_result_match(run: Run, example: Example) -> dict[str, Any]:
        diagnosis = build_execution_diagnosis(run, example, default_db_path)
        return {
            "key": "ordered_result_match",
            "score": diagnosis["ordered_match"],
            "comment": compact_comment(diagnosis),
        }

    def pred_execution_ok(run: Run, example: Example) -> dict[str, Any]:
        diagnosis = build_execution_diagnosis(run, example, default_db_path)
        return {
            "key": "pred_execution_ok",
            "score": diagnosis["pred_ok"],
            "comment": compact_comment(diagnosis),
        }

    def gold_execution_ok(run: Run, example: Example) -> dict[str, Any]:
        diagnosis = build_execution_diagnosis(run, example, default_db_path)
        return {
            "key": "gold_execution_ok",
            "score": diagnosis["gold_ok"],
            "comment": compact_comment(diagnosis),
        }

    def pred_error_type(run: Run, example: Example) -> dict[str, Any]:
        diagnosis = build_execution_diagnosis(run, example, default_db_path)
        return {
            "key": "pred_error_type",
            "score": 1 if diagnosis["pred_ok"] else 0,
            "value": diagnosis["pred_error_type"],
            "comment": compact_comment(diagnosis),
        }

    def row_count_match(run: Run, example: Example) -> dict[str, Any]:
        diagnosis = build_execution_diagnosis(run, example, default_db_path)
        matched = (
            diagnosis["pred_ok"]
            and diagnosis["gold_ok"]
            and diagnosis["pred_row_count"] == diagnosis["gold_row_count"]
        )
        return {
            "key": "row_count_match",
            "score": matched,
            "comment": compact_comment(diagnosis),
        }

    return [
        result_match,
        ordered_result_match,
        pred_execution_ok,
        gold_execution_ok,
        pred_error_type,
        row_count_match,
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/eval/spider_dev_single_table_execution.jsonl"))
    parser.add_argument("--db", type=Path, default=Path("data/sql_demo/ecommerce.duckdb"))
    parser.add_argument("--prompts", type=Path, default=Path("configs/sql_prompts.yaml"))
    parser.add_argument("--prompt-version", default="v4")
    parser.add_argument(
        "--experiment-prefix",
        default=None,
        help="Optional LangSmith experiment name prefix. Defaults to nl2sql-{prompt-version}.",
    )
    parser.add_argument("--langsmith-dataset", default=DEFAULT_LANGSMITH_DATASET)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--adapter",
        default=None,
        help="Optional LoRA adapter path. If set, load the base model from --model and apply this adapter.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--no-system-prompt",
        action="store_true",
        help="Use only the user prompt during generation: Schema + Question -> SQL.",
    )
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Run prediction and execution evaluation locally without LangSmith.",
    )
    parser.add_argument(
        "--local-output",
        type=Path,
        default=DEFAULT_LOCAL_OUTPUT,
        help="Where to save the local JSONL matrix when --local-only is set.",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Optional cap for quick smoke tests.",
    )
    parser.add_argument(
        "--langfuse",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Send local execution eval traces and scores to Langfuse. Defaults to auto when credentials are set.",
    )
    parser.add_argument(
        "--langfuse-session-id",
        default=None,
        help="Optional Langfuse session id for grouping this experiment run.",
    )
    parser.add_argument(
        "--langfuse-dataset",
        default=DEFAULT_LANGFUSE_DATASET,
        help="Langfuse hosted dataset name used when --local-only and --langfuse are set.",
    )
    parser.add_argument(
        "--langfuse-run-name",
        default=None,
        help="Optional exact Langfuse dataset run name. Defaults to --langfuse-session-id if set.",
    )
    parser.add_argument(
        "--langfuse-max-concurrency",
        type=int,
        default=1,
        help="Maximum concurrency for Langfuse dataset experiments. Keep 1 for local HF models.",
    )
    parser.add_argument(
        "--langfuse-user-id",
        default=None,
        help="Optional Langfuse user id for this experiment run.",
    )
    args = parser.parse_args()

    examples = load_jsonl_examples(args.dataset)
    if args.max_examples is not None:
        examples = examples[: args.max_examples]
    prompt_config = load_prompt(args.prompts, args.prompt_version)
    langfuse_client = resolve_langfuse_client(args.langfuse)

    tokenizer_source = args.adapter or args.model
    print(f"Loading tokenizer: {tokenizer_source}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model: {args.model}")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype="auto",
        device_map="auto",
    )
    if args.adapter:
        print(f"Loading LoRA adapter: {args.adapter}")
        model = PeftModel.from_pretrained(base_model, args.adapter)
    else:
        model = base_model
    model.eval()

    run_metadata = {
        "model": args.model,
        "adapter": args.adapter,
        "prompt_version": args.prompt_version,
        "prompt_name": prompt_config.get("name"),
        "no_system_prompt": args.no_system_prompt,
    }

    if args.local_only:
        if langfuse_client is not None:
            run_langfuse_dataset_experiment(
                examples=examples,
                tokenizer=tokenizer,
                model=model,
                system_prompt=prompt_config["system"],
                max_new_tokens=args.max_new_tokens,
                no_system_prompt=args.no_system_prompt,
                default_db_path=str(args.db),
                output_path=args.local_output,
                metadata=run_metadata,
                langfuse_client=langfuse_client,
                dataset_name=args.langfuse_dataset,
                run_name=args.langfuse_run_name or args.langfuse_session_id,
                max_concurrency=args.langfuse_max_concurrency,
                source_path=args.dataset,
            )
            return 0

        run_local_experiment(
            examples=examples,
            tokenizer=tokenizer,
            model=model,
            system_prompt=prompt_config["system"],
            max_new_tokens=args.max_new_tokens,
            no_system_prompt=args.no_system_prompt,
            default_db_path=str(args.db),
            output_path=args.local_output,
            metadata=run_metadata,
            langfuse_client=langfuse_client,
            langfuse_session_id=args.langfuse_session_id,
            langfuse_user_id=args.langfuse_user_id,
        )
        return 0

    if langfuse_client is not None:
        print("Langfuse tracing is currently wired to --local-only execution eval.")

    client = Client()
    dataset_name = ensure_dataset(client, args.langsmith_dataset, examples)

    results = evaluate(
        make_predict_sql(
            tokenizer=tokenizer,
            model=model,
            system_prompt=prompt_config["system"],
            max_new_tokens=args.max_new_tokens,
            no_system_prompt=args.no_system_prompt,
        ),
        data=dataset_name,
        evaluators=make_execution_evaluators(str(args.db)),
        client=client,
        experiment_prefix=args.experiment_prefix or f"nl2sql-{args.prompt_version}",
        metadata=run_metadata,
        max_concurrency=0,
    )

    print(f"LangSmith experiment: {results.experiment_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
