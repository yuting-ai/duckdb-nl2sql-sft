from __future__ import annotations

import argparse
import csv
import json
import os
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langsmith import Client as LangSmithClient
from openai import OpenAI


DEFAULT_OUTPUT = Path("outputs/eval/langsmith_judge_results.jsonl")
DEFAULT_MODEL = "gpt-4o-mini"
JUDGE_KEY_PREFIX = "llm_judge"

ERROR_TYPES = [
    "correct",
    "wrong_projection",
    "wrong_filter",
    "wrong_aggregation",
    "wrong_grouping",
    "wrong_order_or_limit",
    "wrong_literal_value",
    "schema_grounding_error",
    "unsupported_or_invalid_sql",
    "other_semantic_error",
]


SYSTEM_PROMPT = """You are a strict DuckDB NL2SQL evaluator.

You judge whether a predicted SQL query is semantically correct for the user's question.

Do not judge formatting style, capitalization, harmless aliases, or equivalent SQL rewrites.
Focus on whether the predicted SQL would answer the same question as the gold SQL.

Return only a JSON object with this exact shape:
{
  "judge_correct": true or false,
  "judge_error_type": one of the allowed labels,
  "severity": "none" | "minor" | "major",
  "explanation": "short explanation"
}

Allowed judge_error_type labels:
correct
wrong_projection
wrong_filter
wrong_aggregation
wrong_grouping
wrong_order_or_limit
wrong_literal_value
schema_grounding_error
unsupported_or_invalid_sql
other_semantic_error
"""


def load_json_cell(value: str | None) -> Any:
    if not value:
        return {}
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return {}


def nested_get(value: dict[str, Any], *keys: str) -> Any:
    current: Any = value
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def unwrap_inputs(value: dict[str, Any]) -> dict[str, Any]:
    nested = value.get("inputs")
    if isinstance(nested, dict):
        return nested
    return value


def extract_row(row: dict[str, str], row_number: int) -> dict[str, Any]:
    inputs_raw = load_json_cell(row.get("inputs"))
    outputs_raw = load_json_cell(row.get("outputs"))
    reference_raw = load_json_cell(row.get("reference_outputs"))
    run_raw = load_json_cell(row.get("run"))

    inputs = unwrap_inputs(inputs_raw if isinstance(inputs_raw, dict) else {})
    outputs = outputs_raw if isinstance(outputs_raw, dict) else {}
    reference = reference_raw if isinstance(reference_raw, dict) else {}
    run = run_raw if isinstance(run_raw, dict) else {}

    run_id = run.get("id") or row.get("run_id") or row.get("id")
    question = inputs.get("question") or nested_get(inputs_raw, "inputs", "question")
    user_prompt = inputs.get("user_prompt") or nested_get(inputs_raw, "inputs", "user_prompt")
    pred_sql = outputs.get("pred_sql") or nested_get(outputs, "outputs", "pred_sql")
    gold_sql = reference.get("gold_sql") or nested_get(reference, "outputs", "gold_sql")

    missing = [
        name
        for name, value in {
            "run_id": run_id,
            "question": question,
            "user_prompt": user_prompt,
            "pred_sql": pred_sql,
            "gold_sql": gold_sql,
        }.items()
        if not value
    ]
    if missing:
        raise ValueError(f"CSV row {row_number} is missing required fields: {', '.join(missing)}")

    return {
        "row_number": row_number,
        "run_id": run_id,
        "question": question,
        "user_prompt": user_prompt,
        "pred_sql": pred_sql,
        "gold_sql": gold_sql,
    }


def load_rows(path: Path, limit: int | None) -> list[dict[str, Any]]:
    extracted = []
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row_number, row in enumerate(reader, start=1):
            extracted.append(extract_row(row, row_number))
            if limit is not None and len(extracted) >= limit:
                break
    return extracted


def build_user_prompt(row: dict[str, Any]) -> str:
    return f"""Question:
{row["question"]}

Schema and original user prompt:
{row["user_prompt"]}

Gold SQL:
{row["gold_sql"]}

Predicted SQL:
{row["pred_sql"]}

Classify the predicted SQL.
"""


def parse_judge_json(text: str) -> dict[str, Any]:
    try:
        result = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"Judge did not return valid JSON: {text}") from error

    judge_error_type = result.get("judge_error_type")
    if judge_error_type not in ERROR_TYPES:
        result["judge_error_type"] = "other_semantic_error"

    result["judge_correct"] = bool(result.get("judge_correct"))
    if result["judge_correct"]:
        result["judge_error_type"] = "correct"
        result["severity"] = "none"
    else:
        result["severity"] = result.get("severity") if result.get("severity") in {"minor", "major"} else "major"

    result["explanation"] = str(result.get("explanation", "")).strip()
    return result


def judge_row(client: OpenAI, model: str, row: dict[str, Any]) -> dict[str, Any]:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(row)},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content or "{}"
    return parse_judge_json(content)


def feedback_id(run_id: str, key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{run_id}:{key}"))


def upsert_feedback(
    client: LangSmithClient,
    *,
    run_id: str,
    key: str,
    score: bool | float | int | None = None,
    value: str | bool | dict[str, Any] | None = None,
    comment: str | None = None,
) -> None:
    current_feedback_id = feedback_id(run_id, key)
    try:
        client.read_feedback(current_feedback_id)
    except Exception:
        client.create_feedback(
            run_id=run_id,
            key=key,
            score=score,
            value=value,
            comment=comment,
            feedback_id=current_feedback_id,
        )
        return

    client.update_feedback(
        feedback_id=current_feedback_id,
        score=score,
        value=value,
        comment=comment,
    )


def upload_feedback(client: LangSmithClient, row: dict[str, Any], judge: dict[str, Any]) -> None:
    comment = json.dumps(
        {
            "judge_error_type": judge["judge_error_type"],
            "severity": judge["severity"],
            "explanation": judge["explanation"],
        },
        ensure_ascii=False,
    )
    run_id = row["run_id"]

    upsert_feedback(
        client,
        run_id=run_id,
        key=f"{JUDGE_KEY_PREFIX}.correct",
        score=judge["judge_correct"],
        value="correct" if judge["judge_correct"] else "incorrect",
        comment=comment,
    )
    upsert_feedback(
        client,
        run_id=run_id,
        key=f"{JUDGE_KEY_PREFIX}.error_type",
        value=judge["judge_error_type"],
        comment=comment,
    )
    upsert_feedback(
        client,
        run_id=run_id,
        key=f"{JUDGE_KEY_PREFIX}.severity",
        value=judge["severity"],
        comment=comment,
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_judged_rows(path: Path, limit: int | None) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [
                key
                for key in ("run_id", "question", "pred_sql", "gold_sql", "judge")
                if key not in row
            ]
            if missing:
                raise ValueError(f"{path}:{line_number} is missing required fields: {', '.join(missing)}")
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def upload_existing_judged_rows(path: Path, limit: int | None) -> None:
    rows = load_judged_rows(path, limit)
    client = LangSmithClient()
    print(f"Loaded {len(rows)} judged rows from {path}")
    print("Uploading scalar feedback values; existing feedback with the same ids will be updated.")
    for index, row in enumerate(rows, start=1):
        upload_feedback(client, row, row["judge"])
        judge = row["judge"]
        print(
            f"[{index}/{len(rows)}] uploaded "
            f"run_id={row['run_id']} "
            f"correct={judge['judge_correct']} "
            f"type={judge['judge_error_type']}"
        )
    print("Uploaded existing judge feedback to LangSmith.")


def main() -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Backfill LLM-as-judge feedback onto existing LangSmith runs.")
    parser.add_argument("--input", type=Path, default=None, help="LangSmith experiment CSV export.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Local JSONL judge result output.")
    parser.add_argument(
        "--upload-existing",
        type=Path,
        default=None,
        help="Upload an existing judge JSONL file to LangSmith without calling the judge model.",
    )
    parser.add_argument("--model", default=os.getenv("JUDGE_MODEL", DEFAULT_MODEL), help="Judge model name for the OpenAI-compatible API.")
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"), help="Optional OpenAI-compatible base URL.")
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit for testing.")
    parser.add_argument("--dry-run", action="store_true", help="Parse CSV and print sample rows without calling the judge model.")
    parser.add_argument("--upload", action="store_true", help="Upload judge feedback to LangSmith runs.")
    args = parser.parse_args()

    if args.upload_existing is not None:
        upload_existing_judged_rows(args.upload_existing, args.limit)
        return 0

    if args.input is None:
        parser.error("--input is required unless --upload-existing is set.")

    rows = load_rows(args.input, args.limit)
    print(f"Loaded {len(rows)} rows from {args.input}")

    if args.dry_run:
        preview = rows[:3]
        for row in preview:
            print(json.dumps({key: row[key] for key in ("row_number", "run_id", "question")}, ensure_ascii=False))
        return 0

    openai_kwargs = {}
    if args.base_url:
        openai_kwargs["base_url"] = args.base_url
    judge_client = OpenAI(**openai_kwargs)
    langsmith_client = LangSmithClient() if args.upload else None

    judged_rows = []
    for index, row in enumerate(rows, start=1):
        judge = judge_row(judge_client, args.model, row)
        result = {
            "index": index,
            "run_id": row["run_id"],
            "question": row["question"],
            "pred_sql": row["pred_sql"],
            "gold_sql": row["gold_sql"],
            "judge": judge,
        }
        judged_rows.append(result)
        print(
            f"[{index}/{len(rows)}] "
            f"correct={judge['judge_correct']} "
            f"type={judge['judge_error_type']} "
            f"severity={judge['severity']}"
        )
        if langsmith_client is not None:
            upload_feedback(langsmith_client, row, judge)

    write_jsonl(args.output, judged_rows)
    print(f"Saved judge results to {args.output}")
    if args.upload:
        print("Uploaded judge feedback to LangSmith.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
