from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_INPUT = Path("outputs/eval/final_matrix.csv")


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def as_bool(row: dict[str, str], key: str) -> bool:
    return row.get(key, "").strip() in {"1", "true", "True"}


def as_int(row: dict[str, str], key: str) -> int:
    value = row.get(key, "").strip()
    return int(value) if value else 0


def ratio(count: int, total: int) -> str:
    if total == 0:
        return "0/0 = 0.000"
    return f"{count}/{total} = {count / total:.3f}"


def metric_summary(rows: list[dict[str, str]]) -> list[tuple[str, int, str]]:
    total = len(rows)
    metrics = [
        "result_match",
        "ordered_result_match",
        "pred_execution_ok",
        "gold_execution_ok",
        "row_count_match",
    ]
    return [
        (metric, sum(as_bool(row, metric) for row in rows), ratio(sum(as_bool(row, metric) for row in rows), total))
        for metric in metrics
    ]


def error_type_counts(rows: list[dict[str, str]]) -> Counter[str]:
    failures = [row for row in rows if not as_bool(row, "result_match")]
    return Counter(row.get("pred_error_type", "unknown") or "unknown" for row in failures)


def failure_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [row for row in rows if not as_bool(row, "result_match")]


def truncate(text: str, limit: int) -> str:
    text = (text or "").replace("\n", " ").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def build_report(rows: list[dict[str, str]], *, input_path: Path, max_failures: int) -> str:
    total = len(rows)
    failures = failure_rows(rows)
    lines: list[str] = []

    lines.append(f"Local Eval Matrix: {input_path}")
    lines.append(f"Total rows: {total}")
    lines.append("")
    lines.append("Metrics")
    lines.append("-------")
    for metric, count, formatted_ratio in metric_summary(rows):
        lines.append(f"{metric}: {formatted_ratio}")

    lines.append("")
    lines.append("Failure Error Types")
    lines.append("-------------------")
    error_counts = error_type_counts(rows)
    if error_counts:
        for error_type, count in error_counts.most_common():
            lines.append(f"{error_type}: {ratio(count, len(failures))}")
    else:
        lines.append("No failed rows.")

    lines.append("")
    lines.append("Failure Row Count Patterns")
    lines.append("--------------------------")
    row_count_patterns = Counter(
        (
            row.get("pred_row_count", ""),
            row.get("gold_row_count", ""),
            row.get("pred_error_type", ""),
        )
        for row in failures
    )
    if row_count_patterns:
        for (pred_count, gold_count, error_type), count in row_count_patterns.most_common(10):
            lines.append(
                f"pred_rows={pred_count or '?'} gold_rows={gold_count or '?'} "
                f"error={error_type or 'unknown'}: {count}"
            )
    else:
        lines.append("No failed rows.")

    lines.append("")
    lines.append(f"Failed Examples (first {min(max_failures, len(failures))})")
    lines.append("----------------------------------------")
    if not failures:
        lines.append("No failed rows.")
    else:
        for row in failures[:max_failures]:
            index = row.get("index", "?")
            question = truncate(row.get("question", ""), 140)
            pred_sql = truncate(row.get("pred_sql", ""), 180)
            gold_sql = truncate(row.get("gold_sql", ""), 180)
            pred_error = truncate(row.get("pred_error", ""), 180)
            lines.append(f"[{index}] {question}")
            lines.append(f"  error_type: {row.get('pred_error_type', '') or 'none'}")
            lines.append(
                f"  result_match={row.get('result_match')} "
                f"exec={row.get('pred_execution_ok')} "
                f"row_count_match={row.get('row_count_match')} "
                f"pred_rows={row.get('pred_row_count')} "
                f"gold_rows={row.get('gold_row_count')}"
            )
            lines.append(f"  pred_sql: {pred_sql}")
            lines.append(f"  gold_sql: {gold_sql}")
            if pred_error:
                lines.append(f"  pred_error: {pred_error}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_failure_csv(path: Path, rows: list[dict[str, str]]) -> None:
    failures = failure_rows(rows)
    if not failures:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=failures[0].keys())
        writer.writeheader()
        writer.writerows(failures)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--max-failures", type=int, default=20)
    parser.add_argument(
        "--report-output",
        type=Path,
        default=None,
        help="Optional path to save the text report.",
    )
    parser.add_argument(
        "--failure-output",
        type=Path,
        default=None,
        help="Optional path to save failed rows as CSV.",
    )
    args = parser.parse_args()

    rows = load_rows(args.input)
    report = build_report(rows, input_path=args.input, max_failures=args.max_failures)
    print(report)

    if args.report_output:
        args.report_output.parent.mkdir(parents=True, exist_ok=True)
        args.report_output.write_text(report, encoding="utf-8")
        print(f"Saved report to {args.report_output}")

    if args.failure_output:
        write_failure_csv(args.failure_output, rows)
        print(f"Saved failed rows to {args.failure_output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
