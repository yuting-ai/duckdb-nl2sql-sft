from __future__ import annotations

import argparse
import html
from pathlib import Path
from typing import Any

import pandas as pd

try:
    import gradio as gr
except ImportError as error:
    raise SystemExit(
        "Gradio is not installed. Install it in your active environment with: pip install gradio"
    ) from error


DEFAULT_INPUT = Path("outputs/eval/final_matrix.csv")
MATRIX_METRIC_COLUMNS = [
    "gold_execution_ok",
    "ordered_result_match",
    "pred_execution_ok",
    "row_count_match",
    "result_match",
]
MATRIX_CSS = """
.matrix-wrap {
  border: 1px solid #d9e1ec;
  border-radius: 8px;
  overflow: auto;
  max-height: 560px;
  background: white;
}
.matrix-table {
  border-collapse: separate;
  border-spacing: 0;
  min-width: 1480px;
  width: 100%;
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-size: 13px;
  color: #182235;
}
.matrix-table th {
  position: sticky;
  top: 0;
  z-index: 2;
  text-align: left;
  background: #f3f6fa;
  border-bottom: 1px solid #d9e1ec;
  border-right: 1px solid #e3e9f2;
  padding: 10px 12px;
  font-weight: 700;
  vertical-align: top;
}
.matrix-table td {
  border-bottom: 1px solid #e6ebf2;
  border-right: 1px solid #edf1f6;
  padding: 9px 12px;
  vertical-align: top;
}
.matrix-table tr:hover td {
  background: #f8fafc;
}
.matrix-col-index {
  width: 52px;
  text-align: right;
  color: #536276;
}
.matrix-col-text {
  min-width: 280px;
  max-width: 360px;
}
.matrix-col-sql {
  min-width: 360px;
  max-width: 460px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
}
.matrix-col-metric {
  min-width: 150px;
  font-variant-numeric: tabular-nums;
  font-weight: 700;
}
.matrix-pass {
  background: #d9f8e5;
  color: #0f8a46;
}
.matrix-fail {
  background: #fde2df;
  color: #dc2626;
}
.matrix-muted {
  background: #f8fafc;
  color: #64748b;
}
.matrix-header-sub {
  display: block;
  margin-top: 4px;
  font-size: 11px;
  color: #64748b;
  font-weight: 600;
}
.matrix-snippet {
  display: -webkit-box;
  -webkit-line-clamp: 3;
  -webkit-box-orient: vertical;
  overflow: hidden;
  line-height: 1.35;
}
.matrix-error {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
  font-size: 12px;
}
"""


def load_matrix(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Matrix CSV not found: {path}")

    df = pd.read_csv(path).fillna("")
    for column in [
        "result_match",
        "ordered_result_match",
        "pred_execution_ok",
        "gold_execution_ok",
        "row_count_match",
        "pred_row_count",
        "gold_row_count",
    ]:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0).astype(int)
    if "index" in df.columns:
        df["index"] = pd.to_numeric(df["index"], errors="coerce").fillna(0).astype(int)
    return df


def ratio(series: pd.Series) -> str:
    total = len(series)
    if total == 0:
        return "0/0 = 0.000"
    count = int(series.sum())
    return f"{count}/{total} = {count / total:.3f}"


def build_summary(df: pd.DataFrame) -> str:
    lines = [f"### Summary", f"Total rows: **{len(df)}**", ""]
    for column in [
        "result_match",
        "ordered_result_match",
        "pred_execution_ok",
        "gold_execution_ok",
        "row_count_match",
    ]:
        if column in df.columns:
            lines.append(f"- `{column}`: **{ratio(df[column])}**")
    return "\n".join(lines)


def detect_error_column(df: pd.DataFrame) -> str | None:
    exact_candidates = [
        "pred_error_type",
        "error_type",
        "failure_type",
        "eval_error_type",
        "error",
    ]
    for candidate in exact_candidates:
        if candidate in df.columns:
            return candidate

    for column in df.columns:
        normalized = column.lower().replace(" ", "_")
        if "error" in normalized and "type" in normalized:
            return column

    for column in df.columns:
        normalized = column.lower().replace(" ", "_")
        if "error" in normalized:
            return column

    return None


def error_counts(df: pd.DataFrame, error_column: str | None) -> pd.DataFrame:
    if not error_column or error_column not in df.columns or "result_match" not in df.columns:
        return pd.DataFrame(columns=["error_value", "count", "share_of_failures"])

    failed = df[df["result_match"] == 0]
    if failed.empty:
        return pd.DataFrame(columns=["error_value", "count", "share_of_failures"])

    counts = failed[error_column].replace("", "unknown").value_counts().reset_index()
    counts.columns = ["error_value", "count"]
    counts["share_of_failures"] = counts["count"].apply(lambda value: f"{value / len(failed):.3f}")
    return counts


def metric_average(df: pd.DataFrame, column: str) -> str:
    if column not in df.columns or df.empty:
        return ""
    return f"{df[column].mean():.2f} AVG"


def html_snippet(value: Any, limit: int = 260) -> str:
    text = str(value or "").replace("\n", " ").strip()
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return html.escape(text)


def metric_cell(value: Any) -> str:
    try:
        numeric = int(value)
    except (TypeError, ValueError):
        numeric = 0
    class_name = "matrix-pass" if numeric == 1 else "matrix-fail"
    return f'<td class="matrix-col-metric {class_name}">{numeric:.2f}</td>'


def render_matrix_html(df: pd.DataFrame, error_column: str | None, max_rows: int = 200) -> str:
    columns = [column for column in MATRIX_METRIC_COLUMNS if column in df.columns]
    visible = df.head(max_rows)

    headers = [
        '<th class="matrix-col-index">#</th>',
        '<th class="matrix-col-text">Inputs</th>',
        '<th class="matrix-col-sql">Reference Outputs</th>',
        '<th class="matrix-col-sql">Outputs</th>',
    ]
    for column in columns:
        headers.append(
            f'<th class="matrix-col-metric">{html.escape(column)}'
            f'<span class="matrix-header-sub">{metric_average(df, column)}</span></th>'
        )
    if error_column:
        headers.append(f'<th class="matrix-col-metric">{html.escape(error_column)}</th>')

    rows = []
    for _, row in visible.iterrows():
        index = html.escape(str(row.get("index", "")))
        question = html_snippet(row.get("question", ""))
        gold_sql = html_snippet(row.get("gold_sql", ""), 340)
        pred_sql = html_snippet(row.get("pred_sql", ""), 340)
        error_value = html.escape(str(row.get(error_column, "") or "none")) if error_column else ""
        error_class = "matrix-muted" if error_value == "none" else "matrix-fail"

        cells = [
            f'<td class="matrix-col-index">{index}</td>',
            f'<td class="matrix-col-text"><div class="matrix-snippet">{question}</div></td>',
            f'<td class="matrix-col-sql"><div class="matrix-snippet">{gold_sql}</div></td>',
            f'<td class="matrix-col-sql"><div class="matrix-snippet">{pred_sql}</div></td>',
        ]
        cells.extend(metric_cell(row.get(column, 0)) for column in columns)
        if error_column:
            cells.append(f'<td class="matrix-col-metric matrix-error {error_class}">{error_value}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")

    if len(df) > max_rows:
        rows.append(
            '<tr><td colspan="10" class="matrix-muted">'
            f"Showing first {max_rows} of {len(df)} filtered rows. Use filters to narrow the table."
            "</td></tr>"
        )

    return (
        '<div class="matrix-wrap"><table class="matrix-table">'
        "<thead><tr>"
        + "".join(headers)
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def available_error_types(df: pd.DataFrame, error_column: str | None) -> list[str]:
    if not error_column or error_column not in df.columns:
        return []
    values = sorted(value for value in df[error_column].astype(str).unique() if value)
    return values


def filter_rows(
    df: pd.DataFrame,
    status: str,
    error_types: list[str],
    search: str,
    error_column: str | None,
) -> pd.DataFrame:
    filtered = df.copy()

    if status == "Failed only" and "result_match" in filtered.columns:
        filtered = filtered[filtered["result_match"] == 0]
    elif status == "Succeeded only" and "result_match" in filtered.columns:
        filtered = filtered[filtered["result_match"] == 1]
    elif status == "Executable mismatches" and {"result_match", "pred_execution_ok"}.issubset(filtered.columns):
        filtered = filtered[(filtered["result_match"] == 0) & (filtered["pred_execution_ok"] == 1)]
    elif status == "Execution failures" and "pred_execution_ok" in filtered.columns:
        filtered = filtered[filtered["pred_execution_ok"] == 0]

    if error_types and error_column and error_column in filtered.columns:
        filtered = filtered[filtered[error_column].isin(error_types)]

    search = search.strip().lower()
    if search:
        searchable_columns = [
            column
            for column in ["question", "pred_sql", "gold_sql", "pred_error", "db_path", error_column]
            if column in filtered.columns
        ]
        mask = pd.Series(False, index=filtered.index)
        for column in searchable_columns:
            mask = mask | filtered[column].astype(str).str.lower().str.contains(search, regex=False)
        filtered = filtered[mask]

    return filtered.reset_index(drop=True)


def first_row_index(df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    if "index" in df.columns:
        return int(df.iloc[0].get("index", 0) or 0)
    return 0


def row_detail(df: pd.DataFrame, inspect_index: int | float | None, error_column: str | None) -> tuple[str, str, str, str]:
    if df.empty:
        return "No rows to display.", "", "", ""

    try:
        selected_index = int(inspect_index or first_row_index(df))
    except ValueError:
        selected_index = first_row_index(df)

    if "index" in df.columns and selected_index in set(df["index"].astype(int).tolist()):
        position = int(df.index[df["index"].astype(int) == selected_index][0])
    else:
        position = 0
    row = df.iloc[position].to_dict()

    meta = [
        f"### #{row.get('index', '?')}",
        f"**Question:** {row.get('question', '')}",
    ]
    return (
        "\n".join(meta),
        str(row.get("pred_sql", "")),
        str(row.get("gold_sql", "")),
        str(row.get("pred_error", "")),
    )


def make_filter_handler(source_df: pd.DataFrame, error_column: str | None):
    def apply_filters(status: str, error_types: list[str], search: str):
        filtered = filter_rows(source_df, status, error_types, search, error_column)
        return (
            build_summary(filtered),
            error_counts(filtered, error_column),
            render_matrix_html(filtered, error_column),
            filtered,
        )

    return apply_filters


def make_inspect_handler(error_column: str | None):
    def inspect_row(filtered: pd.DataFrame, inspect_index: int | float | None):
        return row_detail(filtered, inspect_index, error_column)

    return inspect_row


def build_dashboard(input_path: Path) -> gr.Blocks:
    source_df = load_matrix(input_path)
    error_column = detect_error_column(source_df)
    initial_df = filter_rows(source_df, "All", [], "", error_column)

    with gr.Blocks(title="Local SQL Eval Dashboard", css=MATRIX_CSS) as app:
        gr.Markdown(f"# Local SQL Eval Dashboard\n\n`{input_path}`")
        filtered_state = gr.State(initial_df)

        with gr.Row():
            status = gr.Dropdown(
                choices=["All", "Failed only", "Succeeded only", "Executable mismatches", "Execution failures"],
                value="All",
                label="Status",
            )
            error_types = gr.CheckboxGroup(
                choices=available_error_types(source_df, error_column),
                value=[],
                label=error_column or "error type",
            )
            search = gr.Textbox(label="Search", placeholder="question / SQL / error / db_path")

        with gr.Row():
            summary = gr.Markdown(build_summary(initial_df))
            error_table = gr.Dataframe(
                value=error_counts(initial_df, error_column),
                label="Failure Error Types",
                interactive=False,
                wrap=True,
            )

        matrix_view = gr.HTML(render_matrix_html(initial_df, error_column))

        apply_filters = make_filter_handler(source_df, error_column)
        filter_inputs = [status, error_types, search]
        filter_outputs = [
            summary,
            error_table,
            matrix_view,
            filtered_state,
        ]
        for component in filter_inputs:
            component.change(apply_filters, inputs=filter_inputs, outputs=filter_outputs)

    return app


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    app = build_dashboard(args.input)
    app.launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
