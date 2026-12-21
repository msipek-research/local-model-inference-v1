"""Format evaluation results as Rich tables."""

from statistics import mean

from rich.console import Console
from rich.table import Table
from rich.text import Text

from run_results import METRICS


_PRIMARY_METRICS = tuple(
    (f"{group}\n{metric}", color)
    for group, color in (("Node", "cyan"), ("Edge", "magenta"))
    for metric in ("Precision", "Recall", "F1")
)
_SEMANTIC_METRICS = ("Semantic\nCorrectness", "Semantic\nCompleteness")
_SCORE_COLUMNS = (
    *METRICS[:len(_PRIMARY_METRICS)], "pipeline_ms", *METRICS[len(_PRIMARY_METRICS):],
)
_SCORE_NAMES = dict(zip(METRICS, (
    *(heading.replace("\n", " ") for heading, _ in _PRIMARY_METRICS),
    *(heading.replace("\n", " ") for heading in _SEMANTIC_METRICS),
), strict=True))
_COST_NAMES = {
    "pipeline_ms": "Pipeline time (ms)",
    "node_refinements": "Node refinements",
    "edge_refinements": "Edge refinements",
}
_SUMMARY_METRICS = {**_SCORE_NAMES, **_COST_NAMES}


def sample_table(reference_pipeline: str | None) -> Table:
    """Build the live per-sample table, optionally with a comparison column."""
    table = Table(expand=True, padding=(0, 0))
    table.add_column("Sample")
    if reference_pipeline is not None:
        table.add_column("Pipeline")
        table.caption = Text.assemble(
            f"Deltas from {reference_pipeline}  ", ("better", "green"), " / ", ("worse", "red"),
        )
    table.add_column("Nodes", justify="right")
    table.add_column("Edges", justify="right")
    for heading, color in _PRIMARY_METRICS:
        table.add_column(heading, justify="right", style=color, header_style=f"bold {color}")
    table.add_column("Time\n(ms)", justify="right")
    for heading in _SEMANTIC_METRICS:
        table.add_column(heading, justify="right")
    return table


def add_sample_row(
    table: Table,
    label: Text,
    result: dict,
    *,
    pipeline_name: str | None,
    reference: dict,
    end_section: bool,
) -> None:
    """Append one pipeline result with deltas wherever the reference has a value."""
    cells: list[str | Text] = [label]
    if pipeline_name is not None:
        cells.append(Text(pipeline_name))
    cells.extend(str(result.get(key, "")) for key in ("reference_nodes", "reference_edges"))
    cells.extend(_score_cell(result, reference, key) for key in _SCORE_COLUMNS)
    table.add_row(*cells, end_section=end_section)


def print_summary(console: Console, results: list[dict]) -> None:
    """Show the range and mean for the available values in a single run."""
    summary = Table(
        title="Run summary",
        caption="Scores use reported rows. Time and refinements include failed pipeline attempts.",
    )
    summary.add_column("Metric")
    for heading in ("Min", "Max", "Average"):
        summary.add_column(heading, justify="right")
    for key, name in _SUMMARY_METRICS.items():
        summary.add_row(name, *_statistics(results, key))
    console.print(summary)


def print_comparison(console: Console, pipeline_names: list[str], histories: list[list[dict]]) -> None:
    """Compare each pipeline with the last one using aligned sample histories."""
    summary = Table(
        title="Run comparison",
        caption="Min / max / average use all available values per pipeline. "
                "Mean delta uses samples with a value from both pipelines.",
    )
    summary.add_column("Metric")
    for name in pipeline_names[:-1]:
        summary.add_column(name, justify="right")
    summary.add_column(f"{pipeline_names[-1]} (reference)", justify="right")

    reference_rows = histories[-1]
    for key, name in _SUMMARY_METRICS.items():
        cells = [_comparison_cell(rows, reference_rows, key) for rows in histories[:-1]]
        summary.add_row(name, *cells, " / ".join(_statistics(reference_rows, key)))
    console.print(summary)


def _statistics(rows: list[dict], key: str) -> tuple[str, ...]:
    values = [row[key] for row in rows if key in row]
    if not values:
        return "—", "—", "—"
    return tuple(f"{value:.3f}" for value in (min(values), max(values), mean(values)))


def _comparison_cell(rows: list[dict], reference_rows: list[dict], key: str) -> Text:
    cell = Text(" / ".join(_statistics(rows, key)))
    differences = [
        row[key] - reference[key]
        for row, reference in zip(rows, reference_rows, strict=True)
        if key in row and key in reference
    ]
    cell.append("\n")
    if differences:
        cell.append_text(_delta(mean(differences), key))
        cell.append(f" ({len(differences)} paired)", style="dim")
    else:
        cell.append("— (0 paired)", style="dim")
    return cell


def _score_cell(result: dict, reference: dict, key: str) -> Text:
    if key not in result:
        return Text("—")
    cell = Text(f"{result[key]:.3f}")
    if key in reference:
        cell.append("\n")
        cell.append_text(_delta(result[key] - reference[key], key))
    return cell


def _delta(value: float, key: str) -> Text:
    if round(value, 3) == 0:
        return Text("0.000", style="dim")
    favorable = (value < 0) if key in _COST_NAMES else (value > 0)
    return Text(f"{value:+.3f}", style="bold green" if favorable else "bold red")
