"""Formats eval metrics as a markdown table."""

from typing import Any


def _fmt(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def metrics_to_markdown(title: str, metrics: dict[str, Any]) -> str:
    lines = [f"### {title}", "", "| Metric | Value |", "| --- | --- |"]
    for name, value in metrics.items():
        lines.append(f"| {name} | {_fmt(value)} |")
    return "\n".join(lines)
