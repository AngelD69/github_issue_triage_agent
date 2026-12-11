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


def comparison_markdown(baseline: dict[str, Any], agent: dict[str, Any]) -> str:
    keys = list(dict.fromkeys([*baseline.keys(), *agent.keys()]))
    lines = ["### baseline vs agent", "", "| Metric | baseline | agent |", "| --- | --- | --- |"]
    for key in keys:
        lines.append(f"| {key} | {_fmt(baseline.get(key))} | {_fmt(agent.get(key))} |")
    return "\n".join(lines)
