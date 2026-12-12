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


def comparison_markdown(
    baseline: dict[str, Any],
    agent: dict[str, Any],
    *,
    left_label: str = "baseline",
    right_label: str = "agent",
) -> str:
    keys = list(dict.fromkeys([*baseline.keys(), *agent.keys()]))
    lines = [
        f"### {left_label} vs {right_label}",
        "",
        f"| Metric | {left_label} | {right_label} |",
        "| --- | --- | --- |",
    ]
    for key in keys:
        lines.append(f"| {key} | {_fmt(baseline.get(key))} | {_fmt(agent.get(key))} |")
    return "\n".join(lines)
