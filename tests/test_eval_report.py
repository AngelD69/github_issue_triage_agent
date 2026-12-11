from eval.report import metrics_to_markdown


def test_metrics_to_markdown_renders_table_with_na_for_none():
    md = metrics_to_markdown("baseline", {"accuracy": 0.6667, "duplicate_precision": None})

    assert "### baseline" in md
    assert "| accuracy | 0.667 |" in md
    assert "| duplicate_precision | N/A |" in md
