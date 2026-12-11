from eval.labeling import category_from_labels, detect_duplicate, should_exclude

from triage_agent.schemas import IssueCategory


def test_should_exclude_rejected_ai_label():
    assert should_exclude(["rejected AI"]) is True
    assert should_exclude(["bug"]) is False


def test_category_from_labels_maps_known_keywords():
    assert category_from_labels(["bug"]) == IssueCategory.BUG
    assert category_from_labels(["enhancement"]) == IssueCategory.FEATURE
    assert category_from_labels(["question"]) == IssueCategory.QUESTION
    assert category_from_labels(["duplicate"]) == IssueCategory.DUPLICATE


def test_category_from_labels_defaults_to_other():
    assert category_from_labels([]) == IssueCategory.OTHER
    assert category_from_labels(["windows"]) == IssueCategory.OTHER


def test_detect_duplicate_from_label_alone():
    is_dup, duplicate_of = detect_duplicate(["duplicate"], "see also #10 maybe")
    assert is_dup is True
    assert duplicate_of is None


def test_detect_duplicate_from_text_reference():
    is_dup, duplicate_of = detect_duplicate([], "This is a duplicate of #42, closing.")
    assert is_dup is True
    assert duplicate_of == 42


def test_detect_duplicate_false_when_no_signal():
    is_dup, duplicate_of = detect_duplicate(["bug"], "normal bug report text")
    assert is_dup is False
    assert duplicate_of is None
