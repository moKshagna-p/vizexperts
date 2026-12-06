from vizexperts.benchmark import summarize


def test_summary_exposes_false_presence_and_review_separately():
    trials = [
        {
            "parts": [
                {"expected": "missing", "predicted": "present"},
                {"expected": "missing", "predicted": "uncertain"},
                {"expected": "missing", "predicted": "missing"},
                {"expected": "present", "predicted": "missing"},
                {"expected": "present", "predicted": "present"},
            ]
        }
    ]
    result = summarize(trials)
    assert result == {
        "total": 5,
        "correct": 2,
        "decided": 4,
        "missing_total": 3,
        "missing_found": 1,
        "false_missing": 1,
        "false_present": 1,
        "review": 1,
    }
