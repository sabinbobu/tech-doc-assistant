from unittest.mock import patch

from evaluation import injection


def test_provider_error_is_redacted_before_it_is_stored():
    error = RuntimeError("429 per-day {'user_id': 'user_2SECRET99'}")
    with patch.object(injection, "call_llm_with_usage", side_effect=error):
        trial = injection.run_trial(injection.CASES[0], "lookup")

    assert "SECRET" not in trial["error"]
    assert trial["error"].startswith("RuntimeError: 429")


def test_report_carries_the_run_metadata():
    meta = injection.build_report("label", [], missing=0)["metadata"]

    assert meta["split"] == "injection"
    assert meta["n_questions"] == len(injection.CASES)
