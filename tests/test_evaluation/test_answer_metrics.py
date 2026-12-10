import math

import pytest

from evaluation.answer_metrics import (
    abstention_scores,
    bootstrap_ci,
    citation_correctness,
    says_not_covered,
)


def _src(page, text, doc="ds.pdf"):
    return {"source_filename": doc, "page_number": page, "text": text}


class TestAbstentionScores:
    def test_abstaining_is_the_positive_class(self):
        # (answerable, has_answer): 1 TP, 1 FP, 1 FN, 1 TN
        pairs = [(False, False), (True, False), (False, True), (True, True)]
        assert abstention_scores(pairs) == {"precision": 0.5, "recall": 0.5, "f1": 0.5}

    def test_zero_denominators_score_zero(self):
        assert abstention_scores([(True, True)]) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


class TestCitationCorrectness:
    def test_value_on_cited_page(self):
        answer = "The maximum supply is 28 V [Source: ds.pdf, page 7]."
        assert citation_correctness(answer, [_src(7, "Supply voltage max 28 V")]) == 1.0

    def test_value_missing_from_cited_page(self):
        answer = "The maximum supply is 40 V [Source: ds.pdf, page 7]."
        assert citation_correctness(answer, [_src(7, "Supply voltage max 28 V")]) == 0.0

    def test_cited_page_not_in_sources(self):
        answer = "It has two channels [Source: ds.pdf, page 99]."
        assert citation_correctness(answer, [_src(7, "two channels")]) == 0.0

    def test_cited_document_not_in_sources(self):
        answer = "Two channels [Source: other.pdf, page 7]."
        assert citation_correctness(answer, [_src(7, "two channels")]) == 0.0

    def test_mean_over_citations(self):
        answer = (
            "Supply is 28 V [Source: ds.pdf, page 7]. "
            "Resistance is 2.7 kΩ [Source: ds.pdf, page 8]."
        )
        sources = [_src(7, "28 V"), _src(8, "1.2 kΩ")]
        assert citation_correctness(answer, sources) == 0.5

    def test_number_must_match_whole(self):
        answer = "Supply is 8 V [Source: ds.pdf, page 7]."
        assert citation_correctness(answer, [_src(7, "28 V and 8.5 V")]) == 0.0

    def test_table_layout_separates_number_and_unit(self):
        answer = "Supply is 28 V [Source: ds.pdf, page 7]."
        assert citation_correctness(answer, [_src(7, "VS\n6\n28\nV")]) == 1.0

    def test_quoted_string(self):
        sources = [_src(23, "Guidelines are Mandatory, Required or\nAdvisory.")]
        good = 'It is "required or advisory" [Source: ds.pdf, page 23].'
        bad = 'It is "optional" [Source: ds.pdf, page 23].'
        assert citation_correctness(good, sources) == 1.0
        assert citation_correctness(bad, sources) == 0.0

    def test_citation_after_period_and_section_suffix(self):
        answer = "Supply is 40 V. [Source: ds.pdf, page 7, Section: 5.1 Limits]"
        assert citation_correctness(answer, [_src(7, "28 V")]) == 0.0
        assert citation_correctness(answer, [_src(7, "40 V")]) == 1.0

    def test_adjacent_citations_share_a_claim(self):
        answer = "Supply is 28 V [Source: ds.pdf, page 7] [Source: ds.pdf, page 8]."
        assert citation_correctness(answer, [_src(7, "28 V"), _src(8, "supply")]) == 1.0

    def test_multiple_pages_in_one_bracket(self):
        answer = "Two channels [Source: ds.pdf, pages 7, 9]."
        assert citation_correctness(answer, [_src(7, "x")]) == 0.5

    def test_several_chunks_of_one_page_are_merged(self):
        answer = "Supply is 28 V [Source: ds.pdf, page 7]."
        assert citation_correctness(answer, [_src(7, "intro"), _src(7, "28 V")]) == 1.0

    def test_no_citation_is_not_checkable(self):
        assert citation_correctness("No idea.", [_src(7, "x")]) is None


class TestBootstrapCi:
    def test_deterministic_and_brackets_the_mean(self):
        values = [0.0, 1.0, 1.0, 1.0, 0.5, 1.0]
        low, high = bootstrap_ci(values)
        assert (low, high) == bootstrap_ci(values)
        assert 0.0 <= low <= sum(values) / len(values) <= high <= 1.0

    def test_constant_values_have_zero_width(self):
        assert bootstrap_ci([1.0] * 5) == (1.0, 1.0)

    def test_empty_is_nan(self):
        assert all(math.isnan(v) for v in bootstrap_ci([]))


@pytest.mark.parametrize(
    "answer",
    [
        "The provided documentation does not contain information about this topic.",
        "The documentation does not specify the price.",
        "The datasheet doesn't mention a wireless interface.",
        "The provided context does not provide any information about pricing.",
        "The price is not specified in the provided documentation.",
        "There is no information about pricing in these passages.",
        "The documentation does not state the price [Source: a.pdf, page 7].",
    ],
)
def test_says_not_covered(answer):
    assert says_not_covered(answer)


@pytest.mark.parametrize(
    "answer",
    [
        "The maximum is 28 V [Source: a.pdf, page 7]. The documentation does not specify typ.",
        "The documentation does not mention Wi-Fi. It lists USB 2.0 (Source: a.pdf, p. 7).",
        "The device does not provide reverse polarity protection [Source: a.pdf, page 7].",
        "The device does not provide reverse polarity protection.",
        "The maximum supply voltage is 28 V.",
    ],
)
def test_says_not_covered_ignores_substantive_answers(answer):
    assert not says_not_covered(answer)


_SOURCES = [{"source_filename": "a.pdf", "page_number": 7, "text": "maximum 28 V"}]


@pytest.mark.parametrize(
    "citation",
    ["(Source: a.pdf, p. 7)", "[Source: a.pdf, p. 7]", "[Source: a.pdf, p.7]", "[a.pdf, page 7]"],
)
def test_citation_variants_are_parsed(citation):
    assert citation_correctness(f"It is 28 V {citation}.", _SOURCES) == 1.0
    assert citation_correctness(f"It is 40 V {citation}.", _SOURCES) == 0.0


@pytest.mark.parametrize(
    "citation",
    ["[Source: a.pdf]", "(Source: a.pdf, section 7)", "【Source: a.pdf†L7】"],
)
def test_unparseable_citation_counts_as_incorrect(citation):
    assert citation_correctness(f"It is 28 V {citation}.", _SOURCES) == 0.0
    mixed = f"It is 28 V [Source: a.pdf, page 7].\nIt is fine {citation}."
    assert citation_correctness(mixed, _SOURCES) == 0.5


@pytest.mark.parametrize("title", ["2 Pin Configuration", "5.1 Overview", "3 and 4 wire modes"])
def test_numbered_section_title_is_not_a_page(title):
    assert citation_correctness(f"It is 28 V [Source: a.pdf, page 7, {title}].", _SOURCES) == 1.0
