"""
Deterministic answer-level metrics — abstention, citation correctness and
bootstrap confidence intervals. Pure functions: no LLM judge, no network.
"""

import math
import random
import re
import unicodedata

# Anything that looks like a citation, so a malformed one is scored, not skipped.
_CITATION_RE = re.compile(
    r"\[\s*(?:Sources?\s*[:\-][^\]]*|[^\[\]]*\.pdf\b[^\[\]]*)\](?!\()"
    r"|\(\s*Sources?\s*:(?:[^()]|\([^()]*\))*\)"
    r"|【\s*(?:Sources?\b|[^】]*\.pdf)[^】]*】"
    r"|(?<![\[(【\w])Sources?:[^\n\[\]()【】]*\.pdf[^\n\[\]()【】]*",
    re.IGNORECASE,
)
_PAGE_WORD = r"(?:pages?\s+|pp?\.\s*|pg\.?\s*)"
_PAGE_SPAN = r"\d+(?:\s*(?:-|–|and|&)\s*\d+(?!\.?\d))*"
_PAGE_REF_RE = re.compile(
    rf"^(?P<doc>.+?),\s*{_PAGE_WORD}(?P<pages>{_PAGE_SPAN})(?P<rest>.*)$",
    re.IGNORECASE | re.DOTALL,
)
# A later comma segment is a page only if it is nothing but numbers, so a section
# title such as "2 Pin Configuration" is not read as page 2.
_MORE_PAGES_RE = re.compile(
    rf"\s*(?:(?:and|&)\s+)?(?:{_PAGE_WORD})?({_PAGE_SPAN})\s*\.?\s*", re.IGNORECASE
)
# Never a retrieved page, so a citation that cannot be parsed scores as wrong.
_UNPARSED = ("", -1)

_DOC_NOUN = (
    r"(?:documentation|documents?|context|datasheets?|data\s+sheets?|manuals?|passages?|"
    r"excerpts?|sources?|text|materials?|information|pages|sections?)"
)
_NOT_COVERED_RE = re.compile(
    # The noun must be the subject: "the device does not provide X" is a fact.
    rf"\b{_DOC_NOUN}(?:\s+(?:provided|above|here))?"
    rf"(?:\s+(?:for|of|on|about)\s+[^.!?,\n]{{1,40}}?)?\s+(?:does|do)(?:\s+not|n['’]t)\s+"
    r"(?:\w+ly\s+)?(?:specify|contain|mention|provide|include|cover|state|describe|list|give|"
    r"define|document|address|discuss|indicate|say)\b"
    r"|\bnot\s+(?:\w+ly\s+)?(?:specified|contained|mentioned|provided|included|covered|stated|"
    r"described|listed|given|defined|documented|addressed|discussed|found|available)\s+"
    rf"(?:in|by)\s+(?:the|this|these)\s+(?:\w+\s+){{0,2}}?{_DOC_NOUN}\b"
    rf"|\bno\s+(?:\w+\s+)?(?:information|mention|details?)\b[^.!?\n]{{0,80}}?\b{_DOC_NOUN}\b",
    re.IGNORECASE,
)
# Only these may sit between two citations that back the same sentence.
_CITATION_GLUE_RE = re.compile(r"(?:[\s,;.]|and|&)*", re.IGNORECASE)
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])|\n+")
_UNITS = (
    "mV|kV|V|mA|μA|uA|nA|A|mW|kW|W|mΩ|kΩ|MΩ|Ω|kHz|MHz|GHz|Hz|ms|μs|us|ns|s|°C|K|%|dpi|"
    "mm|cm|m|inches|inch|kg|g|dB|KB|MB|GB|bits|bit|μF|nF|pF|F|mJ|J|ml|rpm|ppm"
)
_VALUE_RE = re.compile(rf"(?<![\w.])(-?\d+(?:\.\d+)?)\s*({_UNITS})(?![A-Za-z])")
_QUOTE_RE = re.compile(r"\"([^\"\n]{2,})\"|“([^”\n]{2,})”")


def abstention_scores(pairs: list[tuple[bool, bool]]) -> dict:
    """
    Precision / recall / F1 of abstaining.

    Args:
        pairs: One (answerable, has_answer) per question. The positive class
            is "the system abstained" (has_answer=False), which is correct
            when the question is not answerable.

    Returns:
        {"precision", "recall", "f1"}; a zero denominator scores 0.0.
    """
    true_pos = sum(not answerable and not has_answer for answerable, has_answer in pairs)
    predicted = sum(not has_answer for _, has_answer in pairs)
    actual = sum(not answerable for answerable, _ in pairs)
    precision = true_pos / predicted if predicted else 0.0
    recall = true_pos / actual if actual else 0.0
    total = precision + recall
    f1 = 2 * precision * recall / total if total else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _normalize(text: str) -> str:
    # NFKC folds the micro sign and ohm sign into the Greek letters PDFs mix in.
    text = unicodedata.normalize("NFKC", text).replace("−", "-")
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)


def _parse_citation(citation: str) -> list[tuple[str, int]]:
    refs: list[tuple[str, int]] = []
    for part in citation.strip().strip("[]()【】").split(";"):
        body = re.sub(r"^\s*Sources?\s*[:\-]\s*", "", part, flags=re.IGNORECASE).strip()
        match = _PAGE_REF_RE.match(body)
        if not match:
            # "; Section: x" after a good reference is not a second citation.
            if not refs or ".pdf" in body.lower():
                refs.append(_UNPARSED)
            continue
        doc = match["doc"].strip().lower()
        spans = [match["pages"]]
        for segment in match["rest"].split(",")[1:]:
            more = _MORE_PAGES_RE.fullmatch(segment)
            if not more:
                break
            spans.append(more[1])
        for item in (i for span in spans for i in re.split(r"and|&", span)):
            bounds = [int(n) for n in re.findall(r"\d+", item)]
            if bounds:
                refs.extend((doc, page) for page in range(bounds[0], bounds[-1] + 1))
    return refs


def _claims(answer_text: str) -> list[tuple[str, list[tuple[str, int]]]]:
    """Pair each run of adjacent citations with the sentence it closes."""
    claims: list[tuple[str, list[tuple[str, int]]]] = []
    previous_end = 0
    for match in _CITATION_RE.finditer(answer_text):
        refs = _parse_citation(match[0])
        between = answer_text[previous_end : match.start()]
        previous_end = match.end()
        if claims and _CITATION_GLUE_RE.fullmatch(between):
            claims[-1][1].extend(refs)
            continue
        sentence = _SENTENCE_BREAK_RE.split(between.rstrip())[-1]
        claims.append((sentence, refs))
    return claims


def _page_has_value(page_text: str, number: str, unit: str) -> bool:
    # Number and unit are checked independently: spec tables extract them
    # into separate cells ("28\n...\nV").
    has_number = re.search(rf"(?<![\d.]){re.escape(number)}(?!\.?\d)", page_text)
    has_unit = re.search(rf"(?<![A-Za-z]){re.escape(unit)}(?![A-Za-z])", page_text)
    return bool(has_number and has_unit)


def says_not_covered(answer_text: str) -> bool:
    """
    Broad abstention detector: the answer says the documents lack the information
    and carries no cited fact of its own.

    Evaluation only; the product's has_answer matches one exact refusal phrase,
    which undercounts models that decline in their own words. A heuristic: an
    uncited partial answer with such a caveat counts as abstaining, and a refusal
    worded outside the pattern is missed.
    """
    if not _NOT_COVERED_RE.search(_CITATION_RE.sub(" ", answer_text)):
        return False
    return all(_NOT_COVERED_RE.search(sentence) for sentence, _ in _claims(answer_text))


def citation_correctness(answer_text: str, sources: list[dict]) -> float | None:
    """
    Fraction of the answer's [Source: file, page N] citations that hold up.
    Bracket/parenthesis and "p. N" variants are parsed; any other
    citation-looking text counts as a wrong citation.

    A citation passes when (a) the cited document and page are among
    `sources`, and (b) every number-with-unit and double-quoted string in the
    sentence it closes appears on the cited page. Adjacent citations share
    that sentence, and each value only has to be on one of their pages.

    Detects: invented documents or page numbers, and values or quotes
    attributed to a page that does not contain them.

    Cannot detect: wrong claims with no number-with-unit or quote (only page
    existence is checked); paraphrase that changes meaning; a value that is on
    the page but belongs to another parameter (number and unit are matched
    independently); a redundant extra citation next to a good one; unitless
    numbers or units outside the built-in list; uncited claims. "Page text"
    means the retrieved chunks of that page, not the whole PDF page.

    Args:
        answer_text: The generated answer.
        sources: Dicts with "source_filename", "page_number", "text".

    Returns:
        Score in [0, 1], or None if the answer has no citation-looking text.
    """
    pages: dict[tuple[str, int], str] = {}
    for source in sources:
        key = (source["source_filename"].lower(), int(source["page_number"]))
        pages[key] = pages.get(key, "") + "\n" + _normalize(source["text"])

    results: list[bool] = []
    for sentence, refs in _claims(answer_text):
        sentence = _normalize(sentence)
        cited_text = "\n".join(pages[ref] for ref in refs if ref in pages)
        collapsed = " ".join(cited_text.split()).lower()
        supported = all(
            _page_has_value(cited_text, number, unit)
            for number, unit in _VALUE_RE.findall(sentence)
        ) and all(
            " ".join((a or b).split()).strip(" .,;:").lower() in collapsed
            for a, b in _QUOTE_RE.findall(sentence)
        )
        results.extend(ref in pages and supported for ref in refs)

    return sum(results) / len(results) if results else None


def bootstrap_ci(
    values: list[float], n_resamples: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean; (nan, nan) when there are no values."""
    if not values:
        return (math.nan, math.nan)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_resamples))
    low = int(alpha / 2 * n_resamples)
    high = min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))
    return (means[low], means[high])
