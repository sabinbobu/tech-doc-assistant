"""Spec extraction tests. Retrieval and the LLM are mocked; no network."""

import json
from unittest.mock import patch

import pytest

from techdoc.extraction.specs import (
    SpecExtractionError,
    _page_tables,
    _resolve_part,
    extract_from_pages,
    extract_specs,
)
from techdoc.ingestion.models import TableContent

DOC = "infineon-bts7200-2epa-datasheet-en.pdf"
PAGE_TEXT = (
    "Absolute Maximum Ratings\nPower Supply Voltage\nVS\n-0.3\n–\n28\nV\n"
    "Voltage at IS Pin\nVIS\n-1.5\n–\nVS\nV\nt ≤ 2 min\nP_4.1.0.16\n"
)


def _row(**overrides) -> dict:
    row = {
        "parameter": "Power Supply Voltage",
        "symbol": "VS",
        "min": "-0.3",
        "typ": None,
        "max": "28",
        "unit": "V",
        "conditions": None,
        "page": 7,
    }
    return {**row, **overrides}


def _run(llm_output, *, part="BTS7200-2EPA", chunks=None, docs=(DOC,)):
    if chunks is None:
        chunks = [
            {
                "text": f"{DOC} > Ratings > page 7\n\n{PAGE_TEXT}",
                "metadata": {"source_filename": DOC, "page_number": 7},
                "distance": 0.2,
            }
        ]
    if not isinstance(llm_output, str):
        llm_output = json.dumps({"parameters": llm_output})
    with (
        patch(
            "techdoc.extraction.specs.list_indexed_documents",
            return_value=[{"filename": d, "chunk_count": 1} for d in docs],
        ),
        patch("techdoc.extraction.specs.query_collection", return_value=chunks) as query,
        patch("techdoc.extraction.specs.rerank", return_value=chunks),
        patch("techdoc.extraction.specs.call_llm", return_value=llm_output) as llm,
    ):
        _run.query, _run.llm = query, llm
        return extract_specs(part, "absolute maximum ratings")


def _error_code(*args, **kwargs) -> str:
    with pytest.raises(SpecExtractionError) as exc:
        _run(*args, **kwargs)
    return exc.value.code


def test_returns_validated_rows_with_page_citation():
    result = _run([_row()])

    assert result.source_filename == DOC
    assert (result.parameters[0].min, result.parameters[0].max) == ("-0.3", "28")
    assert result.parameters[0].citation == f"{DOC}, page 7"
    assert _run.query.call_args.kwargs["source_filenames"] == [DOC]


def test_accepts_fenced_json_and_bare_numbers_without_reformatting_them():
    row = json.dumps(_row()).replace('"-0.3"', "-0.3").replace('"28"', "28")
    result = _run(f'```json\n{{"parameters": [{row}]}}\n```')

    assert result.parameters[0].min == "-0.3"


def test_symbolic_limit_and_dash_placeholder():
    row = _row(symbol="VIS", min="-1.5", typ="–", max="VS", conditions="t ≤ 2 min")
    result = _run([row])

    assert (result.parameters[0].typ, result.parameters[0].max) == (None, "VS")


@pytest.mark.parametrize("part", ["BTS5000", "BTS7200", "datasheet", "7200"])
def test_unknown_part_is_an_error_and_never_reaches_the_llm(part):
    assert _error_code([_row()], part=part) == "unknown_part"
    _run.llm.assert_not_called()


def test_part_matching_two_documents_is_ambiguous():
    docs = (DOC, "bts7200-2epa-errata.pdf")
    assert _error_code([_row()], docs=docs) == "ambiguous_part"


def test_no_retrieved_chunks_is_an_error():
    assert _error_code([_row()], chunks=[]) == "no_content"
    _run.llm.assert_not_called()


def test_empty_extraction_is_an_error():
    assert _error_code([]) == "no_content"


@pytest.mark.parametrize(
    "output",
    [
        "Sorry, I cannot help.",
        '{"parameters": [{"parameter": "x"}]}',
        json.dumps({"parameters": [_row(min=None, max=None)]}),
        json.dumps({"parameters": [_row(extra="field")]}),
    ],
)
def test_schema_violation_is_an_error(output):
    assert _error_code(output) == "invalid_output"


@pytest.mark.parametrize(
    "overrides",
    [
        {"max": "40"},  # absent
        {"max": "8"},  # only a fragment of 28
        {"min": "0.3"},  # sign dropped
        {"max": "1.5"},  # only present as -1.5
        {"max": "4.1"},  # only inside a parameter ID
        {"conditions": "TA = 85 °C"},  # fabricated number in conditions
        {"page": 9},  # page that was never supplied
    ],
)
def test_value_not_on_cited_page_is_an_error(overrides):
    assert _error_code([_row(**overrides)]) == "unverified_value"


def test_retrieval_failure_is_an_explicit_error():
    failing = patch(
        "techdoc.extraction.specs.list_indexed_documents", side_effect=RuntimeError("429")
    )
    with failing, pytest.raises(SpecExtractionError) as exc:
        extract_specs("BTS7200-2EPA", "ratings")
    assert exc.value.code == "retrieval_failed"


def test_llm_failure_is_an_explicit_error():
    failing = patch("techdoc.extraction.specs.call_llm", side_effect=RuntimeError("429"))
    with failing, pytest.raises(SpecExtractionError) as exc:
        extract_from_pages("BTS7200-2EPA", "ratings", DOC, {7: PAGE_TEXT})
    assert exc.value.code == "llm_failed"


def _extract(page_text: str, **overrides):
    row = _row(parameter="p", symbol=None, page=1, **{"min": None, "max": None, **overrides})
    output = json.dumps({"parameters": [row]})
    with patch("techdoc.extraction.specs.call_llm", return_value=output):
        return extract_from_pages("X1", "ratings", DOC, {1: page_text})


def _rejected(page_text: str, **overrides) -> bool:
    try:
        _extract(page_text, **overrides)
    except SpecExtractionError as e:
        assert e.code == "unverified_value"
        return True
    return False


@pytest.mark.parametrize(
    "printed",
    ["–0.3", "‒0.3", "—0.3", "−0.3", "– 0.3", "− 0.3"],
)
def test_minus_sign_forms_cannot_be_dropped(printed):
    page = f"VCC\nsupply\n{printed}\n7\nV\n"
    assert _rejected(page, min="0.3")
    assert not _rejected(page, min="-0.3")


def test_extracted_value_may_use_the_printed_dash():
    assert not _rejected("–0.3\nV\n", min="–0.3")


@pytest.mark.parametrize(
    "page",
    ["4.5–5.5 V", "4.5 – 5.5 V", "4.5-5.5V", "4.5 V – 5.5 V", "4.5 V to 5.5 V"],
)
def test_range_dash_endpoints_verify_as_positive(page):
    assert not _rejected(page, min="4.5", max="5.5")
    assert _rejected(page, max="-5.5")


def test_negative_range_endpoints():
    assert not _rejected("−40 to 150 °C", min="-40", max="150", unit="°C")
    assert not _rejected("−40–150 °C", min="-40", max="150", unit="°C")
    assert _rejected("−40 to 150 °C", min="40", unit="°C")


def test_offset_in_an_expression_is_not_a_standalone_value():
    page = "–0.3\n7 and VI ≤ VIO + 0.3\nV\n"
    assert _rejected(page, min="0.3")
    assert not _rejected(page, min="-0.3", max="7 and VI ≤ VIO + 0.3")
    assert _rejected(page, max="7 and VI ≤ VIO + 7")


def test_identifier_hyphens_are_not_ranges():
    assert _rejected("IEC 61000-4-2 and AEC Q100-002\nV", max="2")


@pytest.mark.parametrize(
    "page,unit",
    [
        ("7\nV", "mV"),
        ("7\nV", "kV"),
        ("7\nmV", "V"),
        ("7\nVCC", "V"),
        ("7\n°C", "C"),
        ("7 V", "A"),
    ],
)
def test_unit_not_on_cited_page_is_rejected(page, unit):
    assert _rejected(page, max="7", unit=unit)


@pytest.mark.parametrize(
    "page,unit",
    [
        ("±8\nkV", "kV"),
        ("8 µA", "μA"),
        ("8 μA", "uA"),
        ("8 uA", "µA"),
        ("8-V supply", "V"),
        ("8V", "V"),
        ("8 °C/W", "°C/W"),
    ],
)
def test_unit_on_cited_page_is_accepted(page, unit):
    assert not _rejected(page, max="8", unit=unit)


@pytest.mark.parametrize(
    "target,code",
    [("list_indexed_documents", "retrieval_failed"), ("call_llm", "llm_failed")],
)
def test_error_message_carries_the_type_not_the_provider_text(target, code):
    failing = patch(f"techdoc.extraction.specs.{target}", side_effect=RuntimeError("user_SECRET"))
    with failing, pytest.raises(SpecExtractionError) as exc:
        if target == "call_llm":
            extract_from_pages("X1", "ratings", DOC, {7: PAGE_TEXT})
        else:
            extract_specs("BTS7200-2EPA", "ratings")
    assert exc.value.code == code
    assert "RuntimeError" in str(exc.value) and "SECRET" not in str(exc.value)


def test_validation_error_text_is_not_echoed_to_the_caller():
    output = json.dumps({"parameters": [_row(extra="user_SECRET")]})
    with pytest.raises(SpecExtractionError) as exc:
        _run(output)
    assert "SECRET" not in str(exc.value)


# ── Row and column anchoring ──

HEADER = ["Parameter", "Symbol", "Min", "Typ", "Max", "Unit"]
SUPPLY = ["Supply voltage", "VS", "-0.3", "–", "28", "V"]
LOAD_DUMP = ["Load dump", "VS(LD)", "–", "–", "35", "V"]
TABLE_PAGE = "Absolute Maximum Ratings\n" + "\n".join(HEADER + SUPPLY + LOAD_DUMP)


def _anchored(rows=(SUPPLY, LOAD_DUMP), header=HEADER, page_text=TABLE_PAGE, **overrides):
    """One extracted VS row checked against a page whose only table is given."""
    row = _row(**{"parameter": "Supply voltage", "min": None, "max": None, **overrides})
    tables = None if rows is None else {7: [TableContent(header=header, rows=list(rows))]}
    output = json.dumps({"parameters": [row]})
    with patch("techdoc.extraction.specs.call_llm", return_value=output):
        result = extract_from_pages("X1", "ratings", DOC, {7: page_text}, tables)
    return result.parameters[0]


def test_value_from_another_row_is_rejected():
    with pytest.raises(SpecExtractionError) as exc:
        _anchored(max="35")

    assert exc.value.code == "unverified_value"
    assert "'35' is not in the table row for VS on page 7" in str(exc.value)


def test_value_in_wrong_column_is_rejected():
    with pytest.raises(SpecExtractionError) as exc:
        _anchored(min="28")

    assert exc.value.code == "unverified_value"


def test_anchored_row_is_marked_row():
    assert _anchored(min="-0.3", max="28").verification == "row"


def test_duplicate_symbol_falls_back_to_page():
    other = ["Supply voltage, cranking", "VS", "3", "–", "40", "V"]

    assert _anchored(rows=(SUPPLY, other, LOAD_DUMP), max="35").verification == "page"


def test_no_tables_falls_back_to_page():
    assert _anchored(rows=None, max="35").verification == "page"


def test_wrapped_symbol_matches_compacted():
    wrapped = ["", "VESD(HBM)_OU T", "-4", "–", "4", "kV"]
    row = _anchored(
        rows=(SUPPLY, wrapped),
        page_text="VESD(HBM)_OU\nT\n-4\n–\n4\nkV",
        symbol="VESD(HBM)_OUT",
        min="-4",
        max="4",
        unit="kV",
    )

    assert row.verification == "row"


def test_header_without_minmax_checks_row_only():
    assert _anchored(header=[""] * 6, min="28").verification == "row"
    with pytest.raises(SpecExtractionError):
        _anchored(header=[""] * 6, max="35")


def test_unknown_prefix_part_suggests_candidates():
    with pytest.raises(SpecExtractionError) as exc:
        _resolve_part("BTS7200", [DOC])

    assert exc.value.code == "unknown_part"
    assert "Did you mean 'bts7200-2epa'?" in str(exc.value)


def test_merged_symbol_cell_continuation_rows_fall_back_to_page():
    # One symbol over two condition rows: the second value is correct too.
    cranking = ["", "", "-0.3", "–", "40", "V"]
    page = TABLE_PAGE + "\n40"

    row = _anchored(rows=(SUPPLY, cranking, LOAD_DUMP), page_text=page, max="40")

    assert row.verification == "page"


def test_group_header_columns_are_recognised():
    header = ["Parameter", "Symbol", "Values Min.", "Values Typ.", "Values Max.", "Unit"]

    assert _anchored(header=header, min="-0.3", max="28").verification == "row"
    with pytest.raises(SpecExtractionError):
        _anchored(header=header, min="28")


def test_symbol_printed_in_a_value_column_does_not_make_the_row_ambiguous():
    # BTS7200 Table 3: "VS" is the maximum of the IS pin row as well as a symbol.
    is_pin = ["Voltage at IS Pin", "VIS", "-1.5", "–", "VS", "V"]

    with pytest.raises(SpecExtractionError):
        _anchored(rows=(SUPPLY, LOAD_DUMP, is_pin), max="35")


def test_value_cell_merged_from_the_row_above_falls_back_to_page():
    upper = ["Logic input", "VI", "-0.3", "–", "35", "V"]
    lower = ["Supply voltage", "VS", "", "–", "", "V"]

    assert _anchored(rows=(upper, lower), max="35").verification == "page"


def test_value_cell_merged_across_columns_falls_back_to_page():
    spanning = ["Junction temperature", "TJ", "-40 to 150", "", "", "°C"]
    row = _anchored(
        rows=(spanning,),
        page_text="TJ\n–40 to 150\n°C",
        symbol="TJ",
        min="-40",
        max="150",
        unit="°C",
    )

    assert row.verification == "page"


def test_blank_cell_does_not_accept_a_value_from_a_column_to_its_right():
    only_max = ["Supply voltage", "VS", "", "", "28", "V"]

    with pytest.raises(SpecExtractionError):
        _anchored(rows=(only_max,), min="28")


def test_spaced_dash_flattened_into_a_cell_is_not_a_minus_sign():
    # A "MIN MAX" column printing "– 45": no minimum, maximum 45.
    merged = ["Supply voltage", "VS", "– 45", "V"]
    row = _anchored(
        rows=(merged,),
        header=["Parameter", "Symbol", "MIN MAX", "UNIT"],
        page_text="VS\n–\n45\nV",
        max="45",
    )

    assert row.verification == "page"


def test_symbolic_limit_must_be_in_its_column():
    is_pin = ["Voltage at IS Pin", "VIS", "-1.5", "–", "VS", "V"]
    page = "VIS\n-1.5\n–\nVS\nV"

    assert _anchored(rows=(is_pin,), page_text=page, symbol="VIS", max="VS").verification == "row"
    with pytest.raises(SpecExtractionError):
        _anchored(rows=(is_pin,), page_text=page, symbol="VIS", min="VS")


@pytest.mark.parametrize("middle", ["Typ", "NOM", None])
def test_typ_cannot_be_borrowed_from_the_max_column(middle):
    header = ["Parameter", "Symbol", "MIN", *([middle] if middle else []), "MAX", "UNIT"]
    supply = ["Supply voltage", "VS", "-0.3", *(["–"] if middle else []), "28", "V"]

    with pytest.raises(SpecExtractionError) as exc:
        _anchored(rows=(supply,), header=header, typ="28")

    assert "typ column of the table row" in str(exc.value)


@pytest.mark.parametrize("fused", ["VS Supply voltage", "Supply voltage VS", "VS(2)(3)"])
def test_row_naming_the_symbol_inside_a_longer_cell_makes_it_ambiguous(fused):
    # TPS7B69 page 4: the intended row fuses symbol and description, another does not.
    intended = [fused, "", "4", "", "40", "V"]
    page = TABLE_PAGE + "\n4\n40"

    row = _anchored(rows=(SUPPLY, LOAD_DUMP, intended), page_text=page, min="4", max="40")

    assert row.verification == "page"


def test_model_cannot_claim_its_own_verification_level():
    assert _anchored(rows=None, max="28", verification="row").verification == "page"


def test_extract_specs_anchors_against_the_source_pdf_tables():
    table = TableContent(header=HEADER, rows=[SUPPLY, LOAD_DUMP])
    chunk = {
        "text": TABLE_PAGE,
        "metadata": {"source_filename": DOC, "page_number": 7, "source_filepath": "x.pdf"},
    }
    with patch("techdoc.extraction.specs._page_tables", return_value={7: [table]}) as tables:
        result = _run([_row(min="-0.3", max="28")], chunks=[chunk])

    assert result.parameters[0].verification == "row"
    assert tables.call_args.args[0] == {7: "x.pdf"}


def test_unreadable_source_pdf_means_no_tables(tmp_path):
    assert _page_tables({7: str(tmp_path / "gone.pdf")}) == {}


# ── "row" means the value is a whole cell, in the column that names it ──

FUSED = ["Parameter", "Symbol", "MIN MAX", "UNIT"]
OUTPUT = ["Supply voltage", "OUT(2)(3)", "–0.3 7", "V"]
ESD = ["Symbol", "Ratings", "Conditions", "Class", "Maximum value(1)", "Unit"]
ESD_HBM = ["VESD(HBM)", "ESD voltage", "TA = +25 °C", "2", "2000", "V"]
ESD_PAGE = "\n".join(ESD + ESD_HBM)


@pytest.mark.parametrize(
    "claimed",
    [{"max": "3"}, {"min": "7", "max": "-0.3"}, {"min": "-0.3", "typ": "7"}],
    ids=["footnote_digit", "swapped_in_fused_cell", "typ_from_fused_cell"],
)
def test_part_of_a_fused_cell_is_not_anchored(claimed):
    page = "Supply voltage\nOUT(2)(3)\n–0.3\n7\nV"
    row = _anchored(rows=(OUTPUT,), header=FUSED, page_text=page, symbol=None, **claimed)

    assert row.verification == "page"


def test_truncated_expression_is_not_anchored():
    header = ["Parameter", "Symbol", "MIN", "MAX", "UNIT"]
    logic = ["Logic input", "VI", "–0.3", "7 and VI ≤ VIO + 0.3", "V"]
    page = "VI\n–0.3\n7 and VI ≤ VIO + 0.3\nV"
    shared = {"rows": (logic,), "header": header, "page_text": page, "symbol": "VI"}

    assert _anchored(**shared, max="7").verification == "page"
    assert _anchored(**shared, max="7 and VI ≤ VIO + 0.3").verification == "row"


def test_typ_taken_from_the_description_is_not_anchored():
    header = ["", "", "", "MIN", "MAX", "UNIT"]
    vcc = ["VS", "5-V bus supply voltage range", "", "–0.3", "7", "V"]
    page = "VS\n5-V bus supply voltage range\n–0.3\n7\nV"

    row = _anchored(rows=(vcc,), header=header, page_text=page, typ="5")

    assert row.verification == "page"


@pytest.mark.parametrize("wrong", ["25", "2"])
def test_maximum_value_header_names_the_max_column(wrong):
    with pytest.raises(SpecExtractionError) as exc:
        _anchored(rows=(ESD_HBM,), header=ESD, page_text=ESD_PAGE, symbol="VESD(HBM)", max=wrong)

    assert "max column of the table row" in str(exc.value)


def test_maximum_value_column_anchors_the_correct_value_but_no_other_kind():
    shared = {"rows": (ESD_HBM,), "header": ESD, "page_text": ESD_PAGE, "symbol": "VESD(HBM)"}

    assert _anchored(**shared, max="2000").verification == "row"
    # "2" is the Class cell: the header has value columns, and none of them is Typ.
    assert _anchored(**shared, typ="2").verification == "page"


def test_minimum_values_header_names_the_min_column():
    header = ["Parameter", "Symbol", "Minimum values", "Maximum values", "Unit"]
    supply = ["Supply voltage", "VS", "-0.3", "28", "V"]

    with pytest.raises(SpecExtractionError):
        _anchored(rows=(supply,), header=header, min="28")


def test_range_cell_is_not_anchored():
    header = ["Symbol", "Ratings", "Value", "Unit"]
    tstg = ["TSTG", "Storage temperature range", "–65 to +150", "°C"]
    page = "TSTG\nStorage temperature range\n–65 to +150\n°C"

    row = _anchored(
        rows=(tstg,),
        header=header,
        page_text=page,
        symbol="TSTG",
        min="150",
        max="-65",
        unit="°C",
    )

    assert row.verification == "page"


def test_footnote_marker_and_plus_sign_do_not_hide_a_whole_cell():
    supply = ["Supply voltage", "VS", "-0.3(2)", "–", "+28", "V"]
    page = "VS\n-0.3(2)\n+28\nV"

    row = _anchored(rows=(supply,), page_text=page, min="-0.3", max="28")

    assert row.verification == "row"


def test_flattened_dash_is_not_anchored_as_a_minus_sign():
    # "– 45" in a "MIN MAX" column is no minimum and maximum 45, not -45.
    merged = ["Supply voltage", "VS", "– 45", "V"]
    page = "VS\n–\n45\nV\nTA = -45 °C"

    row = _anchored(rows=(merged,), header=FUSED, page_text=page, min="-45")

    assert row.verification == "page"


def test_symbol_printed_more_often_than_tabled_is_not_anchored():
    # The intended table is unruled, so only the other "VS" row was extracted.
    page = "Absolute maximum\nVS\n-0.3\n28\nV\nRecommended\nVS\n3\n18\nV"
    recommended = ["Supply voltage", "VS", "3", "–", "18", "V"]

    row = _anchored(rows=(recommended,), page_text=page, min="-0.3", max="28")

    assert row.verification == "page"


# ── Rows the extraction did not return ──

RATINGS_HEADER = ["Symbol", "Ratings", "Min", "Max", "Unit"]
VOLTAGE = ["VDD", "Main supply voltage", "-0.3", "4.0", "V"]
STORAGE = ["TSTG", "Storage temperature range", "-65", "150", "°C"]
CURRENT_IN = ["IVDD", "Total current into VDD power lines (source)", "", "150", "mA"]
CURRENT_OUT = ["IVSS", "Total current out of VSS ground lines (sink)", "", "150", "mA"]
MISSED_PAGE = "\n".join(
    ["Absolute ratings", *RATINGS_HEADER, *VOLTAGE, *STORAGE, *CURRENT_IN, *CURRENT_OUT]
)


def _missing(tables, rows=None, *, page_text=MISSED_PAGE):
    """Names of the table rows reported as possibly missing."""
    rows = rows or [
        _row(parameter="Main supply voltage", symbol="VDD", min="-0.3", max="4.0", page=7),
        _row(
            parameter="Storage temperature range",
            symbol="TSTG",
            min="-65",
            max="150",
            unit="°C",
            page=7,
        ),
    ]
    output = json.dumps({"parameters": rows})
    with patch("techdoc.extraction.specs.call_llm", return_value=output):
        result = extract_from_pages("X1", "ratings", DOC, {7: page_text}, tables)
    return [missed.cells[0] for missed in result.possibly_missing]


def test_a_second_table_on_the_page_with_no_extracted_rows_is_reported():
    voltages = TableContent(header=RATINGS_HEADER, rows=[VOLTAGE, STORAGE])
    currents = TableContent(
        header=RATINGS_HEADER, rows=[CURRENT_IN, CURRENT_OUT], caption="Table 7 Current"
    )

    assert _missing({7: [voltages, currents]}) == ["IVDD", "IVSS"]


def test_reported_row_carries_its_page_caption_and_cells():
    currents = TableContent(header=RATINGS_HEADER, rows=[CURRENT_IN], caption="Table 7 Current")
    output = json.dumps({"parameters": [_row(max="28")]})
    with patch("techdoc.extraction.specs.call_llm", return_value=output):
        result = extract_from_pages("X1", "r", DOC, {7: MISSED_PAGE + "\n28\nV"}, {7: [currents]})

    assert result.possibly_missing[0].model_dump() == {
        "page": 7,
        "caption": "Table 7 Current",
        "cells": CURRENT_IN,
    }


def test_a_fully_extracted_table_reports_nothing():
    voltages = TableContent(header=RATINGS_HEADER, rows=[VOLTAGE, STORAGE])

    assert _missing({7: [voltages]}) == []


def test_continuation_row_with_an_empty_name_belongs_to_the_row_above():
    continuation = ["", "", "-0.3", "4.0", "V"]
    voltages = TableContent(header=RATINGS_HEADER, rows=[VOLTAGE, continuation, STORAGE])

    assert _missing({7: [voltages]}) == []


def test_tables_on_pages_without_extracted_rows_are_not_reported():
    elsewhere = TableContent(header=RATINGS_HEADER, rows=[CURRENT_IN])

    assert (
        _missing(
            {7: [TableContent(header=RATINGS_HEADER, rows=[VOLTAGE, STORAGE])], 9: [elsewhere]}
        )
        == []
    )


def test_table_captioned_with_the_section_is_checked_on_a_page_without_rows():
    # BTS7200 page 12: the model skipped its second ratings table, and the page
    # also holds a table of another section.
    skipped = TableContent(
        header=RATINGS_HEADER,
        rows=[CURRENT_IN, CURRENT_OUT],
        caption="Table 4 Absolute Maximum Ratings 1)",
    )
    neighbour = TableContent(
        header=RATINGS_HEADER,
        rows=[["VS(NOR)", "Supply voltage range", "6", "18", "V"]],
        caption="Table 5 Functional Range",
    )
    extracted = TableContent(header=RATINGS_HEADER, rows=[VOLTAGE, STORAGE])

    assert _missing({7: [extracted], 9: [skipped, neighbour]}) == ["IVDD", "IVSS"]


def test_row_is_matched_by_parameter_when_the_symbol_is_null():
    voltages = TableContent(header=RATINGS_HEADER, rows=[VOLTAGE, STORAGE])
    rows = [
        _row(parameter="Main supply voltage", symbol=None, min="-0.3", max="4.0", page=7),
        _row(
            parameter="Storage temperature range",
            symbol=None,
            min="-65",
            max="150",
            unit="°C",
            page=7,
        ),
    ]

    assert _missing({7: [voltages]}, rows) == []


def test_footnote_markers_and_case_do_not_break_the_match():
    voltage = ["VDD (1)", "main SUPPLY voltage(1)", "-0.3", "4.0", "V"]
    voltages = TableContent(header=RATINGS_HEADER, rows=[voltage, STORAGE])

    assert _missing({7: [voltages]}) == []


def test_conditions_text_alone_does_not_make_a_row():
    header = ["Symbol", "Ratings", "Conditions", "Max", "Unit"]
    only_conditions = ["", "", "at 25 °C ambient", "4.0", "V"]
    table = TableContent(
        header=header, rows=[["VDD", "Main supply voltage", "", "4.0", "V"], only_conditions]
    )
    rows = [_row(parameter="Main supply voltage", symbol="VDD", max="4.0", min=None, page=7)]

    assert _missing({7: [table]}, rows) == []


def test_a_unit_only_cell_is_not_a_name():
    table = TableContent(header=["Ratings", "Max", "Unit"], rows=[["mA", "150", "V"]])

    assert _missing({7: [table]}) == []


def test_symbol_printed_inside_another_rows_description_does_not_cover_it():
    description = ["IO", "Output current sunk by VDD pin", "", "25", "mA"]
    table = TableContent(header=RATINGS_HEADER, rows=[VOLTAGE, STORAGE, description])

    assert _missing({7: [table]}) == ["IO"]


def test_no_tables_means_nothing_is_reported():
    assert _missing(None) == []


def test_cross_reference_in_a_value_column_is_not_a_value():
    pointer = ["VESD(HBM)", "Electrostatic discharge voltage", "See Section 5.3.11", "", ""]
    table = TableContent(header=RATINGS_HEADER, rows=[VOLTAGE, STORAGE, pointer])

    assert _missing({7: [table]}) == []


VALUE_HEADER = ["Symbol", "Ratings", "Value", "Unit"]


def test_untouched_table_that_names_no_limit_column_is_not_reported():
    # The shape of an EMI or thermal-resistance table sharing the page.
    emi = TableContent(header=VALUE_HEADER, rows=[["SEMI", "Peak emission", "12", "dBµV"]])
    voltages = TableContent(header=RATINGS_HEADER, rows=[VOLTAGE, STORAGE])

    assert _missing({7: [voltages, emi]}) == []


def test_table_without_limit_columns_is_checked_once_it_yielded_a_row():
    thermal = TableContent(
        header=VALUE_HEADER,
        rows=[["TSTG", "Storage temperature range", "150", "°C"], ["TJ", "Junction", "125", "°C"]],
    )
    rows = [
        _row(
            parameter="Storage temperature range",
            symbol="TSTG",
            min=None,
            max="150",
            unit="°C",
            page=7,
        )
    ]

    assert _missing({7: [thermal]}, rows, page_text=MISSED_PAGE + "\n125") == ["TJ"]
