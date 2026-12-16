"""
Live spec extraction over the benchmark datasheets. Costs one LLM call per part.

    uv run python -m evaluation.specs_live

Writes evaluation/results/specs_live_<timestamp>.json. Nothing here scores the
rows: compare each part against its PDF by hand, as docs/DECISIONS.md did.
"""

from techdoc.config import ConfigError, validate_runtime_config
from techdoc.extraction.specs import SpecExtractionError, extract_specs

from .run_record import run_metadata, write_result

RUNS = [
    ("BTS7200-2EPA", "absolute maximum ratings"),
    ("TCAN1042-Q1", "absolute maximum ratings"),
    ("TPS7B69-Q1", "absolute maximum ratings"),
    ("STM32F103C8", "absolute maximum ratings"),
]


def main() -> None:
    try:
        validate_runtime_config()
    except ConfigError as exc:
        raise SystemExit(f"\n{exc}\n") from exc

    runs = []
    for part, section in RUNS:
        try:
            result = extract_specs(part, section)
        except SpecExtractionError as exc:
            # The refusal is the finding; keep it in the file next to the successes.
            runs.append({"part": part, "section": section, "result": None, "error": exc.code})
            print(f"{part}: refused ({exc.code})")
            continue
        rows = result.parameters
        print(
            f"{part}: {len(rows)} rows, {sum(r.verification == 'row' for r in rows)} row-verified, "
            f"{len(result.possibly_missing)} possibly missing"
        )
        runs.append({"part": part, "section": section, "result": result.model_dump()})

    path = write_result("specs_live", {"metadata": run_metadata([], "n/a"), "runs": runs})
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
