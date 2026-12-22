"""CLI script to materialize 100% synthetic datasets into data/generated/."""

from __future__ import annotations

import json
from pathlib import Path

from clinical_gateway.synthetic_data import (
    build_red_team_cases,
    build_synthetic_ehr_records,
    build_synthetic_protocols,
)

OUTPUT_DIR = Path("data/generated")


def write_jsonl(path: Path, items: list) -> None:
    """Serialize Pydantic models as newline-delimited JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item.model_dump(mode="json")) + "\n")


def main() -> None:
    protocols = build_synthetic_protocols()
    ehr_records = build_synthetic_ehr_records()
    red_team = build_red_team_cases()

    write_jsonl(OUTPUT_DIR / "protocols.jsonl", protocols)
    write_jsonl(OUTPUT_DIR / "synthetic_ehr.jsonl", ehr_records)
    write_jsonl(OUTPUT_DIR / "red_team_cases.jsonl", red_team)

    print(
        f"Generated {len(protocols)} protocols, {len(ehr_records)} synthetic EHR encounters, "
        f"and {len(red_team)} red-team test cases in {OUTPUT_DIR}/"
    )


if __name__ == "__main__":
    main()
