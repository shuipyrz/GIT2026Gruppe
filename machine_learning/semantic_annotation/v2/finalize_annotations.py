"""Rebuild final label exports after manual review of candidate CSV."""

from __future__ import annotations

from machine_learning.semantic_annotation.v2.annotate_fields import (
    CANDIDATE_FIELDS,
    CANDIDATES_PATH,
    load_taxonomy,
    read_csv,
    write_outputs,
)


def main() -> None:
    l1_map, l2_map, _ = load_taxonomy()
    _, rows = read_csv(CANDIDATES_PATH)
    for row in rows:
        status = row.get("review_status", "").strip().upper()
        if status not in {"SUGGESTED", "CONFIRMED", "REVIEW", "REJECTED", "UNLABELED"}:
            raise ValueError(f"Invalid review_status for {row.get('dataset_id')} / {row.get('field_name')}")
        if status == "CONFIRMED":
            l1, l2 = row.get("l1_code", ""), row.get("l2_code", "")
            if l1 not in l1_map or l2 not in l2_map or l2_map[l2]["l1_code"] != l1:
                raise ValueError(f"Confirmed row has invalid L1/L2 pair: {row.get('dataset_id')} / {row.get('field_name')}")
    if not rows:
        raise ValueError(f"No annotation candidates found: {CANDIDATES_PATH}")
    write_outputs(rows, l1_map, l2_map, len({r.get('dataset_id') for r in rows}), 0, [], [])
    print(f"Rebuilt reviewed outputs from {len(rows)} candidates.")


if __name__ == "__main__":
    main()
