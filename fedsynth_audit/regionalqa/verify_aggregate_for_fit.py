#!/usr/bin/env python3
"""Require this run's complete, checksum-covered primary aggregate before any QA fit."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

PRIMARY_SHA256 = "f62caa913a744e91fa4c5cb205c13054e56c5b18d3be1e1d4988eeb59ba7b437"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(root, primary, run_id, commit):
    root = Path(root).resolve()
    primary = Path(primary)
    if sha(primary) != PRIMARY_SHA256:
        raise ValueError("Changed primary cohort manifest")
    recorded = set()
    for line in (root / "SHA256SUMS.txt").read_text().splitlines():
        wanted, name = line.split("  ", 1)
        p = (root / name).resolve()
        if root not in p.parents or name in recorded or sha(p) != wanted:
            raise ValueError("Aggregate checksum/path validation failed")
        recorded.add(name)
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"}
    if recorded != actual:
        raise ValueError("Aggregate checksum manifest does not cover every file")
    report = json.loads((root / "aggregation_status.json").read_text())
    expected = {"status": "complete_exact_frozen_162", "n_cases": 162, "n_chunks": 27,
                "centers": {"A": 54, "B": 54, "C": 54}, "primary_manifest_sha256": PRIMARY_SHA256,
                "commit": str(commit), "run_id": str(run_id)}
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError("Aggregate identity/status mismatch: " + key)
    with primary.open(newline="") as f:
        expected_cases = {r["case_id"]: r["center"] for r in csv.DictReader(f)}
    for name in ("verified_case_identity.csv", "regional_features_targets.csv"):
        with (root / name).open(newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 162 or {r["case_id"]: r["center"] for r in rows} != expected_cases:
            raise ValueError("Wrong primary identities: " + name)
    return {**expected,
            "verification_status": "VERIFIED_COMPLETE_PRIMARY_AGGREGATE_FOR_FIXED_QA_FIT", "aggregate_manifest_sha256": sha(root / "SHA256SUMS.txt"),
            "feature_table_sha256": sha(root / "regional_features_targets.csv"),
            "case_identity_table_sha256": sha(root / "verified_case_identity.csv")}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--aggregate", type=Path, required=True)
    ap.add_argument("--primary-manifest", type=Path, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    receipt = verify(a.aggregate, a.primary_manifest, a.run_id, a.commit)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
