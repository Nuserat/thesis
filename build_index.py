from pathlib import Path
import argparse
import json
import pandas as pd
from src.core import read_records_with_log, save, load
from src.config import DATASET, DATA

SUPPORTED = {".csv", ".tsv", ".json", ".jsonl", ".txt"}
EXCLUDE_DIRS = {"processed", "uploads", "reports", "__pycache__", "evaluation"}

def main():
    ap = argparse.ArgumentParser(description="Build evidence index and source cleaning audit.")
    ap.add_argument("--dataset-dir", default=str(DATASET))
    ap.add_argument("--replace", action="store_true", help="Replace existing index.")
    args = ap.parse_args()
    folder = Path(args.dataset_dir)
    if not folder.exists(): raise SystemExit(f"Dataset directory not found: {folder}")
    files = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED
             and not any(part in EXCLUDE_DIRS for part in p.relative_to(folder).parts[:-1])]
    all_records, reports = [], []
    for path in sorted(files):
        try:
            records, report = read_records_with_log(path, source=path.stem)
            all_records.extend(records)
        except Exception as exc:
            report = {"source_file": path.name, "source": path.stem,
                "raw_records": 0, "empty_records": 0, "malformed_records": 0,
                "excluded_records": 0, "parsed_records": 0,
                "duplicate_records": 0, "unique_records": 0,
                "errors": [f"{type(exc).__name__}: {exc}"]}
        reports.append(report)
    existing = [] if args.replace else load()
    total = save(existing + all_records)
    report_dir = folder / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    # Keep detailed errors in JSON; flat CSV is convenient for analysis.
    pd.DataFrame([{k: v for k, v in r.items() if k != "errors"} for r in reports]).to_csv(
        report_dir / "dataset_cleaning_report.csv", index=False)
    (report_dir / "dataset_cleaning_errors.json").write_text(
        json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SOURCE-LEVEL CLEANING REPORT")
    fields = ["raw_records", "empty_records", "malformed_records", "excluded_records",
              "parsed_records", "duplicate_records", "unique_records"]
    for report in reports:
        print(f"\n{report['source_file']}")
        for field in fields: print(f"  {field}: {report[field]}")
        for error in report.get("errors", [])[:10]: print(f"  ERROR: {error}")
    print("\nTOTALS")
    for field in fields: print(f"{field}: {sum(r.get(field, 0) for r in reports)}")
    print(f"New unique records read: {len(all_records)}")
    print(f"Unique records in index: {total}")
    print(f"Index: {DATA}")
    print(f"Reports: {report_dir}")

if __name__ == "__main__": main()
