"""Clean submission packager and integrity verifier for output.csv, code.zip, and chat_transcript.zip."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import List

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import DATASET_DIR, REPO_ROOT
from db import CampaignDB
from main import CSV_HEADER
from verifier import verify_plan

SECRET_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"ANTHROPIC_API_KEY\s*=\s*(?!your-)[A-Za-z0-9_\-]{12,}"),
]

EXCLUDE_DIR_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "venv",
    "checkpoints",
    ".git",
    "node_modules",
}
EXCLUDE_FILE_NAMES = {".env", ".env.local", ".DS_Store"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".zip", ".tmp"}


def scrub_secrets(text: str) -> str:
    out = text
    for pat in SECRET_PATTERNS:
        out = pat.sub("[REDACTED_API_KEY]", out)
    return out


def scan_for_secrets(root: Path) -> List[str]:
    hits: List[str] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".mp4", ".sqlite", ".db", ".zip"}:
            continue
        try:
            content = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for pat in SECRET_PATTERNS:
            if pat.search(content):
                hits.append(f"{p}: matched {pat.pattern}")
    return hits


def validate_output_csv(csv_path: Path, dataset_dir: Path = DATASET_DIR) -> List[str]:
    errors: List[str] = []
    if not csv_path.is_file():
        return [f"Missing output CSV: {csv_path}"]

    raw_bytes = csv_path.read_bytes()
    if b"\r\n" in raw_bytes:
        errors.append("output.csv contains CRLF line endings (expected LF only)")

    db = CampaignDB(dataset_dir)
    expected_ids = db.list_case_ids("scored")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != CSV_HEADER:
            errors.append(f"Header mismatch: got {reader.fieldnames}, expected {CSV_HEADER}")
            return errors
        rows = list(reader)

    if len(rows) != len(expected_ids):
        errors.append(f"Row count mismatch: got {len(rows)}, expected {len(expected_ids)}")

    seen = [r["case_id"] for r in rows]
    if seen != expected_ids:
        missing = sorted(set(expected_ids) - set(seen))
        extra = sorted(set(seen) - set(expected_ids))
        errors.append(f"case_id set/order mismatch: missing={len(missing)} extra={len(extra)}")

    verify_failures = 0
    for r in rows:
        for col in (
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        ):
            val = r[col]
            if "\n" in val or "\r" in val:
                errors.append(f"{r['case_id']}.{col} contains newline (must be compact single-line JSON)")
            try:
                parsed = json.loads(val)
                if not isinstance(parsed, list):
                    errors.append(f"{r['case_id']}.{col} is not a JSON array")
            except json.JSONDecodeError as exc:
                errors.append(f"{r['case_id']}.{col} invalid JSON: {exc}")
        if r["case_id"] in db.requests_by_id:
            vres = verify_plan(r["case_id"], r, db)
            if not vres["passed"]:
                verify_failures += 1
                if verify_failures <= 10:
                    errors.append(f"{r['case_id']} verify_plan failed: {vres['errors'][:2]}")

    if verify_failures > 10:
        errors.append(f"... plus {verify_failures - 10} more verify_plan failures")
    return errors


def build_code_zip(code_dir: Path = CODE_DIR, out_zip: Path = REPO_ROOT / "code.zip") -> Path:
    stage_dir = REPO_ROOT / "submission-stage"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    try:
        for src in code_dir.rglob("*"):
            rel = src.relative_to(code_dir)
            if any(part in EXCLUDE_DIR_NAMES for part in rel.parts):
                continue
            if rel.parts[:2] == ("traces", "sample"):
                continue  # Keep scored traces in code.zip; exclude sample scratch traces
            if src.is_dir():
                continue
            if src.name in EXCLUDE_FILE_NAMES or src.name.startswith(".env.") and src.name != ".env.example":
                continue
            if src.suffix.lower() in EXCLUDE_SUFFIXES:
                continue
            dst = stage_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        secret_hits = scan_for_secrets(stage_dir)
        if secret_hits:
            raise RuntimeError(f"Secret scan failed on staged code.zip files: {secret_hits}")

        if out_zip.exists():
            out_zip.unlink()

        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(stage_dir.rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(stage_dir).as_posix())

        # Verify archive extracts cleanly and has required entry points
        with zipfile.ZipFile(out_zip, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                raise RuntimeError(f"Corrupt entry in code.zip: {bad}")
            names = set(zf.namelist())
            for req_file in ("README.md", "requirements.txt", "main.py", "evaluation/evaluation.md", "evaluation/usage_report.md"):
                if req_file not in names:
                    raise RuntimeError(f"Required file missing from code.zip: {req_file}")
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir)

    return out_zip


def build_chat_transcript_zip(
    log_path: Path = REPO_ROOT / "log.txt",
    agent_trace_zip: Path = REPO_ROOT / "agent-trace.zip",
    out_zip: Path = REPO_ROOT / "chat_transcript.zip",
) -> Path:
    if not log_path.is_file():
        raise FileNotFoundError(f"Missing log.txt at {log_path}")
    if not agent_trace_zip.is_file():
        raise FileNotFoundError(f"Missing agent-trace.zip at {agent_trace_zip}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        clean_log = tmp_dir / "log.txt"
        clean_log.write_text(scrub_secrets(log_path.read_text(encoding="utf-8")), encoding="utf-8")

        # Also verify and scrub text entries inside agent-trace.zip into a clean copy
        clean_trace_zip = tmp_dir / "agent-trace.zip"
        with zipfile.ZipFile(agent_trace_zip, "r") as zin, zipfile.ZipFile(
            clean_trace_zip, "w", compression=zipfile.ZIP_DEFLATED
        ) as zout:
            for info in zin.infolist():
                data = zin.read(info.filename)
                if not info.is_dir() and Path(info.filename).suffix.lower() in {".json", ".jsonl", ".txt", ".md", ".log"}:
                    try:
                        text = data.decode("utf-8")
                        data = scrub_secrets(text).encode("utf-8")
                    except UnicodeDecodeError:
                        pass
                zout.writestr(info, data)

        if out_zip.exists():
            out_zip.unlink()
        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(clean_log, "log.txt")
            zf.write(clean_trace_zip, "agent-trace.zip")

        with zipfile.ZipFile(out_zip, "r") as zf:
            if zf.testzip() is not None:
                raise RuntimeError("Corrupt chat_transcript.zip")
            root_names = sorted(zf.namelist())
            if root_names != ["agent-trace.zip", "log.txt"]:
                raise RuntimeError(f"Unexpected entries in chat_transcript.zip: {root_names}")

    return out_zip


def main() -> int:
    ap = argparse.ArgumentParser(description="Package and verify Orchestrate Dec-26 submission artifacts.")
    ap.add_argument("--check-csv", action="store_true", help="Validate repo-root output.csv.")
    ap.add_argument("--build-code-zip", action="store_true", help="Build and verify repo-root code.zip.")
    ap.add_argument("--build-transcript-zip", action="store_true", help="Build and verify chat_transcript.zip.")
    ap.add_argument("--all", action="store_true", help="Validate output.csv and build code.zip (+ chat_transcript.zip if agent-trace.zip exists).")
    args = ap.parse_args()

    if args.all or args.check_csv:
        errs = validate_output_csv(REPO_ROOT / "output.csv")
        if errs:
            print("output.csv validation FAILED:")
            for e in errs:
                print(f"  - {e}")
            return 1
        print("[ok] output.csv passed all contract & verify_plan checks (500/500 rows).")

    if args.all or args.build_code_zip:
        zp = build_code_zip()
        print(f"[ok] Built and verified {zp} ({zp.stat().st_size / 1024:.1f} KiB).")

    if args.build_transcript_zip or (args.all and (REPO_ROOT / "agent-trace.zip").is_file()):
        tp = build_chat_transcript_zip()
        print(f"[ok] Built and verified {tp} ({tp.stat().st_size / 1024:.1f} KiB).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
