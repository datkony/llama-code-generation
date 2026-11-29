#!/usr/bin/env python3
"""Run Prompt A vs Prompt B on the fixed task list and write JSONL + summary."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.logging_utils import append_jsonl, load_config, summarize, write_json  # noqa: E402
from src.model_loader import decoding_from_config, load_model  # noqa: E402
from src.pipeline import run_task  # noqa: E402


def load_tasks(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8-sig") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--variants", default="A,B")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--split", default=None, help="ghi đè split trong config")
    parser.add_argument("--all-tasks", action="store_true", help="dùng cả tập tune + report")
    parser.add_argument("--offline", action="store_true", help="dùng reference_code làm output giả")
    parser.add_argument("--backend", choices=["auto", "endpoint", "local"], default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    tasks = load_tasks(ROOT / config["dataset"]["path"])
    split = args.split or config["dataset"].get("report_split")
    if split and not args.all_tasks:
        chosen = [t for t in tasks if t.get("split") == split]
    else:
        chosen = list(tasks)
    if args.limit:
        chosen = chosen[: args.limit]
    if not chosen:
        print("Không có task nào để chạy.", file=sys.stderr)
        return 1

    variants = [v.strip().upper() for v in args.variants.split(",") if v.strip()]
    decoding = decoding_from_config(config)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if args.offline:
        run_id += "_offline"
    raw_path = ROOT / config["output"]["raw"] / f"benchmark_{run_id}.jsonl"
    summary_path = ROOT / config["output"]["summary"] / f"benchmark_{run_id}.json"

    model = None
    model_info = {"backend": "offline-fixture", "model_id": "reference_code", "provider": None}
    if not args.offline:
        try:
            model, model_info = load_model(config, backend_override=args.backend)
        except (RuntimeError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    records: list[dict] = []
    for variant in variants:
        for task in chosen:
            result = run_task(
                task,
                variant=variant,
                decoding=decoding,
                config=config,
                model=model,
                model_info=model_info,
                offline=args.offline,
            )
            records.append(result.record)

    for row in records:
        append_jsonl(raw_path, row)
    summary = {
        "run_id": run_id,
        "model": model_info,
        "model_revision": config["model"].get("revision"),
        "decoding_config": vars(decoding),
        "dataset": {"path": config["dataset"]["path"], "split": split, "n_tasks": len(chosen)},
        "prompt_variants": variants,
        "offline": args.offline,
        **summarize(records),
    }
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
