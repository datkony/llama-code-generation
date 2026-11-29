#!/usr/bin/env python3
"""Generate code for one task from the command line (reusable inference API).

Examples:
    python scripts/generate_cli.py --task-id sample-001 --variant B --backend local
    python scripts/generate_cli.py --description "Return 42" --entry solution \
        --tests "assert solution() == 42" --offline

Offline output comes from ``reference_code`` and is only for pipeline checks;
never report its numbers as experimental results.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.logging_utils import append_jsonl, load_config  # noqa: E402
from src.model_loader import decoding_from_config  # noqa: E402
from src.pipeline import run_task  # noqa: E402


def load_tasks(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8-sig") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--task-id", default=None, help="task_id trong data/tasks.jsonl")
    parser.add_argument("--description", default=None, help="đề bài tự nhập khi không dùng --task-id")
    parser.add_argument("--entry", default="solution", help="tên hàm cần sinh")
    parser.add_argument("--tests", default="assert solution() == 42\n")
    parser.add_argument("--variant", default="B", choices=["A", "B"])
    parser.add_argument("--backend", choices=["auto", "endpoint", "local"], default=None)
    parser.add_argument("--offline", action="store_true", help="dùng reference_code làm output giả")
    parser.add_argument("--log", default=None, help="ghi record vào file JSONL này")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.task_id:
        tasks = load_tasks(ROOT / config["dataset"]["path"])
        task = next((t for t in tasks if t["task_id"] == args.task_id), None)
        if task is None:
            print(f"ERROR: không tìm thấy task_id={args.task_id}", file=sys.stderr)
            return 2
    else:
        description = args.description or "Return 42 from a function named solution."
        task = {
            "task_id": "cli",
            "split": "tune",
            "prompt": description,
            "entry_point": args.entry,
            "examples": [],
            "test_code": args.tests,
            "reference_code": "def solution():\n    return 42\n",
        }

    try:
        result = run_task(
            task,
            variant=args.variant,
            decoding=decoding_from_config(config),
            config=config,
            offline=args.offline,
            backend_override=args.backend,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.log:
        append_jsonl(args.log, result.record)
    if args.offline:
        print("WARNING: offline mode dùng reference_code; không báo cáo số liệu này.", file=sys.stderr)
    print(json.dumps(
        {"record": result.record, "generated_code": result.code, "offline": args.offline},
        ensure_ascii=False, indent=2,
    ))
    return 0 if result.record["syntax_valid"] and result.record["test_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
