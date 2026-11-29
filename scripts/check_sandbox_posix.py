#!/usr/bin/env python3
"""Chạy các tình huống sandbox chỉ có nghĩa trên POSIX (Colab/Linux).

Script này KHÔNG chạy được trên Windows: Windows không có os.fork/RLIMIT_AS.
Chạy trên Colab sau khi ``git pull``:

    python scripts/check_sandbox_posix.py

Mỗi ca gọi đúng ``src.sandbox.run_tests`` (tiến trình con thật). Kết quả in ra
bảng và exit 0 khi mọi kỳ vọng đều đúng. Không dùng GPU, không tạo benchmark.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sandbox import run_tests  # noqa: E402

# (tên, solution_code, test_code, kỳ vọng)
CASES = [
    (
        "timeout / infinite loop",
        "def solution():\n    while True:\n        pass\n",
        "assert solution() == 1\n",
        {"error_type": "timeout"},
    ),
    (
        "blocked import: socket",
        "import socket\ndef solution():\n    return 1\n",
        "assert solution() == 1\n",
        {"error_type": "import"},
    ),
    (
        "direct socket via _socket (audit hook)",
        "import _socket\n"
        "try:\n"
        "    _socket.socket()\n"
        "    raise AssertionError('socket was created')\n"
        "except PermissionError:\n"
        "    pass\n"
        "def solution():\n"
        "    return 1\n",
        "assert solution() == 1\n",
        {"test_passed": True},
    ),
    (
        "os.fork blocked",
        "import os\n"
        "try:\n"
        "    os.fork()\n"
        "except PermissionError:\n"
        "    pass\n"
        "def solution():\n"
        "    return 1\n",
        "assert solution() == 1\n",
        {"test_passed": True},
    ),
    (
        "os.execv blocked",
        "import os\n"
        "try:\n"
        "    os.execv('/bin/true', ['/bin/true'])\n"
        "except PermissionError:\n"
        "    pass\n"
        "def solution():\n"
        "    return 1\n",
        "assert solution() == 1\n",
        {"test_passed": True},
    ),
    (
        "RLIMIT_AS memory cap",
        "def solution():\n"
        "    try:\n"
        "        blob = bytearray(2_000_000_000)\n"
        "    except MemoryError:\n"
        "        return 'capped'\n"
        "    return 'allowed'\n",
        "assert solution() == 'capped'\n",
        {"test_passed": True},
    ),
    (
        "child PID differs from parent",
        "import os\ndef solution():\n    return os.getpid()\n",
        "import os\nassert solution() != os.getppid()\n",
        {"test_passed": True},
    ),
    (
        "write outside workdir blocked",
        "def solution():\n"
        "    try:\n"
        "        open('/tmp/llama_sandbox_should_fail.txt', 'w').write('x')\n"
        "    except PermissionError:\n"
        "        return 'blocked'\n"
        "    return 'allowed'\n",
        "assert solution() == 'blocked'\n",
        {"test_passed": True},
    ),
]


def main() -> int:
    if os.name != "posix":
        print("SKIP: cần môi trường POSIX (Colab/Linux), không phải Windows.")
        return 2

    print(f"POSIX sandbox check | {sys.platform} | python {sys.version.split()[0]}")
    failures = []
    for name, solution, tests, expect in CASES:
        result = run_tests(solution, tests, timeout_s=5, memory_mb=512)
        actual = {
            "error_type": result.error_type,
            "test_passed": result.passed,
        }
        ok = all(actual[key] == value for key, value in expect.items())
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: "
              f"error_type={actual['error_type']}, passed={actual['test_passed']}, "
              f"duration={result.duration_s:.3f}s")
        if not ok:
            print("       stderr:", (result.stderr or "").strip()[:400].replace("\n", " | "))
            failures.append({"case": name, "expect": expect, "actual": actual})

    print(json.dumps({"total": len(CASES), "failures": failures}, ensure_ascii=False))
    if failures:
        return 1
    print("POSIX_SANDBOX_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
