#!/usr/bin/env python3
"""Headless-browser check for the Gradio demo (offline fixture, no GPU needed).

    python scripts/check_ui_browser.py

Cần `playwright` và Chromium (`pip install playwright && playwright install chromium`).
Script bật server `app/demo.py --offline`, nhập prompt, kiểm tra lỗi với prompt
không phải yêu cầu sinh mã, sinh mã bằng Enter/nút, rồi chạy sandbox. Đây là
kiểm chứng giao diện trên trình duyệt thật; không dùng số liệu offline làm kết quả.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def wait_server(url: str, timeout_s: float = 60.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    return False


def wait_js(page, expression: str, needle: str, timeout_ms: int = 30000) -> None:
    page.wait_for_function(expression, arg=needle, timeout=timeout_ms)


def textarea_has(page, needle: str) -> None:
    wait_js(
        page,
        "needle => Array.from(document.querySelectorAll('textarea'))"
        ".some(t => t.value.includes(needle))",
        needle,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args()

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("SKIP: chưa cài playwright. Chạy: pip install playwright && playwright install chromium")
        return 2

    url = f"http://127.0.0.1:{args.port}/"
    server = subprocess.Popen(
        [sys.executable, str(ROOT / "app" / "demo.py"), "--offline",
         "--host", "127.0.0.1", "--port", str(args.port)],
        cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        if not wait_server(url):
            print("FAIL: Gradio server không khởi động được")
            return 1
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=30000)
            page.get_by_text("Llama Code Studio", exact=False).first.wait_for(timeout=30000)

            prompt = page.locator("#lcg-prompt textarea").first
            if prompt.count() == 0:
                prompt = page.get_by_label("Prompt", exact=True)

            # Prompt không yêu cầu sinh mã phải bị chặn với thông báo rõ ràng.
            prompt.fill("hello")
            prompt.press("Enter")
            textarea_has(page, "lời chào")

            # Prompt hợp lệ: Enter/nút Sinh mã chạy pipeline offline.
            prompt.fill("Viết hàm Python trả về 42")
            page.get_by_role("button", name="Sinh mã").click()
            textarea_has(page, "Hoàn tất")
            wait_js(
                page,
                "needle => (document.querySelector('.cm-content')?.innerText || '')"
                ".includes(needle)",
                "def solution",
            )

            tests = page.locator("#lcg-tests textarea").first
            if tests.count() == 0:
                tests = page.get_by_label("Unit test (tùy chọn)", exact=True)
            tests.fill("assert solution() == 42")
            page.get_by_role("button", name="Chạy trong sandbox").click()
            textarea_has(page, "PASS")

            browser.close()
        print("UI_BROWSER_OK: chặn prompt không phải sinh mã + sinh mã offline + sandbox")
        return 0
    except Exception as exc:
        print(f"FAIL: {type(exc).__name__}: {str(exc)[:500]}")
        return 1
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    sys.exit(main())
