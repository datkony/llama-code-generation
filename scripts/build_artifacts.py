#!/usr/bin/env python3
"""Build the final report PDF and slide deck from the locked benchmark summary.

    python scripts/build_artifacts.py            # write report.pdf + presentation.*
    python scripts/build_artifacts.py --check     # verify numbers, write nothing

Requires ``pip install -r requirements-docs.txt``. All displayed numbers come
from ``results/summary/benchmark_20261127T192206Z.json``; no paper numbers and
no offline-mode numbers are used. The script fails loudly if the summary or the
Markdown source no longer contains the expected values.
"""

from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SUMMARY_PATH = ROOT / "results" / "summary" / "benchmark_20261127T192206Z.json"
REPORT_MD = ROOT / "docs" / "report_final.md"
REPORT_PDF = ROOT / "report.pdf"
SLIDES_PPTX = ROOT / "presentation.pptx"
SLIDES_PDF = ROOT / "presentation.pdf"

RUN_ID = "20261127T192206Z"
DATE_LABEL = "29/11/2026"
BG = (12, 24, 38)
PANEL = (20, 38, 56)
ACCENT = (45, 212, 191)
TEXT = (235, 244, 250)
MUTED = (160, 178, 192)


# ---------------------------------------------------------------------------
# Shared data
# ---------------------------------------------------------------------------
def load_summary() -> dict:
    import json

    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    if data.get("run_id") != RUN_ID or data.get("offline") is not False:
        raise ValueError(f"summary không đúng lượt thật {RUN_ID} / offline=false")
    for key in ("A", "B"):
        if key not in data.get("variants", {}):
            raise ValueError(f"thiếu variant {key} trong summary")
    return data


def fmt3(value) -> str:
    return f"{float(value):.3f}"


def variant_lines(summary: dict) -> dict:
    out = {}
    for key, label in (("A", "Prompt A (trực tiếp)"), ("B", "Prompt B (cấu trúc)")):
        v = summary["variants"][key]
        errors = ", ".join(f"{k} {n}" for k, n in sorted(v["error_counts"].items()))
        out[key] = {
            "label": label,
            "pass": fmt3(v["pass_at_1"]),
            "syntax": fmt3(v["syntax_validity"]),
            "mean": fmt3(v["latency_mean_s"]),
            "p50": fmt3(v["latency_median_s"]),
            "errors": errors,
        }
    return out


def build_slides(summary: dict) -> list[dict]:
    lines = variant_lines(summary)
    a, b = lines["A"], lines["B"]
    mean_ratio = float(summary["variants"]["B"]["latency_mean_s"]) / float(
        summary["variants"]["A"]["latency_mean_s"]
    )
    p50_ratio = float(summary["variants"]["B"]["latency_median_s"]) / float(
        summary["variants"]["A"]["latency_median_s"]
    )
    model_id = summary["model"]["model_id"]
    revision = summary["model"]["revision"]

    return [
        {
            "kind": "cover",
            "kicker": "BÁO CÁO CUỐI · ĐỒ ÁN SINH MÃ PYTHON",
            "title": "Llama 3.1 8B cho sinh mã Python",
            "subtitle": "So sánh hai chiến lược prompt trên cùng một checkpoint",
            "bullets": [
                f"Đạt (A) · Hảo (B) · Hiệp (C) · {DATE_LABEL}",
                f"Nguồn số liệu: run_id {RUN_ID} · offline = false",
                "35 bài report × 2 prompt = 70 bản ghi thật",
            ],
            "note": "Mở đầu: nêu rõ đây là số liệu tự đo, không phải số của paper. "
            "Câu hỏi chính: prompt có cấu trúc có sinh mã đúng hơn không?",
        },
        {
            "kicker": "1 · VẤN ĐỀ",
            "title": "Vì sao phải đo cả độ đúng lẫn độ trễ?",
            "bullets": [
                "LLM sinh mã từ đề bài, nhưng output đúng cần parse được VÀ chạy đúng test.",
                "Prompt ngắn gọn dễ sinh nhanh; prompt cấu trúc hóa kỳ vọng bám chữ ký/biên tốt hơn.",
                "Câu hỏi: với cùng checkpoint, Prompt B có vượt Prompt A về pass@1 không?",
                "Phạm vi: 1 mô hình · 2 prompt · 35 bài · 1 lần sinh greedy.",
            ],
            "note": "Không ngoại suy sang họ Llama. Nhấn mạnh phạm vi nhỏ trước khi nói kết quả.",
        },
        {
            "kicker": "2 · KIẾN TRÚC",
            "title": "Llama 3.1 8B: decoder-only dense",
            "bullets": [
                "32 block · hidden 4096 · intermediate 14336 · vocab 128256",
                "32 query head / 8 KV head, head_dim 128 → GQA (4 head dùng chung 1 KV head)",
                "RoPE (theta 500000) · RMSNorm (eps 1e-5) · SwiGLU · causal mask",
                "KV cache ≈ 128 KiB/token (suy từ config) → giới hạn ngữ cảnh trên T4",
                "Bản Instruct dùng chat template; SFT giúp bám chỉ dẫn (không so với bản base).",
            ],
            "note": "Số kiến trúc đối chiếu từ config công khai, không phải kết quả đo VRAM. "
            "Giải thích GQA giảm cache, quantization giảm trọng số nhưng không giảm cache.",
        },
        {
            "kicker": "3 · CƠ CHẾ",
            "title": "Luồng sinh mã và đánh giá",
            "bullets": [
                "Đề bài + Prompt A/B → apply_chat_template → tokenizer",
                "Embedding → 32 block (GQA/RoPE/SwiGLU) + KV cache → lm_head → logits",
                "Greedy decoding từng token → EOS hoặc max_new_tokens = 256",
                "Detokenize → trích 1 code block → ast.parse → sandbox test → JSONL",
                "latency_s đo riêng model.generate; exec_seconds đo riêng sandbox.",
            ],
            "note": "Chỉ ra mã sinh ra không chạy trong tiến trình chính. "
            "Hai trường thời gian không trộn vào nhau.",
        },
        {
            "kicker": "4 · PHƯƠNG PHÁP",
            "title": "Cấu hình khóa trước lượt đo",
            "table": {
                "headers": ["Thành phần", "Giá trị"],
                "rows": [
                    ["Model", f"{model_id}"],
                    ["Revision", revision],
                    ["Backend", "local · 4-bit NF4 · GPU T4 · provider = null"],
                    ["Decoding", "temperature 0 · top_p 1 · max_new_tokens 256 · seed 42"],
                    ["Dữ liệu", "40 bài tự biên soạn (5 tune + 35 report)"],
                    ["Kiểm soát", "không sửa output · không dùng tune để tính số liệu"],
                ],
                "widths": [1.7, 4.9],
            },
            "note": "Checkpoint có inferenceProviderMapping trống nên không dùng endpoint "
            "và không fallback. Nếu đổi cấu hình phải dùng run_id mới.",
        },
        {
            "kicker": "5 · THỰC NGHIỆM",
            "title": "Metric và quy trình chạy",
            "bullets": [
                "pass@1 = số bài test_passed / 35; syntax_validity = số bài ast.parse / 35",
                "mean/p50/p95 của latency_s; error_counts theo loại lỗi",
                "check_runtime → smoke_test --backend local → run_benchmark --variants A,B",
                "Colab: runtime_probe.ipynb cell 1–8; cell 8 export raw + summary",
                "offline-fixture chỉ validate pipeline → bị loại khỏi báo cáo.",
            ],
            "note": "p95 đã định nghĩa nhưng chưa có số vì raw chưa về repo. "
            "Không suy p95 từ mean/median.",
        },
        {
            "kicker": "6 · KẾT QUẢ",
            "title": "Pass@1 bằng nhau, cú pháp không phải nút thắt",
            "table": {
                "headers": ["Prompt", "pass@1", "syntax", "mean (s)", "p50 (s)"],
                "rows": [
                    [a["label"], a["pass"], a["syntax"], a["mean"], a["p50"]],
                    [b["label"], b["pass"], b["syntax"], b["mean"], b["p50"]],
                ],
                "widths": [2.4, 1.1, 1.1, 1.2, 1.2],
            },
            "bullets": [
                "32/35 đúng ở cả hai nhóm → giả thuyết B cao hơn A không được ủng hộ.",
                "70/70 bản ghi parse được; lỗi nằm ở logic/execution.",
            ],
            "note": "Đọc bảng: cùng pass@1, cùng syntax, nhưng độ trễ rất khác. "
            "Không kết luận B tốt hơn chỉ vì có cấu trúc.",
        },
        {
            "kicker": "7 · ĐỘ TRỄ",
            "title": f"Prompt B chậm hơn {mean_ratio:.2f} lần (theo mean)",
            "chart": {
                "categories": ["Prompt A", "Prompt B"],
                "values": [
                    float(summary["variants"]["A"]["latency_mean_s"]),
                    float(summary["variants"]["B"]["latency_mean_s"]),
                ],
                "caption": f"mean: {a['mean']} s so với {b['mean']} s · "
                f"p50: {a['p50']} s so với {b['p50']} s ({p50_ratio:.2f} lần)",
            },
            "bullets": [
                "latency_s chỉ gồm model.generate, không gồm sandbox (exec_seconds).",
                "Cùng model/decoding/backend → khác biệt gắn với prompt, chưa rõ cơ chế.",
            ],
            "note": "Nói rõ đây là tương quan trong một lượt đo. Cần raw log để kiểm tra "
            "độ dài output trước khi giải thích nhân quả.",
        },
        {
            "kicker": "8 · LỖI",
            "title": "Cùng 3 ca fail, dạng lỗi hơi khác",
            "table": {
                "headers": ["Prompt", "none", "assertion", "runtime", "name"],
                "rows": [
                    ["A", "32", "1", "2", "0"],
                    ["B", "32", "0", "2", "1"],
                ],
                "widths": [1.6, 1.2, 1.5, 1.3, 1.2],
            },
            "bullets": [
                "Không có lỗi syntax, timeout hay generation_error trong lượt này.",
                "Chưa trích được mã/stderr thật vì file raw chưa có trong repo.",
            ],
            "note": "Không bịa ví dụ lỗi. Nếu được hỏi, trả lời đang chờ export raw từ Colab; "
            "sẽ bổ sung task_id + stderr vào mục 6.3.",
        },
        {
            "kicker": "9 · DEMO",
            "title": "Demo alpha: UI và CLI cùng một pipeline",
            "bullets": [
                "Gradio: nhập đề, chọn A/B, unit test, thông tin model/latency, nút chạy test.",
                "CLI: scripts/generate_cli.py --task-id ... --backend local --log ...",
                "src/pipeline.run_task dùng chung cho UI, CLI, smoke test, benchmark.",
                "Sandbox subprocess + env lọc + timeout 5s + guard best-effort.",
                "Kiểm chứng: 19 unit test OK · --check-ui → UI_OK · tag v0.1.0-alpha.",
            ],
            "note": "Nếu model không tải kịp: trình bày bằng record/log có sẵn, "
            "không đổi sang offline rồi gọi là kết quả thật.",
        },
        {
            "kicker": "10 · HẠN CHẾ",
            "title": "Những gì không được khẳng định",
            "bullets": [
                "35 bài tự biên soạn, 1 lần sinh greedy → không ngoại suy sang họ Llama.",
                "Chưa có p95 / ví dụ lỗi thật / đối chiếu từng dòng raw.",
                "Cấu hình kiến trúc đọc từ mirror công khai, chưa từ checkpoint gated.",
                "Sandbox chưa hardened (Windows: không giới hạn RAM, chưa cắt network).",
                "UI mới check khởi tạo; chưa test trình duyệt thật trên Colab.",
            ],
            "note": "Trả lời thẳng các giới hạn. Nhấn mạnh không dùng số paper và không tạo raw giả.",
        },
        {
            "kicker": "11 · KẾT LUẬN",
            "title": "Kết quả và đóng góp",
            "bullets": [
                f"Pipeline thật chạy được trên T4: {model_id} @ {revision[:12]}…",
                f"A = B = {a['pass']} pass@1, syntax 1.000; A nhanh hơn ({a['mean']} s so với {b['mean']} s).",
                "Không có bằng chứng Prompt B vượt Prompt A trong tập mẫu này.",
                "Đóng góp: pipeline tái dùng, sandbox, log/schema,rà soát có nguồn.",
                "Bước kế tiếp: export raw → p95 + ví dụ lỗi → tăng mẫu → test POSIX.",
            ],
            "note": "Chốt bằng câu trả lời RQ4. Nếu còn thời gian, mời hỏi về kiến trúc/log/license.",
        },
        {
            "kicker": "12 · Q&A",
            "title": "Câu hỏi thường gặp",
            "bullets": [
                "Vì sao không dùng endpoint? → inferenceProviderMapping trống.",
                "Vì sao 4-bit? → vừa VRAM T4 16 GiB; compute dtype fp16 trên T4.",
                "pass@1 tính sao? → 32/35, một lần sinh greedy mỗi bài.",
                "Sandbox có an toàn không? → best-effort, không phải container production.",
                "Số liệu ở đâu? → results/summary/… · mã nguồn tag v1.0.0.",
            ],
            "note": "Slide dự phòng; bỏ qua nếu hết thời gian. Mỗi thành viên nên trả lời được "
            "ít nhất một câu ở đây.",
        },
    ]


# ---------------------------------------------------------------------------
# PDF report (Markdown -> reportlab Platypus)
# ---------------------------------------------------------------------------
def setup_pdf_fonts() -> str:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib import colors  # noqa: F401

    candidates = [
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    ]
    bold_candidates = [
        Path(r"C:\Windows\Fonts\arialbd.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ]
    normal = next((p for p in candidates if p.exists()), None)
    if normal is None:
        return "Helvetica"
    pdfmetrics.registerFont(TTFont("ReportFont", str(normal)))
    bold = next((p for p in bold_candidates if p.exists()), None)
    if bold is not None:
        pdfmetrics.registerFont(TTFont("ReportFont-Bold", str(bold)))
        pdfmetrics.registerFontFamily(
            "ReportFont", normal="ReportFont", bold="ReportFont-Bold",
            italic="ReportFont", boldItalic="ReportFont-Bold",
        )
    else:
        pdfmetrics.registerFontFamily(
            "ReportFont", normal="ReportFont", bold="ReportFont",
            italic="ReportFont", boldItalic="ReportFont",
        )
    return "ReportFont"


def inline(text: str, font_name: str) -> str:
    escaped = html.escape(text, quote=False)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(
        r"`([^`]+)`",
        f'<font face="{font_name}" color="#0b5f6e">\\1</font>',
        escaped,
    )
    return escaped


def _split_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _is_separator(line: str) -> bool:
    cells = _split_row(line)
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c) for c in cells)


def markdown_flowables(md_text: str, font_name: str):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        KeepTogether,
        Paragraph,
        Preformatted,
        Spacer,
        Table,
        TableStyle,
    )

    base = dict(fontName=font_name, fontSize=9.3, leading=14, alignment=TA_LEFT)

    def style(name, **kwargs):
        return ParagraphStyle(name, **dict(base, **kwargs))

    title_style = style("TitleX", fontSize=19, leading=25,
                        textColor=colors.HexColor("#0c1826"), spaceAfter=10)
    h1_style = style("H1X", fontSize=13.5, leading=18,
                     textColor=colors.HexColor("#0b5f6e"), spaceBefore=14, spaceAfter=6)
    h2_style = style("H2X", fontSize=11, leading=15,
                     textColor=colors.HexColor("#123a4c"), spaceBefore=9, spaceAfter=4)
    body_style = style("BodyX", spaceAfter=6)
    quote_style = style("QuoteX", fontSize=9, leading=13.5,
                        leftIndent=10, textColor=colors.HexColor("#4a5a68"),
                        backColor=colors.HexColor("#f0f5f7"), spaceAfter=8,
                        borderPadding=5)
    bullet_style = style("BulletX", leftIndent=14, bulletIndent=3, spaceAfter=3)
    code_style = ParagraphStyle(
        "CodeX", fontName="Courier", fontSize=7.8, leading=10.2,
        backColor=colors.HexColor("#f2f5f7"), textColor=colors.HexColor("#263745"),
        borderPadding=6, leftIndent=4,
    )
    th_style = style("ThX", fontSize=8.5, leading=11.5, textColor=colors.white)
    td_style = style("TdX", fontSize=8.2, leading=11)
    caption_style = style("CapX", fontSize=8, leading=11,
                          textColor=colors.HexColor("#5a6772"), spaceBefore=2, spaceAfter=8)

    def is_special(line: str) -> bool:
        s = line.strip()
        return (
            not s
            or s.startswith(("# ", "## ", "### ", "> ", "- ", "```", "|"))
            or s.startswith("**Bảng ")
            or s.startswith("**Hình ")
        )

    lines = md_text.splitlines()
    flow = []
    i = 0
    avail = 210 * mm - 84  # A4 width minus margins, in points approximation
    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        if stripped.startswith("```"):
            i += 1
            block = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            i += 1
            flow.append(Preformatted("\n".join(block), code_style))
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and _is_separator(lines[i + 1]):
            headers = _split_row(stripped)
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(_split_row(lines[i]))
                i += 1
            weights = []
            for col in range(len(headers)):
                longest = max([len(headers[col])] + [len(r[col]) for r in rows if col < len(r)])
                weights.append(max(12, min(longest, 42)))
            total = sum(weights)
            widths = [max(52, avail * w / total) for w in weights]
            data = [[Paragraph(inline(h, font_name), th_style) for h in headers]]
            for row in rows:
                data.append([
                    Paragraph(inline(row[c] if c < len(row) else "", font_name), td_style)
                    for c in range(len(headers))
                ])
            table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#123a4c")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9d6de")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                 [colors.white, colors.HexColor("#f4f8fa")]),
            ]))
            flow.append(KeepTogether([table, Spacer(1, 3)]))
            continue

        if stripped.startswith("### "):
            flow.append(Paragraph(inline(stripped[4:], font_name), h2_style))
            i += 1
            continue
        if stripped.startswith("## "):
            flow.append(Paragraph(inline(stripped[3:], font_name), h1_style))
            i += 1
            continue
        if stripped.startswith("# "):
            flow.append(Paragraph(inline(stripped[2:], font_name), title_style))
            i += 1
            continue

        if stripped.startswith("> "):
            quoted = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quoted.append(lines[i].strip().lstrip(">").strip())
                i += 1
            flow.append(Paragraph(inline(" ".join(quoted), font_name), quote_style))
            continue

        if stripped.startswith("- "):
            items = []
            while i < len(lines) and lines[i].strip().startswith("- "):
                items.append(lines[i].strip()[2:])
                i += 1
            for item in items:
                flow.append(Paragraph(inline(item, font_name), bullet_style,
                                      bulletText="•"))
            flow.append(Spacer(1, 3))
            continue

        if stripped.startswith(("**Bảng ", "**Hình ")):
            flow.append(Paragraph(inline(stripped, font_name), caption_style))
            i += 1
            continue

        para = [stripped]
        i += 1
        while i < len(lines) and not is_special(lines[i]):
            para.append(lines[i].strip())
            i += 1
        flow.append(Paragraph(inline(" ".join(para), font_name), body_style))

    return flow


def build_report_pdf(font_name: str) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate

    md_text = REPORT_MD.read_text(encoding="utf-8")

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(font_name, 8)
        canvas.setFillColor(colors.HexColor("#5a6772"))
        canvas.drawString(42, 28, f"Llama Code Generation — báo cáo cuối — {DATE_LABEL}")
        canvas.drawRightString(A4[0] - 42, 28, f"Trang {doc.page}")
        canvas.setStrokeColor(colors.HexColor("#d9e2e8"))
        canvas.line(42, 40, A4[0] - 42, 40)
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(REPORT_PDF), pagesize=A4,
        leftMargin=42, rightMargin=42, topMargin=46, bottomMargin=52,
        title="Báo cáo cuối — Llama 3.1 8B sinh mã Python",
        author="Đạt · Hảo · Hiệp",
    )
    doc.build(markdown_flowables(md_text, font_name), onFirstPage=footer,
              onLaterPages=footer)


# ---------------------------------------------------------------------------
# Slides: PPTX + PDF backup from the same data
# ---------------------------------------------------------------------------
try:  # --check chạy được cả khi chưa cài reportlab
    from reportlab.platypus import Flowable
except ImportError:  # pragma: no cover

    class Flowable:  # type: ignore[no-redef]
        def __init__(self):
            self.width = 0
            self.height = 0


class BarChartFlowable(Flowable):
    """Small dependency-free bar chart used in the PDF slide backup."""

    def __init__(self, categories: list[str], values: list[float], width=430, height=150):
        super().__init__()
        self.categories = categories
        self.values = values
        self.width = width
        self.height = height

    def wrap(self, availWidth, availHeight):
        return min(self.width, availWidth), self.height

    def draw(self):
        from reportlab.lib import colors

        c = self.canv
        c.saveState()
        maximum = max(self.values) or 1.0
        base = 18
        plot_h = self.height - 42
        slot = self.width / len(self.values)
        bar_w = min(150, slot * 0.45)
        for idx, (label, value) in enumerate(zip(self.categories, self.values)):
            x = idx * slot + (slot - bar_w) / 2
            h = plot_h * value / maximum
            c.setFillColor(colors.HexColor("#2dd4bf"))
            c.rect(x, base, bar_w, h, stroke=0, fill=1)
            c.setFillColor(colors.HexColor("#ebf4fa"))
            c.setFont("ReportFont", 9)
            c.drawCentredString(x + bar_w / 2, base - 13, label)
            c.drawCentredString(x + bar_w / 2, base + h + 5, f"{value:.3f} s")
        c.setStrokeColor(colors.HexColor("#556b7d"))
        c.line(0, base, self.width, base)
        c.restoreState()


def build_slides_pdf(slides: list[dict], font_name: str) -> None:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import (
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    kicker_style = ParagraphStyle("SKick", fontName=font_name, fontSize=9, leading=12,
                                  textColor=colors.HexColor("#0b5f6e"), spaceAfter=4)
    title_style = ParagraphStyle("STitle", fontName=font_name, fontSize=20, leading=25,
                                 textColor=colors.HexColor("#0c1826"), spaceAfter=12)
    sub_style = ParagraphStyle("SSub", fontName=font_name, fontSize=12, leading=17,
                               textColor=colors.HexColor("#123a4c"), spaceAfter=10)
    bullet_style = ParagraphStyle("SBullet", fontName=font_name, fontSize=11, leading=16,
                                  leftIndent=14, bulletIndent=3, spaceAfter=6)
    note_style = ParagraphStyle("SNote", fontName=font_name, fontSize=8.5, leading=12,
                                textColor=colors.HexColor("#5a6772"), spaceBefore=8)
    th_style = ParagraphStyle("STh", fontName=font_name, fontSize=10, leading=13,
                              textColor=colors.white)
    td_style = ParagraphStyle("STd", fontName=font_name, fontSize=10, leading=13)

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(font_name, 8)
        canvas.setFillColor(colors.HexColor("#5a6772"))
        canvas.drawString(40, 22, f"Llama 3.1 8B · {DATE_LABEL} · run_id {RUN_ID}")
        canvas.drawRightString(landscape(A4)[0] - 40, 22, f"Slide {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(SLIDES_PDF), pagesize=landscape(A4),
        leftMargin=40, rightMargin=40, topMargin=40, bottomMargin=42,
        title="Slide — Llama 3.1 8B sinh mã Python", author="Đạt · Hảo · Hiệp",
    )
    flow = []
    for idx, slide in enumerate(slides):
        if idx:
            flow.append(PageBreak())
        flow.append(Paragraph(inline(slide["kicker"], font_name), kicker_style))
        flow.append(Paragraph(inline(slide["title"], font_name), title_style))
        if slide.get("subtitle"):
            flow.append(Paragraph(inline(slide["subtitle"], font_name), sub_style))
        for bullet in slide.get("bullets", []):
            flow.append(Paragraph(inline(bullet, font_name), bullet_style, bulletText="•"))
        if slide.get("table"):
            tbl = slide["table"]
            data = [[Paragraph(inline(h, font_name), th_style) for h in tbl["headers"]]]
            for row in tbl["rows"]:
                data.append([Paragraph(inline(cell, font_name), td_style) for cell in row])
            n = len(tbl["headers"])
            widths = [min(260, 760 / n) if n else 760 / max(n, 1)]
            table = Table(data, colWidths=widths, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#123a4c")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c9d6de")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                 [colors.white, colors.HexColor("#eef4f7")]),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]))
            flow.append(table)
        if slide.get("chart"):
            chart = slide["chart"]
            flow.append(Spacer(1, 8))
            flow.append(BarChartFlowable(chart["categories"], chart["values"]))
            flow.append(Paragraph(inline(chart["caption"], font_name), note_style))
        if slide.get("note"):
            flow.append(Paragraph("Ghi chú thuyết trình: " + inline(slide["note"], font_name),
                                  note_style))
    doc.build(flow, onFirstPage=footer, onLaterPages=footer)


def build_slides_pptx(slides: list[dict]) -> None:
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.util import Inches, Pt

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    def rgb(tuple3):
        return RGBColor(*tuple3)

    def textbox(slide, left, top, width, height, text, size=18, bold=False,
                color=TEXT, align=None):
        shape = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        tf = shape.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = 0
        tf.margin_top = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.text = text
        p.font.name = "Arial"
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = rgb(color)
        if align is not None:
            p.alignment = align
        return shape

    for slide_data in slides:
        slide = prs.slides.add_slide(blank)
        bg = slide.background.fill
        bg.solid()
        bg.fore_color.rgb = rgb(BG)

        panel = slide.shapes.add_shape(1, Inches(0.45), Inches(0.38), Inches(12.45), Inches(6.65))
        panel.fill.solid()
        panel.fill.fore_color.rgb = rgb(PANEL)
        panel.line.fill.background()
        panel.shadow.inherit = False

        textbox(slide, 0.72, 0.62, 11.8, 0.32, slide_data["kicker"], size=11,
                bold=True, color=ACCENT)
        cover = slide_data.get("kind") == "cover"
        textbox(slide, 0.72, 1.05, 11.9, 1.25 if cover else 0.95,
                slide_data["title"], size=32 if cover else 26, bold=True)
        y = 2.05 if cover else 1.75
        if slide_data.get("subtitle"):
            textbox(slide, 0.72, y, 11.8, 0.6, slide_data["subtitle"], size=17, color=MUTED)
            y += 0.75

        for bullet in slide_data.get("bullets", []):
            textbox(slide, 0.78, y, 11.7, 0.5, "• " + bullet, size=15.5)
            y += 0.56

        if slide_data.get("table"):
            tbl = slide_data["table"]
            rows, cols = len(tbl["rows"]) + 1, len(tbl["headers"])
            height = 0.42 * rows
            shape = slide.shapes.add_table(rows, cols, Inches(0.78), Inches(y + 0.1),
                                           Inches(11.7), Inches(height))
            table = shape.table
            ratios = tbl.get("widths") or [1] * cols
            total = sum(ratios)
            for c, ratio in enumerate(ratios):
                table.columns[c].width = Inches(11.7 * ratio / total)
            for c, header in enumerate(tbl["headers"]):
                cell = table.cell(0, c)
                cell.text = header
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb((18, 58, 76))
                for p in cell.text_frame.paragraphs:
                    p.font.name = "Arial"
                    p.font.size = Pt(12)
                    p.font.bold = True
                    p.font.color.rgb = rgb(TEXT)
            for r, row in enumerate(tbl["rows"], start=1):
                for c, value in enumerate(row):
                    cell = table.cell(r, c)
                    cell.text = value
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = rgb(PANEL if r % 2 else (26, 48, 68))
                    for p in cell.text_frame.paragraphs:
                        p.font.name = "Arial"
                        p.font.size = Pt(11.5)
                        p.font.color.rgb = rgb(TEXT)
            y += height + 0.35

        if slide_data.get("chart"):
            chart = slide_data["chart"]
            values = chart["values"]
            maximum = max(values) or 1.0
            base_y = y + 2.15
            for idx, (label, value) in enumerate(zip(chart["categories"], values)):
                x = 1.0 + idx * 5.5
                bar_h = 2.0 * value / maximum
                bar = slide.shapes.add_shape(1, Inches(x), Inches(base_y - bar_h),
                                             Inches(2.4), Inches(bar_h))
                bar.fill.solid()
                bar.fill.fore_color.rgb = rgb(ACCENT)
                bar.line.fill.background()
                textbox(slide, x, base_y - bar_h - 0.38, 3.0, 0.3,
                        f"{value:.3f} s", size=15, bold=True, color=ACCENT)
                textbox(slide, x, base_y + 0.12, 3.0, 0.3, label, size=13, color=MUTED)
            textbox(slide, 0.78, base_y + 0.62, 11.6, 0.4, chart["caption"],
                    size=12.5, color=MUTED)

        textbox(slide, 0.72, 6.82, 11.8, 0.25,
                f"Nguồn: run_id {RUN_ID} · offline=false · {DATE_LABEL} · slide {len(prs.slides)}",
                size=9, color=MUTED)

        if slide_data.get("note"):
            slide.notes_slide.notes_text_frame.text = slide_data["note"]

    prs.save(str(SLIDES_PPTX))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def check(summary: dict, slides: list[dict]) -> None:
    lines = variant_lines(summary)
    md_text = REPORT_MD.read_text(encoding="utf-8")
    required = [
        RUN_ID, "0.914", "32/35", "1.000",
        lines["A"]["mean"], lines["B"]["mean"],
        lines["A"]["p50"], lines["B"]["p50"],
        summary["model"]["model_id"], summary["model"]["revision"],
    ]
    missing = [value for value in required if value not in md_text]
    if missing:
        raise ValueError(f"report_final.md thiếu số liệu khóa: {missing}")
    if len(slides) < 10:
        raise ValueError("slide chưa đủ cấu trúc 10–15 slide")
    for slide in slides:
        if not slide.get("title") or not slide.get("note"):
            raise ValueError(f"slide thiếu title/note: {slide}")
    print("ARTIFACTS_CONSISTENT")
    print(f"run_id={RUN_ID} slides={len(slides)} report_source={REPORT_MD.name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="chỉ đối chiếu số liệu, không ghi file")
    args = parser.parse_args()

    summary = load_summary()
    slides = build_slides(summary)
    if args.check:
        check(summary, slides)
        return 0

    font_name = setup_pdf_fonts()
    build_report_pdf(font_name)
    build_slides_pdf(slides, font_name)
    build_slides_pptx(slides)
    for path in (REPORT_PDF, SLIDES_PDF, SLIDES_PPTX):
        if not path.exists() or path.stat().st_size < 1024:
            raise RuntimeError(f"artifact không hợp lệ: {path}")
        print(f"OK {path.relative_to(ROOT)} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
