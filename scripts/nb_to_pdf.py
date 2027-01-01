"""
nb_to_pdf.py  —  Convert a Jupyter notebook to a results-only PDF summary.
Includes: markdown cells, text metric outputs, chart images.
Excludes: code source, progress bars, stderr, setup/upload cells.

Usage:
    python nb_to_pdf.py notebook.ipynb [output.pdf]
"""

import json
import base64
import sys
import io
import re
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image,
    HRFlowable, Preformatted, KeepTogether
)

IMG_MAX_WIDTH  = 14 * cm
IMG_MAX_HEIGHT = 10 * cm

# Cells whose source matches any of these patterns are skipped entirely.
_SETUP_PATTERNS = [
    r"^\s*!pip\s+install",
    r"from google\.colab import",
    r"userdata\.get\(",
    r"\blogin\s*\(",
    r"hf_api\.upload",
    r"hf_api\.create_repo",
    r"raise SystemExit",
]
_SETUP_RE = re.compile("|".join(_SETUP_PATTERNS), re.MULTILINE)

# text/plain outputs that are purely noise (tqdm bars, IPython stubs).
_NOISE_TEXT_RE = re.compile(
    r"%\|"           # tqdm bar
    r"|(?:\?B/s)"    # download speed
    r"|(?:\?it/s)"   # iter speed
    r"|it \["        # tqdm prefix
    r"|<IPython\.core\.display"
    r"|<Figure size"
    r"|TrainOutput\("
)

# Stdout lines to drop (progress bar lines).
_PROGRESS_LINE_RE = re.compile(r"%\||00:00<|\?B/s|\?it/s|it \[")


def build_styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "nb_title", parent=base["Title"],
            fontSize=18, spaceAfter=6,
        ),
        "h1": ParagraphStyle(
            "nb_h1", parent=base["Heading1"],
            fontSize=14, spaceBefore=12, spaceAfter=4,
            textColor=colors.HexColor("#1a1a2e"),
        ),
        "h2": ParagraphStyle(
            "nb_h2", parent=base["Heading2"],
            fontSize=12, spaceBefore=8, spaceAfter=3,
            textColor=colors.HexColor("#16213e"),
        ),
        "body": ParagraphStyle(
            "nb_body", parent=base["Normal"],
            fontSize=9, leading=13,
        ),
        "output": ParagraphStyle(
            "nb_output", parent=base["Normal"],
            fontSize=8, leading=11,
            fontName="Courier",
            textColor=colors.HexColor("#1a6b1a"),
            backColor=colors.HexColor("#f0fff0"),
            leftIndent=6,
        ),
    }


def fit_image(img_bytes: bytes) -> Image:
    buf = io.BytesIO(img_bytes)
    img = Image(buf)
    w, h = img.imageWidth, img.imageHeight
    scale = min(IMG_MAX_WIDTH / w, IMG_MAX_HEIGHT / h, 1.0)
    img.drawWidth  = w * scale
    img.drawHeight = h * scale
    return img


def render_markdown(src: str, styles: dict) -> list:
    flowables = []
    for line in src.splitlines():
        line = line.strip()
        if not line:
            flowables.append(Spacer(1, 4))
        elif line.startswith("### "):
            flowables.append(Paragraph(line[4:], styles["h2"]))
        elif line.startswith("## "):
            flowables.append(Paragraph(line[3:], styles["h1"]))
        elif line.startswith("# "):
            flowables.append(Paragraph(line[2:], styles["h1"]))
        else:
            safe = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            flowables.append(Paragraph(safe, styles["body"]))
    return flowables


def _clean_stdout(text: str) -> str:
    """Drop progress-bar lines; keep result/metric lines."""
    kept = [ln for ln in text.splitlines(keepends=True)
            if not _PROGRESS_LINE_RE.search(ln)]
    return "".join(kept).strip()


def render_outputs(outputs: list, styles: dict) -> list:
    flowables = []
    for out in outputs:
        otype = out.get("output_type", "")

        # ── stderr: always skip ───────────────────────────────────────────────
        if otype == "stream" and out.get("name") == "stderr":
            continue

        # ── stdout: filter progress bars, keep results ────────────────────────
        if otype == "stream" and out.get("name") == "stdout":
            text = _clean_stdout("".join(out.get("text", [])))
            if text:
                safe = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                flowables.append(Preformatted(safe, styles["output"]))
                flowables.append(Spacer(1, 4))
            continue

        # ── display_data / execute_result ─────────────────────────────────────
        if otype in ("execute_result", "display_data"):
            data = out.get("data", {})

            # image first (some writers store base64 as a list of lines)
            img_b64 = data.get("image/png") or data.get("image/jpeg")
            if img_b64:
                if isinstance(img_b64, list):
                    img_b64 = "".join(img_b64)
                flowables.append(Spacer(1, 4))
                flowables.append(fit_image(base64.b64decode(img_b64)))
                flowables.append(Spacer(1, 6))

            # text/plain — skip noise, keep real output
            plain = "".join(data.get("text/plain", []))
            if plain and not _NOISE_TEXT_RE.search(plain):
                safe = plain.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                flowables.append(Preformatted(safe, styles["output"]))
                flowables.append(Spacer(1, 3))

        # ── errors ───────────────────────────────────────────────────────────
        if otype == "error":
            ename  = out.get("ename", "Error")
            evalue = out.get("evalue", "")
            flowables.append(
                Paragraph(f"<font color='red'>{ename}: {evalue}</font>", styles["body"])
            )

    return flowables


def notebook_to_pdf(nb_path: str, out_path: str):
    nb      = json.loads(Path(nb_path).read_text(encoding="utf-8"))
    cells   = nb.get("cells", [])
    nb_name = Path(nb_path).stem

    doc = SimpleDocTemplate(
        out_path, pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm,  bottomMargin=2*cm,
        title=f"Training Summary — {nb_name}",
    )

    n_imgs = sum(any(k in o.get("data", {}) for k in ("image/png", "image/jpeg"))
                 for c in cells for o in c.get("outputs", []))
    if not n_imgs:
        print("⚠ notebook has no saved image outputs; run it and save with outputs "
              "(e.g. download .ipynb from Colab after running) to get charts")

    styles = build_styles()
    story  = []

    story.append(Paragraph("Training Summary", styles["title"]))
    story.append(Paragraph(nb_name, styles["h2"]))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.grey))
    story.append(Spacer(1, 12))

    for cell in cells:
        ctype = cell.get("cell_type", "")
        src   = "".join(cell.get("source", [])).strip()
        if not src:
            continue

        if ctype == "markdown":
            block = render_markdown(src, styles)
            if block:
                block.append(Spacer(1, 6))
                story += block

        elif ctype == "code":
            # skip boilerplate/setup cells
            if _SETUP_RE.search(src):
                continue

            out_flowables = render_outputs(cell.get("outputs", []), styles)
            if not out_flowables:
                continue  # nothing useful to show

            out_flowables.append(Spacer(1, 6))
            story += out_flowables

    doc.build(story)
    print(f"✓ PDF saved to: {out_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python nb_to_pdf.py notebook.ipynb [output.pdf]")
        sys.exit(1)

    nb_path  = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else Path(nb_path).stem + "_summary.pdf"
    notebook_to_pdf(nb_path, out_path)
