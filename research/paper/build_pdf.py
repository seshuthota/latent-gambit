"""Build <stem>.html (self-contained, figures inlined) and <stem>.pdf from <stem>.md; stem defaults to PAPER.
Usage: build_pdf.py [PAPER_v1]
Run with research/explainer/.venv/bin/python (has `markdown`); PDF via headless Chrome."""
import base64
import re
import subprocess
import sys
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
STEM = sys.argv[1] if len(sys.argv) > 1 else "PAPER"
src = (HERE / f"{STEM}.md").read_text()
src = re.sub(r"^---\n.*?\n---\n", "", src, flags=re.S)  # drop YAML header
# python-markdown needs a blank line before a list that directly follows a paragraph line
lines, out = src.split("\n"), []
islist = lambda s: re.match(r"^\s*(?:[-*]|\d+\.)\s", s) is not None  # noqa: E731
for i, ln in enumerate(lines):
    prev = out[-1] if out else ""
    if islist(ln) and not ln.startswith(" ") and prev.strip() and not islist(prev) and not prev.startswith(" ") \
            and not prev.startswith("|"):
        out.append("")
    out.append(ln)
src = "\n".join(out)
# nested items are indented 2 spaces in the source; python-markdown needs 4
src = re.sub(r"^( +)(?=(?:[-*]|\d+\.)\s)", lambda m: m.group(1) * 2, src, flags=re.M)
body = markdown.markdown(src, extensions=["tables", "sane_lists"])


def inline(m):
    p = HERE / m.group(1)
    return f'src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}"'


body = re.sub(r'src="(figs/[^"]+\.png)"', inline, body)
body = re.sub(r'<p><img alt="([^"]*)" (src="[^"]+") /></p>',
              r'<figure><img \2 alt="\1"/><figcaption>\1</figcaption></figure>', body)
css = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: 'Charter','Georgia',serif; font-size: 10.5pt; line-height: 1.45; max-width: 820px; margin: auto; color:#111; }
h1 { font-size: 18pt; line-height: 1.25; } h2 { font-size: 13pt; margin-top: 1.4em; border-bottom: 1px solid #ccc; }
table { border-collapse: collapse; font-size: 9pt; margin: .8em 0; } th, td { border: 1px solid #bbb; padding: 3px 6px; }
th { background: #f0f0f0; } code { font-size: 9pt; background: #f4f4f4; padding: 0 2px; }
figure { margin: 1em 0; page-break-inside: avoid; } figure img { max-width: 100%; } figcaption { font-size: 9pt; color: #444; }
tr, li { page-break-inside: avoid; }
"""
html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>A Brake in the Last Layer (draft)</title><style>{css}</style></head><body>{body}</body></html>"
(HERE / f"{STEM}.html").write_text(html)
chrome = Path.home() / ".local/bin/google-chrome"
subprocess.run([str(chrome), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={HERE / f'{STEM}.pdf'}", (HERE / f"{STEM}.html").as_uri()], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
print(f"wrote {STEM}.html and {STEM}.pdf")
