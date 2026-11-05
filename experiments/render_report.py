"""Render a markdown report in results/reports/ to PDF.

Markdown -> HTML with markdown-it-py, then HTML -> PDF with headless Edge or Chrome. Relative image
paths resolve against the markdown file's folder, so report and PDF show the same plots.

Usage:  python -m experiments.render_report [--md results/reports/PRELIMINARY_REPORT.md] [--pdf ...]
"""
import argparse
import html
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

from markdown_it import MarkdownIt

from astsearch.paths import REPORTS

BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    "msedge", "google-chrome", "chromium", "chrome",
]

# Print stylesheet: US Letter, page numbers, compact tables, figures kept together with their captions.
CSS = """
@page {
  size: Letter;
  margin: 15mm 15mm 16mm;
  @bottom-right { content: counter(page) " / " counter(pages); font: 8pt "Segoe UI", sans-serif; color: #8a8985; }
}
* { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
html { font-size: 10pt; }
body { margin: 0; font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; color: #1f1f1e; line-height: 1.45; }
h1 { font-size: 17pt; line-height: 1.2; margin: 0 0 10pt; }
h2 { font-size: 13pt; margin: 18pt 0 6pt; padding-bottom: 3pt; border-bottom: 1px solid #dcdbd6; break-after: avoid; }
h3 { font-size: 11pt; margin: 14pt 0 5pt; break-after: avoid; }
p { margin: 0 0 6pt; orphans: 3; widows: 3; }
p:has(+ ul), p:has(+ ol) { break-after: avoid; }   /* keep a lead-in line with its list */
ul, ol { margin: 0 0 6pt; padding-left: 16pt; }
li { margin: 2pt 0; }
li > ul, li > ol { margin: 2pt 0 0; }
hr { border: 0; border-top: 1px solid #dcdbd6; margin: 12pt 0; }
strong { font-weight: 650; }
code { font-family: Consolas, "Cascadia Mono", monospace; font-size: 0.88em; background: #f1f0ec;
       border-radius: 3px; padding: 0.5pt 3pt; }
table { width: 100%; border-collapse: collapse; margin: 6pt 0 10pt; font-size: 8.8pt; line-height: 1.35;
        break-inside: avoid; }
th, td { border: 1px solid #dcdbd6; padding: 3pt 5pt; text-align: left; vertical-align: top; }
th { background: #f1f0ec; font-weight: 600; }
table:has(th:nth-child(4)) td:not(:first-child) { white-space: nowrap; }   /* results tables: numbers on one line */
/* A figure is a paragraph holding an image, optionally followed by an italic caption line. */
p:has(> img) { break-inside: avoid; margin: 8pt 0 10pt; }
p > img { display: block; margin: 0 auto 4pt; max-width: 100%; }
img[src$="_anytime.png"] { width: 66%; }
img[src$="_bars.png"] { width: 92%; }
p > img + em { display: block; font-size: 8.8pt; color: #52514e; text-align: center; padding: 0 5%; }
"""


def find_browser(preferred: str | None) -> str:
    for cand in ([preferred] if preferred else []) + BROWSERS:
        path = cand if os.path.isfile(cand) else shutil.which(cand)
        if path:
            return path
    sys.exit("No Edge/Chrome found; pass --browser <path to a Chromium-based browser>.")


def markdown_to_html(md_path: pathlib.Path) -> str:
    text = md_path.read_text(encoding="utf-8")
    title = next((line[2:].strip() for line in text.splitlines() if line.startswith("# ")), md_path.stem)
    body = MarkdownIt("commonmark", {"html": True}).enable("table").render(text)
    base = md_path.parent.resolve().as_uri() + "/"   # relative image paths resolve from the report's folder
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><base href="{base}">'
            f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body>{body}</body></html>")


def html_to_pdf(page: str, pdf_path: pathlib.Path, browser: str) -> None:
    # A throwaway profile keeps the headless browser away from the user's normal browser session.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        html_path = pathlib.Path(tmp) / "report.html"
        html_path.write_text(page, encoding="utf-8")
        cmd = [browser, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
               "--disable-extensions", f"--user-data-dir={pathlib.Path(tmp) / 'profile'}",
               "--no-pdf-header-footer", "--print-to-pdf-no-header",  # new / old spelling of the same flag
               f"--print-to-pdf={pdf_path}", html_path.as_uri()]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0 or not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        sys.exit(f"PDF rendering failed (exit {proc.returncode}):\n{proc.stderr[-2000:]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--md", type=pathlib.Path, default=REPORTS / "PRELIMINARY_REPORT.md")
    ap.add_argument("--pdf", type=pathlib.Path, default=REPORTS / "PRELIMINARY_REPORT.pdf")
    ap.add_argument("--browser", help="path to Edge/Chrome (auto-detected by default)")
    args = ap.parse_args()

    pdf_path = args.pdf.resolve()
    pdf_path.unlink(missing_ok=True)   # so a failed run can never leave a stale PDF looking fresh
    html_to_pdf(markdown_to_html(args.md.resolve()), pdf_path, find_browser(args.browser))
    print(f"wrote {pdf_path} ({pdf_path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
