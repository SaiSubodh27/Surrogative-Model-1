"""
Convert IonCast_Master_Textbook.md into a complete, publication-grade PDF book.
"""
import os
import re
import shutil
import subprocess
from pathlib import Path
import markdown

WORKSPACE = Path(r"c:\Users\saisu\OneDrive\Desktop\Surroggative modesl")
MD_FILE = WORKSPACE / "docs" / "IonCast_Master_Textbook.md"
HTML_FILE = WORKSPACE / "docs" / "IonCast_Master_Textbook.html"
PDF_FILE = WORKSPACE / "docs" / "IonCast_Master_Textbook.pdf"
PACKAGE_PDF_FILE = WORKSPACE / "Surrogate_models_Colab_Package" / "docs" / "IonCast_Master_Textbook.pdf"

if not MD_FILE.exists():
    raise FileNotFoundError(f"Markdown file not found: {MD_FILE}")

with open(MD_FILE, "r", encoding="utf-8") as f:
    raw_md = f.read()

# Convert Markdown to HTML with extensions
extensions = ["extra", "codehilite", "tables", "toc", "fenced_code", "nl2br"]
md_html = markdown.markdown(raw_md, extensions=extensions)

# Build full standalone HTML with beautiful academic/textbook CSS
full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>IonCast & OBLiEx: Complete Master Technical Textbook</title>
<script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Fira+Code:wght@400;500&display=swap');

    @page {{
        size: A4;
        margin: 20mm 18mm 20mm 18mm;
        @bottom-right {{
            content: "Page " counter(page);
            font-family: 'Inter', sans-serif;
            font-size: 8pt;
            color: #64748b;
        }}
        @bottom-left {{
            content: "IonCast & OBLiEx: Technical Textbook";
            font-family: 'Inter', sans-serif;
            font-size: 8pt;
            color: #94a3b8;
        }}
    }}

    * {{
        box-sizing: border-box;
        -webkit-print-color-adjust: exact !important;
        print-color-adjust: exact !important;
    }}

    body {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        color: #1e293b;
        background-color: #ffffff;
        line-height: 1.6;
        font-size: 9pt;
        margin: 0;
        padding: 0;
    }}

    /* Title & Part Dividers */
    h1 {{
        font-size: 18pt;
        font-weight: 800;
        color: #0f172a;
        margin: 24px 0 12px 0;
        line-height: 1.25;
        border-bottom: 3px solid #2563eb;
        padding-bottom: 6px;
        page-break-after: avoid;
    }}

    h1:first-of-type {{
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #2563eb 100%);
        color: #ffffff;
        padding: 22px 24px;
        border-radius: 10px;
        border-bottom: none;
        margin-bottom: 20px;
    }}

    h2 {{
        font-size: 13pt;
        font-weight: 700;
        color: #1e3a8a;
        margin: 20px 0 8px 0;
        padding-bottom: 4px;
        border-bottom: 1.5px solid #cbd5e1;
        page-break-after: avoid;
    }}

    h3 {{
        font-size: 10.5pt;
        font-weight: 600;
        color: #0f172a;
        margin: 14px 0 6px 0;
        page-break-after: avoid;
    }}

    h4 {{
        font-size: 9.5pt;
        font-weight: 600;
        color: #334155;
        margin: 10px 0 4px 0;
        page-break-after: avoid;
    }}

    p {{
        margin: 0 0 8px 0;
        color: #334155;
        text-align: justify;
    }}

    ul, ol {{
        margin: 0 0 10px 0;
        padding-left: 20px;
        color: #334155;
    }}

    li {{
        margin-bottom: 4px;
    }}

    strong {{
        color: #0f172a;
    }}

    /* Tables */
    table {{
        width: 100%;
        border-collapse: collapse;
        margin: 12px 0 16px 0;
        font-size: 8pt;
        page-break-inside: avoid;
    }}

    th {{
        background: #f1f5f9;
        color: #0f172a;
        font-weight: 700;
        text-align: left;
        padding: 6px 8px;
        border: 1px solid #cbd5e1;
        font-size: 8pt;
        text-transform: uppercase;
        letter-spacing: 0.02em;
    }}

    td {{
        padding: 5px 8px;
        border: 1px solid #e2e8f0;
        color: #334155;
        vertical-align: top;
    }}

    tr:nth-child(even) td {{
        background: #f8fafc;
    }}

    /* Code Blocks */
    pre {{
        background: #0f172a;
        color: #e2e8f0;
        padding: 10px 12px;
        border-radius: 6px;
        font-family: 'Fira Code', monospace;
        font-size: 7.5pt;
        line-height: 1.45;
        overflow-x: hidden;
        border: 1px solid #334155;
        margin: 8px 0 12px 0;
        page-break-inside: avoid;
        white-space: pre-wrap;
    }}

    code {{
        font-family: 'Fira Code', monospace;
        font-size: 8pt;
        color: #0284c7;
        background: #f1f5f9;
        padding: 1px 4px;
        border-radius: 3px;
    }}

    pre code {{
        color: #e2e8f0;
        background: transparent;
        padding: 0;
    }}

    /* Blockquotes & Callouts */
    blockquote {{
        background: #eff6ff;
        border-left: 4px solid #3b82f6;
        margin: 10px 0 12px 0;
        padding: 8px 14px;
        border-radius: 0 6px 6px 0;
        color: #1e3a8a;
        font-style: normal;
        page-break-inside: avoid;
    }}

    blockquote p {{
        color: #1e40af;
        margin: 0;
    }}

    /* Dividers and Spacing */
    hr {{
        border: 0;
        height: 1px;
        background: #e2e8f0;
        margin: 18px 0;
    }}

    .page-break {{
        page-break-before: always;
    }}
</style>
</head>
<body>

{md_html}

</body>
</html>
"""

# Write HTML file
with open(HTML_FILE, "w", encoding="utf-8") as f:
    f.write(full_html)

print(f"[OK] Wrote rendered HTML to: {HTML_FILE}")

# Locate browser
browser_exec = None
for candidate in [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"
]:
    if os.path.exists(candidate):
        browser_exec = candidate
        break

if not browser_exec:
    raise RuntimeError("No Chrome or Edge browser executable found for printing.")

print(f"[INFO] Rendering PDF using: {browser_exec}")

# Print to PDF using Headless Chrome/Edge
cmd = [
    browser_exec,
    "--headless",
    "--disable-gpu",
    "--no-pdf-header-footer",
    f"--print-to-pdf={PDF_FILE}",
    str(HTML_FILE.resolve())
]

subprocess.run(cmd, check=True)
print(f"[SUCCESS] Master Textbook PDF created at: {PDF_FILE}")

# Copy to package docs
PACKAGE_PDF_FILE.parent.mkdir(parents=True, exist_ok=True)
shutil.copy(PDF_FILE, PACKAGE_PDF_FILE)
print(f"[SUCCESS] Copied PDF to package at: {PACKAGE_PDF_FILE}")
print(f"File size: {os.path.getsize(PDF_FILE)} bytes")
