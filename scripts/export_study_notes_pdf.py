"""
Render docs/3D_MODELLING_STUDY_NOTES.md into a styled, print-ready PDF:
docs/3D_Modelling_Comprehensive_Study_Notes.pdf
using local HTML + headless Chrome (zero external CDN dependencies).
"""

import re
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MD_PATH = PROJECT_ROOT / "docs" / "3D_MODELLING_STUDY_NOTES.md"
HTML_PATH = PROJECT_ROOT / "docs" / "3D_MODELLING_STUDY_NOTES.html"
PDF_PATH = PROJECT_ROOT / "docs" / "3D_Modelling_Comprehensive_Study_Notes.pdf"
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def _latex_to_html(expr: str) -> str:
    """Convert simple LaTeX math spans in the study notes to clean HTML."""
    rep = [
        (r"\\mathbf\{([^}]+)\}", r"<b>\1</b>"),
        (r"\\hat\{([^}]+)\}", r"\1&#770;"),
        (r"\\text\{([^}]+)\}", r"\1"),
        (r"\\big\(", "("),
        (r"\\big\)", ")"),
        (r"\\left\[", "["),
        (r"\\right\]", "]"),
        (r"\\sum_\{([^}]+)\}\^\{([^}]+)\}", r"&sum;<sub>\1</sub><sup>\2</sup>"),
        (r"\\sum_\{([^}]+)\}", r"&sum;<sub>\1</sub>"),
        (r"\\sum", "&sum;"),
        (r"\\frac\{1\}\{n\}", "1/<i>n</i>"),
        (r"\\frac\{1\}\{\|\\nabla s\(\\mathbf\{x\}\)\|\}", "1 / ||&nabla;<i>s</i>(<b>x</b>)||"),
        (r"\\log_2", "log<sub>2</sub>"),
        (r"\\max_\{([^}]+)\}", r"max<sub>\1</sub>"),
        (r"\\neq", "&ne;"),
        (r"\\propto", "&prop;"),
        (r"\\equiv", "&equiv;"),
        (r"\\rightarrow", "&rarr;"),
        (r"\\pm", "&plusmn;"),
        (r"\\times", "&times;"),
        (r"\\cdot", "&middot;"),
        (r"\\qquad", "&nbsp;&nbsp;&nbsp;&nbsp;"),
        (r"\\,", "&thinsp;"),
        (r"\\\|", "||"),
        (r"\\nabla", "&nabla;"),
        (r"\\theta", "&theta;"),
        (r"\\Phi", "&Phi;"),
        (r"\\phi", "&phi;"),
        (r"\\alpha", "&alpha;"),
        (r"\\beta", "&beta;"),
        (r"\\kappa", "&kappa;"),
        (r"\\Omega", "&Omega;"),
        (r"\\sigma", "&sigma;"),
        (r"\\chi", "&chi;"),
        (r"\\epsilon", "&epsilon;"),
        (r"\\lambda", "&lambda;"),
        (r"\\gamma", "&gamma;"),
        (r"\\mathbf\{1\}", "<b>1</b>"),
        (r"_\{([^}]+)\}", r"<sub>\1</sub>"),
        (r"\^\{([^}]+)\}", r"<sup>\1</sup>"),
        (r"_([A-Za-z0-9])", r"<sub>\1</sub>"),
        (r"\^([A-Za-z0-9\-])", r"<sup>\1</sup>"),
    ]
    out = expr
    for pat, sub in rep:
        out = re.sub(pat, sub, out)
    out = out.replace("{", "").replace("}", "")
    return out


def _inline_format(text: str) -> str:
    """Format inline display math, inline math, bold, italics, and code."""
    # Inline math $...$
    def _math_sub(m):
        return f'<span class="math">{_latex_to_html(m.group(1))}</span>'

    text = re.sub(r"\$([^\$]+)\$", _math_sub, text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", text)
    return text


def md_to_html(md_text: str) -> str:
    lines = md_text.splitlines()
    html_parts = []
    i = 0
    in_ul = False
    in_ol = False

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            html_parts.append("</ul>")
            in_ul = False
        if in_ol:
            html_parts.append("</ol>")
            in_ol = False

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            close_lists()
            i += 1
            continue

        if stripped == "---":
            close_lists()
            html_parts.append("<hr/>")
            i += 1
            continue

        # Display math $$...$$
        if stripped.startswith("$$") and stripped.endswith("$$"):
            close_lists()
            eq = _latex_to_html(stripped[2:-2].strip())
            html_parts.append(f'<div class="eq-block">{eq}</div>')
            i += 1
            continue

        # Headings
        if stripped.startswith("### "):
            close_lists()
            html_parts.append(f"<h3>{_inline_format(stripped[4:])}</h3>")
            i += 1
            continue
        if stripped.startswith("## "):
            close_lists()
            html_parts.append(f"<h2>{_inline_format(stripped[3:])}</h2>")
            i += 1
            continue
        if stripped.startswith("# "):
            close_lists()
            html_parts.append(f"<h1>{_inline_format(stripped[2:])}</h1>")
            i += 1
            continue

        # Markdown table
        if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|---"):
            close_lists()
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2  # skip separator
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rows.append(row)
                i += 1
            tbl = ["<table><thead><tr>"]
            for h in headers:
                tbl.append(f"<th>{_inline_format(h)}</th>")
            tbl.append("</tr></thead><tbody>")
            for r in rows:
                tbl.append("<tr>")
                for c in r:
                    tbl.append(f"<td>{_inline_format(c)}</td>")
                tbl.append("</tr>")
            tbl.append("</tbody></table>")
            html_parts.append("".join(tbl))
            continue

        # Unordered list
        if stripped.startswith("- "):
            if in_ol:
                html_parts.append("</ol>")
                in_ol = False
            if not in_ul:
                html_parts.append("<ul>")
                in_ul = True
            html_parts.append(f"<li>{_inline_format(stripped[2:])}</li>")
            i += 1
            continue

        # Indented sub-bullet
        if re.match(r"^\s{2,}[-\*]\s+", line):
            content = re.sub(r"^\s+[-\*]\s+", "", line)
            html_parts.append(f'<li class="sub-li">{_inline_format(content)}</li>')
            i += 1
            continue

        # Ordered list (preserve exact number so nested bullets don't reset to 1)
        m_ol = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if m_ol:
            if in_ul:
                html_parts.append("</ul>")
                in_ul = False
            num = int(m_ol.group(1))
            if not in_ol:
                html_parts.append(f'<ol start="{num}">')
                in_ol = True
            html_parts.append(f"<li>{_inline_format(m_ol.group(2))}</li>")
            i += 1
            continue

        # Indented numbered sub-list
        m_sub_ol = re.match(r"^\s{2,}(\d+)\.\s+(.*)$", line)
        if m_sub_ol:
            html_parts.append(f'<li class="sub-li"><b>{m_sub_ol.group(1)}.</b> {_inline_format(m_sub_ol.group(2))}</li>')
            i += 1
            continue

        # Normal paragraph (join consecutive lines, respecting explicit markdown two-space breaks)
        close_lists()
        para_lines = [line.rstrip()]
        while (
            i + 1 < len(lines)
            and lines[i + 1].strip()
            and not lines[i + 1].strip().startswith(("#", "-", "|", "$$"))
            and not re.match(r"^\d+\.\s+", lines[i + 1].strip())
        ):
            i += 1
            para_lines.append(lines[i].rstrip())
        joined = "<br/>".join(p.strip() for p in para_lines) if any(p.endswith("  ") for p in para_lines[:-1]) else " ".join(p.strip() for p in para_lines)
        html_parts.append(f"<p>{_inline_format(joined)}</p>")
        i += 1

    close_lists()
    return "\n".join(html_parts)


def build_full_html(body_html: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>3-D Structural Geological Models — Study Notes & Upgrade Roadmap</title>
<style>
  @page {{
    size: A4;
    margin: 16mm 15mm 16mm 15mm;
  }}
  body {{
    font-family: "Segoe UI", "Calibri", Arial, sans-serif;
    font-size: 10.2pt;
    line-height: 1.48;
    color: #1f2937;
    max-width: 100%;
    margin: 0;
    padding: 0;
  }}
  .banner {{
    background: linear-gradient(135deg, #1b3a57 0%, #2b5c8f 100%);
    color: #ffffff;
    padding: 18px 22px;
    border-radius: 6px;
    margin-bottom: 16px;
  }}
  .banner .kicker {{
    font-size: 8.5pt;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    color: #cde3f7;
    margin-bottom: 4px;
  }}
  .banner .title {{
    font-size: 17pt;
    font-weight: 700;
    margin: 0 0 6px 0;
  }}
  .banner .sub {{
    font-size: 9.5pt;
    color: #e5eff8;
    margin: 0;
  }}
  h1 {{
    display: none;
  }}
  h2 {{
    font-size: 13pt;
    color: #1b3a57;
    border-bottom: 2px solid #2b5c8f;
    padding-bottom: 4px;
    margin-top: 18px;
    margin-bottom: 8px;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 11pt;
    color: #2b5c8f;
    margin-top: 12px;
    margin-bottom: 5px;
    page-break-after: avoid;
  }}
  p {{
    margin: 5px 0 8px 0;
    text-align: justify;
  }}
  ul, ol {{
    margin: 4px 0 10px 0;
    padding-left: 20px;
  }}
  li {{
    margin-bottom: 4px;
  }}
  li.sub-li {{
    list-style-type: circle;
    margin-left: 18px;
    color: #374151;
  }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 9pt;
    background: #f1f5f9;
    color: #0f172a;
    padding: 1px 4px;
    border-radius: 3px;
  }}
  .math {{
    font-family: "Cambria Math", "Times New Roman", serif;
    font-style: italic;
    color: #111827;
  }}
  .eq-block {{
    background: #f8fafc;
    border-left: 3px solid #2b5c8f;
    padding: 8px 14px;
    margin: 8px 0 10px 0;
    font-family: "Cambria Math", "Times New Roman", serif;
    font-size: 11pt;
    text-align: center;
    break-inside: avoid;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 12px 0;
    font-size: 9.2pt;
    break-inside: avoid;
  }}
  th {{
    background: #1b3a57;
    color: #ffffff;
    text-align: left;
    padding: 6px 8px;
    font-weight: 600;
  }}
  th code {{
    background: rgba(255, 255, 255, 0.18);
    color: #ffffff;
  }}
  td {{
    border: 1px solid #cbd5e1;
    padding: 5px 8px;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{
    background: #f8fafc;
  }}
  hr {{
    border: none;
    border-top: 1px solid #cbd5e1;
    margin: 12px 0;
  }}
  .diagram-box {{
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    background: #f8fafc;
    padding: 10px 12px;
    margin: 10px 0 14px 0;
    break-inside: avoid;
  }}
  .diagram-caption {{
    font-size: 8.8pt;
    color: #475569;
    text-align: center;
    margin-top: 6px;
  }}
</style>
</head>
<body>
  <div class="banner">
    <div class="kicker">Paterson Province 3D Geological Modeling — Technical Reference</div>
    <div class="title">3-D Structural Geological Models: Concepts, Methods &amp; Uncertainties</div>
    <div class="sub">Comprehensive Study Notes on Wellmann &amp; Caumon (2018) &amp; System Improvement Roadmap for Geo-ResAttnCapsNet+ v3</div>
  </div>
  <div class="diagram-box">
    <svg viewBox="0 0 760 125" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
      <rect x="8" y="16" width="165" height="92" rx="6" fill="#e8f1fa" stroke="#2b5c8f" stroke-width="1.5"/>
      <text x="90" y="36" font-size="11" font-weight="bold" fill="#1b3a57" text-anchor="middle">1. Geologic Realism</text>
      <text x="90" y="54" font-size="9" fill="#334155" text-anchor="middle">Superposition &amp; Unconformities</text>
      <text x="90" y="70" font-size="9" fill="#334155" text-anchor="middle">Discrete Interfaces &amp; Topology</text>
      <text x="90" y="86" font-size="9" fill="#334155" text-anchor="middle">Tiers A (Layers) to C (Poly-deformed)</text>

      <line x1="173" y1="62" x2="197" y2="62" stroke="#2b5c8f" stroke-width="2"/>
      <polygon points="197,57 205,62 197,67" fill="#2b5c8f"/>

      <rect x="205" y="16" width="165" height="92" rx="6" fill="#e9f5f2" stroke="#3b8c7c" stroke-width="1.5"/>
      <text x="287" y="36" font-size="11" font-weight="bold" fill="#1e564c" text-anchor="middle">2. 3D Representations</text>
      <text x="287" y="54" font-size="9" fill="#334155" text-anchor="middle">2.5-D Maps vs. Explicit TIN/DSI</text>
      <text x="287" y="70" font-size="9" fill="#334155" text-anchor="middle">Implicit Scalar Fields s(x) &amp; t(x)</text>
      <text x="287" y="86" font-size="9" fill="#334155" text-anchor="middle">Boolean Truncation &amp; Anisotropy</text>

      <line x1="370" y1="62" x2="394" y2="62" stroke="#3b8c7c" stroke-width="2"/>
      <polygon points="394,57 402,62 394,67" fill="#3b8c7c"/>

      <rect x="402" y="16" width="165" height="92" rx="6" fill="#fdf3e7" stroke="#d97736" stroke-width="1.5"/>
      <text x="484" y="36" font-size="11" font-weight="bold" fill="#8a4414" text-anchor="middle">3. Uncertainty (UQ)</text>
      <text x="484" y="54" font-size="9" fill="#334155" text-anchor="middle">Type 1 (Data) / Type 2 / Type 3</text>
      <text x="484" y="70" font-size="9" fill="#334155" text-anchor="middle">Monte Carlo Realizations P_C(x)</text>
      <text x="484" y="86" font-size="9" fill="#334155" text-anchor="middle">Shannon Entropy H(x) &amp; V(x)</text>

      <line x1="567" y1="62" x2="591" y2="62" stroke="#d97736" stroke-width="2"/>
      <polygon points="591,57 599,62 591,67" fill="#d97736"/>

      <rect x="599" y="16" width="153" height="92" rx="6" fill="#f9ebea" stroke="#c7544f" stroke-width="1.5"/>
      <text x="675" y="36" font-size="11" font-weight="bold" fill="#7f2925" text-anchor="middle">4. GeoResAttnCapsNet+</text>
      <text x="675" y="54" font-size="9" fill="#334155" text-anchor="middle">Stage 1 Unconformity Gate</text>
      <text x="675" y="70" font-size="9" fill="#334155" text-anchor="middle">4D RFF + Aniso k-NN + CapsNet</text>
      <text x="675" y="86" font-size="9" fill="#334155" text-anchor="middle">Next: Local Aniso + Benchmarks</text>
    </svg>
    <div class="diagram-caption">Figure 1: Synthesis pipeline connecting Wellmann &amp; Caumon (2018) principles to Geo-ResAttnCapsNet+ v3.</div>
  </div>
  {body_html}
</body>
</html>"""


def main():
    md_text = MD_PATH.read_text(encoding="utf-8")
    body_html = md_to_html(md_text)
    full_html = build_full_html(body_html)
    HTML_PATH.write_text(full_html, encoding="utf-8")

    cmd = [
        str(CHROME_EXE),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        HTML_PATH.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True)
    print(f"Generated PDF: {PDF_PATH} ({PDF_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
