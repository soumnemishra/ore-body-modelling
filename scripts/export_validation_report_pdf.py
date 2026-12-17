"""
Export docs/3D_Model_Validation_CrossCheck_Report.md into a polished PDF
with the blind-hole validation figures embedded cleanly:
docs/3D_Model_Validation_CrossCheck_Report.pdf
"""

import re
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MD_PATH = PROJECT_ROOT / "docs" / "3D_Model_Validation_CrossCheck_Report.md"
HTML_PATH = PROJECT_ROOT / "docs" / "3D_Model_Validation_CrossCheck_Report.html"
PDF_PATH = PROJECT_ROOT / "docs" / "3D_Model_Validation_CrossCheck_Report.pdf"
FIG1 = (PROJECT_ROOT / "outputs" / "paterson" / "validation" / "01_blind_hole_3d_validation_slices.png").resolve().as_uri()
FIG2 = (PROJECT_ROOT / "outputs" / "paterson" / "validation" / "02_benchmark_and_uncertainty_calibration.png").resolve().as_uri()
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

# Reuse clean inline/block formatter from export_study_notes_pdf
import sys
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from export_study_notes_pdf import md_to_html


def main():
    md_text = MD_PATH.read_text(encoding="utf-8")
    body_html = md_to_html(md_text)

    # Inject visual figures right inside Section 4
    fig_block = f"""
    <div class="fig-card">
      <img src="{FIG1}" alt="Blind-hole 3D cross-sections and unconformity scatter"/>
      <div class="fig-cap"><strong>Figure 1:</strong> Blind-hole cross-check — E–W, N–S, and horizontal plan slices of the unconditioned 80%-hole 3D model overlaid solely with the 50 strictly hidden blind wells, plus Unconformity elevation residual scatter (MAE = 4.8 m, RMSE = 7.0 m, 97.8% within ±15 m).</div>
    </div>
    <div class="fig-card">
      <img src="{FIG2}" alt="Baseline benchmark, uncertainty calibration, and cover thickness"/>
      <div class="fig-cap"><strong>Figure 2:</strong> (Left) Blind-hole benchmark across 6 models showing highest Macro-F1 (0.5267) for the reconstructed 3D model; (Center) Monotonic uncertainty calibration curve (11.1% error in Q1 to 63.8% in Q4); (Right) Predicted Cover Thickness map with blind-well unconformity residuals.</div>
    </div>
    """
    body_html = body_html.replace(
        "<h2>5. External Ground-Truth Cross-Check Plan",
        fig_block + "\n<h2>5. External Ground-Truth Cross-Check Plan",
    )

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>3D Geological Model Cross-Check & Validation Report</title>
<style>
  @page {{
    size: A4;
    margin: 15mm 14mm 15mm 14mm;
  }}
  body {{
    font-family: "Segoe UI", "Calibri", Arial, sans-serif;
    font-size: 9.8pt;
    line-height: 1.45;
    color: #1f2937;
    margin: 0;
  }}
  .banner {{
    background: linear-gradient(135deg, #1b3a57 0%, #2b5c8f 100%);
    color: #ffffff;
    padding: 16px 20px;
    border-radius: 6px;
    margin-bottom: 12px;
  }}
  .banner .kicker {{
    font-size: 8.2pt;
    letter-spacing: 1.1px;
    text-transform: uppercase;
    color: #cde3f7;
    margin-bottom: 4px;
  }}
  .banner .title {{
    font-size: 16pt;
    font-weight: 700;
    margin: 0 0 4px 0;
  }}
  .banner .sub {{
    font-size: 9.2pt;
    color: #e5eff8;
    margin: 0;
  }}
  .kpi-row {{
    display: flex;
    gap: 8px;
    margin-bottom: 14px;
    break-inside: avoid;
  }}
  .kpi {{
    flex: 1;
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-top: 3px solid #2b5c8f;
    border-radius: 5px;
    padding: 8px 10px;
    text-align: center;
  }}
  .kpi .val {{
    font-size: 13.5pt;
    font-weight: 700;
    color: #1b3a57;
  }}
  .kpi .lbl {{
    font-size: 7.8pt;
    color: #475569;
    margin-top: 2px;
  }}
  h1 {{ display: none; }}
  h2 {{
    font-size: 12.2pt;
    color: #1b3a57;
    border-bottom: 2px solid #2b5c8f;
    padding-bottom: 3px;
    margin-top: 14px;
    margin-bottom: 7px;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.5pt;
    color: #2b5c8f;
    margin-top: 10px;
    margin-bottom: 4px;
    page-break-after: avoid;
  }}
  p {{ margin: 4px 0 7px 0; text-align: justify; }}
  ul, ol {{ margin: 4px 0 8px 0; padding-left: 18px; }}
  li {{ margin-bottom: 3px; }}
  code {{
    font-family: Consolas, monospace;
    font-size: 8.6pt;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0 10px 0;
    font-size: 8.8pt;
    break-inside: avoid;
  }}
  th {{
    background: #1b3a57;
    color: #ffffff;
    text-align: left;
    padding: 5px 7px;
  }}
  td {{
    border: 1px solid #cbd5e1;
    padding: 4px 7px;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  hr {{ border: none; border-top: 1px solid #cbd5e1; margin: 10px 0; }}
  .fig-card {{
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 6px;
    background: #ffffff;
    margin: 6px 0 8px 0;
    break-inside: avoid;
  }}
  .fig-card img {{
    width: 100%;
    max-height: 94mm;
    object-fit: contain;
    display: block;
  }}
  .fig-cap {{
    font-size: 8.4pt;
    color: #334155;
    margin-top: 6px;
    line-height: 1.35;
  }}
</style>
</head>
<body>
  <div class="banner">
    <div class="kicker">Independent Blind-Hole &amp; Multi-Baseline Validation Report</div>
    <div class="title">3D Geological Model Cross-Check — Mt Sears Prospect</div>
    <div class="sub">Geo-ResAttnCapsNet+ v3 · Evaluated on 50 Strictly Blind Boreholes (20% Holdout) · Grounded in Wellmann &amp; Caumon (2018)</div>
  </div>
  <div class="kpi-row">
    <div class="kpi"><div class="val">4.84 m</div><div class="lbl">Blind Unconformity MAE<br/>(97.8% within ±15 m)</div></div>
    <div class="kpi"><div class="val">90.99%</div><div class="lbl">Blind Stage 1 Accuracy<br/>(Cover vs. Basement)</div></div>
    <div class="kpi"><div class="val">0.5267</div><div class="lbl">3D Grid Macro-F1<br/>(Highest of All Models)</div></div>
    <div class="kpi"><div class="val">11.1% → 63.8%</div><div class="lbl">Uncertainty Calibration<br/>(Q1 → Q4 Error Rate)</div></div>
    <div class="kpi"><div class="val">99.27%</div><div class="lbl">Valid 3D Columns<br/>(Superposition Check)</div></div>
  </div>
  {body_html}
</body>
</html>"""

    HTML_PATH.write_text(full_html, encoding="utf-8")
    subprocess.run([
        str(CHROME_EXE),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        HTML_PATH.resolve().as_uri(),
    ], check=True)
    print(f"Generated Validation Report PDF: {PDF_PATH} ({PDF_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
