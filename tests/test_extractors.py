"""Integration tests for SVG, Raster Image, and PDF extractors."""

from __future__ import annotations

import asyncio
import functools
import http.server
import io
import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from core.calibration import calibrate_series
from extractors.image_extractor import parse_image_to_candidate
from extractors.pdf_extractor import extract_pdf_page_candidates, scan_pdf_pages
from extractors.svg_extractor import parse_svg_to_candidate
from extractors.web_extractor import (
    extract_from_har_or_json,
    extract_from_markup,
    extract_from_url_async,
)

SAMPLE_PDF = Path(__file__).resolve().parent.parent / "20261202 UBS - Schweizer indirekte Immobilienanlagen.pdf"


def test_svg_line_chart_extraction():
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 300" width="600" height="300">
      <g transform="translate(80, 30)">
        <line x1="0" y1="0" x2="450" y2="0" stroke="#cccccc"/>
        <line x1="0" y1="200" x2="450" y2="200" stroke="#cccccc"/>
        <path d="M 0 200 L 225 100 L 450 0" fill="none" stroke="#d00000" stroke-width="2"/>
        <path d="M 0 100 L 225 150 L 450 50" fill="none" stroke="#0055cc" stroke-width="2"/>
        <text x="-10" y="200">0%</text>
        <text x="-10" y="100">5%</text>
        <text x="-10" y="0">10%</text>
        <text x="0" y="220">2020-01-01</text>
        <text x="225" y="220">2022-01-01</text>
        <text x="450" y="220">2024-01-01</text>
      </g>
    </svg>"""
    cands = extract_from_markup(svg, label_prefix="TestSVG")
    assert len(cands) == 1
    cand = cands[0]
    assert len(cand.raw_series) == 2
    assert cand.suggested_calibration is not None
    assert cand.suggested_calibration.x_type == "date"
    assert cand.suggested_calibration.y_min == 0.0
    assert cand.suggested_calibration.y_max == 10.0

    df, _ = calibrate_series(cand.raw_series, cand.suggested_calibration)
    assert len(df) >= 3
    # First point of red line (~0) and last point (~10)
    col_red = df.columns[1]
    assert float(df[col_red].min()) <= 0.5
    assert float(df[col_red].max()) >= 9.5


def test_raster_image_tracing():
    # Create clean synthetic 600x400 chart with black axis box & red/blue curves
    img = np.full((400, 600, 3), 255, dtype=np.uint8)
    # Plot box: x in [80, 540], y in [40, 340]
    cv2.rectangle(img, (80, 40), (540, 340), (30, 30, 30), 2)
    # Red curve rising linearly from bottom-left (80, 330) to top-right (540, 50)
    cv2.line(img, (80, 330), (540, 50), (210, 20, 20), 3)
    # Blue curve flat at middle y=190
    cv2.line(img, (80, 190), (540, 190), (20, 80, 210), 3)

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    cand = parse_image_to_candidate(buf.getvalue(), label="Synthetic")
    assert len(cand.raw_series) >= 2
    assert cand.suggested_bounds is not None
    assert abs(cand.suggested_bounds.x_min_px - 80) < 15
    assert abs(cand.suggested_bounds.x_max_px - 540) < 15


def test_ubs_sample_pdf_integration():
    assert SAMPLE_PDF.exists(), "Sample PDF missing from workspace"
    pdf_bytes = SAMPLE_PDF.read_bytes()

    pages = scan_pdf_pages(pdf_bytes)
    assert len(pages) == 20

    # Page 3: merged table
    p3 = extract_pdf_page_candidates(pdf_bytes, 3)
    tables_p3 = [c for c in p3 if c.chart_type == "table"]
    assert tables_p3
    assert len(tables_p3[0].table_df) >= 20

    # Page 4: embedded raster image with date range hint and 3 curves (including gray-taupe & secondary axis)
    p4 = extract_pdf_page_candidates(pdf_bytes, 4)
    img_p4 = [c for c in p4 if "_img_" in c.candidate_id]
    assert img_p4
    cal4 = img_p4[0].suggested_calibration
    assert cal4 is not None
    assert cal4.x_start == "2003-01-01"
    assert cal4.x_end == "2026-11-30"
    assert -5.0 <= cal4.y_min <= 5.0
    assert 495.0 <= cal4.y_max <= 505.0
    assert cal4.y2_enabled is True
    assert len(img_p4[0].raw_series) == 3
    assert any(s.y_axis == "secondary" for s in img_p4[0].raw_series)

    # Page 5: vector bar + dotplot combo chart (bars + red diamonds + gold circles)
    p5 = extract_pdf_page_candidates(pdf_bytes, 5)
    vec_p5 = [c for c in p5 if c.candidate_id.endswith("_vector")]
    assert vec_p5
    cand5 = vec_p5[0]
    assert len(cand5.raw_series) == 3
    assert any(s.is_bar for s in cand5.raw_series)
    assert sum(1 for s in cand5.raw_series if s.is_scatter) == 2
    names5 = [s.name for s in cand5.raw_series]
    assert any("30.11.26" in n for n in names5)
    assert any("31.10.26" in n for n in names5)
    assert any("31.12.25" in n for n in names5)

    # Page 6: vector line chart
    p6 = extract_pdf_page_candidates(pdf_bytes, 6)
    vec_p6 = [c for c in p6 if c.candidate_id.endswith("_vector")]
    assert vec_p6
    assert len(vec_p6[0].raw_series) >= 2

    # Page 16: bundled gridlines + tick regression + legend matching
    p16 = extract_pdf_page_candidates(pdf_bytes, 16)
    vec_p16 = [c for c in p16 if c.candidate_id.endswith("_vector")]
    assert vec_p16
    cand16 = vec_p16[0]
    assert len(cand16.raw_series) == 2
    names16 = [s.name for s in cand16.raw_series]
    assert "Prämien/Discounts Immobilien-AGs" in names16
    assert "Agios/Disagios Immobilienfonds" in names16
    cal16 = cand16.suggested_calibration
    assert cal16 is not None
    assert cal16.x_type == "date"
    assert cal16.x_start.startswith("2003-01")
    assert cal16.x_end.startswith(("2026-10", "2026-11"))
    assert -32.0 <= cal16.y_min <= -28.0
    assert 58.0 <= cal16.y_max <= 62.0
    df16, _ = calibrate_series(cand16.raw_series, cal16)
    assert len(df16) >= 250


def test_svg_bundled_gridpath_and_legend():
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 300" width="600" height="300">
      <path d="M 80 40 L 520 40 M 80 120 L 520 120 M 80 200 L 520 200" fill="none" stroke="#cccccc"/>
      <path d="M 80 200 L 300 120 L 520 40" fill="none" stroke="#cc0000" stroke-width="2"/>
      <line x1="120" y1="260" x2="145" y2="260" stroke="#cc0000" stroke-width="2"/>
      <text x="155" y="260">Hypothekarzins 10J</text>
      <text x="40" y="200">1.0%</text>
      <text x="40" y="120">2.0%</text>
      <text x="40" y="40">3.0%</text>
      <text x="80" y="225">2020</text>
      <text x="300" y="225">2022</text>
      <text x="520" y="225">2024</text>
    </svg>"""
    cand = parse_svg_to_candidate(svg, label="BundledGrid")
    assert len(cand.raw_series) == 1
    assert cand.raw_series[0].name == "Hypothekarzins 10J"
    assert cand.suggested_calibration is not None
    assert cand.suggested_calibration.y_min == 1.0
    assert cand.suggested_calibration.y_max == 3.0
    assert cand.suggested_calibration.x_type == "date"
    assert cand.suggested_calibration.x_start == "2020-01-01"
    assert cand.suggested_calibration.x_end == "2024-01-01"


def test_har_and_json_network_extraction():
    har_json = """{
      "log": {
        "entries": [
          {
            "request": {"url": "https://example.org/api/zinsen.json"},
            "response": {
              "content": {
                "mimeType": "application/json",
                "text": "{\\"series\\": [{\\"name\\": \\"10J Festhypothek\\", \\"data\\": [[\\"2024-01-01\\", 2.15], [\\"2024-06-01\\", 1.95], [\\"2024-12-01\\", 1.65]]}]}"
              }
            }
          }
        ]
      }
    }"""
    cands = extract_from_har_or_json(har_json, label_prefix="TestHAR")
    assert len(cands) == 1
    df = cands[0].table_df
    assert df is not None
    assert len(df) == 3
    assert "10J Festhypothek" in df.columns


def test_playwright_web_svg_extraction(tmp_path: Path):
    html_file = tmp_path / "chart.html"
    html_file.write_text(
        """<!doctype html><html><head><style>
        .series-a { stroke: #d92323; fill: none; stroke-width: 2; }
        .grid { stroke: #cccccc; }
        </style></head><body>
        <svg width="600" height="300" viewBox="0 0 600 300">
          <line class="grid" x1="60" y1="30" x2="540" y2="30"/>
          <line class="grid" x1="60" y1="250" x2="540" y2="250"/>
          <path class="series-a" d="M 60 250 L 300 140 L 540 30"/>
          <text x="20" y="250">1.0%</text>
          <text x="20" y="30">3.0%</text>
          <text x="60" y="275">2022-01-01</text>
          <text x="540" y="275">2025-01-01</text>
        </svg></body></html>""",
        encoding="utf-8",
    )

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        cands, warns = asyncio.run(
            extract_from_url_async(f"http://127.0.0.1:{port}/chart.html", use_browser=True)
        )
        assert cands, f"Expected SVG candidate, got warnings: {warns}"
        assert len(cands[0].raw_series) == 1
        assert cands[0].raw_series[0].color_hex == "#d92323"
    finally:
        server.shutdown()
        server.server_close()


def test_d3_comparis_style_svg_and_offset():
    # Faithful reproduction of D3.js SVG with 0.5-px offset, CSS-only path.chart-line, and 6,929 points
    x_ticks_pos = [
        (0.5, "2008"),
        (89.97575057736721, "2010"),
        (179.32909930715934, "2012"),
        (268.80484988452656, "2014"),
        (358.1581986143187, "2016"),
        (447.6339491916859, "2018"),
        (536.987297921478, "2020"),
        (626.4630484988452, "2022"),
        (715.8163972286374, "2024"),
        (805.2921478060046, "2026"),
    ]
    y_ticks_pos = [
        (240.08333333333334, "1%"),
        (174.97916666666666, "2%"),
        (109.87499999999997, "3%"),
        (44.770833333333314, "4%"),
    ]
    x_ticks_xml = "\n".join(
        f'<g class="tick" transform="translate({xp},0)"><line y2="6"/><text y="9">{lbl}</text></g>'
        for xp, lbl in x_ticks_pos
    )
    y_ticks_xml = "\n".join(
        f'<g class="tick" transform="translate(0,{yp})"><line x2="-6"/><text x="-9">{lbl}</text></g>'
        for yp, lbl in y_ticks_pos
    )
    # Generate 6,929 equidistant points from x=0 to x=848 ending at exact Comparis Y coords (1.85%, 1.70%, 1.58%)
    xs = np.linspace(0.0, 848.0, 6929)
    d_10y = "M" + "L".join(f"{x:.4f},{184.244792 if i == 6928 else 150.0}" for i, x in enumerate(xs))
    d_5y = "M" + "L".join(f"{x:.4f},{194.010417 if i == 6928 else 170.0}" for i, x in enumerate(xs))
    d_2y = "M" + "L".join(f"{x:.4f},{201.822917 if i == 6928 else 190.0}" for i, x in enumerate(xs))

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="848" height="250" viewBox="0 0 848 250">
      <g class="xAxis" transform="translate(0,250)">
        <path class="domain" d="M0.5,6V0.5H848.5V6" fill="none"/>
        {x_ticks_xml}
      </g>
      <g class="yAxis">
        <path class="domain" d="M-6,0.5H0.5V250.5H-6" fill="none"/>
        {y_ticks_xml}
      </g>
      <path class="chart-line path10Y" fill="none" d="{d_10y}"/>
      <path class="chart-line path5Y" fill="none" d="{d_5y}"/>
      <path class="chart-line path2Y" fill="none" d="{d_2y}"/>
    </svg>"""

    cand = parse_svg_to_candidate(svg, label="Comparis-D3")
    assert len(cand.raw_series) == 3
    assert [s.name for s in cand.raw_series] == ["path10Y", "path5Y", "path2Y"]
    cal = cand.suggested_calibration
    assert cal is not None
    assert cal.x_type == "date"
    assert cal.x_start == "2008-01-01"
    assert cal.x_end == "2026-12-20"
    assert cand.ocr_ticks["r2_x"] >= 0.9999
    assert cand.ocr_ticks["r2_y"] >= 0.9999

    df, warns = calibrate_series(cand.raw_series, cal)
    assert not warns
    assert len(df) == 6929
    assert round(float(df["path10Y"].iloc[-1]), 2) == 1.85
    assert round(float(df["path5Y"].iloc[-1]), 2) == 1.70
    assert round(float(df["path2Y"].iloc[-1]), 2) == 1.58


def test_d3_console_json_extraction():
    console_json = """{
      "width": "848",
      "height": "250",
      "xAxis": [
        {"label": "2020", "transform": "translate(0.5,0)"},
        {"label": "2024", "transform": "translate(400.5,0)"}
      ],
      "yAxis": [
        {"label": "1%", "transform": "translate(0,240.083333)"},
        {"label": "4%", "transform": "translate(0,44.770833)"}
      ],
      "series": [
        {
          "name": "path10Y",
          "color": null,
          "points": [{"x": 0, "y": 240.083333}, {"x": 400, "y": 184.244792}]
        }
      ]
    }"""
    cands = extract_from_har_or_json(console_json, label_prefix="ConsoleDump")
    assert len(cands) == 1
    cal = cands[0].suggested_calibration
    assert cal is not None
    assert cal.x_type == "date"
    assert cal.x_start == "2020-01-01"
    assert cal.x_end == "2024-01-01"
    df, _ = calibrate_series(cands[0].raw_series, cal)
    assert round(float(df["path10Y"].iloc[-1]), 2) == 1.85


def test_svg_dotplot_and_line_combo_extraction():
    from ui.plotting import build_plotly_figure

    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 300" width="600" height="300">
      <line x1="80" y1="40" x2="520" y2="40" stroke="#cccccc"/>
      <line x1="80" y1="220" x2="520" y2="220" stroke="#cccccc"/>
      <!-- Trend line -->
      <path d="M 80 220 L 300 130 L 520 40" fill="none" stroke="#1f77b4" stroke-width="2"/>
      <!-- Same-color markers sitting directly on the trend line (should be deduplicated) -->
      <circle cx="80" cy="220" r="3" fill="#1f77b4"/>
      <circle cx="300" cy="130" r="3" fill="#1f77b4"/>
      <circle cx="520" cy="40" r="3" fill="#1f77b4"/>
      <!-- Separate dotplot series (hollow circles) -->
      <circle cx="140" cy="180" r="4" fill="#ffffff" stroke="#d62728" stroke-width="2"/>
      <circle cx="260" cy="95" r="4" fill="#ffffff" stroke="#d62728" stroke-width="2"/>
      <circle cx="420" cy="110" r="4" fill="#ffffff" stroke="#d62728" stroke-width="2"/>
      <!-- Separate dotplot series drawn as SVG path diamonds -->
      <path d="M0,-4L4,0L0,4L-4,0Z" transform="translate(180, 150)" fill="#2ca02c"/>
      <path d="M0,-4L4,0L0,4L-4,0Z" transform="translate(380, 75)" fill="#2ca02c"/>
      <!-- Legend -->
      <g class="legend">
        <line x1="90" y1="265" x2="115" y2="265" stroke="#1f77b4" stroke-width="2"/>
        <text x="122" y="269">Trendlinie</text>
        <circle cx="230" cy="265" r="4" fill="#ffffff" stroke="#d62728" stroke-width="2"/>
        <text x="240" y="269">Messpunkte</text>
        <path d="M0,-4L4,0L0,4L-4,0Z" transform="translate(350, 265)" fill="#2ca02c"/>
        <text x="360" y="269">Sondermarker</text>
      </g>
      <text x="40" y="220">0</text>
      <text x="40" y="40">100</text>
      <text x="80" y="240">0</text>
      <text x="520" y="240">100</text>
    </svg>"""
    cand = parse_svg_to_candidate(svg, label="ComboSVG")
    names = [s.name for s in cand.raw_series]
    assert len(cand.raw_series) == 3
    assert "Trendlinie" in names
    assert "Messpunkte" in names
    assert "Sondermarker" in names

    by_name = {s.name: s for s in cand.raw_series}
    assert by_name["Trendlinie"].is_scatter is False
    assert by_name["Messpunkte"].is_scatter is True
    assert len(by_name["Messpunkte"].points) == 3
    assert by_name["Sondermarker"].is_scatter is True
    assert len(by_name["Sondermarker"].points) == 2

    df, warns = calibrate_series(cand.raw_series, cand.suggested_calibration)
    assert not warns
    # Scatter columns must not be interpolated at non-dot X positions
    assert df["Messpunkte"].notna().sum() == 3
    assert df["Sondermarker"].notna().sum() == 2

    fig = build_plotly_figure(df, cand.raw_series)
    modes = {tr.name: tr.mode for tr in fig.data}
    assert modes["Trendlinie"] == "lines+markers"
    assert modes["Messpunkte"] == "markers"
    assert modes["Sondermarker"] == "markers"
