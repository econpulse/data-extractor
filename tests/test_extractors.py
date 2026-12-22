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
import pytest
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
FMS_PDF = Path(__file__).resolve().parent.parent / "2026-11-17 FundManagerSurvey.pdf"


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


def test_highcharts_svg_line_spline_tracker_and_navigator():
    html = """<div class="highcharts-container" id="hc-1">
    <svg class="highcharts-root" xmlns="http://www.w3.org/2000/svg" width="800" height="400" viewBox="0 0 800 400">
      <desc>Created with Highcharts 11.4.0</desc>
      <defs>
        <clipPath id="hc-clip"><rect x="0" y="0" width="600" height="250" fill="none"/></clipPath>
      </defs>
      <rect class="highcharts-background" fill="#ffffff" x="0" y="0" width="800" height="400"/>
      <rect class="highcharts-plot-background" fill="none" x="80" y="50" width="600" height="250"/>
      <g class="highcharts-grid highcharts-yaxis-grid">
        <path class="highcharts-grid-line" fill="none" stroke="#e6e6e6" d="M 80 300.5 L 680 300.5"/>
        <path class="highcharts-grid-line" fill="none" stroke="#e6e6e6" d="M 80 175.5 L 680 175.5"/>
        <path class="highcharts-grid-line" fill="none" stroke="#e6e6e6" d="M 80 50.5 L 680 50.5"/>
      </g>
      <g class="highcharts-series-group">
        <g class="highcharts-series highcharts-series-0 highcharts-line-series" transform="translate(80,50)" clip-path="url(#hc-clip)">
          <path class="highcharts-graph" fill="none" stroke="#7cb5ec" stroke-width="2" d="M 0 250 L 300 125 L 600 0"/>
          <path class="highcharts-tracker-line" fill="none" stroke="rgba(192,192,192,0.0001)" stroke-width="22" d="M 0 250 L 300 125 L 600 0"/>
        </g>
        <g class="highcharts-markers highcharts-series-0 highcharts-line-series" transform="translate(80,50)">
          <path class="highcharts-point" fill="#7cb5ec" d="M 0 254 A 4 4 0 1 1 0.003 253.999 Z"/>
          <path class="highcharts-point" fill="#7cb5ec" d="M 300 129 A 4 4 0 1 1 300.003 128.999 Z"/>
          <path class="highcharts-point" fill="#7cb5ec" d="M 600 4 A 4 4 0 1 1 600.003 3.999 Z"/>
        </g>
        <g class="highcharts-series highcharts-series-1 highcharts-spline-series" transform="translate(80,50)" clip-path="url(#hc-clip)">
          <path class="highcharts-graph" fill="none" stroke="#434348" stroke-width="2" d="M 0 200 C 100 200 200 50 300 50 C 400 50 500 150 600 150"/>
        </g>
      </g>
      <g class="highcharts-navigator">
        <g class="highcharts-navigator-series">
          <path class="highcharts-graph" fill="none" stroke="#7cb5ec" d="M 80 370 L 380 350 L 680 360"/>
        </g>
      </g>
      <text class="highcharts-title" x="400" y="24" text-anchor="middle">Kreditvolumen Schweiz</text>
      <g class="highcharts-legend" transform="translate(220,360)">
        <g class="highcharts-legend-item highcharts-line-series highcharts-series-0" transform="translate(8,3)">
          <path class="highcharts-graph" fill="none" stroke="#7cb5ec" d="M 0 11 L 16 11"/>
          <text x="21" y="15">Festhypotheken</text>
        </g>
        <g class="highcharts-legend-item highcharts-spline-series highcharts-series-1" transform="translate(160,3)">
          <path class="highcharts-graph" fill="none" stroke="#434348" d="M 0 11 L 16 11"/>
          <text x="21" y="15">SARON</text>
        </g>
      </g>
      <g class="highcharts-axis-labels highcharts-xaxis-labels">
        <text x="80" y="320" text-anchor="middle">Jan '24</text>
        <text x="380" y="320" text-anchor="middle">Jul</text>
        <text x="680" y="320" text-anchor="middle"><tspan>1.</tspan><tspan x="680" dy="14">Jan</tspan><tspan x="680" dy="14">2025</tspan></text>
      </g>
      <g class="highcharts-axis-labels highcharts-yaxis-labels">
        <text x="65" y="305" text-anchor="end">0k</text>
        <text x="65" y="180" text-anchor="end">50k</text>
        <text x="65" y="55" text-anchor="end">100k</text>
      </g>
      <text class="highcharts-credits" x="790" y="395" text-anchor="end">Highcharts.com</text>
    </svg>
    </div>"""

    cands = extract_from_markup(html, label_prefix="HC")
    assert len(cands) == 1
    cand = cands[0]
    assert "Kreditvolumen Schweiz" in cand.label
    assert len(cand.raw_series) == 2
    assert [s.name for s in cand.raw_series] == ["Festhypotheken", "SARON"]
    # Spline extracts exact 3 Bezier knot endpoints rather than oversampled curves
    assert len(cand.raw_series[1].points) == 3

    cal = cand.suggested_calibration
    assert cal is not None
    assert cal.x_type == "date"
    assert cal.x_start == "2024-01-01"
    assert cal.x_end == "2025-01-01"
    assert abs(cal.y_min - 0.0) < 1.0
    assert abs(cal.y_max - 100000.0) < 500.0

    df, warns = calibrate_series(cand.raw_series, cal)
    assert not warns
    assert len(df) == 3
    assert round(float(df["Festhypotheken"].iloc[0]), -2) == 0.0
    assert round(float(df["Festhypotheken"].iloc[-1]), -2) == 100000.0
    assert round(float(df["SARON"].iloc[1]), -2) == 80000.0


def test_highcharts_svg_styled_mode_area_and_dual_yaxis():
    svg = """<svg class="highcharts-root" width="700" height="350" viewBox="0 0 700 350">
      <style>
        .highcharts-color-0 { stroke: #2caffe; fill: #2caffe; }
        .highcharts-color-1 { stroke: #544fc5; fill: #544fc5; }
        .highcharts-area { fill-opacity: 0.4; stroke: none; }
      </style>
      <rect class="highcharts-plot-background" fill="none" x="70" y="40" width="540" height="240"/>
      <g class="highcharts-series-group">
        <g class="highcharts-series highcharts-series-0 highcharts-area-series highcharts-color-0" transform="translate(70,40)">
          <path class="highcharts-area" d="M 0 240 L 270 120 L 540 0 L 540 240 L 0 240 Z"/>
        </g>
        <g class="highcharts-series highcharts-series-1 highcharts-line-series highcharts-color-1 highcharts-yaxis-1" transform="translate(70,40)">
          <path class="highcharts-graph" fill="none" d="M 0 180 L 270 120 L 540 60"/>
        </g>
      </g>
      <g class="highcharts-legend">
        <g class="highcharts-legend-item highcharts-series-0"><text x="100" y="325">Rendite&nbsp;%</text></g>
        <g class="highcharts-legend-item highcharts-series-1"><text x="260" y="325">Index&nbsp;Punkte</text></g>
      </g>
      <g class="highcharts-axis-labels highcharts-xaxis-labels">
        <text x="70" y="300">2022</text>
        <text x="610" y="300">2024</text>
      </g>
      <g class="highcharts-axis-labels highcharts-yaxis-labels">
        <text x="55" y="284">0%</text>
        <text x="55" y="44">10%</text>
      </g>
      <g class="highcharts-axis-labels highcharts-yaxis-labels">
        <text x="625" y="284">0</text>
        <text x="625" y="44">200</text>
      </g>
    </svg>"""

    cand = parse_svg_to_candidate(svg, label="StyledHC")
    assert len(cand.raw_series) == 2
    assert cand.raw_series[0].color_hex == "#2caffe"
    assert cand.raw_series[1].color_hex == "#544fc5"
    assert cand.raw_series[1].y_axis == "secondary"
    # Baseline closure points removed from .highcharts-area
    assert len(cand.raw_series[0].points) == 3

    cal = cand.suggested_calibration
    assert cal is not None
    assert cal.y2_enabled is True
    assert abs(cal.y_min - 0.0) < 0.2
    assert abs(cal.y_max - 10.0) < 0.2
    assert abs(cal.y2_min - 0.0) < 1.0
    assert abs(cal.y2_max - 200.0) < 1.0

    df, warns = calibrate_series(cand.raw_series, cal)
    assert not warns
    assert round(float(df.iloc[0, 1]), 1) == 0.0
    assert round(float(df.iloc[-1, 1]), 1) == 10.0
    assert round(float(df.iloc[0, 2]), 1) == 50.0
    assert round(float(df.iloc[-1, 2]), 1) == 150.0


def test_highcharts_svg_column_negative_and_horizontal_bar():
    col_svg = """<svg class="highcharts-root" xmlns="http://www.w3.org/2000/svg" width="600" height="340" viewBox="0 0 600 340">
      <rect class="highcharts-plot-background" fill="none" x="70" y="40" width="480" height="220"/>
      <g class="highcharts-series-group">
        <g class="highcharts-series highcharts-series-0 highcharts-column-series" transform="translate(70,40)">
          <rect class="highcharts-point" x="40" y="55" width="40" height="55" fill="#7cb5ec"/>
          <rect class="highcharts-point" x="200" y="110" width="40" height="55" fill="#7cb5ec"/>
          <rect class="highcharts-point" x="360" y="0" width="40" height="110" fill="#7cb5ec"/>
        </g>
      </g>
      <g class="highcharts-legend">
        <g class="highcharts-legend-item highcharts-series-0"><text x="200" y="315">Abweichung</text></g>
      </g>
      <g class="highcharts-axis-labels highcharts-xaxis-labels">
        <text x="130" y="280">Q1</text>
        <text x="290" y="280">Q2</text>
        <text x="450" y="280">Q3</text>
      </g>
      <g class="highcharts-axis-labels highcharts-yaxis-labels">
        <text x="55" y="264">-100</text>
        <text x="55" y="154">0</text>
        <text x="55" y="44">100</text>
      </g>
    </svg>"""
    cand_col = parse_svg_to_candidate(col_svg, label="HC-Col")
    assert cand_col.chart_type == "bar"
    assert cand_col.raw_series[0].categories == ["Q1", "Q2", "Q3"]
    df_col, _ = calibrate_series(cand_col.raw_series, cand_col.suggested_calibration)
    assert list(df_col["Kategorie"]) == ["Q1", "Q2", "Q3"]
    assert round(float(df_col["Abweichung"].iloc[0]), 1) == 50.0
    assert round(float(df_col["Abweichung"].iloc[1]), 1) == -50.0
    assert round(float(df_col["Abweichung"].iloc[2]), 1) == 100.0

    # Inverted horizontal Highcharts bar chart
    bar_svg = """<svg class="highcharts-root" xmlns="http://www.w3.org/2000/svg" width="600" height="320" viewBox="0 0 600 320">
      <rect class="highcharts-plot-background" fill="none" x="100" y="40" width="440" height="200"/>
      <g class="highcharts-series-group">
        <g class="highcharts-series highcharts-series-0 highcharts-bar-series" transform="translate(100,40)">
          <rect class="highcharts-point" x="0" y="20" width="220" height="30" fill="#2caffe"/>
          <rect class="highcharts-point" x="0" y="90" width="352" height="30" fill="#2caffe"/>
        </g>
      </g>
      <g class="highcharts-legend">
        <g class="highcharts-legend-item highcharts-series-0"><text x="200" y="295">Anteil</text></g>
      </g>
      <g class="highcharts-axis-labels highcharts-xaxis-labels">
        <text x="90" y="79" text-anchor="end">Zürich</text>
        <text x="90" y="149" text-anchor="end">Basel</text>
      </g>
      <g class="highcharts-axis-labels highcharts-yaxis-labels">
        <text x="100" y="260">0</text>
        <text x="540" y="260">100</text>
      </g>
    </svg>"""
    cand_bar = parse_svg_to_candidate(bar_svg, label="HC-Bar")
    assert cand_bar.chart_type == "bar"
    assert cand_bar.raw_series[0].is_horizontal is True
    assert cand_bar.raw_series[0].categories == ["Zürich", "Basel"]
    df_bar, _ = calibrate_series(cand_bar.raw_series, cand_bar.suggested_calibration)
    assert list(df_bar["Kategorie"]) == ["Zürich", "Basel"]
    assert round(float(df_bar["Anteil"].iloc[0]), 1) == 50.0
    assert round(float(df_bar["Anteil"].iloc[1]), 1) == 80.0


def test_highcharts_svg_unbound_prefixes_and_entities():
    # Real-world pasted Highcharts DOM snippets often have unbound xlink:href / custom prefixes without xmlns declarations
    raw_svg = """<svg class="highcharts-root" viewbox="0 0 600 300">
      <defs>
        <clipPath id="hc-c"><rect x="0" y="0" width="480" height="200"/></clipPath>
      </defs>
      <rect class="highcharts-plot-background" fill="none" x="60" y="30" width="480" height="200"/>
      <use xlink:href="#hc-icon" hc:custom="1"/>
      <ns0:meta foo="bar"/>
      <g class="highcharts-series-group">
        <g class="highcharts-series highcharts-series-0 highcharts-line-series" transform="translate(60,30)" clip-path="url(#hc-c)">
          <path class="highcharts-graph" fill="none" stroke="#7cb5ec" stroke-width="2" d="M 0 200 L 240 100 L 480 0"/>
        </g>
      </g>
      <g class="highcharts-legend">
        <g class="highcharts-legend-item highcharts-series-0"><text x="100" y="275">S&P 500&nbsp;Index</text></g>
      </g>
      <g class="highcharts-axis-labels highcharts-xaxis-labels">
        <text x="60" y="250">2022</text>
        <text x="540" y="250">2024</text>
      </g>
      <g class="highcharts-axis-labels highcharts-yaxis-labels">
        <text x="45" y="234">0</text>
        <text x="45" y="34">100</text>
      </g>
    </svg>"""
    cands = extract_from_markup(raw_svg, label_prefix="UnboundHC")
    assert len(cands) == 1
    cand = cands[0]
    assert not any("konnte nicht geparst werden" in w for w in cand.warnings)
    assert len(cand.raw_series) == 1
    assert "S&P 500" in cand.raw_series[0].name
    df, warns = calibrate_series(cand.raw_series, cand.suggested_calibration)
    assert not warns
    assert round(float(df.iloc[0, 1]), 1) == 0.0
    assert round(float(df.iloc[-1, 1]), 1) == 100.0


def test_synthetic_pdf_horizontal_diverging_bar_chart():
    import pymupdf as fitz

    doc = fitz.open()
    page = doc.new_page(width=600, height=360)
    # Zero baseline at x=260; scale: -40 at x=140, +40 at x=380 (3 px per unit)
    page.draw_line(fitz.Point(260, 50), fitz.Point(260, 210), color=(0, 0, 0), width=1)
    bars = [
        ("Alpha", 30.0, (0.01, 0.13, 0.41)),
        ("Beta", 15.0, (0.01, 0.13, 0.41)),
        ("Gamma", -10.0, (0.77, 0.07, 0.19)),
        ("Delta", -25.0, (0.77, 0.07, 0.19)),
    ]
    for i, (lbl, val, col) in enumerate(bars):
        y0 = 60 + i * 36
        y1 = y0 + 18
        if val >= 0:
            rect = fitz.Rect(260, y0, 260 + val * 3.0, y1)
        else:
            rect = fitz.Rect(260 + val * 3.0, y0, 260, y1)
        page.draw_rect(rect, color=None, fill=col)
        page.insert_text(fitz.Point(70, y0 + 13), lbl, fontsize=10)

    for tick_v in (-40, -20, 0, 20, 40):
        tx = 260 + tick_v * 3.0 - 6
        page.insert_text(fitz.Point(tx, 230), str(tick_v), fontsize=9)

    pdf_bytes = doc.tobytes()
    cands = extract_pdf_page_candidates(pdf_bytes, 1)
    vec_cands = [c for c in cands if "_vector" in c.candidate_id]
    assert len(vec_cands) == 1
    cand = vec_cands[0]
    assert cand.chart_type == "bar"
    assert len(cand.raw_series) == 1
    assert cand.raw_series[0].is_horizontal is True
    assert cand.raw_series[0].categories == ["Alpha", "Beta", "Gamma", "Delta"]

    df, warns = calibrate_series(cand.raw_series, cand.suggested_calibration)
    assert not warns
    assert list(df["Kategorie"]) == ["Alpha", "Beta", "Gamma", "Delta"]
    vals = df.iloc[:, 1].tolist()
    assert abs(vals[0] - 30.0) < 1.5
    assert abs(vals[1] - 15.0) < 1.5
    assert abs(vals[2] - (-10.0)) < 1.5
    assert abs(vals[3] - (-25.0)) < 1.5


@pytest.mark.skipif(not FMS_PDF.exists(), reason="Optional local FundManagerSurvey PDF not present")
def test_fms_survey_pdf_multi_chart_and_bar_extraction():
    assert FMS_PDF.exists(), "FundManagerSurvey PDF missing from workspace"
    pdf_bytes = FMS_PDF.read_bytes()

    # Page 2: Line chart + 100% stacked vertical bar chart (with matched legend names, no spurious Y2)
    p2 = extract_pdf_page_candidates(pdf_bytes, 2)
    assert len(p2) == 2
    assert p2[0].chart_type == "line"
    assert p2[1].chart_type == "bar"
    assert [s.name for s in p2[1].raw_series] == ["No landing", "Soft landing", "Hard landing"]
    assert all(s.is_stacked for s in p2[1].raw_series)
    assert p2[1].suggested_calibration.y2_enabled is False

    # Page 5: 3 grouped horizontal bar charts (Chart 10, 11, 12)
    p5 = extract_pdf_page_candidates(pdf_bytes, 5)
    assert len(p5) == 3
    for cand in p5:
        assert cand.chart_type == "bar"
        assert all(s.is_horizontal for s in cand.raw_series)
        assert [s.name for s in cand.raw_series] == ["Nov-26", "Oct-26", "Sep-26"]
    df10, warns10 = calibrate_series(p5[0].raw_series, p5[0].suggested_calibration)
    assert not warns10
    assert df10.iloc[0]["Kategorie"] == "AI bubble"
    assert 33.0 <= float(df10.iloc[0]["Nov-26"]) <= 34.5

    # Page 7: Vertical bar time series (Chart 16) + 2 diverging horizontal bar charts (Chart 17, 18)
    p7 = extract_pdf_page_candidates(pdf_bytes, 7)
    assert len(p7) == 3
    assert p7[0].suggested_calibration.x_type == "date"
    assert p7[1].raw_series[0].is_horizontal is True
    df17, _ = calibrate_series(p7[1].raw_series, p7[1].suggested_calibration)
    assert len(df17) == 24
    assert df17.iloc[0]["Kategorie"] == "Discretionary"
    assert float(df17.iloc[0].iloc[1]) > 13.5
    assert df17.iloc[-1]["Kategorie"] == "Tech"
    assert float(df17.iloc[-1].iloc[1]) < -22.0

    # Page 12: Horizontal timeline bar chart (185 monthly bars, quarterly date labels)
    p12 = extract_pdf_page_candidates(pdf_bytes, 12)
    assert len(p12) == 1
    assert p12[0].raw_series[0].is_horizontal is True
    df12, _ = calibrate_series(p12[0].raw_series, p12[0].suggested_calibration)
    assert len(df12) == 185
    assert str(df12.iloc[0]["Kategorie"]).startswith("2026-10")

    # Page 14: Table only (no spurious vector bar chart from table header shading)
    p14 = extract_pdf_page_candidates(pdf_bytes, 14)
    assert len(p14) == 1
    assert p14[0].chart_type == "table"

    # Page 17: Dual-axis line chart (Chart 35) + 7-series pos/neg stacked bar chart (Chart 36)
    p17 = extract_pdf_page_candidates(pdf_bytes, 17)
    assert len(p17) == 2
    assert p17[0].suggested_calibration.x_type == "date"
    assert p17[0].suggested_calibration.y2_enabled is True
    assert len(p17[1].raw_series) == 7
    assert all(s.is_stacked for s in p17[1].raw_series)
    assert p17[1].suggested_calibration.x_type == "date"

    # Page 23: Diverging horizontal bar (Chart 51) + 2 combo vertical bar+line charts (Chart 52, 53)
    p23 = extract_pdf_page_candidates(pdf_bytes, 23)
    assert len(p23) == 3
    df51, _ = calibrate_series(p23[0].raw_series, p23[0].suggested_calibration)
    assert df51.iloc[0]["Kategorie"] == "Pharma"
    assert 33.5 <= float(df51.iloc[0].iloc[1]) <= 35.0
    assert df51.iloc[-1]["Kategorie"] == "Discretionary"
    assert -21.0 <= float(df51.iloc[-1].iloc[1]) <= -19.0

    c52 = p23[1]
    assert c52.suggested_calibration.x_type == "date"
    assert c52.suggested_calibration.y2_enabled is True
    assert any(s.is_bar and s.y_axis == "primary" for s in c52.raw_series)
    assert any((not s.is_bar) and s.y_axis == "secondary" for s in c52.raw_series)
