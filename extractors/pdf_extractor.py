"""PDF extraction pipeline using PyMuPDF: vector charts, embedded images, and tables."""

from __future__ import annotations

import io
import re
from typing import Any, Optional

import numpy as np
import pandas as pd
import pymupdf as fitz
from PIL import Image

from core.calibration import (
    _hex_distance,
    fit_linear_axis_with_r2,
    infer_axis_calibration,
    match_legend_names,
    parse_flexible_date,
    parse_locale_number,
    resolve_date_tick_sequence,
)
from core.models import ChartCandidate, PlotBounds, RawSeries
from extractors.image_extractor import parse_image_to_candidate, rgb_to_hex

_CHART_HEADER_RE = re.compile(
    r"^(?:Chart|Figure|Fig\.|Grafik|Abbildung|Abb\.)\s+\d+\s*[:.\-–]",
    re.IGNORECASE,
)
_SOURCE_LINE_RE = re.compile(r"^(?:Source|Quelle)\s*:", re.IGNORECASE)
_RHS_SERIES_RE = re.compile(
    r"\b(?:rhs|right\s*scale|right\s*axis|rechte\s*skala|r\.?s\.?)\b",
    re.IGNORECASE,
)


def _fitz_color_to_hex(col: Optional[tuple[float, ...]]) -> Optional[str]:
    if not col:
        return None
    if len(col) == 1:
        v = int(round(col[0] * 255))
        return rgb_to_hex((v, v, v))
    if len(col) >= 3:
        return rgb_to_hex(
            (int(round(col[0] * 255)), int(round(col[1] * 255)), int(round(col[2] * 255)))
        )
    return None


def _is_neutral_color(hex_col: Optional[str]) -> bool:
    if not hex_col or len(hex_col) != 7:
        return True
    r, g, b = int(hex_col[1:3], 16), int(hex_col[3:5], 16), int(hex_col[5:7], 16)
    if min(r, g, b) > 215:
        return True
    # Pure gray / near-gray
    if max(r, g, b) - min(r, g, b) <= 10 and min(r, g, b) > 95:
        return True
    return False


def scan_pdf_pages(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Return a lightweight summary of each page in the PDF."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    summaries: list[dict[str, Any]] = []
    for idx, page in enumerate(doc):
        lines = [ln.strip() for ln in page.get_text("text").splitlines() if ln.strip()]
        title_hint = ""
        for ln in lines[:4]:
            if len(ln) > 4 and not ln.isdigit():
                title_hint = ln[:60]
                break
        imgs = [im for im in page.get_images(full=True) if im[2] >= 200 and im[3] >= 120]
        drawings = page.get_drawings()
        summaries.append(
            {
                "page": idx + 1,
                "title": title_hint or f"Seite {idx + 1}",
                "images": len(imgs),
                "drawings": len(drawings),
            }
        )
    return summaries


def extract_pdf_page_candidates(
    pdf_bytes: bytes,
    page_number: int,
    render_scale: float = 2.0,
) -> list[ChartCandidate]:
    """Extract all chart and table candidates from a 1-based PDF page."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    if page_number < 1 or page_number > len(doc):
        return []

    page = doc[page_number - 1]
    page_text = page.get_text("text")
    pix = page.get_pixmap(matrix=fitz.Matrix(render_scale, render_scale), alpha=False)
    page_png = pix.tobytes("png")
    pw, ph = pix.width, pix.height

    candidates: list[ChartCandidate] = []

    # 1. Embedded raster images (e.g. Page 4 in UBS PDF)
    seen_xrefs: set[int] = set()
    img_idx = 0
    for img_info in page.get_images(full=True):
        xref = img_info[0]
        if xref in seen_xrefs:
            continue
        seen_xrefs.add(xref)
        img_w, img_h = img_info[2], img_info[3]
        if img_w < 250 or img_h < 140:
            continue
        extracted = doc.extract_image(xref)
        raw_bytes = extracted.get("image")
        if not raw_bytes:
            continue
        # Ensure PNG RGB format for consistent Pillow/OpenCV/Shiny handling
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        img_idx += 1
        cand = parse_image_to_candidate(
            buf.getvalue(),
            candidate_id=f"p{page_number}_img_{img_idx}",
            label=f"Seite {page_number} · Eingebettetes Bild #{img_idx} ({img_w}×{img_h})",
            source_type="pdf",
            context_text=page_text,
            page_number=page_number,
        )
        candidates.append(cand)

    # 2. Tables (merging split single-row tables sharing column structure)
    table_cands, table_bboxes = _extract_pdf_tables(page, page_number, page_png, pw, ph)
    candidates.extend(table_cands)

    # 3. Native PDF vector charts (supports multi-chart pages, lines, vertical/horizontal/stacked bars, combos)
    vec_cands = _extract_vector_charts(
        page=page,
        page_number=page_number,
        page_png=page_png,
        pw=pw,
        ph=ph,
        scale=render_scale,
        page_text=page_text,
        table_bboxes=table_bboxes,
    )
    candidates.extend(vec_cands)

    # 4. Provide a page-level raster fallback when no embedded image, table, or vector chart was extracted
    if not candidates:
        raster_cand = parse_image_to_candidate(
            page_png,
            candidate_id=f"p{page_number}_raster",
            label=f"Seite {page_number} · Seitenbild (Farb-Tracing)",
            source_type="pdf",
            context_text=page_text,
            page_number=page_number,
        )
        candidates.append(raster_cand)

    return candidates


def _extract_pdf_tables(
    page: fitz.Page,
    page_number: int,
    page_png: bytes,
    pw: int,
    ph: int,
) -> tuple[list[ChartCandidate], list[fitz.Rect]]:
    """Extract and merge fragmented PDF tables via PyMuPDF find_tables()."""
    try:
        found = page.find_tables()
    except Exception:
        return [], []

    tables = list(found.tables) if found and found.tables else []
    if not tables:
        return [], []

    table_bboxes = [fitz.Rect(t.bbox) for t in tables]

    # Group adjacent tables with matching column count and close vertical gap
    groups: list[list[Any]] = []
    for t in sorted(tables, key=lambda tbl: tbl.bbox[1]):
        rows = t.extract()
        if not rows or not rows[0]:
            continue
        ncols = len(rows[0])
        if ncols < 2:
            continue
        placed = False
        if groups:
            prev = groups[-1][-1]
            prev_rows = prev.extract()
            if (
                len(prev_rows[0]) == ncols
                and abs(t.bbox[0] - prev.bbox[0]) < 25
                and (t.bbox[1] - prev.bbox[3]) < 25
            ):
                groups[-1].append(t)
                placed = True
        if not placed:
            groups.append([t])

    candidates: list[ChartCandidate] = []
    for gi, grp in enumerate(groups, start=1):
        merged_rows: list[list[str]] = []
        for tbl in grp:
            for r in tbl.extract():
                cleaned = [
                    " ".join(str(cell).split()) if cell is not None else ""
                    for cell in r
                ]
                if any(cleaned):
                    merged_rows.append(cleaned)
        if len(merged_rows) < 2:
            continue

        ncols = len(merged_rows[0])
        # Check if first row looks like numeric data (headerless body) -> generate column names
        first_row_numeric_cnt = sum(
            1 for c in merged_rows[0][1:] if parse_locale_number(c) is not None
        )
        if first_row_numeric_cnt >= max(2, ncols // 3):
            headers = [f"Spalte {c + 1}" for c in range(ncols)]
            data_rows = merged_rows
        else:
            headers = [h or f"Spalte {c + 1}" for c, h in enumerate(merged_rows[0])]
            data_rows = merged_rows[1:]

        # Ensure unique headers
        seen: dict[str, int] = {}
        unique_headers: list[str] = []
        for h in headers:
            if h in seen:
                seen[h] += 1
                unique_headers.append(f"{h} ({seen[h]})")
            else:
                seen[h] = 1
                unique_headers.append(h)

        df = pd.DataFrame(data_rows, columns=unique_headers)
        # Convert numeric-looking columns
        for col in df.columns[1:]:
            parsed = df[col].map(lambda v: parse_locale_number(v) if isinstance(v, str) else v)
            if parsed.notna().sum() >= max(1, int(len(df) * 0.6)):
                df[col] = parsed

        candidates.append(
            ChartCandidate(
                candidate_id=f"p{page_number}_table_{gi}",
                label=f"Seite {page_number} · Tabelle #{gi} ({len(df)} Zeilen × {ncols} Spalten)",
                source_type="pdf",
                chart_type="table",
                page_number=page_number,
                preview_png=page_png,
                width=pw,
                height=ph,
                table_df=df,
            )
        )
    return candidates, table_bboxes


def _sample_bezier(p0: fitz.Point, p1: fitz.Point, p2: fitz.Point, p3: fitz.Point) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        mt = 1.0 - t
        x = (mt**3) * p0.x + 3 * (mt**2) * t * p1.x + 3 * mt * (t**2) * p2.x + (t**3) * p3.x
        y = (mt**3) * p0.y + 3 * (mt**2) * t * p1.y + 3 * mt * (t**2) * p2.y + (t**3) * p3.y
        pts.append((float(x), float(y)))
    return pts


def _effective_drawing_colors(d: dict[str, Any]) -> tuple[Optional[str], Optional[str]]:
    """Extract stroke and fill hex colors, respecting fill_opacity and stroke_opacity."""
    stroke_op = d.get("stroke_opacity")
    fill_op = d.get("fill_opacity")
    stroke_hex = (
        None
        if (stroke_op is not None and stroke_op <= 0.05)
        else _fitz_color_to_hex(d.get("color"))
    )
    fill_hex = (
        None
        if (fill_op is not None and fill_op <= 0.05)
        else _fitz_color_to_hex(d.get("fill"))
    )
    return stroke_hex, fill_hex


def _is_axis_aligned_rect_poly(items: list[Any]) -> bool:
    """Return True if drawing items form an axis-aligned filled rectangle out of 'l' segments."""
    if not (3 <= len(items) <= 5):
        return False
    for it in items:
        if it[0] != "l":
            return False
        p1, p2 = it[1], it[2]
        if abs(p2.x - p1.x) > 0.6 and abs(p2.y - p1.y) > 0.6:
            return False
    return True


def _segment_page_chart_regions(
    page: fitz.Page,
    drawings: list[dict[str, Any]],
    text_lines_pt: list[dict[str, Any]],
    table_bboxes: list[fitz.Rect],
) -> list[tuple[float, float, str]]:
    """Split a PDF page vertically into individual chart regions (y0_pt, y1_pt, title)."""
    page_w, page_h = page.rect.width, page.rect.height
    footer_y = page_h * 0.925

    def _inside_table(rect: fitz.Rect) -> bool:
        for tb in table_bboxes:
            tb_pad = fitz.Rect(tb.x0 - 6.0, tb.y0 - 6.0, tb.x1 + 6.0, tb.y1 + 6.0)
            if rect.intersects(tb_pad) and (rect.width > tb.width * 0.4 or rect.height < 20):
                return True
        return False

    # 1. Prefer explicit chart header anchors ("Chart 10: ...", "Figure 2: ...", "Grafik 1: ...")
    raw_anchors = [
        ln
        for ln in text_lines_pt
        if ln["y0"] < page_h * 0.90 and _CHART_HEADER_RE.match(ln["text"])
    ]
    raw_anchors.sort(key=lambda a: a["y0"])
    anchors: list[dict[str, Any]] = []
    for anc in raw_anchors:
        if not anchors or anc["y0"] - anchors[-1]["y0"] > 15.0:
            anchors.append(anc)

    if anchors:
        regions: list[tuple[float, float, str]] = []
        for idx, anc in enumerate(anchors):
            reg_y0 = max(0.0, anc["y0"] - 6.0)
            reg_y1 = (anchors[idx + 1]["y0"] - 6.0) if idx + 1 < len(anchors) else footer_y
            # Clamp bottom at "Source:" / "Quelle:" line when present below chart body
            src_lines = [
                ln["y1"]
                for ln in text_lines_pt
                if reg_y0 + 45.0 <= ln["y0"] <= reg_y1 and _SOURCE_LINE_RE.match(ln["text"])
            ]
            if src_lines:
                reg_y1 = min(reg_y1, min(src_lines) + 8.0)
            if reg_y1 - reg_y0 >= 40.0:
                regions.append((reg_y0, reg_y1, anc["text"]))
        if regions:
            return regions

    # 2. Fallback: cluster chart primitives by vertical Y-interval when no header anchors exist
    intervals: list[tuple[float, float]] = []
    for d in drawings:
        rect = fitz.Rect(d["rect"])
        if rect.y1 > page_h * 0.935 or _inside_table(rect):
            continue
        stroke_hex, fill_hex = _effective_drawing_colors(d)
        items = d.get("items", [])
        if not items:
            continue
        is_plot_elem = False
        if stroke_hex and len(items) >= 3 and rect.width > page_w * 0.15 and rect.height > 1.5:
            is_plot_elem = True
        elif fill_hex and not _is_neutral_color(fill_hex) and fill_hex != "#000000":
            if any(it[0] == "re" for it in items) and rect.width < page_w * 0.85 and rect.height < page_h * 0.85:
                is_plot_elem = True
            elif _is_axis_aligned_rect_poly(items) and min(rect.width, rect.height) >= 1.5:
                is_plot_elem = True
        elif any(
            it[0] == "l" and ((abs(it[2].y - it[1].y) < 1.0 and abs(it[2].x - it[1].x) > page_w * 0.22)
                              or (abs(it[2].x - it[1].x) < 1.0 and abs(it[2].y - it[1].y) > 35.0))
            for it in items
        ):
            is_plot_elem = True

        if is_plot_elem:
            intervals.append((rect.y0, rect.y1))

    if not intervals:
        return [(0.0, page_h * 0.935, "")]

    intervals.sort()
    merged: list[list[float]] = []
    pad = 35.0
    for y0, y1 in intervals:
        if not merged or y0 - pad > merged[-1][1] + pad:
            merged.append([y0, y1])
        else:
            merged[-1][1] = max(merged[-1][1], y1)

    if len(merged) == 1:
        return [(0.0, page_h * 0.935, "")]

    regions = []
    for idx, (cy0, cy1) in enumerate(merged):
        reg_y0 = 0.0 if idx == 0 else (merged[idx - 1][1] + cy0) / 2.0
        reg_y1 = page_h * 0.935 if idx == len(merged) - 1 else (cy1 + merged[idx + 1][0]) / 2.0
        regions.append((reg_y0, reg_y1, ""))
    return regions


def _is_legend_text_candidate(txt: str) -> bool:
    """Return True if text looks like a legend label rather than a numeric bar value."""
    s = txt.strip()
    if len(s) < 2:
        return False
    if re.search(r"[A-Za-zäöüÄÖÜ]{2,}", s):
        return True
    return parse_flexible_date(s) is not None


def _detect_bar_orientation(
    bars: list[tuple[float, float, float, float, str]],
    scale: float,
) -> str:
    """Classify bars as 'horizontal' or 'vertical' from baseline alignment and aspect ratio."""
    bucket = max(1.0, 1.5 * scale)
    x_counts: dict[int, int] = {}
    y_counts: dict[int, int] = {}
    n_wide = 0
    n_tall = 0
    for x0, y0, x1, y1, _ in bars:
        xb0, xb1 = round(x0 / bucket), round(x1 / bucket)
        yb0, yb1 = round(y0 / bucket), round(y1 / bucket)
        x_counts[xb0] = x_counts.get(xb0, 0) + 1
        if xb1 != xb0:
            x_counts[xb1] = x_counts.get(xb1, 0) + 1
        y_counts[yb0] = y_counts.get(yb0, 0) + 1
        if yb1 != yb0:
            y_counts[yb1] = y_counts.get(yb1, 0) + 1
        bw, bh = x1 - x0, y1 - y0
        if bw > bh * 1.15:
            n_wide += 1
        elif bh > bw * 1.15:
            n_tall += 1

    x_mode = max(x_counts.values(), default=0)
    y_mode = max(y_counts.values(), default=0)
    if x_mode > y_mode * 1.15 and n_wide >= n_tall:
        return "horizontal"
    if n_wide > len(bars) * 0.7 and x_mode >= len(bars) * 0.5 and x_mode >= y_mode:
        return "horizontal"
    return "vertical"


def _find_edge_baseline(
    edges: list[float],
    grid_positions: list[float],
    scale: float,
) -> float:
    """Find the most common bar baseline coordinate, snapping to a nearby axis/grid line."""
    bucket = max(1.0, 1.5 * scale)
    counts: dict[int, list[float]] = {}
    for e in edges:
        k = round(e / bucket)
        counts.setdefault(k, []).append(e)
    best_vals = max(counts.values(), key=len)
    mode_val = float(np.median(best_vals))
    if grid_positions:
        nearest = min(grid_positions, key=lambda g: abs(g - mode_val))
        if abs(nearest - mode_val) <= 3.0 * scale:
            return float(nearest)
    return mode_val


def _is_stacked_vertical_bars(
    bars: list[tuple[float, float, float, float, str]],
    scale: float,
) -> bool:
    """Detect whether multi-color vertical bars are stacked end-to-end in X columns."""
    colors = {b[4] for b in bars}
    if len(colors) < 2 or len(bars) < 4:
        return False
    widths = [b[2] - b[0] for b in bars]
    med_w = float(np.median(widths)) if widths else 2.0 * scale
    col_tol = max(1.5 * scale, med_w * 0.65)

    sorted_bars = sorted(bars, key=lambda b: (b[0] + b[2]) / 2.0)
    columns: list[list[tuple[float, float, float, float, str]]] = []
    col_xs: list[float] = []
    for b in sorted_bars:
        cx = (b[0] + b[2]) / 2.0
        if not columns or abs(cx - col_xs[-1]) > col_tol:
            columns.append([b])
            col_xs.append(cx)
        else:
            columns[-1].append(b)

    stacked_cols = 0
    multi_cols = 0
    gap_tol = 3.0 * scale
    for col in columns:
        if len({b[4] for b in col}) < 2:
            continue
        multi_cols += 1
        col_y = sorted(col, key=lambda b: b[1])
        has_stack = False
        for a, b in zip(col_y, col_y[1:]):
            if a[4] != b[4] and abs(a[3] - b[1]) <= gap_tol and abs(a[3] - b[3]) > gap_tol:
                has_stack = True
                break
        if has_stack:
            stacked_cols += 1

    return multi_cols >= 2 and stacked_cols >= max(2, int(multi_cols * 0.4))


def _find_stacked_zero_line(
    bars: list[tuple[float, float, float, float, str]],
    grid_h_lines: list[tuple[float, float, float]],
    scale: float,
) -> float:
    """Locate the zero baseline Y coordinate for a stacked vertical bar chart."""
    y_min_all = min(b[1] for b in bars)
    y_max_all = max(b[3] for b in bars)
    # Count how many bars start or end at each Y bucket; zero line has both top and bottom contacts or bottom anchor
    bucket = max(1.0, 1.5 * scale)
    bot_counts: dict[int, list[float]] = {}
    top_counts: dict[int, list[float]] = {}
    for _, y0, _, y1, _ in bars:
        top_counts.setdefault(round(y0 / bucket), []).append(y0)
        bot_counts.setdefault(round(y1 / bucket), []).append(y1)

    # Interior gridlines that both top_counts and bot_counts touch -> pos/neg zero axis
    for gy, _, _ in grid_h_lines:
        if y_min_all + 5.0 * scale <= gy <= y_max_all - 5.0 * scale:
            k = round(gy / bucket)
            if len(top_counts.get(k, [])) >= 2 and len(bot_counts.get(k, [])) >= 2:
                return float(gy)

    # Otherwise check if a shared bottom edge exists (e.g. 0% base in 100% stacked chart)
    best_bot = max(bot_counts.values(), key=len)
    if len(best_bot) >= 2:
        med_bot = float(np.median(best_bot))
        for gy, _, _ in grid_h_lines:
            if abs(gy - med_bot) <= 3.0 * scale:
                return float(gy)
        return med_bot
    return float(y_max_all)


def _extract_horizontal_bar_x_ticks(
    text_items: list[dict[str, Any]],
    y_bot_bars: float,
    x_min_bars: float,
    x_max_bars: float,
    scale: float,
) -> list[tuple[float, str]]:
    """Find the numeric X-axis tick row immediately below horizontal bars."""
    candidates = [
        t
        for t in text_items
        if (y_bot_bars - 2.0 * scale) <= t["cy"] <= (y_bot_bars + 55.0 * scale)
        and (x_min_bars - 110.0 * scale) <= t["cx"] <= (x_max_bars + 110.0 * scale)
        and parse_locale_number(t["text"]) is not None
    ]
    if len(candidates) < 2:
        return []

    candidates.sort(key=lambda t: t["cy"])
    rows: list[list[dict[str, Any]]] = []
    row_tol = 6.0 * scale
    for t in candidates:
        if not rows or abs(t["cy"] - rows[-1][0]["cy"]) > row_tol:
            rows.append([t])
        else:
            rows[-1].append(t)

    # Prefer the row with the most numeric ticks (ties broken by closest below y_bot_bars)
    valid_rows = [r for r in rows if len(r) >= 2]
    if not valid_rows:
        return []
    best_row = max(
        valid_rows,
        key=lambda r: (len(r), -abs(float(np.mean([it["cy"] for it in r])) - (y_bot_bars + 8.0 * scale))),
    )
    best_row.sort(key=lambda t: t["cx"])
    return [(t["cx"], t["text"]) for t in best_row]


def _extract_left_category_labels(
    text_lines: list[dict[str, Any]],
    x_left_limit: float,
    y_top_bars: float,
    y_bot_bars: float,
    scale: float,
) -> list[dict[str, Any]]:
    """Collect left-side Y-axis category labels for horizontal bar charts."""
    labels = [
        t
        for t in text_lines
        if t["x1"] <= x_left_limit + 4.0 * scale
        and (y_top_bars - 14.0 * scale) <= t["cy"] <= (y_bot_bars + 14.0 * scale)
        and len(t["text"]) >= 1
    ]
    labels.sort(key=lambda t: t["cy"])
    return labels


def _assign_horizontal_bar_categories(
    bars_by_col: dict[str, list[tuple[float, float, float, float]]],
    y_cat_labels: list[dict[str, Any]],
    scale: float,
) -> dict[str, list[str]]:
    """Map horizontal bars to category labels (supports grouped bars and timeline date interpolation)."""
    all_bars = [b for bs in bars_by_col.values() for b in bs]
    if not all_bars:
        return {}

    med_h = float(np.median([b[3] - b[1] for b in all_bars]))
    row_tol = max(1.5 * scale, med_h * 0.65)
    distinct_ys: list[float] = []
    for _, y0, _, y1 in sorted(all_bars, key=lambda b: (b[1] + b[3]) / 2.0):
        cy = (y0 + y1) / 2.0
        if not distinct_ys or abs(cy - distinct_ys[-1]) > row_tol:
            distinct_ys.append(cy)

    # Timeline mode: many bar rows with sparse quarterly/periodic date labels (e.g. Chart 27 & 28)
    is_sparse_timeline = len(y_cat_labels) >= 2 and len(distinct_ys) > max(4, int(len(y_cat_labels) * 1.35))
    date_samples: list[tuple[float, float]] = []
    if is_sparse_timeline:
        parsed_lbls = resolve_date_tick_sequence(
            [(lbl["cy"], lbl["text"]) for lbl in y_cat_labels]
        )
        if len(parsed_lbls) >= 2:
            epoch = pd.Timestamp("1970-01-01")
            date_samples = [(cy, (ts - epoch).total_seconds()) for cy, ts in parsed_lbls]

    if is_sparse_timeline and len(date_samples) >= 2:
        fit = fit_linear_axis_with_r2(date_samples)
        if fit is not None:
            slope, intercept, _ = fit
            # Build unique label per distinct Y row
            row_labels: list[tuple[float, str]] = []
            used_row_lbls: dict[str, int] = {}
            for cy in distinct_ys:
                ts_sec = slope * cy + intercept
                lbl_str = pd.to_datetime(ts_sec, unit="s").strftime("%Y-%m")
                if lbl_str in used_row_lbls:
                    used_row_lbls[lbl_str] += 1
                    lbl_str = f"{lbl_str} ({used_row_lbls[lbl_str]})"
                else:
                    used_row_lbls[lbl_str] = 1
                row_labels.append((cy, lbl_str))

            result: dict[str, list[str]] = {}
            for col, bs in bars_by_col.items():
                cats: list[str] = []
                for _, y0, _, y1 in sorted(bs, key=lambda b: (b[1] + b[3]) / 2.0):
                    cy = (y0 + y1) / 2.0
                    nearest = min(row_labels, key=lambda rl: abs(rl[0] - cy))
                    cats.append(nearest[1])
                result[col] = cats
            return result

    # Standard single/grouped/diverging horizontal bars
    if len(y_cat_labels) >= 2:
        diffs = [y_cat_labels[i + 1]["cy"] - y_cat_labels[i]["cy"] for i in range(len(y_cat_labels) - 1)]
        med_step = float(np.median(diffs))
        max_dy = max(14.0 * scale, med_step * 0.65)
    else:
        max_dy = max(20.0 * scale, med_h * 2.5)

    result = {}
    for col, bs in bars_by_col.items():
        cats = []
        used_in_series: set[str] = set()
        for bi, (_, y0, _, y1) in enumerate(sorted(bs, key=lambda b: (b[1] + b[3]) / 2.0)):
            cy = (y0 + y1) / 2.0
            matched: Optional[str] = None
            if y_cat_labels:
                nearest = min(y_cat_labels, key=lambda lbl: abs(lbl["cy"] - cy))
                if abs(nearest["cy"] - cy) <= max_dy:
                    cand_txt = nearest["text"]
                    if cand_txt not in used_in_series:
                        matched = cand_txt
                        used_in_series.add(cand_txt)
            cats.append(matched or f"Kategorie {bi + 1}")
        result[col] = cats
    return result


def _merge_diverging_bar_colors(
    bars_by_col: dict[str, list[tuple[float, float, float, float]]],
    baseline: float,
    legend_swatches: list[dict[str, Any]],
    horizontal: bool,
    scale: float,
) -> dict[str, list[tuple[float, float, float, float]]]:
    """Merge un-legended positive/negative bar halves (e.g. blue >0 and red <0) into one series."""
    if len(bars_by_col) != 2:
        return bars_by_col
    cols = list(bars_by_col.keys())
    for c in cols:
        if any(_hex_distance(c, sw.get("color", "")) <= 35.0 for sw in legend_swatches):
            return bars_by_col

    bs_a, bs_b = bars_by_col[cols[0]], bars_by_col[cols[1]]
    tol = 2.0 * scale
    if horizontal:
        a_pos = all(b[0] >= baseline - tol for b in bs_a)
        a_neg = all(b[2] <= baseline + tol for b in bs_a)
        b_pos = all(b[0] >= baseline - tol for b in bs_b)
        b_neg = all(b[2] <= baseline + tol for b in bs_b)
        if not ((a_pos and b_neg) or (a_neg and b_pos)):
            return bars_by_col
        cys_a = [(b[1] + b[3]) / 2.0 for b in bs_a]
        cys_b = [(b[1] + b[3]) / 2.0 for b in bs_b]
        med_h = float(np.median([b[3] - b[1] for b in bs_a + bs_b]))
        collisions = sum(1 for ya in cys_a if any(abs(ya - yb) < med_h * 0.8 for yb in cys_b))
        if collisions > 0:
            return bars_by_col
        pos_col = cols[0] if a_pos else cols[1]
        return {pos_col: bs_a + bs_b}

    a_pos = all(b[3] <= baseline + tol for b in bs_a)
    a_neg = all(b[1] >= baseline - tol for b in bs_a)
    b_pos = all(b[3] <= baseline + tol for b in bs_b)
    b_neg = all(b[1] >= baseline - tol for b in bs_b)
    if not ((a_pos and b_neg) or (a_neg and b_pos)):
        return bars_by_col
    cxs_a = [(b[0] + b[2]) / 2.0 for b in bs_a]
    cxs_b = [(b[0] + b[2]) / 2.0 for b in bs_b]
    med_w = float(np.median([b[2] - b[0] for b in bs_a + bs_b]))
    collisions = sum(1 for xa in cxs_a if any(abs(xa - xb) < med_w * 0.8 for xb in cxs_b))
    if collisions > 0:
        return bars_by_col
    pos_col = cols[0] if a_pos else cols[1]
    return {pos_col: bs_a + bs_b}


def _extract_vector_charts(
    page: fitz.Page,
    page_number: int,
    page_png: bytes,
    pw: int,
    ph: int,
    scale: float,
    page_text: str,
    table_bboxes: list[fitz.Rect],
) -> list[ChartCandidate]:
    """Extract all native PDF vector charts from a page (supports multiple charts per page)."""
    drawings = page.get_drawings()
    if len(drawings) < 4:
        return []

    text_items_all = _collect_pdf_text_items(page, scale)
    text_lines_pt = _collect_pdf_text_lines(page, 1.0)
    text_lines_px = _collect_pdf_text_lines(page, scale)

    regions = _segment_page_chart_regions(page, drawings, text_lines_pt, table_bboxes)
    candidates: list[ChartCandidate] = []
    vec_idx = 0
    for reg_y0_pt, reg_y1_pt, reg_title in regions:
        cand = _extract_single_vector_chart(
            page=page,
            page_number=page_number,
            page_png=page_png,
            pw=pw,
            ph=ph,
            scale=scale,
            page_text=page_text,
            drawings=drawings,
            table_bboxes=table_bboxes,
            text_items_all=text_items_all,
            text_lines_all=text_lines_px,
            reg_y0_pt=reg_y0_pt,
            reg_y1_pt=reg_y1_pt,
            reg_title=reg_title,
            vec_idx=vec_idx + 1,
        )
        if cand is not None:
            vec_idx += 1
            candidates.append(cand)
    return candidates


def _extract_single_vector_chart(
    page: fitz.Page,
    page_number: int,
    page_png: bytes,
    pw: int,
    ph: int,
    scale: float,
    page_text: str,
    drawings: list[dict[str, Any]],
    table_bboxes: list[fitz.Rect],
    text_items_all: list[dict[str, Any]],
    text_lines_all: list[dict[str, Any]],
    reg_y0_pt: float,
    reg_y1_pt: float,
    reg_title: str,
    vec_idx: int,
) -> Optional[ChartCandidate]:
    page_w, page_h = page.rect.width, page.rect.height
    reg_y0_px, reg_y1_px = reg_y0_pt * scale, reg_y1_pt * scale

    text_items = [t for t in text_items_all if reg_y0_px <= t["cy"] <= reg_y1_px]
    text_lines = [t for t in text_lines_all if reg_y0_px <= t["cy"] <= reg_y1_px]

    grid_h_lines: list[tuple[float, float, float]] = []  # (y, x0, x1)
    grid_v_lines: list[tuple[float, float, float]] = []  # (x, y0, y1)

    line_series_by_col: dict[str, list[tuple[float, float]]] = {}
    raw_bars: list[tuple[float, float, float, float, str]] = []
    scatter_by_col: dict[str, list[tuple[float, float]]] = {}
    scatter_filled_cols: set[str] = set()
    legend_swatches: list[dict[str, Any]] = []

    def _is_adjacent_legend_text(x1_px: float, cy_px: float) -> bool:
        for t in text_items:
            if (
                abs(t["cy"] - cy_px) <= 12.0 * scale
                and -4.0 * scale <= (t["x0"] - x1_px) <= 32.0 * scale
                and _is_legend_text_candidate(t["text"])
            ):
                return True
        return False

    def _inside_table(rect: fitz.Rect) -> bool:
        for tb in table_bboxes:
            tb_pad = fitz.Rect(tb.x0 - 6.0, tb.y0 - 6.0, tb.x1 + 6.0, tb.y1 + 6.0)
            if rect.intersects(tb_pad) and (rect.width > tb.width * 0.4 or rect.height < 20):
                return True
        return False

    for d in drawings:
        rect = fitz.Rect(d["rect"])
        if rect.y1 < reg_y0_pt or rect.y0 > reg_y1_pt or _inside_table(rect):
            continue
        stroke_hex, fill_hex = _effective_drawing_colors(d)
        if not stroke_hex and not fill_hex:
            continue
        items = d.get("items", [])
        if not items:
            continue

        # Capture long horizontal/vertical gridlines (including dashed multi-segment gridlines & thin filled axis lines)
        has_re = any(it[0] == "re" for it in items)
        all_lines = all(it[0] == "l" for it in items)
        for it in items:
            if it[0] == "l":
                p1, p2 = it[1], it[2]
                dx = abs(p2.x - p1.x)
                dy = abs(p2.y - p1.y)
                if dy < 1.0 and dx > page_w * 0.18:
                    grid_h_lines.append(
                        (p1.y * scale, min(p1.x, p2.x) * scale, max(p1.x, p2.x) * scale)
                    )
                elif dx < 1.0 and dy > 35.0:
                    grid_v_lines.append(
                        (p1.x * scale, min(p1.y, p2.y) * scale, max(p1.y, p2.y) * scale)
                    )

        if not has_re and all_lines:
            if rect.height <= 1.5 and rect.width > page_w * 0.18 and rect.y0 > reg_y0_pt + 20.0:
                grid_h_lines.append(
                    (((rect.y0 + rect.y1) / 2.0) * scale, rect.x0 * scale, rect.x1 * scale)
                )
            elif rect.width <= 1.5 and rect.height >= 35.0:
                grid_v_lines.append(
                    (((rect.x0 + rect.x1) / 2.0) * scale, rect.y0 * scale, rect.y1 * scale)
                )

        cx_px = ((rect.x0 + rect.x1) / 2.0) * scale
        cy_px = ((rect.y0 + rect.y1) / 2.0) * scale
        x1_px = rect.x1 * scale

        # Legend swatches (short colored line or small square/marker adjacent to non-numeric label text)
        is_legend_item = False
        if stroke_hex and not _is_neutral_color(stroke_hex) and stroke_hex != "#000000" and len(items) <= 2:
            if 5.0 <= rect.width <= 50.0 and rect.height <= 6.0 and _is_adjacent_legend_text(x1_px, cy_px):
                legend_swatches.append({"color": stroke_hex, "cx": cx_px, "cy": cy_px, "x1": x1_px})
                is_legend_item = True
        if (
            not is_legend_item
            and fill_hex
            and not _is_neutral_color(fill_hex)
            and fill_hex != "#000000"
            and len(items) <= 4
            and 3.0 <= rect.width <= 24.0
            and 3.0 <= rect.height <= 24.0
            and _is_adjacent_legend_text(x1_px, cy_px)
        ):
            legend_swatches.append({"color": fill_hex, "cx": cx_px, "cy": cy_px, "x1": x1_px})
            is_legend_item = True

        # Vector dots/markers (diamonds, circles, triangles drawn as small simple closed paths)
        marker_col = (
            fill_hex if (fill_hex and not _is_neutral_color(fill_hex) and fill_hex != "#000000")
            else (stroke_hex if (stroke_hex and not _is_neutral_color(stroke_hex) and stroke_hex != "#000000") else None)
        )
        if (
            not is_legend_item
            and marker_col
            and 2.0 <= rect.width <= 18.0
            and 2.0 <= rect.height <= 18.0
            and 3 <= len(items) <= 16
            and any(it[0] in ("l", "c") for it in items)
            and not _is_axis_aligned_rect_poly(items)
        ):
            scatter_by_col.setdefault(marker_col, []).append((cx_px, cy_px))
            if fill_hex and not _is_neutral_color(fill_hex):
                scatter_filled_cols.add(marker_col)

        # Stroked multi-point curves/lines
        if stroke_hex and len(items) >= 3 and rect.width > page_w * 0.15 and rect.height > 1.5:
            r_c, g_c, b_c = int(stroke_hex[1:3], 16), int(stroke_hex[3:5], 16), int(stroke_hex[5:7], 16)
            is_grid_gray = (max(r_c, g_c, b_c) - min(r_c, g_c, b_c) <= 4 and min(r_c, g_c, b_c) > 120)
            if min(r_c, g_c, b_c) <= 220 and not is_grid_gray:
                pts: list[tuple[float, float]] = []
                for it in items:
                    op = it[0]
                    if op == "l":
                        p1, p2 = it[1], it[2]
                        pt1 = (p1.x * scale, p1.y * scale)
                        pt2 = (p2.x * scale, p2.y * scale)
                        if not pts or pts[-1] != pt1:
                            pts.append(pt1)
                        pts.append(pt2)
                    elif op == "c":
                        for bx, by in _sample_bezier(it[1], it[2], it[3], it[4]):
                            pts.append((bx * scale, by * scale))
                if len(pts) >= 4:
                    line_series_by_col.setdefault(stroke_hex, []).extend(pts)

        # Filled bars (both vertical and horizontal, bundled or individual)
        is_title_accent = rect.x0 < 35.0 and rect.width < 8.0 and rect.y0 < reg_y0_pt + 32.0
        if (
            not is_legend_item
            and not is_title_accent
            and fill_hex
            and not _is_neutral_color(fill_hex)
            and fill_hex not in ("#000000", "#000a23")
        ):
            if has_re:
                min_dim = 0.05 if len(items) >= 2 else 1.2
                for it in items:
                    if it[0] == "re":
                        r = fitz.Rect(it[1])
                        if (
                            min_dim <= r.width <= page_w * 0.85
                            and min_dim <= r.height <= page_h * 0.85
                            and not (len(items) == 1 and r.height < 1.2 and r.width > 30.0)
                        ):
                            raw_bars.append(
                                (r.x0 * scale, r.y0 * scale, r.x1 * scale, r.y1 * scale, fill_hex)
                            )
            elif (
                _is_axis_aligned_rect_poly(items)
                and 1.5 <= rect.width <= page_w * 0.85
                and 1.5 <= rect.height <= page_h * 0.85
                and min(rect.width, rect.height) >= 1.5
            ):
                raw_bars.append(
                    (rect.x0 * scale, rect.y0 * scale, rect.x1 * scale, rect.y1 * scale, fill_hex)
                )

    raw_series: list[RawSeries] = []
    line_series: list[RawSeries] = []
    bar_series: list[RawSeries] = []
    scatter_series: list[RawSeries] = []

    valid_lines = {c: pts for c, pts in line_series_by_col.items() if len(pts) >= 6}
    for idx, (col, pts) in enumerate(valid_lines.items(), start=1):
        line_series.append(
            RawSeries(
                name=f"Vektor-Linie {idx} ({col})",
                color_hex=col,
                points=sorted(pts, key=lambda p: p[0]),
            )
        )

    # Extract bars (vertical, horizontal, stacked, or combo alongside lines)
    min_total_bars = 8 if line_series else 2
    horizontal_bars = False
    bar_bounds_override: Optional[PlotBounds] = None
    explicit_h_x_ticks: Optional[list[tuple[float, str]]] = None
    explicit_h_y_ticks: Optional[list[tuple[float, str]]] = None
    raw_bars_by_col: dict[str, list[tuple[float, float, float, float]]] = {}

    if len(raw_bars) >= min_total_bars:
        orient = _detect_bar_orientation(raw_bars, scale)
        horizontal_bars = (orient == "horizontal") and not line_series

        for x0, y0, x1, y1, col in raw_bars:
            raw_bars_by_col.setdefault(col, []).append((x0, y0, x1, y1))

        if horizontal_bars:
            x_edges = [b[0] for b in raw_bars] + [b[2] for b in raw_bars]
            baseline_x = _find_edge_baseline(x_edges, [g[0] for g in grid_v_lines], scale)
            bars_by_col = _merge_diverging_bar_colors(
                raw_bars_by_col, baseline_x, legend_swatches, horizontal=True, scale=scale
            )
            all_h_bars = [b for bs in bars_by_col.values() for b in bs]
            x_min_b = min(b[0] for b in all_h_bars)
            x_max_b = max(b[2] for b in all_h_bars)
            y_top_b = min(b[1] for b in all_h_bars)
            y_bot_b = max(b[3] for b in all_h_bars)

            explicit_h_x_ticks = _extract_horizontal_bar_x_ticks(
                text_items, y_bot_b, x_min_b, x_max_b, scale
            )
            tick_x_left = (
                min(px for px, _ in explicit_h_x_ticks) if explicit_h_x_ticks else x_min_b
            )
            left_limit = min(x_min_b, tick_x_left)
            y_cat_labels = _extract_left_category_labels(
                text_lines, left_limit, y_top_b, y_bot_b, scale
            )
            explicit_h_y_ticks = [(lbl["cy"], lbl["text"]) for lbl in y_cat_labels]
            cat_map = _assign_horizontal_bar_categories(bars_by_col, y_cat_labels, scale)

            # Order series top-to-bottom by first bar Y (matches grouped legend order Nov-26, Oct-26, Sep-26)
            ordered_cols = sorted(
                bars_by_col.keys(),
                key=lambda c: min((b[1] + b[3]) / 2.0 for b in bars_by_col[c]),
            )
            for idx, col in enumerate(ordered_cols, start=1):
                bs_sorted = sorted(bars_by_col[col], key=lambda b: (b[1] + b[3]) / 2.0)
                pts = [
                    (
                        x0 if abs(x0 - baseline_x) >= abs(x1 - baseline_x) else x1,
                        (y0 + y1) / 2.0,
                    )
                    for x0, y0, x1, y1 in bs_sorted
                ]
                bar_series.append(
                    RawSeries(
                        name=f"Balkenserie {idx} ({col})",
                        color_hex=col,
                        points=pts,
                        categories=cat_map.get(col, []),
                        is_bar=True,
                        is_horizontal=True,
                    )
                )

            bx_min = min(x_min_b, min(px for px, _ in explicit_h_x_ticks)) if explicit_h_x_ticks else x_min_b
            bx_max = max(x_max_b, max(px for px, _ in explicit_h_x_ticks)) if explicit_h_x_ticks else x_max_b
            bar_bounds_override = PlotBounds(
                x_min_px=bx_min,
                x_max_px=bx_max,
                y_min_px=y_top_b,
                y_max_px=y_bot_b,
            )
        else:
            # Vertical bar chart (supports stacked pos/neg, diverging, single, and combo with lines)
            is_stacked = _is_stacked_vertical_bars(raw_bars, scale)
            if is_stacked:
                zero_y_px = _find_stacked_zero_line(raw_bars, grid_h_lines, scale)
                for idx, (col, bs) in enumerate(raw_bars_by_col.items(), start=1):
                    if len(bs) < 2:
                        continue
                    pts = []
                    for x0, y0, x1, y1 in sorted(bs, key=lambda b: b[0]):
                        cx = (x0 + x1) / 2.0
                        seg_h = y1 - y0
                        bar_cy = (y0 + y1) / 2.0
                        tip_y = (zero_y_px - seg_h) if bar_cy <= zero_y_px else (zero_y_px + seg_h)
                        pts.append((cx, tip_y))
                    bar_series.append(
                        RawSeries(
                            name=f"Balkenserie {idx} ({col})",
                            color_hex=col,
                            points=pts,
                            is_bar=True,
                            is_stacked=True,
                        )
                    )
            else:
                y_edges = [b[1] for b in raw_bars] + [b[3] for b in raw_bars]
                baseline_y = _find_edge_baseline(y_edges, [g[0] for g in grid_h_lines], scale)
                bars_by_col = _merge_diverging_bar_colors(
                    raw_bars_by_col, baseline_y, legend_swatches, horizontal=False, scale=scale
                )
                for idx, (col, bs) in enumerate(bars_by_col.items(), start=1):
                    if len(bs) < (4 if line_series else 2):
                        continue
                    pts = []
                    for x0, y0, x1, y1 in sorted(bs, key=lambda b: b[0]):
                        cx = (x0 + x1) / 2.0
                        tip_y = y0 if abs(y0 - baseline_y) >= abs(y1 - baseline_y) else y1
                        pts.append((cx, tip_y))
                    bar_series.append(
                        RawSeries(
                            name=f"Balkenserie {idx} ({col})",
                            color_hex=col,
                            points=pts,
                            is_bar=True,
                        )
                    )

    valid_scatter = {c: pts for c, pts in scatter_by_col.items() if len(pts) >= 2}
    for col, pts in valid_scatter.items():
        # Skip markers that sit on top of an already-extracted line of the same color
        is_line_marker = False
        for ls in line_series:
            if _hex_distance(ls.color_hex, col) <= 35.0 and len(ls.points) >= 2:
                xs_l = [p[0] for p in ls.points]
                ys_l = [p[1] for p in ls.points]
                on_line = sum(
                    1 for px, py in pts
                    if min(xs_l) - 5 <= px <= max(xs_l) + 5
                    and any(abs(px - lx) <= 6.0 and abs(py - ly) <= 6.0 for lx, ly in zip(xs_l, ys_l))
                )
                if on_line >= max(2, int(0.7 * len(pts))):
                    is_line_marker = True
                    break
        if is_line_marker:
            continue
        # Skip small callout/highlight markers (<= 2 points or <= 3 hollow circles) without legend on line/bar charts
        has_legend = any(_hex_distance(col, sw.get("color", "")) <= 35.0 for sw in legend_swatches)
        if (line_series or bar_series) and not has_legend and (
            len(pts) <= 2 or (col not in scatter_filled_cols and len(pts) <= 3)
        ):
            continue
        s_idx = len(line_series) + len(bar_series) + len(scatter_series) + 1
        scatter_series.append(
            RawSeries(
                name=f"Punktserie {s_idx} ({col})",
                color_hex=col,
                points=sorted(pts, key=lambda p: p[0]),
                is_scatter=True,
            )
        )

    # Align vertical bar + dot combo categories by X coordinate (e.g. UBS Page 5)
    if bar_series and scatter_series and not horizontal_bars:
        ref_xs = [p[0] for p in bar_series[0].points]
        y_bot_bars = max(b[3] for bs in raw_bars_by_col.values() for b in bs)
        bottom_labels = [
            t for t in text_items if t["y0"] >= y_bot_bars - 10.0 * scale and len(t["text"]) >= 2
        ]
        bar_cats: list[str] = []
        step_x = (ref_xs[-1] - ref_xs[0]) / max(1, len(ref_xs) - 1) if len(ref_xs) > 1 else 20.0
        for bi, bx in enumerate(ref_xs):
            matched_lbl = None
            best_dx = step_x * 0.65
            for t in bottom_labels:
                dx = abs(t["cx"] - bx)
                if dx < best_dx:
                    best_dx = dx
                    matched_lbl = t["text"]
            bar_cats.append(matched_lbl or f"Kategorie {bi + 1}")
        for bs_rs in bar_series:
            if len(bs_rs.points) == len(bar_cats):
                bs_rs.categories = list(bar_cats)
        for sc_rs in scatter_series:
            sc_cats: list[str] = []
            for px, _ in sc_rs.points:
                nearest_i = min(range(len(ref_xs)), key=lambda i: abs(ref_xs[i] - px))
                sc_cats.append(bar_cats[nearest_i])
            sc_rs.categories = sc_cats

    raw_series.extend(line_series)
    raw_series.extend(bar_series)
    raw_series.extend(scatter_series)

    if not raw_series:
        return None

    if line_series:
        chart_type = "line"
    elif bar_series:
        chart_type = "bar"
    elif scatter_series:
        chart_type = "scatter"
    else:
        chart_type = "line"

    all_pts = [p for rs in raw_series for p in rs.points]
    all_bar_rects = [b for bs in raw_bars_by_col.values() for b in bs]
    if bar_bounds_override is not None:
        bounds = bar_bounds_override
    else:
        if grid_h_lines:
            y_min_px = min(g[0] for g in grid_h_lines)
            y_max_px = max(g[0] for g in grid_h_lines)
            grid_x_min = min(g[1] for g in grid_h_lines)
            grid_x_max = max(g[2] for g in grid_h_lines)
            data_x_min = min(p[0] for p in all_pts)
            data_x_max = max(p[0] for p in all_pts)
            if chart_type == "line" and (data_x_max - data_x_min) > 0.7 * max(1.0, grid_x_max - grid_x_min):
                if data_x_min < max(0.0, grid_x_min - 12.0 * scale):
                    x_min_px, x_max_px = grid_x_min, grid_x_max
                else:
                    x_min_px, x_max_px = data_x_min, data_x_max
            else:
                x_min_px, x_max_px = grid_x_min, grid_x_max
        else:
            x_min_px = min(p[0] for p in all_pts)
            x_max_px = max(p[0] for p in all_pts)
            y_min_px = min(p[1] for p in all_pts)
            y_max_px = max(p[1] for p in all_pts)

        if all_bar_rects:
            y_min_px = min(y_min_px, min(b[1] for b in all_bar_rects))
            y_max_px = max(y_max_px, max(b[3] for b in all_bar_rects))
            x_min_px = min(x_min_px, min(b[0] for b in all_bar_rects))
            x_max_px = max(x_max_px, max(b[2] for b in all_bar_rects))

        if grid_v_lines and not grid_h_lines:
            v_xs = [g[0] for g in grid_v_lines]
            if max(v_xs) - min(v_xs) > pw * 0.25:
                x_min_px = min(x_min_px, min(v_xs))
                x_max_px = max(x_max_px, max(v_xs))

        # Expand Y-bounds to include curve points and left Y-axis ticks when gridlines are partial
        if all_pts:
            y_min_px = min(y_min_px, min(p[1] for p in all_pts))
            y_max_px = max(y_max_px, max(p[1] for p in all_pts))
        left_num_ys = [
            t["cy"]
            for t in text_items
            if t["x0"] < x_min_px
            and t["x1"] <= x_min_px + 6.0 * scale
            and x_min_px - t["x1"] <= 45.0 * scale
            and reg_y0_px + 15.0 * scale <= t["cy"] <= reg_y1_px - 10.0 * scale
            and len(t["text"]) <= 14
            and len(t["text"].split()) <= 2
            and re.match(r"^[+\-−–$€£]?\s*\d", t["text"].strip())
            and parse_locale_number(t["text"]) is not None
        ]
        if len(left_num_ys) >= 2:
            y_min_px = min(y_min_px, min(left_num_ys))
            y_max_px = max(y_max_px, max(left_num_ys))

        if y_max_px - y_min_px < 10.0 and all_pts:
            y_min_px = min(p[1] for p in all_pts)
            y_max_px = max(p[1] for p in all_pts)

        bounds = PlotBounds(x_min_px=x_min_px, x_max_px=x_max_px, y_min_px=y_min_px, y_max_px=y_max_px)

    # Extract explicit left/right numeric Y-ticks & bottom X-ticks for vertical charts
    explicit_v_y_ticks: Optional[list[tuple[float, str]]] = None
    explicit_v_y2_ticks: Optional[list[tuple[float, str]]] = None
    explicit_v_x_ticks: Optional[list[tuple[float, str]]] = None
    if not horizontal_bars:
        def _is_axis_num_token(txt: str) -> bool:
            s = txt.strip()
            if not s or len(s) > 14 or len(s.split()) > 2 or s.endswith((".", ")", ",", ";", ":")):
                return False
            if not re.fullmatch(
                r"[+\-−–$€£]?\s*\d[\d'’.,\s]*(?:%|bps|ppt|pp|k|m|bn|mio\.?|mrd\.?|tsd\.?|chf|eur|usd|x)?",
                s,
                re.IGNORECASE,
            ):
                return False
            return parse_locale_number(s) is not None

        left_ticks = [
            (t["cy"], t["text"])
            for t in text_items
            if t["x0"] < bounds.x_min_px
            and t["x1"] <= bounds.x_min_px + 6.0 * scale
            and bounds.x_min_px - t["x1"] <= 45.0 * scale
            and bounds.y_min_px - 15.0 <= t["cy"] <= bounds.y_max_px + 8.0
            and _is_axis_num_token(t["text"])
        ]
        if len(left_ticks) >= 2:
            explicit_v_y_ticks = left_ticks
        right_ticks = [
            (t["cy"], t["text"])
            for t in text_lines
            if t["x1"] > bounds.x_max_px
            and bounds.x_max_px - 6.0 * scale <= t["x0"] <= bounds.x_max_px + 25.0 * scale
            and t["x1"] <= bounds.x_max_px + 55.0 * scale
            and bounds.y_min_px - 15.0 <= t["cy"] <= bounds.y_max_px + 8.0
            and _is_axis_num_token(t["text"])
        ]
        if len(right_ticks) >= 2:
            explicit_v_y2_ticks = right_ticks

        # Bottom X-axis ticks strictly below plot bottom (or below bottom Y-tick), excluding Y-axis columns
        x_cands = [
            t
            for t in text_items
            if bounds.y_max_px - 2.0 * scale <= t["cy"] <= bounds.y_max_px + 55.0 * scale
            and bounds.x_min_px - 30.0 * scale <= t["cx"] <= bounds.x_max_px + 30.0 * scale
            and not (t["cy"] <= bounds.y_max_px + 4.0 * scale and (t["x1"] <= bounds.x_min_px - 2.0 * scale or t["x0"] >= bounds.x_max_px + 2.0 * scale))
            and len(t["text"]) <= 18
        ]
        if len(x_cands) >= 2:
            x_cands.sort(key=lambda t: t["cy"])
            x_rows: list[list[dict[str, Any]]] = []
            for t in x_cands:
                if not x_rows or abs(t["cy"] - x_rows[-1][0]["cy"]) > 7.0 * scale:
                    x_rows.append([t])
                else:
                    x_rows[-1].append(t)
            best_x_row: Optional[list[dict[str, Any]]] = None
            best_x_score = (0, 0)
            for row in x_rows:
                date_cnt = sum(1 for item in row if parse_flexible_date(item["text"]) is not None)
                num_cnt = sum(1 for item in row if _is_axis_num_token(item["text"]))
                p_cnt = max(date_cnt, num_cnt)
                if p_cnt >= 2:
                    sc = (1 if date_cnt >= 2 else 0, p_cnt)
                    if sc > best_x_score:
                        best_x_score = sc
                        best_x_row = row
            if best_x_row is not None:
                best_x_row.sort(key=lambda t: t["cx"])
                explicit_v_x_ticks = [(t["cx"], t["text"]) for t in best_x_row]

    match_legend_names(raw_series, legend_swatches, text_items)
    cal, ticks = infer_axis_calibration(
        bounds=bounds,
        text_items=text_items,
        grid_y_positions=[g[0] for g in grid_h_lines],
        context_text=page_text,
        chart_type=chart_type,
        explicit_x_ticks=explicit_h_x_ticks if horizontal_bars else explicit_v_x_ticks,
        explicit_y_ticks=explicit_h_y_ticks if horizontal_bars else explicit_v_y_ticks,
        explicit_y2_ticks=(explicit_v_y2_ticks or []) if not horizontal_bars else [],
        horizontal_bars=horizontal_bars,
    )

    # Suppress table shading false-positives when no real axis ticks exist and bars overlap a detected table
    if (
        not reg_title
        and not line_series
        and not scatter_series
        and table_bboxes
        and not (explicit_h_x_ticks if horizontal_bars else explicit_v_x_ticks)
        and not (explicit_h_y_ticks if horizontal_bars else explicit_v_y_ticks)
    ):
        pad_tb = 12.0
        for b in all_bar_rects:
            b_pt = fitz.Rect(b[0] / scale, b[1] / scale, b[2] / scale, b[3] / scale)
            if any(b_pt.intersects(fitz.Rect(tb.x0 - pad_tb, tb.y0 - pad_tb, tb.x1 + pad_tb, tb.y1 + pad_tb)) for tb in table_bboxes):
                return None

    # Auto-assign RHS series to secondary Y axis when explicit RHS label and Y2 axis are present
    if cal.y2_enabled:
        for rs in raw_series:
            if _RHS_SERIES_RE.search(rs.name):
                rs.y_axis = "secondary"

    cid = f"p{page_number}_vector" if vec_idx == 1 else f"p{page_number}_vector_{vec_idx}"
    short_title = f" · {reg_title[:48]}" if reg_title else ""
    kind_lbl = "Horizontaler Balken-Chart" if horizontal_bars else "Vektor-Chart"
    return ChartCandidate(
        candidate_id=cid,
        label=f"Seite {page_number}{short_title} · {kind_lbl} ({len(raw_series)} Serien)",
        source_type="pdf",
        chart_type=chart_type,  # type: ignore[arg-type]
        page_number=page_number,
        preview_png=page_png,
        width=pw,
        height=ph,
        suggested_bounds=bounds,
        suggested_calibration=cal,
        raw_series=raw_series,
        ocr_ticks=ticks,
    )


def _collect_pdf_text_items(page: fitz.Page, scale: float) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    text_dict = page.get_text("dict")
    for block in text_dict.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                txt = span.get("text", "").strip()
                if not txt:
                    continue
                bbox = span["bbox"]
                items.append(
                    {
                        "text": txt,
                        "x0": bbox[0] * scale,
                        "y0": bbox[1] * scale,
                        "x1": bbox[2] * scale,
                        "y1": bbox[3] * scale,
                        "cx": ((bbox[0] + bbox[2]) / 2.0) * scale,
                        "cy": ((bbox[1] + bbox[3]) / 2.0) * scale,
                    }
                )
    return items


def _collect_pdf_text_lines(page: fitz.Page, scale: float) -> list[dict[str, Any]]:
    """Collect whole-line text items by joining spans on the same PyMuPDF line."""
    lines: list[dict[str, Any]] = []
    text_dict = page.get_text("dict")
    for block in text_dict.get("blocks", []):
        for line in block.get("lines", []):
            spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
            if not spans:
                continue
            txt = " ".join("".join(s.get("text", "") for s in spans).split())
            if not txt:
                continue
            bbox = line["bbox"]
            lines.append(
                {
                    "text": txt,
                    "x0": bbox[0] * scale,
                    "y0": bbox[1] * scale,
                    "x1": bbox[2] * scale,
                    "y1": bbox[3] * scale,
                    "cx": ((bbox[0] + bbox[2]) / 2.0) * scale,
                    "cy": ((bbox[1] + bbox[3]) / 2.0) * scale,
                }
            )
    return lines
