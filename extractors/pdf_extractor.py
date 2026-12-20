"""PDF extraction pipeline using PyMuPDF: vector charts, embedded images, and tables."""

from __future__ import annotations

import io
from typing import Any, Optional

import pymupdf as fitz
import pandas as pd
from PIL import Image

from core.calibration import (
    _hex_distance,
    infer_axis_calibration,
    match_legend_names,
    parse_locale_number,
)
from core.models import ChartCandidate, PlotBounds, RawSeries
from extractors.image_extractor import parse_image_to_candidate, rgb_to_hex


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

    # 3. Native PDF vector charts (lines/curves & bar charts), ignoring table frames
    vec_cand = _extract_vector_chart(
        page=page,
        page_number=page_number,
        page_png=page_png,
        pw=pw,
        ph=ph,
        scale=render_scale,
        page_text=page_text,
        table_bboxes=table_bboxes,
    )
    if vec_cand is not None:
        candidates.append(vec_cand)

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


def _extract_vector_chart(
    page: fitz.Page,
    page_number: int,
    page_png: bytes,
    pw: int,
    ph: int,
    scale: float,
    page_text: str,
    table_bboxes: list[fitz.Rect],
) -> Optional[ChartCandidate]:
    drawings = page.get_drawings()
    if len(drawings) < 4:
        return None

    page_w, page_h = page.rect.width, page.rect.height
    grid_h_lines: list[tuple[float, float, float]] = []  # (y, x0, x1)
    grid_v_lines: list[tuple[float, float, float]] = []  # (x, y0, y1)

    line_series_by_col: dict[str, list[tuple[float, float]]] = {}
    bars_by_col: dict[str, list[tuple[float, float, float, float]]] = {}
    scatter_by_col: dict[str, list[tuple[float, float]]] = {}
    legend_swatches: list[dict] = []
    text_items = _collect_pdf_text_items(page, scale)

    def _is_adjacent_legend_text(x1_px: float, cy_px: float) -> bool:
        for t in text_items:
            if abs(t["cy"] - cy_px) <= 12.0 * scale and -4.0 * scale <= (t["x0"] - x1_px) <= 28.0 * scale and len(t["text"]) >= 2:
                return True
        return False

    def _inside_table(rect: fitz.Rect) -> bool:
        for tb in table_bboxes:
            if rect.intersects(tb) and (rect.width > tb.width * 0.4 or rect.height < 20):
                return True
        return False

    for d in drawings:
        rect = fitz.Rect(d["rect"])
        if _inside_table(rect):
            continue
        stroke_hex = _fitz_color_to_hex(d.get("color"))
        fill_hex = _fitz_color_to_hex(d.get("fill"))
        items = d.get("items", [])

        # Unpack individual line segments so bundled gridlines (e.g. d[5] with 9 lines) are all captured
        for it in items:
            if it[0] == "l":
                p1, p2 = it[1], it[2]
                dx = abs(p2.x - p1.x)
                dy = abs(p2.y - p1.y)
                if dy < 1.0 and dx > page_w * 0.25:
                    grid_h_lines.append(
                        (p1.y * scale, min(p1.x, p2.x) * scale, max(p1.x, p2.x) * scale)
                    )
                elif dx < 1.0 and dy > page_h * 0.20:
                    grid_v_lines.append(
                        (p1.x * scale, min(p1.y, p2.y) * scale, max(p1.y, p2.y) * scale)
                    )

        cx_px = ((rect.x0 + rect.x1) / 2.0) * scale
        cy_px = ((rect.y0 + rect.y1) / 2.0) * scale
        x1_px = rect.x1 * scale

        # Short horizontal colored legend lines
        is_legend_item = False
        if stroke_hex and not _is_neutral_color(stroke_hex) and len(items) <= 2:
            if 5.0 <= rect.width <= 50.0 and rect.height <= 6.0:
                legend_swatches.append({"color": stroke_hex, "cx": cx_px, "cy": cy_px, "x1": x1_px})
                is_legend_item = True
        elif fill_hex and not _is_neutral_color(fill_hex) and 3.0 <= rect.width <= 24.0 and 3.0 <= rect.height <= 24.0:
            if _is_adjacent_legend_text(x1_px, cy_px):
                legend_swatches.append({"color": fill_hex, "cx": cx_px, "cy": cy_px, "x1": x1_px})
                is_legend_item = True

        # Vector dots/markers (diamonds, circles, triangles drawn as small closed paths)
        marker_col = (
            fill_hex if (fill_hex and not _is_neutral_color(fill_hex))
            else (stroke_hex if (stroke_hex and not _is_neutral_color(stroke_hex)) else None)
        )
        if (
            not is_legend_item
            and marker_col
            and 2.0 <= rect.width <= 18.0
            and 2.0 <= rect.height <= 18.0
            and len(items) >= 3
            and any(it[0] in ("l", "c") for it in items)
        ):
            scatter_by_col.setdefault(marker_col, []).append((cx_px, cy_px))

        # Stroked multi-point curves/lines
        if stroke_hex and len(items) >= 3 and rect.width > page_w * 0.15:
            # Allow series colors including medium/warm grays (like #8e8d83) if multi-point curve,
            # excluding near-white backgrounds and light pure-gray gridlines
            r_c, g_c, b_c = int(stroke_hex[1:3], 16), int(stroke_hex[3:5], 16), int(stroke_hex[5:7], 16)
            is_grid_gray = (max(r_c, g_c, b_c) - min(r_c, g_c, b_c) <= 4 and min(r_c, g_c, b_c) > 120)
            if min(r_c, g_c, b_c) <= 220 and not is_grid_gray:
                pts: list[tuple[float, float]] = []
                for it in items:
                    op = it[0]
                    if op == "l":
                        p1, p2 = it[1], it[2]
                        pts.append((p1.x * scale, p1.y * scale))
                        pts.append((p2.x * scale, p2.y * scale))
                    elif op == "c":
                        for bx, by in _sample_bezier(it[1], it[2], it[3], it[4]):
                            pts.append((bx * scale, by * scale))
                if len(pts) >= 4:
                    line_series_by_col.setdefault(stroke_hex, []).extend(pts)

        # Filled bars (rectangles not spanning full page and narrow enough to be bars)
        if not is_legend_item and fill_hex and not _is_neutral_color(fill_hex):
            for it in items:
                if it[0] == "re":
                    r = fitz.Rect(it[1])
                    if 2.0 <= r.width <= page_w * 0.08 and 2.0 <= r.height <= page_h * 0.75:
                        bars_by_col.setdefault(fill_hex, []).append(
                            (r.x0 * scale, r.y0 * scale, r.x1 * scale, r.y1 * scale)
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

    if not valid_lines:
        valid_bars = {c: bs for c, bs in bars_by_col.items() if len(bs) >= 4}
        for idx, (col, bs) in enumerate(valid_bars.items(), start=1):
            y_edges = [round(b[1], 1) for b in bs] + [round(b[3], 1) for b in bs]
            baseline = max(set(y_edges), key=y_edges.count)
            pts = []
            for x0, y0, x1, y1 in sorted(bs, key=lambda b: b[0]):
                cx = (x0 + x1) / 2.0
                tip_y = y0 if abs(y0 - baseline) >= abs(y1 - baseline) else y1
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
        s_idx = len(line_series) + len(bar_series) + len(scatter_series) + 1
        scatter_series.append(
            RawSeries(
                name=f"Punktserie {s_idx} ({col})",
                color_hex=col,
                points=sorted(pts, key=lambda p: p[0]),
                is_scatter=True,
            )
        )

    # Align bar + dot combo categories by X coordinate so missing dots don't shift categories
    if bar_series and scatter_series:
        ref_xs = [p[0] for p in bar_series[0].points]
        y_bot_bars = max(b[3] for bs in bars_by_col.values() for b in bs)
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

    if line_series:
        chart_type = "line"
    elif bar_series:
        chart_type = "bar"
    elif scatter_series:
        chart_type = "scatter"
    else:
        chart_type = "line"

    if not raw_series:
        return None

    all_pts = [p for rs in raw_series for p in rs.points]
    if grid_h_lines:
        y_min_px = min(g[0] for g in grid_h_lines)
        y_max_px = max(g[0] for g in grid_h_lines)
        grid_x_min = min(g[1] for g in grid_h_lines)
        grid_x_max = max(g[2] for g in grid_h_lines)
        # For line charts, prefer exact curve horizontal extent when close to gridline span
        data_x_min = min(p[0] for p in all_pts)
        data_x_max = max(p[0] for p in all_pts)
        if chart_type == "line" and (data_x_max - data_x_min) > 0.7 * max(1.0, grid_x_max - grid_x_min):
            x_min_px, x_max_px = data_x_min, data_x_max
        else:
            x_min_px, x_max_px = grid_x_min, grid_x_max
    else:
        x_min_px = min(p[0] for p in all_pts)
        x_max_px = max(p[0] for p in all_pts)
        y_min_px = min(p[1] for p in all_pts)
        y_max_px = max(p[1] for p in all_pts)

    if grid_v_lines and not grid_h_lines:
        v_xs = [g[0] for g in grid_v_lines]
        if max(v_xs) - min(v_xs) > pw * 0.25:
            x_min_px = min(x_min_px, min(v_xs))
            x_max_px = max(x_max_px, max(v_xs))

    # Guard against degenerate single-line Y-bounds when curve extends vertically beyond single zero-line
    if y_max_px - y_min_px < 10.0 and all_pts:
        y_min_px = min(p[1] for p in all_pts)
        y_max_px = max(p[1] for p in all_pts)

    bounds = PlotBounds(x_min_px=x_min_px, x_max_px=x_max_px, y_min_px=y_min_px, y_max_px=y_max_px)
    text_items = _collect_pdf_text_items(page, scale)
    match_legend_names(raw_series, legend_swatches, text_items)
    cal, ticks = infer_axis_calibration(
        bounds=bounds,
        text_items=text_items,
        grid_y_positions=[g[0] for g in grid_h_lines],
        context_text=page_text,
        chart_type=chart_type,
    )

    return ChartCandidate(
        candidate_id=f"p{page_number}_vector",
        label=f"Seite {page_number} · Vektor-Chart ({len(raw_series)} Serien)",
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


def _collect_pdf_text_items(page: fitz.Page, scale: float) -> list[dict]:
    items: list[dict] = []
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
