"""SVG chart geometry, axis-tick, legend, and series extractor."""

from __future__ import annotations

import math
import re
from typing import Optional
from xml.etree import ElementTree as ET

import pymupdf as fitz  # PyMuPDF renders SVG to PNG natively
import numpy as np
from svgpathtools import CubicBezier, Line, QuadraticBezier, parse_path

from core.calibration import _hex_distance, infer_axis_calibration, match_legend_names
from core.models import ChartCandidate, PlotBounds, RawSeries

SVG_NS = "{http://www.w3.org/2000/svg}"


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1].lower() if "}" in tag else tag.lower()


def _parse_float_attr(val: Optional[str], default: float = 0.0) -> float:
    if not val:
        return default
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(val))
    return float(m.group(0)) if m else default


def _parse_transform(transform_str: Optional[str]) -> np.ndarray:
    """Parse an SVG transform attribute into a 3x3 affine matrix."""
    mat = np.eye(3, dtype=float)
    if not transform_str:
        return mat
    for fn, args_str in re.findall(r"([a-zA-Z]+)\s*\(([^)]*)\)", transform_str):
        nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", args_str)]
        m = np.eye(3, dtype=float)
        fn = fn.lower()
        if fn == "translate" and len(nums) >= 1:
            tx = nums[0]
            ty = nums[1] if len(nums) >= 2 else 0.0
            m[0, 2], m[1, 2] = tx, ty
        elif fn == "scale" and len(nums) >= 1:
            sx = nums[0]
            sy = nums[1] if len(nums) >= 2 else sx
            m[0, 0], m[1, 1] = sx, sy
        elif fn == "matrix" and len(nums) == 6:
            a, b, c, d, e, f = nums
            m = np.array([[a, c, e], [b, d, f], [0.0, 0.0, 1.0]], dtype=float)
        elif fn == "rotate" and len(nums) >= 1:
            rad = math.radians(nums[0])
            cos_a, sin_a = math.cos(rad), math.sin(rad)
            cx = nums[1] if len(nums) >= 3 else 0.0
            cy = nums[2] if len(nums) >= 3 else 0.0
            t1 = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=float)
            r = np.array([[cos_a, -sin_a, 0], [sin_a, cos_a, 0], [0, 0, 1]], dtype=float)
            t2 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=float)
            m = t1 @ r @ t2
        mat = mat @ m
    return mat


def _apply_matrix(mat: np.ndarray, pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not pts:
        return []
    arr = np.ones((len(pts), 3), dtype=float)
    arr[:, 0] = [p[0] for p in pts]
    arr[:, 1] = [p[1] for p in pts]
    res = arr @ mat.T
    return [(float(r[0]), float(r[1])) for r in res]


def _extract_style(elem: ET.Element, inherited: dict[str, str]) -> dict[str, str]:
    style = dict(inherited)
    for k in ("stroke", "fill", "stroke-width", "opacity", "stroke-opacity", "fill-opacity", "display", "visibility"):
        if k in elem.attrib:
            style[k] = elem.attrib[k].strip()
    if "style" in elem.attrib:
        for decl in elem.attrib["style"].split(";"):
            if ":" in decl:
                k, v = decl.split(":", 1)
                style[k.strip().lower()] = v.strip()
    return style


def _normalize_color(color: Optional[str]) -> Optional[str]:
    if not color:
        return None
    c = color.strip().lower()
    if c in ("none", "transparent", "inherit", "currentcolor") or c.startswith("url("):
        return None
    if c.startswith("rgb("):
        nums = [int(float(x)) for x in re.findall(r"\d+(?:\.\d+)?", c)[:3]]
        if len(nums) == 3:
            return "#{:02x}{:02x}{:02x}".format(*[max(0, min(255, n)) for n in nums])
    if c.startswith("#"):
        if len(c) == 4:
            return f"#{c[1]*2}{c[2]*2}{c[3]*2}"
        if len(c) == 7:
            return c
    named = {
        "black": "#000000",
        "white": "#ffffff",
        "red": "#ff0000",
        "blue": "#0000ff",
        "green": "#008000",
        "gray": "#808080",
        "grey": "#808080",
        "orange": "#ffa500",
        "purple": "#800080",
    }
    return named.get(c, c)


def _is_neutral_gray_or_bg(hex_color: str) -> bool:
    if not hex_color.startswith("#") or len(hex_color) != 7:
        return False
    r = int(hex_color[1:3], 16)
    g = int(hex_color[3:5], 16)
    b = int(hex_color[5:7], 16)
    # Near white or very light gray gridlines
    if min(r, g, b) > 205:
        return True
    # Pure gray/black with very low saturation (often axes/gridlines/text)
    if max(r, g, b) - min(r, g, b) < 12 and min(r, g, b) > 120:
        return True
    return False


def _effective_marker_color(fill: Optional[str], stroke: Optional[str]) -> Optional[str]:
    """Pick the visible color of a dot/marker, handling hollow (white/none fill) markers."""
    if fill and not _is_neutral_gray_or_bg(fill):
        return fill
    if stroke and not _is_neutral_gray_or_bg(stroke):
        return stroke
    return None


def _point_to_polyline_dist(pt: tuple[float, float], poly: list[tuple[float, float]]) -> float:
    """Minimum Euclidean distance from a point to any segment of a polyline."""
    if not poly:
        return 1e9
    if len(poly) == 1:
        return math.hypot(pt[0] - poly[0][0], pt[1] - poly[0][1])
    px, py = pt
    best = 1e9
    for (x1, y1), (x2, y2) in zip(poly, poly[1:]):
        dx, dy = x2 - x1, y2 - y1
        seg_len2 = dx * dx + dy * dy
        if seg_len2 < 1e-9:
            d = math.hypot(px - x1, py - y1)
        else:
            t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / seg_len2))
            d = math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))
        if d < best:
            best = d
    return best


def render_svg_to_png(svg_markup: str, target_width: int = 1200) -> tuple[Optional[bytes], int, int]:
    """Render SVG XML markup to PNG bytes using PyMuPDF."""
    try:
        doc = fitz.open(stream=svg_markup.encode("utf-8"), filetype="svg")
        if len(doc) == 0:
            return None, 0, 0
        page = doc[0]
        scale = max(1.0, min(3.0, target_width / max(1.0, page.rect.width)))
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        return pix.tobytes("png"), pix.width, pix.height
    except Exception:
        return None, 0, 0


def parse_svg_to_candidate(
    svg_markup: str,
    candidate_id: str = "svg_1",
    label: str = "SVG Grafik",
    source_type: str = "svg",
) -> ChartCandidate:
    """Parse an SVG string into a ChartCandidate with raw series, bounds, and suggested calibration."""
    warnings: list[str] = []
    try:
        root = ET.fromstring(svg_markup)
    except ET.ParseError as exc:
        return ChartCandidate(
            candidate_id=candidate_id,
            label=label,
            source_type=source_type,  # type: ignore[arg-type]
            chart_type="line",
            warnings=[f"SVG konnte nicht geparst werden: {exc}"],
        )

    vb = root.attrib.get("viewBox")
    if vb:
        nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", vb)]
        vb_x, vb_y, vb_w, vb_h = (nums + [0, 0, 800, 400])[:4]
    else:
        vb_x, vb_y = 0.0, 0.0
        vb_w = _parse_float_attr(root.attrib.get("width"), 800.0)
        vb_h = _parse_float_attr(root.attrib.get("height"), 400.0)

    png_bytes, png_w, png_h = render_svg_to_png(svg_markup)
    scale_x = (png_w / vb_w) if (png_w and vb_w) else 1.0
    scale_y = (png_h / vb_h) if (png_h and vb_h) else 1.0

    def to_preview_px(pt: tuple[float, float]) -> tuple[float, float]:
        return ((pt[0] - vb_x) * scale_x, (pt[1] - vb_y) * scale_y)

    # Walk tree collecting geometric primitives & texts
    line_candidates: list[dict] = []
    bar_candidates: list[dict] = []
    scatter_candidates: list[dict] = []
    grid_lines: list[tuple[float, float, float, float]] = []
    legend_swatches: list[dict] = []
    texts: list[dict] = []
    d3_x_ticks: list[tuple[float, str]] = []
    d3_y_ticks: list[tuple[float, str]] = []
    d3_flags = {"domain_half_px": False, "axis_y_half_px": False}
    fallback_palette = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]

    def walk(
        elem: ET.Element,
        mat: np.ndarray,
        inherited_style: dict[str, str],
        group_hint: str,
        axis_role: Optional[str] = None,
    ) -> None:
        tf_str = elem.attrib.get("transform")
        cur_mat = mat @ _parse_transform(tf_str)
        style = _extract_style(elem, inherited_style)
        if style.get("display") == "none" or style.get("visibility") == "hidden":
            return

        cls = elem.attrib.get("class", "")
        aria = elem.attrib.get("aria-label", "")
        hint = f"{group_hint} {cls} {elem.attrib.get('id', '')} {aria}".strip()
        tag = _strip_ns(elem.tag)

        cls_tokens = [c.lower() for c in cls.split()]
        cur_axis = axis_role
        if any(c in ("xaxis", "x-axis") for c in cls_tokens) or ("x" in cls_tokens and "axis" in cls_tokens):
            cur_axis = "x"
        elif any(c in ("yaxis", "y-axis") for c in cls_tokens) or ("y" in cls_tokens and "axis" in cls_tokens):
            cur_axis = "y"
            if tf_str and re.search(r"translate\([^,]+,\s*[-+]?\d*\.5\b", tf_str):
                d3_flags["axis_y_half_px"] = True

        # Detect D3 <g class="tick"> coordinate + label directly
        if cur_axis in ("x", "y") and "tick" in cls_tokens:
            tick_txt_el = next((ch for ch in elem if _strip_ns(ch.tag) == "text"), None)
            if tick_txt_el is not None:
                t_str = "".join(tick_txt_el.itertext()).strip()
                if t_str:
                    origin_svg = _apply_matrix(cur_mat, [(0.0, 0.0)])[0]
                    if cur_axis == "x":
                        d3_x_ticks.append((origin_svg[0], t_str))
                    else:
                        d3_y_ticks.append((origin_svg[1], t_str))

        stroke = _normalize_color(style.get("stroke"))
        fill = _normalize_color(style.get("fill"))

        if tag == "text":
            txt = "".join(elem.itertext()).strip()
            if txt:
                x = _parse_float_attr(elem.attrib.get("x"), 0.0)
                y = _parse_float_attr(elem.attrib.get("y"), 0.0)
                px_pt = to_preview_px(_apply_matrix(cur_mat, [(x, y)])[0])
                est_w = max(8.0, len(txt) * 6.5)
                anchor = (elem.attrib.get("text-anchor") or style.get("text-anchor") or "start").lower()
                if anchor == "middle":
                    x0, x1 = px_pt[0] - est_w / 2.0, px_pt[0] + est_w / 2.0
                elif anchor == "end":
                    x0, x1 = px_pt[0] - est_w, px_pt[0]
                else:
                    x0, x1 = px_pt[0], px_pt[0] + est_w
                texts.append(
                    {
                        "text": txt,
                        "cx": px_pt[0],
                        "cy": px_pt[1],
                        "x0": x0,
                        "x1": x1,
                        "y0": px_pt[1] - 6.0,
                        "y1": px_pt[1] + 6.0,
                        "hint": hint,
                    }
                )
            return

        if tag == "path" and "d" in elem.attrib:
            d_str = elem.attrib["d"]
            if "domain" in cls_tokens:
                if ".5" in d_str:
                    d3_flags["domain_half_px"] = True
                return

            # Unpack straight gridline segments inside multi-subpath grid paths (e.g. Highcharts)
            sub_grids, pts = _inspect_svg_path(d_str)
            for g1, g2 in sub_grids:
                tg1, tg2 = to_preview_px(_apply_matrix(cur_mat, [g1])[0]), to_preview_px(_apply_matrix(cur_mat, [g2])[0])
                if abs(tg1[0] - tg2[0]) < 1.5 or abs(tg1[1] - tg2[1]) < 1.5:
                    grid_lines.append((tg1[0], tg1[1], tg2[0], tg2[1]))

            if len(pts) >= 2:
                svg_pts = _apply_matrix(cur_mat, pts)
                t_pts = [to_preview_px(p) for p in svg_pts]
                xs = [p[0] for p in t_pts]
                ys = [p[1] for p in t_pts]
                span_x = max(xs) - min(xs)
                span_y = max(ys) - min(ys)
                if len(t_pts) == 2 and (span_x < 1.5 or span_y < 1.5):
                    grid_lines.append((xs[0], ys[0], xs[1], ys[1]))
                    if stroke and not _is_neutral_gray_or_bg(stroke) and 6.0 <= span_x <= 60.0:
                        legend_swatches.append(
                            {"color": stroke, "cx": (xs[0] + xs[1]) / 2.0, "cy": (ys[0] + ys[1]) / 2.0, "x1": max(xs)}
                        )
                elif cur_axis is None and 2.0 <= span_x <= 24.0 and 2.0 <= span_y <= 24.0:
                    m_col = _effective_marker_color(fill, stroke)
                    if m_col:
                        pt = ((min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0)
                        if "legend" in hint.lower():
                            legend_swatches.append(
                                {"color": m_col, "cx": pt[0], "cy": pt[1], "x1": max(xs)}
                            )
                        else:
                            scatter_candidates.append({"color": m_col, "pt": pt, "hint": hint, "cls": cls})
                elif stroke and span_x > 15 and not _is_neutral_gray_or_bg(stroke):
                    if span_x <= 55 and span_y <= 6 and len(t_pts) <= 4:
                        legend_swatches.append(
                            {"color": stroke, "cx": (min(xs) + max(xs)) / 2.0, "cy": (min(ys) + max(ys)) / 2.0, "x1": max(xs)}
                        )
                    else:
                        line_candidates.append(
                            {"color": stroke, "points": t_pts, "svg_points": svg_pts, "hint": hint, "cls": cls, "span_x": span_x, "css_only": False}
                        )
                elif stroke and span_x > max(120.0, vb_w * scale_x * 0.25) and stroke == "#000000":
                    line_candidates.append(
                        {"color": stroke, "points": t_pts, "svg_points": svg_pts, "hint": hint, "cls": cls, "span_x": span_x, "css_only": False}
                    )
                elif (
                    stroke is None
                    and fill is None
                    and len(t_pts) >= 4
                    and span_x > max(80.0, vb_w * scale_x * 0.20)
                    and cur_axis is None
                ):
                    # CSS-styled path copied without external stylesheet (e.g. D3 path.chart-line)
                    pal_col = fallback_palette[len(line_candidates) % len(fallback_palette)]
                    line_candidates.append(
                        {"color": pal_col, "points": t_pts, "svg_points": svg_pts, "hint": hint, "cls": cls, "span_x": span_x, "css_only": True}
                    )

        elif tag in ("polyline", "polygon") and "points" in elem.attrib:
            raw_nums = [float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", elem.attrib["points"])]
            pts = [(raw_nums[i], raw_nums[i + 1]) for i in range(0, len(raw_nums) - 1, 2)]
            if len(pts) >= 2:
                t_pts = [to_preview_px(p) for p in _apply_matrix(cur_mat, pts)]
                xs_p = [p[0] for p in t_pts]
                ys_p = [p[1] for p in t_pts]
                span_x = max(xs_p) - min(xs_p)
                span_y = max(ys_p) - min(ys_p)
                if tag == "polygon" and cur_axis is None and 2.0 <= span_x <= 24.0 and 2.0 <= span_y <= 24.0:
                    m_col = _effective_marker_color(fill, stroke)
                    if m_col:
                        pt = ((min(xs_p) + max(xs_p)) / 2.0, (min(ys_p) + max(ys_p)) / 2.0)
                        scatter_candidates.append({"color": m_col, "pt": pt, "hint": hint, "cls": cls})
                elif stroke and span_x > 15 and not _is_neutral_gray_or_bg(stroke):
                    line_candidates.append(
                        {"color": stroke, "points": t_pts, "hint": hint, "span_x": span_x}
                    )

        elif tag == "line":
            x1 = _parse_float_attr(elem.attrib.get("x1"))
            y1 = _parse_float_attr(elem.attrib.get("y1"))
            x2 = _parse_float_attr(elem.attrib.get("x2"))
            y2 = _parse_float_attr(elem.attrib.get("y2"))
            p1, p2 = [to_preview_px(p) for p in _apply_matrix(cur_mat, [(x1, y1), (x2, y2)])]
            span_x = abs(p1[0] - p2[0])
            span_y = abs(p1[1] - p2[1])
            if span_x < 1.5 or span_y < 1.5:
                grid_lines.append((p1[0], p1[1], p2[0], p2[1]))
            if stroke and not _is_neutral_gray_or_bg(stroke) and 6.0 <= span_x <= 60.0 and span_y <= 6.0:
                legend_swatches.append(
                    {"color": stroke, "cx": (p1[0] + p2[0]) / 2.0, "cy": (p1[1] + p2[1]) / 2.0, "x1": max(p1[0], p2[0])}
                )

        elif tag == "rect":
            rx = _parse_float_attr(elem.attrib.get("x"))
            ry = _parse_float_attr(elem.attrib.get("y"))
            rw = _parse_float_attr(elem.attrib.get("width"))
            rh = _parse_float_attr(elem.attrib.get("height"))
            corners = _apply_matrix(cur_mat, [(rx, ry), (rx + rw, ry + rh)])
            p0, p1 = to_preview_px(corners[0]), to_preview_px(corners[1])
            bw = abs(p1[0] - p0[0])
            bh = abs(p1[1] - p0[1])
            total_w = vb_w * scale_x
            total_h = vb_h * scale_y
            if fill and not _is_neutral_gray_or_bg(fill) and 4.0 <= bw <= 28.0 and 4.0 <= bh <= 28.0:
                legend_swatches.append(
                    {"color": fill, "cx": (p0[0] + p1[0]) / 2.0, "cy": (p0[1] + p1[1]) / 2.0, "x1": max(p0[0], p1[0])}
                )
            # Exclude background rects (>75% of canvas) and tiny legend swatches (<8px)
            if (
                fill
                and not _is_neutral_gray_or_bg(fill)
                and 3 <= bw <= total_w * 0.18
                and 3 <= bh <= total_h * 0.85
            ):
                cx = (p0[0] + p1[0]) / 2.0
                top_y = min(p0[1], p1[1])
                bot_y = max(p0[1], p1[1])
                bar_candidates.append(
                    {"color": fill, "cx": cx, "top_y": top_y, "bot_y": bot_y, "hint": hint}
                )

        elif tag == "circle":
            cx = _parse_float_attr(elem.attrib.get("cx"))
            cy = _parse_float_attr(elem.attrib.get("cy"))
            r = _parse_float_attr(elem.attrib.get("r"), 2.0)
            c_col = _effective_marker_color(fill, stroke)
            if c_col and cur_axis is None:
                pt = to_preview_px(_apply_matrix(cur_mat, [(cx, cy)])[0])
                edge_pt = to_preview_px(_apply_matrix(cur_mat, [(cx + r, cy)])[0])
                r_px = math.hypot(edge_pt[0] - pt[0], edge_pt[1] - pt[1])
                if 1.0 <= r_px <= 25.0:
                    if "legend" in hint.lower():
                        legend_swatches.append(
                            {"color": c_col, "cx": pt[0], "cy": pt[1], "x1": pt[0] + r_px}
                        )
                    else:
                        scatter_candidates.append({"color": c_col, "pt": pt, "hint": hint, "cls": cls, "r": r_px})

        elif tag == "ellipse":
            cx = _parse_float_attr(elem.attrib.get("cx"))
            cy = _parse_float_attr(elem.attrib.get("cy"))
            rx = _parse_float_attr(elem.attrib.get("rx"), 2.0)
            ry = _parse_float_attr(elem.attrib.get("ry"), 2.0)
            c_col = _effective_marker_color(fill, stroke)
            if c_col and cur_axis is None:
                pt = to_preview_px(_apply_matrix(cur_mat, [(cx, cy)])[0])
                ex = to_preview_px(_apply_matrix(cur_mat, [(cx + rx, cy)])[0])
                ey = to_preview_px(_apply_matrix(cur_mat, [(cx, cy + ry)])[0])
                rx_px = math.hypot(ex[0] - pt[0], ex[1] - pt[1])
                ry_px = math.hypot(ey[0] - pt[0], ey[1] - pt[1])
                if 1.0 <= rx_px <= 25.0 and 1.0 <= ry_px <= 25.0:
                    if "legend" in hint.lower():
                        legend_swatches.append(
                            {"color": c_col, "cx": pt[0], "cy": pt[1], "x1": pt[0] + rx_px}
                        )
                    else:
                        scatter_candidates.append({"color": c_col, "pt": pt, "hint": hint, "cls": cls, "r": max(rx_px, ry_px)})

        for child in elem:
            walk(child, cur_mat, style, hint, cur_axis)

    walk(root, np.eye(3, dtype=float), {"stroke": "none", "fill": "#000000"}, "", None)

    # Assemble RawSeries (supporting lines, bars, scatter/dotplots, and combinations)
    raw_series: list[RawSeries] = []
    line_series: list[RawSeries] = []
    bar_series: list[RawSeries] = []
    scatter_series: list[RawSeries] = []

    if line_candidates:
        # Keep CSS-only distinct paths separated; group inline-colored fragments by color
        grouped: list[tuple[str, str, list[tuple[float, float]]]] = []
        by_color_idx: dict[str, int] = {}
        for item in line_candidates:
            if item.get("css_only"):
                cls_label = next(
                    (tok for tok in item.get("cls", "").split() if tok not in ("chart-line", "line", "series")),
                    "",
                )
                s_name = cls_label or f"Serie {len(grouped) + 1}"
                grouped.append((s_name, item["color"], list(item["points"])))
            else:
                c = item["color"]
                if c not in by_color_idx:
                    by_color_idx[c] = len(grouped)
                    grouped.append((f"Serie {len(grouped) + 1}", c, list(item["points"])))
                else:
                    grouped[by_color_idx[c]][2].extend(item["points"])

        for s_name, col, pts in grouped:
            if len(pts) < 2:
                continue
            pts_sorted = sorted(pts, key=lambda p: p[0])
            line_series.append(
                RawSeries(
                    name=s_name,
                    color_hex=col,
                    points=pts_sorted,
                )
            )

    if bar_candidates and len(bar_candidates) >= 2 and not line_series:
        by_color_bars: dict[str, list[dict]] = {}
        for b in bar_candidates:
            by_color_bars.setdefault(b["color"], []).append(b)
        for idx, (col, bars) in enumerate(by_color_bars.items()):
            bars_sorted = sorted(bars, key=lambda b: b["cx"])
            bar_series.append(
                RawSeries(
                    name=f"Serie {len(line_series) + idx + 1}",
                    color_hex=col,
                    points=[(b["cx"], b["top_y"]) for b in bars_sorted],
                    is_bar=True,
                )
            )

    if scatter_candidates:
        by_color_sc: dict[str, list[tuple[float, float]]] = {}
        for s in scatter_candidates:
            by_color_sc.setdefault(s["color"], []).append(s["pt"])
        for col, pts in by_color_sc.items():
            if len(pts) == 1:
                # Single dot of a color is typically a legend swatch
                legend_swatches.append(
                    {"color": col, "cx": pts[0][0], "cy": pts[0][1], "x1": pts[0][0] + 6.0}
                )
                continue
            # Skip markers that merely sit on top of an extracted line of the same color
            is_line_marker = False
            for ls in line_series:
                if _hex_distance(ls.color_hex, col) <= 35.0:
                    on_line = sum(1 for pt in pts if _point_to_polyline_dist(pt, ls.points) <= 4.5)
                    if on_line >= max(2, int(0.7 * len(pts))):
                        is_line_marker = True
                        break
            if is_line_marker:
                continue
            series_idx = len(line_series) + len(bar_series) + len(scatter_series) + 1
            scatter_series.append(
                RawSeries(
                    name=f"Serie {series_idx}",
                    color_hex=col,
                    points=sorted(pts, key=lambda p: p[0]),
                    is_scatter=True,
                )
            )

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
        warnings.append("Keine eindeutigen Datenpfade im SVG erkannt – nutze Bild-Fallback oder manuelle Kalibrierung.")

    bounds = _infer_bounds_from_svg(raw_series, grid_lines, bar_candidates, png_w or int(vb_w), png_h or int(vb_h), chart_type)
    match_legend_names(raw_series, legend_swatches, texts)
    h_grid_ys = [
        (g[1] + g[3]) / 2.0
        for g in grid_lines
        if abs(g[1] - g[3]) < 1.5 and abs(g[2] - g[0]) > (png_w or vb_w) * 0.30
    ]

    # Convert D3 <g class="tick"> coordinates to preview px and remove crisp 0.5-px D3 offset if present
    explicit_x_ticks: Optional[list[tuple[float, str]]] = None
    explicit_y_ticks: Optional[list[tuple[float, str]]] = None
    svg_data_xs = [p[0] for item in line_candidates for p in item.get("svg_points", [])]
    data_x_min_svg = min(svg_data_xs) if svg_data_xs else None

    has_half_x = False
    if len(d3_x_ticks) >= 2:
        xs_raw = sorted(t[0] for t in d3_x_ticks)
        has_half_x = any(abs((xv % 1.0) - 0.5) < 0.02 for xv in xs_raw) or (
            data_x_min_svg is not None and abs((xs_raw[0] - data_x_min_svg) - 0.5) < 0.05
        )
        off_x = 0.5 if has_half_x else 0.0
        explicit_x_ticks = [(to_preview_px((xv - off_x, 0.0))[0], lbl) for xv, lbl in d3_x_ticks]

    if len(d3_y_ticks) >= 2:
        ys_raw = [t[0] for t in d3_y_ticks]
        has_half_y = (
            d3_flags["domain_half_px"]
            or d3_flags["axis_y_half_px"]
            or any(abs((yv % 1.0) - 0.5) < 0.02 for yv in ys_raw)
            or (has_half_x and not any(abs(yv % 1.0) < 1e-4 for yv in ys_raw))
        )
        off_y = 0.5 if has_half_y else 0.0
        explicit_y_ticks = [(to_preview_px((0.0, yv - off_y))[1], lbl) for yv, lbl in d3_y_ticks]

    cal, ocr_ticks = infer_axis_calibration(
        bounds=bounds,
        text_items=texts,
        grid_y_positions=h_grid_ys,
        chart_type=chart_type,
        explicit_x_ticks=explicit_x_ticks,
        explicit_y_ticks=explicit_y_ticks,
    )

    return ChartCandidate(
        candidate_id=candidate_id,
        label=label,
        source_type=source_type,  # type: ignore[arg-type]
        chart_type=chart_type,  # type: ignore[arg-type]
        preview_png=png_bytes,
        width=png_w or int(vb_w),
        height=png_h or int(vb_h),
        suggested_bounds=bounds,
        suggested_calibration=cal,
        raw_series=raw_series,
        ocr_ticks=ocr_ticks,
        warnings=warnings,
    )


def _fast_parse_polyline_path(
    d: str,
) -> tuple[list[tuple[tuple[float, float], tuple[float, float]]], list[tuple[float, float]]]:
    """Fast parser for SVG paths containing only M/L/H/V/Z commands."""
    tokens = re.findall(r"[MmLlHhVvZz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", d)
    pts: list[tuple[float, float]] = []
    straight_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    cur_x, cur_y = 0.0, 0.0
    start_x, start_y = 0.0, 0.0
    cmd = "M"
    i = 0
    n = len(tokens)

    while i < n:
        tok = tokens[i]
        if tok in "MmLlHhVvZz":
            cmd = tok
            i += 1
            if cmd in ("Z", "z"):
                pts.append((start_x, start_y))
                cur_x, cur_y = start_x, start_y
            continue

        if cmd in ("M", "m"):
            if i + 1 >= n:
                break
            x, y = float(tokens[i]), float(tokens[i + 1])
            i += 2
            if cmd == "m":
                cur_x += x
                cur_y += y
            else:
                cur_x, cur_y = x, y
            start_x, start_y = cur_x, cur_y
            pts.append((cur_x, cur_y))
            cmd = "l" if cmd == "m" else "L"
        elif cmd in ("L", "l"):
            if i + 1 >= n:
                break
            prev = (cur_x, cur_y)
            x, y = float(tokens[i]), float(tokens[i + 1])
            i += 2
            if cmd == "l":
                cur_x += x
                cur_y += y
            else:
                cur_x, cur_y = x, y
            nxt = (cur_x, cur_y)
            pts.append(nxt)
            if (abs(prev[0] - nxt[0]) < 1.0 and abs(prev[1] - nxt[1]) > 40.0) or (
                abs(prev[1] - nxt[1]) < 1.0 and abs(prev[0] - nxt[0]) > 40.0
            ):
                straight_segs.append((prev, nxt))
        elif cmd in ("H", "h"):
            prev = (cur_x, cur_y)
            x = float(tokens[i])
            i += 1
            cur_x = cur_x + x if cmd == "h" else x
            nxt = (cur_x, cur_y)
            pts.append(nxt)
            if abs(prev[0] - nxt[0]) > 40.0:
                straight_segs.append((prev, nxt))
        elif cmd in ("V", "v"):
            prev = (cur_x, cur_y)
            y = float(tokens[i])
            i += 1
            cur_y = cur_y + y if cmd == "v" else y
            nxt = (cur_x, cur_y)
            pts.append(nxt)
            if abs(prev[1] - nxt[1]) > 40.0:
                straight_segs.append((prev, nxt))
        else:
            i += 1
    return straight_segs, pts


def _inspect_svg_path(d: str, samples_per_curve: int = 8) -> tuple[list[tuple[tuple[float, float], tuple[float, float]]], list[tuple[float, float]]]:
    """Extract straight grid segments and sampled curve points from an SVG path."""
    if not re.search(r"[CcQqSsTtAa]", d):
        return _fast_parse_polyline_path(d)
    try:
        path = parse_path(d)
    except Exception:
        return [], []
    straight_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    pts: list[tuple[float, float]] = []
    for seg in path:
        if isinstance(seg, Line):
            p1 = (float(seg.start.real), float(seg.start.imag))
            p2 = (float(seg.end.real), float(seg.end.imag))
            if abs(p1[0] - p2[0]) < 1.0 or abs(p1[1] - p2[1]) < 1.0:
                straight_segs.append((p1, p2))
            pts.append(p1)
            pts.append(p2)
        elif isinstance(seg, (CubicBezier, QuadraticBezier)):
            for t in np.linspace(0.0, 1.0, samples_per_curve):
                p = seg.point(float(t))
                pts.append((float(p.real), float(p.imag)))
        else:
            for t in np.linspace(0.0, 1.0, samples_per_curve):
                p = seg.point(float(t))
                pts.append((float(p.real), float(p.imag)))
    return straight_segs, pts


def _infer_bounds_from_svg(
    raw_series: list[RawSeries],
    grid_lines: list[tuple[float, float, float, float]],
    bar_candidates: list[dict],
    img_w: int,
    img_h: int,
    chart_type: str = "line",
) -> PlotBounds:
    all_pts = [p for s in raw_series for p in s.points]
    h_lines = [g for g in grid_lines if abs(g[1] - g[3]) < 1.5 and abs(g[2] - g[0]) > img_w * 0.30]
    v_lines = [g for g in grid_lines if abs(g[0] - g[2]) < 1.5 and abs(g[3] - g[1]) > img_h * 0.25]

    if h_lines:
        grid_x_min = min(min(g[0], g[2]) for g in h_lines)
        grid_x_max = max(max(g[0], g[2]) for g in h_lines)
        y_min = min(g[1] for g in h_lines)
        y_max = max(g[1] for g in h_lines)
        if chart_type == "line" and all_pts:
            dx_min = min(p[0] for p in all_pts)
            dx_max = max(p[0] for p in all_pts)
            if (dx_max - dx_min) > 0.7 * max(1.0, grid_x_max - grid_x_min):
                x_min, x_max = dx_min, dx_max
            else:
                x_min, x_max = grid_x_min, grid_x_max
        else:
            x_min, x_max = grid_x_min, grid_x_max
    elif all_pts:
        x_min = min(p[0] for p in all_pts)
        x_max = max(p[0] for p in all_pts)
        y_min = min(p[1] for p in all_pts)
        y_max = max(p[1] for p in all_pts)
    else:
        x_min, x_max = img_w * 0.1, img_w * 0.92
        y_min, y_max = img_h * 0.1, img_h * 0.85

    if v_lines and not h_lines:
        x_min = min(g[0] for g in v_lines)
        x_max = max(g[0] for g in v_lines)
    if bar_candidates:
        y_max = max(y_max, max(b["bot_y"] for b in bar_candidates))
    if y_max - y_min < 10.0 and all_pts:
        y_min = min(p[1] for p in all_pts)
        y_max = max(p[1] for p in all_pts)

    return PlotBounds(x_min_px=x_min, x_max_px=x_max, y_min_px=y_min, y_max_px=y_max)
