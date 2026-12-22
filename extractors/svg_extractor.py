"""SVG chart geometry, axis-tick, legend, and series extractor."""

from __future__ import annotations

import colorsys
import html.entities
import math
import re
from typing import Any, Optional
from xml.etree import ElementTree as ET

import pymupdf as fitz  # PyMuPDF renders SVG to PNG natively
import numpy as np
from lxml import etree as lxml_etree
from svgpathtools import CubicBezier, Line, QuadraticBezier, parse_path

from core.calibration import (
    _hex_distance,
    infer_axis_calibration,
    match_legend_names,
)
from core.models import ChartCandidate, PlotBounds, RawSeries

SVG_NS = "{http://www.w3.org/2000/svg}"

# Classic Highcharts v5-v10 and v11+ default series palettes for Styled Mode fallback
HIGHCHARTS_DEFAULT_PALETTE = [
    "#7cb5ec",
    "#434348",
    "#90ed7d",
    "#f7a35c",
    "#8085e9",
    "#f15c80",
    "#e4d354",
    "#2b908f",
    "#f45b5b",
    "#91e8e1",
]

HIGHCHARTS_SKIP_CLASSES = {
    "highcharts-tracker",
    "highcharts-tracker-line",
    "highcharts-halo",
    "highcharts-tooltip",
    "highcharts-crosshair",
    "highcharts-navigator",
    "highcharts-navigator-series",
    "highcharts-navigator-xaxis",
    "highcharts-navigator-yaxis",
    "highcharts-navigator-mask-inside",
    "highcharts-navigator-mask-outside",
    "highcharts-navigator-handle",
    "highcharts-range-selector-group",
    "highcharts-range-selector-buttons",
    "highcharts-input-group",
    "highcharts-scrollbar",
    "highcharts-exporting-group",
    "highcharts-contextbutton",
    "highcharts-button",
    "highcharts-credits",
    "highcharts-a11y-proxy-container",
    "highcharts-no-data",
    "highcharts-legend-item-hidden",
}

NON_RENDERED_TAGS = {
    "defs",
    "clippath",
    "mask",
    "pattern",
    "lineargradient",
    "radialgradient",
    "symbol",
    "marker",
    "title",
    "desc",
    "metadata",
    "script",
    "style",
}


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1].lower() if "}" in tag else tag.lower()


def _parse_float_attr(val: Optional[str], default: float = 0.0) -> float:
    if not val:
        return default
    s = str(val).strip()
    if s.endswith("%"):
        return default
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
    return float(m.group(0)) if m else default


def _parse_opacity(val: Optional[str], default: float = 1.0) -> float:
    if val is None or val == "":
        return default
    try:
        return max(0.0, min(1.0, float(str(val).strip())))
    except ValueError:
        return default


def _parse_svg_css_rules(root: ET.Element) -> dict[str, dict[str, str]]:
    """Extract simple .class { prop: val; } rules from inline <style> tags."""
    rules: dict[str, dict[str, str]] = {}
    for elem in root.iter():
        if _strip_ns(elem.tag) != "style":
            continue
        css_text = "".join(elem.itertext())
        if not css_text:
            continue
        css_text = re.sub(r"/\*.*?\*/", "", css_text, flags=re.DOTALL)
        for sel_block, decl_block in re.findall(r"([^{}]+)\{([^{}]+)\}", css_text):
            props: dict[str, str] = {}
            for decl in decl_block.split(";"):
                if ":" in decl:
                    k, v = decl.split(":", 1)
                    props[k.strip().lower()] = v.strip()
            if not props:
                continue
            for sel in sel_block.split(","):
                for cls_m in re.findall(r"\.([a-zA-Z0-9_-]+)", sel):
                    rules.setdefault(cls_m.lower(), {}).update(props)
    return rules


def _extract_text_content(elem: ET.Element) -> str:
    """Extract SVG <text> content while preserving spaces between positioned <tspan> lines."""
    parts: list[str] = []
    if elem.text:
        parts.append(elem.text)
    has_children = False
    for child in elem:
        has_children = True
        child_txt = "".join(child.itertext())
        if child_txt:
            needs_sep = (
                bool(parts)
                and not parts[-1].endswith((" ", "\n", "\t", "\xa0"))
                and not child_txt.startswith((" ", "\n", "\t", "\xa0", ",", ".", "%"))
                and any(k in child.attrib for k in ("x", "y", "dy"))
            )
            if needs_sep:
                parts.append(" ")
            parts.append(child_txt)
        if child.tail:
            parts.append(child.tail)
    raw = "".join(parts) if has_children else "".join(elem.itertext())
    return re.sub(r"\s+", " ", raw.replace("\xa0", " ").replace("\u200b", "")).strip()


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


def _extract_style(
    elem: ET.Element,
    inherited: dict[str, str],
    css_rules: Optional[dict[str, dict[str, str]]] = None,
) -> dict[str, str]:
    style = dict(inherited)
    if css_rules and "class" in elem.attrib:
        for cls_tok in elem.attrib["class"].split():
            rule = css_rules.get(cls_tok.lower())
            if rule:
                style.update(rule)
    for k in (
        "stroke",
        "fill",
        "stroke-width",
        "opacity",
        "stroke-opacity",
        "fill-opacity",
        "display",
        "visibility",
        "text-anchor",
    ):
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
    if c.startswith("rgba(") or (c.startswith("rgb(") and "/" in c):
        nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", c)]
        if len(nums) >= 4 and nums[3] <= 0.05:
            return None
        if len(nums) >= 3:
            rgb = [max(0, min(255, int(round(n)))) for n in nums[:3]]
            return "#{:02x}{:02x}{:02x}".format(*rgb)
    if c.startswith("rgb("):
        nums = [int(float(x)) for x in re.findall(r"\d+(?:\.\d+)?", c)[:3]]
        if len(nums) == 3:
            return "#{:02x}{:02x}{:02x}".format(*[max(0, min(255, n)) for n in nums])
    if c.startswith(("hsl(", "hsla(")):
        nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", c)]
        if len(nums) >= 4 and nums[3] <= 0.05:
            return None
        if len(nums) >= 3:
            h = (nums[0] % 360.0) / 360.0
            s = max(0.0, min(1.0, nums[1] / 100.0))
            l = max(0.0, min(1.0, nums[2] / 100.0))
            r, g, b = colorsys.hls_to_rgb(h, l, s)
            return "#{:02x}{:02x}{:02x}".format(int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))
    if c.startswith("#"):
        if len(c) == 4:
            return f"#{c[1]*2}{c[2]*2}{c[3]*2}"
        if len(c) == 7:
            return c
        if len(c) == 9:
            alpha = int(c[7:9], 16)
            return None if alpha <= 12 else c[:7]
    named = {
        "black": "#000000",
        "white": "#ffffff",
        "red": "#ff0000",
        "blue": "#0000ff",
        "green": "#008000",
        "gray": "#808080",
        "grey": "#808080",
        "darkgray": "#a9a9a9",
        "darkgrey": "#a9a9a9",
        "lightgray": "#d3d3d3",
        "lightgrey": "#d3d3d3",
        "silver": "#c0c0c0",
        "orange": "#ffa500",
        "purple": "#800080",
        "navy": "#000080",
        "teal": "#008080",
        "yellow": "#ffff00",
        "cyan": "#00ffff",
        "magenta": "#ff00ff",
        "brown": "#a52a2a",
        "pink": "#ffc0cb",
        "gold": "#ffd700",
        "steelblue": "#4682b4",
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
        # Normalize HTML5-lowercased viewbox attribute so PyMuPDF reads the SVG aspect ratio accurately
        norm_svg = re.sub(r"\bviewbox\s*=", "viewBox=", svg_markup, count=1, flags=re.IGNORECASE)
        doc = fitz.open(stream=norm_svg.encode("utf-8"), filetype="svg")
        if len(doc) == 0:
            return None, 0, 0
        page = doc[0]
        scale = max(1.0, min(3.0, target_width / max(1.0, page.rect.width)))
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        return pix.tobytes("png"), pix.width, pix.height
    except Exception:
        return None, 0, 0


_XML_SAFE_ENTITIES = {"amp", "lt", "gt", "quot", "apos"}


def _replace_html_entities(markup: str) -> str:
    """Convert named HTML entities (e.g. &nbsp;) and escape bare ampersands for XML parsers."""
    def _sub(m: re.Match[str]) -> str:
        name = m.group(1)
        if name in _XML_SAFE_ENTITIES:
            return m.group(0)
        cp = html.entities.name2codepoint.get(name)
        return f"&#{cp};" if cp is not None else m.group(0)

    out = re.sub(r"&([A-Za-z][A-Za-z0-9]+);", _sub, markup)
    # Escape stray unescaped '&' (e.g. 'S&P 500') that is not part of a valid entity reference
    out = re.sub(r"&(?!(?:[A-Za-z][A-Za-z0-9]+|#\d+|#x[0-9A-Fa-f]+);)", "&amp;", out)
    return out


def _lxml_node_to_et(node: Any) -> ET.Element:
    tag = node.tag if isinstance(node.tag, str) else "g"
    el = ET.Element(tag, {str(k): str(v) for k, v in node.attrib.items()})
    el.text = node.text
    el.tail = node.tail
    for ch in node:
        if not isinstance(ch.tag, str):
            if ch.tail:
                if len(el):
                    el[-1].tail = (el[-1].tail or "") + ch.tail
                else:
                    el.text = (el.text or "") + ch.tail
            continue
        el.append(_lxml_node_to_et(ch))
    return el


def _parse_svg_root(svg_markup: str) -> ET.Element:
    """Parse SVG markup, tolerating HTML entities and unbound namespace prefixes (e.g. xlink:href)."""
    try:
        return ET.fromstring(svg_markup)
    except ET.ParseError:
        cleaned = _replace_html_entities(svg_markup)
        parser = lxml_etree.XMLParser(recover=True)
        lroot = lxml_etree.fromstring(cleaned.encode("utf-8"), parser=parser)
        if lroot is None:
            raise ET.ParseError("Leeres SVG-Dokument")
        svg_node = next(
            (n for n in lroot.iter() if isinstance(n.tag, str) and n.tag.split("}")[-1].lower() == "svg"),
            lroot,
        )
        return _lxml_node_to_et(svg_node)


def _is_highcharts_svg(root: ET.Element) -> bool:
    """Return True if the SVG root looks like a Highcharts chart block."""
    root_cls = (root.attrib.get("class") or "").lower()
    if "highcharts-root" in root_cls:
        return True
    for elem in root.iter():
        tag = _strip_ns(elem.tag)
        if tag == "desc" and "highcharts" in ("".join(elem.itertext())).lower():
            return True
        cls = (elem.attrib.get("class") or "").lower()
        if "highcharts-series" in cls or "highcharts-axis-labels" in cls or "highcharts-plot-background" in cls:
            return True
    return False


def _is_style_hidden(style: dict[str, str]) -> bool:
    if style.get("display", "").lower() == "none":
        return True
    if style.get("visibility", "").lower() in ("hidden", "collapse"):
        return True
    if _parse_opacity(style.get("opacity"), 1.0) <= 0.05:
        return True
    return False


def _resolve_stroke_fill(style: dict[str, str]) -> tuple[Optional[str], Optional[str]]:
    if _parse_opacity(style.get("opacity"), 1.0) <= 0.05:
        return None, None
    stroke = _normalize_color(style.get("stroke"))
    fill = _normalize_color(style.get("fill"))
    if _parse_opacity(style.get("stroke-opacity"), 1.0) <= 0.05:
        stroke = None
    if _parse_opacity(style.get("fill-opacity"), 1.0) <= 0.05:
        fill = None
    return stroke, fill


def parse_svg_to_candidate(
    svg_markup: str,
    candidate_id: str = "svg_1",
    label: str = "SVG Grafik",
    source_type: str = "svg",
) -> ChartCandidate:
    """Parse an SVG string into a ChartCandidate with raw series, bounds, and suggested calibration."""
    warnings: list[str] = []
    try:
        root = _parse_svg_root(svg_markup)
    except ET.ParseError as exc:
        return ChartCandidate(
            candidate_id=candidate_id,
            label=label,
            source_type=source_type,  # type: ignore[arg-type]
            chart_type="line",
            warnings=[f"SVG konnte nicht geparst werden: {exc}"],
        )

    vb = root.attrib.get("viewBox") or root.attrib.get("viewbox")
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
    css_rules = _parse_svg_css_rules(root)

    def to_preview_px(pt: tuple[float, float]) -> tuple[float, float]:
        return ((pt[0] - vb_x) * scale_x, (pt[1] - vb_y) * scale_y)

    if _is_highcharts_svg(root):
        return _extract_highcharts_svg(
            root=root,
            css_rules=css_rules,
            to_preview_px=to_preview_px,
            png_bytes=png_bytes,
            png_w=png_w or int(vb_w),
            png_h=png_h or int(vb_h),
            candidate_id=candidate_id,
            label=label,
            source_type=source_type,
        )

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
        tag = _strip_ns(elem.tag)
        if tag in NON_RENDERED_TAGS:
            return
        tf_str = elem.attrib.get("transform")
        cur_mat = mat @ _parse_transform(tf_str)
        style = _extract_style(elem, inherited_style, css_rules)
        if _is_style_hidden(style):
            return

        cls = elem.attrib.get("class", "")
        aria = elem.attrib.get("aria-label", "")
        hint = f"{group_hint} {cls} {elem.attrib.get('id', '')} {aria}".strip()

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
                t_str = _extract_text_content(tick_txt_el)
                if t_str:
                    origin_svg = _apply_matrix(cur_mat, [(0.0, 0.0)])[0]
                    if cur_axis == "x":
                        d3_x_ticks.append((origin_svg[0], t_str))
                    else:
                        d3_y_ticks.append((origin_svg[1], t_str))

        stroke, fill = _resolve_stroke_fill(style)

        if tag == "text":
            txt = _extract_text_content(elem)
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

            # Unpack straight gridline segments inside multi-subpath grid paths
            sub_grids, pts = _inspect_svg_path(d_str)
            for g1, g2 in sub_grids:
                tg1, tg2 = to_preview_px(_apply_matrix(cur_mat, [g1])[0]), to_preview_px(_apply_matrix(cur_mat, [g2])[0])
                if abs(tg1[0] - tg2[0]) < 1.5 or abs(tg1[1] - tg2[1]) < 1.5:
                    grid_lines.append((tg1[0], tg1[1], tg2[0], tg2[1]))

            if len(pts) >= 2 and not sub_grids:
                svg_pts = _apply_matrix(cur_mat, pts)
                t_pts = [to_preview_px(p) for p in svg_pts]
                xs = [p[0] for p in t_pts]
                ys = [p[1] for p in t_pts]
                span_x = max(xs) - min(xs)
                span_y = max(ys) - min(ys)
                if len(t_pts) == 2 and (span_x < 1.5 or span_y < 1.5):
                    grid_lines.append((xs[0], ys[0], xs[1], ys[1]))
                    if stroke and not _is_neutral_gray_or_bg(stroke) and 6.0 <= span_x <= 60.0 * max(1.0, scale_x):
                        legend_swatches.append(
                            {"color": stroke, "cx": (xs[0] + xs[1]) / 2.0, "cy": (ys[0] + ys[1]) / 2.0, "x1": max(xs)}
                        )
                elif cur_axis is None and 2.0 <= span_x <= 24.0 * max(1.0, scale_x) and 2.0 <= span_y <= 24.0 * max(1.0, scale_y):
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
                    if span_x <= 55 * max(1.0, scale_x) and span_y <= 6 * max(1.0, scale_y) and len(t_pts) <= 4:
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
                if tag == "polygon" and cur_axis is None and 2.0 <= span_x <= 24.0 * max(1.0, scale_x) and 2.0 <= span_y <= 24.0 * max(1.0, scale_y):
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
            if stroke and not _is_neutral_gray_or_bg(stroke) and 6.0 <= span_x <= 60.0 * max(1.0, scale_x) and span_y <= 6.0 * max(1.0, scale_y):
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
            svg_bw = abs(corners[1][0] - corners[0][0])
            svg_bh = abs(corners[1][1] - corners[0][1])
            total_w = vb_w * scale_x
            total_h = vb_h * scale_y
            is_legend_swatch = (
                fill
                and not _is_neutral_gray_or_bg(fill)
                and (
                    ("legend" in hint.lower() and svg_bw <= 30.0 and svg_bh <= 30.0)
                    or (4.0 <= svg_bw <= 24.0 and 4.0 <= svg_bh <= 24.0)
                )
            )
            if is_legend_swatch:
                legend_swatches.append(
                    {"color": fill, "cx": (p0[0] + p1[0]) / 2.0, "cy": (p0[1] + p1[1]) / 2.0, "x1": max(p0[0], p1[0])}
                )
            elif (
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
        y_edges = [round(b["top_y"], 1) for b in bar_candidates] + [round(b["bot_y"], 1) for b in bar_candidates]
        baseline_y = max(set(y_edges), key=y_edges.count)
        by_color_bars: dict[str, list[dict]] = {}
        for b in bar_candidates:
            by_color_bars.setdefault(b["color"], []).append(b)
        for idx, (col, bars) in enumerate(by_color_bars.items()):
            bars_sorted = sorted(bars, key=lambda b: b["cx"])
            bar_pts = [
                (
                    b["cx"],
                    b["top_y"] if abs(b["top_y"] - baseline_y) >= abs(b["bot_y"] - baseline_y) else b["bot_y"],
                )
                for b in bars_sorted
            ]
            bar_series.append(
                RawSeries(
                    name=f"Serie {len(line_series) + idx + 1}",
                    color_hex=col,
                    points=bar_pts,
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


def _is_hc_skip_class(cls_tokens: list[str]) -> bool:
    for tok in cls_tokens:
        if tok in HIGHCHARTS_SKIP_CLASSES:
            return True
        if tok.startswith(("highcharts-plot-band", "highcharts-plot-line", "highcharts-navigator")):
            return True
    return False


def _extract_highcharts_path_points(d_str: str, is_spline: bool = False) -> list[tuple[float, float]]:
    """Extract Highcharts path coordinates, preserving exact Bezier knot endpoints for splines."""
    if not re.search(r"[CcQqSsTtAa]", d_str):
        _, pts = _fast_parse_polyline_path(d_str)
        return pts
    if is_spline:
        try:
            path = parse_path(d_str)
            pts: list[tuple[float, float]] = []
            for sub in path.continuous_subpaths():
                if len(sub) == 0:
                    continue
                pts.append((float(sub[0].start.real), float(sub[0].start.imag)))
                for seg in sub:
                    pts.append((float(seg.end.real), float(seg.end.imag)))
            if len(pts) >= 2:
                return pts
        except Exception:
            pass
    _, pts = _inspect_svg_path(d_str)
    return pts


def _strip_area_baseline(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Remove the closing baseline return segment from a Highcharts .highcharts-area path."""
    if len(pts) < 4:
        return pts
    cleaned = list(pts)
    if math.hypot(cleaned[-1][0] - cleaned[0][0], cleaned[-1][1] - cleaned[0][1]) < 1.5:
        cleaned.pop()
    if (
        len(cleaned) >= 4
        and abs(cleaned[-1][1] - cleaned[-2][1]) < 2.5
        and abs(cleaned[-1][0] - cleaned[0][0]) < 2.5
        and abs(cleaned[-2][0] - cleaned[-3][0]) < 2.5
    ):
        return cleaned[:-2]
    return cleaned


def _clean_hc_aria_name(aria: str) -> str:
    if not aria:
        return ""
    cleaned = re.sub(
        r",\s*(?:line|spline|area|areaspline|bar|column|scatter|series)\s+\d+.*$",
        "",
        aria.strip(),
        flags=re.IGNORECASE,
    )
    return cleaned.strip(" .,")


def _extract_highcharts_svg(
    root: ET.Element,
    css_rules: dict[str, dict[str, str]],
    to_preview_px: Any,
    png_bytes: Optional[bytes],
    png_w: int,
    png_h: int,
    candidate_id: str,
    label: str,
    source_type: str,
) -> ChartCandidate:
    """Extract series, legend, bounds, and axis ticks from a Highcharts SVG block."""
    warnings: list[str] = []

    # 1) Pre-collect <clipPath> rectangles for fallback plot-bounds resolution
    clip_rects: dict[str, tuple[float, float, float, float]] = {}
    for elem in root.iter():
        if _strip_ns(elem.tag) == "clippath" and "id" in elem.attrib:
            rect_el = next((ch for ch in elem if _strip_ns(ch.tag) == "rect"), None)
            if rect_el is not None:
                rx = _parse_float_attr(rect_el.attrib.get("x"))
                ry = _parse_float_attr(rect_el.attrib.get("y"))
                rw = _parse_float_attr(rect_el.attrib.get("width"))
                rh = _parse_float_attr(rect_el.attrib.get("height"))
                if rw > 20.0 and rh > 20.0:
                    clip_rects[elem.attrib["id"]] = (rx, ry, rw, rh)

    title_texts: list[str] = []
    plot_rects: list[PlotBounds] = []
    plot_rects_svg: list[PlotBounds] = []
    clip_plot_rects: list[PlotBounds] = []
    grid_lines: list[tuple[float, float, float, float]] = []
    svg_h_grid_ys: list[float] = []
    svg_y_tick_ys: list[float] = []
    x_axis_labels: list[tuple[float, float, str]] = []
    y_axis_label_groups: list[list[tuple[float, float, str]]] = []
    legend_items: list[dict[str, Any]] = []
    series_map: dict[str, dict[str, Any]] = {}
    seq_counter = 0

    def _get_series_entry(s_key: str, s_idx: Optional[int], c_idx: Optional[int], kind: str, aria_name: str, y_axis: str) -> dict[str, Any]:
        if s_key not in series_map:
            series_map[s_key] = {
                "key": s_key,
                "idx": s_idx,
                "color_idx": c_idx,
                "kind": kind,
                "color": None,
                "aria_name": aria_name,
                "y_axis": y_axis,
                "graph_pts": [],
                "area_pts": [],
                "bar_rects": [],
                "marker_pts": [],
            }
        else:
            ent = series_map[s_key]
            if ent["kind"] == "line" and kind != "line":
                ent["kind"] = kind
            if not ent["aria_name"] and aria_name:
                ent["aria_name"] = aria_name
            if ent["color_idx"] is None and c_idx is not None:
                ent["color_idx"] = c_idx
            if y_axis == "secondary":
                ent["y_axis"] = "secondary"
        return series_map[s_key]

    def _detect_series_kind(cls_tokens: list[str]) -> str:
        if "highcharts-bar-series" in cls_tokens:
            return "bar"
        if "highcharts-column-series" in cls_tokens:
            return "column"
        if "highcharts-scatter-series" in cls_tokens:
            return "scatter"
        if "highcharts-areaspline-series" in cls_tokens:
            return "areaspline"
        if "highcharts-area-series" in cls_tokens:
            return "area"
        if "highcharts-spline-series" in cls_tokens:
            return "spline"
        return "line"

    def _walk_hc(
        elem: ET.Element,
        mat: np.ndarray,
        inherited_style: dict[str, str],
        role: Optional[str] = None,
        cur_series_key: Optional[str] = None,
        cur_y_group: Optional[list[tuple[float, float, str]]] = None,
        cur_legend: Optional[dict[str, Any]] = None,
    ) -> None:
        nonlocal seq_counter
        tag = _strip_ns(elem.tag)
        if tag in NON_RENDERED_TAGS:
            return

        tf_str = elem.attrib.get("transform")
        cur_mat = mat @ _parse_transform(tf_str)
        style = _extract_style(elem, inherited_style, css_rules)
        if _is_style_hidden(style):
            return

        cls = elem.attrib.get("class", "")
        cls_tokens = [c.lower() for c in cls.split()]
        if _is_hc_skip_class(cls_tokens):
            return

        # Skip data labels inside plots so they are never confused with axis ticks
        if "highcharts-data-labels" in cls_tokens:
            return

        aria = elem.attrib.get("aria-label", "")
        stroke, fill = _resolve_stroke_fill(style)

        # Title / subtitle
        if tag == "text" and any(c in ("highcharts-title", "highcharts-subtitle") for c in cls_tokens):
            txt = _extract_text_content(elem)
            if txt:
                title_texts.append(txt)
            return

        # Exact plot box
        if tag == "rect" and any(c in ("highcharts-plot-background", "highcharts-plot-border") for c in cls_tokens):
            rx = _parse_float_attr(elem.attrib.get("x"))
            ry = _parse_float_attr(elem.attrib.get("y"))
            rw = _parse_float_attr(elem.attrib.get("width"))
            rh = _parse_float_attr(elem.attrib.get("height"))
            if rw > 20.0 and rh > 20.0:
                s0, s1 = _apply_matrix(cur_mat, [(rx, ry), (rx + rw, ry + rh)])
                plot_rects_svg.append(
                    PlotBounds(
                        x_min_px=min(s0[0], s1[0]),
                        x_max_px=max(s0[0], s1[0]),
                        y_min_px=min(s0[1], s1[1]),
                        y_max_px=max(s0[1], s1[1]),
                    )
                )
                c0, c1 = to_preview_px(s0), to_preview_px(s1)
                plot_rects.append(
                    PlotBounds(
                        x_min_px=min(c0[0], c1[0]),
                        x_max_px=max(c0[0], c1[0]),
                        y_min_px=min(c0[1], c1[1]),
                        y_max_px=max(c0[1], c1[1]),
                    )
                )
            return

        # Axis label groups
        if "highcharts-xaxis-labels" in cls_tokens:
            role = "xaxis_labels"
        elif "highcharts-yaxis-labels" in cls_tokens:
            role = "yaxis_labels"
            cur_y_group = []
            y_axis_label_groups.append(cur_y_group)
        elif "highcharts-yaxis-grid" in cls_tokens or "highcharts-xaxis-grid" in cls_tokens or "highcharts-grid" in cls_tokens:
            role = "grid"
        elif "highcharts-yaxis" in cls_tokens:
            role = "yaxis"
        elif "highcharts-xaxis" in cls_tokens:
            role = "xaxis"

        # Legend items
        if "highcharts-legend-item" in cls_tokens:
            s_idx = None
            c_idx = None
            for tok in cls_tokens:
                sm = re.match(r"highcharts-series-(\d+)$", tok)
                if sm:
                    s_idx = int(sm.group(1))
                cm = re.match(r"highcharts-color-(\d+)$", tok)
                if cm:
                    c_idx = int(cm.group(1))
            cur_legend = {"series_idx": s_idx, "color_idx": c_idx, "color": None, "name": ""}
            legend_items.append(cur_legend)
            role = "legend_item"

        # Series or marker group
        if "highcharts-series" in cls_tokens or "highcharts-markers" in cls_tokens:
            is_marker_grp = "highcharts-markers" in cls_tokens
            s_idx = None
            c_idx = None
            for tok in cls_tokens:
                sm = re.match(r"highcharts-series-(\d+)$", tok)
                if sm:
                    s_idx = int(sm.group(1))
                cm = re.match(r"highcharts-color-(\d+)$", tok)
                if cm:
                    c_idx = int(cm.group(1))
            if s_idx is not None:
                s_key = f"s_{s_idx}"
            else:
                seq_counter += 1
                s_key = f"seq_{seq_counter}"
            kind = _detect_series_kind(cls_tokens)
            y_ax = "secondary" if ("highcharts-yaxis-1" in cls_tokens or "yaxis-1" in aria.lower()) else "primary"
            _get_series_entry(s_key, s_idx, c_idx, kind, _clean_hc_aria_name(aria), y_ax)
            cur_series_key = s_key
            role = "markers" if is_marker_grp else "series"

            clip_attr = elem.attrib.get("clip-path", "")
            clip_m = re.search(r"url\(#([^)]+)\)", clip_attr)
            if clip_m and clip_m.group(1) in clip_rects:
                rx, ry, rw, rh = clip_rects[clip_m.group(1)]
                c0, c1 = [to_preview_px(p) for p in _apply_matrix(cur_mat, [(rx, ry), (rx + rw, ry + rh)])]
                clip_plot_rects.append(
                    PlotBounds(
                        x_min_px=min(c0[0], c1[0]),
                        x_max_px=max(c0[0], c1[0]),
                        y_min_px=min(c0[1], c1[1]),
                        y_max_px=max(c0[1], c1[1]),
                    )
                )

        # Collect elements according to current role
        if tag == "text":
            txt = _extract_text_content(elem)
            if txt:
                x = _parse_float_attr(elem.attrib.get("x"), 0.0)
                y = _parse_float_attr(elem.attrib.get("y"), 0.0)
                px_pt = to_preview_px(_apply_matrix(cur_mat, [(x, y)])[0])
                if role == "xaxis_labels":
                    x_axis_labels.append((px_pt[0], px_pt[1], txt))
                elif role == "yaxis_labels" and cur_y_group is not None:
                    cur_y_group.append((px_pt[0], px_pt[1], txt))
                elif role == "legend_item" and cur_legend is not None:
                    cur_legend["name"] = f"{cur_legend['name']} {txt}".strip() if cur_legend["name"] else txt
            return

        if role == "legend_item" and cur_legend is not None:
            if tag == "path" and ("highcharts-graph" in cls_tokens or stroke):
                col = stroke or fill
                if col and not _is_neutral_gray_or_bg(col):
                    cur_legend["color"] = cur_legend["color"] or col
            elif tag == "rect" and fill and not _is_neutral_gray_or_bg(fill):
                cur_legend["color"] = cur_legend["color"] or fill
            elif tag in ("circle", "ellipse", "path") and (fill or stroke):
                col = _effective_marker_color(fill, stroke)
                if col:
                    cur_legend["color"] = cur_legend["color"] or col

        elif role == "grid" and tag == "path" and "d" in elem.attrib:
            sub_grids, pts = _inspect_svg_path(elem.attrib["d"])
            segs = sub_grids if sub_grids else ([(pts[0], pts[1])] if len(pts) == 2 else [])
            for g1, g2 in segs:
                sg1, sg2 = _apply_matrix(cur_mat, [g1])[0], _apply_matrix(cur_mat, [g2])[0]
                tg1, tg2 = to_preview_px(sg1), to_preview_px(sg2)
                if abs(tg1[0] - tg2[0]) < 1.5 or abs(tg1[1] - tg2[1]) < 1.5:
                    grid_lines.append((tg1[0], tg1[1], tg2[0], tg2[1]))
                    if abs(tg1[1] - tg2[1]) < 1.5 and abs(tg2[0] - tg1[0]) > png_w * 0.25:
                        svg_h_grid_ys.append((sg1[1] + sg2[1]) / 2.0)

        elif role == "yaxis" and tag == "path" and "highcharts-tick" in cls_tokens and "d" in elem.attrib:
            _, pts = _fast_parse_polyline_path(elem.attrib["d"])
            if len(pts) >= 2:
                s_pts = _apply_matrix(cur_mat, pts)
                svg_y_tick_ys.append((s_pts[0][1] + s_pts[1][1]) / 2.0)

        elif role in ("series", "markers") and cur_series_key is not None:
            ent = series_map[cur_series_key]
            if tag == "path" and "d" in elem.attrib:
                d_str = elem.attrib["d"]
                is_point = "highcharts-point" in cls_tokens or role == "markers"
                is_area = "highcharts-area" in cls_tokens
                is_graph = "highcharts-graph" in cls_tokens

                if is_point and ent["kind"] in ("column", "bar"):
                    pts = _extract_highcharts_path_points(d_str, is_spline=False)
                    if len(pts) >= 2:
                        t_pts = [to_preview_px(p) for p in _apply_matrix(cur_mat, pts)]
                        xs, ys = [p[0] for p in t_pts], [p[1] for p in t_pts]
                        ent["bar_rects"].append((min(xs), min(ys), max(xs), max(ys)))
                        col = fill or stroke
                        if col and not ent["color"]:
                            ent["color"] = col
                elif is_point and not is_graph and not is_area:
                    pts = _extract_highcharts_path_points(d_str, is_spline=False)
                    if pts:
                        t_pts = [to_preview_px(p) for p in _apply_matrix(cur_mat, pts)]
                        xs, ys = [p[0] for p in t_pts], [p[1] for p in t_pts]
                        ent["marker_pts"].append(((min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0))
                        m_col = _effective_marker_color(fill, stroke)
                        if m_col and not ent["color"]:
                            ent["color"] = m_col
                elif is_area:
                    pts = _extract_highcharts_path_points(d_str, is_spline=("spline" in ent["kind"]))
                    if len(pts) >= 2:
                        t_pts = [to_preview_px(p) for p in _apply_matrix(cur_mat, pts)]
                        ent["area_pts"].extend(_strip_area_baseline(t_pts))
                        if fill and not ent["color"]:
                            ent["color"] = fill
                elif is_graph or (stroke is not None and ent["kind"] in ("line", "spline", "area", "areaspline")):
                    pts = _extract_highcharts_path_points(d_str, is_spline=("spline" in ent["kind"]))
                    if len(pts) >= 2:
                        t_pts = [to_preview_px(p) for p in _apply_matrix(cur_mat, pts)]
                        ent["graph_pts"].extend(t_pts)
                        if stroke and not ent["color"]:
                            ent["color"] = stroke
            elif tag == "rect":
                rx = _parse_float_attr(elem.attrib.get("x"))
                ry = _parse_float_attr(elem.attrib.get("y"))
                rw = _parse_float_attr(elem.attrib.get("width"))
                rh = _parse_float_attr(elem.attrib.get("height"))
                if rw > 0.5 and rh > 0.5:
                    p0, p1 = [to_preview_px(p) for p in _apply_matrix(cur_mat, [(rx, ry), (rx + rw, ry + rh)])]
                    x0, x1 = min(p0[0], p1[0]), max(p0[0], p1[0])
                    y0, y1 = min(p0[1], p1[1]), max(p0[1], p1[1])
                    if ent["kind"] in ("column", "bar"):
                        ent["bar_rects"].append((x0, y0, x1, y1))
                        if (fill or stroke) and not ent["color"]:
                            ent["color"] = fill or stroke
                    else:
                        ent["marker_pts"].append(((x0 + x1) / 2.0, (y0 + y1) / 2.0))
                        m_col = _effective_marker_color(fill, stroke)
                        if m_col and not ent["color"]:
                            ent["color"] = m_col
            elif tag in ("circle", "ellipse"):
                cx = _parse_float_attr(elem.attrib.get("cx"))
                cy = _parse_float_attr(elem.attrib.get("cy"))
                pt = to_preview_px(_apply_matrix(cur_mat, [(cx, cy)])[0])
                ent["marker_pts"].append(pt)
                m_col = _effective_marker_color(fill, stroke)
                if m_col and not ent["color"]:
                    ent["color"] = m_col

        for child in elem:
            _walk_hc(child, cur_mat, style, role, cur_series_key, cur_y_group, cur_legend)

    _walk_hc(root, np.eye(3, dtype=float), {"stroke": "none", "fill": "#000000"})

    # 2) Assemble RawSeries with exact Highcharts legend & category mapping
    legend_by_idx = {
        it["series_idx"]: it["name"]
        for it in legend_items
        if it.get("series_idx") is not None and it.get("name")
    }
    used_legend_names: set[int] = set()

    def _resolve_series_name(ent: dict[str, Any], order_idx: int) -> str:
        s_idx = ent.get("idx")
        if s_idx is not None and s_idx in legend_by_idx:
            return legend_by_idx[s_idx]
        col = ent.get("color") or ""
        for li, item in enumerate(legend_items):
            if li in used_legend_names or not item.get("name"):
                continue
            if col and item.get("color") and _hex_distance(col, item["color"]) <= 35.0:
                used_legend_names.add(li)
                return item["name"]
        if order_idx < len(legend_items) and order_idx not in used_legend_names and legend_items[order_idx].get("name"):
            used_legend_names.add(order_idx)
            return legend_items[order_idx]["name"]
        if ent.get("aria_name"):
            return str(ent["aria_name"])
        return f"Serie {order_idx + 1}"

    # Determine baselines for column/bar charts across all series to support negative bars
    all_col_rects = [r for ent in series_map.values() if ent["kind"] == "column" for r in ent["bar_rects"]]
    col_baseline_y = 0.0
    if all_col_rects:
        y_edges = [round(r[1], 1) for r in all_col_rects] + [round(r[3], 1) for r in all_col_rects]
        col_baseline_y = max(set(y_edges), key=y_edges.count)

    all_bar_rects = [r for ent in series_map.values() if ent["kind"] == "bar" for r in ent["bar_rects"]]
    bar_baseline_x = 0.0
    if all_bar_rects:
        x_edges = [round(r[0], 1) for r in all_bar_rects] + [round(r[2], 1) for r in all_bar_rects]
        bar_baseline_x = max(set(x_edges), key=x_edges.count)

    # Check if column X-axis labels map 1:1 to discrete bar categories
    x_labels_sorted = sorted(x_axis_labels, key=lambda item: item[0])

    raw_series: list[RawSeries] = []
    ordered_entries = sorted(
        series_map.values(),
        key=lambda e: (e["idx"] if e["idx"] is not None else 9999, e["key"]),
    )
    for order_i, ent in enumerate(ordered_entries):
        col = ent["color"]
        if not col:
            c_idx = ent["color_idx"] if ent["color_idx"] is not None else order_i
            col = HIGHCHARTS_DEFAULT_PALETTE[c_idx % len(HIGHCHARTS_DEFAULT_PALETTE)]
        name = _resolve_series_name(ent, order_i)
        kind = ent["kind"]

        if kind == "bar" and ent["bar_rects"]:
            rects_sorted = sorted(ent["bar_rects"], key=lambda r: (r[1] + r[3]) / 2.0)
            pts: list[tuple[float, float]] = []
            cats: list[str] = []
            y_lbls = sorted(x_axis_labels, key=lambda item: item[1])
            for bi, (x0, y0, x1, y1) in enumerate(rects_sorted):
                cy = (y0 + y1) / 2.0
                tip_x = x0 if abs(x0 - bar_baseline_x) >= abs(x1 - bar_baseline_x) else x1
                pts.append((tip_x, cy))
                if y_lbls:
                    nearest = min(y_lbls, key=lambda lbl: abs(lbl[1] - cy))
                    cats.append(nearest[2] if abs(nearest[1] - cy) <= max(24.0, (y1 - y0) * 1.5) else f"Kategorie {bi + 1}")
            raw_series.append(
                RawSeries(
                    name=name,
                    color_hex=col,
                    points=pts,
                    categories=cats,
                    y_axis=ent["y_axis"],
                    is_bar=True,
                    is_horizontal=True,
                )
            )
        elif kind == "column" and ent["bar_rects"]:
            rects_sorted = sorted(ent["bar_rects"], key=lambda r: (r[0] + r[2]) / 2.0)
            pts = []
            cats = []
            one_lbl_per_bar = len(x_labels_sorted) >= 2 and len(rects_sorted) <= len(x_labels_sorted) + 2
            for bi, (x0, y0, x1, y1) in enumerate(rects_sorted):
                cx = (x0 + x1) / 2.0
                tip_y = y0 if abs(y0 - col_baseline_y) >= abs(y1 - col_baseline_y) else y1
                pts.append((cx, tip_y))
                if one_lbl_per_bar:
                    nearest = min(x_labels_sorted, key=lambda lbl: abs(lbl[0] - cx))
                    cats.append(nearest[2] if abs(nearest[0] - cx) <= max(45.0, (x1 - x0) * 3.0) else f"Kategorie {bi + 1}")
            raw_series.append(
                RawSeries(
                    name=name,
                    color_hex=col,
                    points=pts,
                    categories=cats,
                    y_axis=ent["y_axis"],
                    is_bar=True,
                )
            )
        elif kind == "scatter" and ent["marker_pts"]:
            raw_series.append(
                RawSeries(
                    name=name,
                    color_hex=col,
                    points=sorted(ent["marker_pts"], key=lambda p: p[0]),
                    y_axis=ent["y_axis"],
                    is_scatter=True,
                )
            )
        elif len(ent["graph_pts"]) >= 2:
            raw_series.append(
                RawSeries(
                    name=name,
                    color_hex=col,
                    points=sorted(ent["graph_pts"], key=lambda p: p[0]),
                    y_axis=ent["y_axis"],
                )
            )
        elif len(ent["area_pts"]) >= 2:
            raw_series.append(
                RawSeries(
                    name=name,
                    color_hex=col,
                    points=sorted(ent["area_pts"], key=lambda p: p[0]),
                    y_axis=ent["y_axis"],
                )
            )
        elif len(ent["marker_pts"]) >= 2:
            raw_series.append(
                RawSeries(
                    name=name,
                    color_hex=col,
                    points=sorted(ent["marker_pts"], key=lambda p: p[0]),
                    y_axis=ent["y_axis"],
                    is_scatter=True,
                )
            )

    if any(rs.is_bar for rs in raw_series) and not any(not rs.is_bar and not rs.is_scatter for rs in raw_series):
        chart_type = "bar"
    elif any(not rs.is_bar and not rs.is_scatter for rs in raw_series):
        chart_type = "line"
    elif any(rs.is_scatter for rs in raw_series):
        chart_type = "scatter"
    else:
        chart_type = "line"
        warnings.append("Keine eindeutigen Datenpfade im Highcharts-SVG erkannt – nutze manuelle Kalibrierung.")

    # 3) PlotBounds from explicit plot-background/border or series clipPath
    if plot_rects:
        bounds = plot_rects[0]
    elif clip_plot_rects:
        bounds = clip_plot_rects[0]
    else:
        bounds = _infer_bounds_from_svg(raw_series, grid_lines, [], png_w, png_h, chart_type)

    # 4) Explicit X & Y ticks (handling inverted horizontal bar charts, dual Y-axes, and Highcharts 0.5-px crisp offset)
    is_horizontal_bar = any(rs.is_horizontal for rs in raw_series)
    svg_y_targets = svg_h_grid_ys + svg_y_tick_ys
    y_crisp_offset = 0.0
    if svg_y_targets and all(abs((yv % 1.0) - 0.5) < 0.05 for yv in svg_y_targets):
        if plot_rects_svg:
            p_top = plot_rects_svg[0].y_min_px
            p_bot = plot_rects_svg[0].y_max_px
            if abs((min(svg_y_targets) - 0.5) - p_top) < 0.15 or abs((max(svg_y_targets) - 0.5) - p_bot) < 0.15:
                y_crisp_offset = 0.5
            elif abs((min(svg_y_targets) + 0.5) - p_top) < 0.15 or abs((max(svg_y_targets) + 0.5) - p_bot) < 0.15:
                y_crisp_offset = -0.5
        else:
            y_crisp_offset = 0.5
    y_snap_targets = [to_preview_px((0.0, yv - y_crisp_offset))[1] for yv in svg_y_targets]

    explicit_x_ticks: Optional[list[tuple[float, str]]] = None
    explicit_y_ticks: Optional[list[tuple[float, str]]] = None
    explicit_y2_ticks: Optional[list[tuple[float, str]]] = None

    if is_horizontal_bar:
        # In inverted Highcharts bar charts, .highcharts-yaxis-labels sit horizontally at the bottom
        val_ticks = [
            (px, txt)
            for grp in y_axis_label_groups
            for px, _, txt in grp
        ]
        if len(val_ticks) >= 2:
            explicit_x_ticks = val_ticks
    else:
        if len(x_labels_sorted) >= 2:
            explicit_x_ticks = [(px, txt) for px, _, txt in x_labels_sorted]

        left_groups: list[tuple[float, str]] = []
        right_groups: list[tuple[float, str]] = []
        mid_x = (bounds.x_min_px + bounds.x_max_px) / 2.0
        for grp in y_axis_label_groups:
            if not grp:
                continue
            mean_x = sum(item[0] for item in grp) / len(grp)
            if mean_x <= mid_x:
                left_groups.extend((item[1], item[2]) for item in grp)
            else:
                right_groups.extend((item[1], item[2]) for item in grp)

        def _correct_y_baseline(ticks: list[tuple[float, str]]) -> list[tuple[float, str]]:
            if y_snap_targets or len(ticks) < 2:
                return ticks
            ys_only = [t[0] for t in ticks]
            top_d = min(ys_only) - bounds.y_min_px
            bot_d = max(ys_only) - bounds.y_max_px
            if 2.0 <= top_d <= 8.0 and 2.0 <= bot_d <= 8.0:
                shift = (top_d + bot_d) / 2.0
                return [(py - shift, lbl) for py, lbl in ticks]
            return ticks

        if len(left_groups) >= 2:
            explicit_y_ticks = _correct_y_baseline(left_groups)
        if len(right_groups) >= 2:
            explicit_y2_ticks = _correct_y_baseline(right_groups)

    cal, ocr_ticks = infer_axis_calibration(
        bounds=bounds,
        text_items=[],
        grid_y_positions=y_snap_targets,
        context_text=" ".join(title_texts),
        chart_type=chart_type,
        explicit_x_ticks=explicit_x_ticks,
        explicit_y_ticks=explicit_y_ticks,
        explicit_y2_ticks=explicit_y2_ticks,
        horizontal_bars=is_horizontal_bar,
    )
    if chart_type == "bar" and any(rs.categories for rs in raw_series):
        cal.x_type = "category"

    cand_label = label
    if title_texts and title_texts[0].lower() not in label.lower():
        cand_label = f"{label} · {title_texts[0]}"

    return ChartCandidate(
        candidate_id=candidate_id,
        label=cand_label,
        source_type=source_type,  # type: ignore[arg-type]
        chart_type=chart_type,  # type: ignore[arg-type]
        preview_png=png_bytes,
        width=png_w,
        height=png_h,
        suggested_bounds=bounds,
        suggested_calibration=cal,
        raw_series=raw_series,
        ocr_ticks=ocr_ticks,
        context_hints={"highcharts_svg": True, "titles": title_texts},
        warnings=warnings,
    )
