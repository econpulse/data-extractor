"""Raster image chart extraction: plot-box detection, optional axis OCR, and color tracing."""

from __future__ import annotations

import io
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from core.calibration import (
    extract_date_range_from_text,
    fit_linear_axis_with_r2,
    parse_flexible_date,
    parse_locale_number,
)
from core.models import CalibrationConfig, ChartCandidate, PlotBounds, RawSeries

_OCR_ENGINE = None
_OCR_TRIED = False


def _get_ocr_engine():
    """Lazily initialize RapidOCR if installed; returns None if unavailable."""
    global _OCR_ENGINE, _OCR_TRIED
    if _OCR_TRIED:
        return _OCR_ENGINE
    _OCR_TRIED = True
    try:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR()
    except Exception:
        _OCR_ENGINE = None
    return _OCR_ENGINE


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(
        max(0, min(255, int(rgb[0]))),
        max(0, min(255, int(rgb[1]))),
        max(0, min(255, int(rgb[2]))),
    )


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def load_image_rgb(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return np.array(img)


def _detect_grid_components(
    img_rgb: np.ndarray,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Detect horizontal (x0, x1, cy) and vertical (cx, y0, y1) axis/grid lines via morphology."""
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    bg_val = float(np.median(gray))
    ink = (np.abs(gray.astype(np.float32) - bg_val) > 22.0).astype(np.uint8) * 255

    # Horizontal lines: at least 12% of image width
    h_len = max(25, int(w * 0.12))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    h_mask = cv2.morphologyEx(ink, cv2.MORPH_OPEN, h_kernel)
    num_h, _, stats_h, _ = cv2.connectedComponentsWithStats(h_mask, connectivity=8)
    h_lines: list[tuple[float, float, float]] = []
    for lbl in range(1, num_h):
        x0 = float(stats_h[lbl, cv2.CC_STAT_LEFT])
        y0 = float(stats_h[lbl, cv2.CC_STAT_TOP])
        cw = float(stats_h[lbl, cv2.CC_STAT_WIDTH])
        ch = float(stats_h[lbl, cv2.CC_STAT_HEIGHT])
        cy = y0 + ch / 2.0
        if cw >= w * 0.25 and ch <= max(6.0, h * 0.02) and h * 0.02 < cy < h * 0.94:
            h_lines.append((x0, x0 + cw, cy))

    # Vertical lines: at least 15% of image height
    v_len = max(25, int(h * 0.15))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
    v_mask = cv2.morphologyEx(ink, cv2.MORPH_OPEN, v_kernel)
    num_v, _, stats_v, _ = cv2.connectedComponentsWithStats(v_mask, connectivity=8)
    v_lines: list[tuple[float, float, float]] = []
    for lbl in range(1, num_v):
        x0 = float(stats_v[lbl, cv2.CC_STAT_LEFT])
        y0 = float(stats_v[lbl, cv2.CC_STAT_TOP])
        cw = float(stats_v[lbl, cv2.CC_STAT_WIDTH])
        ch = float(stats_v[lbl, cv2.CC_STAT_HEIGHT])
        cx = x0 + cw / 2.0
        if ch >= h * 0.22 and cw <= max(6.0, w * 0.02) and w * 0.02 < cx < w * 0.98:
            v_lines.append((cx, y0, y0 + ch))

    return h_lines, v_lines


def detect_plot_bounds(img_rgb: np.ndarray) -> PlotBounds:
    """Detect the plot area bounding box via morphological grid/axis line detection."""
    h, w = img_rgb.shape[:2]
    h_lines, v_lines = _detect_grid_components(img_rgb)

    # Filter horizontal lines to consistent X-span cluster if multiple exist
    if len(h_lines) >= 2:
        med_x0 = float(np.median([ln[0] for ln in h_lines]))
        med_x1 = float(np.median([ln[1] for ln in h_lines]))
        consistent_h = [
            ln for ln in h_lines
            if abs(ln[0] - med_x0) < w * 0.15 and abs(ln[1] - med_x1) < w * 0.15
        ]
        if len(consistent_h) >= 2:
            h_lines = consistent_h

    if len(h_lines) >= 2:
        y_min_px = min(ln[2] for ln in h_lines)
        y_max_px = max(ln[2] for ln in h_lines)
    elif len(v_lines) >= 1:
        y_min_px = min(ln[1] for ln in v_lines)
        y_max_px = max(ln[2] for ln in v_lines)
    else:
        y_min_px, y_max_px = h * 0.10, h * 0.84

    if y_max_px - y_min_px < h * 0.20:
        y_min_px, y_max_px = h * 0.10, h * 0.84

    if len(v_lines) >= 2 and (max(ln[0] for ln in v_lines) - min(ln[0] for ln in v_lines)) >= w * 0.25:
        x_min_px = min(ln[0] for ln in v_lines)
        x_max_px = max(ln[0] for ln in v_lines)
    elif len(h_lines) >= 2:
        x_min_px = float(np.median([ln[0] for ln in h_lines]))
        x_max_px = float(np.median([ln[1] for ln in h_lines]))
    elif len(v_lines) == 1 and len(h_lines) == 1:
        vx = v_lines[0][0]
        hx0, hx1, _ = h_lines[0]
        x_min_px = min(vx, hx0)
        x_max_px = max(vx, hx1)
    else:
        x_min_px, x_max_px = w * 0.09, w * 0.93

    if x_max_px - x_min_px < w * 0.25:
        x_min_px, x_max_px = w * 0.09, w * 0.93

    return PlotBounds(
        x_min_px=round(x_min_px, 1),
        x_max_px=round(x_max_px, 1),
        y_min_px=round(y_min_px, 1),
        y_max_px=round(y_max_px, 1),
    )


def ocr_axis_ticks(
    img_rgb: np.ndarray,
    bounds: PlotBounds,
) -> dict[str, list[tuple[float, str]]]:
    """Run optional OCR on axis label regions (left Y, right Y, bottom X)."""
    engine = _get_ocr_engine()
    if engine is None:
        return {"x_ticks": [], "y_left_ticks": [], "y_right_ticks": [], "full_text": []}

    h, w = img_rgb.shape[:2]
    res: dict[str, list] = {
        "x_ticks": [],
        "y_left_ticks": [],
        "y_right_ticks": [],
        "full_text": [],
        "legend_boxes": [],
    }

    try:
        ocr_out, _ = engine(img_rgb)
    except Exception:
        return res

    if not ocr_out:
        return res

    for item in ocr_out:
        if len(item) < 3:
            continue
        box, txt, score = item[0], item[1], item[2]
        try:
            conf = float(score)
        except (TypeError, ValueError):
            conf = 1.0
        if conf < 0.45 or not str(txt).strip():
            continue
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)
        x_left, x_right = min(xs), max(xs)
        y_top = min(ys)
        t = str(txt).strip()
        res["full_text"].append((cy, t))

        if cx <= bounds.x_min_px + 12 and x_left < bounds.x_min_px and bounds.y_min_px - 15 <= cy <= bounds.y_max_px + 8:
            res["y_left_ticks"].append((cy, t))
        elif cx >= bounds.x_max_px - 12 and x_right > bounds.x_max_px and bounds.y_min_px - 15 <= cy <= bounds.y_max_px + 8:
            res["y_right_ticks"].append((cy, t))
        elif y_top >= bounds.y_max_px - 2 and cy <= bounds.y_max_px + max(75.0, h * 0.16) and bounds.x_min_px - 30 <= cx <= bounds.x_max_px + 30:
            res["x_ticks"].append((cx, t))
        elif cy > bounds.y_max_px + 15:
            res["legend_boxes"].append((x_left, cy, x_right, t))

    return res


def _build_crop_grid_mask(crop_rgb: np.ndarray) -> np.ndarray:
    """Return a boolean mask of thin achromatic horizontal/vertical gridlines inside the plot crop."""
    ch, cw = crop_rgb.shape[:2]
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
    bg_val = float(np.median(gray))
    # Only achromatic/low-saturation ink can be a gridline; flat chromatic curves are preserved
    ink = ((np.abs(gray.astype(np.float32) - bg_val) > 18.0) & (hsv[:, :, 1] < 35)).astype(np.uint8) * 255

    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, cw // 5), 1))
    h_grid = cv2.morphologyEx(ink, cv2.MORPH_OPEN, h_kernel)
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, ch // 4)))
    v_grid = cv2.morphologyEx(ink, cv2.MORPH_OPEN, v_kernel)
    combined = cv2.bitwise_or(h_grid, v_grid)
    # Dilate by 1px to catch anti-aliased gridline fringe
    combined = cv2.dilate(combined, np.ones((3, 3), dtype=np.uint8), iterations=1)
    return combined > 0


def _is_tint_of_existing(
    rgb_c: tuple[int, int, int],
    existing_rgbs: list[tuple[int, int, int]],
    bg_rgb: np.ndarray,
) -> bool:
    """Return True if rgb_c lies close to the anti-aliasing blend segment between an existing color and bg."""
    c = np.array(rgb_c, dtype=np.float32)
    bg = bg_rgb.astype(np.float32)
    for ex in existing_rgbs:
        e = np.array(ex, dtype=np.float32)
        seg = bg - e
        seg_len2 = float(np.dot(seg, seg))
        if seg_len2 < 1e-3:
            continue
        t = float(np.dot(c - e, seg)) / seg_len2
        if 0.08 <= t <= 0.95:
            proj = e + t * seg
            if float(np.linalg.norm(c - proj)) < 22.0:
                return True
    return False


def detect_dominant_series_colors(
    img_rgb: np.ndarray,
    bounds: PlotBounds,
    max_series: int = 5,
) -> list[tuple[int, int, int]]:
    """Find dominant series colors (chromatic and medium-gray) inside the plot bounding box."""
    h, w = img_rgb.shape[:2]
    x0 = max(0, int(bounds.x_min_px) + 3)
    x1 = min(w, int(bounds.x_max_px) - 3)
    y0 = max(0, int(bounds.y_min_px) + 3)
    y1 = min(h, int(bounds.y_max_px) - 3)
    if x1 <= x0 or y1 <= y0:
        return []

    crop = img_rgb[y0:y1, x0:x1]
    bg_rgb = np.median(crop.reshape(-1, 3), axis=0)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    grid_mask = _build_crop_grid_mask(crop)

    # Non-background pixels excluding gridlines: include chromatic AND medium-gray/taupe curves
    bg_diff = np.linalg.norm(crop.astype(np.float32) - bg_rgb.astype(np.float32), axis=2)
    non_bg = (bg_diff > 32.0) & (~grid_mask)
    # Exclude very pale anti-aliased fringe when background is light
    if float(np.mean(bg_rgb)) > 200.0:
        non_bg &= (hsv[:, :, 2] <= 228) & ((hsv[:, :, 1] >= 45) | (gray <= 195))

    # Prefer core (non-edge) curve pixels via 3x3 cross erosion to eliminate anti-aliased tints
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    core_mask = cv2.erode(non_bg.astype(np.uint8), cross, iterations=1) > 0
    pixels = crop[core_mask]
    if len(pixels) < 60:
        pixels = crop[non_bg]

    # Fallback: dark curves on light background
    if len(pixels) < 30:
        dark_mask = (hsv[:, :, 2] < 110) & (~grid_mask)
        pixels = crop[dark_mask]
    if len(pixels) < 20:
        return []

    if len(pixels) > 8000:
        idx = np.linspace(0, len(pixels) - 1, 8000, dtype=int)
        pixels = pixels[idx]

    pixels_lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    k = min(max_series + 3, max(1, len(pixels) // 40))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers_lab = cv2.kmeans(pixels_lab, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS)

    counts = np.bincount(labels.flatten(), minlength=k)
    order = np.argsort(-counts)

    selected_labs: list[np.ndarray] = []
    selected_rgbs: list[tuple[int, int, int]] = []
    for ci in order:
        if counts[ci] < max(15, len(pixels) * 0.015):
            continue
        lab_c = centers_lab[ci]
        if any(np.linalg.norm(lab_c - prev) < 22.0 for prev in selected_labs):
            continue
        rgb_px = cv2.cvtColor(np.uint8([[lab_c]]), cv2.COLOR_LAB2RGB)[0, 0]
        rgb_t = (int(rgb_px[0]), int(rgb_px[1]), int(rgb_px[2]))
        if _is_tint_of_existing(rgb_t, selected_rgbs, bg_rgb):
            continue
        selected_labs.append(lab_c)
        selected_rgbs.append(rgb_t)
        if len(selected_rgbs) >= max_series:
            break

    return selected_rgbs


def trace_color_series(
    img_rgb: np.ndarray,
    bounds: PlotBounds,
    target_rgb: tuple[int, int, int],
    name: str,
    lab_tolerance: float = 24.0,
    x_step: int = 2,
    y_axis: str = "primary",
) -> RawSeries:
    """Trace a single series curve matching target_rgb column-by-column with continuity tracking."""
    h, w = img_rgb.shape[:2]
    x0 = max(0, int(bounds.x_min_px))
    x1 = min(w - 1, int(bounds.x_max_px))
    y0 = max(0, int(bounds.y_min_px))
    y1 = min(h - 1, int(bounds.y_max_px))

    crop = img_rgb[y0 : y1 + 1, x0 : x1 + 1]
    crop_lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
    target_lab = cv2.cvtColor(np.uint8([[list(target_rgb)]]), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)

    # Slightly tighter tolerance for low-chroma (gray/taupe) targets so gridlines don't bleed in
    chroma = float(np.hypot(target_lab[1] - 128.0, target_lab[2] - 128.0))
    eff_tol = min(lab_tolerance, 18.0) if chroma < 14.0 else lab_tolerance

    dist = np.linalg.norm(crop_lab - target_lab, axis=2)
    mask = (dist <= eff_tol).astype(np.uint8)

    # Remove tiny isolated specks (anti-aliased noise / stray text pixels)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)
    min_area = 8 if num_labels > 3 else 4
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == lbl] = 1

    points: list[tuple[float, float]] = []
    crop_h, crop_w = cleaned.shape
    prev_y: Optional[float] = None
    for cx in range(0, crop_w, max(1, x_step)):
        ys = np.where(cleaned[:, cx] > 0)[0]
        if len(ys) == 0:
            continue
        splits = np.where(np.diff(ys) > 2)[0] + 1
        runs = np.split(ys, splits)
        line_runs = [r for r in runs if len(r) <= 16]
        candidates = line_runs if line_runs else runs

        if len(candidates) == 1:
            chosen = candidates[0]
        elif prev_y is not None:
            chosen = min(candidates, key=lambda r: abs(float(np.median(r)) - prev_y))
        else:
            # Pick the run whose pixels have the lowest mean LAB distance to target_lab
            chosen = min(candidates, key=lambda r: float(np.mean(dist[r, cx])))

        # Distance-weighted vertical centroid within the chosen run
        dists_r = dist[chosen, cx]
        weights = np.maximum(0.1, eff_tol - dists_r + 1.0)
        y_val = float(np.average(chosen, weights=weights))
        prev_y = y_val
        points.append((float(x0 + cx), float(y0 + y_val)))

    # Reject isolated 1-point vertical spikes (> 25% of plot height jumping and immediately returning)
    if len(points) >= 5 and crop_h > 20:
        spike_thresh = crop_h * 0.25
        ret_thresh = crop_h * 0.06
        filtered: list[tuple[float, float]] = [points[0]]
        for i in range(1, len(points) - 1):
            y_prev = filtered[-1][1]
            y_cur = points[i][1]
            y_next = points[i + 1][1]
            if (
                abs(y_cur - y_prev) > spike_thresh
                and abs(y_cur - y_next) > spike_thresh
                and abs(y_next - y_prev) < ret_thresh
            ):
                continue
            filtered.append(points[i])
        filtered.append(points[-1])
        points = filtered

    return RawSeries(
        name=name,
        color_hex=rgb_to_hex(target_rgb),
        points=points,
        y_axis=y_axis,  # type: ignore[arg-type]
    )


def sample_color_at_point(img_rgb: np.ndarray, x_px: float, y_px: float, radius: int = 5) -> tuple[int, int, int]:
    """Sample the most chromatic pixel color in a small patch around a user click."""
    h, w = img_rgb.shape[:2]
    cx, cy = int(round(x_px)), int(round(y_px))
    x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
    y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
    patch = img_rgb[y0:y1, x0:x1]
    if patch.size == 0:
        return (192, 0, 0)
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    # Pick pixel with highest saturation * (255 - brightness bias away from white)
    scores = hsv[:, :, 1].astype(float) + (255.0 - hsv[:, :, 2].astype(float)) * 0.3
    best_idx = int(np.argmax(scores))
    rgb = patch.reshape(-1, 3)[best_idx]
    return (int(rgb[0]), int(rgb[1]), int(rgb[2]))


def _match_raster_legend(
    img_rgb: np.ndarray,
    legend_boxes: list[tuple[float, float, float, str]],
    raw_series: list[RawSeries],
    y2_enabled: bool,
) -> None:
    """Match OCR legend labels to extracted series by sampling swatch color left of each label."""
    if not legend_boxes or not raw_series:
        return
    h, w = img_rgb.shape[:2]
    bg_val = float(np.median(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)))
    series_labs = [
        cv2.cvtColor(np.uint8([[list(hex_to_rgb(rs.color_hex))]]), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
        for rs in raw_series
    ]
    used_series: set[int] = set()
    for x_left, cy, _, txt in legend_boxes:
        if len(txt) < 3:
            continue
        sx0 = max(0, int(x_left) - 48)
        sx1 = max(0, int(x_left) - 3)
        sy0 = max(0, int(cy) - 8)
        sy1 = min(h, int(cy) + 9)
        if sx1 <= sx0 or sy1 <= sy0:
            continue
        patch = img_rgb[sy0:sy1, sx0:sx1]
        gray_p = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        ink_pts = patch[np.abs(gray_p.astype(np.float32) - bg_val) > 25.0]
        if len(ink_pts) < 4:
            continue
        med_rgb = np.median(ink_pts, axis=0).astype(np.uint8)
        sw_lab = cv2.cvtColor(np.uint8([[med_rgb]]), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
        dists = [float(np.linalg.norm(sw_lab - s_lab)) for s_lab in series_labs]
        best_idx = int(np.argmin(dists))
        if dists[best_idx] <= 40.0 and best_idx not in used_series:
            used_series.add(best_idx)
            raw_series[best_idx].name = txt
            if y2_enabled and any(kw in txt.lower() for kw in ("rechte skala", "right scale", "right axis", "r.s.")):
                raw_series[best_idx].y_axis = "secondary"


def parse_image_to_candidate(
    image_bytes: bytes,
    candidate_id: str = "img_1",
    label: str = "Bild-Grafik",
    source_type: str = "image",
    context_text: str = "",
    page_number: Optional[int] = None,
    custom_colors_hex: Optional[list[str]] = None,
    custom_bounds: Optional[PlotBounds] = None,
) -> ChartCandidate:
    """Analyze a raster chart image into a ChartCandidate with bounds, OCR ticks, and traced series."""
    img_rgb = load_image_rgb(image_bytes)
    h, w = img_rgb.shape[:2]
    bounds = custom_bounds or detect_plot_bounds(img_rgb)

    ocr_info = ocr_axis_ticks(img_rgb, bounds)
    warnings: list[str] = []
    if _get_ocr_engine() is None:
        warnings.append(
            "Kein OCR-Engine-Paket installiert – Achsenwerte bitte bei Bedarf manuell prüfen/anpassen."
        )

    # Infer Y bounds from OCR ticks using linear regression to extrapolate to plot bounds
    y_samples = []
    for py, t in ocr_info["y_left_ticks"]:
        v = parse_locale_number(t)
        if v is not None:
            y_samples.append((py, v))
    if len(y_samples) >= 2:
        fit_y = fit_linear_axis_with_r2(y_samples)
        if fit_y is not None:
            sy, iy, _ = fit_y
            y_bot = sy * bounds.y_max_px + iy
            y_top = sy * bounds.y_min_px + iy
            y_min, y_max = round(min(y_bot, y_top), 4), round(max(y_bot, y_top), 4)
        else:
            vals = [v for _, v in y_samples]
            y_min, y_max = min(vals), max(vals)
    else:
        y_min, y_max = 0.0, 100.0

    y2_samples = []
    for py, t in ocr_info["y_right_ticks"]:
        v = parse_locale_number(t)
        if v is not None:
            y2_samples.append((py, v))
    y2_enabled = len(y2_samples) >= 2
    if y2_enabled:
        fit_y2 = fit_linear_axis_with_r2(y2_samples)
        if fit_y2 is not None:
            sy2, iy2, _ = fit_y2
            y2_bot = sy2 * bounds.y_max_px + iy2
            y2_top = sy2 * bounds.y_min_px + iy2
            y2_min, y2_max = round(min(y2_bot, y2_top), 4), round(max(y2_bot, y2_top), 4)
        else:
            vals2 = [v for _, v in y2_samples]
            y2_min, y2_max = min(vals2), max(vals2)
    else:
        y2_min, y2_max = 0.0, 100.0

    # Infer X bounds from OCR ticks or surrounding context text (e.g. PDF title)
    x_type = "numeric"
    x_start, x_end = "0", "100"
    full_ocr_joined = " ".join(t for _, t in ocr_info["full_text"])
    d1, d2 = extract_date_range_from_text(context_text or full_ocr_joined)
    if d1 and d2:
        x_type = "date"
        x_start, x_end = d1, d2
    elif len(ocr_info["x_ticks"]) >= 2:
        xs_sorted = sorted(ocr_info["x_ticks"], key=lambda it: it[0])
        parsed_dates = [parse_flexible_date(t) for _, t in xs_sorted]
        valid_dates = [d for d in parsed_dates if d is not None]
        if len(valid_dates) >= 2:
            x_type = "date"
            x_start = valid_dates[0].strftime("%Y-%m-%d")
            x_end = valid_dates[-1].strftime("%Y-%m-%d")
        else:
            nums = [parse_locale_number(t) for _, t in xs_sorted]
            valid_nums = [n for n in nums if n is not None]
            if len(valid_nums) >= 2:
                x_type = "numeric"
                x_start, x_end = str(valid_nums[0]), str(valid_nums[-1])

    if custom_colors_hex:
        colors_rgb = [hex_to_rgb(c) for c in custom_colors_hex]
    else:
        colors_rgb = detect_dominant_series_colors(img_rgb, bounds, max_series=5)

    raw_series: list[RawSeries] = []
    for idx, rgb in enumerate(colors_rgb, start=1):
        rs = trace_color_series(img_rgb, bounds, rgb, name=f"Serie {idx} ({rgb_to_hex(rgb)})")
        if len(rs.points) >= 5:
            raw_series.append(rs)

    if not custom_colors_hex and raw_series and ocr_info.get("legend_boxes"):
        _match_raster_legend(img_rgb, ocr_info["legend_boxes"], raw_series, y2_enabled)

    if not raw_series:
        warnings.append("Keine eindeutigen Kurvenfarben gefunden – klicke auf eine Kurve oder passe die Plot-Grenzen an.")

    cal = CalibrationConfig(
        plot_bounds=bounds,
        x_type=x_type,  # type: ignore[arg-type]
        x_start=x_start,
        x_end=x_end,
        y_min=y_min,
        y_max=y_max,
        y2_enabled=y2_enabled,
        y2_min=y2_min,
        y2_max=y2_max,
        y_inverted=True,
    )

    return ChartCandidate(
        candidate_id=candidate_id,
        label=label,
        source_type=source_type,  # type: ignore[arg-type]
        chart_type="line",
        page_number=page_number,
        preview_png=image_bytes,
        width=w,
        height=h,
        suggested_bounds=bounds,
        suggested_calibration=cal,
        raw_series=raw_series,
        ocr_ticks={
            "x_ticks": [t for _, t in ocr_info["x_ticks"]],
            "y_ticks": [t for _, t in ocr_info["y_left_ticks"]],
            "y2_ticks": [t for _, t in ocr_info["y_right_ticks"]],
        },
        context_hints={"context_text": context_text[:300]} if context_text else {},
        warnings=warnings,
    )
