"""Coordinate calibration, locale-aware number/date parsing, and series alignment."""

from __future__ import annotations

import math
import re
from typing import Optional

import numpy as np
import pandas as pd

from core.models import CalibrationConfig, PlotBounds, RawSeries

GERMAN_MONTHS: dict[str, int] = {
    "januar": 1,
    "jan": 1,
    "februar": 2,
    "feb": 2,
    "märz": 3,
    "maerz": 3,
    "mrz": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "mai": 5,
    "may": 5,
    "juni": 6,
    "jun": 6,
    "juli": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "oktober": 10,
    "okt": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "dezember": 12,
    "dez": 12,
    "dec": 12,
}


def parse_locale_number(text: str) -> Optional[float]:
    """Parse numbers in Swiss, German, or English formatting (e.g. -20%, 1'234.5, 1.234,5, 10k, 1.5M)."""
    if text is None:
        return None
    s = str(text).replace("\xa0", " ").replace("\u202f", " ").strip()
    if not s or not re.search(r"\d", s):
        return None
    # Replace unicode minus and apostrophe thousands separators, strip common currencies/units
    s = s.replace("\u2212", "-").replace("–", "-").replace("'", "").replace("\u2019", "")
    s = re.sub(r"(?:CHF|EUR|USD|bps|ppt|pp|[%€$])+", "", s, flags=re.IGNORECASE).strip()

    # Check for trailing SI / Highcharts magnitude suffixes (k, Tsd., M, Mio., Mrd., B, bn)
    multiplier = 1.0
    mag_m = re.search(
        r"([-+]?\d[\d.,\s]*?)\s*(mrd\.?|bn|b|mio\.?|m|tsd\.?|k)\s*$",
        s,
        flags=re.IGNORECASE,
    )
    if mag_m:
        suffix = mag_m.group(2).lower().rstrip(".")
        if suffix in ("k", "tsd"):
            multiplier = 1_000.0
        elif suffix in ("m", "mio"):
            multiplier = 1_000_000.0
        elif suffix in ("mrd", "bn", "b"):
            multiplier = 1_000_000_000.0
        s = mag_m.group(1)

    s = re.sub(r"\s+", "", s)
    # Match numeric token
    m = re.search(r"[-+]?\d[\d.,]*", s)
    if not m:
        return None
    num = m.group(0)

    has_dot = "." in num
    has_comma = "," in num
    if has_dot and has_comma:
        # Whichever appears last is the decimal separator
        if num.rfind(",") > num.rfind("."):
            num = num.replace(".", "").replace(",", ".")
        else:
            num = num.replace(",", "")
    elif has_comma:
        parts = num.split(",")
        # Single comma with 1-2 or >3 digits after -> decimal comma; 3 digits could be thousand sep
        if len(parts) == 2 and len(parts[1]) != 3:
            num = num.replace(",", ".")
        elif len(parts) == 2 and len(parts[1]) == 3 and len(parts[0].lstrip("+-")) <= 3:
            # Ambiguous like 1,234 -> treat as decimal if small or thousand? Usually decimal in DE if no dot
            num = num.replace(",", ".")
        else:
            num = num.replace(",", "")
    elif has_dot:
        parts = num.split(".")
        if len(parts) > 2:
            num = num.replace(".", "")
    try:
        val = float(num) * multiplier
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def _parse_short_year(year_tok: str) -> int:
    y = int(year_tok.lstrip("'"))
    if y < 100:
        return y + (2000 if y < 70 else 1900)
    return y


def parse_flexible_date(text: str) -> Optional[pd.Timestamp]:
    """Parse German/Swiss/English date strings (including Highcharts formats) into a pandas Timestamp."""
    if text is None:
        return None
    s = (
        str(text)
        .replace("\xa0", " ")
        .replace("\u200b", "")
        .replace("\u2019", "'")
        .replace("’", "'")
        .strip()
    )
    if not s or not re.search(r"\d", s):
        return None

    # Quarter format: Q1 2024 or 2024 Q1
    qm = re.match(r"^(?:Q([1-4])\s*[-/]?\s*(\d{4})|(\d{4})\s*[-/]?\s*Q([1-4]))$", s, re.I)
    if qm:
        q = int(qm.group(1) or qm.group(4))
        y = int(qm.group(2) or qm.group(3))
        month = (q - 1) * 3 + 1
        return pd.Timestamp(year=y, month=month, day=1)

    # Textual date: "1. Januar 2003", "30. Nov 2026", "15 Jan '24", "Jan '24", "Oct-26", "Sep'23"
    gm = re.match(
        r"^(?:(\d{1,2})\.?\s+)?([A-Za-zäöüÄÖÜ]+)\.?(?:\s*[-/']\s*|\s+)(?:'?(\d{2})|(\d{4}))$",
        s,
    )
    if gm:
        day = int(gm.group(1)) if gm.group(1) else 1
        mon_str = gm.group(2).lower()
        year = _parse_short_year(gm.group(3)) if gm.group(3) else int(gm.group(4))
        if mon_str in GERMAN_MONTHS:
            try:
                return pd.Timestamp(year=year, month=GERMAN_MONTHS[mon_str], day=day)
            except ValueError:
                return None

    # Apostrophe 2-digit year: "'02", "'26", "'99"
    sy_m = re.match(r"^'(\d{2})$", s)
    if sy_m:
        return pd.Timestamp(year=_parse_short_year(sy_m.group(1)), month=1, day=1)

    # Pure year: "2024"
    if re.match(r"^(19|20)\d{2}$", s):
        return pd.Timestamp(year=int(s), month=1, day=1)

    # MM.YYYY or MM/YYYY
    my = re.match(r"^(\d{1,2})[./](\d{4})$", s)
    if my:
        m, y = int(my.group(1)), int(my.group(2))
        if 1 <= m <= 12:
            return pd.Timestamp(year=y, month=m, day=1)

    # DD.MM.YY (short year)
    dmy2 = re.match(r"^(\d{1,2})\.(\d{1,2})\.(\d{2})$", s)
    if dmy2:
        d, m, y = int(dmy2.group(1)), int(dmy2.group(2)), int(dmy2.group(3))
        y += 2000 if y < 70 else 1900
        try:
            return pd.Timestamp(year=y, month=m, day=d)
        except ValueError:
            return None

    # Standard ISO or DD.MM.YYYY
    try:
        dayfirst = bool(re.match(r"^\d{1,2}\.\d{1,2}\.\d{4}", s))
        ts = pd.to_datetime(s, dayfirst=dayfirst, errors="coerce")
        if pd.notna(ts) and 1900 <= ts.year <= 2200:
            return pd.Timestamp(ts)
    except Exception:
        return None
    return None


def _parse_yearless_month_day(text: str) -> Optional[tuple[int, int]]:
    """Parse Highcharts yearless ticks like 'Feb', 'Mrz.', '15. Jan', or '15 Jan' -> (month, day)."""
    s = str(text or "").replace("\xa0", " ").replace("\u200b", "").strip()
    m = re.match(r"^(?:(\d{1,2})\.?\s+)?([A-Za-zäöüÄÖÜ]+)\.?$", s)
    if not m:
        return None
    day = int(m.group(1)) if m.group(1) else 1
    mon = GERMAN_MONTHS.get(m.group(2).lower())
    if mon is None or not (1 <= day <= 31):
        return None
    return (mon, day)


def resolve_date_tick_sequence(
    ticks: list[tuple[float, str]],
    context_text: str = "",
) -> list[tuple[float, pd.Timestamp]]:
    """Parse an ordered sequence of X-ticks, propagating years across yearless Highcharts month labels."""
    if not ticks:
        return []
    ordered = sorted(ticks, key=lambda item: item[0])
    parsed: list[Optional[pd.Timestamp]] = [parse_flexible_date(lbl) for _, lbl in ordered]
    yearless: list[Optional[tuple[int, int]]] = [
        None if p is not None else _parse_yearless_month_day(lbl)
        for (_, lbl), p in zip(ordered, parsed)
    ]

    # If no tick has a full year, check context_text for a standalone 4-digit anchor year
    anchor_year: Optional[int] = None
    if all(p is None for p in parsed) and sum(1 for y in yearless if y is not None) >= 2 and context_text:
        ym = re.search(r"\b((?:19|20)\d{2})\b", context_text)
        if ym:
            anchor_year = int(ym.group(1))

    if any(p is not None for p in parsed) or anchor_year is not None:
        # Forward pass to fill yearless ticks after an anchored tick
        cur_year = anchor_year
        prev_month: Optional[int] = None
        for i in range(len(ordered)):
            p = parsed[i]
            if p is not None:
                cur_year = p.year
                prev_month = p.month
            elif yearless[i] is not None and cur_year is not None:
                mon, day = yearless[i]
                if prev_month is not None and mon < prev_month:
                    cur_year += 1
                prev_month = mon
                try:
                    parsed[i] = pd.Timestamp(year=cur_year, month=mon, day=day)
                except ValueError:
                    pass

        # Backward pass for yearless ticks preceding the first anchored tick
        next_year: Optional[int] = None
        next_month: Optional[int] = None
        for i in range(len(ordered) - 1, -1, -1):
            p = parsed[i]
            if p is not None:
                next_year = p.year
                next_month = p.month
            elif yearless[i] is not None and next_year is not None:
                mon, day = yearless[i]
                if next_month is not None and mon > next_month:
                    next_year -= 1
                next_month = mon
                try:
                    parsed[i] = pd.Timestamp(year=next_year, month=mon, day=day)
                except ValueError:
                    pass

    return [(pos, ts) for (pos, _), ts in zip(ordered, parsed) if ts is not None]


def extract_date_range_from_text(text: str) -> tuple[Optional[str], Optional[str]]:
    """Find date range hints like '1. Januar 2003 bis 30. November 2026' or '2015-2026'."""
    if not text:
        return None, None
    # Pattern: "<date1> bis <date2>" or "<date1> - <date2>"
    pattern = (
        r"(\d{1,2}\.\s*[A-Za-zäöüÄÖÜ]+\s+\d{4}|\d{1,2}\.\d{1,2}\.\d{2,4}|\d{4}-\d{2}-\d{2})"
        r"\s+(?:bis|to|-|–)\s+"
        r"(\d{1,2}\.\s*[A-Za-zäöüÄÖÜ]+\s+\d{4}|\d{1,2}\.\d{1,2}\.\d{2,4}|\d{4}-\d{2}-\d{2})"
    )
    m = re.search(pattern, text, flags=re.IGNORECASE)
    if m:
        d1 = parse_flexible_date(m.group(1))
        d2 = parse_flexible_date(m.group(2))
        if d1 is not None and d2 is not None and d2 > d1:
            return d1.strftime("%Y-%m-%d"), d2.strftime("%Y-%m-%d")
    return None, None


def map_pixel_to_y(
    y_px: float,
    bounds: PlotBounds,
    y_min: float,
    y_max: float,
    y_inverted: bool = True,
    y_log: bool = False,
) -> float:
    """Convert pixel/SVG Y coordinate into calibrated Y data value."""
    height = bounds.height
    if y_inverted:
        frac = (bounds.y_max_px - y_px) / height
    else:
        frac = (y_px - bounds.y_min_px) / height

    if y_log and y_min > 0 and y_max > 0:
        log_min = math.log10(y_min)
        log_max = math.log10(y_max)
        return 10.0 ** (log_min + frac * (log_max - log_min))
    return y_min + frac * (y_max - y_min)


def _apply_smoothing(values: np.ndarray, window: int) -> np.ndarray:
    """Apply moving average smoothing when window >= 3."""
    if window < 3 or len(values) < window:
        return values
    s = pd.Series(values)
    return s.rolling(window=window, center=True, min_periods=1).mean().to_numpy()


def calibrate_series(
    raw_series: list[RawSeries],
    config: CalibrationConfig,
) -> tuple[pd.DataFrame, list[str]]:
    """Transform raw pixel/vector series into a calibrated, aligned pandas DataFrame."""
    warnings: list[str] = []
    if not raw_series:
        return pd.DataFrame(), ["Keine Datenreihen zum Kalibrieren vorhanden."]

    bounds = config.plot_bounds
    width = bounds.width

    # Category mode (e.g. bar charts with named categories)
    if config.x_type == "category" or any(s.categories for s in raw_series):
        return _calibrate_categorical(raw_series, config, warnings)

    # Numeric or Date X-axis
    is_date = config.x_type == "date"
    if is_date:
        ts_start = parse_flexible_date(config.x_start)
        ts_end = parse_flexible_date(config.x_end)
        if ts_start is None or ts_end is None or ts_end <= ts_start:
            warnings.append(
                "Ungültiger Datumsbereich – falle auf numerische X-Achse (0–100) zurück."
            )
            is_date = False
            x_min_num, x_max_num = 0.0, 100.0
        else:
            x_min_num = (ts_start - pd.Timestamp("1970-01-01")).total_seconds()
            x_max_num = (ts_end - pd.Timestamp("1970-01-01")).total_seconds()
    else:
        x_min_num = parse_locale_number(config.x_start)
        x_max_num = parse_locale_number(config.x_end)
        if x_min_num is None or x_max_num is None or x_max_num == x_min_num:
            x_min_num, x_max_num = 0.0, 100.0
            warnings.append("Ungültige X-Achsengrenzen – Standardbereich 0–100 verwendet.")

    series_frames: list[pd.Series] = []
    scatter_cols: set[str] = set()
    used_names: set[str] = set()

    for idx, rs in enumerate(raw_series):
        if not rs.points:
            continue
        name = rs.name.strip() or f"Serie {idx + 1}"
        if name in used_names:
            name = f"{name} ({idx + 1})"
        used_names.add(name)
        if rs.is_scatter or rs.is_bar:
            scatter_cols.add(name)

        pts = sorted(rs.points, key=lambda p: p[0])
        xs_px = np.array([p[0] for p in pts], dtype=float)
        ys_px = np.array([p[1] for p in pts], dtype=float)

        # Deduplicate identical X by taking median Y
        temp_df = pd.DataFrame({"x": xs_px, "y": ys_px}).groupby("x", as_index=False)["y"].median()
        xs_px = temp_df["x"].to_numpy()
        ys_px = temp_df["y"].to_numpy()

        frac_x = (xs_px - bounds.x_min_px) / width
        x_vals = x_min_num + frac_x * (x_max_num - x_min_num)

        use_y2 = config.y2_enabled and rs.y_axis == "secondary"
        y_lo = config.y2_min if use_y2 else config.y_min
        y_hi = config.y2_max if use_y2 else config.y_max

        y_vals = np.array(
            [
                map_pixel_to_y(y, bounds, y_lo, y_hi, config.y_inverted, config.y_log)
                for y in ys_px
            ],
            dtype=float,
        )
        if config.smoothing_window >= 3:
            y_vals = _apply_smoothing(y_vals, config.smoothing_window)

        if is_date:
            idx_x = pd.to_datetime(x_vals, unit="s")
        else:
            idx_x = pd.Index(np.round(x_vals, 6), name="X")

        s = pd.Series(np.round(y_vals, 6), index=idx_x, name=name)
        series_frames.append(s)

    if not series_frames:
        return pd.DataFrame(), warnings + ["Keine gültigen Punkte gefunden."]

    if is_date:
        # Optional resampling onto clean calendar grid
        if config.resample_freq and config.resample_freq != "none":
            resampled: list[pd.Series] = []
            freq = config.resample_freq
            # Normalize target grid between ts_start and ts_end
            target_idx = pd.date_range(start=ts_start, end=ts_end, freq=freq)
            if len(target_idx) < 2:
                target_idx = pd.date_range(start=ts_start, end=ts_end, periods=min(50, len(series_frames[0])))
            for s in series_frames:
                s_clean = s[~s.index.duplicated(keep="first")].sort_index()
                combined = s_clean.reindex(s_clean.index.union(target_idx)).interpolate(method="time")
                resampled.append(combined.reindex(target_idx).round(4))
            df = pd.concat(resampled, axis=1)
        else:
            # Align multiple series onto union of timestamps, interpolating slight X sampling offsets
            df = pd.concat(series_frames, axis=1).sort_index()
            if len(series_frames) > 1 and len(df) > 2:
                interp_cols = [c for c in df.columns if c not in scatter_cols]
                if interp_cols:
                    df[interp_cols] = df[interp_cols].interpolate(method="time", limit_area="inside")
        df.index.name = "Datum"
        df = df.reset_index()
        dt_col = pd.to_datetime(df["Datum"])
        if (dt_col.dt.hour == 0).all() and (dt_col.dt.minute == 0).all() and (dt_col.dt.second == 0).all():
            df["Datum"] = dt_col.dt.normalize()
        else:
            df["Datum"] = dt_col.dt.floor("s")
    else:
        df = pd.concat(series_frames, axis=1).sort_index()
        if len(series_frames) > 1 and len(df) > 2:
            interp_cols = [c for c in df.columns if c not in scatter_cols]
            if interp_cols:
                df[interp_cols] = df[interp_cols].interpolate(method="index", limit_area="inside")
        df.index.name = "X"
        df = df.reset_index()

    return df, warnings


def _calibrate_categorical(
    raw_series: list[RawSeries],
    config: CalibrationConfig,
    warnings: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    bounds = config.plot_bounds
    all_rows: dict[str, dict[str, float]] = {}
    ordered_cats: list[str] = []

    for idx, rs in enumerate(raw_series):
        name = rs.name.strip() or f"Serie {idx + 1}"
        use_y2 = config.y2_enabled and rs.y_axis == "secondary"
        y_lo = config.y2_min if use_y2 else config.y_min
        y_hi = config.y2_max if use_y2 else config.y_max

        for pt_idx, (x_px, y_px) in enumerate(rs.points):
            cat = (
                rs.categories[pt_idx]
                if pt_idx < len(rs.categories)
                else f"Kategorie {pt_idx + 1}"
            )
            if cat not in all_rows:
                all_rows[cat] = {}
                ordered_cats.append(cat)
            if rs.is_horizontal:
                frac = (x_px - bounds.x_min_px) / bounds.width
                if config.y_log and y_lo > 0 and y_hi > 0:
                    val = 10.0 ** (math.log10(y_lo) + frac * (math.log10(y_hi) - math.log10(y_lo)))
                else:
                    val = y_lo + frac * (y_hi - y_lo)
            else:
                val = map_pixel_to_y(y_px, bounds, y_lo, y_hi, config.y_inverted, config.y_log)
            all_rows[cat][name] = round(val, 4)

    rows = []
    for cat in ordered_cats:
        row = {"Kategorie": cat}
        row.update(all_rows[cat])
        rows.append(row)
    return pd.DataFrame(rows), warnings


def fit_linear_axis_with_r2(
    samples: list[tuple[float, float]],
) -> Optional[tuple[float, float, float]]:
    """Fit value = slope * px + intercept with single-outlier rejection and return (slope, intercept, r2)."""
    if len(samples) < 2:
        return None
    xs = np.array([s[0] for s in samples], dtype=float)
    ys = np.array([s[1] for s in samples], dtype=float)
    if np.ptp(xs) < 1e-6:
        return None

    use_mask = np.ones(len(samples), dtype=bool)
    slope, intercept = np.polyfit(xs, ys, 1)
    if len(samples) >= 4:
        preds = slope * xs + intercept
        resids = np.abs(ys - preds)
        span_y = max(1e-9, float(np.ptp(ys)))
        worst_idx = int(np.argmax(resids))
        if resids[worst_idx] > 0.05 * span_y:
            use_mask[worst_idx] = False
            if np.ptp(xs[use_mask]) > 1e-6:
                slope, intercept = np.polyfit(xs[use_mask], ys[use_mask], 1)
            else:
                use_mask[:] = True

    xs_f, ys_f = xs[use_mask], ys[use_mask]
    preds_f = slope * xs_f + intercept
    ss_res = float(np.sum((ys_f - preds_f) ** 2))
    ss_tot = float(np.sum((ys_f - np.mean(ys_f)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0
    return float(slope), float(intercept), float(max(0.0, min(1.0, r2)))


def fit_linear_axis(
    samples: list[tuple[float, float]],
) -> Optional[tuple[float, float]]:
    """Fit value = slope * px + intercept with robust single-outlier rejection."""
    res = fit_linear_axis_with_r2(samples)
    return (res[0], res[1]) if res is not None else None


def _hex_distance(c1: str, c2: str) -> float:
    if not (c1.startswith("#") and c2.startswith("#") and len(c1) == 7 and len(c2) == 7):
        return 999.0
    r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
    r2, g2, b2 = int(c2[1:3], 16), int(c2[3:5], 16), int(c2[5:7], 16)
    return math.sqrt((r1 - r2) ** 2 + (g1 - g2) ** 2 + (b1 - b2) ** 2)


def match_legend_names(
    raw_series: list[RawSeries],
    legend_swatches: list[dict],
    text_items: list[dict],
) -> None:
    """Assign series names in-place by pairing colored legend swatches with adjacent labels."""
    if not raw_series or not legend_swatches or not text_items:
        return
    for sw in legend_swatches:
        sw_col = sw.get("color")
        if not sw_col:
            continue
        best_rs = min(raw_series, key=lambda r: _hex_distance(r.color_hex, sw_col))
        if _hex_distance(best_rs.color_hex, sw_col) > 35.0:
            continue
        best_txt = None
        best_dx = 1e9
        for t in text_items:
            if abs(t["cy"] - sw["cy"]) <= 16.0:
                dx = t["x0"] - sw["x1"]
                if -6.0 <= dx <= 50.0 and dx < best_dx and len(t["text"]) >= 2:
                    best_dx = dx
                    best_txt = t["text"]
        if best_txt:
            best_rs.name = best_txt


def infer_axis_calibration(
    bounds: PlotBounds,
    text_items: list[dict],
    grid_y_positions: list[float] | None = None,
    context_text: str = "",
    chart_type: str = "line",
    explicit_x_ticks: list[tuple[float, str]] | None = None,
    explicit_y_ticks: list[tuple[float, str]] | None = None,
    explicit_y2_ticks: list[tuple[float, str]] | None = None,
    horizontal_bars: bool = False,
) -> tuple[CalibrationConfig, dict[str, Any]]:
    """Infer X/Y axis types and min/max limits via tick-center regression."""
    grid_ys = grid_y_positions or []

    def _snap_y(cy: float) -> float:
        if not grid_ys:
            return cy
        nearest = min(grid_ys, key=lambda gy: abs(gy - cy))
        return nearest if abs(nearest - cy) <= 10.0 else cy

    y_left: list[tuple[float, float, str]] = []
    y_right: list[tuple[float, float, str]] = []
    bottom_candidates: list[dict] = []

    if explicit_y_ticks:
        for py, txt in explicit_y_ticks:
            val = parse_locale_number(txt)
            if val is not None:
                y_left.append((_snap_y(py), val, txt))

    if explicit_y2_ticks:
        for py, txt in explicit_y2_ticks:
            val = parse_locale_number(txt)
            if val is not None:
                y_right.append((_snap_y(py), val, txt))

    for t in text_items:
        cx, cy, txt = t["cx"], t["cy"], t["text"]
        if explicit_y_ticks is None:
            # Strictly exclude text below plot bottom (+8 px) so bottom-left X-axis years don't leak into Y ticks
            if cx <= bounds.x_min_px + 15.0 and bounds.y_min_px - 15.0 <= cy <= bounds.y_max_px + 8.0:
                val = parse_locale_number(txt)
                if val is not None:
                    y_left.append((_snap_y(cy), val, txt))
            elif (
                explicit_y2_ticks is None
                and cx >= bounds.x_max_px - 15.0
                and bounds.y_min_px - 15.0 <= cy <= bounds.y_max_px + 8.0
            ):
                val = parse_locale_number(txt)
                if val is not None:
                    y_right.append((_snap_y(cy), val, txt))
        if (
            explicit_x_ticks is None
            and bounds.y_max_px - 2.0 <= cy <= bounds.y_max_px + 110.0
            and bounds.x_min_px - 60.0 <= cx <= bounds.x_max_px + 60.0
            and not (cy <= bounds.y_max_px + 4.0 and (cx <= bounds.x_min_px - 2.0 or cx >= bounds.x_max_px + 2.0))
        ):
            bottom_candidates.append(t)

    # Fit Y axis via regression over tick positions (or X value axis for horizontal bars)
    y_min, y_max = 0.0, 100.0
    r2_y: Optional[float] = None
    if horizontal_bars and explicit_x_ticks:
        val_samples = [
            (px, val)
            for px, txt in explicit_x_ticks
            for val in [parse_locale_number(txt)]
            if val is not None
        ]
        if len(val_samples) >= 2:
            fit_h = fit_linear_axis_with_r2(val_samples)
            if fit_h is not None:
                sx_v, ix_v, r2_y = fit_h
                v_left = sx_v * bounds.x_min_px + ix_v
                v_right = sx_v * bounds.x_max_px + ix_v
                y_min = round(min(v_left, v_right), 4)
                y_max = round(max(v_left, v_right), 4)
            else:
                vals = [v[1] for v in val_samples]
                y_min, y_max = min(vals), max(vals)
        x_ticks_row = [{"cx": px, "text": txt} for px, txt in explicit_x_ticks]
        cal = CalibrationConfig(
            plot_bounds=bounds,
            x_type="category",
            x_start="0",
            x_end="100",
            y_min=y_min,
            y_max=y_max,
            y_inverted=False,
        )
        ticks_summary: dict[str, Any] = {
            "x_ticks": [t["text"] for t in x_ticks_row],
            "y_ticks": (
                [txt for _, txt in explicit_y_ticks]
                if explicit_y_ticks
                else [t[2] for t in y_left]
            ),
        }
        if r2_y is not None:
            ticks_summary["r2_y"] = round(r2_y, 6)
        return cal, ticks_summary

    if len(y_left) >= 2:
        fit_y = fit_linear_axis_with_r2([(py, val) for py, val, _ in y_left])
        if fit_y is not None:
            sy, iy, r2_y = fit_y
            y_at_bot = sy * bounds.y_max_px + iy
            y_at_top = sy * bounds.y_min_px + iy
            y_min = round(min(y_at_bot, y_at_top), 4)
            y_max = round(max(y_at_bot, y_at_top), 4)
        else:
            vals = [v[1] for v in y_left]
            y_min, y_max = min(vals), max(vals)

    y2_enabled = False
    y2_min, y2_max = 0.0, 100.0
    if len(y_right) >= 2:
        fit_y2 = fit_linear_axis([(py, val) for py, val, _ in y_right])
        if fit_y2 is not None:
            sy2, iy2 = fit_y2
            y2_bot = sy2 * bounds.y_max_px + iy2
            y2_top = sy2 * bounds.y_min_px + iy2
            y2_enabled = True
            y2_min = round(min(y2_bot, y2_top), 4)
            y2_max = round(max(y2_bot, y2_top), 4)

    x_ticks_row: list[dict] = []
    if explicit_x_ticks:
        x_ticks_row = sorted(
            [{"cx": px, "text": txt} for px, txt in explicit_x_ticks],
            key=lambda item: item["cx"],
        )
    elif bottom_candidates:
        bottom_candidates.sort(key=lambda t: t.get("y0", t["cy"]))
        rows_clustered: list[list[dict]] = []
        for t in bottom_candidates:
            ref_y = rows_clustered[-1][0].get("y0", rows_clustered[-1][0]["cy"]) if rows_clustered else 0.0
            cur_y = t.get("y0", t["cy"])
            if not rows_clustered or abs(cur_y - ref_y) > 14.0:
                rows_clustered.append([t])
            else:
                rows_clustered[-1].append(t)
        best_row: Optional[list[dict]] = None
        best_score = (0, 0)
        for row in rows_clustered:
            date_cnt = sum(
                1
                for item in row
                if parse_flexible_date(item["text"]) is not None
                or _parse_yearless_month_day(item["text"]) is not None
            )
            num_cnt = sum(1 for item in row if parse_locale_number(item["text"]) is not None)
            parsed_cnt = max(date_cnt, num_cnt)
            if parsed_cnt >= 2:
                score = (1 if date_cnt >= 2 else 0, parsed_cnt)
                if score > best_score:
                    best_score = score
                    best_row = row
        if best_row is not None:
            x_ticks_row = sorted(best_row, key=lambda item: item["cx"])
        if not x_ticks_row and rows_clustered:
            cat_row = max(rows_clustered, key=len)
            if len(cat_row) >= 3:
                x_ticks_row = sorted(cat_row, key=lambda item: item["cx"])

    x_type = "category" if chart_type == "bar" else "numeric"
    x_start, x_end = "0", "100"
    r2_x: Optional[float] = None

    if len(x_ticks_row) >= 2:
        valid_dates = resolve_date_tick_sequence(
            [(t["cx"], t["text"]) for t in x_ticks_row],
            context_text=context_text,
        )
        if len(valid_dates) >= 2:
            x_type = "date"
            epoch = pd.Timestamp("1970-01-01")
            fit_x = fit_linear_axis_with_r2(
                [(cx, (d - epoch).total_seconds()) for cx, d in valid_dates]
            )
            if fit_x is not None:
                sx, ix, r2_x = fit_x
                t_start = sx * bounds.x_min_px + ix
                t_end = sx * bounds.x_max_px + ix
                x_start = pd.to_datetime(t_start, unit="s").round("D").strftime("%Y-%m-%d")
                x_end = pd.to_datetime(t_end, unit="s").round("D").strftime("%Y-%m-%d")
            else:
                x_start = valid_dates[0][1].strftime("%Y-%m-%d")
                x_end = valid_dates[-1][1].strftime("%Y-%m-%d")
        elif chart_type != "bar":
            parsed_nums = [(t["cx"], parse_locale_number(t["text"])) for t in x_ticks_row]
            valid_nums = [(cx, n) for cx, n in parsed_nums if n is not None]
            if len(valid_nums) >= 2:
                x_type = "numeric"
                fit_x = fit_linear_axis_with_r2(valid_nums)
                if fit_x is not None:
                    sx, ix, r2_x = fit_x
                    x_start = str(round(sx * bounds.x_min_px + ix, 4))
                    x_end = str(round(sx * bounds.x_max_px + ix, 4))
                else:
                    x_start, x_end = str(valid_nums[0][1]), str(valid_nums[-1][1])
    else:
        d1, d2 = extract_date_range_from_text(context_text)
        if d1 and d2:
            x_type = "date"
            x_start, x_end = d1, d2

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
    ticks_summary: dict[str, Any] = {
        "x_ticks": [t["text"] for t in x_ticks_row],
        "y_ticks": [t[2] for t in sorted(y_left, key=lambda v: v[0])],
    }
    if r2_x is not None:
        ticks_summary["r2_x"] = round(r2_x, 6)
    if r2_y is not None:
        ticks_summary["r2_y"] = round(r2_y, 6)
    return cal, ticks_summary
