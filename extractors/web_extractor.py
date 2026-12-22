"""Webpage and SVG extraction using httpx, BeautifulSoup, and Playwright."""

from __future__ import annotations

import asyncio
import base64
import json
import re
from typing import Any, Optional

import httpx
import pandas as pd
from bs4 import BeautifulSoup

from core.calibration import infer_axis_calibration, parse_flexible_date, parse_locale_number
from core.models import CalibrationConfig, ChartCandidate, PlotBounds, RawSeries
from extractors.svg_extractor import parse_svg_to_candidate

BOT_BLOCK_MARKERS = (
    "access denied",
    "attention required",
    "verify you are human",
    "cf-turnstile",
    "g-recaptcha",
    "hcaptcha",
    "just a moment...",
    "enable javascript and cookies to continue",
)


def _looks_blocked(status_code: int, text: str) -> Optional[str]:
    low = (text or "").lower()
    if status_code in (401, 403, 429):
        return f"Webseite lehnt automatisierten Abruf ab (HTTP {status_code})."
    for marker in BOT_BLOCK_MARKERS:
        if marker in low:
            return "Webseite zeigt eine Anti-Bot-/CAPTCHA-Prüfung."
    return None


def extract_from_markup(markup: str, label_prefix: str = "Eingefügtes SVG/HTML") -> list[ChartCandidate]:
    """Extract all non-trivial <svg> charts (or JSON/HAR network payloads) from pasted text."""
    if not markup or not markup.strip():
        return []
    stripped = markup.strip()
    if stripped.startswith(("{", "[")):
        json_cands = extract_from_har_or_json(stripped, label_prefix=label_prefix)
        if json_cands:
            return json_cands
    if stripped.lower().startswith("<svg") or (stripped.lower().startswith("<?xml") and "<svg" in stripped.lower()):
        cand = parse_svg_to_candidate(stripped, candidate_id="svg_1", label=f"{label_prefix}", source_type="svg")
        return [cand]

    soup = BeautifulSoup(stripped, "lxml")
    svgs = soup.find_all("svg")
    candidates: list[ChartCandidate] = []
    idx = 0
    for svg in svgs:
        svg_str = str(svg)
        # Skip tiny UI icons (usually < 3 paths and small explicit width/height), never skip Highcharts SVGs
        cls_str = " ".join(svg.get("class", [])) if isinstance(svg.get("class"), list) else str(svg.get("class", ""))
        is_hc = "highcharts-root" in cls_str.lower()
        w_attr = svg.get("width", "")
        h_attr = svg.get("height", "")
        if not is_hc and _is_small_icon_dims(w_attr, h_attr):
            continue
        if not is_hc and len(svg.find_all(["path", "polyline", "rect", "circle", "line"])) < 2:
            continue
        idx += 1
        cand = parse_svg_to_candidate(
            svg_str,
            candidate_id=f"svg_{idx}",
            label=f"{label_prefix} #{idx}",
            source_type="svg",
        )
        if cand.raw_series or cand.preview_png:
            candidates.append(cand)
    return candidates


def extract_from_har_or_json(
    raw_text: str,
    label_prefix: str = "Netzwerk-Export",
    source_type: str = "url",
) -> list[ChartCandidate]:
    """Extract time-series tables from a browser HAR capture or raw JSON API response."""
    if not raw_text or not raw_text.strip():
        return []
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        return []

    # HAR format: {"log": {"entries": [...]}}
    if isinstance(data, dict) and isinstance(data.get("log"), dict) and isinstance(data["log"].get("entries"), list):
        candidates: list[ChartCandidate] = []
        for idx, entry in enumerate(data["log"]["entries"], start=1):
            resp = entry.get("response") or {}
            content = resp.get("content") or {}
            text = content.get("text")
            if not text:
                continue
            if content.get("encoding") == "base64":
                try:
                    text = base64.b64decode(text).decode("utf-8", errors="replace")
                except Exception:
                    continue
            mime = (content.get("mimeType") or "").lower()
            req_url = ((entry.get("request") or {}).get("url") or "").split("?")[0]
            short_url = req_url.rsplit("/", 1)[-1][:36] or f"Entry {idx}"
            if "json" in mime or text.lstrip().startswith(("{", "[")):
                try:
                    sub_payload = json.loads(text)
                    candidates.extend(
                        extract_series_from_json_payload(
                            sub_payload,
                            label_prefix=f"HAR · {short_url}",
                            source_type=source_type,
                            id_prefix=f"har_{idx}",
                        )
                    )
                except Exception:
                    continue
            elif "svg" in mime or "<svg" in text[:500].lower():
                candidates.extend(extract_from_markup(text, label_prefix=f"HAR-SVG · {short_url}"))
        return candidates

    # Console-JSON D3 dump format: {"xAxis": [...], "yAxis": [...], "series": [{"points": [...]}]}
    if (
        isinstance(data, dict)
        and isinstance(data.get("series"), list)
        and (isinstance(data.get("xAxis"), list) or isinstance(data.get("yAxis"), list))
    ):
        d3_cand = _d3_console_json_to_candidate(data, label_prefix=label_prefix, source_type=source_type)
        if d3_cand is not None:
            return [d3_cand]

    return extract_series_from_json_payload(
        data,
        label_prefix=label_prefix,
        source_type=source_type,
        id_prefix="json",
    )


def _parse_translate_xy(transform_str: str) -> Optional[tuple[float, float]]:
    m = re.search(r"translate\(\s*([-\d.eE+]+)[,\s]+([-\d.eE+]+)\s*\)", transform_str or "")
    return (float(m.group(1)), float(m.group(2))) if m else None


def _d3_console_json_to_candidate(
    data: dict[str, Any],
    label_prefix: str = "D3-JSON",
    source_type: str = "url",
) -> Optional[ChartCandidate]:
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd"]
    raw_series: list[RawSeries] = []
    for idx, s in enumerate(data.get("series") or []):
        pts_raw = s.get("points") or []
        pts = [(float(p["x"]), float(p["y"])) for p in pts_raw if "x" in p and "y" in p]
        if len(pts) < 2:
            continue
        col = s.get("color")
        if not col or col == "none":
            col = palette[idx % len(palette)]
        raw_series.append(
            RawSeries(
                name=str(s.get("name") or f"Serie {idx + 1}"),
                color_hex=col,
                points=sorted(pts, key=lambda p: p[0]),
            )
        )
    if not raw_series:
        return None

    all_pts = [p for rs in raw_series for p in rs.points]
    data_x_min, data_x_max = min(p[0] for p in all_pts), max(p[0] for p in all_pts)
    data_y_min, data_y_max = min(p[1] for p in all_pts), max(p[1] for p in all_pts)

    x_ticks_raw: list[tuple[float, str]] = []
    for t in data.get("xAxis") or []:
        lbl = str(t.get("label") or "").strip()
        xy = _parse_translate_xy(str(t.get("transform") or ""))
        if lbl and xy:
            x_ticks_raw.append((xy[0], lbl))

    y_ticks_raw: list[tuple[float, str]] = []
    for t in data.get("yAxis") or []:
        lbl = str(t.get("label") or "").strip()
        xy = _parse_translate_xy(str(t.get("transform") or ""))
        if lbl and xy:
            y_ticks_raw.append((xy[1], lbl))

    has_half_x = False
    explicit_x: Optional[list[tuple[float, str]]] = None
    if len(x_ticks_raw) >= 2:
        has_half_x = any(abs((xv % 1.0) - 0.5) < 0.02 for xv, _ in x_ticks_raw) or (
            abs((sorted(x_ticks_raw)[0][0] - data_x_min) - 0.5) < 0.05
        )
        off_x = 0.5 if has_half_x else 0.0
        explicit_x = [(xv - off_x, lbl) for xv, lbl in x_ticks_raw]

    explicit_y: Optional[list[tuple[float, str]]] = None
    if len(y_ticks_raw) >= 2:
        has_half_y = any(abs((yv % 1.0) - 0.5) < 0.02 for yv, _ in y_ticks_raw) or (
            has_half_x and not any(abs(yv % 1.0) < 1e-4 for yv, _ in y_ticks_raw)
        )
        off_y = 0.5 if has_half_y else 0.0
        explicit_y = [(yv - off_y, lbl) for yv, lbl in y_ticks_raw]

    w_val = float(data["width"]) if data.get("width") else data_x_max
    h_val = float(data["height"]) if data.get("height") else data_y_max
    bounds = PlotBounds(
        x_min_px=data_x_min,
        x_max_px=data_x_max,
        y_min_px=min(0.0, data_y_min),
        y_max_px=max(h_val, data_y_max),
    )
    cal, ticks_summary = infer_axis_calibration(
        bounds=bounds,
        text_items=[],
        explicit_x_ticks=explicit_x,
        explicit_y_ticks=explicit_y,
    )
    return ChartCandidate(
        candidate_id="d3_json_1",
        label=f"{label_prefix} · D3-JSON ({len(raw_series)} Serien)",
        source_type=source_type,  # type: ignore[arg-type]
        chart_type="line",
        width=int(round(w_val)),
        height=int(round(h_val)),
        suggested_bounds=bounds,
        suggested_calibration=cal,
        raw_series=raw_series,
        ocr_ticks=ticks_summary,
    )


def extract_series_from_json_payload(
    payload: Any,
    label_prefix: str = "Netzwerk-JSON",
    source_type: str = "url",
    id_prefix: str = "net_json",
) -> list[ChartCandidate]:
    """Recursively discover time-series arrays or Chart.js/Highcharts datasets in JSON."""
    tables: list[tuple[str, pd.DataFrame]] = []

    def _walk(node: Any, path: str) -> None:
        if len(tables) >= 8:
            return
        if isinstance(node, dict):
            # Chart.js style: {"labels": [...], "datasets": [{"label": ..., "data": [...]}]}
            if isinstance(node.get("labels"), list) and isinstance(node.get("datasets"), list):
                labels = node["labels"]
                if len(labels) >= 3:
                    df_dict: dict[str, Any] = {"X": labels}
                    for di, ds in enumerate(node["datasets"], start=1):
                        if isinstance(ds, dict) and isinstance(ds.get("data"), list) and len(ds["data"]) == len(labels):
                            df_dict[str(ds.get("label") or f"Serie {di}")] = ds["data"]
                    if len(df_dict) >= 2:
                        tables.append((path or "Chart.js Daten", pd.DataFrame(df_dict)))
                        return

            # Highcharts style: {"series": [{"name": ..., "data": [...]}]}
            if isinstance(node.get("series"), list) and node["series"]:
                merged = _parse_series_array(node["series"])
                if merged is not None and not merged.empty:
                    tables.append((path or "Series-Daten", merged))
                    return

            for k, v in node.items():
                _walk(v, f"{path}.{k}" if path else str(k))

        elif isinstance(node, list) and len(node) >= 4:
            # List of [x, y] pairs
            if all(
                isinstance(item, (list, tuple))
                and len(item) >= 2
                and isinstance(item[1], (int, float))
                for item in node[:10]
            ):
                df = _pairs_to_dataframe(node)
                if df is not None and not df.empty:
                    tables.append((path or "Wertepaare", df))
                    return

            # List of uniform dicts: [{"date": ..., "value": ...}, ...]
            if all(isinstance(item, dict) for item in node[:10]):
                df = _records_to_timeseries_df(node)
                if df is not None and not df.empty:
                    tables.append((path or "Datensätze", df))
                    return

            for idx, item in enumerate(node[:10]):
                if isinstance(item, (dict, list)):
                    _walk(item, f"{path}[{idx}]")

    _walk(payload, "")
    candidates: list[ChartCandidate] = []
    for idx, (subpath, df) in enumerate(tables, start=1):
        candidates.append(
            ChartCandidate(
                candidate_id=f"{id_prefix}_{idx}",
                label=f"{label_prefix} · {subpath} ({len(df)} Zeilen)",
                source_type=source_type,  # type: ignore[arg-type]
                chart_type="table",
                table_df=df,
            )
        )
    return candidates


def _parse_series_array(series_list: list[Any]) -> Optional[pd.DataFrame]:
    frames: list[pd.Series] = []
    for idx, s in enumerate(series_list, start=1):
        if not isinstance(s, dict) or not isinstance(s.get("data"), list) or len(s["data"]) < 3:
            continue
        name = str(s.get("name") or f"Serie {idx}")
        data = s["data"]
        if all(isinstance(p, (list, tuple)) and len(p) >= 2 for p in data[:5]):
            df_p = _pairs_to_dataframe(data, y_name=name)
            if df_p is not None and not df_p.empty:
                frames.append(df_p.set_index(df_p.columns[0])[name])
    if not frames:
        return None
    out = pd.concat(frames, axis=1).sort_index().reset_index()
    return out


def _pairs_to_dataframe(pairs: list[Any], y_name: str = "Wert") -> Optional[pd.DataFrame]:
    xs, ys = [], []
    for p in pairs:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            continue
        xs.append(p[0])
        ys.append(p[1])
    if len(xs) < 3:
        return None
    df = pd.DataFrame({"X": xs, y_name: ys})
    if pd.api.types.is_numeric_dtype(df["X"]) and df["X"].min() > 1e11:
        df["X"] = pd.to_datetime(df["X"], unit="ms", errors="coerce")
        df = df.rename(columns={"X": "Datum"})
    elif isinstance(xs[0], str):
        parsed = [parse_flexible_date(str(v)) for v in xs[:5]]
        if sum(1 for d in parsed if d is not None) >= 3:
            df["X"] = pd.to_datetime([parse_flexible_date(str(v)) for v in xs])
            df = df.rename(columns={"X": "Datum"})
    return df


def _records_to_timeseries_df(records: list[dict]) -> Optional[pd.DataFrame]:
    keys = list(records[0].keys())
    if len(keys) < 2:
        return None
    df = pd.DataFrame(records)
    # Identify at least one numeric column and one date/label column
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not num_cols:
        return None
    date_col = None
    for c in df.columns:
        if c in num_cols:
            if df[c].min() > 1e11 and any(k in str(c).lower() for k in ("time", "date", "ts", "x")):
                df[c] = pd.to_datetime(df[c], unit="ms", errors="coerce")
                date_col = c
                break
            continue
        sample_vals = [str(v) for v in df[c].dropna().head(5)]
        if sample_vals and sum(1 for s in sample_vals if parse_flexible_date(s) is not None) >= max(2, len(sample_vals) // 2):
            df[c] = pd.to_datetime(df[c].map(lambda v: parse_flexible_date(str(v))), errors="coerce")
            date_col = c
            break
    if date_col is None and not any(k in str(df.columns[0]).lower() for k in ("id", "uuid")):
        # Require at least some date/time/label hint on keys if no date column parsed
        if not any(k in str(c).lower() for c in df.columns for k in ("date", "datum", "time", "jahr", "year", "monat", "x")):
            return None
    if date_col and date_col != df.columns[0]:
        cols = [date_col] + [c for c in df.columns if c != date_col]
        df = df[cols]
    return df


def _is_small_icon_dims(w: str, h: str) -> bool:
    def _num(s: str) -> Optional[float]:
        m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(?:px)?\s*$", str(s))
        return float(m.group(1)) if m else None

    wn, hn = _num(w), _num(h)
    if wn is not None and wn < 80:
        return True
    if hn is not None and hn < 60:
        return True
    return False


async def extract_from_url_async(
    url: str,
    use_browser: bool = True,
    timeout_ms: int = 20000,
) -> tuple[list[ChartCandidate], list[str]]:
    """Fetch a URL and extract chart candidates (Highcharts/Chart.js data or SVG geometry)."""
    warnings: list[str] = []
    url = url.strip()
    if not url:
        return [], ["Bitte eine gültige URL angeben."]
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    # 1. Fast HTTP attempt first (handles direct .svg files and simple static pages)
    if not use_browser or url.lower().endswith(".svg"):
        try:
            async with httpx.AsyncClient(
                follow_redirects=True,
                timeout=timeout_ms / 1000.0,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                    ),
                    "Accept-Language": "de-CH,de;q=0.9,en;q=0.8",
                },
            ) as client:
                resp = await client.get(url)
                block_msg = _looks_blocked(resp.status_code, resp.text)
                if block_msg and not use_browser:
                    return [], [
                        f"{block_msg} Aktiviere Browser-Rendering oder füge den SVG-/HTML-Quelltext bzw. einen Screenshot manuell ein."
                    ]
                if resp.status_code == 200:
                    ct = resp.headers.get("content-type", "").lower()
                    if "svg" in ct or resp.text.lstrip().startswith("<svg"):
                        cands = extract_from_markup(resp.text, label_prefix="SVG von URL")
                        if cands:
                            return cands, warnings
                    if not use_browser:
                        cands = extract_from_markup(resp.text, label_prefix="HTML-SVG")
                        if not cands:
                            warnings.append(
                                "Keine statischen SVG-Charts im HTML gefunden – Seite rendert Grafiken vermutlich per JavaScript."
                            )
                        return cands, warnings
        except Exception as exc:
            if not use_browser:
                return [], [f"HTTP-Abruf fehlgeschlagen: {exc}"]

    if not use_browser:
        return [], warnings

    # 2. Playwright headless Chromium rendering (captures JS-rendered SVGs + Highcharts/Chart.js)
    return await _extract_with_playwright(url, timeout_ms=timeout_ms)


async def _extract_with_playwright(
    url: str,
    timeout_ms: int = 20000,
) -> tuple[list[ChartCandidate], list[str]]:
    from playwright.async_api import async_playwright

    warnings: list[str] = []
    candidates: list[ChartCandidate] = []

    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(
                viewport={"width": 1440, "height": 900},
                locale="de-CH",
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                ),
            )
            page = await context.new_page()
            captured_json: list[tuple[str, Any]] = []

            async def _on_response(response: Any) -> None:
                try:
                    if response.status != 200:
                        return
                    ct = (response.headers.get("content-type") or "").lower()
                    if "json" not in ct:
                        return
                    if len(captured_json) >= 12:
                        return
                    body = await response.json()
                    short_name = response.url.split("?")[0].rsplit("/", 1)[-1][:36] or "API"
                    captured_json.append((short_name, body))
                except Exception:
                    return

            page.on("response", _on_response)
            resp = await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            status = resp.status if resp else 0
            # Give JS chart libraries a brief moment to render
            await page.wait_for_timeout(2000)

            body_text = await page.inner_text("body") if await page.locator("body").count() else ""
            block_msg = _looks_blocked(status, body_text)
            if block_msg:
                await browser.close()
                return [], [
                    f"{block_msg} Bitte speichere den Netzwerkverkehr als .har / .json oder den SVG-Code im Browser und lade ihn hoch."
                ]

            # 0) Check captured JSON XHR/Fetch responses from normal page load
            for j_idx, (short_name, payload) in enumerate(captured_json, start=1):
                candidates.extend(
                    extract_series_from_json_payload(
                        payload,
                        label_prefix=f"Netzwerk-API ({short_name})",
                        source_type="url",
                        id_prefix=f"net_{j_idx}",
                    )
                )

            # A) Try extracting live Highcharts or D3 __data__ series directly from JS context
            hc_charts = await _try_extract_highcharts(page)
            for idx, hc in enumerate(hc_charts, start=1):
                cand = _highcharts_to_candidate(hc, idx)
                if cand is not None:
                    candidates.append(cand)

            d3_cand = await _try_extract_d3_bound_data(page)
            if d3_cand is not None:
                candidates.append(d3_cand)

            # B) Extract rendered DOM <svg> elements with resolved computed styles
            svg_items = await page.evaluate(
                """() => {
                    const out = [];
                    const svgs = Array.from(document.querySelectorAll('svg'));
                    for (let i = 0; i < svgs.length; i++) {
                        const svg = svgs[i];
                        const rect = svg.getBoundingClientRect();
                        if (rect.width < 180 || rect.height < 100) continue;
                        const clone = svg.cloneNode(true);
                        if (!clone.getAttribute('viewBox')) {
                            clone.setAttribute('viewBox', `0 0 ${rect.width} ${rect.height}`);
                        }
                        clone.setAttribute('width', String(Math.round(rect.width)));
                        clone.setAttribute('height', String(Math.round(rect.height)));

                        // Copy computed stroke/fill/opacity onto primitives & groups so external CSS is preserved
                        const origEls = svg.querySelectorAll('g, path, polyline, polygon, line, rect, circle, ellipse, text');
                        const cloneEls = clone.querySelectorAll('g, path, polyline, polygon, line, rect, circle, ellipse, text');
                        for (let j = 0; j < origEls.length && j < cloneEls.length; j++) {
                            const cs = window.getComputedStyle(origEls[j]);
                            const tag = origEls[j].tagName.toLowerCase();
                            if (tag !== 'g') {
                                if (cs.stroke && cs.stroke !== 'none') cloneEls[j].setAttribute('stroke', cs.stroke);
                                if (cs.fill && cs.fill !== 'none') cloneEls[j].setAttribute('fill', cs.fill);
                                if (cs.strokeOpacity && parseFloat(cs.strokeOpacity) <= 0.05) {
                                    cloneEls[j].setAttribute('stroke-opacity', cs.strokeOpacity);
                                }
                                if (cs.fillOpacity && parseFloat(cs.fillOpacity) <= 0.05) {
                                    cloneEls[j].setAttribute('fill-opacity', cs.fillOpacity);
                                }
                            }
                            if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity || '1') <= 0.05) {
                                cloneEls[j].setAttribute('display', 'none');
                            }
                        }
                        out.push({
                            html: clone.outerHTML,
                            width: Math.round(rect.width),
                            height: Math.round(rect.height),
                            aria: svg.getAttribute('aria-label') || ''
                        });
                    }
                    return out;
                }"""
            )

            for idx, item in enumerate(svg_items, start=1):
                lbl = item.get("aria") or f"Web-SVG #{idx}"
                cand = parse_svg_to_candidate(
                    item["html"],
                    candidate_id=f"web_svg_{idx}",
                    label=lbl,
                    source_type="url",
                )
                if cand.raw_series or cand.preview_png:
                    candidates.append(cand)

            await browser.close()
    except Exception as exc:
        warnings.append(f"Browser-Rendering fehlgeschlagen: {exc}")

    if not candidates and not warnings:
        warnings.append("Auf der Webseite wurden keine ausreichend grossen SVG-Charts gefunden.")
    return candidates, warnings


async def _try_extract_d3_bound_data(page: Any) -> Optional[ChartCandidate]:
    """Check if D3 bound raw data arrays directly onto svg path.__data__."""
    try:
        items = await page.evaluate(
            """() => {
                const paths = Array.from(document.querySelectorAll('svg path.chart-line, svg path'));
                const out = [];
                for (const p of paths) {
                    const d = p.__data__;
                    if (!Array.isArray(d) || d.length < 4) continue;
                    const sample = d[0];
                    if (sample && typeof sample === 'object') {
                        out.push({
                            name: p.getAttribute('class') || p.getAttribute('id') || `D3 Serie ${out.length + 1}`,
                            data: d.slice(0, 15000)
                        });
                    }
                    if (out.length >= 8) break;
                }
                return out;
            }"""
        )
        if not items:
            return None
        cands = extract_series_from_json_payload(
            {"series": [{"name": it["name"], "data": it["data"]} for it in items]},
            label_prefix="D3 __data__",
            source_type="url",
            id_prefix="d3_data",
        )
        return cands[0] if cands else None
    except Exception:
        return None


async def _try_extract_highcharts(page: Any) -> list[dict]:
    try:
        return await page.evaluate(
            """() => {
                if (!window.Highcharts || !Array.isArray(window.Highcharts.charts)) return [];
                const results = [];
                for (const chart of window.Highcharts.charts) {
                    if (!chart || !Array.isArray(chart.series)) continue;
                    const seriesList = [];
                    for (const s of chart.series) {
                        if (!s.visible || !Array.isArray(s.data) || s.data.length === 0) continue;
                        const pts = s.data
                            .filter(pt => pt && typeof pt.y === 'number' && isFinite(pt.y))
                            .map(pt => ({ x: pt.x, y: pt.y, name: pt.name || null }));
                        if (pts.length > 0) {
                            seriesList.push({
                                name: s.name || 'Serie',
                                color: typeof s.color === 'string' ? s.color : '#1f77b4',
                                points: pts
                            });
                        }
                    }
                    if (seriesList.length > 0) {
                        const title = (chart.title && chart.title.textStr) ? chart.title.textStr : 'Highcharts Grafik';
                        const isDatetime = !!(chart.xAxis && chart.xAxis[0] && chart.xAxis[0].isDatetimeAxis);
                        results.push({ title, isDatetime, series: seriesList });
                    }
                }
                return results;
            }"""
        )
    except Exception:
        return []


def _highcharts_to_candidate(hc: dict, idx: int) -> Optional[ChartCandidate]:
    series_list = hc.get("series") or []
    if not series_list:
        return None
    is_dt = hc.get("isDatetime", False)
    all_x: list[float] = []
    all_y: list[float] = []
    raw_series: list[RawSeries] = []
    for s in series_list:
        pts = [(float(p["x"]), float(p["y"])) for p in s["points"]]
        all_x.extend(p[0] for p in pts)
        all_y.extend(p[1] for p in pts)
        raw_series.append(RawSeries(name=s["name"], color_hex=s["color"], points=pts))

    if not all_x or not all_y:
        return None

    x_min, x_max = min(all_x), max(all_x)
    y_min, y_max = min(all_y), max(all_y)
    bounds = PlotBounds(x_min_px=x_min, x_max_px=x_max, y_min_px=y_min, y_max_px=y_max)

    if is_dt or x_min > 1e11:
        import pandas as pd

        x_type = "date"
        x_start = pd.to_datetime(x_min, unit="ms").strftime("%Y-%m-%d")
        x_end = pd.to_datetime(x_max, unit="ms").strftime("%Y-%m-%d")
    else:
        x_type = "numeric"
        x_start, x_end = str(x_min), str(x_max)

    cal = CalibrationConfig(
        plot_bounds=bounds,
        x_type=x_type,  # type: ignore[arg-type]
        x_start=x_start,
        x_end=x_end,
        y_min=y_min,
        y_max=y_max,
        y_inverted=False,  # Highcharts data coordinates are already upward-positive
    )
    return ChartCandidate(
        candidate_id=f"hc_{idx}",
        label=f"{hc.get('title', 'Highcharts')} (Direktdaten)",
        source_type="url",
        chart_type="line",
        suggested_bounds=bounds,
        suggested_calibration=cal,
        raw_series=raw_series,
    )


def extract_from_url(url: str, use_browser: bool = True, timeout_ms: int = 20000) -> tuple[list[ChartCandidate], list[str]]:
    """Synchronous helper wrapper around extract_from_url_async."""
    return asyncio.run(extract_from_url_async(url, use_browser=use_browser, timeout_ms=timeout_ms))
