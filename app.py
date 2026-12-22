"""Shiny for Python dashboard for extracting time-series and tables from graphics, PDFs, and web SVGs."""

from __future__ import annotations

import base64
import io
import tempfile
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from PIL import Image
from shiny import App, reactive, render, ui
from shinywidgets import render_widget

from core.calibration import calibrate_series, parse_locale_number
from core.exporter import export_csv_bytes, export_excel_bytes
from core.models import CalibrationConfig, ChartCandidate, PlotBounds, RawSeries
from extractors.image_extractor import (
    load_image_rgb,
    parse_image_to_candidate,
    rgb_to_hex,
    sample_color_at_point,
    trace_color_series,
)
from extractors.pdf_extractor import extract_pdf_page_candidates, scan_pdf_pages
from extractors.web_extractor import (
    extract_from_har_or_json,
    extract_from_markup,
    extract_from_url_async,
)
from ui.layout import SAMPLE_PDF_NAME, build_app_ui
from ui.plotting import build_plotly_figure, render_overlay_png

WORKSPACE_DIR = Path(__file__).resolve().parent


def _is_raster_candidate(cand: ChartCandidate) -> bool:
    return (
        cand.source_type == "image"
        or "_img_" in cand.candidate_id
        or cand.candidate_id.endswith("_raster")
    )


def _safe_input(getter: Any, default: Any) -> Any:
    try:
        val = getter()
        return default if val is None else val
    except Exception:
        return default


def server(input, output, session):
    source_name = reactive.value("Keine Quelle geladen")
    status_messages = reactive.value([])
    pdf_bytes_state = reactive.value(None)
    pdf_pages_state = reactive.value([])
    current_pdf_page = reactive.value(None)
    candidates_state = reactive.value([])
    selected_cand_id = reactive.value(None)

    active_bounds = reactive.value(None)
    active_raw_series = reactive.value([])

    def _sync_y2_series_selector(series: list[RawSeries], y2_enabled: Optional[bool] = None) -> None:
        choices = {str(i): f"{i + 1}. {s.name}" for i, s in enumerate(series)}
        selected = [str(i) for i, s in enumerate(series) if s.y_axis == "secondary"]
        y2_on = bool(_safe_input(input.y2_enabled, False)) if y2_enabled is None else y2_enabled
        if not selected and len(series) >= 2 and y2_on:
            selected = ["1"]
        ui.update_checkbox_group("y2_series_indices", choices=choices, selected=selected)

    def _sync_calibration_inputs(cand: Optional[ChartCandidate]) -> None:
        if not cand or cand.chart_type == "table":
            _sync_y2_series_selector([])
            return
        cal = cand.suggested_calibration or CalibrationConfig(
            plot_bounds=PlotBounds(0, max(100, cand.width), 0, max(100, cand.height))
        )
        ui.update_select("x_type", selected=cal.x_type)
        ui.update_select("resample_freq", selected=cal.resample_freq or "none")
        ui.update_text("x_start", value=cal.x_start)
        ui.update_text("x_end", value=cal.x_end)
        ui.update_numeric("y_min", value=cal.y_min)
        ui.update_numeric("y_max", value=cal.y_max)
        ui.update_checkbox("y_log", value=cal.y_log)
        ui.update_checkbox("y2_enabled", value=cal.y2_enabled)
        ui.update_numeric("y2_min", value=cal.y2_min)
        ui.update_numeric("y2_max", value=cal.y2_max)
        ui.update_select("smoothing_window", selected=str(cal.smoothing_window))
        ui.update_text("series_names_csv", value=", ".join(s.name for s in cand.raw_series))
        _sync_y2_series_selector(cand.raw_series, y2_enabled=cal.y2_enabled)

    def _load_candidates(cands: list[ChartCandidate], msgs: list[str], src_label: str) -> None:
        candidates_state.set(cands)
        status_messages.set(msgs)
        source_name.set(src_label)
        if cands:
            best = next(
                (c for c in cands if c.raw_series or (c.table_df is not None and not c.table_df.empty)),
                cands[0],
            )
            selected_cand_id.set(best.candidate_id)
            active_bounds.set(best.suggested_bounds)
            active_raw_series.set(list(best.raw_series))
            cand_choices = {c.candidate_id: c.label for c in cands}
            ui.update_select("candidate_select", choices=cand_choices, selected=best.candidate_id)
            _sync_calibration_inputs(best)
        else:
            selected_cand_id.set(None)
            active_bounds.set(None)
            active_raw_series.set([])
            ui.update_select("candidate_select", choices={"": "—"}, selected="")

    def _clear_pdf_state() -> None:
        pdf_bytes_state.set(None)
        pdf_pages_state.set([])
        current_pdf_page.set(None)
        ui.update_select("pdf_page_select", choices={"": "—"}, selected="")

    def _open_pdf_bytes(raw_bytes: bytes, filename: str) -> None:
        pdf_bytes_state.set(raw_bytes)
        pages = scan_pdf_pages(raw_bytes)
        pdf_pages_state.set(pages)
        default_page = next(
            (p["page"] for p in pages if p["images"] > 0 and p["page"] > 1),
            next((p["page"] for p in pages if p["drawings"] > 20), 1),
        )
        current_pdf_page.set(default_page)
        page_choices = {
            str(p["page"]): f"S.{p['page']}: {p['title'][:32]} (Img:{p['images']} Vec:{p['drawings']})"
            for p in pages
        }
        ui.update_select("pdf_page_select", choices=page_choices, selected=str(default_page))
        cands = extract_pdf_page_candidates(raw_bytes, default_page)
        _load_candidates(cands, [], f"PDF: {filename} (Seite {default_page})")

    @reactive.effect
    @reactive.event(input.file_upload)
    def _on_file_upload():
        files = input.file_upload()
        if not files:
            return
        file_info = files[0]
        path = Path(file_info["datapath"])
        name = file_info["name"]
        suffix = path.suffix.lower()
        raw_bytes = path.read_bytes()

        if suffix == ".pdf":
            _open_pdf_bytes(raw_bytes, name)
        elif suffix in (".svg", ".html", ".htm"):
            _clear_pdf_state()
            text = raw_bytes.decode("utf-8", errors="replace")
            cands = extract_from_markup(text, label_prefix=name)
            msgs = [] if cands else ["Keine SVG-Grafik in der hochgeladenen Datei gefunden."]
            _load_candidates(cands, msgs, f"Datei: {name}")
        elif suffix in (".har", ".json"):
            _clear_pdf_state()
            text = raw_bytes.decode("utf-8", errors="replace")
            cands = extract_from_har_or_json(text, label_prefix=name, source_type="url")
            msgs = [] if cands else ["Keine Zeitreihen oder SVG-Daten im HAR/JSON gefunden."]
            _load_candidates(cands, msgs, f"Netzwerk-Datei: {name}")
        else:
            _clear_pdf_state()
            pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            cand = parse_image_to_candidate(buf.getvalue(), candidate_id="img_1", label=name, source_type="image")
            _load_candidates([cand], list(cand.warnings), f"Bild: {name}")

    @reactive.effect
    @reactive.event(input.load_sample_pdf)
    def _on_load_sample():
        sample_path = WORKSPACE_DIR / SAMPLE_PDF_NAME
        if sample_path.exists():
            _open_pdf_bytes(sample_path.read_bytes(), SAMPLE_PDF_NAME)

    @reactive.effect
    @reactive.event(input.fetch_url_btn)
    async def _on_fetch_url():
        url = (input.url_input() or "").strip()
        use_browser = bool(input.use_browser())
        _clear_pdf_state()
        with ui.Progress(min=0, max=1) as prog:
            prog.set(0.3, message="Lade Webseite / extrahiere SVG-Grafiken...")
            cands, msgs = await extract_from_url_async(url, use_browser=use_browser)
            prog.set(1.0, message="Fertig")
        _load_candidates(cands, msgs, f"URL: {url}")

    @reactive.effect
    @reactive.event(input.parse_markup_btn)
    def _on_parse_markup():
        markup = input.markup_input() or ""
        _clear_pdf_state()
        cands = extract_from_markup(markup, label_prefix="Eingefügtes SVG")
        msgs = [] if cands else ["Kein gültiges <svg>-Element gefunden."]
        _load_candidates(cands, msgs, "Manuell eingefügtes SVG/HTML")

    @reactive.effect
    @reactive.event(input.dropped_or_pasted_data)
    def _on_dropped_or_pasted():
        payload = _safe_input(input.dropped_or_pasted_data, None)
        if not isinstance(payload, dict):
            return
        name = str(payload.get("name") or "Zwischenablage")
        kind = str(payload.get("kind") or "")
        data = str(payload.get("data") or "")
        if not data:
            return

        if kind == "svg":
            _clear_pdf_state()
            cands = extract_from_markup(data, label_prefix=name)
            msgs = [] if cands else ["Keine SVG-Grafik in den eingefügten Daten gefunden."]
            _load_candidates(cands, msgs, f"Eingefügt: {name}")
        elif kind == "json":
            _clear_pdf_state()
            cands = extract_from_har_or_json(data, label_prefix=name, source_type="url")
            msgs = [] if cands else ["Keine Zeitreihen oder SVG-Daten im JSON gefunden."]
            _load_candidates(cands, msgs, f"Eingefügt: {name}")
        elif kind in ("raster", "pdf"):
            b64_part = data.split(",", 1)[1] if "," in data else data
            try:
                raw_bytes = base64.b64decode(b64_part)
            except Exception:
                status_messages.set(["Eingefügte Bild-/PDF-Daten konnten nicht dekodiert werden."])
                return
            if kind == "pdf":
                _open_pdf_bytes(raw_bytes, name)
            else:
                _clear_pdf_state()
                pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                buf = io.BytesIO()
                pil_img.save(buf, format="PNG")
                cand = parse_image_to_candidate(
                    buf.getvalue(), candidate_id="img_1", label=name, source_type="image"
                )
                _load_candidates([cand], list(cand.warnings), f"Bild: {name}")

    @reactive.effect
    @reactive.event(input.pdf_page_select)
    def _on_pdf_page_change():
        raw_pdf = pdf_bytes_state()
        p_str = _safe_input(input.pdf_page_select, "")
        if not raw_pdf or not p_str:
            return
        page_num = int(p_str)
        if page_num == current_pdf_page():
            return
        current_pdf_page.set(page_num)
        cands = extract_pdf_page_candidates(raw_pdf, page_num)
        cur_src = source_name().split(" (Seite ")[0]
        _load_candidates(cands, [], f"{cur_src} (Seite {page_num})")

    @reactive.calc
    def current_candidate() -> Optional[ChartCandidate]:
        cands = candidates_state()
        cid = selected_cand_id()
        if not cands:
            return None
        for c in cands:
            if c.candidate_id == cid:
                return c
        return cands[0]

    @reactive.effect
    @reactive.event(input.candidate_select)
    def _on_candidate_change():
        cid = _safe_input(input.candidate_select, "")
        if not cid or cid == selected_cand_id():
            return
        cands = candidates_state()
        for c in cands:
            if c.candidate_id == cid:
                selected_cand_id.set(c.candidate_id)
                active_bounds.set(c.suggested_bounds)
                active_raw_series.set(list(c.raw_series))
                _sync_calibration_inputs(c)
                break

    @reactive.effect
    @reactive.event(input.reset_colors_btn)
    def _on_reset_colors():
        cand = current_candidate()
        if cand:
            active_bounds.set(cand.suggested_bounds)
            active_raw_series.set(list(cand.raw_series))
            _sync_calibration_inputs(cand)

    @reactive.effect
    @reactive.event(input.preview_img_click)
    def _on_preview_click():
        click = input.preview_img_click()
        cand = current_candidate()
        if not click or not cand or not cand.preview_png:
            return
        mode = _safe_input(input.click_mode, "none")
        if mode == "none":
            return

        coords = click.get("coords_img") or click
        cx = float(coords.get("x", 0.0))
        cy = float(coords.get("y", 0.0))
        bounds = active_bounds() or cand.suggested_bounds or PlotBounds(0, cand.width, 0, cand.height)

        if mode in ("tl", "br"):
            new_b = (
                PlotBounds(
                    x_min_px=min(cx, bounds.x_max_px - 10),
                    x_max_px=bounds.x_max_px,
                    y_min_px=min(cy, bounds.y_max_px - 10),
                    y_max_px=bounds.y_max_px,
                )
                if mode == "tl"
                else PlotBounds(
                    x_min_px=bounds.x_min_px,
                    x_max_px=max(cx, bounds.x_min_px + 10),
                    y_min_px=bounds.y_min_px,
                    y_max_px=max(cy, bounds.y_min_px + 10),
                )
            )
            active_bounds.set(new_b)
            if _is_raster_candidate(cand):
                re_cand = parse_image_to_candidate(
                    cand.preview_png,
                    candidate_id=cand.candidate_id,
                    label=cand.label,
                    source_type=cand.source_type,
                    custom_bounds=new_b,
                    custom_colors_hex=[s.color_hex for s in active_raw_series()] or None,
                )
                active_raw_series.set(re_cand.raw_series)
        elif mode == "pipette":
            img_rgb = load_image_rgb(cand.preview_png)
            rgb = sample_color_at_point(img_rgb, cx, cy)
            hex_col = rgb_to_hex(rgb)
            cur = list(active_raw_series())
            traced = trace_color_series(
                img_rgb,
                bounds,
                rgb,
                name=f"Serie {len(cur) + 1} ({hex_col})",
            )
            if traced.points:
                cur.append(traced)
                active_raw_series.set(cur)
                ui.update_text("series_names_csv", value=", ".join(s.name for s in cur))
                _sync_y2_series_selector(cur)

    @reactive.calc
    def effective_calibration() -> Optional[CalibrationConfig]:
        cand = current_candidate()
        if not cand or cand.chart_type == "table":
            return None
        base_cal = cand.suggested_calibration
        bounds = active_bounds() or (base_cal.plot_bounds if base_cal else PlotBounds(0, 100, 0, 100))
        y_min_val = _safe_input(input.y_min, base_cal.y_min if base_cal else 0.0)
        y_max_val = _safe_input(input.y_max, base_cal.y_max if base_cal else 100.0)
        y2_min_val = _safe_input(input.y2_min, base_cal.y2_min if base_cal else 0.0)
        y2_max_val = _safe_input(input.y2_max, base_cal.y2_max if base_cal else 100.0)

        return CalibrationConfig(
            plot_bounds=bounds,
            x_type=_safe_input(input.x_type, base_cal.x_type if base_cal else "numeric"),
            x_start=str(_safe_input(input.x_start, base_cal.x_start if base_cal else "0")),
            x_end=str(_safe_input(input.x_end, base_cal.x_end if base_cal else "100")),
            y_min=float(y_min_val if y_min_val is not None else 0.0),
            y_max=float(y_max_val if y_max_val is not None else 100.0),
            y_log=bool(_safe_input(input.y_log, False)),
            y2_enabled=bool(_safe_input(input.y2_enabled, False)),
            y2_min=float(y2_min_val if y2_min_val is not None else 0.0),
            y2_max=float(y2_max_val if y2_max_val is not None else 100.0),
            resample_freq=str(_safe_input(input.resample_freq, "none")),
            smoothing_window=int(_safe_input(input.smoothing_window, "0")),
            y_inverted=base_cal.y_inverted if base_cal else True,
        )

    @reactive.calc
    def named_raw_series() -> list[RawSeries]:
        series = list(active_raw_series())
        names_raw = str(_safe_input(input.series_names_csv, "")).strip()
        custom_names = [n.strip() for n in names_raw.split(",") if n.strip()] if names_raw else []
        y2_on = bool(_safe_input(input.y2_enabled, False))
        selected_y2 = _safe_input(input.y2_series_indices, None)

        renamed: list[RawSeries] = []
        for idx, rs in enumerate(series):
            nm = custom_names[idx] if idx < len(custom_names) else rs.name
            if not y2_on:
                y_ax = "primary"
            elif selected_y2 is not None:
                y_ax = "secondary" if str(idx) in selected_y2 else "primary"
            else:
                y_ax = rs.y_axis
            renamed.append(
                RawSeries(
                    name=nm,
                    color_hex=rs.color_hex,
                    points=rs.points,
                    categories=rs.categories,
                    y_axis=y_ax,  # type: ignore[arg-type]
                    is_bar=rs.is_bar,
                    is_scatter=rs.is_scatter,
                    is_horizontal=rs.is_horizontal,
                    is_stacked=rs.is_stacked,
                )
            )
        return renamed

    @reactive.calc
    def extracted_result() -> tuple[pd.DataFrame, list[str]]:
        cand = current_candidate()
        if not cand:
            return pd.DataFrame(), []
        if cand.chart_type == "table":
            df = cand.table_df if cand.table_df is not None else pd.DataFrame()
            return df, list(cand.warnings)
        cal = effective_calibration()
        if cal is None:
            return pd.DataFrame(), list(cand.warnings)
        df, cal_warns = calibrate_series(named_raw_series(), cal)
        return df, list(cand.warnings) + cal_warns

    @render.ui
    def status_banner():
        msgs = list(status_messages())
        _, cal_warns = extracted_result()
        all_warns = list(dict.fromkeys(msgs + cal_warns))
        cand = current_candidate()

        badges = [ui.span(f"Quelle: {source_name()}", class_="badge bg-secondary me-2")]
        if cand and cand.ocr_ticks:
            xt = cand.ocr_ticks.get("x_ticks", [])
            yt = cand.ocr_ticks.get("y_ticks", [])
            if xt or yt:
                r2_parts = []
                if "r2_x" in cand.ocr_ticks:
                    r2_parts.append(f"R²x={cand.ocr_ticks['r2_x']:.4f}")
                if "r2_y" in cand.ocr_ticks:
                    r2_parts.append(f"R²y={cand.ocr_ticks['r2_y']:.4f}")
                r2_suffix = f" ({', '.join(r2_parts)})" if r2_parts else ""
                badges.append(
                    ui.span(
                        f"Erkannte Achsen-Ticks · X: {len(xt)}, Y: {len(yt)}{r2_suffix}",
                        class_="badge bg-info text-dark me-2",
                    )
                )

        alert_box = (
            ui.div(
                *[ui.div(w) for w in all_warns],
                class_="alert alert-warning py-2 px-3 mt-2 mb-2 small",
            )
            if all_warns
            else ui.div()
        )
        return ui.div(ui.div(*badges, class_="mb-1"), alert_box)

    @render.ui
    def preview_hint_ui():
        cand = current_candidate()
        if not cand:
            return ui.p("Wähle links eine Datei oder URL aus, um zu starten.", class_="text-muted")
        if cand.chart_type == "table":
            return ui.p(
                "Strukturierte Tabelle bzw. API-Datenreihe erkannt. Prüfe die Werte im Tab 'Datentabelle' oder lade sie direkt herunter.",
                class_="small text-muted mb-2",
            )
        return ui.p(
            "Grün = erkannter Plot-Bereich, Punkte = extrahierte Kurvenwerte. "
            "Nutze links den Klick-Modus, um Plot-Ecken oder Kurvenfarben per Mausklick anzupassen.",
            class_="small text-muted mb-2",
        )

    @render.image(delete_file=True)
    def preview_img():
        cand = current_candidate()
        if not cand or not cand.preview_png:
            # Render 1x1 white placeholder
            buf = io.BytesIO()
            Image.new("RGB", (600, 120), (248, 249, 250)).save(buf, format="PNG")
            img_bytes = buf.getvalue()
        elif cand.chart_type == "table":
            img_bytes = cand.preview_png
        else:
            img_bytes = render_overlay_png(cand.preview_png, active_bounds(), named_raw_series())

        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tmp.write(img_bytes)
        tmp.close()
        return {"src": tmp.name, "alt": "Grafik-Vorschau", "style": "max-width: 100%; height: auto;"}

    @render.ui
    def bounds_summary_ui():
        b = active_bounds()
        if not b:
            return ui.div()
        return ui.p(
            f"Aktive Plot-Box (px): X=[{b.x_min_px:.0f}, {b.x_max_px:.0f}], Y=[{b.y_min_px:.0f}, {b.y_max_px:.0f}]",
            class_="small text-muted mt-2 mb-0",
        )

    @render_widget
    def reconstructed_plot():
        df, _ = extracted_result()
        cand = current_candidate()
        title = cand.label if cand else "Rekonstruierte Datenreihen"
        is_bar = bool(cand and cand.chart_type == "bar")
        return build_plotly_figure(df, named_raw_series(), title=title, is_bar=is_bar)

    @render.data_frame
    def data_table():
        df, _ = extracted_result()
        return render.DataGrid(df, filters=True, width="100%")

    @render.download(filename="extrahierte_daten.csv")
    def download_csv():
        df, _ = extracted_result()
        sep = _safe_input(input.csv_sep, ";")
        dec = _safe_input(input.csv_decimal, ",")
        fmt = _safe_input(input.export_date_fmt, "%Y-%m-%d")
        yield export_csv_bytes(df, sep=sep, decimal=dec, date_format=fmt)

    @render.download(filename="extrahierte_daten.xlsx")
    def download_xlsx():
        df, _ = extracted_result()
        fmt = _safe_input(input.export_date_fmt, "%Y-%m-%d")
        xl_fmt = "DD.MM.YYYY" if fmt == "%d.%m.%Y" else "YYYY-MM-DD"
        cal = effective_calibration()
        meta = {
            "Quelle": source_name(),
            "Objekt": current_candidate().label if current_candidate() else "-",
            "Kalibrierung": str(cal.to_dict()) if cal else "Tabellen-Extraktion",
        }
        yield export_excel_bytes(df, metadata=meta, date_format=xl_fmt)


app = App(build_app_ui(WORKSPACE_DIR), server)
