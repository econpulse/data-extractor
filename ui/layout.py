"""Shiny UI layout definition for the Daten-Extraktor dashboard."""

from __future__ import annotations

from pathlib import Path

from shiny import ui
from shinywidgets import output_widget

SAMPLE_PDF_NAME = "20261202 UBS - Schweizer indirekte Immobilienanlagen.pdf"


def build_app_ui(workspace_dir: Path) -> ui.Tag:
    has_sample_pdf = (workspace_dir / SAMPLE_PDF_NAME).exists()

    sample_btn = (
        ui.input_action_button(
            "load_sample_pdf",
            "Beispiel-PDF laden (UBS)",
            class_="btn-outline-secondary btn-sm w-100 mt-1 mb-2",
        )
        if has_sample_pdf
        else ui.div()
    )

    sidebar = ui.sidebar(
        ui.h5("1. Datenquelle"),
        ui.navset_pill(
            ui.nav_panel(
                "Datei / PDF / Bild",
                ui.div(
                    ui.input_file(
                        "file_upload",
                        "PDF, Bild, SVG oder Netzwerk-Export (HAR/JSON)",
                        accept=[".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".svg", ".html", ".har", ".json"],
                        multiple=False,
                        button_label="Durchsuchen...",
                        placeholder="Keine Datei ausgewählt",
                    ),
                    ui.div(
                        ui.div(
                            "Bild, SVG oder PDF hierher ziehen oder mit Strg+V einfügen",
                            class_="small fw-semibold text-secondary mb-1",
                        ),
                        ui.tags.button(
                            "Aus Zwischenablage einfügen",
                            id="paste_clipboard_btn",
                            type="button",
                            class_="btn btn-outline-primary btn-sm w-100",
                        ),
                        id="drop_paste_zone",
                        tabindex="0",
                        class_="p-2 mb-2 text-center rounded",
                        style=(
                            "border: 2px dashed #adb5bd; background: #f8f9fa; "
                            "cursor: pointer; transition: border-color 0.15s, background 0.15s;"
                        ),
                    ),
                    sample_btn,
                    class_="pt-2",
                ),
            ),
            ui.nav_panel(
                "Webseite / URL",
                ui.div(
                    ui.input_text(
                        "url_input",
                        "Webseiten- oder SVG-URL",
                        value="https://www.comparis.ch/hypotheken/zinssatz/zinsentwicklung",
                        placeholder="https://...",
                    ),
                    ui.input_switch(
                        "use_browser",
                        "Browser-Rendering (Playwright)",
                        value=True,
                    ),
                    ui.input_action_button(
                        "fetch_url_btn",
                        "URL laden & analysieren",
                        class_="btn-primary w-100 mb-2",
                    ),
                    ui.accordion(
                        ui.accordion_panel(
                            "Fallback: SVG / HTML / JSON direkt einfügen",
                            ui.input_text_area(
                                "markup_input",
                                "Kopiertes <svg>, HTML oder JSON-Netzwerkantwort",
                                rows=4,
                                placeholder="<svg ...> oder { \"series\": ... }",
                            ),
                            ui.input_action_button(
                                "parse_markup_btn",
                                "SVG / HTML / JSON auswerten",
                                class_="btn-outline-primary btn-sm w-100",
                            ),
                        ),
                        open=False,
                    ),
                    class_="pt-2",
                ),
            ),
            id="source_tabs",
        ),
        ui.hr(),
        ui.h5("2. Auswahl"),
        ui.input_select("pdf_page_select", "PDF-Seite", choices={"": "—"}),
        ui.input_select("candidate_select", "Erkanntes Objekt / Grafik", choices={"": "—"}),
        ui.hr(),
        ui.h5("3. Kalibrierung & Achsen-Mapping"),
        ui.input_radio_buttons(
            "click_mode",
            "Klick-Aktion im Vorschaubild",
            choices={
                "none": "Aus",
                "tl": "Ecke oben-links setzen (Xmin, Ymax)",
                "br": "Ecke unten-rechts setzen (Xmax, Ymin)",
                "pipette": "Kurvenfarbe per Klick hinzufügen",
            },
            selected="none",
        ),
        ui.layout_columns(
            ui.input_select(
                "x_type",
                "X-Achse Typ",
                choices={"date": "Datum", "numeric": "Numerisch", "category": "Kategorie"},
                selected="numeric",
            ),
            ui.input_select(
                "resample_freq",
                "Resampling / Frequenz",
                choices={
                    "none": "Original",
                    "D": "Täglich",
                    "W": "Wöchentlich",
                    "ME": "Monatlich",
                    "QE": "Quartal",
                    "YE": "Jährlich",
                },
                selected="none",
            ),
            col_widths=[6, 6],
        ),
        ui.layout_columns(
            ui.input_text("x_start", "X Start", value="0"),
            ui.input_text("x_end", "X Ende", value="100"),
            col_widths=[6, 6],
        ),
        ui.layout_columns(
            ui.input_numeric("y_min", "Y Min", value=0.0),
            ui.input_numeric("y_max", "Y Max", value=100.0),
            col_widths=[6, 6],
        ),
        ui.input_checkbox("y_log", "Logarithmische Y-Achse", value=False),
        ui.input_checkbox("y2_enabled", "Sekundäre Y-Achse (rechts)", value=False),
        ui.panel_conditional(
            "input.y2_enabled",
            ui.layout_columns(
                ui.input_numeric("y2_min", "Y2 Min", value=0.0),
                ui.input_numeric("y2_max", "Y2 Max", value=100.0),
                col_widths=[6, 6],
            ),
            ui.input_checkbox_group(
                "y2_series_indices",
                "Serien auf rechter Y-Achse (Y2)",
                choices={},
                selected=[],
            ),
        ),
        ui.input_select(
            "smoothing_window",
            "Glättung (Rauschfilter)",
            choices={"0": "Aus", "3": "Leicht (3)", "5": "Mittel (5)", "9": "Stark (9)"},
            selected="0",
        ),
        ui.input_text("series_names_csv", "Seriennamen (kommagetrennt)", value=""),
        ui.input_action_button(
            "reset_colors_btn",
            "Auto-Kalibrierung / Farben zurücksetzen",
            class_="btn-outline-secondary btn-sm w-100 mt-1",
        ),
        width=390,
        open="always",
    )

    main_tabs = ui.navset_card_tab(
        ui.nav_panel(
            "Vorschau & Kalibrierung",
            ui.output_ui("preview_hint_ui"),
            ui.div(
                ui.output_image("preview_img", width="100%", height="auto", click=True),
                style="max-height: 680px; overflow: auto; border: 1px solid #dee2e6; border-radius: 6px; background: #fafafa;",
            ),
            ui.output_ui("bounds_summary_ui"),
        ),
        ui.nav_panel(
            "Rekonstruierter Plot",
            output_widget("reconstructed_plot"),
        ),
        ui.nav_panel(
            "Datentabelle",
            ui.output_data_frame("data_table"),
        ),
        ui.nav_panel(
            "Export (CSV / Excel)",
            ui.card(
                ui.card_header("Export-Einstellungen & Download"),
                ui.layout_columns(
                    ui.input_select(
                        "csv_sep",
                        "CSV-Trennzeichen",
                        choices={";": "Semikolon (;) – Excel DACH", ",": "Komma (,) – Standard"},
                        selected=";",
                    ),
                    ui.input_select(
                        "csv_decimal",
                        "CSV-Dezimaltrennzeichen",
                        choices={",": "Komma (,)", ".": "Punkt (.)"},
                        selected=",",
                    ),
                    ui.input_select(
                        "export_date_fmt",
                        "Datumsformat",
                        choices={"%Y-%m-%d": "ISO (YYYY-MM-DD)", "%d.%m.%Y": "CH/DE (DD.MM.YYYY)"},
                        selected="%Y-%m-%d",
                    ),
                    col_widths=[4, 4, 4],
                ),
                ui.div(
                    ui.download_button(
                        "download_csv",
                        "CSV herunterladen (.csv)",
                        class_="btn-primary me-2",
                    ),
                    ui.download_button(
                        "download_xlsx",
                        "Excel herunterladen (.xlsx)",
                        class_="btn-success",
                    ),
                    class_="mt-3",
                ),
            ),
        ),
        id="main_tabs",
    )

    drop_paste_script = ui.tags.script(
        """
        (function() {
          function sendPayload(name, kind, data) {
            if (window.Shiny && Shiny.setInputValue) {
              Shiny.setInputValue('dropped_or_pasted_data', {
                name: name || 'Zwischenablage',
                kind: kind,
                data: data,
                ts: Date.now()
              }, {priority: 'event'});
            }
          }

          function handleFile(file) {
            if (!file) return;
            var name = file.name || 'Datei';
            var lower = name.toLowerCase();
            if (file.type === 'image/svg+xml' || lower.endsWith('.svg') || lower.endsWith('.html') || lower.endsWith('.htm')) {
              var rText = new FileReader();
              rText.onload = function(ev) { sendPayload(name, 'svg', ev.target.result); };
              rText.readAsText(file);
            } else if (lower.endsWith('.har') || lower.endsWith('.json')) {
              var rJson = new FileReader();
              rJson.onload = function(ev) { sendPayload(name, 'json', ev.target.result); };
              rJson.readAsText(file);
            } else if (file.type === 'application/pdf' || lower.endsWith('.pdf')) {
              var rPdf = new FileReader();
              rPdf.onload = function(ev) { sendPayload(name, 'pdf', ev.target.result); };
              rPdf.readAsDataURL(file);
            } else if (file.type.startsWith('image/') || /\\.(png|jpe?g|webp|bmp|gif|tiff?)$/i.test(lower)) {
              var rImg = new FileReader();
              rImg.onload = function(ev) { sendPayload(name, 'raster', ev.target.result); };
              rImg.readAsDataURL(file);
            }
          }

          function handleClipboardItems(items, fallbackText) {
            if (items && items.length) {
              for (var i = 0; i < items.length; i++) {
                var it = items[i];
                if (it.type === 'image/svg+xml') {
                  var svgFile = it.getAsFile();
                  if (svgFile) {
                    svgFile.text().then(function(txt) { sendPayload('Zwischenablage.svg', 'svg', txt); });
                    return true;
                  }
                }
                if (it.type && it.type.startsWith('image/')) {
                  var imgFile = it.getAsFile();
                  if (imgFile) {
                    handleFile(new File([imgFile], 'Zwischenablage.png', {type: imgFile.type}));
                    return true;
                  }
                }
              }
            }
            if (fallbackText && fallbackText.indexOf('<svg') !== -1) {
              sendPayload('Zwischenablage.svg', 'svg', fallbackText);
              return true;
            }
            return false;
          }

          document.addEventListener('DOMContentLoaded', function() {
            var zone = document.getElementById('drop_paste_zone');
            var btn = document.getElementById('paste_clipboard_btn');

            function setDragState(active) {
              if (!zone) return;
              zone.style.borderColor = active ? '#0d6efd' : '#adb5bd';
              zone.style.background = active ? '#e7f1ff' : '#f8f9fa';
            }

            // Global drag & drop on the drop zone (and prevent browser opening dropped files anywhere)
            document.addEventListener('dragover', function(e) { e.preventDefault(); });
            document.addEventListener('drop', function(e) {
              if (e.target && zone && zone.contains(e.target)) return;
              if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
                e.preventDefault();
                handleFile(e.dataTransfer.files[0]);
              }
            });

            if (zone) {
              zone.addEventListener('dragenter', function(e) { e.preventDefault(); setDragState(true); });
              zone.addEventListener('dragover', function(e) { e.preventDefault(); setDragState(true); });
              zone.addEventListener('dragleave', function(e) { e.preventDefault(); setDragState(false); });
              zone.addEventListener('drop', function(e) {
                e.preventDefault();
                setDragState(false);
                if (e.dataTransfer.files && e.dataTransfer.files.length) {
                  handleFile(e.dataTransfer.files[0]);
                  return;
                }
                var txt = e.dataTransfer.getData('text/plain') || e.dataTransfer.getData('text/html') || '';
                if (txt.indexOf('<svg') !== -1) {
                  sendPayload('DragDrop.svg', 'svg', txt);
                }
              });
            }

            // Global Ctrl+V paste when not typing inside a text field
            document.addEventListener('paste', function(e) {
              var tag = (document.activeElement && document.activeElement.tagName || '').toLowerCase();
              if (tag === 'textarea' || (tag === 'input' && document.activeElement.type === 'text')) {
                return;
              }
              var cd = e.clipboardData;
              if (!cd) return;
              var txt = cd.getData('text/plain') || cd.getData('text/html') || '';
              if (handleClipboardItems(cd.items, txt)) {
                e.preventDefault();
              }
            });

            if (btn) {
              btn.addEventListener('click', async function() {
                try {
                  if (navigator.clipboard && navigator.clipboard.read) {
                    var clipItems = await navigator.clipboard.read();
                    for (var i = 0; i < clipItems.length; i++) {
                      var ci = clipItems[i];
                      if (ci.types.indexOf('image/svg+xml') !== -1) {
                        var sb = await ci.getType('image/svg+xml');
                        sendPayload('Zwischenablage.svg', 'svg', await sb.text());
                        return;
                      }
                      var imgType = ci.types.find(function(t) { return t.startsWith('image/'); });
                      if (imgType) {
                        var ib = await ci.getType(imgType);
                        handleFile(new File([ib], 'Zwischenablage.png', {type: imgType}));
                        return;
                      }
                      if (ci.types.indexOf('text/plain') !== -1) {
                        var tb = await ci.getType('text/plain');
                        var tStr = await tb.text();
                        if (tStr.indexOf('<svg') !== -1) {
                          sendPayload('Zwischenablage.svg', 'svg', tStr);
                          return;
                        }
                      }
                    }
                  } else if (navigator.clipboard && navigator.clipboard.readText) {
                    var clipTxt = await navigator.clipboard.readText();
                    if (clipTxt && clipTxt.indexOf('<svg') !== -1) {
                      sendPayload('Zwischenablage.svg', 'svg', clipTxt);
                      return;
                    }
                  }
                  alert('Kein Bild oder <svg> in der Zwischenablage gefunden (Tipp: direkt Strg+V drücken).');
                } catch (err) {
                  alert('Zwischenablage-Zugriff blockiert – bitte direkt Strg+V drücken.');
                }
              });
            }
          });
        })();
        """
    )

    return ui.page_sidebar(
        sidebar,
        ui.output_ui("status_banner"),
        main_tabs,
        drop_paste_script,
        title="Daten-Extraktor · Grafiken, PDF & Web/SVG → CSV/Excel",
        fillable=False,
    )
