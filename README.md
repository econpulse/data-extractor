# Daten-Extraktor (Shiny for Python)

Interaktives Shiny-Dashboard zur Extraktion von Zeitreihen, Grafiken und Tabellen aus **PDF-Dokumenten**, **Rasterbildern** (PNG/JPG/WebP) sowie **Webseiten / SVG-Grafiken** mit Export als **CSV** und **Excel (`.xlsx`)**.

## Funktionen
- **PDF-Extraktion (`PyMuPDF`)**:
  - Eingebettete Rastergrafiken (inkl. Kontext-/Datumsbereichs-Erkennung und Achsen-OCR via `RapidOCR`)
  - Native PDF-Vektorcharts (Linien-, Kurven- und Balkendiagramme)
  - PDF-Tabellen (inkl. Zusammenführung mehrzeiliger Tabellenfragmente)
- **Bild-Extraktion (`OpenCV` + `RapidOCR`)**:
  - Automatische Plot-Bereichs- und Farberkennung
  - Interaktive Klick-Kalibrierung im Dashboard (Plot-Ecken setzen & Kurvenfarben per Pipette hinzufügen)
- **Webseiten- & SVG-Extraktion (`Playwright` + `svgpathtools`)**:
  - Browser-Rendering für JS-generierte Grafiken (inkl. direkter Highcharts-Datenauslesung sowie CSS-aufgelöster DOM-`<svg>`-Geometrie)
  - Direkter Fallback für kopiertes `<svg>`/`<html>`-Markup oder hochgeladene `.svg`-Dateien (z. B. bei HTTP-403-Bot-Schutz)
- **Export**: CSV (`;` oder `,` Trennzeichen, UTF-8-BOM) und formatierte Excel-Arbeitsmappe (`.xlsx`) mit Daten- und Metadatenblatt.

## Starten

```powershell
.\.venv\Scripts\python.exe -m shiny run app.py --port 8000
```

Anschließend im Browser `http://127.0.0.1:8000` öffnen.

## Tests ausführen

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
