"""Unit tests for calibration, locale parsing, and CSV/Excel export."""

from __future__ import annotations

import io

import openpyxl
import pandas as pd

from core.calibration import (
    calibrate_series,
    extract_date_range_from_text,
    parse_flexible_date,
    parse_locale_number,
    resolve_date_tick_sequence,
)
from core.exporter import export_csv_bytes, export_excel_bytes
from core.models import CalibrationConfig, PlotBounds, RawSeries


def test_parse_locale_number():
    assert parse_locale_number("-20%") == -20.0
    assert parse_locale_number("1'234.50") == 1234.5
    assert parse_locale_number("1.234,50") == 1234.5
    assert parse_locale_number("CHF 149.80") == 149.8
    assert parse_locale_number("−12,5%") == -12.5
    assert parse_locale_number("10k") == 10000.0
    assert parse_locale_number("-2.5k") == -2500.0
    assert parse_locale_number("1,5 Mio.") == 1500000.0
    assert parse_locale_number("500 bps") == 500.0
    assert parse_locale_number("-25ppt") == -25.0
    assert parse_locale_number("+15ppt") == 15.0
    assert parse_locale_number("") is None


def test_parse_flexible_date_and_range():
    assert parse_flexible_date("30.11.2026") == pd.Timestamp("2026-11-30")
    assert parse_flexible_date("1. Januar 2003") == pd.Timestamp("2003-01-01")
    assert parse_flexible_date("Q3 2025") == pd.Timestamp("2025-07-01")
    assert parse_flexible_date("Jan '24") == pd.Timestamp("2024-01-01")
    assert parse_flexible_date("15. Okt. '23") == pd.Timestamp("2023-10-15")
    assert parse_flexible_date("Oct-26") == pd.Timestamp("2026-10-01")
    assert parse_flexible_date("'02") == pd.Timestamp("2002-01-01")
    assert parse_flexible_date("'99") == pd.Timestamp("1999-01-01")
    seq = resolve_date_tick_sequence(
        [(10.0, "Nov"), (60.0, "Dez"), (110.0, "2025"), (160.0, "Feb")]
    )
    assert [ts.strftime("%Y-%m-%d") for _, ts in seq] == [
        "2024-11-01",
        "2024-12-01",
        "2025-01-01",
        "2025-02-01",
    ]
    d1, d2 = extract_date_range_from_text(
        "Entwicklung der Agios 1. Januar 2003 bis 30. November 2026"
    )
    assert d1 == "2003-01-01"
    assert d2 == "2026-11-30"


def test_calibrate_series_and_exports():
    bounds = PlotBounds(x_min_px=100, x_max_px=500, y_min_px=50, y_max_px=250)
    cal = CalibrationConfig(
        plot_bounds=bounds,
        x_type="date",
        x_start="2024-01-01",
        x_end="2024-12-31",
        y_min=0.0,
        y_max=100.0,
        y_inverted=True,
    )
    rs = RawSeries(
        name="Zins A",
        color_hex="#c00000",
        points=[(100, 250), (300, 150), (500, 50)],
    )
    df, warns = calibrate_series([rs], cal)
    assert not warns
    assert list(df.columns) == ["Datum", "Zins A"]
    assert round(float(df["Zins A"].iloc[0]), 2) == 0.0
    assert round(float(df["Zins A"].iloc[1]), 2) == 50.0
    assert round(float(df["Zins A"].iloc[2]), 2) == 100.0

    csv_bytes = export_csv_bytes(df, sep=";", decimal=",")
    csv_text = csv_bytes.decode("utf-8-sig")
    assert "Datum;Zins A" in csv_text
    assert "50,0" in csv_text

    xlsx_bytes = export_excel_bytes(df, metadata={"Quelle": "UnitTest"})
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    assert wb.sheetnames == ["Datenreihen", "Metadaten"]
    ws = wb["Datenreihen"]
    assert ws["A1"].value == "Datum"
    assert ws["B1"].value == "Zins A"
    assert ws["B4"].value == 100.0
