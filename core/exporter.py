"""Export utilities for CSV and formatted Excel (.xlsx) downloads."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any, Optional

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


def export_csv_bytes(
    df: pd.DataFrame,
    sep: str = ";",
    decimal: str = ",",
    date_format: str = "%Y-%m-%d",
) -> bytes:
    """Serialize a DataFrame to CSV bytes (UTF-8 with BOM for Excel DACH compatibility)."""
    if df is None or df.empty:
        return b""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = pd.to_datetime(out[col]).dt.strftime(date_format)
    csv_text = out.to_csv(index=False, sep=sep, decimal=decimal)
    encoding = "utf-8-sig" if sep == ";" else "utf-8"
    return csv_text.encode(encoding)


def export_excel_bytes(
    df: pd.DataFrame,
    metadata: Optional[dict[str, Any]] = None,
    date_format: str = "YYYY-MM-DD",
) -> bytes:
    """Create a formatted multi-sheet Excel (.xlsx) workbook with data and metadata."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Datenreihen"

    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")

    if df is None or df.empty:
        ws.append(["Keine Daten vorhanden"])
    else:
        headers = [str(c) for c in df.columns]
        ws.append(headers)
        for col_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=1, column=col_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")

        is_dt_col = [pd.api.types.is_datetime64_any_dtype(df[c]) for c in df.columns]

        for row_idx, row in enumerate(df.itertuples(index=False, name=None), start=2):
            for col_idx, val in enumerate(row, start=1):
                if pd.isna(val):
                    ws.cell(row=row_idx, column=col_idx, value=None)
                elif is_dt_col[col_idx - 1]:
                    dt_val = pd.Timestamp(val).to_pydatetime()
                    cell = ws.cell(row=row_idx, column=col_idx, value=dt_val)
                    cell.number_format = date_format
                elif isinstance(val, (int, float)):
                    cell = ws.cell(row=row_idx, column=col_idx, value=float(val))
                    cell.number_format = "#,##0.00##"
                else:
                    ws.cell(row=row_idx, column=col_idx, value=str(val))

        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{len(df) + 1}"

        # Auto-fit column widths
        for col_idx, header in enumerate(headers, start=1):
            max_len = len(header)
            for row_idx in range(2, min(len(df) + 2, 200)):
                v = ws.cell(row=row_idx, column=col_idx).value
                if v is not None:
                    max_len = max(max_len, len(str(v)[:24]))
            ws.column_dimensions[get_column_letter(col_idx)].width = min(max_len + 4, 42)

    # Metadata sheet
    ws_meta = wb.create_sheet(title="Metadaten")
    ws_meta.append(["Eigenschaft", "Wert"])
    for col_idx in (1, 2):
        cell = ws_meta.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font

    meta_items: dict[str, Any] = {
        "Export-Zeitpunkt": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    if metadata:
        meta_items.update(metadata)

    for k, v in meta_items.items():
        ws_meta.append([str(k), str(v)])

    ws_meta.column_dimensions["A"].width = 28
    ws_meta.column_dimensions["B"].width = 70

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
