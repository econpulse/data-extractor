"""Image calibration overlays and interactive Plotly reconstruction charts."""

from __future__ import annotations

import io
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image

from core.models import PlotBounds, RawSeries
from extractors.image_extractor import hex_to_rgb


def render_overlay_png(
    preview_png: bytes,
    bounds: Optional[PlotBounds],
    raw_series: list[RawSeries],
) -> bytes:
    """Draw plot bounding box and traced/extracted sample points onto preview PNG."""
    img = Image.open(io.BytesIO(preview_png)).convert("RGB")
    arr = np.array(img)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    h, w = bgr.shape[:2]
    thickness = max(2, min(4, w // 450))

    if bounds is not None:
        x0 = max(0, min(w - 1, int(round(bounds.x_min_px))))
        x1 = max(0, min(w - 1, int(round(bounds.x_max_px))))
        y0 = max(0, min(h - 1, int(round(bounds.y_min_px))))
        y1 = max(0, min(h - 1, int(round(bounds.y_max_px))))
        cv2.rectangle(bgr, (x0, y0), (x1, y1), (0, 175, 65), thickness)
        # Corner markers
        r = max(5, thickness * 2)
        cv2.circle(bgr, (x0, y0), r, (0, 220, 80), -1)
        cv2.circle(bgr, (x1, y1), r, (0, 220, 80), -1)

    for rs in raw_series:
        if not rs.points:
            continue
        rgb = hex_to_rgb(rs.color_hex) if rs.color_hex.startswith("#") else (200, 30, 30)
        col_bgr = (rgb[2], rgb[1], rgb[0])
        pts = rs.points
        # Downsample overlay markers if huge so the chart remains legible
        step = max(1, len(pts) // 90)
        for px, py in pts[::step]:
            ix, iy = int(round(px)), int(round(py))
            if 0 <= ix < w and 0 <= iy < h:
                cv2.circle(bgr, (ix, iy), max(3, thickness + 1), (255, 255, 255), -1)
                cv2.circle(bgr, (ix, iy), max(2, thickness), col_bgr, -1)

    out_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    out_pil = Image.fromarray(out_rgb)
    buf = io.BytesIO()
    out_pil.save(buf, format="PNG")
    return buf.getvalue()


def build_plotly_figure(
    df: pd.DataFrame,
    raw_series: list[RawSeries],
    title: str = "Rekonstruierte Datenreihen",
    is_bar: bool = False,
) -> go.Figure:
    """Create an interactive Plotly chart from the calibrated DataFrame."""
    fig = go.Figure()
    if df is None or df.empty or len(df.columns) < 2:
        fig.update_layout(
            title="Keine darstellbaren Datenreihen",
            template="plotly_white",
            height=460,
        )
        return fig

    x_col = df.columns[0]
    x_vals = df[x_col]
    if pd.api.types.is_datetime64_any_dtype(x_vals):
        x_vals = x_vals.dt.strftime("%Y-%m-%d")
    series_by_name = {rs.name: rs for rs in raw_series}

    has_secondary = any(rs.y_axis == "secondary" for rs in raw_series)
    has_horizontal = any(rs.is_horizontal for rs in raw_series)
    has_stacked = any(rs.is_stacked for rs in raw_series)
    for idx, col in enumerate(df.columns[1:]):
        rs = series_by_name.get(str(col))
        if rs is None and idx < len(raw_series):
            rs = raw_series[idx]
        color = rs.color_hex if rs else None
        yaxis_ref = "y2" if (rs is not None and rs.y_axis == "secondary") else "y"
        if rs is not None and rs.is_scatter:
            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=df[col],
                    mode="markers",
                    name=str(col),
                    marker=dict(size=7, color=color) if color else dict(size=7),
                    yaxis=yaxis_ref,
                )
            )
        elif (rs is not None and rs.is_bar) or (rs is None and is_bar):
            if rs is not None and rs.is_horizontal:
                fig.add_trace(
                    go.Bar(
                        x=df[col],
                        y=x_vals,
                        orientation="h",
                        name=str(col),
                        marker_color=color,
                        yaxis=yaxis_ref,
                    )
                )
            else:
                fig.add_trace(
                    go.Bar(
                        x=x_vals,
                        y=df[col],
                        name=str(col),
                        marker_color=color,
                        yaxis=yaxis_ref,
                    )
                )
        else:
            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=df[col],
                    mode="lines+markers",
                    name=str(col),
                    line=dict(color=color, width=2) if color else dict(width=2),
                    marker=dict(size=4),
                    connectgaps=True,
                    yaxis=yaxis_ref,
                )
            )

    layout_kwargs: dict = dict(
        title=title,
        xaxis_title="Wert" if has_horizontal else str(x_col),
        yaxis_title=str(x_col) if has_horizontal else ("Wert (Links)" if has_secondary else "Wert"),
        template="plotly_white",
        hovermode="y unified" if has_horizontal else "x unified",
        height=480,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=50, r=50 if has_secondary else 30, t=70, b=50),
    )
    if has_horizontal:
        layout_kwargs["yaxis"] = dict(autorange="reversed")
    if has_stacked:
        layout_kwargs["barmode"] = "relative"
    if has_secondary:
        layout_kwargs["yaxis2"] = dict(
            title="Wert (Rechts)",
            overlaying="y",
            side="right",
            showgrid=False,
        )
    fig.update_layout(**layout_kwargs)
    return fig
