"""Data models shared across extractors, calibration, UI, and export."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

SourceType = Literal["pdf", "image", "svg", "url"]
AxisType = Literal["date", "numeric", "category"]
ChartType = Literal["line", "bar", "scatter", "table", "auto"]


@dataclass
class PlotBounds:
    """Pixel or native coordinate bounding box of the plot area.

    In image/pixel coordinates, ``y_min_px`` is the top edge (smaller Y) and
    ``y_max_px`` is the bottom edge (larger Y).
    """

    x_min_px: float
    x_max_px: float
    y_min_px: float
    y_max_px: float

    @property
    def width(self) -> float:
        return max(1.0, self.x_max_px - self.x_min_px)

    @property
    def height(self) -> float:
        return max(1.0, self.y_max_px - self.y_min_px)

    def to_dict(self) -> dict[str, float]:
        return {
            "x_min_px": float(self.x_min_px),
            "x_max_px": float(self.x_max_px),
            "y_min_px": float(self.y_min_px),
            "y_max_px": float(self.y_max_px),
        }


@dataclass
class SeriesSpec:
    """User-configurable metadata for a single extracted series."""

    name: str
    color_hex: str = "#c00000"
    y_axis: Literal["primary", "secondary"] = "primary"
    enabled: bool = True


@dataclass
class RawSeries:
    """Raw uncalibrated series coordinates in preview pixel space (or SVG/PDF space)."""

    name: str
    color_hex: str
    points: list[tuple[float, float]] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    y_axis: Literal["primary", "secondary"] = "primary"
    is_bar: bool = False
    is_scatter: bool = False
    is_horizontal: bool = False
    is_stacked: bool = False


@dataclass
class CalibrationConfig:
    """Axis mapping and post-processing configuration."""

    plot_bounds: PlotBounds
    x_type: AxisType = "numeric"
    x_start: str = "0"
    x_end: str = "100"
    y_min: float = 0.0
    y_max: float = 100.0
    y_log: bool = False
    y2_enabled: bool = False
    y2_min: float = 0.0
    y2_max: float = 100.0
    resample_freq: str = "none"
    smoothing_window: int = 0
    y_inverted: bool = True  # True when Y pixels increase downward (images/SVG/PDF top-down)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plot_bounds": self.plot_bounds.to_dict(),
            "x_type": self.x_type,
            "x_start": self.x_start,
            "x_end": self.x_end,
            "y_min": self.y_min,
            "y_max": self.y_max,
            "y_log": self.y_log,
            "y2_enabled": self.y2_enabled,
            "y2_min": self.y2_min,
            "y2_max": self.y2_max,
            "resample_freq": self.resample_freq,
            "smoothing_window": self.smoothing_window,
            "y_inverted": self.y_inverted,
        }


@dataclass
class ChartCandidate:
    """A single extractable chart or table discovered from a source."""

    candidate_id: str
    label: str
    source_type: SourceType
    chart_type: ChartType
    page_number: Optional[int] = None
    preview_png: Optional[bytes] = None
    width: int = 0
    height: int = 0
    suggested_bounds: Optional[PlotBounds] = None
    suggested_calibration: Optional[CalibrationConfig] = None
    raw_series: list[RawSeries] = field(default_factory=list)
    table_df: Optional[Any] = None
    ocr_ticks: dict[str, list[str]] = field(default_factory=dict)
    context_hints: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ExtractionResult:
    """Final calibrated table/time-series result ready for display and export."""

    dataframe: Any
    calibration: Optional[CalibrationConfig] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
