from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
import warnings
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from PIL import Image
from scipy import signal as spsig

from .errors import ToolError
from .refs import (
    load_array,
    read_text_ref,
    ref_to_path,
    safe_error_payload,
    write_array_result,
    write_file_result,
    write_text_result,
)


def _normalize_axis(axis: int, ndim: int) -> int:
    try:
        axis_i = int(axis)
    except Exception as exc:
        raise ToolError("E_AXIS_INVALID", "axis must be an integer", {"axis": axis, "ndim": ndim}) from exc
    if axis_i < 0:
        axis_i += ndim
    if axis_i < 0 or axis_i >= ndim:
        raise ToolError("E_AXIS_INVALID", "axis is not valid for input rank", {"axis": axis, "ndim": ndim})
    return axis_i


def _validate_positive_int(name: str, value: int, minimum: int = 1) -> int:
    try:
        value_i = int(value)
    except Exception as exc:
        raise ToolError("E_PARAM_RANGE", f"{name} must be an integer", {name: value}) from exc
    if value_i < minimum:
        raise ToolError("E_PARAM_RANGE", f"{name} must be >= {minimum}", {name: value_i})
    return value_i


def _validate_fft_norm(norm: str) -> str:
    if norm not in {"backward", "forward", "ortho"}:
        raise ToolError("E_PARAM_RANGE", "norm must be backward|forward|ortho", {"norm": norm})
    return norm


def _reduced_axis_time(axis_time: int | None, reduced_axis: int, keepdims: bool, ndim: int) -> int | None:
    if axis_time is None:
        return None
    time_axis = _normalize_axis(axis_time, ndim)
    if keepdims:
        return time_axis
    if reduced_axis == time_axis:
        return None
    if reduced_axis < time_axis:
        return time_axis - 1
    return time_axis


def _channels_meta(signal: np.ndarray) -> list[str] | str:
    if signal.ndim == 1:
        return "mono"
    return [f"ch{i}" for i in range(signal.shape[0])]


def _resolve_fs(explicit_fs: float | None, meta: dict[str, Any]) -> float:
    fs_value = explicit_fs if explicit_fs is not None else meta.get("fs")
    if fs_value is None:
        raise ToolError("E_PARAM_MISSING", "fs is required (missing argument and metadata)", {})
    try:
        fs_float = float(fs_value)
    except Exception as exc:
        raise ToolError("E_PARAM_RANGE", "fs must be numeric", {"fs": fs_value}) from exc
    if fs_float <= 0:
        raise ToolError("E_PARAM_RANGE", "fs must be > 0", {"fs": fs_float})
    return fs_float


def _validate_nonnegative_float(name: str, value: float) -> float:
    try:
        value_f = float(value)
    except Exception as exc:
        raise ToolError("E_PARAM_RANGE", f"{name} must be numeric", {name: value}) from exc
    if value_f < 0:
        raise ToolError("E_PARAM_RANGE", f"{name} must be >= 0", {name: value_f})
    return value_f


def _validate_float_dtype(name: str, value: str) -> np.dtype[np.floating[Any]]:
    try:
        dtype = np.dtype(value)
    except Exception as exc:
        raise ToolError("E_PARAM_RANGE", f"{name} must be a valid NumPy dtype", {name: value}) from exc
    if not np.issubdtype(dtype, np.floating):
        raise ToolError("E_DTYPE_UNSUPPORTED", f"{name} must be a floating-point dtype", {name: value})
    return dtype


def _coerce_float_sequence(name: str, value: Any) -> list[float]:
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            candidates = [value.item()]
        elif value.ndim == 1:
            candidates = value.tolist()
        else:
            raise ToolError("E_PARAM_RANGE", f"{name} must be a scalar or 1D sequence", {name: value.tolist()})
    elif isinstance(value, (list, tuple)):
        candidates = list(value)
    else:
        candidates = [value]

    try:
        values = [float(item) for item in candidates]
    except Exception as exc:
        raise ToolError("E_PARAM_RANGE", f"{name} must contain numeric values", {name: value}) from exc

    if not values:
        raise ToolError("E_PARAM_RANGE", f"{name} must not be empty", {name: value})
    if not np.all(np.isfinite(values)):
        raise ToolError("E_PARAM_RANGE", f"{name} must be finite", {name: values})
    return values


def _normalize_fir_pass_zero(pass_zero: bool | str) -> bool | str:
    if isinstance(pass_zero, bool):
        return pass_zero

    pass_zero_str = str(pass_zero).strip().lower()
    allowed = {"lowpass", "highpass", "bandpass", "bandstop"}
    if pass_zero_str not in allowed:
        raise ToolError("E_PARAM_RANGE", "pass_zero must be bool or lowpass|highpass|bandpass|bandstop", {"pass_zero": pass_zero})
    return pass_zero_str


def _normalize_iir_btype(btype: str) -> str:
    aliases = {
        "low": "lowpass",
        "lowpass": "lowpass",
        "high": "highpass",
        "highpass": "highpass",
        "band": "bandpass",
        "bandpass": "bandpass",
        "stop": "bandstop",
        "bandstop": "bandstop",
    }
    key = str(btype).strip().lower()
    if key not in aliases:
        raise ToolError("E_PARAM_RANGE", "btype must be lowpass|highpass|bandpass|bandstop", {"btype": btype})
    return aliases[key]


def _resolve_design_cutoff(cutoff: Any, fs: float | None) -> tuple[float | list[float], float | None, str]:
    cutoff_values = _coerce_float_sequence("cutoff", cutoff)
    if len(cutoff_values) > 1 and any(right <= left for left, right in zip(cutoff_values, cutoff_values[1:])):
        raise ToolError("E_PARAM_RANGE", "cutoff values must be strictly increasing", {"cutoff": cutoff_values})

    if fs is None:
        upper = 1.0
        units = "normalized_nyquist"
    else:
        upper = fs / 2.0
        units = "Hz"

    if any(value <= 0.0 or value >= upper for value in cutoff_values):
        raise ToolError(
            "E_PARAM_RANGE",
            f"cutoff values must lie strictly inside (0, {upper:g})",
            {"cutoff": cutoff_values, "fs": fs, "units": units},
        )

    resolved = cutoff_values[0] if len(cutoff_values) == 1 else cutoff_values
    return resolved, fs, units


def _uri_from_path(path: Path) -> str:
    return f"file://{path}"


def _validate_output_image_ref(out_ref: str) -> tuple[Path, str, str]:
    out_path = ref_to_path(out_ref, "out_ref", allow_fragment=False)
    suffix = out_path.suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg"}:
        raise ToolError("E_REF_INVALID", "out_ref must end with .png, .jpg, or .jpeg", {"path": str(out_path)})

    image_format = "png" if suffix == ".png" else "jpeg"
    mime_type = "image/png" if image_format == "png" else "image/jpeg"
    return out_path, image_format, mime_type


def _validate_positive_float(name: str, value: float) -> float:
    try:
        value_f = float(value)
    except Exception as exc:
        raise ToolError("E_PARAM_RANGE", f"{name} must be numeric", {name: value}) from exc
    if not math.isfinite(value_f) or value_f <= 0.0:
        raise ToolError("E_PARAM_RANGE", f"{name} must be > 0", {name: value_f})
    return value_f


def _validate_optional_float(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    try:
        value_f = float(value)
    except Exception as exc:
        raise ToolError("E_PARAM_RANGE", f"{name} must be numeric", {name: value}) from exc
    if not math.isfinite(value_f):
        raise ToolError("E_PARAM_RANGE", f"{name} must be finite", {name: value_f})
    return value_f


def _validate_optional_alpha(alpha: float | None) -> float | None:
    if alpha is None:
        return None
    alpha_f = _validate_optional_float("alpha", alpha)
    assert alpha_f is not None
    if alpha_f < 0.0 or alpha_f > 1.0:
        raise ToolError("E_PARAM_RANGE", "alpha must lie in [0, 1]", {"alpha": alpha_f})
    return alpha_f


def _load_real_array(array_ref: str, field_name: str) -> tuple[np.ndarray, dict[str, Any]]:
    arr, meta = load_array(array_ref, field_name)
    arr_np = np.asarray(arr)
    if np.iscomplexobj(arr_np):
        imag_max = float(np.max(np.abs(np.imag(arr_np)))) if arr_np.size else 0.0
        if imag_max > 1e-12:
            raise ToolError("E_DTYPE_UNSUPPORTED", f"{field_name} must be real-valued for plotting", {"max_imag": imag_max})
        arr_np = np.real(arr_np)
    return np.asarray(arr_np), meta


def _import_matplotlib_pyplot() -> Any:
    try:
        cache_dir = Path(tempfile.gettempdir()) / "acoustic_mcp_matplotlib"
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
        os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))

        import matplotlib

        matplotlib.use("Agg", force=True)
        from matplotlib import pyplot as plt

        return plt
    except Exception as exc:
        raise ToolError("E_INTERNAL", "matplotlib is required for plot rendering", {"message": str(exc)}) from exc


def _grayscale_image_plane(image: np.ndarray) -> np.ndarray:
    image_arr = np.asarray(image)
    if image_arr.ndim == 2:
        return image_arr.astype(np.float64, copy=False)
    if image_arr.ndim == 3 and image_arr.shape[-1] >= 3:
        rgb = image_arr[..., :3].astype(np.float64, copy=False)
        return (0.2989 * rgb[..., 0]) + (0.5870 * rgb[..., 1]) + (0.1140 * rgb[..., 2])
    raise ToolError("E_SHAPE_MISMATCH", "image array must be 2D gray or 3D RGB", {"shape": list(image_arr.shape)})


def _auto_detect_plot_bbox(image: np.ndarray) -> tuple[int, int, int, int]:
    gray = _grayscale_image_plane(image)
    height, width = gray.shape
    if height < 2 or width < 2:
        raise ToolError("E_SHAPE_MISMATCH", "image must be at least 2x2 for auto-detect", {"shape": list(gray.shape)})

    border = np.concatenate((gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]))
    background = float(np.median(border))
    border_dev = float(np.median(np.abs(border - background)))
    threshold = max(0.02, 4.0 * border_dev)
    diff = np.abs(gray - background)

    row_score = np.mean(diff > threshold, axis=1)
    col_score = np.mean(diff > threshold, axis=0)
    row_idx = np.where(row_score > 0.02)[0]
    col_idx = np.where(col_score > 0.02)[0]

    if row_idx.size == 0 or col_idx.size == 0:
        row_std = np.std(gray, axis=1)
        col_std = np.std(gray, axis=0)
        row_idx = np.where(row_std > max(0.01, 2.0 * float(np.median(row_std))))[0]
        col_idx = np.where(col_std > max(0.01, 2.0 * float(np.median(col_std))))[0]

    if row_idx.size == 0 or col_idx.size == 0:
        raise ToolError("E_INTERNAL", "auto_detect could not identify a plot region", {})

    top = int(row_idx[0])
    bottom = int(row_idx[-1] + 1)
    left = int(col_idx[0])
    right = int(col_idx[-1] + 1)
    if right <= left or bottom <= top:
        raise ToolError("E_INTERNAL", "auto_detect produced an invalid crop box", {"bbox": [left, top, right, bottom]})
    return left, top, right, bottom


def _colormap_lut(name: str) -> np.ndarray:
    cmap_name = str(name).strip().lower()
    if cmap_name == "gray":
        values = np.linspace(0.0, 1.0, 256, dtype=np.float64)
        return np.stack((values, values, values), axis=-1)
    try:
        from matplotlib import colormaps

        rgba = np.asarray(colormaps[cmap_name](np.linspace(0.0, 1.0, 256, dtype=np.float64)), dtype=np.float64)
    except Exception as exc:
        raise ToolError("E_PARAM_RANGE", "unsupported colormap", {"colormap": name}) from exc
    return rgba[:, :3]


def _freq_grid_from_meta(
    meta: dict[str, Any],
    n_bins: int,
    *,
    fs: float | None = None,
    require_hz: bool = False,
) -> np.ndarray:
    freq_range = meta.get("freq_range_hz")
    if isinstance(freq_range, list) and len(freq_range) == 2:
        f_min = float(freq_range[0])
        f_max = float(freq_range[1])
        if n_bins == 1:
            return np.asarray([f_min], dtype=np.float64)
        return np.linspace(f_min, f_max, n_bins, dtype=np.float64)
    fs_val = meta.get("fs") if fs is None else fs
    if fs_val is not None:
        return _one_sided_freq_grid(n_bins, float(fs_val))
    if require_hz:
        raise ToolError(
            "E_PARAM_MISSING",
            "spectrogram frequency calibration is required (provide fs or freq_range_hz metadata)",
            {},
        )
    return np.arange(n_bins, dtype=np.float64)


def _time_grid_from_meta(meta: dict[str, Any], n_frames: int) -> np.ndarray:
    time_range = meta.get("time_range_s")
    if isinstance(time_range, list) and len(time_range) == 2:
        t_min = float(time_range[0])
        t_max = float(time_range[1])
        if n_frames == 1:
            return np.asarray([t_min], dtype=np.float64)
        return np.linspace(t_min, t_max, n_frames, dtype=np.float64)
    time_step = meta.get("time_step_s")
    if time_step is not None:
        return np.arange(n_frames, dtype=np.float64) * float(time_step)
    return np.arange(n_frames, dtype=np.float64)


def _meta_or_default(meta: dict[str, Any], key: str, default: Any) -> Any:
    value = meta.get(key)
    return default if value is None else value


def _normalize_table_column(column: int, n_columns: int, name: str = "column") -> int:
    try:
        column_i = int(column)
    except Exception as exc:
        raise ToolError("E_PARAM_RANGE", f"{name} must be an integer", {name: column}) from exc
    if column_i < 0:
        column_i += n_columns
    if column_i < 0 or column_i >= n_columns:
        raise ToolError("E_PARAM_RANGE", f"{name} is out of range", {name: column, "n_columns": n_columns})
    return column_i


def _json_safe_scalar(value: Any) -> Any:
    scalar = value.item() if isinstance(value, np.generic) else value
    if isinstance(scalar, (np.bool_, bool)):
        return bool(scalar)
    if isinstance(scalar, (np.integer, int)):
        return int(scalar)
    if isinstance(scalar, (np.floating, float)):
        return float(scalar)
    if isinstance(scalar, (np.complexfloating, complex)):
        return {"real": float(np.real(scalar)), "imag": float(np.imag(scalar))}
    return scalar


def _json_safe_array_preview(x: np.ndarray) -> Any:
    if x.ndim == 0:
        return _json_safe_scalar(x.item())
    if x.ndim == 1:
        return [_json_safe_scalar(value) for value in x]
    return [[_json_safe_scalar(value) for value in row] for row in x]


def _table_preview_rows(table: np.ndarray, columns: list[str], limit: int) -> list[dict[str, Any]]:
    preview = np.asarray(table[:limit])
    return [
        {column: _json_safe_scalar(value) for column, value in zip(columns, row, strict=True)}
        for row in preview
    ]


def _complex_dtype_for_input(x: np.ndarray) -> np.dtype[np.complexfloating[Any, Any]]:
    return np.dtype(np.complex64 if x.dtype in {np.dtype(np.float32), np.dtype(np.complex64)} else np.complex128)


def _apply_binary_time_axis(
    x: np.ndarray,
    y: np.ndarray,
    *,
    axis_x: int,
    axis_y: int,
    func: Any,
) -> np.ndarray:
    x_t = np.moveaxis(x, axis_x, -1)
    y_t = np.moveaxis(y, axis_y, -1)
    if x_t.shape[:-1] != y_t.shape[:-1]:
        raise ToolError("E_SHAPE_MISMATCH", "inputs must match on non-time axes", {"x_shape": list(x.shape), "y_shape": list(y.shape)})

    x_flat = x_t.reshape(-1, x_t.shape[-1])
    y_flat = y_t.reshape(-1, y_t.shape[-1])
    rows = [np.asarray(func(a, b)) for a, b in zip(x_flat, y_flat, strict=True)]
    if rows:
        out = np.stack(rows, axis=0)
        out = out.reshape(x_t.shape[:-1] + (out.shape[-1],))
    else:
        out = np.empty(x_t.shape[:-1] + (0,), dtype=x.dtype)
    return np.moveaxis(out, -1, axis_x)


def _spectral_plane_2d(S: np.ndarray, *, axis_freq: int, axis_time: int) -> np.ndarray:
    if S.ndim != 2:
        raise ToolError("E_SHAPE_MISMATCH", "S_ref must be a 2D frequency-time array", {"shape": list(S.shape)})

    axis_freq_n = _normalize_axis(axis_freq, S.ndim)
    axis_time_n = _normalize_axis(axis_time, S.ndim)
    if axis_freq_n == axis_time_n:
        raise ToolError("E_AXIS_INVALID", "axis_freq and axis_time must be different", {"axis_freq": axis_freq, "axis_time": axis_time})
    return np.moveaxis(S, (axis_freq_n, axis_time_n), (0, 1))


def _one_sided_freq_grid(n_bins: int, fs: float) -> np.ndarray:
    n_bins_i = _validate_positive_int("n_bins", n_bins, 1)
    n_fft = 1 if n_bins_i == 1 else 2 * (n_bins_i - 1)
    return np.fft.rfftfreq(n_fft, d=1.0 / fs).astype(np.float64, copy=False)


def _axis_extent_from_grid(grid: np.ndarray) -> tuple[float, float]:
    grid_arr = np.asarray(grid, dtype=np.float64).reshape(-1)
    if grid_arr.size == 0:
        return -0.5, 0.5
    if grid_arr.size == 1:
        return float(grid_arr[0] - 0.5), float(grid_arr[0] + 0.5)
    step = float((grid_arr[-1] - grid_arr[0]) / (grid_arr.size - 1))
    return float(grid_arr[0] - 0.5 * step), float(grid_arr[-1] + 0.5 * step)


def _save_rendered_figure(
    fig: Any,
    *,
    out_ref: str,
    tool: str,
    plot_type: str,
    dpi: int,
    warnings: list[str] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out_path, image_format, mime_type = _validate_output_image_ref(out_ref)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        fig.savefig(out_path, format=image_format, dpi=dpi, bbox_inches="tight", facecolor="white")
    except Exception as exc:
        raise ToolError("E_REF_WRITE", "Failed to save plot image", {"path": str(out_path), "message": str(exc)}) from exc

    width_px = None
    height_px = None
    image_mode = None
    try:
        with Image.open(out_path) as img:
            width_px, height_px = img.size
            image_mode = img.mode
    except Exception:
        pass

    return write_file_result(
        out_ref=out_ref,
        tool=tool,
        axis_time=None,
        units="image",
        channels=[],
        warnings=warnings,
        extra_meta={
            "format": image_format,
            "mime_type": mime_type,
            "plot_type": plot_type,
            "dpi": int(dpi),
            "width_px": width_px,
            "height_px": height_px,
            "image_mode": image_mode,
            **(extra_meta or {}),
        },
    )


def _resolve_plot_series(
    *,
    data_ref: str | None,
    x_ref: str | None,
    y_ref: str | None,
) -> tuple[np.ndarray | None, np.ndarray, dict[str, Any]]:
    if y_ref is not None:
        y, y_meta = _load_real_array(y_ref, "y_ref")
    elif data_ref is not None:
        y, y_meta = _load_real_array(data_ref, "data_ref")
    else:
        raise ToolError("E_PARAM_MISSING", "plot and scatter require y_ref or data_ref", {})

    x = None
    if x_ref is not None:
        x, _ = _load_real_array(x_ref, "x_ref")

    if y.ndim not in {1, 2}:
        raise ToolError("E_SHAPE_MISMATCH", "plot/scatter data must be 1D or 2D", {"shape": list(y.shape)})
    if x is not None and x.ndim not in {1, 2}:
        raise ToolError("E_SHAPE_MISMATCH", "x_ref must be 1D or 2D", {"shape": list(x.shape)})

    if y.ndim == 1:
        if x is not None and x.shape != y.shape:
            raise ToolError("E_SHAPE_MISMATCH", "x_ref and y_ref must have matching 1D shapes", {"x_shape": list(x.shape), "y_shape": list(y.shape)})
        return x, y, y_meta

    if x is None:
        return None, y, y_meta
    if x.ndim == 1 and x.shape[0] == y.shape[-1]:
        return x, y, y_meta
    if x.shape != y.shape:
        raise ToolError(
            "E_SHAPE_MISMATCH",
            "For 2D plot/scatter data, x_ref must be 1D with matching sample count or match y_ref exactly",
            {"x_shape": list(x.shape), "y_shape": list(y.shape)},
        )
    return x, y, y_meta


def _plot_series_labels(meta: dict[str, Any], n_series: int) -> list[str] | None:
    channels = meta.get("channels")
    if isinstance(channels, list) and len(channels) == n_series:
        return [str(label) for label in channels]
    if n_series > 1:
        return [f"series_{idx}" for idx in range(n_series)]
    return None


def _render_line_plot(
    ax: Any,
    *,
    x: np.ndarray | None,
    y: np.ndarray,
    meta: dict[str, Any],
    fmt: str,
    marker: str | None,
    linestyle: str | None,
    color: str | None,
    alpha: float | None,
) -> None:
    kwargs: dict[str, Any] = {}
    if marker is not None:
        kwargs["marker"] = marker
    if linestyle is not None:
        kwargs["linestyle"] = linestyle
    if color is not None:
        kwargs["color"] = color
    if alpha is not None:
        kwargs["alpha"] = alpha

    if y.ndim == 1:
        x_use = np.arange(y.shape[0], dtype=np.float64) if x is None else np.asarray(x, dtype=np.float64)
        if fmt and not kwargs:
            ax.plot(x_use, y, fmt)
        else:
            ax.plot(x_use, y, **kwargs)
        return

    labels = _plot_series_labels(meta, y.shape[0])
    for idx in range(y.shape[0]):
        x_row = np.arange(y.shape[-1], dtype=np.float64) if x is None else (x if x.ndim == 1 else x[idx])
        label = None if labels is None else labels[idx]
        if fmt and not kwargs:
            ax.plot(x_row, y[idx], fmt, label=label)
        else:
            ax.plot(x_row, y[idx], label=label, **kwargs)
    if labels is not None:
        ax.legend()


def _render_scatter_plot(
    ax: Any,
    *,
    x: np.ndarray | None,
    y: np.ndarray,
    meta: dict[str, Any],
    color: str | None,
    alpha: float | None,
    marker: str | None,
    size: float | None,
) -> None:
    kwargs: dict[str, Any] = {}
    if color is not None:
        kwargs["color"] = color
    if alpha is not None:
        kwargs["alpha"] = alpha
    if marker is not None:
        kwargs["marker"] = marker
    if size is not None:
        kwargs["s"] = size

    if y.ndim == 1:
        x_use = np.arange(y.shape[0], dtype=np.float64) if x is None else np.asarray(x, dtype=np.float64)
        ax.scatter(x_use, y, **kwargs)
        return

    labels = _plot_series_labels(meta, y.shape[0])
    for idx in range(y.shape[0]):
        x_row = np.arange(y.shape[-1], dtype=np.float64) if x is None else (x if x.ndim == 1 else x[idx])
        label = None if labels is None else labels[idx]
        ax.scatter(x_row, y[idx], label=label, **kwargs)
    if labels is not None:
        ax.legend()


def _spectrogram_plane_with_meta(S: np.ndarray, meta: dict[str, Any], channel: int) -> tuple[np.ndarray, dict[str, Any]]:
    if S.ndim < 2:
        raise ToolError("E_SHAPE_MISMATCH", "S_ref must be at least 2D", {"shape": list(S.shape)})

    axis_time_n = _normalize_axis(meta.get("axis_time", -1), S.ndim)
    axis_freq_n = S.ndim - 2 if axis_time_n == S.ndim - 1 else _normalize_axis(-2, S.ndim)
    if axis_freq_n == axis_time_n:
        raise ToolError("E_AXIS_INVALID", "axis_freq and axis_time must be different", {"axis_time": axis_time_n})

    other_axes = [idx for idx in range(S.ndim) if idx not in {axis_freq_n, axis_time_n}]
    S_work = np.asarray(S)
    if other_axes:
        if len(other_axes) != 1:
            raise ToolError(
                "E_SHAPE_MISMATCH",
                "save_spectrogram_image supports at most one non-frequency, non-time axis",
                {"shape": list(S.shape), "other_axes": other_axes},
            )
        axis_channel = other_axes[0]
        if channel < 0 or channel >= S.shape[axis_channel]:
            raise ToolError("E_PARAM_RANGE", "channel is out of range", {"channel": channel, "channels": S.shape[axis_channel]})
        S_work = np.take(S_work, indices=channel, axis=axis_channel)
        if axis_channel < axis_freq_n:
            axis_freq_n -= 1
        if axis_channel < axis_time_n:
            axis_time_n -= 1

    plane = _spectral_plane_2d(S_work, axis_freq=axis_freq_n, axis_time=axis_time_n)
    return plane, meta


def _spectrogram_plot_geometry(meta: dict[str, Any], n_freq: int, n_time: int) -> tuple[list[float], str, str]:
    fs_val = None
    fs_meta = meta.get("fs")
    if fs_meta is not None:
        try:
            fs_val = float(fs_meta)
        except Exception:
            fs_val = None

    time_label = "Frame"
    freq_label = "Frequency Bin"

    time_range = meta.get("time_range_s")
    if isinstance(time_range, list) and len(time_range) == 2:
        try:
            time_grid = np.linspace(float(time_range[0]), float(time_range[1]), max(n_time, 1), dtype=np.float64)
            time_label = "Time (s)"
        except Exception:
            time_grid = np.arange(n_time, dtype=np.float64)
    else:
        time_step_s = _spectral_time_step_s(meta, fs_val, n_time)
        if time_step_s is not None:
            time_grid = np.arange(n_time, dtype=np.float64) * time_step_s
            time_label = "Time (s)"
        else:
            time_grid = np.arange(n_time, dtype=np.float64)

    freq_range = meta.get("freq_range_hz")
    if isinstance(freq_range, list) and len(freq_range) == 2:
        try:
            freq_grid = np.linspace(float(freq_range[0]), float(freq_range[1]), max(n_freq, 1), dtype=np.float64)
            freq_label = "Frequency (Hz)"
        except Exception:
            freq_grid = np.arange(n_freq, dtype=np.float64)
    elif fs_val is not None:
        freq_grid = _one_sided_freq_grid(n_freq, fs_val)
        freq_label = "Frequency (Hz)"
    else:
        freq_grid = np.arange(n_freq, dtype=np.float64)

    x0, x1 = _axis_extent_from_grid(time_grid)
    y0, y1 = _axis_extent_from_grid(freq_grid)
    return [x0, x1, y0, y1], time_label, freq_label


def _frame_peak_rows(
    frame_mag: np.ndarray,
    freqs_hz: np.ndarray,
    *,
    threshold_db: float | None,
    max_peaks: int | None,
) -> list[tuple[int, float, float, float]]:
    if frame_mag.ndim != 1:
        raise ToolError("E_SHAPE_MISMATCH", "frame_mag must be 1D", {"shape": list(frame_mag.shape)})

    if frame_mag.size == 0:
        return []

    peaks, _ = spsig.find_peaks(frame_mag)
    boundary_peaks: list[int] = []
    if frame_mag.size == 1:
        boundary_peaks.append(0)
    else:
        if frame_mag[0] > frame_mag[1]:
            boundary_peaks.append(0)
        if frame_mag[-1] > frame_mag[-2]:
            boundary_peaks.append(frame_mag.size - 1)

    if boundary_peaks:
        peaks = np.unique(np.concatenate((peaks, np.asarray(boundary_peaks, dtype=np.int64))))

    if peaks.size == 0 and float(np.max(frame_mag)) > 0.0:
        peaks = np.asarray([int(np.argmax(frame_mag))], dtype=np.int64)

    if peaks.size == 0:
        return []

    values = frame_mag[peaks].astype(np.float64, copy=False)
    frame_max = max(float(np.max(frame_mag)), np.finfo(np.float64).tiny)
    db_rel = 20.0 * np.log10(np.maximum(values, np.finfo(np.float64).tiny) / frame_max)

    if threshold_db is not None:
        keep = db_rel >= float(threshold_db)
        peaks = peaks[keep]
        values = values[keep]
        db_rel = db_rel[keep]

    if peaks.size == 0:
        return []

    if max_peaks is not None and peaks.size > max_peaks:
        order = np.argsort(values)[::-1][:max_peaks]
        peaks = peaks[order]
        values = values[order]
        db_rel = db_rel[order]

    order = np.argsort(peaks)
    peaks = peaks[order]
    values = values[order]
    db_rel = db_rel[order]

    return [
        (int(bin_idx), float(freqs_hz[bin_idx]), float(value), float(level_db))
        for bin_idx, value, level_db in zip(peaks.tolist(), values.tolist(), db_rel.tolist(), strict=True)
    ]


def _carrier_frequencies_from_ref(carrier_ref: str) -> np.ndarray:
    carrier_array, carrier_meta = load_array(carrier_ref, "carrier_ref")
    carrier_real = np.real(np.asarray(carrier_array))
    if carrier_real.ndim == 1:
        freqs = carrier_real.astype(np.float64, copy=False)
    elif carrier_real.ndim == 2:
        columns = carrier_meta.get("columns")
        if isinstance(columns, list) and "freq_hz" in columns:
            freqs = carrier_real[:, int(columns.index("freq_hz"))].astype(np.float64, copy=False)
        elif carrier_real.shape[1] >= 4:
            freqs = carrier_real[:, 3].astype(np.float64, copy=False)
        elif carrier_real.shape[1] >= 3:
            freqs = carrier_real[:, 2].astype(np.float64, copy=False)
        else:
            freqs = carrier_real.reshape(-1).astype(np.float64, copy=False)
    else:
        freqs = carrier_real.reshape(-1).astype(np.float64, copy=False)

    return np.unique(freqs[np.isfinite(freqs)])


def _frequency_groups_from_ref(freq_ref: str, field_name: str) -> list[tuple[float | None, np.ndarray]]:
    arr, meta = load_array(freq_ref, field_name)
    values = np.real(np.asarray(arr))

    if values.ndim == 1:
        freqs = values.astype(np.float64, copy=False)
        freqs = np.unique(freqs[np.isfinite(freqs)])
        return [(None, freqs)]

    if values.ndim != 2:
        raise ToolError("E_SHAPE_MISMATCH", f"{field_name} must be 1D or 2D", {"shape": list(values.shape)})

    columns = meta.get("columns")
    if not isinstance(columns, list) or "freq_hz" not in columns:
        if values.shape[1] == 1:
            freqs = values[:, 0].astype(np.float64, copy=False)
            freqs = np.unique(freqs[np.isfinite(freqs)])
            return [(None, freqs)]
        raise ToolError("E_REF_INVALID", f"{field_name} table must provide a freq_hz column", {"columns": columns})

    freq_col = int(columns.index("freq_hz"))
    freqs = values[:, freq_col].astype(np.float64, copy=False)
    valid = np.isfinite(freqs)

    if "time_index" in columns:
        time_col = int(columns.index("time_index"))
        time_values = values[:, time_col].astype(np.float64, copy=False)
        valid &= np.isfinite(time_values)
        groups: list[tuple[float | None, np.ndarray]] = []
        for time_value in np.unique(time_values[valid]):
            time_mask = valid & (time_values == time_value)
            grouped_freqs = np.unique(freqs[time_mask])
            if grouped_freqs.size > 0:
                groups.append((float(time_value), grouped_freqs))
        return groups

    grouped_freqs = np.unique(freqs[valid])
    return [(None, grouped_freqs)]


def _resolve_band_hz_from_ref(band_ref: str, fs: float) -> tuple[float, float]:
    band_arr, _ = load_array(band_ref, "band_ref")
    band_values = _coerce_float_sequence("band_ref", np.asarray(band_arr).reshape(-1))
    if len(band_values) != 2:
        raise ToolError("E_PARAM_RANGE", "band_ref must contain exactly two frequencies [low_hz, high_hz]", {"band_ref": band_values})

    low_hz, high_hz = sorted(float(v) for v in band_values)
    if low_hz <= 0.0 or high_hz >= (fs / 2.0) or low_hz >= high_hz:
        raise ToolError("E_PARAM_RANGE", "band_ref frequencies must satisfy 0 < low < high < fs/2", {"band_ref": band_values, "fs": fs})
    return low_hz, high_hz


def _moving_average_last(x: np.ndarray, width: int) -> np.ndarray:
    width_i = _validate_positive_int("averaging", width, 1)
    if width_i <= 1 or x.shape[-1] == 0:
        return np.asarray(x)
    kernel = np.ones(width_i, dtype=np.float64) / float(width_i)
    return np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), axis=-1, arr=np.asarray(x, dtype=np.float64))


def _resolve_rate_hz_from_refs(shaft_rate_ref: str | None, rpm_ref: str | None) -> tuple[float, str]:
    if shaft_rate_ref is None and rpm_ref is None:
        raise ToolError("E_PARAM_MISSING", "Provide shaft_rate_ref or rpm_ref", {})

    if shaft_rate_ref is not None:
        shaft_arr, _ = load_array(shaft_rate_ref, "shaft_rate_ref")
        shaft_values = np.asarray(shaft_arr, dtype=np.float64).reshape(-1)
        shaft_values = shaft_values[np.isfinite(shaft_values)]
        if shaft_values.size == 0 or np.any(shaft_values <= 0.0):
            raise ToolError("E_PARAM_RANGE", "shaft_rate_ref must contain positive finite Hz values", {})
        return float(np.median(shaft_values)), "shaft_rate_ref"

    rpm_arr, _ = load_array(rpm_ref or "", "rpm_ref")
    rpm_values = np.asarray(rpm_arr, dtype=np.float64).reshape(-1)
    rpm_values = rpm_values[np.isfinite(rpm_values)]
    if rpm_values.size == 0 or np.any(rpm_values <= 0.0):
        raise ToolError("E_PARAM_RANGE", "rpm_ref must contain positive finite RPM values", {})
    return float(np.median(rpm_values) / 60.0), "rpm_ref"


def _region_mask_time_last(mask_ref: str, x_shape: tuple[int, ...], axis_time: int) -> np.ndarray:
    mask_arr, _ = load_array(mask_ref, "region_ref")
    mask = np.asarray(mask_arr)
    axis_n = _normalize_axis(axis_time, len(x_shape))

    if mask.shape == x_shape:
        mask_full = mask != 0
    elif mask.ndim == 1 and mask.shape[0] == x_shape[axis_n]:
        shape = [1] * len(x_shape)
        shape[axis_n] = x_shape[axis_n]
        mask_full = np.broadcast_to((mask.reshape(shape) != 0), x_shape)
    else:
        raise ToolError(
            "E_SHAPE_MISMATCH",
            "region mask must match x_ref shape or be 1D along the analysis axis",
            {"mask_shape": list(mask.shape), "x_shape": list(x_shape), "axis": axis_time},
        )

    moved = np.moveaxis(mask_full, axis_n, -1)
    return moved.reshape(-1, moved.shape[-1])


def _align_spectral_aux_ref(
    aux_ref: str,
    *,
    field_name: str,
    source_shape: tuple[int, ...],
    target_shape: tuple[int, int],
    axis_freq: int,
    axis_time: int,
) -> np.ndarray:
    aux, _ = load_array(aux_ref, field_name)
    aux_arr = np.asarray(aux)

    if aux_arr.ndim == 0:
        return np.full(target_shape, aux_arr.item(), dtype=aux_arr.dtype)
    if aux_arr.shape == target_shape:
        return aux_arr
    if aux_arr.shape == source_shape:
        return _spectral_plane_2d(aux_arr, axis_freq=axis_freq, axis_time=axis_time)
    if aux_arr.ndim == 1:
        if aux_arr.shape[0] == target_shape[0]:
            return np.broadcast_to(aux_arr[:, np.newaxis], target_shape)
        if aux_arr.shape[0] == target_shape[1]:
            return np.broadcast_to(aux_arr[np.newaxis, :], target_shape)

    raise ToolError(
        "E_SHAPE_MISMATCH",
        f"{field_name} must be scalar, match S_ref, or match the frequency/time dimension",
        {"aux_shape": list(aux_arr.shape), "source_shape": list(source_shape), "target_shape": list(target_shape)},
    )


def _pad_width_last(ndim: int, left: int, right: int) -> list[tuple[int, int]]:
    return [(0, 0)] * (ndim - 1) + [(left, right)]


def _to_time_last(data: np.ndarray, mono: bool) -> np.ndarray:
    if data.ndim == 1:
        return data
    if data.ndim != 2:
        raise ToolError("E_SHAPE_MISMATCH", "Audio read must be 1D or 2D", {"shape": list(data.shape)})

    if mono:
        return np.mean(data, axis=1)
    # soundfile is (samples, channels); internal convention is time-last (channels, samples).
    return np.moveaxis(data, 0, -1)


def _to_soundfile_layout(x: np.ndarray, axis_time: int) -> np.ndarray:
    if x.ndim == 1:
        return x
    if x.ndim != 2:
        raise ToolError("E_SHAPE_MISMATCH", "Audio write expects 1D mono or 2D multichannel array", {"shape": list(x.shape)})

    axis_n = _normalize_axis(axis_time, x.ndim)
    # soundfile expects (samples, channels)
    return np.moveaxis(x, axis_n, 0)


def _run_ffmpeg(args: list[str]) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise ToolError("E_INTERNAL", "ffmpeg is required for MP3 operations but was not found on PATH", {})

    try:
        subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-loglevel", "error", *args],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        raise ToolError(
            "E_INTERNAL",
            "ffmpeg command failed",
            {"stderr": (exc.stderr or "").strip()[:800]},
        ) from exc


def _validate_audio_input(path: Path, expected_suffix: str, field_name: str) -> None:
    if not path.exists():
        raise ToolError("E_REF_NOT_FOUND", f"{field_name} was not found", {"path": str(path)})
    if path.suffix.lower() != expected_suffix:
        raise ToolError(
            "E_REF_INVALID",
            f"{field_name} must point to a {expected_suffix} file",
            {"path": str(path)},
        )


def _coerce_directory_path(value: str | PathLike[str]) -> Path:
    if not isinstance(value, (str, PathLike)):
        raise ToolError("E_REF_INVALID", "directory_path must be a path string", {"directory_path": value})

    raw = str(value).strip()
    if not raw:
        raise ToolError("E_REF_INVALID", "directory_path must not be empty", {"directory_path": value})

    if raw.startswith("file://"):
        path = ref_to_path(raw, "directory_path")
    else:
        base = Path(raw).expanduser()
        path = (Path.cwd() / base).resolve() if not base.is_absolute() else base.resolve()

    if not path.exists():
        raise ToolError("E_REF_NOT_FOUND", "directory_path was not found", {"path": str(path)})
    if not path.is_dir():
        raise ToolError("E_REF_INVALID", "directory_path must be a directory", {"path": str(path)})
    return path


def _window_vector(window: str | tuple[str, float], frame_len: int) -> np.ndarray:
    try:
        return np.asarray(spsig.get_window(window, frame_len, fftbins=True), dtype=np.float64)
    except Exception as exc:
        raise ToolError("E_PARAM_RANGE", "unsupported window specification", {"window": window, "frame_len": frame_len}) from exc


def _stft_core(
    x: np.ndarray,
    *,
    fs: float,
    frame_len: int,
    hop_len: int,
    n_fft: int | None = None,
    window: str | tuple[str, float] = "hann",
    center: bool = True,
    pad_mode: str = "reflect",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame_len_i = _validate_positive_int("frame_len", frame_len, 1)
    hop_len_i = _validate_positive_int("hop_len", hop_len, 1)
    if hop_len_i > frame_len_i:
        raise ToolError("E_PARAM_RANGE", "hop_len must be <= frame_len", {"hop_len": hop_len_i, "frame_len": frame_len_i})

    n_fft_i = frame_len_i if n_fft is None else _validate_positive_int("n_fft", n_fft, 1)
    if n_fft_i < frame_len_i:
        raise ToolError("E_PARAM_RANGE", "n_fft must be >= frame_len", {"n_fft": n_fft_i, "frame_len": frame_len_i})

    if np.iscomplexobj(x):
        raise ToolError("E_DTYPE_UNSUPPORTED", "stft input must be real-valued", {"dtype": str(x.dtype)})

    window_vec = _window_vector(window, frame_len_i)
    x_work = np.asarray(x)
    pad_width = frame_len_i // 2 if center else 0
    if pad_width > 0:
        try:
            x_work = np.pad(x_work, _pad_width_last(x_work.ndim, pad_width, pad_width), mode=pad_mode)
        except ValueError as exc:
            raise ToolError("E_PARAM_RANGE", "Invalid stft pad_mode", {"pad_mode": pad_mode}) from exc

    if x_work.shape[-1] < frame_len_i:
        x_work = np.pad(x_work, _pad_width_last(x_work.ndim, 0, frame_len_i - x_work.shape[-1]), mode="constant")

    try:
        freqs_hz, times_s, zxx = spsig.stft(
            x_work,
            fs=fs,
            window=window_vec,
            nperseg=frame_len_i,
            noverlap=frame_len_i - hop_len_i,
            nfft=n_fft_i,
            detrend=False,
            return_onesided=True,
            boundary=None,
            padded=False,
            axis=-1,
        )
    except ValueError as exc:
        raise ToolError("E_PARAM_RANGE", "Invalid stft configuration", {"message": str(exc)}) from exc

    if pad_width > 0:
        times_s = times_s - (pad_width / fs)

    out_dtype = np.complex64 if x.dtype == np.float32 else np.complex128
    return np.asarray(zxx, dtype=out_dtype), np.asarray(freqs_hz, dtype=np.float64), np.asarray(times_s, dtype=np.float64)


def _istft_core(
    X: np.ndarray,
    *,
    fs: float,
    frame_len: int,
    hop_len: int,
    n_fft: int | None = None,
    window: str | tuple[str, float] = "hann",
    center: bool = True,
    length: int | None = None,
) -> np.ndarray:
    frame_len_i = _validate_positive_int("frame_len", frame_len, 1)
    hop_len_i = _validate_positive_int("hop_len", hop_len, 1)
    if hop_len_i > frame_len_i:
        raise ToolError("E_PARAM_RANGE", "hop_len must be <= frame_len", {"hop_len": hop_len_i, "frame_len": frame_len_i})

    n_fft_i = frame_len_i if n_fft is None else _validate_positive_int("n_fft", n_fft, 1)
    if n_fft_i < frame_len_i:
        raise ToolError("E_PARAM_RANGE", "n_fft must be >= frame_len", {"n_fft": n_fft_i, "frame_len": frame_len_i})

    if not np.iscomplexobj(X):
        raise ToolError("E_DTYPE_UNSUPPORTED", "istft input must be complex-valued", {"dtype": str(X.dtype)})
    if X.ndim < 2:
        raise ToolError("E_SHAPE_MISMATCH", "X_ref must have at least frequency and time dimensions", {"shape": list(X.shape)})

    window_vec = _window_vector(window, frame_len_i)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        try:
            _, x = spsig.istft(
                X,
                fs=fs,
                window=window_vec,
                nperseg=frame_len_i,
                noverlap=frame_len_i - hop_len_i,
                nfft=n_fft_i,
                input_onesided=True,
                boundary=False,
                time_axis=-1,
                freq_axis=-2,
            )
        except ValueError as exc:
            raise ToolError("E_PARAM_RANGE", "Invalid istft configuration", {"message": str(exc)}) from exc

    x = np.asarray(x, dtype=np.float32 if X.dtype == np.complex64 else np.float64)
    pad_width = frame_len_i // 2 if center else 0
    if pad_width > 0:
        if x.shape[-1] > (2 * pad_width):
            x = x[..., pad_width:-pad_width]
        else:
            x = x[..., 0:0]

    if length is not None:
        length_i = _validate_positive_int("length", length, 1)
        if x.shape[-1] > length_i:
            x = x[..., :length_i]
        elif x.shape[-1] < length_i:
            x = np.pad(x, _pad_width_last(x.ndim, 0, length_i - x.shape[-1]), mode="constant")

    return x


def _hz_to_mel(freq_hz: np.ndarray | float) -> np.ndarray:
    freq = np.asarray(freq_hz, dtype=np.float64)
    return 2595.0 * np.log10(1.0 + (freq / 700.0))


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    mel_v = np.asarray(mel, dtype=np.float64)
    return 700.0 * (10.0 ** (mel_v / 2595.0) - 1.0)


def _mel_filter_bank(*, fs: float, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    n_mels_i = _validate_positive_int("n_mels", n_mels, 1)
    fmin_v = _validate_nonnegative_float("fmin", fmin)
    fmax_v = float(fs / 2.0) if fmax is None else _validate_nonnegative_float("fmax", fmax)
    if fmin_v >= fmax_v:
        raise ToolError("E_PARAM_RANGE", "fmin must be < fmax", {"fmin": fmin_v, "fmax": fmax_v})
    if fmax_v > (fs / 2.0):
        raise ToolError("E_PARAM_RANGE", "fmax must be <= fs/2", {"fmax": fmax_v, "fs": fs})

    mel_edges = np.linspace(_hz_to_mel(fmin_v), _hz_to_mel(fmax_v), n_mels_i + 2, dtype=np.float64)
    hz_edges = _mel_to_hz(mel_edges)
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    filter_bank = np.zeros((n_mels_i, fft_freqs.shape[0]), dtype=np.float64)

    for idx in range(n_mels_i):
        left = hz_edges[idx]
        center = hz_edges[idx + 1]
        right = hz_edges[idx + 2]
        if not (left < center < right):
            continue

        rise = (fft_freqs - left) / max(center - left, np.finfo(np.float64).eps)
        fall = (right - fft_freqs) / max(right - center, np.finfo(np.float64).eps)
        tri = np.maximum(0.0, np.minimum(rise, fall))
        filter_bank[idx] = tri * (2.0 / max(right - left, np.finfo(np.float64).eps))

    if not np.any(filter_bank > 0):
        raise ToolError("E_PARAM_RANGE", "mel filter bank is empty for this configuration", {"n_mels": n_mels_i, "fmin": fmin_v, "fmax": fmax_v, "n_fft": n_fft})

    return filter_bank


def _weighting_gain(freqs_hz: np.ndarray, weighting: str) -> np.ndarray:
    weighting_u = weighting.upper()
    freq = np.asarray(freqs_hz, dtype=np.float64)
    gain = np.ones_like(freq, dtype=np.float64)
    if weighting_u == "Z":
        return gain

    f = np.maximum(freq, np.finfo(np.float64).tiny)
    f2 = f * f
    if weighting_u == "A":
        ra = (
            (12194.0**2) * (f2**2)
            / (
                (f2 + 20.6**2)
                * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2))
                * (f2 + 12194.0**2)
            )
        )
        gain = 10.0 ** ((20.0 * np.log10(np.maximum(ra, np.finfo(np.float64).tiny)) + 2.0) / 20.0)
    elif weighting_u == "C":
        rc = ((12194.0**2) * f2) / ((f2 + 20.6**2) * (f2 + 12194.0**2))
        gain = 10.0 ** ((20.0 * np.log10(np.maximum(rc, np.finfo(np.float64).tiny)) + 0.06) / 20.0)
    else:
        raise ToolError("E_PARAM_RANGE", "weighting must be A|C|Z", {"weighting": weighting})

    gain = np.asarray(gain, dtype=np.float64)
    gain[freq <= 0.0] = 0.0
    return gain


def _apply_frequency_weighting(x: np.ndarray, *, fs: float, weighting: str) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    n = x_arr.shape[-1]
    X = np.fft.rfft(x_arr, axis=-1)
    gains = _weighting_gain(np.fft.rfftfreq(n, d=1.0 / fs), weighting)
    shape = (1,) * (X.ndim - 1) + (gains.shape[0],)
    weighted = np.fft.irfft(X * gains.reshape(shape), n=n, axis=-1)
    return np.asarray(weighted, dtype=np.float64)


def list_files(*, directory_path: str, recursive: bool = False) -> dict[str, Any]:
    try:
        directory = _coerce_directory_path(directory_path)
        iterator = directory.rglob("*") if recursive else directory.iterdir()
        files = sorted(str(path.resolve()) for path in iterator if path.is_file())
        return {
            "ok": True,
            "directory_path": str(directory),
            "recursive": bool(recursive),
            "files": files,
            "count": len(files),
            "warnings": [],
        }
    except Exception as exc:
        return safe_error_payload(exc)


def write_text(*, text: str, out_ref: str) -> dict[str, Any]:
    try:
        payload = write_text_result(text=text, out_ref=out_ref, tool="write_text")
        payload["text"] = str(text)
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def read_text(*, in_ref: str, max_chars: int = 8192) -> dict[str, Any]:
    try:
        max_chars_i = _validate_positive_int("max_chars", max_chars, 1)
        text, truncated = read_text_ref(in_ref, "in_ref", max_chars=max_chars_i)
        warnings: list[str] = []
        if truncated:
            warnings.append("text truncated to max_chars")
        return {
            "ok": True,
            "in_ref": in_ref,
            "text": text,
            "truncated": truncated,
            "warnings": warnings,
        }
    except Exception as exc:
        return safe_error_payload(exc)


def scalar_to_text(
    *,
    x_ref: str,
    out_ref: str,
    label: str | None = None,
    units: str | None = None,
    precision: int = 3,
) -> dict[str, Any]:
    try:
        precision_i = _validate_positive_int("precision", precision, 0)
        if precision_i > 12:
            raise ToolError("E_PARAM_RANGE", "precision must be <= 12", {"precision": precision_i})

        x, meta = load_array(x_ref, "x_ref")
        if x.size != 1:
            raise ToolError("E_SHAPE_MISMATCH", "x_ref must contain exactly one value", {"shape": list(x.shape), "size": int(x.size)})

        scalar = np.asarray(x).reshape(-1)[0]
        if np.iscomplexobj(scalar):
            raise ToolError("E_DTYPE_UNSUPPORTED", "scalar_to_text does not support complex values", {"dtype": str(x.dtype)})
        value = float(scalar)

        units_value = str(units) if units is not None else str(meta.get("units") or "")
        units_suffix = f" {units_value}" if units_value and units_value != "normalized" else ""
        label_prefix = f"{label}: " if label else ""
        text = f"{label_prefix}{value:.{precision_i}f}{units_suffix}"

        payload = write_text_result(
            text=text + "\n",
            out_ref=out_ref,
            tool="scalar_to_text",
            extra_meta={
                "source_ref": x_ref,
                "value": value,
                "precision": precision_i,
                "label": label,
                "source_units": meta.get("units"),
                "rendered_units": units_value or None,
            },
        )
        payload["text"] = text
        payload["value"] = value
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def read_image(*, in_ref: str, out_ref: str, mode: str = "gray", dtype: str = "float32") -> dict[str, Any]:
    try:
        in_path = ref_to_path(in_ref, "in_ref")
        if in_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            raise ToolError("E_REF_INVALID", "in_ref must end with .png, .jpg, or .jpeg", {"path": str(in_path)})

        mode_use = str(mode).strip().lower()
        if mode_use not in {"gray", "rgb"}:
            raise ToolError("E_PARAM_RANGE", "mode must be gray|rgb", {"mode": mode})
        dtype_use = _validate_float_dtype("dtype", dtype)

        with Image.open(in_path) as img:
            if mode_use == "gray":
                arr = np.asarray(img.convert("L"), dtype=np.float64) / 255.0
            else:
                arr = np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0

        arr = np.asarray(arr, dtype=dtype_use)
        return write_array_result(
            array=arr,
            out_ref=out_ref,
            tool="read_image",
            axis_time=None,
            units="normalized_pixel",
            channels="mono" if mode_use == "gray" else ["r", "g", "b"],
            extra_meta={
                "image_mode": mode_use,
                "height_px": int(arr.shape[0]),
                "width_px": int(arr.shape[1]),
                "source_path": str(in_path),
            },
        )
    except Exception as exc:
        return safe_error_payload(exc)


def crop_plot_region(
    *,
    image_ref: str,
    out_ref: str,
    bbox: list[int] | None = None,
    auto_detect: bool = False,
) -> dict[str, Any]:
    try:
        image, meta = load_array(image_ref, "image_ref")
        if image.ndim not in {2, 3}:
            raise ToolError("E_SHAPE_MISMATCH", "image_ref must be 2D gray or 3D RGB", {"shape": list(image.shape)})
        height, width = image.shape[:2]

        warnings: list[str] = []
        if bbox is None:
            if not auto_detect:
                raise ToolError("E_PARAM_MISSING", "bbox is required when auto_detect is false", {})
            left, top, right, bottom = _auto_detect_plot_bbox(image)
        else:
            if len(bbox) != 4:
                raise ToolError("E_PARAM_RANGE", "bbox must contain [left, top, right, bottom]", {"bbox": bbox})
            try:
                left, top, right, bottom = [int(value) for value in bbox]
            except Exception as exc:
                raise ToolError("E_PARAM_RANGE", "bbox must contain integers", {"bbox": bbox}) from exc

        left = min(max(left, 0), width)
        right = min(max(right, 0), width)
        top = min(max(top, 0), height)
        bottom = min(max(bottom, 0), height)
        if right <= left or bottom <= top:
            raise ToolError("E_PARAM_RANGE", "bbox must define a non-empty region", {"bbox": [left, top, right, bottom]})
        if bbox is not None and [left, top, right, bottom] != [int(v) for v in bbox]:
            warnings.append("bbox clipped to image bounds")

        cropped = np.asarray(image[top:bottom, left:right])
        return write_array_result(
            array=cropped,
            out_ref=out_ref,
            tool="crop_plot_region",
            axis_time=None,
            units=meta.get("units", "normalized_pixel"),
            channels=meta.get("channels", "mono"),
            warnings=warnings,
            extra_meta={
                "image_mode": meta.get("image_mode", "gray" if cropped.ndim == 2 else "rgb"),
                "height_px": int(cropped.shape[0]),
                "width_px": int(cropped.shape[1]),
                "bbox": [int(left), int(top), int(right), int(bottom)],
                "auto_detect": bool(auto_detect),
                "source_ref": image_ref,
            },
        )
    except Exception as exc:
        return safe_error_payload(exc)


def spectrogram_image_to_matrix(
    *,
    image_ref: str,
    out_ref: str,
    colormap: str = "gray",
    invert: bool = False,
    origin: str = "upper",
    value_scale: str = "normalized",
) -> dict[str, Any]:
    try:
        image, meta = load_array(image_ref, "image_ref")
        if image.ndim not in {2, 3}:
            raise ToolError("E_SHAPE_MISMATCH", "image_ref must be 2D gray or 3D RGB", {"shape": list(image.shape)})
        origin_use = str(origin).strip().lower()
        if origin_use not in {"upper", "lower"}:
            raise ToolError("E_PARAM_RANGE", "origin must be upper|lower", {"origin": origin})
        value_scale_use = str(value_scale).strip().lower()
        if value_scale_use != "normalized":
            raise ToolError("E_PARAM_RANGE", "value_scale must be normalized", {"value_scale": value_scale})
        colormap_use = str(colormap).strip().lower()
        if colormap_use not in {"gray", "viridis", "plasma", "inferno", "magma"}:
            raise ToolError("E_PARAM_RANGE", "colormap must be gray|viridis|plasma|inferno|magma", {"colormap": colormap})

        if image.ndim == 2 or colormap_use == "gray":
            matrix = _grayscale_image_plane(image)
        else:
            lut = _colormap_lut(colormap_use)
            rgb = np.asarray(image[..., :3], dtype=np.float64)
            flat = rgb.reshape(-1, 3)
            diff = flat[:, None, :] - lut[None, :, :]
            indices = np.argmin(np.sum(np.square(diff), axis=2), axis=1)
            matrix = indices.reshape(rgb.shape[:2]).astype(np.float64) / 255.0

        matrix = np.clip(matrix, 0.0, 1.0)
        if invert:
            matrix = 1.0 - matrix
        if origin_use == "lower":
            matrix = matrix[::-1, :]

        return write_array_result(
            array=np.asarray(matrix, dtype=np.float64),
            out_ref=out_ref,
            tool="spectrogram_image_to_matrix",
            axis_time=-1,
            units="normalized_intensity",
            channels=[],
            extra_meta={
                "axis_freq": -2,
                "axis_time": -1,
                "image_origin": origin_use,
                "colormap": colormap_use,
                "invert": bool(invert),
                "value_scale": value_scale_use,
                "height_px": int(matrix.shape[0]),
                "width_px": int(matrix.shape[1]),
                "source_ref": image_ref,
            },
        )
    except Exception as exc:
        return safe_error_payload(exc)


def calibrate_spectrogram_axes(
    *,
    x_ref: str,
    out_ref: str,
    t_min: float,
    t_max: float,
    f_min: float,
    f_max: float,
    value_min: float | None = None,
    value_max: float | None = None,
    value_units: str | None = None,
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        if x.ndim < 2:
            raise ToolError("E_SHAPE_MISMATCH", "x_ref must be at least 2D (freq x time)", {"shape": list(x.shape)})
        t_min_v = float(t_min)
        t_max_v = float(t_max)
        f_min_v = float(f_min)
        f_max_v = float(f_max)
        if not t_max_v > t_min_v:
            raise ToolError("E_PARAM_RANGE", "t_max must be > t_min", {"t_min": t_min_v, "t_max": t_max_v})
        if not f_max_v > f_min_v:
            raise ToolError("E_PARAM_RANGE", "f_max must be > f_min", {"f_min": f_min_v, "f_max": f_max_v})
        value_range: list[float] | None = None
        if value_min is not None or value_max is not None:
            if value_min is None or value_max is None:
                raise ToolError("E_PARAM_MISSING", "value_min and value_max must both be provided", {"value_min": value_min, "value_max": value_max})
            value_min_v = float(value_min)
            value_max_v = float(value_max)
            if not value_max_v > value_min_v:
                raise ToolError("E_PARAM_RANGE", "value_max must be > value_min", {"value_min": value_min_v, "value_max": value_max_v})
            value_range = [value_min_v, value_max_v]

        extra_meta = dict(meta)
        extra_meta.update(
            {
                "time_range_s": [t_min_v, t_max_v],
                "freq_range_hz": [f_min_v, f_max_v],
                "time_step_s": (t_max_v - t_min_v) / max(x.shape[-1] - 1, 1),
                "freq_step_hz": (f_max_v - f_min_v) / max(x.shape[-2] - 1, 1),
                "value_range": value_range,
                "value_units": value_units,
            }
        )
        units = str(value_units) if value_units is not None else str(meta.get("units", "normalized_intensity"))

        return write_array_result(
            array=np.asarray(x),
            out_ref=out_ref,
            tool="calibrate_spectrogram_axes",
            fs=meta.get("fs"),
            axis_time=-1,
            units=units,
            channels=meta.get("channels", []),
            extra_meta=extra_meta,
        )
    except Exception as exc:
        return safe_error_payload(exc)


def summarize_spectrogram_matrix(
    *,
    S_ref: str,
    out_ref: str,
    axis_freq: int = -2,
    axis_time: int = -1,
    detect_lines: bool = True,
    detect_peaks: bool = True,
    track_tonals: bool = True,
    max_peaks_per_frame: int = 5,
) -> dict[str, Any]:
    try:
        S, meta = load_array(S_ref, "S_ref")
        S_ft = _spectral_plane_2d(S, axis_freq=axis_freq, axis_time=axis_time)
        mag = np.abs(np.asarray(S_ft, dtype=np.complex128 if np.iscomplexobj(S_ft) else np.float64))
        freqs_hz = _freq_grid_from_meta(meta, mag.shape[0])
        times_s = _time_grid_from_meta(meta, mag.shape[1])
        max_peaks_i = _validate_positive_int("max_peaks_per_frame", max_peaks_per_frame, 1)

        avg_spectrum = np.mean(mag, axis=1)
        dominant_idx = int(np.argmax(avg_spectrum))
        dominant_freq_hz = float(freqs_hz[dominant_idx])
        spectral_centroid_hz = float(np.sum(freqs_hz * avg_spectrum) / max(np.sum(avg_spectrum), np.finfo(np.float64).tiny))

        peak_count = 0
        strongest_peaks: list[tuple[float, float]] = []
        if detect_peaks:
            candidate_rows: list[tuple[float, float]] = []
            for time_index in range(mag.shape[1]):
                for _bin_index, freq_hz, value_linear, _level_db in _frame_peak_rows(
                    mag[:, time_index],
                    freqs_hz,
                    threshold_db=-18.0,
                    max_peaks=max_peaks_i,
                ):
                    candidate_rows.append((float(freq_hz), float(value_linear)))
            peak_count = len(candidate_rows)
            strongest_peaks = sorted(candidate_rows, key=lambda item: item[1], reverse=True)[: min(5, len(candidate_rows))]

        persistent_lines: list[tuple[float, float, float]] = []
        if detect_lines and mag.shape[1] > 0:
            frame_max = np.maximum(np.max(mag, axis=0, keepdims=True), np.finfo(np.float64).tiny)
            rel = 20.0 * np.log10(np.maximum(mag, np.finfo(np.float64).tiny) / frame_max)
            persistence = np.mean(rel >= -12.0, axis=1)
            active_bins = persistence >= 0.6
            idx = 0
            while idx < active_bins.size:
                if not active_bins[idx]:
                    idx += 1
                    continue
                start = idx
                while idx < active_bins.size and active_bins[idx]:
                    idx += 1
                end = idx - 1
                center = float(np.mean(freqs_hz[start : end + 1]))
                width = float(freqs_hz[end] - freqs_hz[start]) if end > start else 0.0
                score = float(np.mean(persistence[start : end + 1]))
                persistent_lines.append((center, width, score))

        tonal_tracks = 0
        if track_tonals and mag.shape[1] > 1:
            freq_step = abs(freqs_hz[1] - freqs_hz[0]) if freqs_hz.size > 1 else 1.0
            contours = _linked_spectral_contours(
                mag,
                freqs_hz,
                threshold_db=-18.0,
                max_peaks=max_peaks_i,
                max_bin_step=max(1, int(np.ceil(50.0 / max(freq_step, np.finfo(np.float64).tiny)))),
                max_gap_frames=1,
            )
            tonal_tracks = sum(1 for contour in contours if len(contour) >= 3)

        lines: list[str] = [
            "# Spectrogram Matrix Summary",
            "",
            "## Overview",
            f"- Shape: {list(S_ft.shape)}",
            f"- Dominant frequency: {dominant_freq_hz:.2f} Hz",
            f"- Spectral centroid: {spectral_centroid_hz:.2f} Hz",
            f"- Time span: {float(times_s[0]):.3f} to {float(times_s[-1]):.3f}" if times_s.size else "- Time span: unavailable",
            f"- Frequency span: {float(freqs_hz[0]):.2f} to {float(freqs_hz[-1]):.2f} Hz" if freqs_hz.size else "- Frequency span: unavailable",
            "",
            "## Structure",
            f"- Peak detections considered: {peak_count}" if detect_peaks else "- Peak detections skipped",
            f"- Persistent line candidates: {len(persistent_lines)}" if detect_lines else "- Persistent line analysis skipped",
            f"- Tonal track candidates: {tonal_tracks}" if track_tonals else "- Tonal track analysis skipped",
        ]
        if strongest_peaks:
            lines.append("")
            lines.append("## Strongest Peaks")
            for freq_hz, value in strongest_peaks:
                lines.append(f"- {freq_hz:.2f} Hz (value {value:.4g})")
        if persistent_lines:
            lines.append("")
            lines.append("## Persistent Line Candidates")
            for center_hz, width_hz, score in persistent_lines[:5]:
                lines.append(f"- Center {center_hz:.2f} Hz, width {width_hz:.2f} Hz, persistence {score:.2f}")
        lines.extend(
            [
                "",
                "## Caveat",
                "- This is a convenience summary of a spectrogram-like matrix; interpretations are limited by calibration, dynamic range, and whether the matrix came from original numeric data or a rendered image.",
            ]
        )

        payload = write_text_result(
            text="\n".join(lines) + "\n",
            out_ref=out_ref,
            tool="summarize_spectrogram_matrix",
            extra_meta={
                "peak_count": peak_count,
                "persistent_line_count": int(len(persistent_lines)),
                "tonal_track_count": int(tonal_tracks),
                "detect_lines": bool(detect_lines),
                "detect_peaks": bool(detect_peaks),
                "track_tonals": bool(track_tonals),
                "source_ref": S_ref,
            },
        )
        payload["peak_count"] = peak_count
        payload["persistent_line_count"] = int(len(persistent_lines))
        payload["tonal_track_count"] = int(tonal_tracks)
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def save_matplotlib_plot(
    *,
    out_ref: str,
    plot_type: str,
    data_ref: str | None = None,
    x_ref: str | None = None,
    y_ref: str | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    cmap: str = "viridis",
    origin: str = "upper",
    aspect: str = "auto",
    interpolation: str = "nearest",
    colorbar: bool = False,
    grid: bool = False,
    dpi: int = 150,
    fig_width: float = 8.0,
    fig_height: float = 4.5,
    vmin: float | None = None,
    vmax: float | None = None,
    alpha: float | None = None,
    s: float | None = 20.0,
    fmt: str = "-",
    marker: str | None = None,
    linestyle: str | None = None,
    color: str | None = None,
) -> dict[str, Any]:
    try:
        plot_type_use = str(plot_type).strip().lower()
        if plot_type_use not in {"plot", "scatter", "imshow", "matshow"}:
            raise ToolError("E_PARAM_RANGE", "plot_type must be plot|scatter|imshow|matshow", {"plot_type": plot_type})

        origin_use = str(origin).strip().lower()
        if origin_use not in {"upper", "lower"}:
            raise ToolError("E_PARAM_RANGE", "origin must be upper|lower", {"origin": origin})

        aspect_use = str(aspect).strip().lower()
        if aspect_use not in {"auto", "equal"}:
            raise ToolError("E_PARAM_RANGE", "aspect must be auto|equal", {"aspect": aspect})

        dpi_i = _validate_positive_int("dpi", dpi, 1)
        fig_width_f = _validate_positive_float("fig_width", fig_width)
        fig_height_f = _validate_positive_float("fig_height", fig_height)
        alpha_f = _validate_optional_alpha(alpha)
        size_f = _validate_optional_float("s", s)
        vmin_f = _validate_optional_float("vmin", vmin)
        vmax_f = _validate_optional_float("vmax", vmax)
        if vmin_f is not None and vmax_f is not None and vmax_f <= vmin_f:
            raise ToolError("E_PARAM_RANGE", "vmax must be > vmin", {"vmin": vmin_f, "vmax": vmax_f})

        plt = _import_matplotlib_pyplot()
        fig, ax = plt.subplots(figsize=(fig_width_f, fig_height_f), constrained_layout=True)
        warnings_out: list[str] = []

        try:
            if plot_type_use in {"plot", "scatter"}:
                x, y, y_meta = _resolve_plot_series(data_ref=data_ref, x_ref=x_ref, y_ref=y_ref)
                if colorbar:
                    warnings_out.append("colorbar ignored for plot/scatter")
                if plot_type_use == "plot":
                    _render_line_plot(
                        ax,
                        x=x,
                        y=np.asarray(y, dtype=np.float64),
                        meta=y_meta,
                        fmt=fmt,
                        marker=marker,
                        linestyle=linestyle,
                        color=color,
                        alpha=alpha_f,
                    )
                else:
                    _render_scatter_plot(
                        ax,
                        x=x,
                        y=np.asarray(y, dtype=np.float64),
                        meta=y_meta,
                        color=color,
                        alpha=alpha_f,
                        marker=marker,
                        size=size_f,
                    )
            else:
                if data_ref is None:
                    raise ToolError("E_PARAM_MISSING", "imshow/matshow require data_ref", {})
                data, _ = _load_real_array(data_ref, "data_ref")
                if data.ndim != 2:
                    raise ToolError("E_SHAPE_MISMATCH", "imshow/matshow data_ref must be 2D", {"shape": list(data.shape)})
                if plot_type_use == "imshow":
                    artist = ax.imshow(
                        data,
                        cmap=cmap,
                        origin=origin_use,
                        aspect=aspect_use,
                        interpolation=interpolation,
                        vmin=vmin_f,
                        vmax=vmax_f,
                        alpha=alpha_f,
                    )
                else:
                    artist = ax.matshow(
                        data,
                        cmap=cmap,
                        vmin=vmin_f,
                        vmax=vmax_f,
                        alpha=alpha_f,
                    )
                    ax.set_aspect(aspect_use)
                    if origin_use == "lower":
                        ax.invert_yaxis()
                if colorbar:
                    fig.colorbar(artist, ax=ax)

            if title:
                ax.set_title(title)
            if xlabel:
                ax.set_xlabel(xlabel)
            if ylabel:
                ax.set_ylabel(ylabel)
            if grid:
                ax.grid(True)

            return _save_rendered_figure(
                fig,
                out_ref=out_ref,
                tool="save_matplotlib_plot",
                plot_type=plot_type_use,
                dpi=dpi_i,
                warnings=warnings_out,
                extra_meta={
                    "plot_title": title,
                    "xlabel": xlabel,
                    "ylabel": ylabel,
                    "cmap": cmap if plot_type_use in {"imshow", "matshow"} else None,
                    "origin": origin_use if plot_type_use in {"imshow", "matshow"} else None,
                    "aspect": aspect_use if plot_type_use in {"imshow", "matshow"} else None,
                },
            )
        finally:
            plt.close(fig)
    except Exception as exc:
        return safe_error_payload(exc)


def save_spectrogram_image(
    *,
    S_ref: str,
    out_ref: str,
    channel: int = 0,
    cmap: str = "magma",
    origin: str = "lower",
    colorbar: bool = True,
    db_scale: bool = True,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    dpi: int = 150,
    fig_width: float = 8.0,
    fig_height: float = 4.5,
    vmin: float | None = None,
    vmax: float | None = None,
) -> dict[str, Any]:
    try:
        origin_use = str(origin).strip().lower()
        if origin_use not in {"upper", "lower"}:
            raise ToolError("E_PARAM_RANGE", "origin must be upper|lower", {"origin": origin})

        dpi_i = _validate_positive_int("dpi", dpi, 1)
        fig_width_f = _validate_positive_float("fig_width", fig_width)
        fig_height_f = _validate_positive_float("fig_height", fig_height)
        channel_i = int(channel)
        if channel_i < 0:
            raise ToolError("E_PARAM_RANGE", "channel must be >= 0", {"channel": channel})
        vmin_f = _validate_optional_float("vmin", vmin)
        vmax_f = _validate_optional_float("vmax", vmax)
        if vmin_f is not None and vmax_f is not None and vmax_f <= vmin_f:
            raise ToolError("E_PARAM_RANGE", "vmax must be > vmin", {"vmin": vmin_f, "vmax": vmax_f})

        S, meta = _load_real_array(S_ref, "S_ref")
        plane, plane_meta = _spectrogram_plane_with_meta(S, meta, channel_i)
        plane_plot = np.asarray(plane, dtype=np.float64)
        warnings_out: list[str] = []

        units = str(plane_meta.get("units", "") or "")
        if db_scale and "db" not in units.lower():
            power_value = plane_meta.get("power", 2.0)
            try:
                power_f = float(power_value)
            except Exception:
                power_f = 2.0
            scale = 20.0 if math.isclose(power_f, 1.0, rel_tol=1e-9, abs_tol=1e-9) else 10.0
            plane_plot = scale * np.log10(np.maximum(plane_plot, np.finfo(np.float64).tiny))
            units = "dB"
        elif db_scale and "db" in units.lower():
            warnings_out.append("db_scale requested but S_ref already appears to be in dB")

        extent, default_xlabel, default_ylabel = _spectrogram_plot_geometry(plane_meta, plane_plot.shape[0], plane_plot.shape[1])
        xlabel_use = xlabel or default_xlabel
        ylabel_use = ylabel or default_ylabel

        plt = _import_matplotlib_pyplot()
        fig, ax = plt.subplots(figsize=(fig_width_f, fig_height_f), constrained_layout=True)
        try:
            artist = ax.imshow(
                plane_plot,
                cmap=cmap,
                origin=origin_use,
                aspect="auto",
                interpolation="nearest",
                extent=extent,
                vmin=vmin_f,
                vmax=vmax_f,
            )
            ax.set_xlabel(xlabel_use)
            ax.set_ylabel(ylabel_use)
            if title:
                ax.set_title(title)
            if colorbar:
                colorbar_obj = fig.colorbar(artist, ax=ax)
                if units:
                    colorbar_obj.set_label(units)

            return _save_rendered_figure(
                fig,
                out_ref=out_ref,
                tool="save_spectrogram_image",
                plot_type="spectrogram",
                dpi=dpi_i,
                warnings=warnings_out,
                extra_meta={
                    "channel": channel_i,
                    "xlabel": xlabel_use,
                    "ylabel": ylabel_use,
                    "cmap": cmap,
                    "origin": origin_use,
                    "db_scale": bool(db_scale),
                },
            )
        finally:
            plt.close(fig)
    except Exception as exc:
        return safe_error_payload(exc)


def write_array_literal(
    *,
    values: Any,
    out_ref: str,
    dtype: str = "float64",
    shape: list[int] | None = None,
    fs: float | None = None,
    axis_time: int | None = None,
    units: str = "normalized",
) -> dict[str, Any]:
    try:
        try:
            dtype_use = np.dtype(dtype)
        except Exception as exc:
            raise ToolError("E_PARAM_RANGE", "dtype must be a valid NumPy dtype string", {"dtype": dtype}) from exc
        if dtype_use.kind not in {"b", "i", "u", "f", "c"}:
            raise ToolError("E_DTYPE_UNSUPPORTED", "dtype must be numeric", {"dtype": str(dtype_use)})

        array = np.asarray(values, dtype=dtype_use)
        if array.ndim == 0:
            array = array.reshape(1)

        if shape is not None:
            try:
                shape_values = [int(dim) for dim in shape]
            except Exception as exc:
                raise ToolError("E_PARAM_RANGE", "shape must contain integers", {"shape": shape}) from exc
            if any(dim < 0 for dim in shape_values):
                raise ToolError("E_PARAM_RANGE", "shape dimensions must be >= 0", {"shape": shape_values})
            expected_size = int(np.prod(shape_values, dtype=np.int64))
            if expected_size != int(array.size):
                raise ToolError(
                    "E_SHAPE_MISMATCH",
                    "shape is incompatible with values",
                    {"shape": shape_values, "size": int(array.size)},
                )
            array = array.reshape(shape_values)

        return write_array_result(
            array=np.asarray(array),
            out_ref=out_ref,
            tool="write_array_literal",
            fs=fs,
            axis_time=axis_time,
            units=str(units),
            channels=[],
            extra_meta={"source": "literal"},
        )
    except Exception as exc:
        return safe_error_payload(exc)


def array_head(*, x_ref: str, rows: int = 8, cols: int = 8) -> dict[str, Any]:
    try:
        rows_i = _validate_positive_int("rows", rows, 1)
        cols_i = _validate_positive_int("cols", cols, 1)
        x, meta = load_array(x_ref, "x_ref")

        payload: dict[str, Any] = {
            "ok": True,
            "x_ref": x_ref,
            "shape": list(x.shape),
            "dtype": str(x.dtype),
            "axis_time": meta.get("axis_time"),
            "units": meta.get("units"),
            "columns": meta.get("columns"),
            "warnings": [],
        }

        columns_meta = meta.get("columns")
        if x.ndim == 0:
            payload["value"] = _json_safe_scalar(x.item())
        elif x.ndim == 1:
            head = np.asarray(x[:rows_i])
            payload["values"] = _json_safe_array_preview(head)
            payload["rows_returned"] = int(head.shape[0])
            payload["truncated"] = bool(x.shape[0] > head.shape[0])
        elif x.ndim == 2:
            head = np.asarray(x[:rows_i, :cols_i])
            payload["rows_returned"] = int(head.shape[0])
            payload["cols_returned"] = int(head.shape[1]) if head.ndim == 2 else 0
            payload["truncated_rows"] = bool(x.shape[0] > head.shape[0])
            payload["truncated_cols"] = bool(x.shape[1] > head.shape[1])
            if isinstance(columns_meta, list) and len(columns_meta) == x.shape[1] and cols_i >= x.shape[1]:
                payload["rows"] = _table_preview_rows(np.asarray(x[:rows_i]), columns_meta, rows_i)
            else:
                payload["values"] = _json_safe_array_preview(head)
        else:
            raise ToolError("E_SHAPE_MISMATCH", "array_head supports only scalar, 1D, or 2D arrays", {"shape": list(x.shape)})

        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def topk_rows(
    *,
    x_ref: str,
    out_ref: str,
    k: int = 10,
    column: int = -1,
    descending: bool = True,
) -> dict[str, Any]:
    try:
        k_i = _validate_positive_int("k", k, 1)
        x, meta = load_array(x_ref, "x_ref")
        if np.iscomplexobj(x):
            raise ToolError("E_DTYPE_UNSUPPORTED", "topk_rows requires a real-valued array", {"dtype": str(x.dtype)})

        if x.ndim == 1:
            values = np.asarray(x, dtype=np.float64)
            table = np.column_stack((np.arange(values.shape[0], dtype=np.float64), values))
            columns = ["source_index", "value"]
            column_i = 1
        elif x.ndim == 2:
            table = np.asarray(x)
            column_i = _normalize_table_column(column, table.shape[1], "column")
            columns_meta = meta.get("columns")
            columns = columns_meta if isinstance(columns_meta, list) and len(columns_meta) == table.shape[1] else []
        else:
            raise ToolError("E_SHAPE_MISMATCH", "topk_rows supports only 1D or 2D arrays", {"shape": list(x.shape)})

        if table.shape[0] == 0:
            subset = table[:0]
            order = np.empty((0,), dtype=np.int64)
        else:
            order = np.argsort(np.asarray(table[:, column_i], dtype=np.float64), kind="stable")
            if bool(descending):
                order = order[::-1]
            order = order[:k_i]
            subset = table[order]

        payload = write_array_result(
            array=np.asarray(subset),
            out_ref=out_ref,
            tool="topk_rows",
            fs=meta.get("fs"),
            axis_time=None,
            units=meta.get("units", "normalized"),
            channels=[],
            extra_meta={
                "columns": columns if columns else None,
                "source_ref": x_ref,
                "source_shape": list(x.shape),
                "sort_column": int(column_i),
                "sort_column_name": columns[column_i] if columns else None,
                "descending": bool(descending),
            },
        )
        payload["count"] = int(subset.shape[0]) if subset.ndim > 0 else int(subset.size)
        payload["selected_indices"] = order.astype(np.int64).tolist()
        if columns:
            payload["rows"] = _table_preview_rows(np.asarray(subset), columns, min(k_i, subset.shape[0]))
        else:
            payload["values"] = _json_safe_array_preview(np.asarray(subset))
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def fftfreq(*, n: int, fs: float, out_ref: str | None = None) -> dict[str, Any]:
    try:
        n_i = _validate_positive_int("n", n, 1)
        fs_val = _resolve_fs(fs, {})

        freqs = np.fft.fftfreq(n_i, d=1.0 / fs_val)
        if out_ref is None:
            return {"ok": True, "freq_hz": freqs.tolist(), "warnings": []}
        return write_array_result(
            array=freqs.astype(np.float64, copy=False),
            out_ref=out_ref,
            tool="fftfreq",
            fs=fs_val,
            axis_time=None,
            units="Hz",
            channels=[],
        )
    except Exception as exc:
        return safe_error_payload(exc)


def rfftfreq(*, n: int, fs: float, out_ref: str | None = None) -> dict[str, Any]:
    try:
        n_i = _validate_positive_int("n", n, 1)
        fs_val = _resolve_fs(fs, {})

        freqs = np.fft.rfftfreq(n_i, d=1.0 / fs_val)
        if out_ref is None:
            return {"ok": True, "freq_hz": freqs.tolist(), "warnings": []}
        return write_array_result(
            array=freqs.astype(np.float64, copy=False),
            out_ref=out_ref,
            tool="rfftfreq",
            fs=fs_val,
            axis_time=None,
            units="Hz",
            channels=[],
        )
    except Exception as exc:
        return safe_error_payload(exc)


def fft(*, x_ref: str, out_ref: str, n: int | None = None, axis: int = -1, norm: str = "backward") -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        axis_n = _normalize_axis(axis, x.ndim)
        n_use = None if n is None else _validate_positive_int("n", n, 1)
        norm_use = _validate_fft_norm(norm)
        X = np.fft.fft(x, n=n_use, axis=axis_n, norm=norm_use)
        X = X.astype(_complex_dtype_for_input(x), copy=False)

        return write_array_result(
            array=X,
            out_ref=out_ref,
            tool="fft",
            fs=meta.get("fs"),
            axis_time=meta.get("axis_time", -1),
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
        )
    except Exception as exc:
        return safe_error_payload(exc)


def ifft(*, X_ref: str, out_ref: str, n: int | None = None, axis: int = -1, norm: str = "backward") -> dict[str, Any]:
    try:
        X, meta = load_array(X_ref, "X_ref")
        axis_n = _normalize_axis(axis, X.ndim)
        n_use = None if n is None else _validate_positive_int("n", n, 1)
        norm_use = _validate_fft_norm(norm)
        x = np.fft.ifft(X, n=n_use, axis=axis_n, norm=norm_use)
        x = x.astype(_complex_dtype_for_input(X), copy=False)

        return write_array_result(
            array=x,
            out_ref=out_ref,
            tool="ifft",
            fs=meta.get("fs"),
            axis_time=meta.get("axis_time", -1),
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
        )
    except Exception as exc:
        return safe_error_payload(exc)


def time_vector(*, n: int, fs: float, out_ref: str) -> dict[str, Any]:
    try:
        n_i = _validate_positive_int("n", n, 1)
        fs_val = _resolve_fs(fs, {})
        t = (np.arange(n_i, dtype=np.float64) / fs_val).astype(np.float64, copy=False)
        return write_array_result(
            array=t,
            out_ref=out_ref,
            tool="time_vector",
            fs=fs_val,
            axis_time=-1,
            units="s",
            channels=[],
        )
    except Exception as exc:
        return safe_error_payload(exc)


def sample_to_time(*, sample_idx: int, fs: float) -> dict[str, Any]:
    try:
        sample_idx_i = int(sample_idx)
        fs_val = _resolve_fs(fs, {})
        return {
            "ok": True,
            "sample_idx": sample_idx_i,
            "time_s": sample_idx_i / fs_val,
            "warnings": [],
        }
    except Exception as exc:
        return safe_error_payload(exc)


def time_to_sample(*, t: float, fs: float, rounding: str = "nearest") -> dict[str, Any]:
    try:
        fs_val = _resolve_fs(fs, {})
        if rounding not in {"nearest", "floor", "ceil"}:
            raise ToolError("E_PARAM_RANGE", "rounding must be nearest|floor|ceil", {"rounding": rounding})

        sample = float(t) * fs_val
        if rounding == "nearest":
            sample_idx = int(np.rint(sample))
        elif rounding == "floor":
            sample_idx = int(np.floor(sample))
        else:
            sample_idx = int(np.ceil(sample))

        return {
            "ok": True,
            "time_s": float(t),
            "sample_idx": sample_idx,
            "rounding": rounding,
            "warnings": [],
        }
    except Exception as exc:
        return safe_error_payload(exc)


def freq_to_bin(*, f: float, fs: float, n: int, one_sided: bool = True) -> dict[str, Any]:
    try:
        fs_val = _resolve_fs(fs, {})
        n_i = _validate_positive_int("n", n, 1)
        freq = float(f)
        if one_sided:
            if freq < 0 or freq > fs_val / 2.0:
                raise ToolError("E_PARAM_RANGE", "f must be in [0, fs/2] for one_sided=True", {"f": freq, "fs": fs_val})
            bins = np.fft.rfftfreq(n_i, d=1.0 / fs_val)
        else:
            bins = np.fft.fftfreq(n_i, d=1.0 / fs_val)

        bin_index = int(np.argmin(np.abs(bins - freq)))
        return {
            "ok": True,
            "f_hz": freq,
            "bin_index": bin_index,
            "one_sided": bool(one_sided),
            "warnings": [],
        }
    except Exception as exc:
        return safe_error_payload(exc)


def bin_to_freq(*, k: int, fs: float, n: int, one_sided: bool = True) -> dict[str, Any]:
    try:
        fs_val = _resolve_fs(fs, {})
        n_i = _validate_positive_int("n", n, 1)
        bins = np.fft.rfftfreq(n_i, d=1.0 / fs_val) if one_sided else np.fft.fftfreq(n_i, d=1.0 / fs_val)
        k_i = int(k)
        if k_i < 0 or k_i >= bins.shape[0]:
            raise ToolError("E_PARAM_RANGE", "k is out of valid bin range", {"k": k_i, "n_bins": int(bins.shape[0])})

        return {
            "ok": True,
            "bin_index": k_i,
            "f_hz": float(bins[k_i]),
            "one_sided": bool(one_sided),
            "warnings": [],
        }
    except Exception as exc:
        return safe_error_payload(exc)


def rfft(*, x_ref: str, out_ref: str, n: int | None = None, axis: int = -1, norm: str = "backward") -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        if np.iscomplexobj(x):
            raise ToolError("E_DTYPE_UNSUPPORTED", "rfft input must be real-valued", {"dtype": str(x.dtype)})

        axis_n = _normalize_axis(axis, x.ndim)
        n_use = None if n is None else _validate_positive_int("n", n, 1)
        norm_use = _validate_fft_norm(norm)
        X = np.fft.rfft(x, n=n_use, axis=axis_n, norm=norm_use)
        X = X.astype(np.complex64 if x.dtype == np.float32 else np.complex128, copy=False)

        return write_array_result(
            array=X,
            out_ref=out_ref,
            tool="rfft",
            fs=meta.get("fs"),
            axis_time=meta.get("axis_time", -1),
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
        )
    except Exception as exc:
        return safe_error_payload(exc)


def irfft(
    *,
    X_ref: str,
    out_ref: str,
    n: int | None = None,
    axis: int = -1,
    norm: str = "backward",
) -> dict[str, Any]:
    try:
        X, meta = load_array(X_ref, "X_ref")
        if not np.iscomplexobj(X):
            raise ToolError("E_DTYPE_UNSUPPORTED", "irfft input must be complex-valued", {"dtype": str(X.dtype)})

        axis_n = _normalize_axis(axis, X.ndim)
        n_use = None if n is None else _validate_positive_int("n", n, 1)
        norm_use = _validate_fft_norm(norm)
        x = np.fft.irfft(X, n=n_use, axis=axis_n, norm=norm_use)
        x = x.astype(np.float32 if X.dtype == np.complex64 else np.float64, copy=False)

        return write_array_result(
            array=x,
            out_ref=out_ref,
            tool="irfft",
            fs=meta.get("fs"),
            axis_time=meta.get("axis_time", -1),
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
        )
    except Exception as exc:
        return safe_error_payload(exc)


def window_hann(*, n: int, out_ref: str, periodic: bool = False) -> dict[str, Any]:
    try:
        n_i = _validate_positive_int("n", n, 1)
        window = spsig.windows.hann(M=n_i, sym=not periodic).astype(np.float64, copy=False)
        return write_array_result(
            array=window,
            out_ref=out_ref,
            tool="window_hann",
            axis_time=-1,
            units="linear",
            channels="mono",
        )
    except Exception as exc:
        return safe_error_payload(exc)


def window_hamming(*, n: int, out_ref: str, periodic: bool = False) -> dict[str, Any]:
    try:
        n_i = _validate_positive_int("n", n, 1)
        window = spsig.windows.hamming(M=n_i, sym=not periodic).astype(np.float64, copy=False)
        return write_array_result(
            array=window,
            out_ref=out_ref,
            tool="window_hamming",
            axis_time=-1,
            units="linear",
            channels="mono",
        )
    except Exception as exc:
        return safe_error_payload(exc)


def window_blackman(*, n: int, out_ref: str, periodic: bool = False) -> dict[str, Any]:
    try:
        n_i = _validate_positive_int("n", n, 1)
        window = spsig.windows.blackman(M=n_i, sym=not periodic).astype(np.float64, copy=False)
        return write_array_result(
            array=window,
            out_ref=out_ref,
            tool="window_blackman",
            axis_time=-1,
            units="linear",
            channels="mono",
        )
    except Exception as exc:
        return safe_error_payload(exc)


def frame(
    *,
    x_ref: str,
    out_ref: str,
    frame_len: int,
    hop_len: int,
    axis: int = -1,
    pad: bool = False,
    pad_mode: str = "constant",
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        frame_len_i = _validate_positive_int("frame_len", frame_len, 1)
        hop_len_i = _validate_positive_int("hop_len", hop_len, 1)
        if hop_len_i > frame_len_i:
            raise ToolError("E_PARAM_RANGE", "hop_len must be <= frame_len", {"hop_len": hop_len_i, "frame_len": frame_len_i})

        axis_n = _normalize_axis(axis, x.ndim)
        x_m = np.moveaxis(x, axis_n, -1)
        n_samples = int(x_m.shape[-1])

        if n_samples < frame_len_i:
            if not pad:
                frames_m = np.empty(x_m.shape[:-1] + (0, frame_len_i), dtype=x.dtype)
            else:
                pad_amt = frame_len_i - n_samples
                x_m = np.pad(x_m, [(0, 0)] * (x_m.ndim - 1) + [(0, pad_amt)], mode=pad_mode)
                w = np.lib.stride_tricks.sliding_window_view(x_m, frame_len_i, axis=-1)
                frames_m = w[..., ::hop_len_i, :]
        else:
            if pad:
                rem = (n_samples - frame_len_i) % hop_len_i
                if rem != 0:
                    pad_amt = hop_len_i - rem
                    x_m = np.pad(x_m, [(0, 0)] * (x_m.ndim - 1) + [(0, pad_amt)], mode=pad_mode)
            w = np.lib.stride_tricks.sliding_window_view(x_m, frame_len_i, axis=-1)
            frames_m = w[..., ::hop_len_i, :]

        out = np.moveaxis(frames_m, -2, axis_n)
        out = np.moveaxis(out, -1, axis_n + 1)

        return write_array_result(
            array=np.asarray(out),
            out_ref=out_ref,
            tool="frame",
            fs=meta.get("fs"),
            axis_time=axis_n + 1,
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
        )
    except ValueError as exc:
        return safe_error_payload(ToolError("E_PARAM_RANGE", "Invalid frame/pad configuration", {"message": str(exc)}))
    except Exception as exc:
        return safe_error_payload(exc)


def overlap_add(
    *,
    frames_ref: str,
    out_ref: str,
    hop_len: int,
    axis_frame: int = -2,
    axis_sample: int = -1,
    length: int | None = None,
) -> dict[str, Any]:
    try:
        frames, meta = load_array(frames_ref, "frames_ref")
        hop_len_i = _validate_positive_int("hop_len", hop_len, 1)
        if frames.ndim < 2:
            raise ToolError("E_SHAPE_MISMATCH", "frames_ref must have at least 2 dimensions", {"shape": list(frames.shape)})

        axis_frame_n = _normalize_axis(axis_frame, frames.ndim)
        axis_sample_n = _normalize_axis(axis_sample, frames.ndim)
        if axis_frame_n == axis_sample_n:
            raise ToolError("E_AXIS_INVALID", "axis_frame and axis_sample must be different", {"axis_frame": axis_frame, "axis_sample": axis_sample})

        frames_m = np.moveaxis(frames, (axis_frame_n, axis_sample_n), (-2, -1))
        n_frames = int(frames_m.shape[-2])
        frame_len = int(frames_m.shape[-1])
        out_len = 0 if n_frames == 0 else hop_len_i * (n_frames - 1) + frame_len

        y = np.zeros(frames_m.shape[:-2] + (out_len,), dtype=frames_m.dtype)
        for i in range(n_frames):
            start = i * hop_len_i
            y[..., start : start + frame_len] += frames_m[..., i, :]

        if length is not None:
            length_i = _validate_positive_int("length", length, 1)
            if y.shape[-1] > length_i:
                y = y[..., :length_i]
            elif y.shape[-1] < length_i:
                y = np.pad(y, [(0, 0)] * (y.ndim - 1) + [(0, length_i - y.shape[-1])], mode="constant")

        target_time_axis = min(axis_frame_n, axis_sample_n)
        out = np.moveaxis(y, -1, target_time_axis)
        return write_array_result(
            array=np.asarray(out),
            out_ref=out_ref,
            tool="overlap_add",
            fs=meta.get("fs"),
            axis_time=target_time_axis,
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
        )
    except Exception as exc:
        return safe_error_payload(exc)


def stft(
    *,
    x_ref: str,
    out_ref: str,
    fs: float,
    frame_len: int,
    hop_len: int,
    n_fft: int | None = None,
    window: str = "hann",
    center: bool = True,
    pad_mode: str = "reflect",
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        axis_time_meta = meta.get("axis_time", -1)
        axis_time = -1 if axis_time_meta is None else _normalize_axis(axis_time_meta, x.ndim)
        x_time_last = np.moveaxis(x, axis_time, -1)
        fs_val = _resolve_fs(fs, {})
        X, _, _ = _stft_core(
            x_time_last,
            fs=fs_val,
            frame_len=frame_len,
            hop_len=hop_len,
            n_fft=n_fft,
            window=window,
            center=bool(center),
            pad_mode=pad_mode,
        )
        return write_array_result(
            array=X,
            out_ref=out_ref,
            tool="stft",
            fs=fs_val,
            axis_time=-1,
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
        )
    except Exception as exc:
        return safe_error_payload(exc)


def istft(
    *,
    X_ref: str,
    out_ref: str,
    fs: float,
    frame_len: int,
    hop_len: int,
    n_fft: int | None = None,
    window: str = "hann",
    center: bool = True,
    length: int | None = None,
) -> dict[str, Any]:
    try:
        X, meta = load_array(X_ref, "X_ref")
        fs_val = _resolve_fs(fs, {})
        x = _istft_core(
            X,
            fs=fs_val,
            frame_len=frame_len,
            hop_len=hop_len,
            n_fft=n_fft,
            window=window,
            center=bool(center),
            length=length,
        )
        return write_array_result(
            array=x,
            out_ref=out_ref,
            tool="istft",
            fs=fs_val,
            axis_time=-1,
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
        )
    except Exception as exc:
        return safe_error_payload(exc)


def spectrogram(
    *,
    x_ref: str,
    out_ref: str,
    fs: float,
    frame_len: int,
    hop_len: int,
    n_fft: int | None = None,
    window: str = "hann",
    power: float = 2.0,
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        fs_val = _resolve_fs(fs, {})
        frame_len_i = _validate_positive_int("frame_len", frame_len, 1)
        hop_len_i = _validate_positive_int("hop_len", hop_len, 1)
        if hop_len_i > frame_len_i:
            raise ToolError("E_PARAM_RANGE", "hop_len must be <= frame_len", {"hop_len": hop_len_i, "frame_len": frame_len_i})
        if power <= 0:
            raise ToolError("E_PARAM_RANGE", "power must be > 0", {"power": power})

        n_fft_i = frame_len_i if n_fft is None else _validate_positive_int("n_fft", n_fft, 1)
        if n_fft_i < frame_len_i:
            raise ToolError("E_PARAM_RANGE", "n_fft must be >= frame_len", {"n_fft": n_fft_i, "frame_len": frame_len_i})

        _, _, zxx = spsig.stft(
            x,
            fs=fs_val,
            window=window,
            nperseg=frame_len_i,
            noverlap=frame_len_i - hop_len_i,
            nfft=n_fft_i,
            detrend=False,
            return_onesided=True,
            boundary=None,
            padded=False,
            axis=-1,
        )
        out = np.abs(zxx) ** float(power)
        return write_array_result(
            array=np.asarray(out, dtype=np.float64),
            out_ref=out_ref,
            tool="spectrogram",
            fs=fs_val,
            axis_time=-1,
            units=f"amplitude^{power}",
            channels=meta.get("channels", "mono"),
            extra_meta={"frame_len": frame_len_i, "hop_len": hop_len_i, "n_fft": n_fft_i, "power": float(power)},
        )
    except ValueError as exc:
        return safe_error_payload(ToolError("E_PARAM_RANGE", "Invalid spectrogram configuration", {"message": str(exc)}))
    except Exception as exc:
        return safe_error_payload(exc)


def lofar_spectrogram(
    *,
    x_ref: str,
    out_ref: str,
    fs: float,
    frame_len: int,
    hop_len: int,
    n_fft: int | None = None,
    averaging: int | None = None,
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        axis_time_meta = meta.get("axis_time", -1)
        axis_time = -1 if axis_time_meta is None else _normalize_axis(axis_time_meta, x.ndim)
        x_time_last = np.moveaxis(x, axis_time, -1)
        fs_val = _resolve_fs(fs, {})

        X, _, _ = _stft_core(
            x_time_last,
            fs=fs_val,
            frame_len=frame_len,
            hop_len=hop_len,
            n_fft=n_fft,
            window="hann",
            center=True,
            pad_mode="reflect",
        )
        power = np.abs(X).astype(np.float64, copy=False) ** 2.0
        averaging_i = None if averaging is None else _validate_positive_int("averaging", averaging, 1)
        if averaging_i is not None and averaging_i > 1:
            power = _moving_average_last(power, averaging_i)

        lofar = 10.0 * np.log10(np.maximum(power, np.finfo(np.float64).tiny))
        return write_array_result(
            array=np.asarray(lofar, dtype=np.float64),
            out_ref=out_ref,
            tool="lofar_spectrogram",
            fs=fs_val,
            axis_time=-1,
            units="dB power",
            channels=meta.get("channels", "mono"),
            extra_meta={"averaging": averaging_i, "frame_len": int(frame_len), "hop_len": int(hop_len), "n_fft": int(frame_len if n_fft is None else n_fft)},
        )
    except Exception as exc:
        return safe_error_payload(exc)


def welch_psd(
    *,
    x_ref: str,
    out_ref: str,
    fs: float,
    nperseg: int,
    noverlap: int | None = None,
    window: str = "hann",
    scaling: str = "density",
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        fs_val = _resolve_fs(fs, {})
        nperseg_i = _validate_positive_int("nperseg", nperseg, 1)
        noverlap_i = 0 if noverlap is None else _validate_positive_int("noverlap", noverlap, 0)
        if noverlap_i >= nperseg_i:
            raise ToolError("E_PARAM_RANGE", "noverlap must be < nperseg", {"noverlap": noverlap_i, "nperseg": nperseg_i})
        if scaling not in {"density", "spectrum"}:
            raise ToolError("E_PARAM_RANGE", "scaling must be density|spectrum", {"scaling": scaling})

        _, pxx = spsig.welch(
            x,
            fs=fs_val,
            window=window,
            nperseg=nperseg_i,
            noverlap=noverlap_i,
            scaling=scaling,
            return_onesided=True,
            axis=-1,
        )
        units = "power/Hz" if scaling == "density" else "power"
        return write_array_result(
            array=np.asarray(pxx),
            out_ref=out_ref,
            tool="welch_psd",
            fs=fs_val,
            axis_time=None,
            units=units,
            channels=meta.get("channels", "mono"),
        )
    except ValueError as exc:
        return safe_error_payload(ToolError("E_PARAM_RANGE", "Invalid Welch configuration", {"message": str(exc)}))
    except Exception as exc:
        return safe_error_payload(exc)


def csd(
    *,
    x_ref: str,
    y_ref: str,
    out_ref: str,
    fs: float,
    nperseg: int,
    noverlap: int | None = None,
    window: str = "hann",
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        y, y_meta = load_array(y_ref, "y_ref")
        axis_x = -1 if meta.get("axis_time") is None else _normalize_axis(meta.get("axis_time", -1), x.ndim)
        axis_y = -1 if y_meta.get("axis_time") is None else _normalize_axis(y_meta.get("axis_time", -1), y.ndim)
        x_time_last = np.moveaxis(x, axis_x, -1)
        y_time_last = np.moveaxis(y, axis_y, -1)
        if x_time_last.ndim != y_time_last.ndim or x_time_last.shape[:-1] != y_time_last.shape[:-1]:
            raise ToolError("E_SHAPE_MISMATCH", "x_ref and y_ref must match on non-time axes", {"x_shape": list(x.shape), "y_shape": list(y.shape)})

        fs_val = _resolve_fs(fs, {})
        nperseg_i = _validate_positive_int("nperseg", nperseg, 1)
        noverlap_i = 0 if noverlap is None else _validate_positive_int("noverlap", noverlap, 0)
        if noverlap_i >= nperseg_i:
            raise ToolError("E_PARAM_RANGE", "noverlap must be < nperseg", {"noverlap": noverlap_i, "nperseg": nperseg_i})

        _, pxy = spsig.csd(
            x_time_last,
            y_time_last,
            fs=fs_val,
            window=window,
            nperseg=nperseg_i,
            noverlap=noverlap_i,
            return_onesided=True,
            axis=-1,
        )
        pxy = np.asarray(pxy).astype(_complex_dtype_for_input(np.asarray(pxy)), copy=False)
        return write_array_result(
            array=pxy,
            out_ref=out_ref,
            tool="csd",
            fs=fs_val,
            axis_time=None,
            units="cross-power/Hz",
            channels=meta.get("channels", "mono"),
        )
    except ValueError as exc:
        return safe_error_payload(ToolError("E_PARAM_RANGE", "Invalid CSD configuration", {"message": str(exc)}))
    except Exception as exc:
        return safe_error_payload(exc)


def coherence(
    *,
    x_ref: str,
    y_ref: str,
    out_ref: str,
    fs: float,
    nperseg: int,
    noverlap: int | None = None,
    window: str = "hann",
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        y, y_meta = load_array(y_ref, "y_ref")
        axis_x = -1 if meta.get("axis_time") is None else _normalize_axis(meta.get("axis_time", -1), x.ndim)
        axis_y = -1 if y_meta.get("axis_time") is None else _normalize_axis(y_meta.get("axis_time", -1), y.ndim)
        x_time_last = np.moveaxis(x, axis_x, -1)
        y_time_last = np.moveaxis(y, axis_y, -1)
        if x_time_last.ndim != y_time_last.ndim or x_time_last.shape[:-1] != y_time_last.shape[:-1]:
            raise ToolError("E_SHAPE_MISMATCH", "x_ref and y_ref must match on non-time axes", {"x_shape": list(x.shape), "y_shape": list(y.shape)})

        fs_val = _resolve_fs(fs, {})
        nperseg_i = _validate_positive_int("nperseg", nperseg, 1)
        noverlap_i = 0 if noverlap is None else _validate_positive_int("noverlap", noverlap, 0)
        if noverlap_i >= nperseg_i:
            raise ToolError("E_PARAM_RANGE", "noverlap must be < nperseg", {"noverlap": noverlap_i, "nperseg": nperseg_i})

        _, coh = spsig.coherence(
            x_time_last,
            y_time_last,
            fs=fs_val,
            window=window,
            nperseg=nperseg_i,
            noverlap=noverlap_i,
            axis=-1,
        )
        return write_array_result(
            array=np.asarray(coh, dtype=np.float64),
            out_ref=out_ref,
            tool="coherence",
            fs=fs_val,
            axis_time=None,
            units="coherence",
            channels=meta.get("channels", "mono"),
        )
    except ValueError as exc:
        return safe_error_payload(ToolError("E_PARAM_RANGE", "Invalid coherence configuration", {"message": str(exc)}))
    except Exception as exc:
        return safe_error_payload(exc)


def spectral_peak_pick(
    *,
    S_ref: str,
    out_ref: str,
    fs: float | None = None,
    axis_freq: int = -2,
    axis_time: int = -1,
    threshold_db: float | None = None,
    max_peaks: int | None = None,
) -> dict[str, Any]:
    try:
        S, meta = load_array(S_ref, "S_ref")
        fs_val = None if fs is None else _resolve_fs(fs, {})
        max_peaks_i = None if max_peaks is None else _validate_positive_int("max_peaks", max_peaks, 1)
        S_ft = _spectral_plane_2d(S, axis_freq=axis_freq, axis_time=axis_time)
        mag = np.abs(np.asarray(S_ft, dtype=np.complex128 if np.iscomplexobj(S_ft) else np.float64))
        freqs_hz = _freq_grid_from_meta(meta, mag.shape[0], fs=fs_val, require_hz=True)

        rows: list[list[float]] = []
        for time_index in range(mag.shape[1]):
            for bin_index, freq_hz, value_linear, level_db in _frame_peak_rows(
                mag[:, time_index],
                freqs_hz,
                threshold_db=threshold_db,
                max_peaks=max_peaks_i,
            ):
                rows.append([float(time_index), float(bin_index), freq_hz, value_linear, level_db])

        table = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, 5), dtype=np.float64)
        payload = write_array_result(
            array=table,
            out_ref=out_ref,
            tool="spectral_peak_pick",
            fs=_meta_or_default(meta, "fs", fs_val),
            axis_time=None,
            units="peak-table",
            channels=[],
            extra_meta={
                "columns": ["time_index", "bin_index", "freq_hz", "value_linear", "level_db_rel_frame"],
                "source_units": meta.get("units", "normalized"),
                "threshold_db_rel_frame": threshold_db,
                "max_peaks": max_peaks_i,
            },
        )
        payload["count"] = int(table.shape[0])
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def partial_track(
    *,
    S_ref: str,
    out_ref: str,
    fs: float | None = None,
    axis_freq: int = -2,
    axis_time: int = -1,
    method: str = "peak_link",
) -> dict[str, Any]:
    try:
        if method != "peak_link":
            raise ToolError("E_PARAM_RANGE", "method must be peak_link", {"method": method})

        S, meta = load_array(S_ref, "S_ref")
        fs_val = None if fs is None else _resolve_fs(fs, {})
        S_ft = _spectral_plane_2d(S, axis_freq=axis_freq, axis_time=axis_time)
        mag = np.abs(np.asarray(S_ft, dtype=np.complex128 if np.iscomplexobj(S_ft) else np.float64))
        freqs_hz = _freq_grid_from_meta(meta, mag.shape[0], fs=fs_val, require_hz=True)
        max_bin_step = max(1, int(np.ceil(mag.shape[0] / 64.0)))

        next_track_id = 0
        active_tracks: dict[int, int] = {}
        rows: list[list[float]] = []

        for time_index in range(mag.shape[1]):
            peaks = _frame_peak_rows(mag[:, time_index], freqs_hz, threshold_db=-20.0, max_peaks=32)
            peaks_sorted = sorted(peaks, key=lambda item: (-item[2], item[0]))

            candidate_pairs: list[tuple[int, float, int, int]] = []
            track_ids = sorted(active_tracks)
            for peak_idx, (bin_index, _freq_hz, value_linear, _level_db) in enumerate(peaks_sorted):
                for track_id in track_ids:
                    distance = abs(bin_index - active_tracks[track_id])
                    if distance <= max_bin_step:
                        candidate_pairs.append((distance, -value_linear, track_id, peak_idx))

            assigned_tracks: set[int] = set()
            assigned_peaks: set[int] = set()
            assignments: dict[int, tuple[int, float, float]] = {}
            for _distance, _neg_value, track_id, peak_idx in sorted(candidate_pairs):
                if track_id in assigned_tracks or peak_idx in assigned_peaks:
                    continue
                bin_index, freq_hz, value_linear, _level_db = peaks_sorted[peak_idx]
                assignments[track_id] = (bin_index, freq_hz, value_linear)
                assigned_tracks.add(track_id)
                assigned_peaks.add(peak_idx)

            next_active_tracks: dict[int, int] = {}
            for track_id in sorted(assignments):
                bin_index, freq_hz, value_linear = assignments[track_id]
                rows.append([float(track_id), float(time_index), float(bin_index), freq_hz, value_linear])
                next_active_tracks[track_id] = bin_index

            for peak_idx, (bin_index, freq_hz, value_linear, _level_db) in enumerate(peaks_sorted):
                if peak_idx in assigned_peaks:
                    continue
                track_id = next_track_id
                next_track_id += 1
                rows.append([float(track_id), float(time_index), float(bin_index), freq_hz, value_linear])
                next_active_tracks[track_id] = bin_index

            active_tracks = next_active_tracks

        table = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, 5), dtype=np.float64)
        payload = write_array_result(
            array=table,
            out_ref=out_ref,
            tool="partial_track",
            fs=_meta_or_default(meta, "fs", fs_val),
            axis_time=None,
            units="track-table",
            channels=[],
            extra_meta={
                "columns": ["track_id", "time_index", "bin_index", "freq_hz", "value_linear"],
                "source_units": meta.get("units", "normalized"),
                "method": method,
                "link_threshold_bins": max_bin_step,
            },
        )
        payload["count"] = int(table.shape[0])
        payload["track_count"] = int(next_track_id)
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def tonal_track(
    *,
    S_ref: str,
    out_ref: str,
    fs: float | None = None,
    axis_freq: int = -2,
    axis_time: int = -1,
    method: str = "peak_link",
) -> dict[str, Any]:
    try:
        if method != "peak_link":
            raise ToolError("E_PARAM_RANGE", "method must be peak_link", {"method": method})

        S, meta = load_array(S_ref, "S_ref")
        fs_val = None if fs is None else _resolve_fs(fs, {})
        S_ft = _spectral_plane_2d(S, axis_freq=axis_freq, axis_time=axis_time)
        mag = np.abs(np.asarray(S_ft, dtype=np.complex128 if np.iscomplexobj(S_ft) else np.float64))
        freqs_hz = _freq_grid_from_meta(meta, mag.shape[0], fs=fs_val, require_hz=True)
        max_bin_step = max(1, int(np.ceil(mag.shape[0] / 96.0)))

        next_track_id = 0
        active_tracks: dict[int, int] = {}
        rows: list[list[float]] = []
        for time_index in range(mag.shape[1]):
            frame_rows = _frame_peak_rows(mag[:, time_index], freqs_hz, threshold_db=-18.0, max_peaks=24)
            peaks_sorted = sorted(frame_rows, key=lambda item: (-item[2], item[0]))

            candidate_pairs: list[tuple[int, float, int, int]] = []
            for peak_idx, (bin_index, _freq_hz, value_linear, _level_db) in enumerate(peaks_sorted):
                for track_id, last_bin in active_tracks.items():
                    distance = abs(bin_index - last_bin)
                    if distance <= max_bin_step:
                        candidate_pairs.append((distance, -value_linear, track_id, peak_idx))

            assigned_tracks: set[int] = set()
            assigned_peaks: set[int] = set()
            assignments: dict[int, tuple[int, float, float]] = {}
            for _distance, _neg_value, track_id, peak_idx in sorted(candidate_pairs):
                if track_id in assigned_tracks or peak_idx in assigned_peaks:
                    continue
                bin_index, freq_hz, value_linear, _level_db = peaks_sorted[peak_idx]
                assignments[track_id] = (bin_index, freq_hz, value_linear)
                assigned_tracks.add(track_id)
                assigned_peaks.add(peak_idx)

            next_active_tracks: dict[int, int] = {}
            for track_id in sorted(assignments):
                bin_index, freq_hz, value_linear = assignments[track_id]
                rows.append([float(track_id), float(time_index), float(bin_index), freq_hz, value_linear])
                next_active_tracks[track_id] = bin_index

            for peak_idx, (bin_index, freq_hz, value_linear, _level_db) in enumerate(peaks_sorted):
                if peak_idx in assigned_peaks:
                    continue
                track_id = next_track_id
                next_track_id += 1
                rows.append([float(track_id), float(time_index), float(bin_index), freq_hz, value_linear])
                next_active_tracks[track_id] = bin_index

            active_tracks = next_active_tracks

        table = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, 5), dtype=np.float64)
        payload = write_array_result(
            array=table,
            out_ref=out_ref,
            tool="tonal_track",
            fs=_meta_or_default(meta, "fs", fs_val),
            axis_time=None,
            units="tonal-track-table",
            channels=[],
            extra_meta={
                "columns": ["track_id", "time_index", "bin_index", "freq_hz", "value_linear"],
                "source_units": meta.get("units", "normalized"),
                "method": method,
                "link_threshold_bins": max_bin_step,
            },
        )
        payload["count"] = int(table.shape[0])
        payload["track_count"] = int(next_track_id)
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def sideband_detect(
    *,
    S_ref: str,
    out_ref: str,
    fs: float | None = None,
    axis_freq: int = -2,
    axis_time: int = -1,
    carrier_ref: str | None = None,
    spacing_hz: float | None = None,
    tolerance_hz: float = 1.0,
) -> dict[str, Any]:
    try:
        S, meta = load_array(S_ref, "S_ref")
        fs_val = None if fs is None else _resolve_fs(fs, {})
        tolerance_hz_v = _validate_nonnegative_float("tolerance_hz", tolerance_hz)
        spacing_hz_v = None if spacing_hz is None else _validate_nonnegative_float("spacing_hz", spacing_hz)
        if spacing_hz_v is not None and spacing_hz_v <= 0.0:
            raise ToolError("E_PARAM_RANGE", "spacing_hz must be > 0 when provided", {"spacing_hz": spacing_hz})

        S_ft = _spectral_plane_2d(S, axis_freq=axis_freq, axis_time=axis_time)
        mag = np.abs(np.asarray(S_ft, dtype=np.complex128 if np.iscomplexobj(S_ft) else np.float64))
        freqs_hz = _freq_grid_from_meta(meta, mag.shape[0], fs=fs_val, require_hz=True)
        carrier_freqs = None if carrier_ref is None else _carrier_frequencies_from_ref(carrier_ref)

        rows: list[list[float]] = []
        for time_index in range(mag.shape[1]):
            frame_mag = mag[:, time_index]
            frame_max = max(float(np.max(frame_mag)), np.finfo(np.float64).tiny)
            peaks = _frame_peak_rows(mag[:, time_index], freqs_hz, threshold_db=-20.0, max_peaks=64)
            if not peaks:
                continue

            peak_bins = np.asarray([item[0] for item in peaks], dtype=np.int64)
            peak_freqs = np.asarray([item[1] for item in peaks], dtype=np.float64)
            peak_values = np.asarray([item[2] for item in peaks], dtype=np.float64)

            if carrier_freqs is None:
                carrier_candidates = [(float(freq), float(value)) for freq, value in zip(peak_freqs.tolist(), peak_values.tolist(), strict=True)]
            else:
                carrier_candidates = []
                for freq in carrier_freqs.tolist():
                    carrier_idx = int(np.argmin(np.abs(peak_freqs - freq)))
                    if abs(float(peak_freqs[carrier_idx]) - float(freq)) <= tolerance_hz_v:
                        carrier_candidates.append((float(peak_freqs[carrier_idx]), float(peak_values[carrier_idx])))

            for carrier_freq_hz, carrier_value in carrier_candidates:
                left_mask = peak_freqs < carrier_freq_hz
                right_mask = peak_freqs > carrier_freq_hz
                if spacing_hz_v is None and (not np.any(left_mask) or not np.any(right_mask)):
                    continue

                left_freqs = peak_freqs[left_mask]
                left_values = peak_values[left_mask]
                right_freqs = peak_freqs[right_mask]
                right_values = peak_values[right_mask]

                best_row: list[float] | None = None
                best_key: tuple[float, float] | None = None

                if spacing_hz_v is not None:
                    target_left = carrier_freq_hz - spacing_hz_v
                    target_right = carrier_freq_hz + spacing_hz_v
                    left_bin = int(np.argmin(np.abs(freqs_hz - target_left)))
                    right_bin = int(np.argmin(np.abs(freqs_hz - target_right)))
                    left_freq = float(freqs_hz[left_bin])
                    right_freq = float(freqs_hz[right_bin])
                    if abs(left_freq - target_left) <= tolerance_hz_v and abs(right_freq - target_right) <= tolerance_hz_v:
                        left_value = float(frame_mag[left_bin])
                        right_value = float(frame_mag[right_bin])
                        left_db = 20.0 * np.log10(max(left_value, np.finfo(np.float64).tiny) / frame_max)
                        right_db = 20.0 * np.log10(max(right_value, np.finfo(np.float64).tiny) / frame_max)
                        if left_db >= -20.0 and right_db >= -20.0:
                            spacing_left = carrier_freq_hz - left_freq
                            spacing_right = right_freq - carrier_freq_hz
                            symmetry_error = abs(spacing_left - spacing_right)
                            score = left_value + right_value
                            best_row = [
                                float(time_index),
                                carrier_freq_hz,
                                0.5 * (spacing_left + spacing_right),
                                left_freq,
                                right_freq,
                                symmetry_error,
                                carrier_value,
                                score,
                            ]
                            best_key = (symmetry_error, -score)
                else:
                    for li in range(left_freqs.shape[0]):
                        for ri in range(right_freqs.shape[0]):
                            spacing_left = carrier_freq_hz - float(left_freqs[li])
                            spacing_right = float(right_freqs[ri]) - carrier_freq_hz
                            symmetry_error = abs(spacing_left - spacing_right)
                            if symmetry_error > tolerance_hz_v:
                                continue
                            score = float(left_values[li] + right_values[ri])
                            candidate_row = [
                                float(time_index),
                                carrier_freq_hz,
                                0.5 * (spacing_left + spacing_right),
                                float(left_freqs[li]),
                                float(right_freqs[ri]),
                                symmetry_error,
                                carrier_value,
                                score,
                            ]
                            candidate_key = (symmetry_error, -score)
                            if best_key is None or candidate_key < best_key:
                                best_key = candidate_key
                                best_row = candidate_row

                if best_row is not None:
                    rows.append(best_row)

        if rows:
            table = np.asarray(rows, dtype=np.float64)
            order = np.lexsort((table[:, 1], table[:, 0]))
            table = table[order]
        else:
            table = np.empty((0, 8), dtype=np.float64)

        payload = write_array_result(
            array=table,
            out_ref=out_ref,
            tool="sideband_detect",
            fs=_meta_or_default(meta, "fs", fs_val),
            axis_time=None,
            units="sideband-table",
            channels=[],
            extra_meta={
                "columns": [
                    "time_index",
                    "carrier_freq_hz",
                    "spacing_hz",
                    "left_freq_hz",
                    "right_freq_hz",
                    "symmetry_error_hz",
                    "carrier_value_linear",
                    "pair_score_linear",
                ],
                "source_units": meta.get("units", "normalized"),
                "carrier_ref": carrier_ref,
                "spacing_hz": spacing_hz_v,
                "tolerance_hz": tolerance_hz_v,
            },
        )
        payload["count"] = int(table.shape[0])
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def cepstrum(*, x_ref: str, out_ref: str, axis: int = -1, mode: str = "real") -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        axis_n = _normalize_axis(axis, x.ndim)
        mode_use = str(mode).strip().lower()
        if mode_use not in {"real", "complex"}:
            raise ToolError("E_PARAM_RANGE", "mode must be real|complex", {"mode": mode})

        if mode_use == "real":
            X = np.fft.rfft(x, axis=axis_n)
            log_mag = np.log(np.maximum(np.abs(X), np.finfo(np.float64).tiny))
            c = np.fft.irfft(log_mag, n=x.shape[axis_n], axis=axis_n)
            c = c.astype(np.float64, copy=False)
        else:
            X = np.fft.fft(x, axis=axis_n)
            phase = np.unwrap(np.angle(X), axis=axis_n)
            log_spec = np.log(np.maximum(np.abs(X), np.finfo(np.float64).tiny)) + (1j * phase)
            c = np.fft.ifft(log_spec, axis=axis_n)
            c = c.astype(_complex_dtype_for_input(np.asarray(X)), copy=False)

        return write_array_result(
            array=np.asarray(c),
            out_ref=out_ref,
            tool="cepstrum",
            fs=meta.get("fs"),
            axis_time=meta.get("axis_time", -1),
            units="quefrency_samples",
            channels=meta.get("channels", "mono"),
            extra_meta={"mode": mode_use},
        )
    except Exception as exc:
        return safe_error_payload(exc)


def modulation_spectrum(
    *,
    x_ref: str,
    out_ref: str,
    fs: float,
    band_ref: str | None = None,
    envelope_method: str = "hilbert",
    nperseg: int | None = None,
    noverlap: int | None = None,
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        fs_val = _resolve_fs(fs, {})
        method = str(envelope_method).strip().lower()
        if method != "hilbert":
            raise ToolError("E_PARAM_RANGE", "envelope_method must be hilbert", {"envelope_method": envelope_method})

        axis_time_meta = meta.get("axis_time", -1)
        axis_time = -1 if axis_time_meta is None else _normalize_axis(axis_time_meta, x.ndim)
        x_time_last = np.moveaxis(np.asarray(x, dtype=np.float64), axis_time, -1)

        band_hz: list[float] | None = None
        if band_ref is not None:
            low_hz, high_hz = _resolve_band_hz_from_ref(band_ref, fs_val)
            sos = spsig.butter(4, [low_hz, high_hz], btype="bandpass", fs=fs_val, output="sos")
            x_time_last = spsig.sosfiltfilt(sos, x_time_last, axis=-1)
            band_hz = [low_hz, high_hz]

        envelope = np.abs(spsig.hilbert(x_time_last, axis=-1))
        envelope = envelope - np.mean(envelope, axis=-1, keepdims=True)

        n_samples = int(envelope.shape[-1])
        nperseg_i = min(256, n_samples) if nperseg is None else _validate_positive_int("nperseg", nperseg, 1)
        nperseg_i = min(nperseg_i, n_samples)
        noverlap_i = None if noverlap is None else _validate_positive_int("noverlap", noverlap, 0)
        if noverlap_i is not None and noverlap_i >= nperseg_i:
            raise ToolError("E_PARAM_RANGE", "noverlap must be < nperseg", {"noverlap": noverlap_i, "nperseg": nperseg_i})

        _, mod_psd = spsig.welch(
            envelope,
            fs=fs_val,
            nperseg=nperseg_i,
            noverlap=noverlap_i,
            return_onesided=True,
            scaling="density",
            axis=-1,
        )
        return write_array_result(
            array=np.asarray(mod_psd, dtype=np.float64),
            out_ref=out_ref,
            tool="modulation_spectrum",
            fs=fs_val,
            axis_time=None,
            units="envelope-power/Hz",
            channels=meta.get("channels", "mono"),
            extra_meta={"band_hz": band_hz, "envelope_method": method, "nperseg": nperseg_i, "noverlap": noverlap_i},
        )
    except ValueError as exc:
        return safe_error_payload(ToolError("E_PARAM_RANGE", "Invalid modulation_spectrum configuration", {"message": str(exc)}))
    except Exception as exc:
        return safe_error_payload(exc)


def demon_demodulate(
    *,
    x_ref: str,
    out_ref: str,
    fs: float,
    band_ref: str | None = None,
    envelope_method: str = "hilbert",
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        if np.iscomplexobj(x):
            raise ToolError("E_DTYPE_UNSUPPORTED", "demon_demodulate input must be real-valued", {"dtype": str(x.dtype)})

        fs_val = _resolve_fs(fs, {})
        method = str(envelope_method).strip().lower()
        if method != "hilbert":
            raise ToolError("E_PARAM_RANGE", "envelope_method must be hilbert", {"envelope_method": envelope_method})

        axis_time_meta = meta.get("axis_time", -1)
        axis_time = -1 if axis_time_meta is None else _normalize_axis(axis_time_meta, x.ndim)
        x_time_last = np.moveaxis(np.asarray(x, dtype=np.float64), axis_time, -1)

        band_hz: list[float] | None = None
        if band_ref is not None:
            low_hz, high_hz = _resolve_band_hz_from_ref(band_ref, fs_val)
            sos = spsig.butter(4, [low_hz, high_hz], btype="bandpass", fs=fs_val, output="sos")
            x_time_last = spsig.sosfiltfilt(sos, x_time_last, axis=-1)
            band_hz = [low_hz, high_hz]

        envelope = np.abs(spsig.hilbert(x_time_last, axis=-1)).astype(np.float64, copy=False)
        out = np.moveaxis(envelope, -1, axis_time)
        return write_array_result(
            array=np.asarray(out, dtype=np.float64),
            out_ref=out_ref,
            tool="demon_demodulate",
            fs=fs_val,
            axis_time=axis_time,
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
            extra_meta={"band_hz": band_hz, "envelope_method": method},
        )
    except ValueError as exc:
        return safe_error_payload(ToolError("E_PARAM_RANGE", "Invalid demon_demodulate configuration", {"message": str(exc)}))
    except Exception as exc:
        return safe_error_payload(exc)


def harmonic_grouping(
    *,
    S_ref: str,
    out_ref: str,
    fs: float | None = None,
    axis_freq: int = -2,
    tolerance_cents: float = 50.0,
) -> dict[str, Any]:
    try:
        S, meta = load_array(S_ref, "S_ref")
        fs_val = None if fs is None else _resolve_fs(fs, {})
        tol_cents = _validate_nonnegative_float("tolerance_cents", tolerance_cents)
        S_ft = _spectral_plane_2d(S, axis_freq=axis_freq, axis_time=-1)
        mag = np.abs(np.asarray(S_ft, dtype=np.complex128 if np.iscomplexobj(S_ft) else np.float64))
        freqs_hz = _freq_grid_from_meta(meta, mag.shape[0], fs=fs_val, require_hz=True)

        next_group_id = 0
        rows: list[list[float]] = []
        for time_index in range(mag.shape[1]):
            peaks = _frame_peak_rows(mag[:, time_index], freqs_hz, threshold_db=-20.0, max_peaks=32)
            if len(peaks) < 2:
                continue

            peak_bins = np.asarray([p[0] for p in peaks], dtype=np.int64)
            peak_freqs = np.asarray([p[1] for p in peaks], dtype=np.float64)
            peak_values = np.asarray([p[2] for p in peaks], dtype=np.float64)
            assigned = np.zeros(len(peaks), dtype=bool)

            while np.count_nonzero(~assigned) >= 2:
                best_indices: list[int] | None = None
                best_orders: list[int] | None = None
                best_detunes: list[float] | None = None
                best_f0: float | None = None
                best_score: tuple[int, float, float] | None = None

                for candidate_idx in np.where(~assigned)[0].tolist():
                    f0 = float(peak_freqs[candidate_idx])
                    if f0 <= 0.0:
                        continue
                    family_indices: list[int] = []
                    family_orders: list[int] = []
                    family_detunes: list[float] = []
                    for peak_idx in np.where(~assigned)[0].tolist():
                        ratio = float(peak_freqs[peak_idx] / f0)
                        order = max(1, int(np.rint(ratio)))
                        target_freq = f0 * order
                        detune_cents = 1200.0 * np.log2(max(peak_freqs[peak_idx], np.finfo(np.float64).tiny) / target_freq)
                        if abs(detune_cents) <= tol_cents:
                            family_indices.append(peak_idx)
                            family_orders.append(order)
                            family_detunes.append(float(detune_cents))

                    if len(family_indices) < 2:
                        continue

                    score = (len(family_indices), float(np.sum(peak_values[family_indices])), -float(np.mean(np.abs(family_detunes))))
                    if best_score is None or score > best_score:
                        best_score = score
                        best_indices = family_indices
                        best_orders = family_orders
                        best_detunes = family_detunes
                        best_f0 = f0

                if best_indices is None or best_orders is None or best_detunes is None or best_f0 is None:
                    break

                order_indices = np.argsort(best_orders)
                for local_idx in order_indices.tolist():
                    peak_idx = best_indices[local_idx]
                    rows.append(
                        [
                            float(time_index),
                            float(next_group_id),
                            best_f0,
                            float(best_orders[local_idx]),
                            float(peak_bins[peak_idx]),
                            float(peak_freqs[peak_idx]),
                            float(best_detunes[local_idx]),
                            float(peak_values[peak_idx]),
                        ]
                    )
                    assigned[peak_idx] = True
                next_group_id += 1

        table = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, 8), dtype=np.float64)
        payload = write_array_result(
            array=table,
            out_ref=out_ref,
            tool="harmonic_grouping",
            fs=_meta_or_default(meta, "fs", fs_val),
            axis_time=None,
            units="harmonic-group-table",
            channels=[],
            extra_meta={
                "columns": [
                    "time_index",
                    "group_id",
                    "fundamental_hz",
                    "harmonic_order",
                    "bin_index",
                    "peak_freq_hz",
                    "detune_cents",
                    "value_linear",
                ],
                "source_units": meta.get("units", "normalized"),
                "tolerance_cents": tol_cents,
            },
        )
        payload["count"] = int(table.shape[0])
        payload["group_count"] = int(next_group_id)
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def inharmonic_series_fit(
    *,
    peaks_ref: str,
    out_ref: str,
    model: str = "affine",
    max_order: int | None = None,
    tolerance_hz: float = 1.0,
) -> dict[str, Any]:
    try:
        model_use = str(model).strip().lower()
        if model_use != "affine":
            raise ToolError("E_PARAM_RANGE", "model must be affine", {"model": model})

        tol_hz = _validate_nonnegative_float("tolerance_hz", tolerance_hz)
        max_order_i = None if max_order is None else _validate_positive_int("max_order", max_order, 1)
        groups = _frequency_groups_from_ref(peaks_ref, "peaks_ref")

        rows: list[list[float]] = []
        for time_index, freqs in groups:
            if freqs.size < 2:
                continue

            diffs = np.diff(np.sort(freqs))
            candidate_steps = np.unique(np.round(diffs[diffs > 0], decimals=9))
            if candidate_steps.size == 0:
                continue

            best_row: list[float] | None = None
            best_key: tuple[int, float] | None = None
            for step in candidate_steps.tolist():
                if step <= 0.0:
                    continue
                order_est = np.rint((freqs - float(freqs[0])) / step).astype(np.int64) + 1
                order_est = np.maximum(order_est, 1)
                if max_order_i is not None:
                    order_est = np.clip(order_est, 1, max_order_i)
                if np.unique(order_est).size < 2:
                    continue

                design = np.column_stack((np.ones(order_est.shape[0], dtype=np.float64), order_est.astype(np.float64)))
                intercept_hz, spacing_hz = np.linalg.lstsq(design, freqs.astype(np.float64), rcond=None)[0]
                fitted = intercept_hz + (spacing_hz * order_est)
                error_hz = freqs - fitted
                matched_count = int(np.count_nonzero(np.abs(error_hz) <= tol_hz))
                rmse_hz = float(np.sqrt(np.mean(error_hz**2)))
                max_abs_error_hz = float(np.max(np.abs(error_hz)))
                row = [
                    -1.0 if time_index is None else float(time_index),
                    float(intercept_hz),
                    float(spacing_hz),
                    float(matched_count),
                    rmse_hz,
                    max_abs_error_hz,
                    float(freqs.size),
                ]
                key = (matched_count, -rmse_hz)
                if best_key is None or key > best_key:
                    best_key = key
                    best_row = row

            if best_row is not None:
                rows.append(best_row)

        table = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, 7), dtype=np.float64)
        payload = write_array_result(
            array=table,
            out_ref=out_ref,
            tool="inharmonic_series_fit",
            axis_time=None,
            units="fit-table",
            channels=[],
            extra_meta={
                "columns": ["time_index", "intercept_hz", "spacing_hz", "matched_count", "rmse_hz", "max_abs_error_hz", "n_points"],
                "model": model_use,
                "tolerance_hz": tol_hz,
                "max_order": max_order_i,
            },
        )
        payload["count"] = int(table.shape[0])
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def intermodulation_detect(
    *,
    peaks_ref: str,
    out_ref: str,
    max_order: int = 3,
    tolerance_hz: float = 1.0,
) -> dict[str, Any]:
    try:
        max_order_i = _validate_positive_int("max_order", max_order, 1)
        tol_hz = _validate_nonnegative_float("tolerance_hz", tolerance_hz)
        groups = _frequency_groups_from_ref(peaks_ref, "peaks_ref")

        rows: list[list[float]] = []
        seen: set[tuple[float, float, int, int, int, float | None, float]] = set()
        for time_index, freqs in groups:
            if freqs.size < 3:
                continue

            observed = np.sort(np.unique(freqs.astype(np.float64)))
            for idx1 in range(observed.size):
                for idx2 in range(idx1 + 1, observed.size):
                    f1 = float(observed[idx1])
                    f2 = float(observed[idx2])
                    for m in range(1, max_order_i + 1):
                        for n in range(1, max_order_i + 1):
                            for sign_code, predicted in ((1, (m * f1) + (n * f2)), (-1, abs((m * f1) - (n * f2)))):
                                nearest_idx = int(np.argmin(np.abs(observed - predicted)))
                                observed_freq = float(observed[nearest_idx])
                                error_hz = observed_freq - predicted
                                if abs(error_hz) > tol_hz:
                                    continue
                                key = (
                                    round(f1, 9),
                                    round(f2, 9),
                                    m,
                                    n,
                                    sign_code,
                                    None if time_index is None else round(float(time_index), 9),
                                    round(observed_freq, 9),
                                )
                                if key in seen:
                                    continue
                                seen.add(key)
                                rows.append(
                                    [
                                        -1.0 if time_index is None else float(time_index),
                                        f1,
                                        f2,
                                        float(m),
                                        float(n),
                                        float(sign_code),
                                        float(predicted),
                                        observed_freq,
                                        float(error_hz),
                                    ]
                                )

        table = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, 9), dtype=np.float64)
        payload = write_array_result(
            array=table,
            out_ref=out_ref,
            tool="intermodulation_detect",
            axis_time=None,
            units="intermodulation-table",
            channels=[],
            extra_meta={
                "columns": ["time_index", "base1_hz", "base2_hz", "m", "n", "sign_code", "predicted_hz", "observed_hz", "error_hz"],
                "sign_code_meaning": {"1": "sum", "-1": "difference"},
                "max_order": max_order_i,
                "tolerance_hz": tol_hz,
            },
        )
        payload["count"] = int(table.shape[0])
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def order_track(
    *,
    x_ref: str,
    out_ref: str,
    fs: float,
    shaft_rate_ref: str | None = None,
    rpm_ref: str | None = None,
    frame_len: int | None = None,
    hop_len: int | None = None,
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        if np.iscomplexobj(x):
            raise ToolError("E_DTYPE_UNSUPPORTED", "order_track input must be real-valued", {"dtype": str(x.dtype)})

        fs_val = _resolve_fs(fs, {})
        shaft_rate_hz, rate_source = _resolve_rate_hz_from_refs(shaft_rate_ref, rpm_ref)
        axis_time_meta = meta.get("axis_time", -1)
        axis_time = -1 if axis_time_meta is None else _normalize_axis(axis_time_meta, x.ndim)
        x_time_last = np.moveaxis(np.asarray(x, dtype=np.float64), axis_time, -1)
        x_rows = x_time_last.reshape(-1, x_time_last.shape[-1])

        if frame_len is None:
            spectra = np.abs(np.fft.rfft(x_rows, axis=-1)) ** 2.0
            order_power = np.mean(spectra, axis=0)
            freqs_hz = np.fft.rfftfreq(x_rows.shape[-1], d=1.0 / fs_val)
            frame_len_i = None
            hop_len_i = None
        else:
            frame_len_i = _validate_positive_int("frame_len", frame_len, 1)
            hop_len_i = frame_len_i // 2 if hop_len is None else _validate_positive_int("hop_len", hop_len, 1)
            if hop_len_i > frame_len_i:
                raise ToolError("E_PARAM_RANGE", "hop_len must be <= frame_len", {"hop_len": hop_len_i, "frame_len": frame_len_i})

            stft_rows = []
            for row in x_rows:
                X_row, freqs_hz, _ = _stft_core(row, fs=fs_val, frame_len=frame_len_i, hop_len=hop_len_i, n_fft=frame_len_i, window="hann", center=True, pad_mode="reflect")
                stft_rows.append(np.abs(X_row) ** 2.0)
            order_power = np.mean(np.stack(stft_rows, axis=0), axis=(0, 2))

        orders = freqs_hz.astype(np.float64) / shaft_rate_hz
        table = np.column_stack((freqs_hz.astype(np.float64), orders.astype(np.float64), np.asarray(order_power, dtype=np.float64)))
        payload = write_array_result(
            array=table,
            out_ref=out_ref,
            tool="order_track",
            fs=fs_val,
            axis_time=None,
            units="order-spectrum-table",
            channels=[],
            extra_meta={
                "columns": ["freq_hz", "order", "value_linear"],
                "shaft_rate_hz": shaft_rate_hz,
                "rate_source": rate_source,
                "frame_len": frame_len_i,
                "hop_len": hop_len_i,
                "source_units": meta.get("units", "normalized"),
            },
        )
        payload["count"] = int(table.shape[0])
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def bispectrum(
    *,
    x_ref: str,
    out_ref: str,
    fs: float,
    nperseg: int,
    noverlap: int | None = None,
    window: str = "hann",
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        if np.iscomplexobj(x):
            raise ToolError("E_DTYPE_UNSUPPORTED", "bispectrum input must be real-valued", {"dtype": str(x.dtype)})

        fs_val = _resolve_fs(fs, {})
        nperseg_i = _validate_positive_int("nperseg", nperseg, 2)
        noverlap_i = (nperseg_i // 2) if noverlap is None else _validate_positive_int("noverlap", noverlap, 0)
        if noverlap_i >= nperseg_i:
            raise ToolError("E_PARAM_RANGE", "noverlap must be < nperseg", {"noverlap": noverlap_i, "nperseg": nperseg_i})

        axis_time_meta = meta.get("axis_time", -1)
        axis_time = -1 if axis_time_meta is None else _normalize_axis(axis_time_meta, x.ndim)
        x_time_last = np.moveaxis(np.asarray(x, dtype=np.float64), axis_time, -1)
        x_rows = x_time_last.reshape(-1, x_time_last.shape[-1])

        hop = nperseg_i - noverlap_i
        window_vec = _window_vector(window, nperseg_i)
        spectra_rows: list[np.ndarray] = []
        for row in x_rows:
            if row.shape[-1] < nperseg_i:
                row = np.pad(row, (0, nperseg_i - row.shape[-1]), mode="constant")
            segments = np.lib.stride_tricks.sliding_window_view(row, nperseg_i)[::hop]
            if segments.shape[0] == 0:
                segments = row[np.newaxis, :nperseg_i]
            windowed = segments * window_vec[np.newaxis, :]
            spectra_rows.append(np.fft.rfft(windowed, axis=-1))

        spectra = np.concatenate(spectra_rows, axis=0)
        n_bins = spectra.shape[-1]
        B = np.zeros((n_bins, n_bins), dtype=np.complex128)
        for k1 in range(n_bins):
            max_k2 = n_bins - k1
            for k2 in range(max_k2):
                triple = spectra[:, k1] * spectra[:, k2] * np.conj(spectra[:, k1 + k2])
                B[k1, k2] = np.mean(triple)

        return write_array_result(
            array=B.astype(np.complex128, copy=False),
            out_ref=out_ref,
            tool="bispectrum",
            fs=fs_val,
            axis_time=None,
            units="third-order-spectrum",
            channels=[],
            extra_meta={"nperseg": nperseg_i, "noverlap": noverlap_i, "window": window},
        )
    except ValueError as exc:
        return safe_error_payload(ToolError("E_PARAM_RANGE", "Invalid bispectrum configuration", {"message": str(exc)}))
    except Exception as exc:
        return safe_error_payload(exc)


def cfar_detect(
    *,
    x_ref: str,
    out_ref: str,
    axis: int = -1,
    method: str = "ca",
    guard_cells: int = 2,
    reference_cells: int = 8,
    pfa: float = 1e-6,
) -> dict[str, Any]:
    try:
        if str(method).strip().lower() != "ca":
            raise ToolError("E_PARAM_RANGE", "method must be ca", {"method": method})
        guard_i = _validate_positive_int("guard_cells", guard_cells, 0)
        ref_i = _validate_positive_int("reference_cells", reference_cells, 1)
        pfa_v = float(pfa)
        if not (0.0 < pfa_v < 1.0):
            raise ToolError("E_PARAM_RANGE", "pfa must lie in (0, 1)", {"pfa": pfa})

        x, meta = load_array(x_ref, "x_ref")
        axis_n = _normalize_axis(axis, x.ndim)
        work = np.moveaxis(np.abs(np.asarray(x, dtype=np.complex128 if np.iscomplexobj(x) else np.float64)), axis_n, -1)
        rows = work.reshape(-1, work.shape[-1])
        detections = np.zeros_like(rows, dtype=np.uint8)

        for row_idx, row in enumerate(rows):
            n = row.shape[0]
            for idx in range(n):
                left = row[max(0, idx - guard_i - ref_i) : max(0, idx - guard_i)]
                right = row[min(n, idx + guard_i + 1) : min(n, idx + guard_i + 1 + ref_i)]
                refs = np.concatenate((left, right))
                if refs.size == 0:
                    continue
                n_ref = refs.size
                alpha = n_ref * ((pfa_v ** (-1.0 / n_ref)) - 1.0)
                threshold = float(alpha * np.mean(refs))
                if row[idx] > threshold:
                    detections[row_idx, idx] = 1

        det = detections.reshape(work.shape)
        det = np.moveaxis(det, -1, axis_n)
        payload = write_array_result(
            array=det.astype(np.uint8, copy=False),
            out_ref=out_ref,
            tool="cfar_detect",
            fs=meta.get("fs"),
            axis_time=meta.get("axis_time", -1),
            units="detection-mask",
            channels=meta.get("channels", "mono"),
            extra_meta={
                "method": "ca",
                "guard_cells": guard_i,
                "reference_cells": ref_i,
                "pfa": pfa_v,
            },
        )
        payload["count"] = int(np.sum(det))
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def energy_detect(
    *,
    x_ref: str,
    out_ref: str,
    axis: int = -1,
    threshold: float = 0.0,
    normalize: bool = False,
) -> dict[str, Any]:
    try:
        threshold_v = float(threshold)
        x, meta = load_array(x_ref, "x_ref")
        axis_n = _normalize_axis(axis, x.ndim)
        energy = np.mean(np.abs(x) ** 2, axis=axis_n)
        if normalize:
            denom = max(float(np.max(energy)), np.finfo(np.float64).tiny)
            energy = energy / denom

        det = (energy >= threshold_v).astype(np.uint8)
        axis_time = _reduced_axis_time(meta.get("axis_time", -1), axis_n, False, x.ndim)
        payload = write_array_result(
            array=det,
            out_ref=out_ref,
            tool="energy_detect",
            fs=meta.get("fs"),
            axis_time=axis_time,
            units="detection-mask",
            channels=meta.get("channels", "mono"),
            extra_meta={"threshold": threshold_v, "normalize": bool(normalize)},
        )
        payload["count"] = int(np.sum(det))
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def line_detect(
    *,
    S_ref: str,
    out_ref: str,
    axis_freq: int = -2,
    axis_time: int = -1,
    det_ref: str | None = None,
    threshold_ref: str | None = None,
    method: str = "hough",
) -> dict[str, Any]:
    try:
        if str(method).strip().lower() != "hough":
            raise ToolError("E_PARAM_RANGE", "method must be hough", {"method": method})

        S, meta = load_array(S_ref, "S_ref")
        fs_val = meta.get("fs")
        S_ft = _spectral_plane_2d(S, axis_freq=axis_freq, axis_time=axis_time)
        score_plane = np.abs(np.asarray(S_ft, dtype=np.complex128)) if np.iscomplexobj(S_ft) else np.asarray(S_ft, dtype=np.float64)
        freqs_hz = _freq_grid_from_meta(meta, score_plane.shape[0], require_hz=True)
        max_bin_step = max(1, int(np.ceil(score_plane.shape[0] / 96.0)))

        det_plane = None
        if det_ref is not None:
            det_plane = _align_spectral_aux_ref(
                det_ref,
                field_name="det_ref",
                source_shape=tuple(S.shape),
                target_shape=tuple(score_plane.shape),
                axis_freq=axis_freq,
                axis_time=axis_time,
            )
            det_plane = np.asarray(det_plane) != 0

        threshold_plane = None
        if threshold_ref is not None:
            threshold_plane = _align_spectral_aux_ref(
                threshold_ref,
                field_name="threshold_ref",
                source_shape=tuple(S.shape),
                target_shape=tuple(score_plane.shape),
                axis_freq=axis_freq,
                axis_time=axis_time,
            ).astype(np.float64, copy=False)

        next_track_id = 0
        active_tracks: dict[int, list[list[float]]] = {}
        completed: list[list[list[float]]] = []

        for time_index in range(score_plane.shape[1]):
            frame_values = np.asarray(score_plane[:, time_index], dtype=np.float64)
            frame_max = float(np.max(frame_values))
            peaks_idx, _ = spsig.find_peaks(frame_values)
            boundary: list[int] = []
            if frame_values.size == 1:
                boundary.append(0)
            elif frame_values.size > 1:
                if frame_values[0] > frame_values[1]:
                    boundary.append(0)
                if frame_values[-1] > frame_values[-2]:
                    boundary.append(frame_values.size - 1)
            if boundary:
                peaks_idx = np.unique(np.concatenate((peaks_idx, np.asarray(boundary, dtype=np.int64))))
            if peaks_idx.size == 0 and frame_values.size:
                peaks_idx = np.asarray([int(np.argmax(frame_values))], dtype=np.int64)

            peaks: list[tuple[int, float, float, float]] = []
            for bin_index in peaks_idx.tolist():
                value = float(frame_values[bin_index])
                if det_plane is not None and not bool(det_plane[bin_index, time_index]):
                    continue
                if threshold_plane is not None:
                    if value < float(threshold_plane[bin_index, time_index]):
                        continue
                    level_rel = value - float(threshold_plane[bin_index, time_index])
                else:
                    if np.min(frame_values) >= 0.0 and frame_max > 0.0:
                        level_rel = 20.0 * np.log10(max(value, np.finfo(np.float64).tiny) / max(frame_max, np.finfo(np.float64).tiny))
                        if level_rel < -18.0:
                            continue
                    else:
                        level_rel = value - frame_max
                        if level_rel < -18.0:
                            continue
                peaks.append((int(bin_index), float(freqs_hz[bin_index]), value, float(level_rel)))

            peaks_sorted = sorted(peaks, key=lambda item: (-item[2], item[0]))
            candidate_pairs: list[tuple[int, float, int, int]] = []

            for peak_idx, (bin_index, _freq_hz, value_linear, level_db) in enumerate(peaks_sorted):
                for track_id, track_rows in active_tracks.items():
                    last_bin = int(track_rows[-1][1])
                    distance = abs(bin_index - last_bin)
                    if distance <= max_bin_step:
                        candidate_pairs.append((distance, -value_linear, track_id, peak_idx))

            assigned_tracks: set[int] = set()
            assigned_peaks: set[int] = set()
            assignments: dict[int, tuple[int, float, float, float]] = {}
            for _distance, _neg_value, track_id, peak_idx in sorted(candidate_pairs):
                if track_id in assigned_tracks or peak_idx in assigned_peaks:
                    continue
                assignments[track_id] = peaks_sorted[peak_idx]
                assigned_tracks.add(track_id)
                assigned_peaks.add(peak_idx)

            next_active: dict[int, list[list[float]]] = {}
            for track_id, track_rows in active_tracks.items():
                if track_id not in assignments:
                    completed.append(track_rows)
                    continue
                bin_index, freq_hz, value_linear, level_db = assignments[track_id]
                next_active[track_id] = track_rows + [[float(time_index), float(bin_index), freq_hz, value_linear, level_db]]

            for peak_idx, (bin_index, freq_hz, value_linear, level_db) in enumerate(peaks_sorted):
                if peak_idx in assigned_peaks:
                    continue
                next_active[next_track_id] = [[float(time_index), float(bin_index), freq_hz, value_linear, level_db]]
                next_track_id += 1

            active_tracks = next_active

        completed.extend(active_tracks.values())

        rows: list[list[float]] = []
        line_id = 0
        for track_rows in completed:
            if len(track_rows) < 2:
                continue
            start = track_rows[0]
            end = track_rows[-1]
            duration = int(end[0] - start[0] + 1)
            slope = 0.0 if duration <= 1 else (end[2] - start[2]) / (duration - 1)
            mean_level = float(np.mean([row[4] for row in track_rows]))
            mean_value = float(np.mean([row[3] for row in track_rows]))
            score = float(duration * mean_value)
            rows.append(
                [
                    float(line_id),
                    start[0],
                    end[0],
                    float(duration),
                    start[2],
                    end[2],
                    slope,
                    mean_level,
                    score,
                ]
            )
            line_id += 1

        table = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, 9), dtype=np.float64)
        payload = write_array_result(
            array=table,
            out_ref=out_ref,
            tool="line_detect",
            fs=fs_val,
            axis_time=None,
            units="line-table",
            channels=[],
            extra_meta={
                "columns": [
                    "line_id",
                    "time_start_index",
                    "time_end_index",
                    "duration_frames",
                    "freq_start_hz",
                    "freq_end_hz",
                    "slope_hz_per_frame",
                    "mean_level_db_rel_frame",
                    "score",
                ],
                "method": "hough",
                "link_threshold_bins": max_bin_step,
                "det_ref": det_ref,
                "threshold_ref": threshold_ref,
                "source_units": meta.get("units", "normalized"),
            },
        )
        payload["count"] = int(table.shape[0])
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def snr_estimate(
    *,
    x_ref: str,
    out_ref: str,
    signal_region_ref: str | None = None,
    noise_region_ref: str | None = None,
    axis: int = -1,
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        axis_n = _normalize_axis(axis, x.ndim)
        power = np.abs(np.asarray(x, dtype=np.complex128 if np.iscomplexobj(x) else np.float64)) ** 2.0
        power_last = np.moveaxis(power, axis_n, -1)
        rows = power_last.reshape(-1, power_last.shape[-1])

        if signal_region_ref is not None:
            signal_mask = _region_mask_time_last(signal_region_ref, tuple(x.shape), axis_n)
        else:
            thresholds = np.percentile(rows, 90.0, axis=-1, keepdims=True)
            signal_mask = rows >= thresholds

        if noise_region_ref is not None:
            noise_mask = _region_mask_time_last(noise_region_ref, tuple(x.shape), axis_n)
        else:
            thresholds = np.percentile(rows, 50.0, axis=-1, keepdims=True)
            noise_mask = rows <= thresholds

        signal_power = np.zeros(rows.shape[0], dtype=np.float64)
        noise_power = np.zeros(rows.shape[0], dtype=np.float64)
        for idx in range(rows.shape[0]):
            sig_vals = rows[idx][signal_mask[idx]]
            noi_vals = rows[idx][noise_mask[idx]]
            signal_power[idx] = float(np.mean(sig_vals)) if sig_vals.size else 0.0
            noise_power[idx] = float(np.mean(noi_vals)) if noi_vals.size else np.finfo(np.float64).tiny

        snr_db = 10.0 * np.log10(np.maximum(signal_power, np.finfo(np.float64).tiny) / np.maximum(noise_power, np.finfo(np.float64).tiny))
        out_shape = power_last.shape[:-1]
        snr_arr = snr_db.reshape(out_shape)
        axis_time = _reduced_axis_time(meta.get("axis_time", -1), axis_n, False, x.ndim)
        payload = write_array_result(
            array=snr_arr.astype(np.float64, copy=False),
            out_ref=out_ref,
            tool="snr_estimate",
            fs=meta.get("fs"),
            axis_time=axis_time,
            units="dB",
            channels=meta.get("channels", "mono"),
            extra_meta={
                "signal_region_ref": signal_region_ref,
                "noise_region_ref": noise_region_ref,
                "estimation_mode": "masked" if (signal_region_ref or noise_region_ref) else "percentile",
            },
        )
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def noise_floor_estimate(
    *,
    x_ref: str,
    out_ref: str,
    axis: int = -1,
    method: str = "median",
    percentile: float = 25.0,
    keepdims: bool = False,
) -> dict[str, Any]:
    try:
        method_n = str(method).strip().lower()
        if method_n not in {"median", "percentile"}:
            raise ToolError("E_PARAM_RANGE", "method must be median|percentile", {"method": method})

        percentile_v = float(percentile)
        if not (0.0 <= percentile_v <= 100.0):
            raise ToolError("E_PARAM_RANGE", "percentile must lie in [0, 100]", {"percentile": percentile})

        x, meta = load_array(x_ref, "x_ref")
        axis_n = _normalize_axis(axis, x.ndim)
        magnitude = np.abs(np.asarray(x, dtype=np.complex128 if np.iscomplexobj(x) else np.float64))
        if method_n == "median":
            noise_floor = np.median(magnitude, axis=axis_n, keepdims=keepdims)
            percentile_used = 50.0
        else:
            noise_floor = np.percentile(magnitude, q=percentile_v, axis=axis_n, keepdims=keepdims)
            percentile_used = percentile_v

        axis_time = _reduced_axis_time(meta.get("axis_time", -1), axis_n, keepdims, x.ndim)
        return write_array_result(
            array=np.asarray(noise_floor, dtype=np.float64),
            out_ref=out_ref,
            tool="noise_floor_estimate",
            fs=meta.get("fs"),
            axis_time=axis_time,
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
            extra_meta={
                "method": method_n,
                "percentile": percentile_used,
                "computed_on": "magnitude",
                "keepdims": bool(keepdims),
            },
        )
    except Exception as exc:
        return safe_error_payload(exc)


def spl(
    *,
    x_ref: str,
    out_ref: str,
    ref_pa: float = 2e-5,
    axis: int = -1,
    weighting: str = "Z",
) -> dict[str, Any]:
    try:
        if ref_pa <= 0:
            raise ToolError("E_PARAM_RANGE", "ref_pa must be > 0", {"ref_pa": ref_pa})

        x, meta = load_array(x_ref, "x_ref")
        if np.iscomplexobj(x):
            raise ToolError("E_DTYPE_UNSUPPORTED", "spl input must be real-valued", {"dtype": str(x.dtype)})

        axis_n = _normalize_axis(axis, x.ndim)
        weighting_u = str(weighting).upper()
        if weighting_u not in {"A", "C", "Z"}:
            raise ToolError("E_PARAM_RANGE", "weighting must be A|C|Z", {"weighting": weighting})

        x_time_last = np.moveaxis(x, axis_n, -1)
        if weighting_u == "Z":
            x_weighted = np.asarray(x_time_last, dtype=np.float64)
        else:
            fs_val = _resolve_fs(None, meta)
            x_weighted = _apply_frequency_weighting(x_time_last, fs=fs_val, weighting=weighting_u)

        rms_values = np.sqrt(np.mean(np.square(x_weighted), axis=-1))
        spl_values = 20.0 * np.log10(np.maximum(rms_values, np.finfo(np.float64).tiny) / ref_pa)
        axis_time = _reduced_axis_time(meta.get("axis_time", -1), axis_n, False, x.ndim)
        return write_array_result(
            array=np.asarray(spl_values, dtype=np.float64),
            out_ref=out_ref,
            tool="spl",
            fs=meta.get("fs"),
            axis_time=axis_time,
            units=f"dB SPL ({weighting_u})",
            channels=meta.get("channels", "mono"),
        )
    except Exception as exc:
        return safe_error_payload(exc)


def log_mel_spectrogram(
    *,
    x_ref: str,
    out_ref: str,
    fs: float,
    n_mels: int,
    frame_len: int,
    hop_len: int,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        axis_time_meta = meta.get("axis_time", -1)
        axis_time = -1 if axis_time_meta is None else _normalize_axis(axis_time_meta, x.ndim)
        x_time_last = np.moveaxis(x, axis_time, -1)
        fs_val = _resolve_fs(fs, {})

        X, _, _ = _stft_core(
            x_time_last,
            fs=fs_val,
            frame_len=frame_len,
            hop_len=hop_len,
            n_fft=frame_len,
            window="hann",
            center=True,
            pad_mode="reflect",
        )
        power_spec = np.abs(X).astype(np.float64, copy=False) ** 2.0
        mel_filters = _mel_filter_bank(
            fs=fs_val,
            n_fft=_validate_positive_int("frame_len", frame_len, 1),
            n_mels=n_mels,
            fmin=fmin,
            fmax=float(fs_val / 2.0) if fmax is None else fmax,
        )
        mel_power = np.einsum("...ft,mf->...mt", power_spec, mel_filters, optimize=True)
        log_mel = np.log(np.maximum(mel_power, np.finfo(np.float64).tiny))

        return write_array_result(
            array=np.asarray(log_mel, dtype=np.float64),
            out_ref=out_ref,
            tool="log_mel_spectrogram",
            fs=fs_val,
            axis_time=-1,
            units="log-mel-power",
            channels=meta.get("channels", "mono"),
        )
    except Exception as exc:
        return safe_error_payload(exc)


def fir_apply(*, x_ref: str, h_ref: str, out_ref: str, mode: str = "same") -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        h, _ = load_array(h_ref, "h_ref")
        if h.ndim != 1:
            raise ToolError("E_SHAPE_MISMATCH", "h_ref must be a 1D FIR kernel", {"shape": list(h.shape)})
        if mode not in {"full", "same", "valid"}:
            raise ToolError("E_PARAM_RANGE", "mode must be full|same|valid", {"mode": mode})

        if x.ndim == 1:
            y = np.convolve(x, h, mode=mode)
        else:
            y = np.apply_along_axis(lambda v: np.convolve(v, h, mode=mode), axis=-1, arr=x)

        return write_array_result(
            array=np.asarray(y),
            out_ref=out_ref,
            tool="fir_apply",
            fs=meta.get("fs"),
            axis_time=meta.get("axis_time", -1),
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
        )
    except Exception as exc:
        return safe_error_payload(exc)


def fir_design(
    *,
    out_ref: str,
    n: int,
    cutoff: float | list[float],
    fs: float | None = None,
    pass_zero: bool | str = True,
    window: str | tuple[str, float] = "hann",
    scale: bool = True,
) -> dict[str, Any]:
    try:
        n_i = _validate_positive_int("n", n, 1)
        fs_val = None if fs is None else _resolve_fs(fs, {})
        cutoff_use, _, freq_units = _resolve_design_cutoff(cutoff, fs_val)
        pass_zero_use = _normalize_fir_pass_zero(pass_zero)

        taps = spsig.firwin(
            numtaps=n_i,
            cutoff=cutoff_use,
            window=window,
            pass_zero=pass_zero_use,
            scale=bool(scale),
            fs=fs_val,
        )
        warnings: list[str] = []
        if fs_val is None:
            warnings.append("cutoff interpreted as normalized digital frequency relative to Nyquist")

        return write_array_result(
            array=np.asarray(taps, dtype=np.float64),
            out_ref=out_ref,
            tool="fir_design",
            fs=fs_val,
            axis_time=-1,
            units="linear",
            channels="mono",
            warnings=warnings,
            extra_meta={
                "filter_family": "fir",
                "numtaps": n_i,
                "cutoff": cutoff_use,
                "frequency_units": freq_units,
                "pass_zero": pass_zero_use,
                "window": window,
                "scale": bool(scale),
            },
        )
    except ValueError as exc:
        return safe_error_payload(ToolError("E_PARAM_RANGE", "Invalid FIR design configuration", {"message": str(exc)}))
    except Exception as exc:
        return safe_error_payload(exc)


def iir_apply(
    *,
    x_ref: str,
    b_ref: str,
    a_ref: str,
    out_ref: str,
    axis: int = -1,
    zi_ref: str | None = None,
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        b, _ = load_array(b_ref, "b_ref")
        a, _ = load_array(a_ref, "a_ref")
        if b.ndim != 1 or a.ndim != 1:
            raise ToolError("E_SHAPE_MISMATCH", "b_ref and a_ref must be 1D coefficients", {"b_shape": list(b.shape), "a_shape": list(a.shape)})
        if a.size == 0 or a[0] == 0:
            raise ToolError("E_PARAM_RANGE", "a[0] must be non-zero", {"a0": None if a.size == 0 else a[0].item()})

        axis_n = _normalize_axis(axis, x.ndim)
        zf = None
        if zi_ref is None:
            y = spsig.lfilter(b, a, x, axis=axis_n)
        else:
            zi, _ = load_array(zi_ref, "zi_ref")
            y, zf = spsig.lfilter(b, a, x, axis=axis_n, zi=zi)

        payload = write_array_result(
            array=np.asarray(y),
            out_ref=out_ref,
            tool="iir_apply",
            fs=meta.get("fs"),
            axis_time=meta.get("axis_time", -1),
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
        )

        if zf is not None:
            out_path = ref_to_path(out_ref, "out_ref", allow_fragment=False)
            zf_path = out_path.with_name(f"{out_path.stem}.zf.npy")
            zf_ref = _uri_from_path(zf_path)
            write_array_result(
                array=np.asarray(zf),
                out_ref=zf_ref,
                tool="iir_apply_zf",
                fs=meta.get("fs"),
                axis_time=None,
                units=meta.get("units", "normalized"),
                channels=meta.get("channels", "mono"),
            )
            payload["zf_ref"] = zf_ref

        return payload
    except ValueError as exc:
        return safe_error_payload(ToolError("E_SHAPE_MISMATCH", "IIR filtering shape mismatch", {"message": str(exc)}))
    except Exception as exc:
        return safe_error_payload(exc)


def iir_design(
    *,
    out_ref: str,
    ftype: str,
    order: int,
    cutoff: float | list[float],
    fs: float | None = None,
    btype: str = "lowpass",
    rp: float | None = None,
    rs: float | None = None,
    output: str = "sos",
) -> dict[str, Any]:
    try:
        order_i = _validate_positive_int("order", order, 1)
        fs_val = None if fs is None else _resolve_fs(fs, {})
        cutoff_use, _, freq_units = _resolve_design_cutoff(cutoff, fs_val)
        btype_use = _normalize_iir_btype(btype)
        output_use = str(output).strip().lower()
        if output_use not in {"ba", "sos"}:
            raise ToolError("E_PARAM_RANGE", "output must be ba|sos", {"output": output})

        kwargs: dict[str, Any] = {
            "N": order_i,
            "Wn": cutoff_use,
            "btype": btype_use,
            "ftype": str(ftype).strip().lower(),
            "output": output_use,
        }
        if fs_val is not None:
            kwargs["fs"] = fs_val
        if rp is not None:
            kwargs["rp"] = float(rp)
        if rs is not None:
            kwargs["rs"] = float(rs)

        warnings: list[str] = []
        if fs_val is None:
            warnings.append("cutoff interpreted as normalized digital frequency relative to Nyquist")

        if output_use == "sos":
            sos = spsig.iirfilter(**kwargs)
            return write_array_result(
                array=np.asarray(sos, dtype=np.float64),
                out_ref=out_ref,
                tool="iir_design",
                fs=fs_val,
                axis_time=None,
                units="linear",
                channels=[],
                warnings=warnings,
                extra_meta={
                    "filter_family": "iir",
                    "representation": "sos",
                    "ftype": kwargs["ftype"],
                    "order": order_i,
                    "btype": btype_use,
                    "cutoff": cutoff_use,
                    "frequency_units": freq_units,
                    "rp": rp,
                    "rs": rs,
                },
            )

        out_path = ref_to_path(out_ref, "out_ref", allow_fragment=False)
        if out_path.suffix.lower() != ".npz":
            raise ToolError("E_REF_INVALID", "iir_design with output='ba' requires out_ref to end with .npz", {"path": str(out_path)})

        b, a = spsig.iirfilter(**kwargs)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_path, b=np.asarray(b, dtype=np.float64), a=np.asarray(a, dtype=np.float64))
        payload = write_file_result(
            out_ref=out_ref,
            tool="iir_design",
            fs=fs_val,
            shape=[int(len(b)), int(len(a))],
            dtype="float64",
            axis_time=None,
            units="linear",
            channels=[],
            warnings=warnings,
            extra_meta={
                "filter_family": "iir",
                "representation": "ba",
                "bundle_keys": ["b", "a"],
                "ftype": kwargs["ftype"],
                "order": order_i,
                "btype": btype_use,
                "cutoff": cutoff_use,
                "frequency_units": freq_units,
                "rp": rp,
                "rs": rs,
            },
        )
        payload["b_ref"] = f"{out_ref}#b"
        payload["a_ref"] = f"{out_ref}#a"
        return payload
    except ValueError as exc:
        return safe_error_payload(ToolError("E_PARAM_RANGE", "Invalid IIR design configuration", {"message": str(exc)}))
    except Exception as exc:
        return safe_error_payload(exc)


def sos_apply(
    *,
    x_ref: str,
    sos_ref: str,
    out_ref: str,
    axis: int = -1,
    zi_ref: str | None = None,
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        sos, _ = load_array(sos_ref, "sos_ref")
        if sos.ndim != 2 or sos.shape[-1] != 6:
            raise ToolError("E_SHAPE_MISMATCH", "sos_ref must be a 2D array with shape (n_sections, 6)", {"shape": list(sos.shape)})

        axis_n = _normalize_axis(axis, x.ndim)
        zf = None
        if zi_ref is None:
            y = spsig.sosfilt(sos, x, axis=axis_n)
        else:
            zi, _ = load_array(zi_ref, "zi_ref")
            y, zf = spsig.sosfilt(sos, x, axis=axis_n, zi=zi)

        payload = write_array_result(
            array=np.asarray(y),
            out_ref=out_ref,
            tool="sos_apply",
            fs=meta.get("fs"),
            axis_time=meta.get("axis_time", -1),
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
            extra_meta={"representation": "sos"},
        )

        if zf is not None:
            out_path = ref_to_path(out_ref, "out_ref", allow_fragment=False)
            zf_path = out_path.with_name(f"{out_path.stem}.zf.npy")
            zf_ref = _uri_from_path(zf_path)
            write_array_result(
                array=np.asarray(zf),
                out_ref=zf_ref,
                tool="sos_apply_zf",
                fs=meta.get("fs"),
                axis_time=None,
                units=meta.get("units", "normalized"),
                channels=meta.get("channels", "mono"),
            )
            payload["zf_ref"] = zf_ref

        return payload
    except ValueError as exc:
        return safe_error_payload(ToolError("E_SHAPE_MISMATCH", "SOS filtering shape mismatch", {"message": str(exc)}))
    except Exception as exc:
        return safe_error_payload(exc)


def resample_poly(
    *,
    x_ref: str,
    out_ref: str,
    up: int,
    down: int,
    axis: int = -1,
    window: tuple[str, float] | str = ("kaiser", 5.0),
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        up_i = _validate_positive_int("up", up, 1)
        down_i = _validate_positive_int("down", down, 1)
        axis_n = _normalize_axis(axis, x.ndim)

        y = spsig.resample_poly(x, up=up_i, down=down_i, axis=axis_n, window=window)
        fs_in = meta.get("fs")
        fs_out = None if fs_in is None else float(fs_in) * (up_i / down_i)
        return write_array_result(
            array=np.asarray(y),
            out_ref=out_ref,
            tool="resample_poly",
            fs=fs_out,
            axis_time=meta.get("axis_time", -1),
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
        )
    except ValueError as exc:
        return safe_error_payload(ToolError("E_PARAM_RANGE", "Invalid resample_poly configuration", {"message": str(exc)}))
    except Exception as exc:
        return safe_error_payload(exc)


def decimate(
    *,
    x_ref: str,
    out_ref: str,
    factor: int,
    axis: int = -1,
    ftype: str = "iir",
    zero_phase: bool = True,
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        factor_i = _validate_positive_int("factor", factor, 2)
        axis_n = _normalize_axis(axis, x.ndim)
        if ftype not in {"iir", "fir"}:
            raise ToolError("E_PARAM_RANGE", "ftype must be iir|fir", {"ftype": ftype})

        y = spsig.decimate(x, q=factor_i, axis=axis_n, ftype=ftype, zero_phase=bool(zero_phase))
        fs_in = meta.get("fs")
        fs_out = None if fs_in is None else float(fs_in) / factor_i
        return write_array_result(
            array=np.asarray(y),
            out_ref=out_ref,
            tool="decimate",
            fs=fs_out,
            axis_time=meta.get("axis_time", -1),
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
        )
    except ValueError as exc:
        return safe_error_payload(ToolError("E_PARAM_RANGE", "Invalid decimate configuration", {"message": str(exc)}))
    except Exception as exc:
        return safe_error_payload(exc)


def correlate(
    *,
    x_ref: str,
    y_ref: str,
    out_ref: str,
    mode: str = "full",
    method: str = "auto",
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        y, y_meta = load_array(y_ref, "y_ref")
        if x.ndim != y.ndim:
            raise ToolError("E_SHAPE_MISMATCH", "x_ref and y_ref must have the same rank", {"x_shape": list(x.shape), "y_shape": list(y.shape)})
        if mode not in {"full", "same", "valid"}:
            raise ToolError("E_PARAM_RANGE", "mode must be full|same|valid", {"mode": mode})
        if method not in {"auto", "direct", "fft"}:
            raise ToolError("E_PARAM_RANGE", "method must be auto|direct|fft", {"method": method})

        axis_x = -1 if meta.get("axis_time") is None else _normalize_axis(meta.get("axis_time", -1), x.ndim)
        axis_y = -1 if y_meta.get("axis_time") is None else _normalize_axis(y_meta.get("axis_time", -1), y.ndim)
        corr = _apply_binary_time_axis(
            x,
            y,
            axis_x=axis_x,
            axis_y=axis_y,
            func=lambda a, b: spsig.correlate(a, b, mode=mode, method=method),
        )
        return write_array_result(
            array=np.asarray(corr),
            out_ref=out_ref,
            tool="correlate",
            fs=meta.get("fs"),
            axis_time=axis_x,
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
        )
    except Exception as exc:
        return safe_error_payload(exc)


def xcorr_normalized(
    *,
    x_ref: str,
    y_ref: str,
    out_ref: str,
    max_lag: int | None = None,
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        y, y_meta = load_array(y_ref, "y_ref")
        if x.ndim != y.ndim:
            raise ToolError("E_SHAPE_MISMATCH", "x_ref and y_ref must have the same rank", {"x_shape": list(x.shape), "y_shape": list(y.shape)})

        max_lag_i = None if max_lag is None else _validate_positive_int("max_lag", max_lag, 0)
        axis_x = -1 if meta.get("axis_time") is None else _normalize_axis(meta.get("axis_time", -1), x.ndim)
        axis_y = -1 if y_meta.get("axis_time") is None else _normalize_axis(y_meta.get("axis_time", -1), y.ndim)

        def _corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            corr = spsig.correlate(a, b, mode="full", method="auto").astype(np.float64, copy=False)
            denom = float(np.sqrt(np.sum(np.abs(a) ** 2) * np.sum(np.abs(b) ** 2)))
            if denom > np.finfo(np.float64).tiny:
                corr = corr / denom
            else:
                corr = np.zeros_like(corr)

            if max_lag_i is not None:
                lags = np.arange(-(b.shape[0] - 1), a.shape[0], dtype=np.int64)
                corr = corr[np.abs(lags) <= max_lag_i]
            return corr

        corr = _apply_binary_time_axis(x, y, axis_x=axis_x, axis_y=axis_y, func=_corr)
        return write_array_result(
            array=np.asarray(corr, dtype=np.float64),
            out_ref=out_ref,
            tool="xcorr_normalized",
            fs=meta.get("fs"),
            axis_time=axis_x,
            units="normalized-correlation",
            channels=meta.get("channels", "mono"),
            extra_meta={"max_lag": max_lag_i},
        )
    except Exception as exc:
        return safe_error_payload(exc)


def hilbert(*, x_ref: str, out_ref: str, axis: int = -1) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        if np.iscomplexobj(x):
            raise ToolError("E_DTYPE_UNSUPPORTED", "hilbert input must be real-valued", {"dtype": str(x.dtype)})

        axis_n = _normalize_axis(axis, x.ndim)
        xa = spsig.hilbert(x, axis=axis_n)
        xa = xa.astype(_complex_dtype_for_input(x), copy=False)
        return write_array_result(
            array=xa,
            out_ref=out_ref,
            tool="hilbert",
            fs=meta.get("fs"),
            axis_time=meta.get("axis_time", -1),
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
        )
    except Exception as exc:
        return safe_error_payload(exc)


def envelope(
    *,
    x_ref: str,
    out_ref: str,
    method: str = "hilbert",
    lp_cutoff: float | None = None,
    fs: float | None = None,
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        if np.iscomplexobj(x):
            raise ToolError("E_DTYPE_UNSUPPORTED", "envelope input must be real-valued", {"dtype": str(x.dtype)})

        method_use = str(method).strip().lower()
        if method_use != "hilbert":
            raise ToolError("E_PARAM_RANGE", "method must be hilbert", {"method": method})

        axis_time_meta = meta.get("axis_time", -1)
        axis_time = -1 if axis_time_meta is None else _normalize_axis(axis_time_meta, x.ndim)
        x_time_last = np.moveaxis(np.asarray(x, dtype=np.float64), axis_time, -1)
        env = np.abs(spsig.hilbert(x_time_last, axis=-1))

        fs_out = meta.get("fs") if fs is None else _resolve_fs(fs, {})
        if lp_cutoff is not None:
            fs_filter = _resolve_fs(fs, meta)
            cutoff_hz = float(lp_cutoff)
            if cutoff_hz <= 0.0 or cutoff_hz >= (fs_filter / 2.0):
                raise ToolError("E_PARAM_RANGE", "lp_cutoff must lie in (0, fs/2)", {"lp_cutoff": cutoff_hz, "fs": fs_filter})
            sos = spsig.butter(4, cutoff_hz, btype="lowpass", fs=fs_filter, output="sos")
            env = spsig.sosfiltfilt(sos, env, axis=-1)

        out = np.moveaxis(np.asarray(env, dtype=np.float64), -1, axis_time)
        return write_array_result(
            array=out,
            out_ref=out_ref,
            tool="envelope",
            fs=fs_out,
            axis_time=axis_time,
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
            extra_meta={"method": method_use, "lp_cutoff": None if lp_cutoff is None else float(lp_cutoff)},
        )
    except Exception as exc:
        return safe_error_payload(exc)


def instantaneous_amplitude(*, xa_ref: str, out_ref: str, axis: int = -1) -> dict[str, Any]:
    try:
        xa, meta = load_array(xa_ref, "xa_ref")
        _normalize_axis(axis, xa.ndim)
        amp = np.abs(xa).astype(np.float64, copy=False)
        return write_array_result(
            array=amp,
            out_ref=out_ref,
            tool="instantaneous_amplitude",
            fs=meta.get("fs"),
            axis_time=meta.get("axis_time", -1),
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
        )
    except Exception as exc:
        return safe_error_payload(exc)


def instantaneous_phase(
    *,
    xa_ref: str,
    out_ref: str,
    axis: int = -1,
    unwrap: bool = True,
) -> dict[str, Any]:
    try:
        xa, meta = load_array(xa_ref, "xa_ref")
        axis_n = _normalize_axis(axis, xa.ndim)
        phase = np.angle(xa)
        if unwrap:
            phase = np.unwrap(phase, axis=axis_n)
        phase = phase.astype(np.float64, copy=False)
        return write_array_result(
            array=phase,
            out_ref=out_ref,
            tool="instantaneous_phase",
            fs=meta.get("fs"),
            axis_time=meta.get("axis_time", -1),
            units="rad",
            channels=meta.get("channels", "mono"),
            extra_meta={"unwrapped": bool(unwrap)},
        )
    except Exception as exc:
        return safe_error_payload(exc)


def instantaneous_frequency(
    *,
    xa_ref: str,
    out_ref: str,
    fs: float,
    axis: int = -1,
    diff_method: str = "central",
) -> dict[str, Any]:
    try:
        xa, meta = load_array(xa_ref, "xa_ref")
        axis_n = _normalize_axis(axis, xa.ndim)
        fs_val = _resolve_fs(fs, {})
        method = str(diff_method).strip().lower()
        if method not in {"central", "forward", "backward"}:
            raise ToolError("E_PARAM_RANGE", "diff_method must be central|forward|backward", {"diff_method": diff_method})

        phase = np.unwrap(np.angle(xa), axis=axis_n)
        if method == "central":
            dphi_dt = np.gradient(phase, 1.0 / fs_val, axis=axis_n, edge_order=1)
        elif method == "forward":
            tail = np.take(phase, [-1], axis=axis_n)
            dphi = np.diff(phase, axis=axis_n, append=tail)
            dphi_dt = dphi * fs_val
        else:
            head = np.take(phase, [0], axis=axis_n)
            dphi = np.diff(phase, axis=axis_n, prepend=head)
            dphi_dt = dphi * fs_val

        inst_freq = (dphi_dt / (2.0 * np.pi)).astype(np.float64, copy=False)
        return write_array_result(
            array=inst_freq,
            out_ref=out_ref,
            tool="instantaneous_frequency",
            fs=fs_val,
            axis_time=meta.get("axis_time", -1),
            units="Hz",
            channels=meta.get("channels", "mono"),
            extra_meta={"diff_method": method},
        )
    except Exception as exc:
        return safe_error_payload(exc)


def mean(*, x_ref: str, out_ref: str, axis: int = -1, keepdims: bool = False) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        axis_n = _normalize_axis(axis, x.ndim)

        y = np.mean(x, axis=axis_n, keepdims=keepdims)
        axis_time = _reduced_axis_time(meta.get("axis_time", -1), axis_n, keepdims, x.ndim)
        return write_array_result(
            array=np.asarray(y),
            out_ref=out_ref,
            tool="mean",
            fs=meta.get("fs"),
            axis_time=axis_time,
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
        )
    except Exception as exc:
        return safe_error_payload(exc)


def percentile(*, x_ref: str, out_ref: str, p: float, axis: int = -1, keepdims: bool = False) -> dict[str, Any]:
    try:
        p_v = float(p)
        if not (0.0 <= p_v <= 100.0):
            raise ToolError("E_PARAM_RANGE", "p must lie in [0, 100]", {"p": p})

        x, meta = load_array(x_ref, "x_ref")
        if np.iscomplexobj(x):
            raise ToolError("E_DTYPE_UNSUPPORTED", "percentile does not support complex arrays", {"dtype": str(x.dtype)})

        axis_n = _normalize_axis(axis, x.ndim)
        y = np.percentile(np.asarray(x, dtype=np.float64), q=p_v, axis=axis_n, keepdims=keepdims)
        axis_time = _reduced_axis_time(meta.get("axis_time", -1), axis_n, keepdims, x.ndim)
        return write_array_result(
            array=np.asarray(y, dtype=np.float64),
            out_ref=out_ref,
            tool="percentile",
            fs=meta.get("fs"),
            axis_time=axis_time,
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
            extra_meta={"p": p_v},
        )
    except Exception as exc:
        return safe_error_payload(exc)


def rms(*, x_ref: str, out_ref: str, axis: int = -1, keepdims: bool = False) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        axis_n = _normalize_axis(axis, x.ndim)

        power = np.abs(x) ** 2
        y = np.sqrt(np.mean(power, axis=axis_n, keepdims=keepdims))
        y = y.astype(np.float64 if x.dtype.kind == "c" else x.dtype, copy=False)

        axis_time = _reduced_axis_time(meta.get("axis_time", -1), axis_n, keepdims, x.ndim)
        return write_array_result(
            array=y,
            out_ref=out_ref,
            tool="rms",
            fs=meta.get("fs"),
            axis_time=axis_time,
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
        )
    except Exception as exc:
        return safe_error_payload(exc)


def peak(*, x_ref: str, out_ref: str, axis: int = -1, keepdims: bool = False) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        axis_n = _normalize_axis(axis, x.ndim)

        y = np.max(np.abs(x), axis=axis_n, keepdims=keepdims)
        y = y.astype(np.float64 if x.dtype.kind == "c" else x.dtype, copy=False)

        axis_time = _reduced_axis_time(meta.get("axis_time", -1), axis_n, keepdims, x.ndim)
        return write_array_result(
            array=y,
            out_ref=out_ref,
            tool="peak",
            fs=meta.get("fs"),
            axis_time=axis_time,
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
        )
    except Exception as exc:
        return safe_error_payload(exc)


def peak_to_peak(*, x_ref: str, out_ref: str, axis: int = -1, keepdims: bool = False) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        if np.iscomplexobj(x):
            raise ToolError("E_DTYPE_UNSUPPORTED", "peak_to_peak does not support complex arrays", {"dtype": str(x.dtype)})

        axis_n = _normalize_axis(axis, x.ndim)
        y = np.ptp(x, axis=axis_n, keepdims=keepdims)
        y = y.astype(x.dtype, copy=False)

        axis_time = _reduced_axis_time(meta.get("axis_time", -1), axis_n, keepdims, x.ndim)
        return write_array_result(
            array=y,
            out_ref=out_ref,
            tool="peak_to_peak",
            fs=meta.get("fs"),
            axis_time=axis_time,
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
        )
    except Exception as exc:
        return safe_error_payload(exc)


def clip(*, x_ref: str, out_ref: str, lo: float, hi: float) -> dict[str, Any]:
    try:
        if lo > hi:
            raise ToolError("E_PARAM_RANGE", "lo must be <= hi", {"lo": lo, "hi": hi})

        x, meta = load_array(x_ref, "x_ref")
        y = np.clip(x, lo, hi)

        return write_array_result(
            array=np.asarray(y),
            out_ref=out_ref,
            tool="clip",
            fs=meta.get("fs"),
            axis_time=meta.get("axis_time", -1),
            units=meta.get("units", "normalized"),
            channels=meta.get("channels", "mono"),
        )
    except Exception as exc:
        return safe_error_payload(exc)


def db_amplitude(*, x_ref: str, out_ref: str, ref: float = 1.0, amin: float = 1e-12) -> dict[str, Any]:
    try:
        if ref <= 0:
            raise ToolError("E_PARAM_RANGE", "ref must be > 0", {"ref": ref})
        if amin <= 0:
            raise ToolError("E_PARAM_RANGE", "amin must be > 0", {"amin": amin})

        x, meta = load_array(x_ref, "x_ref")
        y = 20.0 * np.log10(np.maximum(np.abs(x), amin) / ref)
        y = y.astype(np.float64, copy=False)

        return write_array_result(
            array=y,
            out_ref=out_ref,
            tool="db_amplitude",
            fs=meta.get("fs"),
            axis_time=meta.get("axis_time", -1),
            units="dB",
            channels=meta.get("channels", "mono"),
        )
    except Exception as exc:
        return safe_error_payload(exc)


def _spectral_time_step_s(meta: dict[str, Any], fs: float | None, n_frames: int | None = None) -> float | None:
    time_step = meta.get("time_step_s")
    if time_step is not None:
        try:
            time_step_f = float(time_step)
        except Exception:
            time_step_f = None
        if time_step_f is not None and time_step_f >= 0.0:
            return time_step_f

    time_range = meta.get("time_range_s")
    if n_frames is not None and isinstance(time_range, list) and len(time_range) == 2:
        try:
            t_min = float(time_range[0])
            t_max = float(time_range[1])
        except Exception:
            t_min = None
            t_max = None
        if t_min is not None and t_max is not None and t_max >= t_min:
            if n_frames <= 1:
                return max(0.0, t_max - t_min)
            return (t_max - t_min) / float(n_frames - 1)

    hop_len = meta.get("hop_len")
    if hop_len is None:
        return None
    if fs is None:
        fs = meta.get("fs")
    if fs is None:
        return None
    try:
        hop_len_i = int(hop_len)
    except Exception:
        return None
    if hop_len_i <= 0:
        return None
    return hop_len_i / fs


def _load_table_ref(table_ref: str, field_name: str) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    table, meta = load_array(table_ref, field_name)
    if table.ndim == 1:
        if table.size == 0:
            table = np.empty((0, 0), dtype=np.float64)
        else:
            table = table.reshape(1, -1)
    if table.ndim != 2:
        raise ToolError("E_SHAPE_MISMATCH", f"{field_name} must reference a 2D table", {"shape": list(table.shape)})
    columns = meta.get("columns")
    if not isinstance(columns, list) or any(not isinstance(col, str) for col in columns):
        raise ToolError("E_REF_INVALID", f"{field_name} metadata must include string columns", {"columns": columns})
    return np.asarray(table, dtype=np.float64), [str(col) for col in columns], meta


def _table_column(columns: list[str], name: str, field_name: str) -> int:
    if name not in columns:
        raise ToolError("E_REF_INVALID", f"{field_name} is missing required column {name!r}", {"columns": columns})
    return columns.index(name)


def _resolve_period_range(period_range_s: Any, *, fs: float, n_samples: int) -> tuple[float, float]:
    if period_range_s is None:
        low = 1.0 / fs
        high = max(low * 2.0, min(2.0, max(n_samples / fs / 2.0, low * 2.0)))
        return low, high
    values = _coerce_float_sequence("period_range_s", period_range_s)
    if len(values) != 2:
        raise ToolError("E_PARAM_RANGE", "period_range_s must contain [min_s, max_s]", {"period_range_s": period_range_s})
    low, high = values
    if low <= 0.0 or high <= low:
        raise ToolError("E_PARAM_RANGE", "period_range_s must satisfy 0 < min < max", {"period_range_s": values})
    return low, high


def _band_mask_from_ref(freqs_hz: np.ndarray, band_ref: str | None, fs: float) -> tuple[np.ndarray, list[float] | None]:
    if band_ref is None:
        return np.ones(freqs_hz.shape, dtype=bool), None
    low_hz, high_hz = _resolve_band_hz_from_ref(band_ref, fs)
    mask = (freqs_hz >= low_hz) & (freqs_hz <= high_hz)
    if not np.any(mask):
        raise ToolError("E_PARAM_RANGE", "band_ref does not overlap the frequency axis", {"band_hz": [low_hz, high_hz]})
    return mask, [low_hz, high_hz]


def _peak_threshold_from_signal(y: np.ndarray, threshold_db: float | None) -> tuple[float, float, float]:
    abs_y = np.abs(np.asarray(y, dtype=np.float64))
    noise_floor = float(np.median(abs_y))
    mad = float(np.median(np.abs(abs_y - noise_floor)))
    if threshold_db is None:
        threshold = max(noise_floor + (6.0 * max(mad, np.finfo(np.float64).tiny)), noise_floor * 3.0, np.finfo(np.float64).tiny)
        threshold_db_rel = 20.0 * np.log10(threshold / max(noise_floor, np.finfo(np.float64).tiny))
    else:
        threshold_db_rel = float(threshold_db)
        threshold = max(noise_floor, np.finfo(np.float64).tiny) * (10.0 ** (threshold_db_rel / 20.0))
    return threshold, noise_floor, threshold_db_rel


def _linked_spectral_contours(
    mag: np.ndarray,
    freqs_hz: np.ndarray,
    *,
    threshold_db: float,
    max_peaks: int,
    max_bin_step: int,
    max_gap_frames: int,
) -> list[list[tuple[int, int, float, float]]]:
    next_track_id = 0
    active_tracks: dict[int, dict[str, Any]] = {}
    completed: list[list[tuple[int, int, float, float]]] = []

    for time_index in range(mag.shape[1]):
        peaks_sorted = sorted(
            _frame_peak_rows(mag[:, time_index], freqs_hz, threshold_db=threshold_db, max_peaks=max_peaks),
            key=lambda item: (-item[2], item[0]),
        )

        candidate_pairs: list[tuple[int, int, float, int, int]] = []
        for peak_idx, (bin_index, _freq_hz, value_linear, _level_db) in enumerate(peaks_sorted):
            for track_id, state in active_tracks.items():
                gap_frames = time_index - int(state["last_time_index"])
                if gap_frames <= 0 or gap_frames > (max_gap_frames + 1):
                    continue
                distance = abs(bin_index - int(state["last_bin"]))
                if distance <= (max_bin_step * gap_frames):
                    candidate_pairs.append((gap_frames, distance, -value_linear, track_id, peak_idx))

        assigned_tracks: set[int] = set()
        assigned_peaks: set[int] = set()
        assignments: dict[int, tuple[int, float, float]] = {}
        for _gap_frames, _distance, _neg_value, track_id, peak_idx in sorted(candidate_pairs):
            if track_id in assigned_tracks or peak_idx in assigned_peaks:
                continue
            bin_index, freq_hz, value_linear, _level_db = peaks_sorted[peak_idx]
            assignments[track_id] = (bin_index, freq_hz, value_linear)
            assigned_tracks.add(track_id)
            assigned_peaks.add(peak_idx)

        next_active_tracks: dict[int, dict[str, Any]] = {}
        for track_id, state in active_tracks.items():
            if track_id in assignments:
                bin_index, freq_hz, value_linear = assignments[track_id]
                points = list(state["points"])
                points.append((time_index, int(bin_index), float(freq_hz), float(value_linear)))
                next_active_tracks[track_id] = {
                    "points": points,
                    "last_time_index": time_index,
                    "last_bin": int(bin_index),
                }
            elif (time_index - int(state["last_time_index"])) <= max_gap_frames:
                next_active_tracks[track_id] = state
            else:
                completed.append(list(state["points"]))

        for peak_idx, (bin_index, freq_hz, value_linear, _level_db) in enumerate(peaks_sorted):
            if peak_idx in assigned_peaks:
                continue
            next_active_tracks[next_track_id] = {
                "points": [(time_index, int(bin_index), float(freq_hz), float(value_linear))],
                "last_time_index": time_index,
                "last_bin": int(bin_index),
            }
            next_track_id += 1

        active_tracks = next_active_tracks

    completed.extend(list(state["points"]) for state in active_tracks.values())
    return completed


RINGDOWN_PING_COLUMNS = [
    "event_id",
    "channel_index",
    "start_sample",
    "end_sample",
    "peak_sample",
    "start_time_s",
    "end_time_s",
    "peak_time_s",
    "duration_ms",
    "center_freq_hz",
    "bandwidth_hz",
    "peak_envelope",
    "snr_db",
    "decay_tau_ms",
    "decay_r2",
]


SOI_CLUSTER_COLUMNS = [
    "cluster_id",
    "channel_index",
    "start_time_s",
    "end_time_s",
    "duration_s",
    "event_count",
    "density_per_10s",
    "mean_ipi_s",
    "ipi_cv",
    "gap_in_range_ratio",
    "freq_low_hz",
    "freq_high_hz",
    "freq_span_hz",
    "in_band_ratio",
    "narrowband_ratio",
    "hop_ratio",
    "score",
    "is_match",
]


def _resolve_search_band_hz(
    band_hz: list[float] | tuple[float, float] | np.ndarray | None,
    *,
    fs: float,
    field_name: str = "band_hz",
) -> tuple[float, float]:
    nyquist = fs / 2.0
    if band_hz is None:
        high_default = min(8000.0, nyquist - max(25.0, 0.01 * fs))
        low_default = 3000.0
        if high_default <= low_default:
            raise ToolError(
                "E_PARAM_RANGE",
                "default 3-8 kHz search band does not fit below Nyquist; provide band_hz explicitly or use a higher fs",
                {"fs": fs, "nyquist_hz": nyquist},
            )
        values = [low_default, high_default]
    else:
        values = _coerce_float_sequence(field_name, band_hz)

    if len(values) != 2:
        raise ToolError("E_PARAM_RANGE", f"{field_name} must contain [low_hz, high_hz]", {field_name: values})

    low_hz, high_hz = sorted(float(value) for value in values)
    if low_hz <= 0.0 or high_hz >= nyquist or low_hz >= high_hz:
        raise ToolError(
            "E_PARAM_RANGE",
            f"{field_name} must satisfy 0 < low < high < fs/2",
            {field_name: [low_hz, high_hz], "fs": fs},
        )
    return low_hz, high_hz


def _occupied_bandwidth_hz(power: np.ndarray, freqs_hz: np.ndarray, peak_index: int) -> float:
    if power.size == 0 or freqs_hz.size == 0:
        return 0.0
    peak_power = float(power[peak_index])
    if peak_power <= 0.0:
        return 0.0
    # Use the half-power neighborhood around the dominant line so short ringdowns
    # are judged by their tonal core rather than by zero-padding skirts.
    active = power >= (peak_power * 0.5)
    left = int(peak_index)
    right = int(peak_index)
    while left > 0 and bool(active[left - 1]):
        left -= 1
    while right + 1 < power.size and bool(active[right + 1]):
        right += 1
    return float(freqs_hz[right] - freqs_hz[left])


def _fit_decay_tail(envelope: np.ndarray, fs: float) -> tuple[float, float]:
    env = np.asarray(envelope, dtype=np.float64)
    if env.size < 4:
        return float("nan"), 0.0

    peak_index = int(np.argmax(env))
    tail = env[peak_index:]
    if tail.size < 4 or float(tail[0]) <= 0.0:
        return float("nan"), 0.0

    floor = max(float(np.median(tail[-max(4, tail.size // 3) :])), np.finfo(np.float64).tiny)
    cutoff = max(0.12 * float(tail[0]), floor * 1.5)
    fit_len = 0
    while fit_len < tail.size and float(tail[fit_len]) >= cutoff:
        fit_len += 1
    fit_len = max(4, fit_len)
    if fit_len > tail.size:
        fit_len = tail.size
    tail_fit = tail[:fit_len]
    if tail_fit.size < 4 or np.any(tail_fit <= 0.0):
        return float("nan"), 0.0

    t = np.arange(tail_fit.size, dtype=np.float64) / fs
    y = np.log(tail_fit)
    slope, intercept = np.polyfit(t, y, 1)
    if not np.isfinite(slope) or slope >= 0.0:
        return float("nan"), 0.0

    predicted = (slope * t) + intercept
    ss_res = float(np.sum(np.square(y - predicted)))
    ss_tot = float(np.sum(np.square(y - np.mean(y))))
    r2 = 1.0 - (ss_res / max(ss_tot, np.finfo(np.float64).tiny))
    tau_ms = -1000.0 / slope
    return float(tau_ms), float(max(0.0, min(1.0, r2)))


def _bounded_score(value: float, good_lo: float, good_hi: float, zero_lo: float, zero_hi: float) -> float:
    if zero_lo >= good_lo or zero_hi <= good_hi:
        raise ToolError(
            "E_INTERNAL",
            "bounded score configuration is invalid",
            {
                "value": value,
                "good_lo": good_lo,
                "good_hi": good_hi,
                "zero_lo": zero_lo,
                "zero_hi": zero_hi,
            },
        )
    if good_lo <= value <= good_hi:
        return 1.0
    if value < good_lo:
        if value <= zero_lo:
            return 0.0
        return float((value - zero_lo) / (good_lo - zero_lo))
    if value >= zero_hi:
        return 0.0
    return float((zero_hi - value) / (zero_hi - good_hi))


def _ringdown_ping_detect_core(
    x: np.ndarray,
    *,
    fs: float,
    axis_time: int,
    band_hz: list[float] | tuple[float, float] | np.ndarray | None,
    threshold_db: float | None,
    min_duration_ms: float,
    max_duration_ms: float,
    refractory_ms: float,
    max_bandwidth_hz: float,
    min_decay_r2: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    axis_time_n = _normalize_axis(axis_time, x.ndim)
    x_time_last = np.moveaxis(np.asarray(x, dtype=np.float64), axis_time_n, -1)
    x_rows = x_time_last.reshape(-1, x_time_last.shape[-1])

    low_hz, high_hz = _resolve_search_band_hz(band_hz, fs=fs)
    min_duration_samples = max(1, int(round(_validate_nonnegative_float("min_duration_ms", min_duration_ms) * fs / 1000.0)))
    max_duration_samples = max(
        min_duration_samples,
        int(round(_validate_nonnegative_float("max_duration_ms", max_duration_ms) * fs / 1000.0)),
    )
    refractory_samples = max(1, int(round(_validate_nonnegative_float("refractory_ms", refractory_ms) * fs / 1000.0)))
    max_bandwidth_hz_v = _validate_nonnegative_float("max_bandwidth_hz", max_bandwidth_hz)
    min_decay_r2_v = float(min_decay_r2)
    if not (0.0 <= min_decay_r2_v <= 1.0):
        raise ToolError("E_PARAM_RANGE", "min_decay_r2 must lie in [0, 1]", {"min_decay_r2": min_decay_r2})

    sos = spsig.butter(4, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    filtered_rows = spsig.sosfiltfilt(sos, x_rows, axis=-1)
    envelope_rows = np.abs(spsig.hilbert(filtered_rows, axis=-1))

    rows: list[list[float]] = []
    thresholds_used: list[float] = []
    event_id = 0
    for channel_index, (row, env) in enumerate(zip(filtered_rows, envelope_rows, strict=True)):
        threshold, noise_floor, threshold_db_rel = _peak_threshold_from_signal(env, threshold_db)
        thresholds_used.append(float(threshold))
        prominence = max(noise_floor, np.finfo(np.float64).tiny)
        peaks, properties = spsig.find_peaks(env, height=threshold, distance=refractory_samples, prominence=prominence)
        if peaks.size == 0:
            continue

        for peak_sample, peak_envelope in zip(peaks.tolist(), properties["peak_heights"].tolist(), strict=True):
            boundary_level = max((0.2 * float(peak_envelope)), (1.5 * noise_floor), np.finfo(np.float64).tiny)
            start_sample = int(peak_sample)
            end_sample = int(peak_sample)
            while start_sample > 0 and float(env[start_sample]) > boundary_level:
                start_sample -= 1
            while end_sample + 1 < env.shape[-1] and float(env[end_sample]) > boundary_level:
                end_sample += 1
            if float(env[start_sample]) <= boundary_level and start_sample < int(peak_sample):
                start_sample += 1
            duration_samples = max(1, end_sample - start_sample + 1)
            if duration_samples < min_duration_samples or duration_samples > max_duration_samples:
                continue

            segment = row[start_sample : end_sample + 1]
            segment_env = env[start_sample : end_sample + 1]
            if segment.size < 3:
                continue
            window = np.hanning(segment.size) if segment.size > 1 else np.ones(segment.size, dtype=np.float64)
            n_fft = max(256, 1 << int(math.ceil(math.log2(max(segment.size * 8, 8)))))
            spectrum = np.abs(np.fft.rfft(segment * window, n=n_fft))
            freqs_hz = np.fft.rfftfreq(n_fft, d=1.0 / fs)
            band_mask = (freqs_hz >= low_hz) & (freqs_hz <= high_hz)
            if not np.any(band_mask):
                continue
            band_spectrum = spectrum[band_mask]
            band_freqs = freqs_hz[band_mask]
            peak_index = int(np.argmax(band_spectrum))
            power = np.square(band_spectrum)
            center_freq_hz = float(band_freqs[peak_index])
            bandwidth_hz = _occupied_bandwidth_hz(power, band_freqs, peak_index)
            if bandwidth_hz > max_bandwidth_hz_v:
                continue

            decay_tau_ms, decay_r2 = _fit_decay_tail(segment_env, fs)
            if decay_r2 < min_decay_r2_v:
                continue

            snr_db = 20.0 * np.log10(max(float(peak_envelope), np.finfo(np.float64).tiny) / max(noise_floor, np.finfo(np.float64).tiny))
            rows.append(
                [
                    float(event_id),
                    float(channel_index),
                    float(start_sample),
                    float(end_sample),
                    float(peak_sample),
                    start_sample / fs,
                    end_sample / fs,
                    peak_sample / fs,
                    (1000.0 * duration_samples) / fs,
                    center_freq_hz,
                    bandwidth_hz,
                    float(peak_envelope),
                    float(snr_db),
                    float(decay_tau_ms),
                    float(decay_r2),
                ]
            )
            event_id += 1

    table = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, len(RINGDOWN_PING_COLUMNS)), dtype=np.float64)
    return table, {
        "columns": list(RINGDOWN_PING_COLUMNS),
        "band_hz": [low_hz, high_hz],
        "min_duration_ms": float(min_duration_ms),
        "max_duration_ms": float(max_duration_ms),
        "refractory_ms": float(refractory_ms),
        "max_bandwidth_hz": max_bandwidth_hz_v,
        "threshold_db": threshold_db,
        "thresholds_used": thresholds_used,
        "min_decay_r2": min_decay_r2_v,
    }


def ringdown_ping_detect(
    *,
    x_ref: str,
    out_ref: str,
    fs: float,
    band_hz: list[float] | None = None,
    threshold_db: float | None = None,
    min_duration_ms: float = 3.0,
    max_duration_ms: float = 15.0,
    refractory_ms: float = 40.0,
    max_bandwidth_hz: float = 500.0,
    min_decay_r2: float = 0.2,
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        if np.iscomplexobj(x):
            raise ToolError("E_DTYPE_UNSUPPORTED", "ringdown_ping_detect input must be real-valued", {"dtype": str(x.dtype)})

        fs_val = _resolve_fs(fs, meta)
        axis_time = -1 if meta.get("axis_time", -1) is None else _normalize_axis(meta.get("axis_time", -1), x.ndim)
        table, extra_meta = _ringdown_ping_detect_core(
            x,
            fs=fs_val,
            axis_time=axis_time,
            band_hz=band_hz,
            threshold_db=threshold_db,
            min_duration_ms=min_duration_ms,
            max_duration_ms=max_duration_ms,
            refractory_ms=refractory_ms,
            max_bandwidth_hz=max_bandwidth_hz,
            min_decay_r2=min_decay_r2,
        )
        payload = write_array_result(
            array=table,
            out_ref=out_ref,
            tool="ringdown_ping_detect",
            fs=fs_val,
            axis_time=None,
            units="ringdown-ping-table",
            channels=[],
            extra_meta=extra_meta,
        )
        payload["count"] = int(table.shape[0])
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def soi_detect(
    *,
    x_ref: str,
    out_ref: str,
    fs: float,
    band_hz: list[float] | None = None,
    threshold_db: float | None = None,
    min_duration_ms: float = 3.0,
    max_duration_ms: float = 15.0,
    refractory_ms: float = 40.0,
    max_bandwidth_hz: float = 500.0,
    min_decay_r2: float = 0.2,
    cluster_gap_s: float = 0.75,
    gap_range_s: list[float] | None = None,
    min_cluster_duration_s: float = 10.0,
    max_cluster_duration_s: float = 20.0,
    density_range_per_10s: list[float] | None = None,
    min_events: int = 20,
    min_hop_hz: float = 150.0,
    score_threshold: float = 0.6,
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        if np.iscomplexobj(x):
            raise ToolError("E_DTYPE_UNSUPPORTED", "soi_detect input must be real-valued", {"dtype": str(x.dtype)})

        fs_val = _resolve_fs(fs, meta)
        axis_time = -1 if meta.get("axis_time", -1) is None else _normalize_axis(meta.get("axis_time", -1), x.ndim)
        table, detector_meta = _ringdown_ping_detect_core(
            x,
            fs=fs_val,
            axis_time=axis_time,
            band_hz=band_hz,
            threshold_db=threshold_db,
            min_duration_ms=min_duration_ms,
            max_duration_ms=max_duration_ms,
            refractory_ms=refractory_ms,
            max_bandwidth_hz=max_bandwidth_hz,
            min_decay_r2=min_decay_r2,
        )
        if table.shape[0] == 0:
            payload = write_array_result(
                array=np.empty((0, len(SOI_CLUSTER_COLUMNS)), dtype=np.float64),
                out_ref=out_ref,
                tool="soi_detect",
                fs=fs_val,
                axis_time=None,
                units="soi-cluster-table",
                channels=[],
                extra_meta={
                    "columns": list(SOI_CLUSTER_COLUMNS),
                    "detector_meta": detector_meta,
                    "source_event_count": 0,
                },
            )
            payload["count"] = 0
            payload["match_count"] = 0
            return payload

        cluster_gap_s_v = _validate_nonnegative_float("cluster_gap_s", cluster_gap_s)
        min_cluster_duration_s_v = _validate_nonnegative_float("min_cluster_duration_s", min_cluster_duration_s)
        max_cluster_duration_s_v = _validate_nonnegative_float("max_cluster_duration_s", max_cluster_duration_s)
        if max_cluster_duration_s_v <= min_cluster_duration_s_v:
            raise ToolError(
                "E_PARAM_RANGE",
                "max_cluster_duration_s must be greater than min_cluster_duration_s",
                {
                    "min_cluster_duration_s": min_cluster_duration_s_v,
                    "max_cluster_duration_s": max_cluster_duration_s_v,
                },
            )
        min_events_i = _validate_positive_int("min_events", min_events, 2)
        min_hop_hz_v = _validate_nonnegative_float("min_hop_hz", min_hop_hz)
        score_threshold_v = float(score_threshold)
        if not (0.0 <= score_threshold_v <= 1.0):
            raise ToolError("E_PARAM_RANGE", "score_threshold must lie in [0, 1]", {"score_threshold": score_threshold})

        gap_values = [0.1, 0.5] if gap_range_s is None else _coerce_float_sequence("gap_range_s", gap_range_s)
        if len(gap_values) != 2:
            raise ToolError("E_PARAM_RANGE", "gap_range_s must contain [min_s, max_s]", {"gap_range_s": gap_range_s})
        gap_min_s, gap_max_s = sorted(float(value) for value in gap_values)
        if gap_min_s <= 0.0 or gap_max_s <= gap_min_s:
            raise ToolError("E_PARAM_RANGE", "gap_range_s must satisfy 0 < min < max", {"gap_range_s": gap_values})

        density_values = [20.0, 150.0] if density_range_per_10s is None else _coerce_float_sequence("density_range_per_10s", density_range_per_10s)
        if len(density_values) != 2:
            raise ToolError(
                "E_PARAM_RANGE",
                "density_range_per_10s must contain [min_density, max_density]",
                {"density_range_per_10s": density_range_per_10s},
            )
        density_min, density_max = sorted(float(value) for value in density_values)
        if density_min <= 0.0 or density_max <= density_min:
            raise ToolError(
                "E_PARAM_RANGE",
                "density_range_per_10s must satisfy 0 < min < max",
                {"density_range_per_10s": density_values},
            )

        columns = detector_meta["columns"]
        channel_col = int(columns.index("channel_index"))
        start_col = int(columns.index("start_time_s"))
        end_col = int(columns.index("end_time_s"))
        peak_col = int(columns.index("peak_time_s"))
        duration_col = int(columns.index("duration_ms"))
        freq_col = int(columns.index("center_freq_hz"))
        bandwidth_col = int(columns.index("bandwidth_hz"))
        decay_col = int(columns.index("decay_r2"))
        band_low_hz, band_high_hz = detector_meta["band_hz"]

        rows: list[list[float]] = []
        cluster_id = 0
        for channel_value in sorted(set(table[:, channel_col].astype(int).tolist())):
            channel_table = table[table[:, channel_col].astype(int) == channel_value]
            order = np.argsort(channel_table[:, peak_col])
            channel_table = channel_table[order]
            if channel_table.shape[0] < min_events_i:
                continue

            start_index = 0
            for idx in range(1, channel_table.shape[0]):
                gap_s = float(channel_table[idx, peak_col] - channel_table[idx - 1, peak_col])
                if gap_s > cluster_gap_s_v:
                    cluster_events = channel_table[start_index:idx]
                    if cluster_events.shape[0] >= min_events_i:
                        peak_times = cluster_events[:, peak_col]
                        ipis = np.diff(peak_times)
                        if ipis.size > 0:
                            duration_s = float(cluster_events[-1, end_col] - cluster_events[0, start_col])
                            density_per_10s = (10.0 * cluster_events.shape[0]) / max(duration_s, np.finfo(np.float64).tiny)
                            mean_ipi_s = float(np.mean(ipis))
                            ipi_cv = float(np.std(ipis) / max(mean_ipi_s, np.finfo(np.float64).tiny))
                            gap_in_range_ratio = float(np.mean((ipis >= gap_min_s) & (ipis <= gap_max_s)))
                            freqs = cluster_events[:, freq_col]
                            bandwidths = cluster_events[:, bandwidth_col]
                            decay_r2 = cluster_events[:, decay_col]
                            hop_ratio = float(np.mean(np.abs(np.diff(freqs)) >= min_hop_hz_v)) if freqs.size > 1 else 0.0
                            freq_low_hz = float(np.min(freqs))
                            freq_high_hz = float(np.max(freqs))
                            freq_span_hz = float(freq_high_hz - freq_low_hz)
                            in_band_ratio = float(np.mean((freqs >= band_low_hz) & (freqs <= band_high_hz)))
                            narrowband_ratio = float(np.mean(bandwidths <= max_bandwidth_hz))
                            duration_score = _bounded_score(
                                duration_s,
                                min_cluster_duration_s_v,
                                max_cluster_duration_s_v,
                                max(1.0, min_cluster_duration_s_v * 0.5),
                                max_cluster_duration_s_v * 1.5,
                            )
                            density_score = _bounded_score(
                                density_per_10s,
                                density_min,
                                density_max,
                                max(1.0, density_min * 0.5),
                                density_max * 1.5,
                            )
                            irregularity_score = float(max(0.0, min(1.0, (ipi_cv - 0.05) / 0.25)))
                            span_score = float(max(0.0, min(1.0, freq_span_hz / 2000.0)))
                            shape_score = float(max(0.0, min(1.0, np.nanmedian(decay_r2))))
                            score = float(
                                (0.18 * duration_score)
                                + (0.18 * density_score)
                                + (0.18 * gap_in_range_ratio)
                                + (0.12 * irregularity_score)
                                + (0.12 * in_band_ratio)
                                + (0.10 * narrowband_ratio)
                                + (0.07 * hop_ratio)
                                + (0.05 * span_score)
                                + (0.0 * shape_score)
                            )
                            is_match = float(
                                score >= score_threshold_v
                                and duration_s >= min_cluster_duration_s_v
                                and duration_s <= max_cluster_duration_s_v
                                and density_per_10s >= density_min
                                and density_per_10s <= density_max
                                and gap_in_range_ratio >= 0.6
                                and in_band_ratio >= 0.8
                                and narrowband_ratio >= 0.8
                                and hop_ratio >= 0.3
                            )
                            rows.append(
                                [
                                    float(cluster_id),
                                    float(channel_value),
                                    float(cluster_events[0, start_col]),
                                    float(cluster_events[-1, end_col]),
                                    duration_s,
                                    float(cluster_events.shape[0]),
                                    density_per_10s,
                                    mean_ipi_s,
                                    ipi_cv,
                                    gap_in_range_ratio,
                                    freq_low_hz,
                                    freq_high_hz,
                                    freq_span_hz,
                                    in_band_ratio,
                                    narrowband_ratio,
                                    hop_ratio,
                                    score,
                                    is_match,
                                ]
                            )
                            cluster_id += 1
                    start_index = idx

            cluster_events = channel_table[start_index:]
            if cluster_events.shape[0] >= min_events_i:
                peak_times = cluster_events[:, peak_col]
                ipis = np.diff(peak_times)
                if ipis.size > 0:
                    duration_s = float(cluster_events[-1, end_col] - cluster_events[0, start_col])
                    density_per_10s = (10.0 * cluster_events.shape[0]) / max(duration_s, np.finfo(np.float64).tiny)
                    mean_ipi_s = float(np.mean(ipis))
                    ipi_cv = float(np.std(ipis) / max(mean_ipi_s, np.finfo(np.float64).tiny))
                    gap_in_range_ratio = float(np.mean((ipis >= gap_min_s) & (ipis <= gap_max_s)))
                    freqs = cluster_events[:, freq_col]
                    bandwidths = cluster_events[:, bandwidth_col]
                    decay_r2 = cluster_events[:, decay_col]
                    hop_ratio = float(np.mean(np.abs(np.diff(freqs)) >= min_hop_hz_v)) if freqs.size > 1 else 0.0
                    freq_low_hz = float(np.min(freqs))
                    freq_high_hz = float(np.max(freqs))
                    freq_span_hz = float(freq_high_hz - freq_low_hz)
                    in_band_ratio = float(np.mean((freqs >= band_low_hz) & (freqs <= band_high_hz)))
                    narrowband_ratio = float(np.mean(bandwidths <= max_bandwidth_hz))
                    duration_score = _bounded_score(
                        duration_s,
                        min_cluster_duration_s_v,
                        max_cluster_duration_s_v,
                        max(1.0, min_cluster_duration_s_v * 0.5),
                        max_cluster_duration_s_v * 1.5,
                    )
                    density_score = _bounded_score(
                        density_per_10s,
                        density_min,
                        density_max,
                        max(1.0, density_min * 0.5),
                        density_max * 1.5,
                    )
                    irregularity_score = float(max(0.0, min(1.0, (ipi_cv - 0.05) / 0.25)))
                    span_score = float(max(0.0, min(1.0, freq_span_hz / 2000.0)))
                    shape_score = float(max(0.0, min(1.0, np.nanmedian(decay_r2))))
                    score = float(
                        (0.18 * duration_score)
                        + (0.18 * density_score)
                        + (0.18 * gap_in_range_ratio)
                        + (0.12 * irregularity_score)
                        + (0.12 * in_band_ratio)
                        + (0.10 * narrowband_ratio)
                        + (0.07 * hop_ratio)
                        + (0.05 * span_score)
                        + (0.0 * shape_score)
                    )
                    is_match = float(
                        score >= score_threshold_v
                        and duration_s >= min_cluster_duration_s_v
                        and duration_s <= max_cluster_duration_s_v
                        and density_per_10s >= density_min
                        and density_per_10s <= density_max
                        and gap_in_range_ratio >= 0.6
                        and in_band_ratio >= 0.8
                        and narrowband_ratio >= 0.8
                        and hop_ratio >= 0.3
                    )
                    rows.append(
                        [
                            float(cluster_id),
                            float(channel_value),
                            float(cluster_events[0, start_col]),
                            float(cluster_events[-1, end_col]),
                            duration_s,
                            float(cluster_events.shape[0]),
                            density_per_10s,
                            mean_ipi_s,
                            ipi_cv,
                            gap_in_range_ratio,
                            freq_low_hz,
                            freq_high_hz,
                            freq_span_hz,
                            in_band_ratio,
                            narrowband_ratio,
                            hop_ratio,
                            score,
                            is_match,
                        ]
                    )
                    cluster_id += 1

        cluster_table = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, len(SOI_CLUSTER_COLUMNS)), dtype=np.float64)
        payload = write_array_result(
            array=cluster_table,
            out_ref=out_ref,
            tool="soi_detect",
            fs=fs_val,
            axis_time=None,
            units="soi-cluster-table",
            channels=[],
            extra_meta={
                "columns": list(SOI_CLUSTER_COLUMNS),
                "detector_meta": detector_meta,
                "gap_range_s": [gap_min_s, gap_max_s],
                "cluster_gap_s": cluster_gap_s_v,
                "min_cluster_duration_s": min_cluster_duration_s_v,
                "max_cluster_duration_s": max_cluster_duration_s_v,
                "density_range_per_10s": [density_min, density_max],
                "min_events": min_events_i,
                "min_hop_hz": min_hop_hz_v,
                "score_threshold": score_threshold_v,
                "source_event_count": int(table.shape[0]),
            },
        )
        payload["count"] = int(cluster_table.shape[0])
        payload["match_count"] = int(np.sum(cluster_table[:, -1] > 0.0)) if cluster_table.size else 0
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def click_detect(
    *,
    x_ref: str,
    out_ref: str,
    fs: float,
    band_ref: str | None = None,
    threshold_db: float | None = None,
    min_width_ms: float = 0.05,
    max_width_ms: float = 5.0,
    refractory_ms: float = 2.0,
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        if np.iscomplexobj(x):
            raise ToolError("E_DTYPE_UNSUPPORTED", "click_detect input must be real-valued", {"dtype": str(x.dtype)})

        fs_val = _resolve_fs(fs, meta)
        min_width_samples = max(1, int(round(_validate_nonnegative_float("min_width_ms", min_width_ms) * fs_val / 1000.0)))
        max_width_samples = max(min_width_samples, int(round(_validate_nonnegative_float("max_width_ms", max_width_ms) * fs_val / 1000.0)))
        refractory_samples = max(1, int(round(_validate_nonnegative_float("refractory_ms", refractory_ms) * fs_val / 1000.0)))

        axis_time_meta = meta.get("axis_time", -1)
        axis_time = -1 if axis_time_meta is None else _normalize_axis(axis_time_meta, x.ndim)
        x_time_last = np.moveaxis(np.asarray(x, dtype=np.float64), axis_time, -1)
        x_rows = x_time_last.reshape(-1, x_time_last.shape[-1])

        band_hz: list[float] | None = None
        if band_ref is not None:
            low_hz, high_hz = _resolve_band_hz_from_ref(band_ref, fs_val)
            sos = spsig.butter(4, [low_hz, high_hz], btype="bandpass", fs=fs_val, output="sos")
            x_rows = spsig.sosfiltfilt(sos, x_rows, axis=-1)
            band_hz = [low_hz, high_hz]

        rows: list[list[float]] = []
        thresholds_used: list[float] = []
        event_id = 0
        for channel_index, row in enumerate(x_rows):
            abs_row = np.abs(row)
            threshold, noise_floor, threshold_db_rel = _peak_threshold_from_signal(abs_row, threshold_db)
            thresholds_used.append(threshold)
            peaks, properties = spsig.find_peaks(abs_row, height=threshold, distance=refractory_samples)
            if peaks.size == 0:
                continue

            widths, _width_heights, left_ips, right_ips = spsig.peak_widths(abs_row, peaks, rel_height=0.5)
            for peak_sample, peak_value, width_samples, left_ip, right_ip in zip(
                peaks.tolist(),
                properties["peak_heights"].tolist(),
                widths.tolist(),
                left_ips.tolist(),
                right_ips.tolist(),
                strict=True,
            ):
                width_i = max(1, int(round(width_samples)))
                if width_i < min_width_samples or width_i > max_width_samples:
                    continue
                start_sample = max(0, int(np.floor(left_ip)))
                end_sample = min(row.shape[-1] - 1, int(np.ceil(right_ip)))
                energy = float(np.sum(np.square(row[start_sample : end_sample + 1])))
                rows.append(
                    [
                        float(event_id),
                        float(channel_index),
                        float(start_sample),
                        float(end_sample),
                        float(peak_sample),
                        start_sample / fs_val,
                        end_sample / fs_val,
                        peak_sample / fs_val,
                        (1000.0 * width_i) / fs_val,
                        float(peak_value),
                        energy,
                        noise_floor,
                        threshold_db_rel,
                    ]
                )
                event_id += 1

        table = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, 13), dtype=np.float64)
        payload = write_array_result(
            array=table,
            out_ref=out_ref,
            tool="click_detect",
            fs=fs_val,
            axis_time=None,
            units="click-event-table",
            channels=[],
            extra_meta={
                "columns": [
                    "event_id",
                    "channel_index",
                    "start_sample",
                    "end_sample",
                    "peak_sample",
                    "start_time_s",
                    "end_time_s",
                    "peak_time_s",
                    "width_ms",
                    "peak_value",
                    "energy",
                    "noise_floor",
                    "threshold_db_rel_noise_floor",
                ],
                "band_hz": band_hz,
                "min_width_ms": float(min_width_ms),
                "max_width_ms": float(max_width_ms),
                "refractory_ms": float(refractory_ms),
                "threshold_db": threshold_db,
                "thresholds_used": thresholds_used,
            },
        )
        payload["count"] = int(table.shape[0])
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def pulse_train_detect(
    *,
    events_ref: str,
    out_ref: str,
    min_count: int = 3,
    period_range_s: list[float] | None = None,
    jitter_tol: float = 0.25,
) -> dict[str, Any]:
    try:
        min_count_i = _validate_positive_int("min_count", min_count, 2)
        jitter_tol_v = _validate_nonnegative_float("jitter_tol", jitter_tol)
        table, columns, meta = _load_table_ref(events_ref, "events_ref")
        if table.shape[0] == 0:
            payload = write_array_result(
                array=np.empty((0, 8), dtype=np.float64),
                out_ref=out_ref,
                tool="pulse_train_detect",
                axis_time=None,
                units="pulse-train-table",
                channels=[],
                extra_meta={
                    "columns": [
                        "train_id",
                        "channel_index",
                        "start_time_s",
                        "end_time_s",
                        "pulse_count",
                        "mean_ipi_s",
                        "ipi_std_s",
                        "regularity_score",
                    ],
                    "events_ref": events_ref,
                },
            )
            payload["count"] = 0
            return payload

        time_col = _table_column(columns, "peak_time_s", "events_ref")
        channel_col = _table_column(columns, "channel_index", "events_ref")
        if period_range_s is not None:
            period_min_s, period_max_s = _resolve_period_range(period_range_s, fs=max(float(meta.get("fs") or 1.0), 1.0), n_samples=2)
        else:
            period_min_s, period_max_s = (0.0, float("inf"))

        rows: list[list[float]] = []
        train_id = 0
        for channel_value in sorted(set(table[:, channel_col].astype(int).tolist())):
            times = np.sort(table[table[:, channel_col].astype(int) == channel_value, time_col].astype(np.float64))
            if times.size < min_count_i:
                continue

            start_idx = 0
            while start_idx <= (times.size - min_count_i):
                first_ipi = float(times[start_idx + 1] - times[start_idx])
                if first_ipi <= period_min_s or first_ipi >= period_max_s:
                    start_idx += 1
                    continue

                ipis = [first_ipi]
                end_idx = start_idx + 1
                while end_idx + 1 < times.size:
                    next_ipi = float(times[end_idx + 1] - times[end_idx])
                    ref_ipi = float(np.median(ipis))
                    if next_ipi <= period_min_s or next_ipi >= period_max_s:
                        break
                    if abs(next_ipi - ref_ipi) > (jitter_tol_v * max(ref_ipi, np.finfo(np.float64).tiny)):
                        break
                    ipis.append(next_ipi)
                    end_idx += 1

                pulse_count = end_idx - start_idx + 1
                if pulse_count >= min_count_i:
                    ipi_arr = np.asarray(ipis, dtype=np.float64)
                    mean_ipi = float(np.mean(ipi_arr))
                    std_ipi = float(np.std(ipi_arr))
                    regularity = 1.0 / (1.0 + (std_ipi / max(mean_ipi, np.finfo(np.float64).tiny)))
                    rows.append(
                        [
                            float(train_id),
                            float(channel_value),
                            float(times[start_idx]),
                            float(times[end_idx]),
                            float(pulse_count),
                            mean_ipi,
                            std_ipi,
                            regularity,
                        ]
                    )
                    train_id += 1
                    start_idx = end_idx + 1
                else:
                    start_idx += 1

        train_table = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, 8), dtype=np.float64)
        payload = write_array_result(
            array=train_table,
            out_ref=out_ref,
            tool="pulse_train_detect",
            axis_time=None,
            units="pulse-train-table",
            channels=[],
            extra_meta={
                "columns": [
                    "train_id",
                    "channel_index",
                    "start_time_s",
                    "end_time_s",
                    "pulse_count",
                    "mean_ipi_s",
                    "ipi_std_s",
                    "regularity_score",
                ],
                "events_ref": events_ref,
                "min_count": min_count_i,
                "period_range_s": None if period_range_s is None else [period_min_s, period_max_s],
                "jitter_tol": jitter_tol_v,
            },
        )
        payload["count"] = int(train_table.shape[0])
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def whistle_track(
    *,
    S_ref: str,
    out_ref: str,
    fs: float | None = None,
    axis_freq: int = -2,
    axis_time: int = -1,
    min_duration_s: float = 0.1,
    min_bandwidth_hz: float = 100.0,
    max_gap_s: float = 0.05,
) -> dict[str, Any]:
    try:
        S, meta = load_array(S_ref, "S_ref")
        fs_val = None if fs is None else _resolve_fs(fs, {})
        min_duration_s_v = _validate_nonnegative_float("min_duration_s", min_duration_s)
        min_bandwidth_hz_v = _validate_nonnegative_float("min_bandwidth_hz", min_bandwidth_hz)
        max_gap_s_v = _validate_nonnegative_float("max_gap_s", max_gap_s)
        S_ft = _spectral_plane_2d(S, axis_freq=axis_freq, axis_time=axis_time)
        mag = np.abs(np.asarray(S_ft, dtype=np.complex128 if np.iscomplexobj(S_ft) else np.float64))
        freqs_hz = _freq_grid_from_meta(meta, mag.shape[0], fs=fs_val, require_hz=True)
        freq_res_hz = freqs_hz[1] - freqs_hz[0] if freqs_hz.size > 1 else 0.0
        time_step_s = _spectral_time_step_s(meta, fs_val, mag.shape[1])
        max_gap_frames = max(1, int(np.ceil(max_gap_s_v / max(time_step_s or 1.0, np.finfo(np.float64).tiny))))
        max_bin_step = max(1, int(np.ceil(max(2.0 * freq_res_hz, min_bandwidth_hz_v / 6.0) / max(freq_res_hz, np.finfo(np.float64).tiny))))

        contour_points = _linked_spectral_contours(
            mag,
            freqs_hz,
            threshold_db=-18.0,
            max_peaks=20,
            max_bin_step=max_bin_step,
            max_gap_frames=max_gap_frames,
        )

        rows: list[list[float]] = []
        contour_id = 0
        for points in contour_points:
            if len(points) < 2:
                continue
            time_indices = np.asarray([item[0] for item in points], dtype=np.float64)
            freqs = np.asarray([item[2] for item in points], dtype=np.float64)
            values = np.asarray([item[3] for item in points], dtype=np.float64)
            duration_frames = int(time_indices[-1] - time_indices[0] + 1)
            duration_s = duration_frames * time_step_s if time_step_s is not None else float(duration_frames)
            bandwidth_hz = float(np.max(freqs) - np.min(freqs))
            if duration_s < min_duration_s_v or bandwidth_hz < min_bandwidth_hz_v:
                continue
            slope = 0.0 if len(freqs) < 2 else float((freqs[-1] - freqs[0]) / max(duration_s, np.finfo(np.float64).tiny))
            curvature = 0.0
            if len(freqs) >= 3:
                denom = (time_step_s or 1.0) ** 2
                curvature = float(np.mean(np.abs(np.diff(freqs, n=2))) / max(denom, np.finfo(np.float64).tiny))
            rows.append(
                [
                    float(contour_id),
                    float(time_indices[0]),
                    float(time_indices[-1]),
                    float(duration_frames),
                    float(duration_s),
                    float(freqs[0]),
                    float(freqs[-1]),
                    float(np.min(freqs)),
                    float(np.max(freqs)),
                    bandwidth_hz,
                    slope,
                    curvature,
                    float(np.mean(values)),
                ]
            )
            contour_id += 1

        table = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, 13), dtype=np.float64)
        payload = write_array_result(
            array=table,
            out_ref=out_ref,
            tool="whistle_track",
            fs=_meta_or_default(meta, "fs", fs_val),
            axis_time=None,
            units="whistle-contour-table",
            channels=[],
            extra_meta={
                "columns": [
                    "contour_id",
                    "time_start_index",
                    "time_end_index",
                    "duration_frames",
                    "duration_s",
                    "freq_start_hz",
                    "freq_end_hz",
                    "freq_min_hz",
                    "freq_max_hz",
                    "bandwidth_hz",
                    "slope_hz_per_s",
                    "curvature_hz_per_s2",
                    "mean_value_linear",
                ],
                "min_duration_s": min_duration_s_v,
                "min_bandwidth_hz": min_bandwidth_hz_v,
                "max_gap_s": max_gap_s_v,
                "time_step_s": time_step_s,
            },
        )
        payload["count"] = int(table.shape[0])
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def fm_sweep_detect(
    *,
    S_ref: str,
    out_ref: str,
    fs: float | None = None,
    axis_freq: int = -2,
    axis_time: int = -1,
    direction: str = "either",
    min_duration_s: float = 0.05,
    min_bandwidth_hz: float = 200.0,
) -> dict[str, Any]:
    try:
        direction_u = str(direction).strip().lower()
        if direction_u not in {"up", "down", "either"}:
            raise ToolError("E_PARAM_RANGE", "direction must be up|down|either", {"direction": direction})

        S, meta = load_array(S_ref, "S_ref")
        fs_val = None if fs is None else _resolve_fs(fs, {})
        min_duration_s_v = _validate_nonnegative_float("min_duration_s", min_duration_s)
        min_bandwidth_hz_v = _validate_nonnegative_float("min_bandwidth_hz", min_bandwidth_hz)
        S_ft = _spectral_plane_2d(S, axis_freq=axis_freq, axis_time=axis_time)
        mag = np.abs(np.asarray(S_ft, dtype=np.complex128 if np.iscomplexobj(S_ft) else np.float64))
        freqs_hz = _freq_grid_from_meta(meta, mag.shape[0], fs=fs_val, require_hz=True)
        freq_res_hz = freqs_hz[1] - freqs_hz[0] if freqs_hz.size > 1 else 0.0
        time_step_s = _spectral_time_step_s(meta, fs_val, mag.shape[1]) or 1.0
        contour_points = _linked_spectral_contours(
            mag,
            freqs_hz,
            threshold_db=-16.0,
            max_peaks=16,
            max_bin_step=max(1, int(np.ceil((min_bandwidth_hz_v / 4.0) / max(freq_res_hz, np.finfo(np.float64).tiny)))),
            max_gap_frames=1,
        )

        rows: list[list[float]] = []
        sweep_id = 0
        for points in contour_points:
            if len(points) < 2:
                continue
            time_indices = np.asarray([item[0] for item in points], dtype=np.float64)
            freqs = np.asarray([item[2] for item in points], dtype=np.float64)
            values = np.asarray([item[3] for item in points], dtype=np.float64)
            duration_frames = int(time_indices[-1] - time_indices[0] + 1)
            duration_s = duration_frames * time_step_s
            bandwidth_hz = float(np.max(freqs) - np.min(freqs))
            if duration_s < min_duration_s_v or bandwidth_hz < min_bandwidth_hz_v:
                continue

            diffs = np.diff(freqs)
            positive_fraction = float(np.mean(diffs > 0.0)) if diffs.size else 0.0
            negative_fraction = float(np.mean(diffs < 0.0)) if diffs.size else 0.0
            monotonicity = max(positive_fraction, negative_fraction)
            if monotonicity < 0.75:
                continue

            if positive_fraction >= negative_fraction:
                direction_code = 1.0
                if direction_u == "down":
                    continue
            else:
                direction_code = -1.0
                if direction_u == "up":
                    continue

            rate_hz_per_s = float((freqs[-1] - freqs[0]) / max(duration_s, np.finfo(np.float64).tiny))
            rows.append(
                [
                    float(sweep_id),
                    float(time_indices[0]),
                    float(time_indices[-1]),
                    float(duration_frames),
                    float(duration_s),
                    float(freqs[0]),
                    float(freqs[-1]),
                    bandwidth_hz,
                    rate_hz_per_s,
                    direction_code,
                    monotonicity,
                    float(np.mean(values)),
                ]
            )
            sweep_id += 1

        table = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, 12), dtype=np.float64)
        payload = write_array_result(
            array=table,
            out_ref=out_ref,
            tool="fm_sweep_detect",
            fs=_meta_or_default(meta, "fs", fs_val),
            axis_time=None,
            units="fm-sweep-table",
            channels=[],
            extra_meta={
                "columns": [
                    "sweep_id",
                    "time_start_index",
                    "time_end_index",
                    "duration_frames",
                    "duration_s",
                    "freq_start_hz",
                    "freq_end_hz",
                    "bandwidth_hz",
                    "rate_hz_per_s",
                    "direction_code",
                    "monotonicity",
                    "mean_value_linear",
                ],
                "direction_code_meaning": {"1": "up", "-1": "down"},
                "direction": direction_u,
                "min_duration_s": min_duration_s_v,
                "min_bandwidth_hz": min_bandwidth_hz_v,
                "time_step_s": time_step_s,
            },
        )
        payload["count"] = int(table.shape[0])
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def transient_call_segment(
    *,
    x_ref: str,
    out_ref: str,
    fs: float,
    method: str = "energy",
    frame_len: int | None = None,
    hop_len: int | None = None,
    pad_s: float = 0.05,
    merge_gap_s: float = 0.1,
) -> dict[str, Any]:
    try:
        method_u = str(method).strip().lower()
        if method_u != "energy":
            raise ToolError("E_PARAM_RANGE", "method must be energy", {"method": method})

        x, meta = load_array(x_ref, "x_ref")
        if np.iscomplexobj(x):
            raise ToolError("E_DTYPE_UNSUPPORTED", "transient_call_segment input must be real-valued", {"dtype": str(x.dtype)})

        fs_val = _resolve_fs(fs, meta)
        frame_len_i = max(1, int(round(0.02 * fs_val))) if frame_len is None else _validate_positive_int("frame_len", frame_len, 1)
        hop_len_i = max(1, frame_len_i // 2) if hop_len is None else _validate_positive_int("hop_len", hop_len, 1)
        if hop_len_i > frame_len_i:
            raise ToolError("E_PARAM_RANGE", "hop_len must be <= frame_len", {"hop_len": hop_len_i, "frame_len": frame_len_i})
        pad_samples = max(0, int(round(_validate_nonnegative_float("pad_s", pad_s) * fs_val)))
        merge_gap_samples = max(0, int(round(_validate_nonnegative_float("merge_gap_s", merge_gap_s) * fs_val)))

        axis_time_meta = meta.get("axis_time", -1)
        axis_time = -1 if axis_time_meta is None else _normalize_axis(axis_time_meta, x.ndim)
        x_time_last = np.moveaxis(np.asarray(x, dtype=np.float64), axis_time, -1)
        x_rows = x_time_last.reshape(-1, x_time_last.shape[-1])

        rows: list[list[float]] = []
        segment_id = 0
        window = np.ones(frame_len_i, dtype=np.float64) / frame_len_i
        for channel_index, row in enumerate(x_rows):
            envelope = np.sqrt(np.convolve(np.square(row), window, mode="same"))
            sampled = envelope[::hop_len_i]
            baseline = float(np.median(sampled))
            mad = float(np.median(np.abs(sampled - baseline)))
            threshold = max(baseline + (4.0 * max(mad, np.finfo(np.float64).tiny)), baseline * 2.0, np.finfo(np.float64).tiny)
            active = sampled >= threshold
            if not np.any(active):
                continue

            intervals: list[tuple[int, int]] = []
            start_idx: int | None = None
            for idx, flag in enumerate(active.tolist()):
                if flag and start_idx is None:
                    start_idx = idx
                elif (not flag) and start_idx is not None:
                    intervals.append((start_idx, idx - 1))
                    start_idx = None
            if start_idx is not None:
                intervals.append((start_idx, active.size - 1))

            merged: list[tuple[int, int]] = []
            for interval_start, interval_end in intervals:
                start_sample = max(0, (interval_start * hop_len_i) - pad_samples)
                end_sample = min(row.shape[-1] - 1, (interval_end * hop_len_i) + frame_len_i + pad_samples)
                if merged and (start_sample - merged[-1][1]) <= merge_gap_samples:
                    merged[-1] = (merged[-1][0], end_sample)
                else:
                    merged.append((start_sample, end_sample))

            for start_sample, end_sample in merged:
                segment = row[start_sample : end_sample + 1]
                rows.append(
                    [
                        float(segment_id),
                        float(channel_index),
                        float(start_sample),
                        float(end_sample),
                        start_sample / fs_val,
                        end_sample / fs_val,
                        (end_sample - start_sample + 1) / fs_val,
                        float(np.max(np.abs(segment))),
                        float(np.sqrt(np.mean(np.square(segment)))),
                    ]
                )
                segment_id += 1

        table = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, 9), dtype=np.float64)
        payload = write_array_result(
            array=table,
            out_ref=out_ref,
            tool="transient_call_segment",
            fs=fs_val,
            axis_time=None,
            units="segment-table",
            channels=[],
            extra_meta={
                "columns": [
                    "segment_id",
                    "channel_index",
                    "start_sample",
                    "end_sample",
                    "start_time_s",
                    "end_time_s",
                    "duration_s",
                    "peak_value",
                    "rms_value",
                ],
                "method": method_u,
                "frame_len": frame_len_i,
                "hop_len": hop_len_i,
                "pad_s": float(pad_s),
                "merge_gap_s": float(merge_gap_s),
            },
        )
        payload["count"] = int(table.shape[0])
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def chorus_detect(
    *,
    S_ref: str,
    out_ref: str,
    fs: float | None = None,
    axis_freq: int = -2,
    axis_time: int = -1,
    band_ref: str | None = None,
    min_occupancy: float = 0.3,
    min_duration_s: float = 5.0,
) -> dict[str, Any]:
    try:
        min_occupancy_v = float(min_occupancy)
        if not (0.0 < min_occupancy_v <= 1.0):
            raise ToolError("E_PARAM_RANGE", "min_occupancy must lie in (0, 1]", {"min_occupancy": min_occupancy})
        min_duration_s_v = _validate_nonnegative_float("min_duration_s", min_duration_s)

        S, meta = load_array(S_ref, "S_ref")
        fs_val = None if fs is None else _resolve_fs(fs, {})
        S_ft = _spectral_plane_2d(S, axis_freq=axis_freq, axis_time=axis_time)
        plane = np.abs(np.asarray(S_ft, dtype=np.complex128)) if np.iscomplexobj(S_ft) else np.asarray(S_ft, dtype=np.float64)
        freqs_hz = _freq_grid_from_meta(meta, plane.shape[0], fs=fs_val, require_hz=True)
        fs_for_band = _meta_or_default(meta, "fs", fs_val)
        if band_ref is not None and fs_for_band is None:
            raise ToolError("E_PARAM_MISSING", "band_ref requires fs metadata or an explicit fs argument", {})
        band_mask, band_hz = _band_mask_from_ref(freqs_hz, band_ref, fs_for_band if fs_for_band is not None else float(np.max(freqs_hz) * 2.0))
        band_plane = plane[band_mask, :]
        if band_plane.shape[0] == 0:
            raise ToolError("E_PARAM_RANGE", "No frequency bins remain after band selection", {})

        active = np.zeros_like(band_plane, dtype=bool)
        for time_index in range(band_plane.shape[1]):
            frame = band_plane[:, time_index]
            frame_median = float(np.median(frame))
            if np.min(frame) >= 0.0:
                threshold = max(frame_median * 3.0, frame_median + np.finfo(np.float64).tiny)
                active[:, time_index] = frame >= threshold
            else:
                active[:, time_index] = frame >= (frame_median + 6.0)
        occupancy = np.mean(active, axis=0)
        time_step_s = _spectral_time_step_s(meta, fs_val, plane.shape[1]) or 1.0
        min_frames = max(1, int(np.ceil(min_duration_s_v / time_step_s)))

        rows: list[list[float]] = []
        chorus_id = 0
        start_idx: int | None = None
        for time_index, value in enumerate(occupancy.tolist()):
            if value >= min_occupancy_v and start_idx is None:
                start_idx = time_index
            elif value < min_occupancy_v and start_idx is not None:
                if (time_index - start_idx) >= min_frames:
                    interval_active = active[:, start_idx:time_index]
                    bin_activity = np.mean(interval_active, axis=1) >= 0.4
                    active_freqs = freqs_hz[band_mask][bin_activity]
                    if active_freqs.size == 0:
                        active_freqs = freqs_hz[band_mask]
                    rows.append(
                        [
                            float(chorus_id),
                            float(start_idx),
                            float(time_index - 1),
                            float(time_index - start_idx),
                            float((time_index - start_idx) * time_step_s),
                            float(np.min(active_freqs)),
                            float(np.max(active_freqs)),
                            float(np.mean(occupancy[start_idx:time_index])),
                            float(np.mean(band_plane[:, start_idx:time_index])),
                        ]
                    )
                    chorus_id += 1
                start_idx = None
        if start_idx is not None and (occupancy.size - start_idx) >= min_frames:
            interval_active = active[:, start_idx:]
            bin_activity = np.mean(interval_active, axis=1) >= 0.4
            active_freqs = freqs_hz[band_mask][bin_activity]
            if active_freqs.size == 0:
                active_freqs = freqs_hz[band_mask]
            rows.append(
                [
                    float(chorus_id),
                    float(start_idx),
                    float(occupancy.size - 1),
                    float(occupancy.size - start_idx),
                    float((occupancy.size - start_idx) * time_step_s),
                    float(np.min(active_freqs)),
                    float(np.max(active_freqs)),
                    float(np.mean(occupancy[start_idx:])),
                    float(np.mean(band_plane[:, start_idx:])),
                ]
            )

        table = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, 9), dtype=np.float64)
        payload = write_array_result(
            array=table,
            out_ref=out_ref,
            tool="chorus_detect",
            fs=_meta_or_default(meta, "fs", fs_val),
            axis_time=None,
            units="chorus-interval-table",
            channels=[],
            extra_meta={
                "columns": [
                    "chorus_id",
                    "time_start_index",
                    "time_end_index",
                    "duration_frames",
                    "duration_s",
                    "freq_low_hz",
                    "freq_high_hz",
                    "mean_occupancy",
                    "mean_value",
                ],
                "band_hz": band_hz,
                "min_occupancy": min_occupancy_v,
                "min_duration_s": min_duration_s_v,
                "time_step_s": time_step_s,
            },
        )
        payload["count"] = int(table.shape[0])
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def biologic_periodicity(
    *,
    x_ref: str,
    out_ref: str,
    fs: float,
    events_ref: str | None = None,
    method: str = "autocorr",
    period_range_s: list[float] | None = None,
) -> dict[str, Any]:
    try:
        method_u = str(method).strip().lower()
        if method_u not in {"autocorr", "event_ipi"}:
            raise ToolError("E_PARAM_RANGE", "method must be autocorr|event_ipi", {"method": method})

        x, meta = load_array(x_ref, "x_ref")
        if np.iscomplexobj(x):
            raise ToolError("E_DTYPE_UNSUPPORTED", "biologic_periodicity input must be real-valued", {"dtype": str(x.dtype)})
        fs_val = _resolve_fs(fs, meta)
        axis_time_meta = meta.get("axis_time", -1)
        axis_time = -1 if axis_time_meta is None else _normalize_axis(axis_time_meta, x.ndim)
        x_time_last = np.moveaxis(np.asarray(x, dtype=np.float64), axis_time, -1)
        x_rows = x_time_last.reshape(-1, x_time_last.shape[-1])
        period_min_s, period_max_s = _resolve_period_range(period_range_s, fs=fs_val, n_samples=x_rows.shape[-1])

        rows: list[list[float]] = []
        if events_ref is not None and method_u == "event_ipi":
            event_table, event_columns, _event_meta = _load_table_ref(events_ref, "events_ref")
            time_col = _table_column(event_columns, "peak_time_s", "events_ref")
            channel_col = _table_column(event_columns, "channel_index", "events_ref")
            for channel_value in sorted(set(event_table[:, channel_col].astype(int).tolist())):
                times = np.sort(event_table[event_table[:, channel_col].astype(int) == channel_value, time_col].astype(np.float64))
                if times.size < 2:
                    continue
                ipis = np.diff(times)
                ipis = ipis[(ipis >= period_min_s) & (ipis <= period_max_s)]
                if ipis.size == 0:
                    continue
                bins = min(max(8, int(np.ceil(np.sqrt(ipis.size)))), 64)
                hist, edges = np.histogram(ipis, bins=bins, range=(period_min_s, period_max_s))
                order = np.argsort(hist)[::-1]
                for rank, peak_idx in enumerate(order[:5].tolist()):
                    if hist[peak_idx] <= 0:
                        continue
                    period_s = float(0.5 * (edges[peak_idx] + edges[peak_idx + 1]))
                    rows.append(
                        [
                            float(channel_value),
                            float(rank),
                            period_s,
                            1.0 / period_s,
                            float(hist[peak_idx] / max(np.max(hist), 1)),
                            1.0,
                            float(hist[peak_idx]),
                        ]
                    )
        else:
            min_lag = max(1, int(np.floor(period_min_s * fs_val)))
            max_lag = min(x_rows.shape[-1] - 1, int(np.ceil(period_max_s * fs_val)))
            for channel_index, row in enumerate(x_rows):
                envelope = np.abs(spsig.hilbert(row, axis=-1))
                envelope = envelope - np.mean(envelope)
                ac = spsig.correlate(envelope, envelope, mode="full", method="fft")[row.shape[-1] - 1 :]
                ac = ac / max(float(ac[0]), np.finfo(np.float64).tiny)
                candidate = ac[min_lag : max_lag + 1]
                if candidate.size == 0:
                    continue
                peak_idx, _ = spsig.find_peaks(candidate)
                if peak_idx.size == 0:
                    peak_idx = np.asarray([int(np.argmax(candidate))], dtype=np.int64)
                strengths = candidate[peak_idx]
                order = np.argsort(strengths)[::-1][:5]
                for rank, idx in enumerate(order.tolist()):
                    lag = int(peak_idx[idx] + min_lag)
                    period_s = lag / fs_val
                    rows.append(
                        [
                            float(channel_index),
                            float(rank),
                            float(period_s),
                            1.0 / period_s,
                            float(strengths[idx]),
                            0.0,
                            float(lag),
                        ]
                    )

        table = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, 7), dtype=np.float64)
        payload = write_array_result(
            array=table,
            out_ref=out_ref,
            tool="biologic_periodicity",
            fs=fs_val,
            axis_time=None,
            units="periodicity-table",
            channels=[],
            extra_meta={
                "columns": [
                    "channel_index",
                    "rank",
                    "period_s",
                    "rate_hz",
                    "strength",
                    "source_code",
                    "support",
                ],
                "source_code_meaning": {"0": "autocorr", "1": "event_ipi"},
                "events_ref": events_ref,
                "method": method_u,
                "period_range_s": [period_min_s, period_max_s],
            },
        )
        payload["count"] = int(table.shape[0])
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def bioacoustic_class_summary(
    *,
    x_ref: str,
    out_ref: str,
    fs: float,
    S_ref: str | None = None,
    events_ref: str | None = None,
    contours_ref: str | None = None,
    trains_ref: str | None = None,
    sweeps_ref: str | None = None,
    chorus_ref: str | None = None,
    periodicity_ref: str | None = None,
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        if np.iscomplexobj(x):
            raise ToolError("E_DTYPE_UNSUPPORTED", "bioacoustic_class_summary input must be real-valued", {"dtype": str(x.dtype)})
        fs_val = _resolve_fs(fs, meta)
        axis_time_meta = meta.get("axis_time", -1)
        axis_time = -1 if axis_time_meta is None else _normalize_axis(axis_time_meta, x.ndim)
        x_time_last = np.moveaxis(np.asarray(x, dtype=np.float64), axis_time, -1)
        rms_value = float(np.sqrt(np.mean(np.square(x_time_last))))
        peak_value = float(np.max(np.abs(x_time_last)))
        crest_factor = peak_value / max(rms_value, np.finfo(np.float64).tiny)
        duration_s = x_time_last.shape[-1] / fs_val

        event_count = 0
        events_per_s = 0.0
        if events_ref is not None:
            event_table, _event_cols, _event_meta = _load_table_ref(events_ref, "events_ref")
            event_count = int(event_table.shape[0])
            events_per_s = event_count / max(duration_s, np.finfo(np.float64).tiny)

        contour_count = 0
        mean_contour_bandwidth = 0.0
        if contours_ref is not None:
            contour_table, contour_cols, _ = _load_table_ref(contours_ref, "contours_ref")
            contour_count = int(contour_table.shape[0])
            if contour_count > 0 and "bandwidth_hz" in contour_cols:
                mean_contour_bandwidth = float(np.mean(contour_table[:, contour_cols.index("bandwidth_hz")]))

        sweep_count = 0
        mean_sweep_rate = 0.0
        if sweeps_ref is not None:
            sweep_table, sweep_cols, _ = _load_table_ref(sweeps_ref, "sweeps_ref")
            sweep_count = int(sweep_table.shape[0])
            if sweep_count > 0 and "rate_hz_per_s" in sweep_cols:
                mean_sweep_rate = float(np.mean(np.abs(sweep_table[:, sweep_cols.index("rate_hz_per_s")])))

        train_count = 0
        mean_train_regularity = 0.0
        if trains_ref is not None:
            train_table, train_cols, _ = _load_table_ref(trains_ref, "trains_ref")
            train_count = int(train_table.shape[0])
            if train_count > 0 and "regularity_score" in train_cols:
                mean_train_regularity = float(np.mean(train_table[:, train_cols.index("regularity_score")]))

        chorus_count = 0
        mean_chorus_occupancy = 0.0
        if chorus_ref is not None:
            chorus_table, chorus_cols, _ = _load_table_ref(chorus_ref, "chorus_ref")
            chorus_count = int(chorus_table.shape[0])
            if chorus_count > 0 and "mean_occupancy" in chorus_cols:
                mean_chorus_occupancy = float(np.mean(chorus_table[:, chorus_cols.index("mean_occupancy")]))

        top_period_rate_hz = 0.0
        periodicity_strength = 0.0
        if periodicity_ref is not None:
            periodicity_table, periodicity_cols, _ = _load_table_ref(periodicity_ref, "periodicity_ref")
            if periodicity_table.shape[0] > 0:
                strength_idx = _table_column(periodicity_cols, "strength", "periodicity_ref")
                rate_idx = _table_column(periodicity_cols, "rate_hz", "periodicity_ref")
                best_idx = int(np.argmax(periodicity_table[:, strength_idx]))
                top_period_rate_hz = float(periodicity_table[best_idx, rate_idx])
                periodicity_strength = float(periodicity_table[best_idx, strength_idx])

        machinery_like_score = 0.0
        persistent_bin_count = 0
        if S_ref is not None:
            S, s_meta = load_array(S_ref, "S_ref")
            S_ft = _spectral_plane_2d(S, axis_freq=-2, axis_time=-1)
            plane = np.abs(np.asarray(S_ft, dtype=np.complex128)) if np.iscomplexobj(S_ft) else np.asarray(S_ft, dtype=np.float64)
            if plane.shape[1] > 0:
                frame_max = np.maximum(np.max(plane, axis=0, keepdims=True), np.finfo(np.float64).tiny)
                if np.min(plane) >= 0.0:
                    rel = 20.0 * np.log10(np.maximum(plane, np.finfo(np.float64).tiny) / frame_max)
                else:
                    rel = plane - frame_max
                persistence = np.mean(rel >= -12.0, axis=1)
                persistent_bins = persistence >= 0.6
                persistent_bin_count = int(np.sum(persistent_bins))
                occupancy_mean = float(np.mean(np.mean(rel >= -12.0, axis=0)))
                machinery_like_score = min(1.0, persistent_bin_count / 5.0) * max(0.0, 1.0 - min(1.0, occupancy_mean))

        impulsive_biologic_score = min(1.0, max(0.0, (crest_factor - 3.0) / 8.0) + min(0.35, 0.08 * np.log1p(event_count)) + min(0.25, 0.15 * train_count))
        tonal_fm_biologic_score = min(1.0, min(0.6, 0.12 * contour_count + 0.18 * sweep_count) + min(0.2, mean_contour_bandwidth / 2000.0) + min(0.2, mean_sweep_rate / 5000.0))
        chorusing_biologic_score = min(1.0, (0.4 * min(chorus_count, 2)) + (0.6 * mean_chorus_occupancy))
        if train_count > 0:
            impulsive_biologic_score = min(1.0, impulsive_biologic_score + (0.15 * mean_train_regularity))
        if periodicity_strength > 0.0 and 0.5 <= top_period_rate_hz <= 50.0:
            impulsive_biologic_score = min(1.0, impulsive_biologic_score + (0.1 * min(periodicity_strength, 1.0)))

        scores = {
            "impulsive_biologic": float(impulsive_biologic_score),
            "tonal_fm_biologic": float(tonal_fm_biologic_score),
            "chorusing_biologic": float(chorusing_biologic_score),
            "machinery_like_tonal": float(machinery_like_score),
        }
        top_score = max(scores.values()) if scores else 0.0
        scores["broadband_ambiguous"] = float(max(0.2, 1.0 - top_score))
        best_class = max(scores, key=scores.get)

        rationale: list[str] = []
        if event_count > 0:
            rationale.append(f"Detected {event_count} click/pulse events ({events_per_s:.2f} events/s).")
        if train_count > 0:
            rationale.append(f"Detected {train_count} pulse-train candidates with mean regularity {mean_train_regularity:.2f}.")
        if contour_count > 0:
            rationale.append(f"Detected {contour_count} whistle-like contours with mean bandwidth {mean_contour_bandwidth:.1f} Hz.")
        if sweep_count > 0:
            rationale.append(f"Detected {sweep_count} FM sweep candidates with mean |rate| {mean_sweep_rate:.1f} Hz/s.")
        if chorus_count > 0:
            rationale.append(f"Detected {chorus_count} chorus intervals with mean occupancy {mean_chorus_occupancy:.2f}.")
        if periodicity_ref is not None and periodicity_strength > 0.0:
            rationale.append(f"Top periodicity candidate: {top_period_rate_hz:.2f} Hz (strength {periodicity_strength:.2f}).")
        if S_ref is not None:
            rationale.append(f"Persistent narrowband bin count estimate: {persistent_bin_count}.")
        if not rationale:
            rationale.append("No biologic-specific artifacts were provided; summary relies only on waveform crest factor and optional spectrogram persistence.")

        lines = [
            "# Bioacoustic Class Summary",
            "",
            "## Recording Metrics",
            f"- Duration (s): {duration_s:.3f}",
            f"- RMS: {rms_value:.6g}",
            f"- Peak: {peak_value:.6g}",
            f"- Crest factor: {crest_factor:.3f}",
            "",
            "## Heuristic Class Scores",
        ]
        for label, score in sorted(scores.items(), key=lambda item: (-item[1], item[0])):
            lines.append(f"- {label}: {score:.3f}")
        lines.extend(
            [
                "",
                "## Most Consistent Broad Class",
                f"- {best_class}",
                "",
                "## Rationale",
            ]
        )
        for item in rationale:
            lines.append(f"- {item}")
        lines.extend(
            [
                "",
                "## Caveat",
                "- This is a coarse heuristic summary intended to compare broad biologic-style structure against machinery-like tonals; it is not a species classifier.",
            ]
        )

        payload = write_text_result(
            text="\n".join(lines) + "\n",
            out_ref=out_ref,
            tool="bioacoustic_class_summary",
            extra_meta={
                "class_scores": scores,
                "best_class": best_class,
                "events_ref": events_ref,
                "contours_ref": contours_ref,
                "trains_ref": trains_ref,
                "sweeps_ref": sweeps_ref,
                "chorus_ref": chorus_ref,
                "periodicity_ref": periodicity_ref,
            },
        )
        payload["class_scores"] = scores
        payload["best_class"] = best_class
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def gcc_phat(
    *,
    x_ref: str,
    y_ref: str,
    out_ref: str,
    fs: float,
    max_tau: float | None = None,
    interp: int = 1,
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        y, _ = load_array(y_ref, "y_ref")
        if np.iscomplexobj(x) or np.iscomplexobj(y):
            raise ToolError("E_DTYPE_UNSUPPORTED", "gcc_phat inputs must be real-valued", {"x_dtype": str(x.dtype), "y_dtype": str(y.dtype)})
        if x.ndim != y.ndim or x.shape[:-1] != y.shape[:-1]:
            raise ToolError("E_SHAPE_MISMATCH", "x_ref and y_ref must match on non-time axes", {"x_shape": list(x.shape), "y_shape": list(y.shape)})

        fs_val = _resolve_fs(fs, {})
        interp_i = _validate_positive_int("interp", interp, 1)
        if max_tau is not None:
            max_tau_v = _validate_nonnegative_float("max_tau", max_tau)
        else:
            max_tau_v = None

        n_x = x.shape[-1]
        n_y = y.shape[-1]
        n = n_x + n_y
        n_fft = 1 << int(np.ceil(np.log2(max(n, 2))))

        X = np.fft.rfft(np.asarray(x, dtype=np.float64), n=n_fft, axis=-1)
        Y = np.fft.rfft(np.asarray(y, dtype=np.float64), n=n_fft, axis=-1)
        cross_power = X * np.conj(Y)
        cross_power /= np.maximum(np.abs(cross_power), np.finfo(np.float64).tiny)

        cc = np.fft.irfft(cross_power, n=interp_i * n_fft, axis=-1)
        max_shift = int(interp_i * n_fft // 2)
        if max_tau_v is not None:
            max_shift = min(max_shift, int(np.floor(interp_i * fs_val * max_tau_v)))

        cc = np.concatenate((cc[..., -max_shift:], cc[..., : max_shift + 1]), axis=-1)
        peak_index = np.argmax(np.abs(cc), axis=-1)
        shift = peak_index.astype(np.int64) - max_shift
        tau_seconds = shift.astype(np.float64) / (interp_i * fs_val)

        payload = write_array_result(
            array=np.asarray(cc, dtype=np.float64),
            out_ref=out_ref,
            tool="gcc_phat",
            fs=fs_val,
            axis_time=-1,
            units="correlation",
            channels=meta.get("channels", "mono"),
        )
        if np.ndim(tau_seconds) == 0:
            payload["tau_seconds"] = float(tau_seconds)
            payload["peak_index"] = int(peak_index)
        else:
            payload["tau_seconds"] = np.asarray(tau_seconds, dtype=np.float64).tolist()
            payload["peak_index"] = np.asarray(peak_index, dtype=np.int64).tolist()
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def tdoa_from_gcc(*, gcc_ref: str, out_ref: str, fs: float) -> dict[str, Any]:
    try:
        gcc, meta = load_array(gcc_ref, "gcc_ref")
        fs_val = _resolve_fs(fs, meta)
        axis_time_meta = meta.get("axis_time", -1)
        axis_n = -1 if axis_time_meta is None else _normalize_axis(axis_time_meta, gcc.ndim)
        abs_gcc = np.abs(np.asarray(gcc, dtype=np.float64))
        peak_index = np.argmax(abs_gcc, axis=axis_n)
        zero_index = gcc.shape[axis_n] // 2
        shift_samples = peak_index.astype(np.int64) - zero_index
        tau_seconds = shift_samples.astype(np.float64) / fs_val

        payload = write_array_result(
            array=np.asarray(tau_seconds, dtype=np.float64),
            out_ref=out_ref,
            tool="tdoa_from_gcc",
            fs=fs_val,
            axis_time=None,
            units="seconds",
            channels=[],
            extra_meta={"source_ref": gcc_ref, "zero_index": int(zero_index)},
        )
        if np.ndim(tau_seconds) == 0:
            payload["peak_index"] = int(peak_index)
            payload["shift_samples"] = int(shift_samples)
            payload["tau_seconds"] = float(tau_seconds)
        else:
            payload["peak_index"] = np.asarray(peak_index, dtype=np.int64).tolist()
            payload["shift_samples"] = np.asarray(shift_samples, dtype=np.int64).tolist()
            payload["tau_seconds"] = np.asarray(tau_seconds, dtype=np.float64).tolist()
        return payload
    except Exception as exc:
        return safe_error_payload(exc)


def covariance_matrix(*, x_ref: str, out_ref: str, axis_time: int = -1, normalize: bool = False) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        axis_n = _normalize_axis(axis_time, x.ndim)
        x_time_last = np.moveaxis(np.asarray(x), axis_n, -1)
        x_rows = x_time_last.reshape(-1, x_time_last.shape[-1])
        if x_rows.shape[-1] < 1:
            raise ToolError("E_SHAPE_MISMATCH", "time axis must have at least one sample", {"shape": list(x.shape)})

        cov = (x_rows @ np.conjugate(x_rows.T)) / float(x_rows.shape[-1])
        if normalize:
            diag = np.maximum(np.real(np.diag(cov)), np.finfo(np.float64).tiny)
            scale = np.sqrt(diag[:, None] * diag[None, :])
            cov = cov / scale

        channels_meta = meta.get("channels")
        if isinstance(channels_meta, list) and len(channels_meta) == x_rows.shape[0]:
            channel_labels = [str(label) for label in channels_meta]
        else:
            channel_labels = [f"ch{i}" for i in range(x_rows.shape[0])]

        return write_array_result(
            array=np.asarray(cov),
            out_ref=out_ref,
            tool="covariance_matrix",
            fs=meta.get("fs"),
            axis_time=None,
            units="normalized-covariance" if normalize else "covariance",
            channels=channel_labels,
            extra_meta={
                "normalize": bool(normalize),
                "source_shape": list(x.shape),
                "channel_count": int(x_rows.shape[0]),
                "time_axis": int(axis_n),
            },
        )
    except Exception as exc:
        return safe_error_payload(exc)


def cross_spectral_matrix(
    *,
    X_ref: str,
    out_ref: str,
    axis_freq: int = -2,
    axis_time: int = -1,
    average: bool = True,
) -> dict[str, Any]:
    try:
        X, meta = load_array(X_ref, "X_ref")
        if not np.iscomplexobj(X):
            raise ToolError("E_DTYPE_UNSUPPORTED", "cross_spectral_matrix input must be complex-valued", {"dtype": str(X.dtype)})
        if X.ndim < 2:
            raise ToolError("E_SHAPE_MISMATCH", "X_ref must have frequency and time dimensions", {"shape": list(X.shape)})

        axis_freq_n = _normalize_axis(axis_freq, X.ndim)
        axis_time_n = _normalize_axis(axis_time, X.ndim)
        if axis_freq_n == axis_time_n:
            raise ToolError("E_AXIS_INVALID", "axis_freq and axis_time must be different", {"axis_freq": axis_freq, "axis_time": axis_time})

        other_axes = [idx for idx in range(X.ndim) if idx not in {axis_freq_n, axis_time_n}]
        order = other_axes + [axis_freq_n, axis_time_n]
        X_work = np.moveaxis(X, order, list(range(len(order))))
        n_channels = int(np.prod([X.shape[idx] for idx in other_axes], dtype=np.int64)) if other_axes else 1
        X_cft = np.asarray(X_work, dtype=np.complex128).reshape(n_channels, X.shape[axis_freq_n], X.shape[axis_time_n])

        if average:
            csm = np.einsum("cft,dft->fcd", X_cft, np.conjugate(X_cft), optimize=True) / max(X_cft.shape[-1], 1)
            axis_time_out = None
        else:
            csm = np.einsum("cft,dft->ftcd", X_cft, np.conjugate(X_cft), optimize=True)
            axis_time_out = 1

        channels_meta = meta.get("channels")
        if isinstance(channels_meta, list) and len(channels_meta) == n_channels:
            channel_labels = [str(label) for label in channels_meta]
        else:
            channel_labels = [f"ch{i}" for i in range(n_channels)]

        return write_array_result(
            array=np.asarray(csm, dtype=np.complex128),
            out_ref=out_ref,
            tool="cross_spectral_matrix",
            fs=meta.get("fs"),
            axis_time=axis_time_out,
            units="cross-spectrum",
            channels=channel_labels,
            extra_meta={
                "average": bool(average),
                "channel_count": n_channels,
                "axis_freq": 0 if average else 0,
                "source_shape": list(X.shape),
            },
        )
    except Exception as exc:
        return safe_error_payload(exc)


def steering_vector(
    *,
    out_ref: str,
    geometry_ref: str,
    fs: float,
    azimuth_deg: float,
    elevation_deg: float | None = None,
    sound_speed: float = 1500.0,
) -> dict[str, Any]:
    try:
        geometry, meta = load_array(geometry_ref, "geometry_ref")
        fs_val = _resolve_fs(fs, {})
        sound_speed_v = float(sound_speed)
        if sound_speed_v <= 0.0:
            raise ToolError("E_PARAM_RANGE", "sound_speed must be > 0", {"sound_speed": sound_speed})

        geom = np.asarray(geometry, dtype=np.float64)
        if geom.ndim == 1:
            geom = geom.reshape(-1, 1)
        if geom.ndim != 2:
            raise ToolError("E_SHAPE_MISMATCH", "geometry_ref must be 1D or 2D", {"shape": list(geom.shape)})
        if geom.shape[1] == 1:
            geom3 = np.column_stack((geom[:, 0], np.zeros(geom.shape[0]), np.zeros(geom.shape[0])))
        elif geom.shape[1] == 2:
            geom3 = np.column_stack((geom, np.zeros(geom.shape[0])))
        elif geom.shape[1] == 3:
            geom3 = geom
        else:
            raise ToolError("E_SHAPE_MISMATCH", "geometry_ref must have 1, 2, or 3 columns", {"shape": list(geom.shape)})

        az = math.radians(float(azimuth_deg))
        el = 0.0 if elevation_deg is None else math.radians(float(elevation_deg))
        unit = np.asarray(
            [
                math.cos(el) * math.cos(az),
                math.cos(el) * math.sin(az),
                math.sin(el),
            ],
            dtype=np.float64,
        )
        delay_s = -(geom3 @ unit) / sound_speed_v
        delay_s = delay_s - delay_s[0]
        delay_samples = delay_s * fs_val

        return write_array_result(
            array=np.asarray(delay_samples, dtype=np.float64),
            out_ref=out_ref,
            tool="steering_vector",
            fs=fs_val,
            axis_time=None,
            units="samples",
            channels=meta.get("channels", [f"ch{i}" for i in range(delay_samples.shape[0])]),
            extra_meta={
                "azimuth_deg": float(azimuth_deg),
                "elevation_deg": None if elevation_deg is None else float(elevation_deg),
                "sound_speed": sound_speed_v,
                "delay_seconds": delay_s.tolist(),
                "geometry_shape": list(geometry.shape),
            },
        )
    except Exception as exc:
        return safe_error_payload(exc)


def wav_sample_rate(*, in_ref: str) -> dict[str, Any]:
    try:
        in_path = ref_to_path(in_ref, "in_ref")
        _validate_audio_input(in_path, ".wav", "in_ref")

        info = sf.info(in_path)
        samplerate = float(info.samplerate)
        frames = int(info.frames)
        channels = int(info.channels)
        duration_s = 0.0 if samplerate <= 0 else frames / samplerate

        return {
            "ok": True,
            "in_ref": in_ref,
            "sample_rate_hz": samplerate,
            "channels": channels,
            "frames": frames,
            "duration_s": duration_s,
            "warnings": [],
        }
    except Exception as exc:
        return safe_error_payload(exc)


def read_wav(*, in_ref: str, out_ref: str, mono: bool = False, dtype: str = "float32") -> dict[str, Any]:
    try:
        in_path = ref_to_path(in_ref, "in_ref")
        _validate_audio_input(in_path, ".wav", "in_ref")

        signal, fs = sf.read(in_path, dtype=dtype, always_2d=False)
        x = _to_time_last(np.asarray(signal), mono=mono)
        return write_array_result(
            array=x,
            out_ref=out_ref,
            tool="read_wav",
            fs=float(fs),
            axis_time=-1,
            units="normalized",
            channels=_channels_meta(x),
        )
    except Exception as exc:
        return safe_error_payload(exc)


def write_wav(
    *,
    x_ref: str,
    out_ref: str,
    fs: float | None = None,
    axis_time: int = -1,
    subtype: str = "PCM_16",
) -> dict[str, Any]:
    try:
        x, meta = load_array(x_ref, "x_ref")
        if np.iscomplexobj(x):
            raise ToolError("E_DTYPE_UNSUPPORTED", "WAV writing does not support complex arrays", {"dtype": str(x.dtype)})

        fs_val = _resolve_fs(fs, meta)
        y = _to_soundfile_layout(np.asarray(x), axis_time=axis_time)
        out_path = ref_to_path(out_ref, "out_ref")
        if out_path.suffix.lower() != ".wav":
            raise ToolError("E_REF_INVALID", "out_ref must end with .wav", {"path": str(out_path)})
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_path, y, samplerate=int(round(fs_val)), format="WAV", subtype=subtype)

        return write_file_result(
            out_ref=out_ref,
            tool="write_wav",
            fs=fs_val,
            shape=list(np.asarray(y).shape),
            dtype=str(np.asarray(y).dtype),
            axis_time=0,
            units=meta.get("units", "normalized"),
            channels="mono" if np.asarray(y).ndim == 1 else [f"ch{i}" for i in range(np.asarray(y).shape[1])],
            extra_meta={"format": "wav", "subtype": subtype},
        )
    except Exception as exc:
        return safe_error_payload(exc)


def read_mp3(*, in_ref: str, out_ref: str, mono: bool = False, dtype: str = "float32") -> dict[str, Any]:
    try:
        in_path = ref_to_path(in_ref, "in_ref")
        _validate_audio_input(in_path, ".mp3", "in_ref")

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp_wav:
            ffmpeg_args = ["-y", "-i", str(in_path), "-vn", "-f", "wav"]
            if mono:
                ffmpeg_args.extend(["-ac", "1"])
            ffmpeg_args.append(tmp_wav.name)
            _run_ffmpeg(ffmpeg_args)

            signal, fs = sf.read(tmp_wav.name, dtype=dtype, always_2d=False)

        x = _to_time_last(np.asarray(signal), mono=mono)
        return write_array_result(
            array=x,
            out_ref=out_ref,
            tool="read_mp3",
            fs=float(fs),
            axis_time=-1,
            units="normalized",
            channels=_channels_meta(x),
        )
    except Exception as exc:
        return safe_error_payload(exc)


def write_mp3(
    *,
    x_ref: str,
    out_ref: str,
    fs: float | None = None,
    axis_time: int = -1,
    bitrate_kbps: int = 192,
) -> dict[str, Any]:
    try:
        if bitrate_kbps < 32:
            raise ToolError("E_PARAM_RANGE", "bitrate_kbps must be >= 32", {"bitrate_kbps": bitrate_kbps})

        x, meta = load_array(x_ref, "x_ref")
        if np.iscomplexobj(x):
            raise ToolError("E_DTYPE_UNSUPPORTED", "MP3 writing does not support complex arrays", {"dtype": str(x.dtype)})

        fs_val = _resolve_fs(fs, meta)
        y = _to_soundfile_layout(np.asarray(x), axis_time=axis_time).astype(np.float32, copy=False)

        out_path = ref_to_path(out_ref, "out_ref")
        if out_path.suffix.lower() != ".mp3":
            raise ToolError("E_REF_INVALID", "out_ref must end with .mp3", {"path": str(out_path)})
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp_wav:
            sf.write(tmp_wav.name, y, samplerate=int(round(fs_val)), format="WAV", subtype="PCM_16")
            ffmpeg_args = [
                "-y",
                "-i",
                tmp_wav.name,
                "-vn",
                "-codec:a",
                "libmp3lame",
                "-b:a",
                f"{int(bitrate_kbps)}k",
                str(out_path),
            ]
            _run_ffmpeg(ffmpeg_args)

        return write_file_result(
            out_ref=out_ref,
            tool="write_mp3",
            fs=fs_val,
            shape=list(np.asarray(y).shape),
            dtype=str(np.asarray(y).dtype),
            axis_time=0,
            units=meta.get("units", "normalized"),
            channels="mono" if np.asarray(y).ndim == 1 else [f"ch{i}" for i in range(np.asarray(y).shape[1])],
            extra_meta={"format": "mp3", "bitrate_kbps": int(bitrate_kbps)},
        )
    except Exception as exc:
        return safe_error_payload(exc)
