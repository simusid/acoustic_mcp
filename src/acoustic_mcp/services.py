from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import windows

from .errors import ToolError
from .refs import load_array, safe_error_payload, write_array_result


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


def fftfreq(*, n: int, fs: float, out_ref: str | None = None) -> dict[str, Any]:
    try:
        if n < 1:
            raise ToolError("E_PARAM_RANGE", "n must be >= 1", {"n": n})
        if fs <= 0:
            raise ToolError("E_PARAM_RANGE", "fs must be > 0", {"fs": fs})

        freqs = np.fft.fftfreq(n, d=1.0 / fs)
        if out_ref is None:
            return {"ok": True, "freq_hz": freqs.tolist(), "warnings": []}
        return write_array_result(
            array=freqs.astype(np.float64, copy=False),
            out_ref=out_ref,
            tool="fftfreq",
            fs=fs,
            axis_time=None,
            units="Hz",
            channels=[],
        )
    except Exception as exc:
        return safe_error_payload(exc)


def window_hann(*, n: int, out_ref: str, periodic: bool = False) -> dict[str, Any]:
    try:
        if n < 1:
            raise ToolError("E_PARAM_RANGE", "n must be >= 1", {"n": n})
        window = windows.hann(M=n, sym=not periodic).astype(np.float64, copy=False)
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
