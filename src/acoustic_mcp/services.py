from __future__ import annotations

import shutil
import subprocess
import tempfile
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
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


def _uri_from_path(path: Path) -> str:
    return f"file://{path}"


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
        )
    except ValueError as exc:
        return safe_error_payload(ToolError("E_PARAM_RANGE", "Invalid spectrogram configuration", {"message": str(exc)}))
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
