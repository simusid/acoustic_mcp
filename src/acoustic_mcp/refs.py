from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import ParseResult, unquote, urlparse

import numpy as np

from .errors import ToolError

VERSION = "1.0.0-draft"
TEXT_OUTPUT_SUFFIXES = {".txt", ".md"}


def parse_file_uri(uri: str, field_name: str) -> ParseResult:
    if not isinstance(uri, str):
        raise ToolError("E_REF_INVALID", f"{field_name} must be a file:// URI", {"value": uri})
    parsed = urlparse(uri)
    if parsed.scheme != "file":
        raise ToolError("E_REF_INVALID", f"{field_name} must use file:// scheme", {"value": uri})
    if not parsed.path:
        raise ToolError("E_REF_INVALID", f"{field_name} must include an absolute path", {"value": uri})
    path = Path(unquote(parsed.path))
    if not path.is_absolute():
        raise ToolError("E_REF_INVALID", f"{field_name} must include an absolute path", {"value": uri})
    return parsed


def _path_from_parsed(parsed: ParseResult) -> Path:
    return Path(unquote(parsed.path))


def ref_to_path(uri: str, field_name: str, *, allow_fragment: bool = False) -> Path:
    parsed = parse_file_uri(uri, field_name)
    if parsed.fragment and not allow_fragment:
        raise ToolError("E_REF_INVALID", f"{field_name} does not support URI fragments", {"value": uri})
    return _path_from_parsed(parsed)


def _read_optional_meta(path: Path) -> dict[str, Any]:
    meta_path = Path(str(path) + ".meta.json")
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def load_array(array_ref: str, field_name: str) -> tuple[np.ndarray, dict[str, Any]]:
    parsed = parse_file_uri(array_ref, field_name)
    path = _path_from_parsed(parsed)
    if not path.exists():
        raise ToolError("E_REF_NOT_FOUND", f"{field_name} was not found", {"path": str(path)})

    suffix = path.suffix.lower()
    if suffix not in {".npy", ".npz"}:
        raise ToolError("E_REF_INVALID", "Only .npy and .npz are supported", {"path": str(path)})

    try:
        if suffix == ".npy":
            data = np.load(path, allow_pickle=False)
        else:
            with np.load(path, allow_pickle=False) as bundle:
                key = parsed.fragment
                if key:
                    if key not in bundle:
                        raise ToolError(
                            "E_REF_INVALID",
                            "Requested .npz key does not exist",
                            {"path": str(path), "key": key},
                        )
                    data = bundle[key]
                else:
                    keys = list(bundle.keys())
                    if len(keys) != 1:
                        raise ToolError(
                            "E_REF_INVALID",
                            "NPZ input without key must contain exactly one array",
                            {"path": str(path), "keys": keys},
                        )
                    data = bundle[keys[0]]
    except ToolError:
        raise
    except Exception as exc:  # pragma: no cover - fallback
        raise ToolError("E_REF_INVALID", "Failed to read input array", {"path": str(path)}) from exc

    if not np.issubdtype(data.dtype, np.number):
        raise ToolError("E_DTYPE_UNSUPPORTED", "Array must be numeric", {"dtype": str(data.dtype)})
    if not np.isfinite(data).all():
        raise ToolError("E_DTYPE_UNSUPPORTED", "Array contains NaN/Inf", {"path": str(path)})

    return np.asarray(data), _read_optional_meta(path)


def _write_output_array(path: Path, key: str | None, array: np.ndarray) -> None:
    suffix = path.suffix.lower()
    if suffix not in {".npy", ".npz"}:
        raise ToolError("E_REF_INVALID", "Only .npy and .npz are supported for output", {"path": str(path)})

    path.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".npy":
        if key:
            raise ToolError("E_REF_INVALID", "NPY output does not support a key fragment", {"path": str(path)})
        np.save(path, array)
    else:
        np.savez(path, **{(key or "arr_0"): array})


def write_array_result(
    *,
    array: np.ndarray,
    out_ref: str,
    tool: str,
    fs: float | int | None = None,
    axis_time: int | None = -1,
    units: str = "normalized",
    channels: list[str] | str | None = None,
    warnings: list[str] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    parsed = parse_file_uri(out_ref, "out_ref")
    path = _path_from_parsed(parsed)

    try:
        _write_output_array(path, parsed.fragment or None, array)
        meta_path = Path(str(path) + ".meta.json")
        meta = {
            "fs": fs,
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "axis_time": axis_time,
            "units": units,
            "channels": channels if channels is not None else "mono",
            "tool": tool,
            "version": VERSION,
        }
        if extra_meta:
            meta.update(extra_meta)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    except ToolError:
        raise
    except Exception as exc:  # pragma: no cover - fallback
        raise ToolError("E_REF_WRITE", "Failed to write output", {"path": str(path)}) from exc

    return {
        "ok": True,
        "out_ref": out_ref,
        "meta_ref": f"file://{meta_path}",
        "warnings": warnings or [],
    }


def write_file_result(
    *,
    out_ref: str,
    tool: str,
    fs: float | int | None = None,
    shape: list[int] | None = None,
    dtype: str | None = None,
    axis_time: int | None = -1,
    units: str = "normalized",
    channels: list[str] | str | None = None,
    warnings: list[str] | None = None,
    extra_meta: dict[str, Any] | None = None,
    require_exists: bool = True,
) -> dict[str, Any]:
    path = ref_to_path(out_ref, "out_ref", allow_fragment=False)
    if require_exists and not path.exists():
        raise ToolError("E_REF_WRITE", "Expected output file does not exist", {"path": str(path)})

    try:
        meta_path = Path(str(path) + ".meta.json")
        meta: dict[str, Any] = {
            "fs": fs,
            "shape": shape,
            "dtype": dtype,
            "axis_time": axis_time,
            "units": units,
            "channels": channels if channels is not None else "mono",
            "tool": tool,
            "version": VERSION,
        }
        if extra_meta:
            meta.update(extra_meta)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    except Exception as exc:  # pragma: no cover - fallback
        raise ToolError("E_REF_WRITE", "Failed to write metadata sidecar", {"path": str(path)}) from exc

    return {
        "ok": True,
        "out_ref": out_ref,
        "meta_ref": f"file://{meta_path}",
        "warnings": warnings or [],
    }


def read_text_ref(in_ref: str, field_name: str, *, max_chars: int | None = None) -> tuple[str, bool]:
    path = ref_to_path(in_ref, field_name, allow_fragment=False)
    if not path.exists():
        raise ToolError("E_REF_NOT_FOUND", f"{field_name} was not found", {"path": str(path)})
    if not path.is_file():
        raise ToolError("E_REF_INVALID", f"{field_name} must point to a file", {"path": str(path)})

    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ToolError("E_REF_INVALID", f"{field_name} must be UTF-8 text", {"path": str(path)}) from exc
    except Exception as exc:  # pragma: no cover - fallback
        raise ToolError("E_REF_INVALID", f"Failed reading {field_name}", {"path": str(path)}) from exc

    truncated = False
    if max_chars is not None and max_chars >= 0 and len(text) > max_chars:
        text = text[:max_chars]
        truncated = True
    return text, truncated


def write_text_result(
    *,
    text: str,
    out_ref: str,
    tool: str,
    warnings: list[str] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    path = ref_to_path(out_ref, "out_ref", allow_fragment=False)
    if path.suffix.lower() not in TEXT_OUTPUT_SUFFIXES:
        raise ToolError(
            "E_REF_INVALID",
            "out_ref must end with .txt or .md",
            {"path": str(path)},
        )

    text_value = str(text)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text_value, encoding="utf-8")
    except Exception as exc:  # pragma: no cover - fallback
        raise ToolError("E_REF_WRITE", "Failed to write text output", {"path": str(path)}) from exc

    mime = "text/markdown" if path.suffix.lower() == ".md" else "text/plain"
    return write_file_result(
        out_ref=out_ref,
        tool=tool,
        axis_time=None,
        units="text",
        channels=[],
        warnings=warnings,
        extra_meta={
            "format": "text",
            "encoding": "utf-8",
            "mime_type": mime,
            "chars": len(text_value),
            **(extra_meta or {}),
        },
    )


def safe_error_payload(exc: Exception) -> dict[str, Any]:
    if isinstance(exc, ToolError):
        return {"ok": False, "error": exc.to_payload()}
    return {"ok": False, "error": {"code": "E_INTERNAL", "message": str(exc)}}
