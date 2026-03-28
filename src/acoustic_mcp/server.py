from __future__ import annotations

import os

from mcp.server.fastmcp import FastMCP

from .services import db_amplitude, fftfreq, list_files, peak, read_mp3, read_wav, rms, window_hann, write_mp3, write_wav

mcp = FastMCP("acoustic-mcp")


@mcp.tool()
def tool_fftfreq(n: int, fs: float, out_ref: str | None = None) -> dict:
    """Compute FFT bin frequencies and optionally write them to out_ref."""
    return fftfreq(n=n, fs=fs, out_ref=out_ref)


@mcp.tool()
def tool_window_hann(n: int, out_ref: str, periodic: bool = False) -> dict:
    """Generate a Hann window vector."""
    return window_hann(n=n, out_ref=out_ref, periodic=periodic)


@mcp.tool()
def tool_rms(x_ref: str, out_ref: str, axis: int = -1, keepdims: bool = False) -> dict:
    """Compute RMS along a target axis."""
    return rms(x_ref=x_ref, out_ref=out_ref, axis=axis, keepdims=keepdims)


@mcp.tool()
def tool_peak(x_ref: str, out_ref: str, axis: int = -1, keepdims: bool = False) -> dict:
    """Compute absolute peak along a target axis."""
    return peak(x_ref=x_ref, out_ref=out_ref, axis=axis, keepdims=keepdims)


@mcp.tool()
def tool_db_amplitude(x_ref: str, out_ref: str, ref: float = 1.0, amin: float = 1e-12) -> dict:
    """Convert amplitude values to dB scale."""
    return db_amplitude(x_ref=x_ref, out_ref=out_ref, ref=ref, amin=amin)


@mcp.tool()
def tool_read_wav(in_ref: str, out_ref: str, mono: bool = False, dtype: str = "float32") -> dict:
    """Read a WAV file into an array reference."""
    return read_wav(in_ref=in_ref, out_ref=out_ref, mono=mono, dtype=dtype)


@mcp.tool()
def tool_write_wav(
    x_ref: str,
    out_ref: str,
    fs: float | None = None,
    axis_time: int = -1,
    subtype: str = "PCM_16",
) -> dict:
    """Write an array reference to a WAV file."""
    return write_wav(x_ref=x_ref, out_ref=out_ref, fs=fs, axis_time=axis_time, subtype=subtype)


@mcp.tool()
def tool_read_mp3(in_ref: str, out_ref: str, mono: bool = False, dtype: str = "float32") -> dict:
    """Read an MP3 file into an array reference."""
    return read_mp3(in_ref=in_ref, out_ref=out_ref, mono=mono, dtype=dtype)


@mcp.tool()
def tool_write_mp3(
    x_ref: str,
    out_ref: str,
    fs: float | None = None,
    axis_time: int = -1,
    bitrate_kbps: int = 192,
) -> dict:
    """Write an array reference to an MP3 file."""
    return write_mp3(x_ref=x_ref, out_ref=out_ref, fs=fs, axis_time=axis_time, bitrate_kbps=bitrate_kbps)


@mcp.tool()
def tool_list_files(directory_path: str, recursive: bool = False) -> dict:
    """List files contained in a directory path."""
    return list_files(directory_path=directory_path, recursive=recursive)


if __name__ == "__main__":
    transport = os.getenv("MCP_TRANSPORT", "stdio").strip().lower()
    valid_transports = {"stdio", "sse", "streamable-http"}
    if transport not in valid_transports:
        raise ValueError(f"Invalid MCP_TRANSPORT={transport!r}. Expected one of {sorted(valid_transports)}")

    mcp.run(transport=transport)
