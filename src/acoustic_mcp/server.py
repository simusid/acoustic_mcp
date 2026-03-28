from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from .services import db_amplitude, fftfreq, peak, rms, window_hann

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


if __name__ == "__main__":
    mcp.run()
