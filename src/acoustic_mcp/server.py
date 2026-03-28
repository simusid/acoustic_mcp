from __future__ import annotations

import os

from mcp.server.fastmcp import FastMCP

from .services import (
    db_amplitude,
    decimate,
    fftfreq,
    fir_apply,
    frame,
    iir_apply,
    irfft,
    list_files,
    overlap_add,
    peak,
    read_text,
    read_mp3,
    read_wav,
    resample_poly,
    rfft,
    rms,
    scalar_to_text,
    spectrogram,
    welch_psd,
    window_hann,
    write_text,
    write_mp3,
    write_wav,
)

mcp = FastMCP("acoustic-mcp")


@mcp.tool(name="fftfreq")
def tool_fftfreq(n: int, fs: float, out_ref: str | None = None) -> dict:
    """Compute FFT bin frequencies and optionally write them to out_ref."""
    return fftfreq(n=n, fs=fs, out_ref=out_ref)


@mcp.tool(name="rfft")
def tool_rfft(x_ref: str, out_ref: str, n: int | None = None, axis: int = -1, norm: str = "backward") -> dict:
    """Compute one-sided FFT of a real-valued signal."""
    return rfft(x_ref=x_ref, out_ref=out_ref, n=n, axis=axis, norm=norm)


@mcp.tool(name="irfft")
def tool_irfft(X_ref: str, out_ref: str, n: int | None = None, axis: int = -1, norm: str = "backward") -> dict:
    """Compute inverse one-sided FFT."""
    return irfft(X_ref=X_ref, out_ref=out_ref, n=n, axis=axis, norm=norm)


@mcp.tool(name="window_hann")
def tool_window_hann(n: int, out_ref: str, periodic: bool = False) -> dict:
    """Generate a Hann window vector."""
    return window_hann(n=n, out_ref=out_ref, periodic=periodic)


@mcp.tool(name="frame")
def tool_frame(
    x_ref: str,
    out_ref: str,
    frame_len: int,
    hop_len: int,
    axis: int = -1,
    pad: bool = False,
    pad_mode: str = "constant",
) -> dict:
    """Slice a signal into overlapping frames."""
    return frame(x_ref=x_ref, out_ref=out_ref, frame_len=frame_len, hop_len=hop_len, axis=axis, pad=pad, pad_mode=pad_mode)


@mcp.tool(name="overlap_add")
def tool_overlap_add(
    frames_ref: str,
    out_ref: str,
    hop_len: int,
    axis_frame: int = -2,
    axis_sample: int = -1,
    length: int | None = None,
) -> dict:
    """Reconstruct a signal from overlapping frames."""
    return overlap_add(
        frames_ref=frames_ref,
        out_ref=out_ref,
        hop_len=hop_len,
        axis_frame=axis_frame,
        axis_sample=axis_sample,
        length=length,
    )


@mcp.tool(name="spectrogram")
def tool_spectrogram(
    x_ref: str,
    out_ref: str,
    fs: float,
    frame_len: int,
    hop_len: int,
    n_fft: int | None = None,
    window: str = "hann",
    power: float = 2.0,
) -> dict:
    """Compute magnitude/power spectrogram."""
    return spectrogram(
        x_ref=x_ref,
        out_ref=out_ref,
        fs=fs,
        frame_len=frame_len,
        hop_len=hop_len,
        n_fft=n_fft,
        window=window,
        power=power,
    )


@mcp.tool(name="welch_psd")
def tool_welch_psd(
    x_ref: str,
    out_ref: str,
    fs: float,
    nperseg: int,
    noverlap: int | None = None,
    window: str = "hann",
    scaling: str = "density",
) -> dict:
    """Estimate PSD via Welch method."""
    return welch_psd(
        x_ref=x_ref,
        out_ref=out_ref,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        window=window,
        scaling=scaling,
    )


@mcp.tool(name="fir_apply")
def tool_fir_apply(x_ref: str, h_ref: str, out_ref: str, mode: str = "same") -> dict:
    """Apply FIR filter coefficients by convolution."""
    return fir_apply(x_ref=x_ref, h_ref=h_ref, out_ref=out_ref, mode=mode)


@mcp.tool(name="iir_apply")
def tool_iir_apply(
    x_ref: str,
    b_ref: str,
    a_ref: str,
    out_ref: str,
    axis: int = -1,
    zi_ref: str | None = None,
) -> dict:
    """Apply IIR filter coefficients."""
    return iir_apply(x_ref=x_ref, b_ref=b_ref, a_ref=a_ref, out_ref=out_ref, axis=axis, zi_ref=zi_ref)


@mcp.tool(name="resample_poly")
def tool_resample_poly(
    x_ref: str,
    out_ref: str,
    up: int,
    down: int,
    axis: int = -1,
    window: tuple[str, float] | str = ("kaiser", 5.0),
) -> dict:
    """Resample using polyphase filtering."""
    return resample_poly(x_ref=x_ref, out_ref=out_ref, up=up, down=down, axis=axis, window=window)


@mcp.tool(name="decimate")
def tool_decimate(
    x_ref: str,
    out_ref: str,
    factor: int,
    axis: int = -1,
    ftype: str = "iir",
    zero_phase: bool = True,
) -> dict:
    """Downsample after anti-alias filtering."""
    return decimate(x_ref=x_ref, out_ref=out_ref, factor=factor, axis=axis, ftype=ftype, zero_phase=zero_phase)


@mcp.tool(name="rms")
def tool_rms(x_ref: str, out_ref: str, axis: int = -1, keepdims: bool = False) -> dict:
    """Compute RMS along a target axis."""
    return rms(x_ref=x_ref, out_ref=out_ref, axis=axis, keepdims=keepdims)


@mcp.tool(name="peak")
def tool_peak(x_ref: str, out_ref: str, axis: int = -1, keepdims: bool = False) -> dict:
    """Compute absolute peak along a target axis."""
    return peak(x_ref=x_ref, out_ref=out_ref, axis=axis, keepdims=keepdims)


@mcp.tool(name="db_amplitude")
def tool_db_amplitude(x_ref: str, out_ref: str, ref: float = 1.0, amin: float = 1e-12) -> dict:
    """Convert amplitude values to dB scale."""
    return db_amplitude(x_ref=x_ref, out_ref=out_ref, ref=ref, amin=amin)


@mcp.tool(name="read_wav")
def tool_read_wav(in_ref: str, out_ref: str, mono: bool = False, dtype: str = "float32") -> dict:
    """Read a WAV file into an array reference."""
    return read_wav(in_ref=in_ref, out_ref=out_ref, mono=mono, dtype=dtype)


@mcp.tool(name="write_wav")
def tool_write_wav(
    x_ref: str,
    out_ref: str,
    fs: float | None = None,
    axis_time: int = -1,
    subtype: str = "PCM_16",
) -> dict:
    """Write an array reference to a WAV file."""
    return write_wav(x_ref=x_ref, out_ref=out_ref, fs=fs, axis_time=axis_time, subtype=subtype)


@mcp.tool(name="read_mp3")
def tool_read_mp3(in_ref: str, out_ref: str, mono: bool = False, dtype: str = "float32") -> dict:
    """Read an MP3 file into an array reference."""
    return read_mp3(in_ref=in_ref, out_ref=out_ref, mono=mono, dtype=dtype)


@mcp.tool(name="write_mp3")
def tool_write_mp3(
    x_ref: str,
    out_ref: str,
    fs: float | None = None,
    axis_time: int = -1,
    bitrate_kbps: int = 192,
) -> dict:
    """Write an array reference to an MP3 file."""
    return write_mp3(x_ref=x_ref, out_ref=out_ref, fs=fs, axis_time=axis_time, bitrate_kbps=bitrate_kbps)


@mcp.tool(name="list_files")
def tool_list_files(directory_path: str, recursive: bool = False) -> dict:
    """List files contained in a directory path."""
    return list_files(directory_path=directory_path, recursive=recursive)


@mcp.tool(name="write_text")
def tool_write_text(text: str, out_ref: str) -> dict:
    """Write UTF-8 text to a .txt or .md file reference."""
    return write_text(text=text, out_ref=out_ref)


@mcp.tool(name="read_text")
def tool_read_text(in_ref: str, max_chars: int = 8192) -> dict:
    """Read UTF-8 text from a text file reference."""
    return read_text(in_ref=in_ref, max_chars=max_chars)


@mcp.tool(name="scalar_to_text")
def tool_scalar_to_text(
    x_ref: str,
    out_ref: str,
    label: str | None = None,
    units: str | None = None,
    precision: int = 3,
) -> dict:
    """Render a scalar array value as text and write it to out_ref."""
    return scalar_to_text(x_ref=x_ref, out_ref=out_ref, label=label, units=units, precision=precision)


if __name__ == "__main__":
    transport = os.getenv("MCP_TRANSPORT", "stdio").strip().lower()
    valid_transports = {"stdio", "sse", "streamable-http"}
    if transport not in valid_transports:
        raise ValueError(f"Invalid MCP_TRANSPORT={transport!r}. Expected one of {sorted(valid_transports)}")

    mcp.run(transport=transport)
