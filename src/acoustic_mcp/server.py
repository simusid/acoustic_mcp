from __future__ import annotations

import argparse
import asyncio
import os
import sys

from mcp.server.fastmcp import FastMCP

from .services import (
    array_head,
    bioacoustic_class_summary,
    biologic_periodicity,
    bin_to_freq,
    bispectrum,
    cfar_detect,
    calibrate_spectrogram_axes,
    chorus_detect,
    clip,
    cepstrum,
    click_detect,
    coherence,
    correlate,
    covariance_matrix,
    crop_plot_region,
    cross_spectral_matrix,
    csd,
    db_amplitude,
    decimate,
    demon_demodulate,
    energy_detect,
    envelope,
    fft,
    fftfreq,
    fir_apply,
    fir_design,
    freq_to_bin,
    frame,
    gcc_phat,
    hilbert,
    iir_apply,
    iir_design,
    ifft,
    instantaneous_amplitude,
    instantaneous_frequency,
    instantaneous_phase,
    irfft,
    istft,
    list_files,
    line_detect,
    log_mel_spectrogram,
    lofar_spectrogram,
    fm_sweep_detect,
    mean,
    modulation_spectrum,
    noise_floor_estimate,
    order_track,
    overlap_add,
    partial_track,
    peak,
    peak_to_peak,
    percentile,
    read_text,
    read_mp3,
    read_wav,
    resample_poly,
    rfft,
    rfftfreq,
    ringdown_ping_detect,
    rms,
    sample_to_time,
    save_matplotlib_plot,
    save_spectrogram_image,
    scalar_to_text,
    sideband_detect,
    soi_detect,
    snr_estimate,
    spl,
    spectral_peak_pick,
    spectrogram,
    sos_apply,
    stft,
    transient_call_segment,
    time_to_sample,
    time_vector,
    tonal_track,
    topk_rows,
    pulse_train_detect,
    read_image,
    wav_sample_rate,
    welch_psd,
    steering_vector,
    summarize_spectrogram_matrix,
    spectrogram_image_to_matrix,
    tdoa_from_gcc,
    whistle_track,
    window_blackman,
    window_hamming,
    window_hann,
    write_array_literal,
    write_text,
    harmonic_grouping,
    inharmonic_series_fit,
    intermodulation_detect,
    write_mp3,
    write_wav,
    xcorr_normalized,
)

mcp = FastMCP("acoustic-mcp")


async def _list_registered_tools() -> list[tuple[str, str]]:
    tools = await mcp.list_tools()
    return sorted(
        (
            str(tool.name),
            str(getattr(tool, "description", "") or ""),
        )
        for tool in tools
    )


@mcp.tool(name="fftfreq")
def tool_fftfreq(n: int, fs: float, out_ref: str | None = None) -> dict:
    """Compute FFT bin frequencies and optionally write them to out_ref."""
    return fftfreq(n=n, fs=fs, out_ref=out_ref)


@mcp.tool(name="fft")
def tool_fft(x_ref: str, out_ref: str, n: int | None = None, axis: int = -1, norm: str = "backward") -> dict:
    """Compute a complex FFT."""
    return fft(x_ref=x_ref, out_ref=out_ref, n=n, axis=axis, norm=norm)


@mcp.tool(name="ifft")
def tool_ifft(X_ref: str, out_ref: str, n: int | None = None, axis: int = -1, norm: str = "backward") -> dict:
    """Compute a complex inverse FFT."""
    return ifft(X_ref=X_ref, out_ref=out_ref, n=n, axis=axis, norm=norm)


@mcp.tool(name="rfftfreq")
def tool_rfftfreq(n: int, fs: float, out_ref: str | None = None) -> dict:
    """Compute one-sided FFT bin frequencies and optionally write them to out_ref."""
    return rfftfreq(n=n, fs=fs, out_ref=out_ref)


@mcp.tool(name="time_vector")
def tool_time_vector(n: int, fs: float, out_ref: str) -> dict:
    """Generate a time vector from sample count and sample rate."""
    return time_vector(n=n, fs=fs, out_ref=out_ref)


@mcp.tool(name="sample_to_time")
def tool_sample_to_time(sample_idx: int, fs: float) -> dict:
    """Convert a sample index to seconds."""
    return sample_to_time(sample_idx=sample_idx, fs=fs)


@mcp.tool(name="time_to_sample")
def tool_time_to_sample(t: float, fs: float, rounding: str = "nearest") -> dict:
    """Convert time in seconds to a sample index."""
    return time_to_sample(t=t, fs=fs, rounding=rounding)


@mcp.tool(name="freq_to_bin")
def tool_freq_to_bin(f: float, fs: float, n: int, one_sided: bool = True) -> dict:
    """Convert a frequency in Hz to the nearest FFT bin index."""
    return freq_to_bin(f=f, fs=fs, n=n, one_sided=one_sided)


@mcp.tool(name="bin_to_freq")
def tool_bin_to_freq(k: int, fs: float, n: int, one_sided: bool = True) -> dict:
    """Convert an FFT bin index to its frequency in Hz."""
    return bin_to_freq(k=k, fs=fs, n=n, one_sided=one_sided)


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


@mcp.tool(name="window_hamming")
def tool_window_hamming(n: int, out_ref: str, periodic: bool = False) -> dict:
    """Generate a Hamming window vector."""
    return window_hamming(n=n, out_ref=out_ref, periodic=periodic)


@mcp.tool(name="window_blackman")
def tool_window_blackman(n: int, out_ref: str, periodic: bool = False) -> dict:
    """Generate a Blackman window vector."""
    return window_blackman(n=n, out_ref=out_ref, periodic=periodic)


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


@mcp.tool(name="stft")
def tool_stft(
    x_ref: str,
    out_ref: str,
    fs: float,
    frame_len: int,
    hop_len: int,
    n_fft: int | None = None,
    window: str = "hann",
    center: bool = True,
    pad_mode: str = "reflect",
) -> dict:
    """Compute a complex short-time Fourier transform."""
    return stft(
        x_ref=x_ref,
        out_ref=out_ref,
        fs=fs,
        frame_len=frame_len,
        hop_len=hop_len,
        n_fft=n_fft,
        window=window,
        center=center,
        pad_mode=pad_mode,
    )


@mcp.tool(name="istft")
def tool_istft(
    X_ref: str,
    out_ref: str,
    fs: float,
    frame_len: int,
    hop_len: int,
    n_fft: int | None = None,
    window: str = "hann",
    center: bool = True,
    length: int | None = None,
) -> dict:
    """Invert a complex short-time Fourier transform."""
    return istft(
        X_ref=X_ref,
        out_ref=out_ref,
        fs=fs,
        frame_len=frame_len,
        hop_len=hop_len,
        n_fft=n_fft,
        window=window,
        center=center,
        length=length,
    )


@mcp.tool(name="read_image")
def tool_read_image(in_ref: str, out_ref: str, mode: str = "gray", dtype: str = "float32") -> dict:
    """Read a PNG/JPG image into a numeric array reference."""
    return read_image(in_ref=in_ref, out_ref=out_ref, mode=mode, dtype=dtype)


@mcp.tool(name="crop_plot_region")
def tool_crop_plot_region(
    image_ref: str,
    out_ref: str,
    bbox: list[int] | None = None,
    auto_detect: bool = False,
) -> dict:
    """Crop a rendered plot image down to the plotted heatmap region."""
    return crop_plot_region(image_ref=image_ref, out_ref=out_ref, bbox=bbox, auto_detect=auto_detect)


@mcp.tool(name="spectrogram_image_to_matrix")
def tool_spectrogram_image_to_matrix(
    image_ref: str,
    out_ref: str,
    colormap: str = "gray",
    invert: bool = False,
    origin: str = "upper",
    value_scale: str = "normalized",
) -> dict:
    """Convert a rendered spectrogram image into a normalized 2D matrix."""
    return spectrogram_image_to_matrix(
        image_ref=image_ref,
        out_ref=out_ref,
        colormap=colormap,
        invert=invert,
        origin=origin,
        value_scale=value_scale,
    )


@mcp.tool(name="save_matplotlib_plot")
def tool_save_matplotlib_plot(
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
) -> dict:
    """Render a matplotlib plot/image and save it as PNG or JPEG."""
    return save_matplotlib_plot(
        out_ref=out_ref,
        plot_type=plot_type,
        data_ref=data_ref,
        x_ref=x_ref,
        y_ref=y_ref,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        cmap=cmap,
        origin=origin,
        aspect=aspect,
        interpolation=interpolation,
        colorbar=colorbar,
        grid=grid,
        dpi=dpi,
        fig_width=fig_width,
        fig_height=fig_height,
        vmin=vmin,
        vmax=vmax,
        alpha=alpha,
        s=s,
        fmt=fmt,
        marker=marker,
        linestyle=linestyle,
        color=color,
    )


@mcp.tool(name="save_spectrogram_image")
def tool_save_spectrogram_image(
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
) -> dict:
    """Render a spectrogram-like matrix to PNG or JPEG."""
    return save_spectrogram_image(
        S_ref=S_ref,
        out_ref=out_ref,
        channel=channel,
        cmap=cmap,
        origin=origin,
        colorbar=colorbar,
        db_scale=db_scale,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        dpi=dpi,
        fig_width=fig_width,
        fig_height=fig_height,
        vmin=vmin,
        vmax=vmax,
    )


@mcp.tool(name="calibrate_spectrogram_axes")
def tool_calibrate_spectrogram_axes(
    x_ref: str,
    out_ref: str,
    t_min: float,
    t_max: float,
    f_min: float,
    f_max: float,
    value_min: float | None = None,
    value_max: float | None = None,
    value_units: str | None = None,
) -> dict:
    """Attach explicit time/frequency/value calibration metadata to a spectrogram matrix."""
    return calibrate_spectrogram_axes(
        x_ref=x_ref,
        out_ref=out_ref,
        t_min=t_min,
        t_max=t_max,
        f_min=f_min,
        f_max=f_max,
        value_min=value_min,
        value_max=value_max,
        value_units=value_units,
    )


@mcp.tool(name="summarize_spectrogram_matrix")
def tool_summarize_spectrogram_matrix(
    S_ref: str,
    out_ref: str,
    axis_freq: int = -2,
    axis_time: int = -1,
    detect_lines: bool = True,
    detect_peaks: bool = True,
    track_tonals: bool = True,
    max_peaks_per_frame: int = 5,
) -> dict:
    """Write a short text summary of a spectrogram-like matrix."""
    return summarize_spectrogram_matrix(
        S_ref=S_ref,
        out_ref=out_ref,
        axis_freq=axis_freq,
        axis_time=axis_time,
        detect_lines=detect_lines,
        detect_peaks=detect_peaks,
        track_tonals=track_tonals,
        max_peaks_per_frame=max_peaks_per_frame,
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


@mcp.tool(name="lofar_spectrogram")
def tool_lofar_spectrogram(
    x_ref: str,
    out_ref: str,
    fs: float,
    frame_len: int,
    hop_len: int,
    n_fft: int | None = None,
    averaging: int | None = None,
) -> dict:
    """Compute a LOFAR-style log-power spectrogram."""
    return lofar_spectrogram(
        x_ref=x_ref,
        out_ref=out_ref,
        fs=fs,
        frame_len=frame_len,
        hop_len=hop_len,
        n_fft=n_fft,
        averaging=averaging,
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


@mcp.tool(name="csd")
def tool_csd(
    x_ref: str,
    y_ref: str,
    out_ref: str,
    fs: float,
    nperseg: int,
    noverlap: int | None = None,
    window: str = "hann",
) -> dict:
    """Estimate cross spectral density via Welch averaging."""
    return csd(x_ref=x_ref, y_ref=y_ref, out_ref=out_ref, fs=fs, nperseg=nperseg, noverlap=noverlap, window=window)


@mcp.tool(name="coherence")
def tool_coherence(
    x_ref: str,
    y_ref: str,
    out_ref: str,
    fs: float,
    nperseg: int,
    noverlap: int | None = None,
    window: str = "hann",
) -> dict:
    """Estimate magnitude-squared coherence."""
    return coherence(
        x_ref=x_ref,
        y_ref=y_ref,
        out_ref=out_ref,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        window=window,
    )


@mcp.tool(name="spectral_peak_pick")
def tool_spectral_peak_pick(
    S_ref: str,
    out_ref: str,
    fs: float | None = None,
    axis_freq: int = -2,
    axis_time: int = -1,
    threshold_db: float | None = None,
    max_peaks: int | None = None,
) -> dict:
    """Find local spectral peaks in each time frame."""
    return spectral_peak_pick(
        S_ref=S_ref,
        out_ref=out_ref,
        fs=fs,
        axis_freq=axis_freq,
        axis_time=axis_time,
        threshold_db=threshold_db,
        max_peaks=max_peaks,
    )


@mcp.tool(name="partial_track")
def tool_partial_track(
    S_ref: str,
    out_ref: str,
    fs: float | None = None,
    axis_freq: int = -2,
    axis_time: int = -1,
    method: str = "peak_link",
) -> dict:
    """Link nearby spectral peaks across frames into partial tracks."""
    return partial_track(
        S_ref=S_ref,
        out_ref=out_ref,
        fs=fs,
        axis_freq=axis_freq,
        axis_time=axis_time,
        method=method,
    )


@mcp.tool(name="sideband_detect")
def tool_sideband_detect(
    S_ref: str,
    out_ref: str,
    fs: float | None = None,
    axis_freq: int = -2,
    axis_time: int = -1,
    carrier_ref: str | None = None,
    spacing_hz: float | None = None,
    tolerance_hz: float = 1.0,
) -> dict:
    """Detect symmetric sideband pairs around carrier peaks."""
    return sideband_detect(
        S_ref=S_ref,
        out_ref=out_ref,
        fs=fs,
        axis_freq=axis_freq,
        axis_time=axis_time,
        carrier_ref=carrier_ref,
        spacing_hz=spacing_hz,
        tolerance_hz=tolerance_hz,
    )


@mcp.tool(name="cepstrum")
def tool_cepstrum(x_ref: str, out_ref: str, axis: int = -1, mode: str = "real") -> dict:
    """Compute the real or complex cepstrum of a signal."""
    return cepstrum(x_ref=x_ref, out_ref=out_ref, axis=axis, mode=mode)


@mcp.tool(name="modulation_spectrum")
def tool_modulation_spectrum(
    x_ref: str,
    out_ref: str,
    fs: float,
    band_ref: str | None = None,
    envelope_method: str = "hilbert",
    nperseg: int | None = None,
    noverlap: int | None = None,
) -> dict:
    """Estimate modulation spectrum from a signal envelope."""
    return modulation_spectrum(
        x_ref=x_ref,
        out_ref=out_ref,
        fs=fs,
        band_ref=band_ref,
        envelope_method=envelope_method,
        nperseg=nperseg,
        noverlap=noverlap,
    )


@mcp.tool(name="demon_demodulate")
def tool_demon_demodulate(
    x_ref: str,
    out_ref: str,
    fs: float,
    band_ref: str | None = None,
    envelope_method: str = "hilbert",
) -> dict:
    """Band-limit and extract an amplitude envelope for DEMON analysis."""
    return demon_demodulate(
        x_ref=x_ref,
        out_ref=out_ref,
        fs=fs,
        band_ref=band_ref,
        envelope_method=envelope_method,
    )


@mcp.tool(name="click_detect")
def tool_click_detect(
    x_ref: str,
    out_ref: str,
    fs: float,
    band_ref: str | None = None,
    threshold_db: float | None = None,
    min_width_ms: float = 0.05,
    max_width_ms: float = 5.0,
    refractory_ms: float = 2.0,
) -> dict:
    """Detect short impulsive clicks and pulses in a waveform."""
    return click_detect(
        x_ref=x_ref,
        out_ref=out_ref,
        fs=fs,
        band_ref=band_ref,
        threshold_db=threshold_db,
        min_width_ms=min_width_ms,
        max_width_ms=max_width_ms,
        refractory_ms=refractory_ms,
    )


@mcp.tool(name="ringdown_ping_detect")
def tool_ringdown_ping_detect(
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
) -> dict:
    """Detect short damped narrowband pings and measure their frequency/decay features."""
    return ringdown_ping_detect(
        x_ref=x_ref,
        out_ref=out_ref,
        fs=fs,
        band_hz=band_hz,
        threshold_db=threshold_db,
        min_duration_ms=min_duration_ms,
        max_duration_ms=max_duration_ms,
        refractory_ms=refractory_ms,
        max_bandwidth_hz=max_bandwidth_hz,
        min_decay_r2=min_decay_r2,
    )


@mcp.tool(name="pulse_train_detect")
def tool_pulse_train_detect(
    events_ref: str,
    out_ref: str,
    min_count: int = 3,
    period_range_s: list[float] | None = None,
    jitter_tol: float = 0.25,
) -> dict:
    """Group click/pulse events into repeated pulse trains."""
    return pulse_train_detect(
        events_ref=events_ref,
        out_ref=out_ref,
        min_count=min_count,
        period_range_s=period_range_s,
        jitter_tol=jitter_tol,
    )


@mcp.tool(name="soi_detect")
def tool_soi_detect(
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
) -> dict:
    """Detect dense irregular clusters of hopped ringdown pings that match the SOI profile."""
    return soi_detect(
        x_ref=x_ref,
        out_ref=out_ref,
        fs=fs,
        band_hz=band_hz,
        threshold_db=threshold_db,
        min_duration_ms=min_duration_ms,
        max_duration_ms=max_duration_ms,
        refractory_ms=refractory_ms,
        max_bandwidth_hz=max_bandwidth_hz,
        min_decay_r2=min_decay_r2,
        cluster_gap_s=cluster_gap_s,
        gap_range_s=gap_range_s,
        min_cluster_duration_s=min_cluster_duration_s,
        max_cluster_duration_s=max_cluster_duration_s,
        density_range_per_10s=density_range_per_10s,
        min_events=min_events,
        min_hop_hz=min_hop_hz,
        score_threshold=score_threshold,
    )


@mcp.tool(name="whistle_track")
def tool_whistle_track(
    S_ref: str,
    out_ref: str,
    fs: float | None = None,
    axis_freq: int = -2,
    axis_time: int = -1,
    min_duration_s: float = 0.1,
    min_bandwidth_hz: float = 100.0,
    max_gap_s: float = 0.05,
) -> dict:
    """Track whistle-like frequency contours across a spectrogram."""
    return whistle_track(
        S_ref=S_ref,
        out_ref=out_ref,
        fs=fs,
        axis_freq=axis_freq,
        axis_time=axis_time,
        min_duration_s=min_duration_s,
        min_bandwidth_hz=min_bandwidth_hz,
        max_gap_s=max_gap_s,
    )


@mcp.tool(name="fm_sweep_detect")
def tool_fm_sweep_detect(
    S_ref: str,
    out_ref: str,
    fs: float | None = None,
    axis_freq: int = -2,
    axis_time: int = -1,
    direction: str = "either",
    min_duration_s: float = 0.05,
    min_bandwidth_hz: float = 200.0,
) -> dict:
    """Detect monotonic up/down FM sweep calls in a spectrogram."""
    return fm_sweep_detect(
        S_ref=S_ref,
        out_ref=out_ref,
        fs=fs,
        axis_freq=axis_freq,
        axis_time=axis_time,
        direction=direction,
        min_duration_s=min_duration_s,
        min_bandwidth_hz=min_bandwidth_hz,
    )


@mcp.tool(name="transient_call_segment")
def tool_transient_call_segment(
    x_ref: str,
    out_ref: str,
    fs: float,
    method: str = "energy",
    frame_len: int | None = None,
    hop_len: int | None = None,
    pad_s: float = 0.05,
    merge_gap_s: float = 0.1,
) -> dict:
    """Segment a waveform into transient call-like intervals."""
    return transient_call_segment(
        x_ref=x_ref,
        out_ref=out_ref,
        fs=fs,
        method=method,
        frame_len=frame_len,
        hop_len=hop_len,
        pad_s=pad_s,
        merge_gap_s=merge_gap_s,
    )


@mcp.tool(name="chorus_detect")
def tool_chorus_detect(
    S_ref: str,
    out_ref: str,
    fs: float | None = None,
    axis_freq: int = -2,
    axis_time: int = -1,
    band_ref: str | None = None,
    min_occupancy: float = 0.3,
    min_duration_s: float = 5.0,
) -> dict:
    """Detect dense chorusing intervals in a spectrogram."""
    return chorus_detect(
        S_ref=S_ref,
        out_ref=out_ref,
        fs=fs,
        axis_freq=axis_freq,
        axis_time=axis_time,
        band_ref=band_ref,
        min_occupancy=min_occupancy,
        min_duration_s=min_duration_s,
    )


@mcp.tool(name="biologic_periodicity")
def tool_biologic_periodicity(
    x_ref: str,
    out_ref: str,
    fs: float,
    events_ref: str | None = None,
    method: str = "autocorr",
    period_range_s: list[float] | None = None,
) -> dict:
    """Estimate biologically relevant periodicity from waveform or event timing."""
    return biologic_periodicity(
        x_ref=x_ref,
        out_ref=out_ref,
        fs=fs,
        events_ref=events_ref,
        method=method,
        period_range_s=period_range_s,
    )


@mcp.tool(name="bioacoustic_class_summary")
def tool_bioacoustic_class_summary(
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
) -> dict:
    """Write a conservative broad-class bioacoustic summary from analysis artifacts."""
    return bioacoustic_class_summary(
        x_ref=x_ref,
        out_ref=out_ref,
        fs=fs,
        S_ref=S_ref,
        events_ref=events_ref,
        contours_ref=contours_ref,
        trains_ref=trains_ref,
        sweeps_ref=sweeps_ref,
        chorus_ref=chorus_ref,
        periodicity_ref=periodicity_ref,
    )


@mcp.tool(name="harmonic_grouping")
def tool_harmonic_grouping(
    S_ref: str,
    out_ref: str,
    fs: float | None = None,
    axis_freq: int = -2,
    tolerance_cents: float = 50.0,
) -> dict:
    """Group spectral peaks into harmonic families within each frame."""
    return harmonic_grouping(
        S_ref=S_ref,
        out_ref=out_ref,
        fs=fs,
        axis_freq=axis_freq,
        tolerance_cents=tolerance_cents,
    )


@mcp.tool(name="inharmonic_series_fit")
def tool_inharmonic_series_fit(
    peaks_ref: str,
    out_ref: str,
    model: str = "affine",
    max_order: int | None = None,
    tolerance_hz: float = 1.0,
) -> dict:
    """Fit an affine inharmonic series model to detected peaks."""
    return inharmonic_series_fit(
        peaks_ref=peaks_ref,
        out_ref=out_ref,
        model=model,
        max_order=max_order,
        tolerance_hz=tolerance_hz,
    )


@mcp.tool(name="intermodulation_detect")
def tool_intermodulation_detect(
    peaks_ref: str,
    out_ref: str,
    max_order: int = 3,
    tolerance_hz: float = 1.0,
) -> dict:
    """Detect low-order sum and difference intermodulation products."""
    return intermodulation_detect(
        peaks_ref=peaks_ref,
        out_ref=out_ref,
        max_order=max_order,
        tolerance_hz=tolerance_hz,
    )


@mcp.tool(name="tonal_track")
def tool_tonal_track(
    S_ref: str,
    out_ref: str,
    fs: float | None = None,
    axis_freq: int = -2,
    axis_time: int = -1,
    method: str = "peak_link",
) -> dict:
    """Track narrowband tonal peaks across time frames."""
    return tonal_track(
        S_ref=S_ref,
        out_ref=out_ref,
        fs=fs,
        axis_freq=axis_freq,
        axis_time=axis_time,
        method=method,
    )


@mcp.tool(name="order_track")
def tool_order_track(
    x_ref: str,
    out_ref: str,
    fs: float,
    shaft_rate_ref: str | None = None,
    rpm_ref: str | None = None,
    frame_len: int | None = None,
    hop_len: int | None = None,
) -> dict:
    """Estimate an order-domain spectrum using a shaft rate or RPM reference."""
    return order_track(
        x_ref=x_ref,
        out_ref=out_ref,
        fs=fs,
        shaft_rate_ref=shaft_rate_ref,
        rpm_ref=rpm_ref,
        frame_len=frame_len,
        hop_len=hop_len,
    )


@mcp.tool(name="bispectrum")
def tool_bispectrum(
    x_ref: str,
    out_ref: str,
    fs: float,
    nperseg: int,
    noverlap: int | None = None,
    window: str = "hann",
) -> dict:
    """Estimate a segment-averaged bispectrum."""
    return bispectrum(
        x_ref=x_ref,
        out_ref=out_ref,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        window=window,
    )


@mcp.tool(name="cfar_detect")
def tool_cfar_detect(
    x_ref: str,
    out_ref: str,
    axis: int = -1,
    method: str = "ca",
    guard_cells: int = 2,
    reference_cells: int = 8,
    pfa: float = 1e-6,
) -> dict:
    """Run cell-averaging CFAR along the selected axis."""
    return cfar_detect(
        x_ref=x_ref,
        out_ref=out_ref,
        axis=axis,
        method=method,
        guard_cells=guard_cells,
        reference_cells=reference_cells,
        pfa=pfa,
    )


@mcp.tool(name="energy_detect")
def tool_energy_detect(
    x_ref: str,
    out_ref: str,
    axis: int = -1,
    threshold: float = 0.0,
    normalize: bool = False,
) -> dict:
    """Detect slices whose mean-square energy exceeds a threshold."""
    return energy_detect(
        x_ref=x_ref,
        out_ref=out_ref,
        axis=axis,
        threshold=threshold,
        normalize=normalize,
    )


@mcp.tool(name="line_detect")
def tool_line_detect(
    S_ref: str,
    out_ref: str,
    axis_freq: int = -2,
    axis_time: int = -1,
    det_ref: str | None = None,
    threshold_ref: str | None = None,
    method: str = "hough",
) -> dict:
    """Summarize persistent tonal lines from a spectrogram-like input."""
    return line_detect(
        S_ref=S_ref,
        out_ref=out_ref,
        axis_freq=axis_freq,
        axis_time=axis_time,
        det_ref=det_ref,
        threshold_ref=threshold_ref,
        method=method,
    )


@mcp.tool(name="snr_estimate")
def tool_snr_estimate(
    x_ref: str,
    out_ref: str,
    signal_region_ref: str | None = None,
    noise_region_ref: str | None = None,
    axis: int = -1,
) -> dict:
    """Estimate SNR from explicit masks or percentile-based regions."""
    return snr_estimate(
        x_ref=x_ref,
        out_ref=out_ref,
        signal_region_ref=signal_region_ref,
        noise_region_ref=noise_region_ref,
        axis=axis,
    )


@mcp.tool(name="noise_floor_estimate")
def tool_noise_floor_estimate(
    x_ref: str,
    out_ref: str,
    axis: int = -1,
    method: str = "median",
    percentile: float = 25.0,
    keepdims: bool = False,
) -> dict:
    """Estimate a robust background floor along the selected axis."""
    return noise_floor_estimate(
        x_ref=x_ref,
        out_ref=out_ref,
        axis=axis,
        method=method,
        percentile=percentile,
        keepdims=keepdims,
    )


@mcp.tool(name="fir_apply")
def tool_fir_apply(x_ref: str, h_ref: str, out_ref: str, mode: str = "same") -> dict:
    """Apply FIR filter coefficients by convolution."""
    return fir_apply(x_ref=x_ref, h_ref=h_ref, out_ref=out_ref, mode=mode)


@mcp.tool(name="fir_design")
def tool_fir_design(
    out_ref: str,
    n: int,
    cutoff: float | list[float],
    fs: float | None = None,
    pass_zero: bool | str = True,
    window: tuple[str, float] | str = "hann",
    scale: bool = True,
) -> dict:
    """Design an FIR filter from a normalized or Hz cutoff."""
    return fir_design(out_ref=out_ref, n=n, cutoff=cutoff, fs=fs, pass_zero=pass_zero, window=window, scale=scale)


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


@mcp.tool(name="iir_design")
def tool_iir_design(
    out_ref: str,
    ftype: str,
    order: int,
    cutoff: float | list[float],
    fs: float | None = None,
    btype: str = "lowpass",
    rp: float | None = None,
    rs: float | None = None,
    output: str = "sos",
) -> dict:
    """Design an IIR filter as SOS or b/a coefficients."""
    return iir_design(
        out_ref=out_ref,
        ftype=ftype,
        order=order,
        cutoff=cutoff,
        fs=fs,
        btype=btype,
        rp=rp,
        rs=rs,
        output=output,
    )


@mcp.tool(name="sos_apply")
def tool_sos_apply(
    x_ref: str,
    sos_ref: str,
    out_ref: str,
    axis: int = -1,
    zi_ref: str | None = None,
) -> dict:
    """Apply an IIR filter in second-order-sections form."""
    return sos_apply(x_ref=x_ref, sos_ref=sos_ref, out_ref=out_ref, axis=axis, zi_ref=zi_ref)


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


@mcp.tool(name="correlate")
def tool_correlate(x_ref: str, y_ref: str, out_ref: str, mode: str = "full", method: str = "auto") -> dict:
    """Correlate two time series along their time axis."""
    return correlate(x_ref=x_ref, y_ref=y_ref, out_ref=out_ref, mode=mode, method=method)


@mcp.tool(name="xcorr_normalized")
def tool_xcorr_normalized(x_ref: str, y_ref: str, out_ref: str, max_lag: int | None = None) -> dict:
    """Compute normalized cross-correlation."""
    return xcorr_normalized(x_ref=x_ref, y_ref=y_ref, out_ref=out_ref, max_lag=max_lag)


@mcp.tool(name="hilbert")
def tool_hilbert(x_ref: str, out_ref: str, axis: int = -1) -> dict:
    """Compute analytic signal via Hilbert transform."""
    return hilbert(x_ref=x_ref, out_ref=out_ref, axis=axis)


@mcp.tool(name="envelope")
def tool_envelope(
    x_ref: str,
    out_ref: str,
    method: str = "hilbert",
    lp_cutoff: float | None = None,
    fs: float | None = None,
) -> dict:
    """Compute an amplitude envelope, optionally low-pass filtered."""
    return envelope(x_ref=x_ref, out_ref=out_ref, method=method, lp_cutoff=lp_cutoff, fs=fs)


@mcp.tool(name="instantaneous_amplitude")
def tool_instantaneous_amplitude(xa_ref: str, out_ref: str, axis: int = -1) -> dict:
    """Compute amplitude envelope from an analytic signal."""
    return instantaneous_amplitude(xa_ref=xa_ref, out_ref=out_ref, axis=axis)


@mcp.tool(name="instantaneous_phase")
def tool_instantaneous_phase(xa_ref: str, out_ref: str, axis: int = -1, unwrap: bool = True) -> dict:
    """Compute instantaneous phase from an analytic signal."""
    return instantaneous_phase(xa_ref=xa_ref, out_ref=out_ref, axis=axis, unwrap=unwrap)


@mcp.tool(name="instantaneous_frequency")
def tool_instantaneous_frequency(
    xa_ref: str,
    out_ref: str,
    fs: float,
    axis: int = -1,
    diff_method: str = "central",
) -> dict:
    """Estimate instantaneous frequency from an analytic signal."""
    return instantaneous_frequency(xa_ref=xa_ref, out_ref=out_ref, fs=fs, axis=axis, diff_method=diff_method)


@mcp.tool(name="rms")
def tool_rms(x_ref: str, out_ref: str, axis: int = -1, keepdims: bool = False) -> dict:
    """Compute RMS along a target axis."""
    return rms(x_ref=x_ref, out_ref=out_ref, axis=axis, keepdims=keepdims)


@mcp.tool(name="mean")
def tool_mean(x_ref: str, out_ref: str, axis: int = -1, keepdims: bool = False) -> dict:
    """Compute the mean along a target axis."""
    return mean(x_ref=x_ref, out_ref=out_ref, axis=axis, keepdims=keepdims)


@mcp.tool(name="percentile")
def tool_percentile(x_ref: str, out_ref: str, p: float, axis: int = -1, keepdims: bool = False) -> dict:
    """Compute a percentile along a target axis."""
    return percentile(x_ref=x_ref, out_ref=out_ref, p=p, axis=axis, keepdims=keepdims)


@mcp.tool(name="peak")
def tool_peak(x_ref: str, out_ref: str, axis: int = -1, keepdims: bool = False) -> dict:
    """Compute absolute peak along a target axis."""
    return peak(x_ref=x_ref, out_ref=out_ref, axis=axis, keepdims=keepdims)


@mcp.tool(name="peak_to_peak")
def tool_peak_to_peak(x_ref: str, out_ref: str, axis: int = -1, keepdims: bool = False) -> dict:
    """Compute peak-to-peak (max-min) along a target axis."""
    return peak_to_peak(x_ref=x_ref, out_ref=out_ref, axis=axis, keepdims=keepdims)


@mcp.tool(name="clip")
def tool_clip(x_ref: str, out_ref: str, lo: float, hi: float) -> dict:
    """Clip an array between lo and hi."""
    return clip(x_ref=x_ref, out_ref=out_ref, lo=lo, hi=hi)


@mcp.tool(name="db_amplitude")
def tool_db_amplitude(x_ref: str, out_ref: str, ref: float = 1.0, amin: float = 1e-12) -> dict:
    """Convert amplitude values to dB scale."""
    return db_amplitude(x_ref=x_ref, out_ref=out_ref, ref=ref, amin=amin)


@mcp.tool(name="spl")
def tool_spl(x_ref: str, out_ref: str, ref_pa: float = 2e-5, axis: int = -1, weighting: str = "Z") -> dict:
    """Compute sound pressure level from a pressure waveform."""
    return spl(x_ref=x_ref, out_ref=out_ref, ref_pa=ref_pa, axis=axis, weighting=weighting)


@mcp.tool(name="log_mel_spectrogram")
def tool_log_mel_spectrogram(
    x_ref: str,
    out_ref: str,
    fs: float,
    n_mels: int,
    frame_len: int,
    hop_len: int,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> dict:
    """Compute a log-mel spectrogram."""
    return log_mel_spectrogram(
        x_ref=x_ref,
        out_ref=out_ref,
        fs=fs,
        n_mels=n_mels,
        frame_len=frame_len,
        hop_len=hop_len,
        fmin=fmin,
        fmax=fmax,
    )


@mcp.tool(name="gcc_phat")
def tool_gcc_phat(
    x_ref: str,
    y_ref: str,
    out_ref: str,
    fs: float,
    max_tau: float | None = None,
    interp: int = 1,
) -> dict:
    """Estimate delay using generalized cross-correlation with PHAT weighting."""
    return gcc_phat(x_ref=x_ref, y_ref=y_ref, out_ref=out_ref, fs=fs, max_tau=max_tau, interp=interp)


@mcp.tool(name="tdoa_from_gcc")
def tool_tdoa_from_gcc(gcc_ref: str, out_ref: str, fs: float) -> dict:
    """Estimate time delay of arrival from a GCC-PHAT correlation sequence."""
    return tdoa_from_gcc(gcc_ref=gcc_ref, out_ref=out_ref, fs=fs)


@mcp.tool(name="covariance_matrix")
def tool_covariance_matrix(x_ref: str, out_ref: str, axis_time: int = -1, normalize: bool = False) -> dict:
    """Compute a channel covariance matrix by averaging over time."""
    return covariance_matrix(x_ref=x_ref, out_ref=out_ref, axis_time=axis_time, normalize=normalize)


@mcp.tool(name="cross_spectral_matrix")
def tool_cross_spectral_matrix(
    X_ref: str,
    out_ref: str,
    axis_freq: int = -2,
    axis_time: int = -1,
    average: bool = True,
) -> dict:
    """Compute a frequency-wise cross-spectral matrix from a multichannel STFT."""
    return cross_spectral_matrix(X_ref=X_ref, out_ref=out_ref, axis_freq=axis_freq, axis_time=axis_time, average=average)


@mcp.tool(name="steering_vector")
def tool_steering_vector(
    out_ref: str,
    geometry_ref: str,
    fs: float,
    azimuth_deg: float,
    elevation_deg: float | None = None,
    sound_speed: float = 1500.0,
) -> dict:
    """Compute wideband per-sensor steering delays for a plane-wave arrival."""
    return steering_vector(
        out_ref=out_ref,
        geometry_ref=geometry_ref,
        fs=fs,
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        sound_speed=sound_speed,
    )


@mcp.tool(name="wav_sample_rate")
def tool_wav_sample_rate(in_ref: str) -> dict:
    """Read WAV header metadata and return the sample rate."""
    return wav_sample_rate(in_ref=in_ref)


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


@mcp.tool(name="write_array_literal")
def tool_write_array_literal(
    values: object,
    out_ref: str,
    dtype: str = "float64",
    shape: list[int] | None = None,
    fs: float | None = None,
    axis_time: int | None = None,
    units: str = "normalized",
) -> dict:
    """Write literal numeric values to a .npy/.npz array reference."""
    return write_array_literal(values=values, out_ref=out_ref, dtype=dtype, shape=shape, fs=fs, axis_time=axis_time, units=units)


@mcp.tool(name="array_head")
def tool_array_head(x_ref: str, rows: int = 8, cols: int = 8) -> dict:
    """Return a small JSON preview of a scalar, vector, or 2D array/table."""
    return array_head(x_ref=x_ref, rows=rows, cols=cols)


@mcp.tool(name="topk_rows")
def tool_topk_rows(
    x_ref: str,
    out_ref: str,
    k: int = 10,
    column: int = -1,
    descending: bool = True,
) -> dict:
    """Sort a real-valued vector/table by one column and write the top rows."""
    return topk_rows(x_ref=x_ref, out_ref=out_ref, k=k, column=column, descending=descending)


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Acoustic MCP server")
    parser.add_argument(
        "--list-tools",
        action="store_true",
        help="List registered MCP tools and exit.",
    )
    args = parser.parse_args(argv)

    if args.list_tools:
        for name, description in asyncio.run(_list_registered_tools()):
            if description:
                print(f"{name}\t{description}")
            else:
                print(name)
        return 0

    transport = os.getenv("MCP_TRANSPORT", "stdio").strip().lower()
    valid_transports = {"stdio", "sse", "streamable-http"}
    if transport not in valid_transports:
        raise ValueError(f"Invalid MCP_TRANSPORT={transport!r}. Expected one of {sorted(valid_transports)}")

    mcp.run(transport=transport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
