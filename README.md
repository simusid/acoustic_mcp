# Acoustic MCP
Collection of MCP services for US Navy-style undersea acoustics, sonar, hydrophone-array processing, and related digital signal processing workflows.

Primary implementation contract: `API_SPEC.md`.
This README intentionally narrows the project scope to US Navy-style undersea acoustics; the draft API spec is broader and should be converged to this mission focus over time.

## Architecture
These services are designed for LLM tool use, so context size and deterministic behavior are first-class requirements.

Primary mission focus:
- Passive and active undersea acoustics
- Hydrophone and towed-array processing
- Narrowband and broadband sonar analysis
- Deterministic, file-referenced DSP pipelines rather than consumer audio workflows

Signals and feature tensors are passed by reference (`file_path` or `file_uri`) rather than inline arrays.

Recommended storage formats:
- `.npy` for simple vectors and matrices
- `.npz` for compact bundles
- `zarr` for large chunked arrays and streaming workflows

Each array reference should include a small metadata sidecar (JSON/TOML) with:
- `fs` (sample rate)
- `shape`
- `dtype`
- `axis_time` (default `-1`)
- `channels` (`mono`, `multi`, hydrophone element labels, or channel labels)
- `units` (`Pa`, `uPa`, normalized, `dB re 1 uPa`, etc.)

## Function Contract Conventions
All function signatures below are conceptual API contracts.

Conventions:
- Inputs and outputs use references, e.g. `x_ref`, `X_ref`, `out_ref`.
- Time is on `axis=-1` by default.
- Functions should support mono, multichannel, and hydrophone-array tensors.
- Every transform should preserve or update metadata.
- dB APIs should be explicit about amplitude vs power:
  - `db_amplitude(x, ref)`
  - `db_power(p, ref)`
  - `amplitude_from_db(db, ref)`
  - `power_from_db(db, ref)`

## Minimal V1 Functions
This is the recommended baseline for implementation of the undersea-acoustics core.

### 1) FFT and Time-Frequency
- `fft(x_ref, out_ref, n=None, axis=-1, norm="backward")`
- `ifft(X_ref, out_ref, n=None, axis=-1, norm="backward")`
- `rfft(x_ref, out_ref, n=None, axis=-1, norm="backward")`
- `irfft(X_ref, out_ref, n=None, axis=-1, norm="backward")`
- `fftfreq(n, fs)`
- `rfftfreq(n, fs)`
- `fftshift(X_ref, out_ref, axes=None)`
- `ifftshift(X_ref, out_ref, axes=None)`
- `nextpow2(n)`
- `stft(x_ref, out_ref, fs, frame_len, hop_len, n_fft=None, window="hann", center=True, pad_mode="reflect")`
- `istft(X_ref, out_ref, fs, frame_len, hop_len, n_fft=None, window="hann", center=True, length=None)`
- `spectrogram(x_ref, out_ref, fs, frame_len, hop_len, n_fft=None, power=2.0)`
- `welch_psd(x_ref, out_ref, fs, nperseg, noverlap=None, window="hann", scaling="density")`
- `csd(x_ref, y_ref, out_ref, fs, nperseg, noverlap=None, window="hann")`
- `coherence(x_ref, y_ref, out_ref, fs, nperseg, noverlap=None, window="hann")`

### 2) Windowing and Framing
- `window_hann(n, periodic=False)`
- `window_hamming(n, periodic=False)`
- `window_blackman(n, periodic=False)`
- `window_kaiser(n, beta, periodic=False)`
- `window_rect(n)`
- `window_flattop(n, periodic=False)`
- `apply_window(x_ref, w_ref, out_ref, axis=-1)`
- `frame(x_ref, out_ref, frame_len, hop_len, axis=-1, pad=False, pad_mode="constant")`
- `deframe(frames_ref, out_ref, hop_len, length=None, axis_time=-1)`
- `overlap_add(frames_ref, out_ref, hop_len, axis_frame=-2, axis_sample=-1)`
- `overlap_save_convolve(x_ref, h_ref, out_ref, block_len, n_fft=None)`
- `zero_pad(x_ref, out_ref, n, axis=-1)`

### 3) Convolution, Correlation, and Analytic Signal
- `convolve(x_ref, h_ref, out_ref, mode="full", method="auto")`
- `fftconvolve(x_ref, h_ref, out_ref, mode="full")`
- `correlate(x_ref, y_ref, out_ref, mode="full", method="auto")`
- `autocorrelate(x_ref, out_ref, mode="full", normalize=False)`
- `xcorr_normalized(x_ref, y_ref, out_ref, max_lag=None)`
- `hilbert(x_ref, out_ref, axis=-1)`
- `instantaneous_amplitude(xa_ref, out_ref, axis=-1)`
- `instantaneous_phase(xa_ref, out_ref, axis=-1, unwrap=True)`
- `instantaneous_frequency(xa_ref, out_ref, fs, axis=-1, diff_method="central")`
- `unwrap_phase(phi_ref, out_ref, axis=-1, period=2*pi)`

### 4) Filtering and Resampling
- `fir_apply(x_ref, h_ref, out_ref, mode="same")`
- `iir_apply(x_ref, b_ref, a_ref, out_ref, axis=-1, zi_ref=None)`
- `sos_apply(x_ref, sos_ref, out_ref, axis=-1, zi_ref=None)`
- `fir_design(out_ref, n, cutoff, fs=None, pass_zero=True, window="hann")`
- `iir_design(out_ref, ftype, order, cutoff, fs=None, btype="lowpass", rp=None, rs=None, output="sos")`
- `resample_poly(x_ref, out_ref, up, down, axis=-1, window=("kaiser", 5.0))`
- `resample(x_ref, out_ref, fs_in, fs_out, axis=-1, method="polyphase")`
- `decimate(x_ref, out_ref, factor, axis=-1, ftype="iir", zero_phase=True)`
- `upsample_zero_insert(x_ref, out_ref, factor, axis=-1)`
- `interpolate(x_ref, out_ref, factor, axis=-1, method="linear")`

### 5) Levels and Band Metrics
- `rms(x_ref, out_ref, axis=-1, keepdims=False)`
- `peak(x_ref, out_ref, axis=-1, keepdims=False)`
- `peak_to_peak(x_ref, out_ref, axis=-1, keepdims=False)`
- `crest_factor(x_ref, out_ref, axis=-1)`
- `normalize(x_ref, out_ref, mode="peak", target=1.0, axis=-1)`
- `clip(x_ref, out_ref, lo, hi)`
- `db_amplitude(x_ref, out_ref, ref=1.0, amin=1e-12)`
- `db_power(p_ref, out_ref, ref=1.0, amin=1e-24)`
- `amplitude_from_db(db_ref, out_ref, ref=1.0)`
- `power_from_db(db_ref, out_ref, ref=1.0)`

### 6) Statistics and Feature Extraction
- `mean(x_ref, out_ref, axis=-1, keepdims=False)`
- `variance(x_ref, out_ref, axis=-1, ddof=0, keepdims=False)`
- `std(x_ref, out_ref, axis=-1, ddof=0, keepdims=False)`
- `kurtosis(x_ref, out_ref, axis=-1, fisher=True, bias=True)`
- `skewness(x_ref, out_ref, axis=-1, bias=True)`
- `percentile(x_ref, out_ref, p, axis=-1, keepdims=False)`
- `histogram(x_ref, out_ref, bins, range=None, density=False)`
- `spectral_centroid(S_ref, out_ref, fs, axis_freq=-2)`
- `spectral_bandwidth(S_ref, out_ref, fs, p=2, axis_freq=-2)`
- `spectral_rolloff(S_ref, out_ref, fs, roll_percent=0.85, axis_freq=-2)`
- `spectral_flux(S_ref, out_ref, axis_time=-1, norm="l2")`

### 7) Time and Frequency Index Utilities
- `time_vector(n, fs, out_ref)`
- `sample_to_time(sample_idx, fs)`
- `time_to_sample(t, fs, rounding="nearest")`
- `freq_to_bin(f, fs, n, one_sided=True)`
- `bin_to_freq(k, fs, n, one_sided=True)`

### 8) Detection, Delay, and Undersea Acoustics
- `envelope(x_ref, out_ref, method="hilbert", lp_cutoff=None, fs=None)`
- `gcc_phat(x_ref, y_ref, out_ref, fs, max_tau=None, interp=1)`
- `tdoa_from_gcc(gcc_ref, out_ref, fs)`
- `deconvolve_ir(x_ref, y_ref, out_ref, regularization=1e-8)`

## Candidate Undersea Acoustics / Sonar Functions
These are not yet implemented, but they are high-priority placeholders for a more mission-aligned undersea acoustics roadmap.

### 9) Array Processing and Beamforming
- `beamform_delay_sum(x_ref, out_ref, fs, geometry_ref, steering_ref, shading=None)`
- `beamform_capon(x_ref, out_ref, fs, geometry_ref, steering_ref, diagonal_loading=0.0)`
- `beamform_music(x_ref, out_ref, fs, geometry_ref, steering_grid_ref, n_sources)`
- `steering_vector(out_ref, geometry_ref, fs, azimuth_deg, elevation_deg=None, sound_speed=1500.0)`
- `array_manifold(out_ref, geometry_ref, fs, steering_grid_ref, sound_speed=1500.0)`
- `covariance_matrix(x_ref, out_ref, axis_time=-1, normalize=False)`
- `cross_spectral_matrix(X_ref, out_ref, axis_freq=-2, axis_time=-1, average=True)`
- `beam_time_record(x_ref, out_ref, fs, geometry_ref, steering_grid_ref, method="delay_sum")`
- `bearing_frequency_record(x_ref, out_ref, fs, geometry_ref, frame_len, hop_len, steering_grid_ref, method="capon")`

### 10) Tonal, LOFAR, and DEMON Analysis
- `lofar_spectrogram(x_ref, out_ref, fs, frame_len, hop_len, n_fft=None, averaging=None)`
- `demon_demodulate(x_ref, out_ref, fs, band_ref=None, envelope_method="hilbert")`
- `spectral_peak_pick(S_ref, out_ref, fs=None, axis_freq=-2, axis_time=-1, threshold_db=None, max_peaks=None)`
- `cepstrum(x_ref, out_ref, axis=-1, mode="real")`
- `modulation_spectrum(x_ref, out_ref, fs, band_ref=None, envelope_method="hilbert", nperseg=None, noverlap=None)`
- `sideband_detect(S_ref, out_ref, fs=None, axis_freq=-2, axis_time=-1, carrier_ref=None, spacing_hz=None, tolerance_hz=1.0)`
- `partial_track(S_ref, out_ref, fs=None, axis_freq=-2, axis_time=-1, method="peak_link")`
- `harmonic_grouping(S_ref, out_ref, fs=None, axis_freq=-2, tolerance_cents=50.0)`
- `inharmonic_series_fit(peaks_ref, out_ref, model="affine", max_order=None, tolerance_hz=1.0)`
- `intermodulation_detect(peaks_ref, out_ref, max_order=3, tolerance_hz=1.0)`
- `order_track(x_ref, out_ref, fs, shaft_rate_ref=None, rpm_ref=None, frame_len=None, hop_len=None)`
- `tonal_track(S_ref, out_ref, fs=None, axis_freq=-2, axis_time=-1, method="peak_link")`
- `bispectrum(x_ref, out_ref, fs, nperseg, noverlap=None, window="hann")`
- `bicoherence(x_ref, out_ref, fs, nperseg, noverlap=None, window="hann")`

### 11) Detection and Decision Support
- `cfar_detect(x_ref, out_ref, axis=-1, method="ca", guard_cells=2, reference_cells=8, pfa=1e-6)`
- `energy_detect(x_ref, out_ref, axis=-1, threshold, normalize=False)`
- `line_detect(S_ref, out_ref, axis_freq=-2, axis_time=-1, det_ref=None, threshold_ref=None, method="hough")`
- `snr_estimate(x_ref, out_ref, signal_region_ref=None, noise_region_ref=None, axis=-1)`
- `noise_floor_estimate(x_ref, out_ref, axis=-1, method="median", percentile=25.0, keepdims=False)`
- `false_alarm_rate(det_ref, out_ref, truth_ref=None, axis=-1)`

### Noise Characterization Roadmap
- `band_noise_levels(...)` TODO: planned band-limited noise summaries for operational frequency bands.
- `ambient_noise_summary(...)` TODO: planned compact environment-level noise characterization output.

### 12) Active Sonar and Doppler Processing
- `matched_filter(x_ref, h_ref, out_ref, mode="full", normalize=False)`
- `pulse_compress(x_ref, replica_ref, out_ref, mode="same", window=None)`
- `ambiguity_function(x_ref, replica_ref, out_ref, fs, doppler_grid_ref=None)`
- `doppler_compensate(x_ref, out_ref, fs, doppler_hz, axis=-1)`
- `cross_ambiguity(x_ref, y_ref, out_ref, fs, doppler_grid_ref=None)`

### 13) Propagation and Environmental Compensation
- `sound_speed_profile_interp(profile_ref, out_ref, depth_ref, method="linear")`
- `absorption_loss(out_ref, f_ref=None, temperature_c=10.0, salinity_ppt=35.0, depth_m=0.0, pH=8.0)`
- `transmission_loss(out_ref, range_ref, spreading="spherical", absorption_ref=None)`
- `multipath_model(out_ref, geometry_ref, bathymetry_ref=None, sound_speed_profile_ref=None)`
- `propagation_delay(out_ref, geometry_ref, sound_speed=1500.0, path_ref=None)`

### 14) Calibration and Array Conditioning
- `sensor_calibrate(x_ref, out_ref, calibration_ref, axis_channel=0)`
- `channel_equalize(x_ref, out_ref, eq_ref, axis_channel=0)`
- `clock_drift_correct(x_ref, out_ref, fs, drift_ppm, axis=-1)`
- `phase_align_channels(x_ref, out_ref, reference_channel=0, axis_channel=0, axis_time=-1)`
- `array_geometry_validate(geometry_ref, out_ref, tolerance_m=1e-3)`

### 15) Denoising and Interference Suppression
- `spectral_subtract(x_ref, out_ref, noise_ref=None, axis=-1, floor=0.0)`
- `wiener_denoise(x_ref, out_ref, noise_ref=None, axis=-1)`
- `adaptive_line_enhancer(x_ref, out_ref, delay, filter_len, step_size, axis=-1)`
- `impulsive_noise_blank(x_ref, out_ref, threshold, refractory_samples=0, axis=-1)`
- `noise_whiten(x_ref, out_ref, method="lpc", axis=-1)`

## V2 / Advanced Methods
These are high-value extensions once V1 contracts and tests are stable.

- `synchrosqueezed_transform(...)`
  - Adaptive time-frequency reassignment for narrowband/time-varying signals.
- `nmf_decompose(...)`
  - NMF with optional sparsity, temporal smoothness, and harmonic constraints.
- `cyclostationary_scd(...)`
  - Spectral correlation density and cyclic feature extraction.
- `matched_subspace_detect(...)`
  - Detection with signal/noise subspace projection.
- `wavelet_scattering(...)`
  - Stable multiscale feature front-end for classification tasks.

## Implementation Recommendations
- Build around `numpy` + `scipy.signal` first, then optimize hotspots with `numba`.
- Keep APIs pure and deterministic; avoid hidden global state.
- Support blockwise streaming for long recordings and online processing.
- Return machine-readable status (`ok`, `warnings`, `errors`) with output refs.
- Add strict validation for shape, units, and sampling-rate compatibility.
- Add golden-vector tests with tolerance checks for each function family.

## Notes on Naming and Compatibility
- Keep old names as aliases where possible (`db` -> `db_amplitude`).
- Prefer explicit names over overloaded behavior.
- Document default conventions clearly in one place to reduce LLM prompt overhead.

## Current Implementation
This repository now includes a minimal Python MCP server with the following implemented mission-core services:

- `fftfreq`
- `fft`
- `ifft`
- `rfftfreq`
- `time_vector`
- `sample_to_time`
- `time_to_sample`
- `freq_to_bin`
- `bin_to_freq`
- `rfft`
- `irfft`
- `window_hann`
- `window_hamming`
- `window_blackman`
- `frame`
- `overlap_add`
- `spectrogram`
- `lofar_spectrogram`
- `welch_psd`
- `csd`
- `coherence`
- `spectral_peak_pick`
- `cepstrum`
- `modulation_spectrum`
- `demon_demodulate`
- `partial_track`
- `sideband_detect`
- `tonal_track`
- `order_track`
- `harmonic_grouping`
- `inharmonic_series_fit`
- `intermodulation_detect`
- `bispectrum`
- `cfar_detect`
- `energy_detect`
- `line_detect`
- `snr_estimate`
- `fir_design`
- `fir_apply`
- `iir_design`
- `iir_apply`
- `sos_apply`
- `resample_poly`
- `decimate`
- `correlate`
- `xcorr_normalized`
- `hilbert`
- `envelope`
- `instantaneous_amplitude`
- `instantaneous_phase`
- `instantaneous_frequency`
- `mean`
- `percentile`
- `rms`
- `peak`
- `peak_to_peak`
- `clip`
- `db_amplitude`

Support and workflow utilities currently implemented:
- `read_wav`
- `write_wav`
- `read_mp3`
- `write_mp3`
- `list_files`
- `write_array_literal`
- `array_head`
- `topk_rows`
- `write_text`
- `read_text`
- `scalar_to_text`

Digital filtering note:
- `fir_design` and `iir_design` accept either cutoff frequencies in Hz (`fs` provided) or normalized digital cutoff values relative to Nyquist (`fs` omitted). For example, a cutoff of `0.4` means `0.4 * Nyquist`.
- `iir_design(output="ba")` writes a `.npz` bundle and returns `b_ref` / `a_ref` fragment URIs ready for `iir_apply`.
- `iir_design(output="sos")` pairs naturally with `sos_apply` for numerically stable higher-order filtering.

Code location:
- `src/acoustic_mcp/services.py` (tool logic + validation)
- `src/acoustic_mcp/server.py` (MCP tool registration)
- `src/acoustic_mcp/refs.py` (shared file-reference I/O and metadata sidecars)

Notes:
- MP3 read/write uses `ffmpeg` on `PATH` and is included as a convenience utility, not as a calibrated undersea-acoustics data format recommendation.

## Spectrogram-Image Interop
Users can analyze spectrograms that exist only as rendered plot images (for example
`matplotlib.pyplot` exports to `png` or `jpg`) through a thin image-to-array bridge
that reuses the existing spectrogram-analysis tools rather than creating a separate
image analytics stack.

Tools:
- `read_image(in_ref, out_ref, mode="gray", dtype="float32")`
- `crop_plot_region(image_ref, out_ref, bbox=None, auto_detect=False)`
- `spectrogram_image_to_matrix(image_ref, out_ref, colormap="gray", invert=False, origin="upper", value_scale="normalized")`
- `calibrate_spectrogram_axes(x_ref, out_ref, t_min, t_max, f_min, f_max, value_min=None, value_max=None, value_units=None)`
- `summarize_spectrogram_matrix(S_ref, out_ref, axis_freq=-2, axis_time=-1, detect_lines=True, detect_peaks=True, track_tonals=True, max_peaks_per_frame=5)`

Recommended workflow:
1. Read the exported image.
2. Crop to the plotted heatmap region.
3. Convert the cropped image into a 2D matrix.
4. Attach explicit time/frequency limits.
5. Reuse existing tools such as `spectral_peak_pick`, `line_detect`, `tonal_track`, `harmonic_grouping`, and `whistle_track`.

Calibration-aware note:
- When `freq_range_hz` and `time_range_s` metadata are attached, spectrogram analyzers prefer those calibrated axes over FFT-derived bin spacing.
- For calibrated spectrogram matrices, explicit `fs` is optional for tools such as `spectral_peak_pick`, `partial_track`, `tonal_track`, `sideband_detect`, `harmonic_grouping`, `whistle_track`, `fm_sweep_detect`, and `chorus_detect`.

Important limitations:
- This path is approximate because the original spectrogram values, metadata, and dynamic range may be lost in the image export.
- `png` should be treated as the preferred input; `jpg` should be best-effort only because compression artifacts can create false lines and blur narrowband content.
- V1 should prefer manual crop boxes and manually supplied axis limits over OCR-heavy automation.

## Plot Rendering
The server can also render numeric arrays back out to image files for downstream use in
reports, UI prototypes, or quick-look diagnostics.

Tools:
- `save_spectrogram_image(S_ref, out_ref, channel=0, cmap="magma", origin="lower", colorbar=True, db_scale=True, title=None, xlabel=None, ylabel=None, dpi=150, fig_width=8.0, fig_height=4.5, vmin=None, vmax=None)`
- `save_matplotlib_plot(out_ref, plot_type, data_ref=None, x_ref=None, y_ref=None, title=None, xlabel=None, ylabel=None, cmap="viridis", origin="upper", aspect="auto", interpolation="nearest", colorbar=False, grid=False, dpi=150, fig_width=8.0, fig_height=4.5, vmin=None, vmax=None, alpha=None, s=20.0, fmt="-", marker=None, linestyle=None, color=None)`

Supported output formats:
- `png`
- `jpg`
- `jpeg`

Typical workflows:
1. Compute a spectrogram-like matrix with `spectrogram(...)` or `lofar_spectrogram(...)`.
2. Render it with `save_spectrogram_image(...)`.
3. For general line, scatter, or matrix plots, call `save_matplotlib_plot(...)` with `plot_type` set to `plot`, `scatter`, `imshow`, or `matshow`.

Run the local tests:

```bash
python3 -m unittest discover -s tests -v
```

Run the MCP server:

```bash
PYTHONPATH=src python3 -m acoustic_mcp.server
```

Connect with the MCP web console (Inspector):

1. Start the inspector:

```bash
npx @modelcontextprotocol/inspector
```

2. In the Inspector UI, add a server using `stdio` transport with:
- Command: `python3`
- Arguments: `-m acoustic_mcp.server`
- Environment: `PYTHONPATH=src`
- Working directory: this repo root

## Simple Flask Chat App (OpenAI + MCP Tools)
This repository now includes a minimal Flask chat app at `chat_app.py` that:
- reads `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `OPENAI_MODEL`
- connects to this MCP server as a remote MCP tool (`type: "mcp"`)
- lets the model call exposed `tool_*` functions during chat

### 1) Start this MCP server in streamable HTTP mode
```bash
PYTHONPATH=src MCP_TRANSPORT=streamable-http python3 -m acoustic_mcp.server
```

By default the MCP endpoint is: `http://127.0.0.1:8000/mcp`

### 2) Start the Flask chat app
```bash
export OPENAI_API_KEY="your_key"
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_MODEL="gpt-4.1-mini"
export MCP_SERVER_URL="http://127.0.0.1:8000/mcp"
export OPENAI_TOOL_MODE="auto"
export OPENAI_MAX_TOOL_ROUNDS="24"
export OPENAI_TIMEOUT_SECONDS="0"
export OPENAI_MAX_RETRIES="2"

python3 chat_app.py
```

Then open: `http://127.0.0.1:5001`

`OPENAI_TOOL_MODE` options:
- `auto` (default): try MCP tool type first; if backend only supports `function` tools, automatically fall back to a function bridge that calls this MCP server.
- `mcp`: force native MCP tool type.
- `function`: force function-bridge mode.

`OPENAI_MAX_TOOL_ROUNDS`:
- default: `24`
- applies to `function` tool mode (including `auto` after fallback)
- a "round" means one model response that requests one or more tool calls, followed by executing those tool calls and returning their results to the model
- increase this for long multi-step workflows that need many sequential tool-use iterations

`OPENAI_TIMEOUT_SECONDS`:
- optional override for the OpenAI client request timeout
- set to `0` or `none` to disable the client timeout
- useful for long-running model responses or slow local OpenAI-compatible backends
- if a timeout occurs, the Flask app returns an explicit timeout error to the UI

`OPENAI_MAX_RETRIES`:
- default: `2`
- controls automatic retries in the OpenAI client for transient failures

Compatibility note:
- The Flask app does not rely on `previous_response_id` so it works with OpenAI-compatible backends (for example llama.cpp) that do not implement that field.
- By default, only user turns are sent back in request history for maximum compatibility (`OPENAI_INCLUDE_ASSISTANT_HISTORY=0`). Set `OPENAI_INCLUDE_ASSISTANT_HISTORY=1` if your backend supports assistant-turn inputs reliably.
- In function-bridge mode, if MCP tools write answer text (for example via `scalar_to_text` or `write_text`), the chat app reads that text artifact and feeds it back into the model context so final replies can use file-based analysis outputs.
