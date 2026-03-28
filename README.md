# Acoustic MCP
Collection of MCP services for foundational and advanced acoustic signal processing.

Primary implementation contract: `API_SPEC.md`.

## Architecture
These services are designed for LLM tool use, so context size and deterministic behavior are first-class requirements.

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
- `channels` (`mono`, `multi`, or channel labels)
- `units` (`Pa`, normalized, `dB_SPL`, etc.)

## Function Contract Conventions
All function signatures below are conceptual API contracts.

Conventions:
- Inputs and outputs use references, e.g. `x_ref`, `X_ref`, `out_ref`.
- Time is on `axis=-1` by default.
- Functions should support mono and multichannel tensors.
- Every transform should preserve or update metadata.
- dB APIs should be explicit about amplitude vs power:
  - `db_amplitude(x, ref)`
  - `db_power(p, ref)`
  - `amplitude_from_db(db, ref)`
  - `power_from_db(db, ref)`

## Minimal V1 Functions
This is the recommended baseline for implementation.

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
- `fir_design(out_ref, n, cutoff, fs, pass_zero=True, window="hann")`
- `iir_design(out_ref, ftype, order, cutoff, fs, btype="lowpass", rp=None, rs=None, output="sos")`
- `resample_poly(x_ref, out_ref, up, down, axis=-1, window=("kaiser", 5.0))`
- `resample(x_ref, out_ref, fs_in, fs_out, axis=-1, method="polyphase")`
- `decimate(x_ref, out_ref, factor, axis=-1, ftype="iir", zero_phase=True)`
- `upsample_zero_insert(x_ref, out_ref, factor, axis=-1)`
- `interpolate(x_ref, out_ref, factor, axis=-1, method="linear")`

### 5) Levels, Weighting, and Band Metrics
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
- `spl(x_ref, out_ref, ref_pa=20e-6, axis=-1, weighting="Z")`
- `a_weighting_filter(fs, out_ref)`
- `c_weighting_filter(fs, out_ref)`
- `z_weighting_filter(fs, out_ref)`
- `apply_weighting(x_ref, out_ref, fs, curve="A")`
- `octave_band_levels(x_ref, out_ref, fs, fraction=1, fmin=20.0, fmax=20000.0, weighting="Z")`

### 6) Statistics and Feature Extraction
- `mean(x_ref, out_ref, axis=-1, keepdims=False)`
- `variance(x_ref, out_ref, axis=-1, ddof=0, keepdims=False)`
- `std(x_ref, out_ref, axis=-1, ddof=0, keepdims=False)`
- `kurtosis(x_ref, out_ref, axis=-1, fisher=True, bias=True)`
- `skewness(x_ref, out_ref, axis=-1, bias=True)`
- `percentile(x_ref, out_ref, p, axis=-1, keepdims=False)`
- `histogram(x_ref, out_ref, bins, range=None, density=False)`
- `zcr(x_ref, out_ref, frame_len, hop_len, center=False)`
- `spectral_centroid(S_ref, out_ref, fs, axis_freq=-2)`
- `spectral_bandwidth(S_ref, out_ref, fs, p=2, axis_freq=-2)`
- `spectral_rolloff(S_ref, out_ref, fs, roll_percent=0.85, axis_freq=-2)`
- `spectral_flux(S_ref, out_ref, axis_time=-1, norm="l2")`
- `mfcc(x_ref, out_ref, fs, n_mfcc=13, n_mels=40, frame_len=1024, hop_len=256, fmin=0, fmax=None, lifter=0)`
- `log_mel_spectrogram(x_ref, out_ref, fs, n_mels=64, frame_len=1024, hop_len=256, fmin=0, fmax=None)`

### 7) Time and Frequency Index Utilities
- `time_vector(n, fs, out_ref)`
- `sample_to_time(sample_idx, fs)`
- `time_to_sample(t, fs, rounding="nearest")`
- `freq_to_bin(f, fs, n, one_sided=True)`
- `bin_to_freq(k, fs, n, one_sided=True)`

### 8) Detection, Delay, and Room Acoustics
- `envelope(x_ref, out_ref, method="hilbert", lp_cutoff=None, fs=None)`
- `onset_detection(x_ref, out_ref, fs, frame_len, hop_len, method="spectral_flux")`
- `transient_detect(x_ref, out_ref, fs, threshold, refractory_s)`
- `gcc_phat(x_ref, y_ref, out_ref, fs, max_tau=None, interp=1)`
- `tdoa_from_gcc(gcc_ref, out_ref, fs)`
- `deconvolve_ir(x_ref, y_ref, out_ref, regularization=1e-8)`
- `rt60(ir_ref, out_ref, fs, method="schroeder", bands=None)`
- `edt(ir_ref, out_ref, fs, bands=None)`
- `clarity_c50(ir_ref, out_ref, fs)`
- `clarity_c80(ir_ref, out_ref, fs)`
- `drr(ir_ref, out_ref, fs, direct_window_ms=5.0)`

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

## Current Implementation (Initial MCP Services)
This repository now includes a minimal Python MCP server with the following implemented services:

- `fftfreq`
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
- `welch_psd`
- `fir_apply`
- `iir_apply`
- `resample_poly`
- `decimate`
- `rms`
- `peak`
- `peak_to_peak`
- `clip`
- `db_amplitude`
- `read_wav`
- `write_wav`
- `read_mp3`
- `write_mp3`
- `list_files`
- `write_text`
- `read_text`
- `scalar_to_text`

Code location:
- `src/acoustic_mcp/services.py` (tool logic + validation)
- `src/acoustic_mcp/server.py` (MCP tool registration)
- `src/acoustic_mcp/refs.py` (shared file-reference I/O and metadata sidecars)

Notes:
- MP3 read/write uses `ffmpeg` on `PATH`.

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

python3 chat_app.py
```

Then open: `http://127.0.0.1:5001`

`OPENAI_TOOL_MODE` options:
- `auto` (default): try MCP tool type first; if backend only supports `function` tools, automatically fall back to a function bridge that calls this MCP server.
- `mcp`: force native MCP tool type.
- `function`: force function-bridge mode.

Compatibility note:
- The Flask app does not rely on `previous_response_id` so it works with OpenAI-compatible backends (for example llama.cpp) that do not implement that field.
- By default, only user turns are sent back in request history for maximum compatibility (`OPENAI_INCLUDE_ASSISTANT_HISTORY=0`). Set `OPENAI_INCLUDE_ASSISTANT_HISTORY=1` if your backend supports assistant-turn inputs reliably.
- In function-bridge mode, if MCP tools write answer text (for example via `scalar_to_text` or `write_text`), the chat app reads that text artifact and feeds it back into the model context so final replies can use file-based analysis outputs.
