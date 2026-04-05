# Acoustic MCP API Specification (v1.0.0-draft)

Implementation-focused contract for MCP tools in this repository.

## 1) Scope
This spec defines:
- tool naming and signatures
- shared input/output schema conventions
- validation and error behavior
- prioritized implementation phases

This spec does not define transport internals of MCP itself.

## 2) Design Goals
- Deterministic DSP behavior
- File-reference I/O to keep LLM context small
- Strict validation and clear error reporting
- Consistent multichannel and axis handling

## 3) Naming and Signature Rules
- DSP functions use snake_case tool names.
- Array references end with `_ref`.
- Required output reference is always `out_ref`.
- Time axis defaults to `axis=-1`.
- Sample rate is `fs` (Hz).
- Enum values are lowercase strings.

Examples:
- `rfft(x_ref, out_ref, n=None, axis=-1, norm="backward")`
- `stft(x_ref, out_ref, fs, frame_len, hop_len, n_fft=None, window="hann")`

## 4) Shared Data Contracts

### 4.1 ArrayRef
`*_ref` values are URI strings, typically:
- `file:///abs/path/data.npy`
- `file:///abs/path/data.npz#key`
- `file:///abs/path/data.zarr`

Writers must create parent directories if missing.

### 4.2 Metadata Sidecar
For each written output array, write a sidecar at:
- `<output_path>.meta.json`

Minimum sidecar fields:
```json
{
  "fs": 16000,
  "shape": [2, 48000],
  "dtype": "float32",
  "axis_time": -1,
  "units": "normalized",
  "channels": ["ch0", "ch1"],
  "tool": "stft",
  "version": "1.0.0-draft"
}
```

### 4.3 Standard Tool Result
All tools return:
```json
{
  "ok": true,
  "out_ref": "file:///abs/path/out.npy",
  "meta_ref": "file:///abs/path/out.npy.meta.json",
  "warnings": []
}
```

### 4.4 TextRef Outputs
Tools may also write UTF-8 text artifacts (for example final analysis answers) to:
- `file:///abs/path/answer.txt`
- `file:///abs/path/answer.md`

These outputs still return the standard result shape with `out_ref` and `meta_ref`.

Failure return:
```json
{
  "ok": false,
  "error": {
    "code": "E_PARAM_RANGE",
    "message": "frame_len must be >= 1",
    "details": {"frame_len": 0}
  }
}
```

## 5) Common Validation Rules
- `x_ref`, `y_ref`, `h_ref`, `out_ref` must be absolute `file://` URIs.
- Numeric arrays must be finite unless tool explicitly supports NaN/Inf.
- `fs > 0`.
- `frame_len >= 1`, `hop_len >= 1`, `hop_len <= frame_len`.
- `n_fft >= frame_len` when both are given.
- Axis must resolve to a valid dimension.
- Multichannel inputs must align on non-time axes where required.

## 6) Error Codes
- `E_REF_NOT_FOUND`: input reference does not exist
- `E_REF_INVALID`: unsupported URI or format
- `E_REF_WRITE`: cannot write output
- `E_DTYPE_UNSUPPORTED`: unsupported dtype
- `E_SHAPE_MISMATCH`: incompatible shapes
- `E_AXIS_INVALID`: invalid axis for input rank
- `E_PARAM_MISSING`: required parameter missing
- `E_PARAM_RANGE`: parameter outside supported range
- `E_FS_MISMATCH`: sample rates incompatible
- `E_INTERNAL`: unhandled internal failure

## 7) Defaults
- `dtype_out`: preserve input dtype unless noted; complex outputs use `complex64` when input is `float32`, else `complex128`.
- `norm`: `"backward"` for FFT APIs.
- `window`: `"hann"` for frame-based spectral methods.
- `center`: `true` for STFT/ISTFT unless disabled.

## 8) Tool Set

## 8.1 P0 (Implement First)
These tools are required for initial usable acoustic workflows.

### FFT / Spectral
1. `rfft`
2. `irfft`
3. `fftfreq`
4. `stft`
5. `istft`
6. `welch_psd`
7. `spectrogram`

### Framing / Windows
8. `window_hann`
9. `frame`
10. `overlap_add`

### Filtering / Resampling
11. `fir_apply`
12. `iir_apply`
13. `fir_design`
14. `iir_design`
15. `sos_apply`
16. `resample_poly`
17. `decimate`

Notes:
- `fir_design` and `iir_design` accept cutoff values in Hz when `fs` is provided.
- If `fs` is omitted, cutoff is interpreted as normalized digital frequency relative to Nyquist, so `0.4` means `0.4 * Nyquist`.
- `iir_design(output="ba")` writes an `.npz` bundle and returns `b_ref` / `a_ref` fragment URIs for `iir_apply`.

### Levels / Metrics
15. `rms`
16. `peak`
17. `db_amplitude`
18. `spl`

### Features
19. `log_mel_spectrogram`
20. `mfcc`

### Delay / Acoustics
21. `gcc_phat`
22. `rt60`

### Utility / Interop
23. `write_text`
24. `read_text`
25. `scalar_to_text`

## 8.2 P1 (Second Wave)
1. `coherence`
2. `csd`
3. `a_weighting_filter`
4. `c_weighting_filter`
5. `apply_weighting`
6. `octave_band_levels`
7. `onset_detection`
8. `deconvolve_ir`
9. `clarity_c50`
10. `clarity_c80`
11. `drr`

## 8.2.1 Planned Noise Characterization (TODO)
1. `band_noise_levels`
2. `ambient_noise_summary`

## 8.3 Image-Derived Spectrogram Interop
These tools are intended for cases where users only have a rendered spectrogram image
exported from plotting software such as `matplotlib.pyplot` rather than the original
numeric STFT/LOFAR matrix. They are explicitly approximate and should not be treated
as equivalent to analysis of the original signal or original spectrogram tensor.

1. `read_image`
2. `crop_plot_region`
3. `spectrogram_image_to_matrix`
4. `calibrate_spectrogram_axes`
5. `summarize_spectrogram_matrix`

Optional follow-ons:
6. `extract_colorbar_scale`
7. `detect_plot_bbox`
8. `resample_image_matrix`
9. `binarize_spectrogram_image`
10. `estimate_spectrogram_quality`

## 8.4 Plot Rendering Utilities
These tools render numeric arrays out to image files for inspection, handoff, or
reporting workflows.

1. `save_matplotlib_plot`
2. `save_spectrogram_image`

## 9) Per-Tool Contracts (P0)

### 9.1 `rfft`
Request:
```json
{
  "x_ref": "file:///abs/path/x.npy",
  "out_ref": "file:///abs/path/X.npy",
  "n": null,
  "axis": -1,
  "norm": "backward"
}
```
Rules:
- Input must be real-valued.
- Output shape is input with transformed axis length `floor(n/2)+1` (or from input length if `n=null`).

### 9.2 `irfft`
Request:
```json
{
  "X_ref": "file:///abs/path/X.npy",
  "out_ref": "file:///abs/path/x.npy",
  "n": null,
  "axis": -1,
  "norm": "backward"
}
```
Rules:
- Input must be complex.
- If `n` omitted, infer from spectrum length.

### 9.3 `fftfreq`
Request:
```json
{"n": 1024, "fs": 16000}
```
Response:
```json
{"ok": true, "freq_hz": [0.0, 15.625]}
```
Note: For large `n`, implementation may optionally support `out_ref`.

### 9.4 `window_hann`
Request:
```json
{"n": 1024, "periodic": false, "out_ref": "file:///abs/path/w.npy"}
```
Rules:
- Output is real vector length `n`.

### 9.4.1 `noise_floor_estimate`
Request:
```json
{
  "x_ref": "file:///abs/path/x.npy",
  "out_ref": "file:///abs/path/noise_floor.npy",
  "axis": -1,
  "method": "median",
  "percentile": 25.0,
  "keepdims": false
}
```
Rules:
- `method` must be `median` or `percentile`.
- Estimation is performed on magnitude values (`abs(x)` for complex inputs).
- When `method="median"`, the effective percentile is 50.

### 9.5 `frame`
Request:
```json
{
  "x_ref": "file:///abs/path/x.npy",
  "out_ref": "file:///abs/path/frames.npy",
  "frame_len": 1024,
  "hop_len": 256,
  "axis": -1,
  "pad": false,
  "pad_mode": "constant"
}
```
Rules:
- Output adds frame axis before sample-within-frame axis.
- Output shape example (mono): `(n_frames, frame_len)`.

### 9.6 `overlap_add`
Request:
```json
{
  "frames_ref": "file:///abs/path/frames.npy",
  "out_ref": "file:///abs/path/y.npy",
  "hop_len": 256,
  "axis_frame": -2,
  "axis_sample": -1,
  "length": null
}
```
Rules:
- Reconstructs time signal from frames.
- If `length` is provided, trim/pad to exact length.

### 9.7 `stft`
Request:
```json
{
  "x_ref": "file:///abs/path/x.npy",
  "out_ref": "file:///abs/path/S.npy",
  "fs": 16000,
  "frame_len": 1024,
  "hop_len": 256,
  "n_fft": 1024,
  "window": "hann",
  "center": true,
  "pad_mode": "reflect"
}
```
Rules:
- Output shape (mono) is `(n_frames, n_fft/2+1)` complex.
- Include `freqs_hz_ref` and `times_s_ref` in response when requested.

### 9.8 `istft`
Request:
```json
{
  "X_ref": "file:///abs/path/S.npy",
  "out_ref": "file:///abs/path/x_hat.npy",
  "fs": 16000,
  "frame_len": 1024,
  "hop_len": 256,
  "n_fft": 1024,
  "window": "hann",
  "center": true,
  "length": null
}
```
Rules:
- Must perform window-sum normalization.
- `istft(stft(x))` should match input within tolerance.

### 9.9 `spectrogram`
Request:
```json
{
  "x_ref": "file:///abs/path/x.npy",
  "out_ref": "file:///abs/path/P.npy",
  "fs": 16000,
  "frame_len": 1024,
  "hop_len": 256,
  "n_fft": 1024,
  "window": "hann",
  "power": 2.0
}
```
Rules:
- `power=1.0` magnitude, `power=2.0` power.

### 9.10 `welch_psd`
Request:
```json
{
  "x_ref": "file:///abs/path/x.npy",
  "out_ref": "file:///abs/path/psd.npy",
  "fs": 16000,
  "nperseg": 1024,
  "noverlap": 512,
  "window": "hann",
  "scaling": "density"
}
```
Rules:
- `scaling` enum: `density|spectrum`.

### 9.11 `fir_apply`
Request:
```json
{
  "x_ref": "file:///abs/path/x.npy",
  "h_ref": "file:///abs/path/h.npy",
  "out_ref": "file:///abs/path/y.npy",
  "mode": "same"
}
```
Rules:
- `mode` enum: `full|same|valid`.

### 9.12 `iir_apply`
Request:
```json
{
  "x_ref": "file:///abs/path/x.npy",
  "b_ref": "file:///abs/path/b.npy",
  "a_ref": "file:///abs/path/a.npy",
  "out_ref": "file:///abs/path/y.npy",
  "axis": -1,
  "zi_ref": null
}
```
Rules:
- `a[0]` must be non-zero.
- If `zi_ref` supplied, return `zf_ref`.

### 9.13 `resample_poly`
Request:
```json
{
  "x_ref": "file:///abs/path/x.npy",
  "out_ref": "file:///abs/path/y.npy",
  "up": 3,
  "down": 2,
  "axis": -1,
  "window": ["kaiser", 5.0]
}
```
Rules:
- `up >= 1`, `down >= 1`.
- Simplify by gcd internally.

### 9.14 `decimate`
Request:
```json
{
  "x_ref": "file:///abs/path/x.npy",
  "out_ref": "file:///abs/path/y.npy",
  "factor": 4,
  "axis": -1,
  "ftype": "iir",
  "zero_phase": true
}
```
Rules:
- `factor >= 2`.
- `ftype` enum: `iir|fir`.

### 9.15 `rms`
Request:
```json
{
  "x_ref": "file:///abs/path/x.npy",
  "out_ref": "file:///abs/path/rms.npy",
  "axis": -1,
  "keepdims": false
}
```

### 9.16 `peak`
Request:
```json
{
  "x_ref": "file:///abs/path/x.npy",
  "out_ref": "file:///abs/path/peak.npy",
  "axis": -1,
  "keepdims": false
}
```

### 9.17 `db_amplitude`
Request:
```json
{
  "x_ref": "file:///abs/path/x.npy",
  "out_ref": "file:///abs/path/db.npy",
  "ref": 1.0,
  "amin": 1e-12
}
```
Rules:
- Uses `20 * log10(max(abs(x), amin) / ref)`.

### 9.18 `spl`
Request:
```json
{
  "x_ref": "file:///abs/path/x.npy",
  "out_ref": "file:///abs/path/spl.npy",
  "ref_pa": 2e-5,
  "axis": -1,
  "weighting": "Z"
}
```
Rules:
- SPL is RMS-based unless `mode` is added later.
- `weighting` enum: `A|C|Z`.

### 9.19 `log_mel_spectrogram`
Request:
```json
{
  "x_ref": "file:///abs/path/x.npy",
  "out_ref": "file:///abs/path/logmel.npy",
  "fs": 16000,
  "n_mels": 64,
  "frame_len": 1024,
  "hop_len": 256,
  "fmin": 0.0,
  "fmax": null
}
```
Rules:
- Uses power spectrogram, mel projection, then log compression.

### 9.20 `mfcc`
Request:
```json
{
  "x_ref": "file:///abs/path/x.npy",
  "out_ref": "file:///abs/path/mfcc.npy",
  "fs": 16000,
  "n_mfcc": 13,
  "n_mels": 40,
  "frame_len": 1024,
  "hop_len": 256,
  "fmin": 0.0,
  "fmax": null,
  "lifter": 0
}
```
Rules:
- DCT type-II, ortho norm.

### 9.21 `gcc_phat`
Request:
```json
{
  "x_ref": "file:///abs/path/x1.npy",
  "y_ref": "file:///abs/path/x2.npy",
  "out_ref": "file:///abs/path/gcc.npy",
  "fs": 16000,
  "max_tau": null,
  "interp": 1
}
```
Response additions:
```json
{
  "tau_seconds": -0.000375,
  "peak_index": 123
}
```

### 9.22 `rt60`
Request:
```json
{
  "ir_ref": "file:///abs/path/ir.npy",
  "out_ref": "file:///abs/path/rt60.json",
  "fs": 48000,
  "method": "schroeder",
  "bands": null
}
```
Rules:
- Return broadband RT60 plus optional banded values.
- If dynamic range is insufficient, return warning and partial estimate.

### 9.23 `read_image`
Request:
```json
{
  "in_ref": "file:///abs/path/spec.png",
  "out_ref": "file:///abs/path/spec_image.npy",
  "mode": "gray",
  "dtype": "float32"
}
```
Rules:
- Supported inputs: `png|jpg|jpeg`.
- `mode` enum: `gray|rgb`.
- `gray` writes a 2D array shaped `(rows, cols)`.
- `rgb` writes a 3D array shaped `(rows, cols, 3)`.
- Pixel values are normalized to `[0, 1]`.
- Metadata should include `height_px`, `width_px`, and `image_mode`.

### 9.24 `crop_plot_region`
Request:
```json
{
  "image_ref": "file:///abs/path/spec_image.npy",
  "out_ref": "file:///abs/path/spec_plot.npy",
  "bbox": [120, 40, 980, 700],
  "auto_detect": false
}
```
Rules:
- `bbox` order is `[left, top, right, bottom]` in pixel coordinates.
- If `bbox` is omitted and `auto_detect=true`, implementation may attempt to detect the
  dominant heatmap region, but V1 workflows should prefer explicit crop boxes.
- Crop coordinates are clipped to image bounds.
- Output preserves input dtype and color mode.

### 9.25 `spectrogram_image_to_matrix`
Request:
```json
{
  "image_ref": "file:///abs/path/spec_plot.npy",
  "out_ref": "file:///abs/path/spec_matrix.npy",
  "colormap": "gray",
  "invert": false,
  "origin": "upper",
  "value_scale": "normalized"
}
```
Rules:
- Converts a cropped image into a 2D spectrogram-like matrix suitable for existing
  tools such as `spectral_peak_pick`, `line_detect`, `tonal_track`,
  `harmonic_grouping`, and `whistle_track`.
- `colormap` enum for V1: `gray|viridis|plasma|inferno|magma`.
- `origin` enum: `upper|lower`.
- `value_scale="normalized"` writes unitless intensity values in `[0, 1]`.
- Metadata should mark `axis_freq=-2`, `axis_time=-1`, and retain image-origin info.

### 9.26 `calibrate_spectrogram_axes`
Request:
```json
{
  "x_ref": "file:///abs/path/spec_matrix.npy",
  "out_ref": "file:///abs/path/spec_matrix_cal.npy",
  "t_min": 0.0,
  "t_max": 30.0,
  "f_min": 0.0,
  "f_max": 5000.0,
  "value_min": -120.0,
  "value_max": 0.0,
  "value_units": "dB"
}
```
Rules:
- Copies the matrix to `out_ref` and writes enriched axis/value metadata.
- `t_max > t_min` and `f_max > f_min`.
- If `value_min/value_max` are omitted, the matrix remains unitless normalized intensity.
- V1 assumes axis limits are provided explicitly by the caller rather than inferred by OCR.
- Frequency-aware spectrogram analyzers should prefer calibrated `freq_range_hz`
  and `time_range_s` metadata over FFT-derived bin spacing when present.

### 9.27 `summarize_spectrogram_matrix`
Request:
```json
{
  "S_ref": "file:///abs/path/spec_matrix_cal.npy",
  "out_ref": "file:///abs/path/spec_summary.md",
  "axis_freq": -2,
  "axis_time": -1,
  "detect_lines": true,
  "detect_peaks": true,
  "track_tonals": true,
  "max_peaks_per_frame": 5
}
```
Rules:
- Writes a text or markdown artifact summarizing dominant peaks, persistent lines,
  tonal structure, and major caveats.
- Intended as a convenience wrapper over existing spectrogram-analysis tools.
- Response uses the standard text-artifact result shape from Section 4.4.
- If image quality is low or JPEG artifacts are detected, return warnings.

### 9.28 `save_matplotlib_plot`
Request:
```json
{
  "out_ref": "file:///abs/path/plot.png",
  "plot_type": "plot",
  "x_ref": "file:///abs/path/x.npy",
  "y_ref": "file:///abs/path/y.npy",
  "title": "Example",
  "xlabel": "Time (s)",
  "ylabel": "Amplitude",
  "dpi": 150
}
```
Rules:
- `out_ref` must end with `png|jpg|jpeg`.
- `plot_type` enum: `plot|scatter|imshow|matshow`.
- `plot` and `scatter` accept `y_ref` or `data_ref`; `x_ref` is optional.
- `imshow` and `matshow` require a 2D `data_ref`.
- Metadata should include image size, mime type, dpi, and `plot_type`.

### 9.29 `save_spectrogram_image`
Request:
```json
{
  "S_ref": "file:///abs/path/spec.npy",
  "out_ref": "file:///abs/path/spec.png",
  "channel": 0,
  "cmap": "magma",
  "origin": "lower",
  "colorbar": true,
  "db_scale": true,
  "dpi": 150
}
```
Rules:
- `S_ref` must resolve to a spectrogram-like matrix with frequency/time on the last two axes.
- If one extra non-frequency axis is present, `channel` selects which slice to render.
- When metadata provides calibrated frequency/time ranges, the renderer should prefer those axes for labeling and extent.
- `db_scale=true` should convert non-dB spectrogram values to a dB display scale for rendering only.

## 10) Numeric Tolerances (Acceptance Tests)
- `irfft(rfft(x))` max abs error <= `1e-6` for `float32`, `1e-12` for `float64`.
- `istft(stft(x))` SNR >= `60 dB` for default Hann 75% overlap.
- `resample_poly` length equals `ceil(len(x)*up/down)` or documented equivalent.
- `db_amplitude` matches analytical expression within `1e-6`.

## 11) Recommended Python Implementation Targets
- Python 3.12+
- `numpy`
- `scipy` (`scipy.signal`, `scipy.fft`, `scipy.stats`)
- Optional later: `numba`, `librosa` (feature parity checks only)

## 12) Implementation Order
1. Shared I/O and metadata utilities
2. FFT/window/frame primitives
3. STFT/ISTFT/spectrogram/PSD
4. Filtering/resampling
5. Levels/features
6. Acoustic specialty tools (`gcc_phat`, `rt60`)
7. P1 expansion
8. Image-derived spectrogram interop and plot rendering
