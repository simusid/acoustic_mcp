# OVERVIEW Prompt
Analyze an unknown WAV recording using the connected `acoustic_mcp` tools.

Inputs:
- WAV file: `{input_wav_path}`
- Working directory: `{working_dir}`

Goal:
Choose the single best-supported preliminary classification:
1. Mostly noise or undetermined
2. Marine sounds likely present
3. Man-made sounds likely present

Rules:
- Be conservative.
- Use only the tools needed to support the conclusion.
- Every conclusion must be backed by evidence from tool outputs.
- Prefer class 1 if evidence is weak, mixed, or ambiguous.
- Do not make species-level claims.
- Treat `bioacoustic_class_summary` as supporting evidence only.
- Do not use `spl` unless metadata clearly supports pressure units.
- Convert file paths to `file://` URIs before MCP calls.
- Write all artifacts into `{working_dir}`.

Workflow:
1. Use `wav_sample_rate` and `read_wav`.
2. Record sample rate, duration, and channels.
3. Run a basic sanity check with:
   - `rms`
   - `peak`
   - `peak_to_peak`
   - `noise_floor_estimate`
   - `snr_estimate`
4. Build a compact spectral evidence set with:
   - `welch_psd`
   - `spectrogram`
   - `lofar_spectrogram`
5. Based on the initial inspection, run only the relevant branch:

Impulsive / biologic transient branch:
- `click_detect`
- `pulse_train_detect`
- `transient_call_segment`
- `biologic_periodicity`

Tonal / contour / chorus biologic branch:
- `whistle_track`
- `fm_sweep_detect`
- `chorus_detect`

Persistent tonal / machinery branch:
- `line_detect`
- `spectral_peak_pick`
- `tonal_track`
- `harmonic_grouping`
- `sideband_detect`
- `intermodulation_detect`

Modulated / ping / active-like branch:
- `demon_demodulate`
- `modulation_spectrum`
- `ringdown_ping_detect`
- `soi_detect`

Optional:
- `bioacoustic_class_summary`

Interpretation guidance:
- Favor class 2 for biologic-style evidence such as pulse trains, clicks, whistles, FM sweeps, chorusing, or biologically plausible periodicity.
- Favor class 3 for persistent narrowband tonals, harmonic machinery structure, sidebands, intermodulation, modulation evidence, ringdown pings, SOI-like ping clusters, or other engineered patterns.
- Favor class 1 for stationary noise, low-information content, weak detector returns, or unresolved ambiguity.

Use `array_head` and `topk_rows` to summarize tables instead of dumping raw outputs.

Write `{working_dir}/preliminary_analysis.md` with these sections:

# Preliminary WAV Analysis

## Final Classification
- Primary class: 1, 2, or 3
- Short label
- Confidence: low, medium, or high

## Recording Summary

## Evidence For Marine Sounds

## Evidence For Man-Made Sounds

## Evidence For Noise / Undetermined

## Tool Results Used

## Conclusion

## Caveats

Requirements for the report:
- Be concise and evidence-based.
- Include numeric details when available: counts, durations, frequency ranges, bandwidths, periodicities, line counts, sideband spacing, modulation rates, or ping counts.
- If the result is mixed, still choose one primary class and mention the secondary possibility.

