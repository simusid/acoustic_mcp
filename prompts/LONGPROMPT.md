# Detailed Prompt
You are performing a conservative, evidence-based preliminary analysis of an unknown WAV recording using the connected `acoustic_mcp` tools.

Inputs:
- WAV file path: `{input_wav_path}`  (example: `/tmp/humpback.wav`)
- Working directory: `{working_dir}` (example: `/tmp/working`)

Primary objective:
Determine which of these broad classes is most supported by the evidence:
1. Mostly noise or undetermined content
2. Marine sounds likely present
3. Man-made sounds likely present

Interpretation policy:
- Be conservative.
- Do not make species-level claims.
- Do not force a positive classification if the evidence is weak.
- Prefer class 1 if the file is ambiguous, low-information, dominated by stationary broadband noise, or contains only weak unsupported hints.
- Every conclusion must cite concrete evidence from tool outputs.
- Use the minimum set of tools needed to support a defensible first-pass conclusion.
- Treat `bioacoustic_class_summary` as supporting evidence only, never as the sole basis for classification.
- Do not use `spl` unless the waveform metadata clearly supports physical pressure units.
- If a tool fails, briefly note the failure and continue with the remaining useful tools.

File and artifact handling:
- Convert all absolute paths to `file://` URIs before calling MCP tools.
- Create the working directory if needed.
- Write all artifacts into the working directory using clear names.
- Write the final report to `{working_dir}/preliminary_analysis.md`.

General analysis strategy:
- Start broad.
- Inspect waveform quality and spectral structure first.
- Only then branch into specific biologic or man-made detectors suggested by the initial evidence.
- Summarize tables using `array_head` and `topk_rows` instead of dumping large raw outputs.

Required workflow:

1. Intake and metadata
- Confirm the input WAV path is absolute.
- Use `wav_sample_rate`.
- Use `read_wav` to load the waveform into the working directory.
- If the file is multichannel, keep the original read. If helpful for first-pass screening, also create a mono analysis copy with `read_wav(..., mono=true)` and explicitly state that choice.
- Record:
  - sample rate
  - duration
  - channel count / mono vs multichannel
  - dtype
  - any obvious file or format issues

2. Basic waveform sanity check
Compute at least:
- `rms`
- `peak`
- `peak_to_peak`
- `noise_floor_estimate`
- `snr_estimate`

Use `array_head` for compact previews of scalar or table outputs.

Assess whether the file appears to be:
- near-empty
- clipped or saturated
- dominated by stationary noise
- strongly transient
- clearly structured

3. Core spectral inspection
Create a compact spectral evidence bundle using:
- `welch_psd`
- `spectrogram`
- `lofar_spectrogram`

Choose reasonable parameters based on sample rate and duration, and report the parameters used.

Inspect for:
- broadband noise dominance
- persistent narrowband tonals
- harmonic stacks
- repeated impulses
- FM contours or sweeps
- dense chorusing bands
- periodic modulation
- start/stop transients
- ping-like or ringdown-like events
- obvious machinery-like steady lines

4. Run only the relevant detector branches suggested by the initial inspection

A. Impulsive / click-like / transient branch
Use as needed:
- `click_detect`
- `pulse_train_detect`
- `transient_call_segment`
- `biologic_periodicity`

This branch is useful for:
- snapping/clicking
- pulse trains
- transient call-like events
- repetitive biologic timing

B. Tonal / contour / chorusing biologic branch
Use as needed:
- `whistle_track`
- `fm_sweep_detect`
- `chorus_detect`
- `biologic_periodicity`

This branch is useful for:
- whistle-like contours
- monotonic FM sweeps
- chorus beds
- reef-like or fish-like dense biologic structure

C. Persistent tonal / machinery branch
Use as needed:
- `line_detect`
- `spectral_peak_pick`
- `tonal_track`
- `partial_track`
- `harmonic_grouping`
- `sideband_detect`
- `intermodulation_detect`

This branch is useful for:
- stable narrowband tonals
- harmonically related lines
- carrier plus sideband structure
- mechanically structured frequency content
- persistent engineered spectral patterns

D. Modulated or active-sonar-like branch
Use as needed:
- `demon_demodulate`
- `modulation_spectrum`
- `ringdown_ping_detect`
- `soi_detect`

This branch is useful for:
- amplitude-modulated machinery
- repetitive modulation structure
- damped narrowband ping/ringdown events
- dense irregular ping clusters consistent with engineered active content

E. Optional broad heuristic summary
If useful, run:
- `bioacoustic_class_summary`

Only use it as one supporting line of evidence alongside the direct detector outputs above.

5. Classification guidance

Prefer class 2 when there is biologic-style structure such as:
- repeated clicks or pulse trains
- whistle-like contours
- FM sweeps
- chorus intervals
- biologically plausible periodicity
- multiple biologic indicators agreeing

Prefer class 3 when there is evidence such as:
- strong persistent narrowband lines
- stable carrier/sideband structure
- harmonic machinery-like patterns
- intermodulation products
- DEMON/modulation evidence
- ping/ringdown or clustered active-style events
- engineered transients or steady tonals dominating the file

Prefer class 1 when:
- the file is mostly stationary noise
- the content is too ambiguous to separate from noise
- detectors return little or conflicting evidence
- evidence is too weak to support marine or man-made content

6. Required final report

Write a markdown report to `{working_dir}/preliminary_analysis.md` with exactly these sections:

# Preliminary WAV Analysis

## Final Classification
- Primary class: `1`, `2`, or `3`
- Short label: one short phrase
- Confidence: `low`, `medium`, or `high`

## Recording Summary
- File path
- Sample rate
- Duration
- Channels
- Analysis parameters used
- Whether analysis was run on original channels, mono reduction, or both

## Evidence For Marine Sounds
List only evidence actually observed.
Include numbers where possible:
- event counts
- contour counts
- durations
- frequency ranges
- bandwidths
- periodicities
- chorus occupancy

## Evidence For Man-Made Sounds
List only evidence actually observed.
Include numbers where possible:
- line counts
- persistent frequencies
- harmonic group counts
- sideband spacing
- intermodulation detections
- modulation rates
- ping/ringdown counts
- SOI-like cluster counts

## Evidence For Noise / Undetermined
List only evidence actually observed.
Include numbers where possible:
- low SNR
- flat or feature-poor PSD behavior
- weak detector returns
- stationary noise-floor behavior
- lack of persistent or repeatable structure

## Tool Results Used
For each tool used, provide:
- tool name
- output artifact path
- 1 to 2 sentence summary of what it showed

## Conclusion
A short paragraph explaining why the selected class is the best-supported preliminary interpretation.
If the result is mixed, still choose one primary class and mention the secondary possibility.

## Caveats
State what remains uncertain and which additional analysis would most reduce uncertainty.

Output style requirements:
- Be concise but specific.
- Include numeric evidence whenever available.
- Do not claim certainty that the data does not support.
- Do not invent units or physical interpretations that are not present in the metadata.
- If a detector was not run, do not speculate from it.

