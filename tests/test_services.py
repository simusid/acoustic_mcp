from __future__ import annotations

import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import signal as spsig

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from acoustic_mcp import server as acoustic_server
from acoustic_mcp.services import (
    array_head,
    bioacoustic_class_summary,
    biologic_periodicity,
    bin_to_freq,
    bispectrum,
    cfar_detect,
    calibrate_spectrogram_axes,
    chorus_detect,
    clip,
    demon_demodulate,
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
    lofar_spectrogram,
    log_mel_spectrogram,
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
    read_image,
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
    spectrogram_image_to_matrix,
    spectrogram,
    sos_apply,
    stft,
    steering_vector,
    summarize_spectrogram_matrix,
    tdoa_from_gcc,
    transient_call_segment,
    time_to_sample,
    time_vector,
    tonal_track,
    topk_rows,
    pulse_train_detect,
    wav_sample_rate,
    welch_psd,
    whistle_track,
    harmonic_grouping,
    inharmonic_series_fit,
    intermodulation_detect,
    window_blackman,
    window_hamming,
    window_hann,
    write_array_literal,
    write_text,
    write_mp3,
    write_wav,
    xcorr_normalized,
)


def to_uri(path: Path) -> str:
    return f"file://{path}"


def write_meta(path: Path, **overrides: object) -> None:
    meta = {
        "fs": None,
        "shape": list(np.load(path).shape),
        "dtype": str(np.load(path).dtype),
        "axis_time": -1,
        "units": "normalized",
        "channels": "mono",
        "tool": "test",
        "version": "1.0.0-draft",
    }
    meta.update(overrides)
    Path(str(path) + ".meta.json").write_text(json.dumps(meta), encoding="utf-8")


class ServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_fftfreq_in_memory_response(self) -> None:
        result = fftfreq(n=8, fs=8.0, out_ref=None)
        self.assertTrue(result["ok"])
        self.assertEqual(result["freq_hz"], [0.0, 1.0, 2.0, 3.0, -4.0, -3.0, -2.0, -1.0])

    def test_rfftfreq_windows_peak_to_peak_and_clip(self) -> None:
        rfftfreq_result = rfftfreq(n=8, fs=8.0, out_ref=None)
        self.assertTrue(rfftfreq_result["ok"])
        self.assertEqual(rfftfreq_result["freq_hz"], [0.0, 1.0, 2.0, 3.0, 4.0])

        hamming_out = self.tmp_path / "hamming.npy"
        blackman_out = self.tmp_path / "blackman.npy"
        hamming_result = window_hamming(n=8, out_ref=to_uri(hamming_out), periodic=False)
        blackman_result = window_blackman(n=8, out_ref=to_uri(blackman_out), periodic=False)
        self.assertTrue(hamming_result["ok"])
        self.assertTrue(blackman_result["ok"])
        self.assertEqual(np.load(hamming_out).shape, (8,))
        self.assertEqual(np.load(blackman_out).shape, (8,))
        self.assertGreater(float(np.load(hamming_out)[0]), 0.0)
        self.assertAlmostEqual(float(np.load(blackman_out)[0]), 0.0, places=6)

        x = np.array([-2.0, -1.0, 1.0, 3.0], dtype=np.float32)
        x_path = self.tmp_path / "x_levels.npy"
        np.save(x_path, x)

        ptp_out = self.tmp_path / "ptp.npy"
        clip_out = self.tmp_path / "clip.npy"
        ptp_result = peak_to_peak(x_ref=to_uri(x_path), out_ref=to_uri(ptp_out))
        clip_result = clip(x_ref=to_uri(x_path), out_ref=to_uri(clip_out), lo=-0.5, hi=1.5)
        self.assertTrue(ptp_result["ok"])
        self.assertTrue(clip_result["ok"])
        self.assertAlmostEqual(float(np.load(ptp_out)), 5.0)
        self.assertTrue(np.allclose(np.load(clip_out), np.array([-0.5, -0.5, 1.0, 1.5], dtype=np.float32)))

    def test_time_and_frequency_index_utilities(self) -> None:
        time_out = self.tmp_path / "time.npy"
        time_result = time_vector(n=5, fs=2.0, out_ref=to_uri(time_out))
        self.assertTrue(time_result["ok"])
        self.assertTrue(np.allclose(np.load(time_out), np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64)))

        sample_result = sample_to_time(sample_idx=3, fs=2.0)
        self.assertTrue(sample_result["ok"])
        self.assertAlmostEqual(float(sample_result["time_s"]), 1.5)

        nearest_result = time_to_sample(t=1.26, fs=4.0, rounding="nearest")
        floor_result = time_to_sample(t=1.26, fs=4.0, rounding="floor")
        ceil_result = time_to_sample(t=1.26, fs=4.0, rounding="ceil")
        self.assertEqual(nearest_result["sample_idx"], 5)
        self.assertEqual(floor_result["sample_idx"], 5)
        self.assertEqual(ceil_result["sample_idx"], 6)

        freq_to_bin_result = freq_to_bin(f=2000.0, fs=8000.0, n=8, one_sided=True)
        self.assertTrue(freq_to_bin_result["ok"])
        self.assertEqual(freq_to_bin_result["bin_index"], 2)

        bin_to_freq_result = bin_to_freq(k=2, fs=8000.0, n=8, one_sided=True)
        self.assertTrue(bin_to_freq_result["ok"])
        self.assertAlmostEqual(float(bin_to_freq_result["f_hz"]), 2000.0)

    def test_rfft_irfft_roundtrip(self) -> None:
        x = np.random.default_rng(0).standard_normal(256).astype(np.float32)
        x_path = self.tmp_path / "x.npy"
        np.save(x_path, x)

        X_path = self.tmp_path / "X.npy"
        x_hat_path = self.tmp_path / "x_hat.npy"

        rfft_result = rfft(x_ref=to_uri(x_path), out_ref=to_uri(X_path), n=None, axis=-1, norm="backward")
        self.assertTrue(rfft_result["ok"])

        irfft_result = irfft(X_ref=to_uri(X_path), out_ref=to_uri(x_hat_path), n=x.shape[-1], axis=-1, norm="backward")
        self.assertTrue(irfft_result["ok"])

        x_hat = np.load(x_hat_path)
        self.assertTrue(np.allclose(x, x_hat, atol=1e-6))

    def test_fft_ifft_roundtrip_complex(self) -> None:
        rng = np.random.default_rng(11)
        x = (rng.standard_normal(256) + 1j * rng.standard_normal(256)).astype(np.complex64)
        x_path = self.tmp_path / "x_complex.npy"
        np.save(x_path, x)

        X_path = self.tmp_path / "X_complex.npy"
        x_hat_path = self.tmp_path / "x_complex_hat.npy"

        fft_result = fft(x_ref=to_uri(x_path), out_ref=to_uri(X_path), axis=-1, norm="backward")
        self.assertTrue(fft_result["ok"])

        ifft_result = ifft(X_ref=to_uri(X_path), out_ref=to_uri(x_hat_path), axis=-1, norm="backward")
        self.assertTrue(ifft_result["ok"])

        x_hat = np.load(x_hat_path)
        self.assertEqual(x_hat.dtype, np.complex64)
        self.assertTrue(np.allclose(x_hat, x, atol=1e-5))

    def test_window_hann_writes_array_and_meta(self) -> None:
        out = self.tmp_path / "window.npy"
        result = window_hann(n=8, out_ref=to_uri(out), periodic=False)
        self.assertTrue(result["ok"])

        data = np.load(out)
        self.assertEqual(data.shape, (8,))
        self.assertAlmostEqual(float(data[0]), 0.0)
        self.assertAlmostEqual(float(data[-1]), 0.0)

        meta = json.loads(Path(str(out) + ".meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["tool"], "window_hann")
        self.assertEqual(meta["shape"], [8])

    def test_frame_and_overlap_add(self) -> None:
        x = np.arange(12, dtype=np.float32)
        x_path = self.tmp_path / "x_frame.npy"
        np.save(x_path, x)

        frames_path = self.tmp_path / "frames.npy"
        y_path = self.tmp_path / "y.npy"

        frame_result = frame(
            x_ref=to_uri(x_path),
            out_ref=to_uri(frames_path),
            frame_len=4,
            hop_len=4,
            axis=-1,
            pad=False,
        )
        self.assertTrue(frame_result["ok"])
        frames = np.load(frames_path)
        self.assertEqual(frames.shape, (3, 4))

        ola_result = overlap_add(
            frames_ref=to_uri(frames_path),
            out_ref=to_uri(y_path),
            hop_len=4,
            axis_frame=-2,
            axis_sample=-1,
            length=12,
        )
        self.assertTrue(ola_result["ok"])
        y = np.load(y_path)
        self.assertTrue(np.allclose(y, x, atol=1e-6))

    def test_spectrogram_and_welch_psd(self) -> None:
        fs = 16000.0
        t = np.arange(0, 1024, dtype=np.float64) / fs
        x = np.sin(2 * np.pi * 440.0 * t).astype(np.float64)
        x_path = self.tmp_path / "x_spec.npy"
        np.save(x_path, x)

        spec_path = self.tmp_path / "spec.npy"
        psd_path = self.tmp_path / "psd.npy"

        spec_result = spectrogram(
            x_ref=to_uri(x_path),
            out_ref=to_uri(spec_path),
            fs=fs,
            frame_len=256,
            hop_len=128,
            n_fft=256,
            power=2.0,
        )
        self.assertTrue(spec_result["ok"])
        spec = np.load(spec_path)
        self.assertEqual(spec.shape[-2], 129)
        self.assertEqual(spec.shape[-1], 7)

        psd_result = welch_psd(
            x_ref=to_uri(x_path),
            out_ref=to_uri(psd_path),
            fs=fs,
            nperseg=256,
            noverlap=128,
            scaling="density",
        )
        self.assertTrue(psd_result["ok"])
        psd = np.load(psd_path)
        self.assertEqual(psd.shape[-1], 129)
        self.assertTrue(np.all(psd >= 0))

    def test_read_image_crop_convert_calibrate_and_summarize(self) -> None:
        image_arr = np.ones((40, 60), dtype=np.uint8) * 255
        image_arr[8:32, 12:48] = 220
        image_arr[14:16, 16:44] = 20
        image_arr[24:26, 18:40] = 30

        image_path = self.tmp_path / "spec.png"
        Image.fromarray(image_arr, mode="L").save(image_path)

        image_ref_path = self.tmp_path / "image.npy"
        crop_ref_path = self.tmp_path / "crop.npy"
        matrix_ref_path = self.tmp_path / "matrix.npy"
        cal_ref_path = self.tmp_path / "matrix_cal.npy"
        summary_path = self.tmp_path / "summary.md"

        read_result = read_image(in_ref=to_uri(image_path), out_ref=to_uri(image_ref_path), mode="gray", dtype="float32")
        self.assertTrue(read_result["ok"])
        image = np.load(image_ref_path)
        self.assertEqual(image.shape, (40, 60))
        self.assertEqual(image.dtype, np.float32)

        crop_result = crop_plot_region(image_ref=to_uri(image_ref_path), out_ref=to_uri(crop_ref_path), auto_detect=True)
        self.assertTrue(crop_result["ok"])
        crop = np.load(crop_ref_path)
        self.assertLess(crop.shape[0], image.shape[0])
        self.assertLess(crop.shape[1], image.shape[1])

        matrix_result = spectrogram_image_to_matrix(
            image_ref=to_uri(crop_ref_path),
            out_ref=to_uri(matrix_ref_path),
            colormap="gray",
            invert=True,
            origin="upper",
        )
        self.assertTrue(matrix_result["ok"])
        matrix = np.load(matrix_ref_path)
        self.assertEqual(matrix.ndim, 2)
        self.assertGreater(float(np.max(matrix)), 0.8)

        cal_result = calibrate_spectrogram_axes(
            x_ref=to_uri(matrix_ref_path),
            out_ref=to_uri(cal_ref_path),
            t_min=0.0,
            t_max=12.0,
            f_min=0.0,
            f_max=1200.0,
            value_min=-90.0,
            value_max=0.0,
            value_units="dB",
        )
        self.assertTrue(cal_result["ok"])
        cal_meta = json.loads(Path(str(cal_ref_path) + ".meta.json").read_text(encoding="utf-8"))
        self.assertEqual(cal_meta["time_range_s"], [0.0, 12.0])
        self.assertEqual(cal_meta["freq_range_hz"], [0.0, 1200.0])

        summary_result = summarize_spectrogram_matrix(
            S_ref=to_uri(cal_ref_path),
            out_ref=to_uri(summary_path),
            detect_lines=True,
            detect_peaks=True,
            track_tonals=True,
            max_peaks_per_frame=4,
        )
        self.assertTrue(summary_result["ok"])
        summary_text = summary_path.read_text(encoding="utf-8")
        self.assertIn("Spectrogram Matrix Summary", summary_text)
        self.assertIn("Persistent line candidates", summary_text)

    def test_save_spectrogram_image_and_generic_matplotlib_plots(self) -> None:
        fs = 8000.0
        t = np.arange(0.0, 0.25, 1.0 / fs, dtype=np.float64)
        x = np.sin(2.0 * np.pi * 440.0 * t) + 0.5 * np.sin(2.0 * np.pi * 1200.0 * t)
        x_path = self.tmp_path / "x_plot.npy"
        np.save(x_path, x)

        spec_path = self.tmp_path / "spec_plot.npy"
        spec_result = spectrogram(
            x_ref=to_uri(x_path),
            out_ref=to_uri(spec_path),
            fs=fs,
            frame_len=128,
            hop_len=64,
            n_fft=128,
            power=2.0,
        )
        self.assertTrue(spec_result["ok"])

        spec_png = self.tmp_path / "spectrogram.png"
        save_spec_result = save_spectrogram_image(
            S_ref=to_uri(spec_path),
            out_ref=to_uri(spec_png),
            title="Example Spectrogram",
        )
        self.assertTrue(save_spec_result["ok"])
        self.assertTrue(spec_png.exists())
        with Image.open(spec_png) as img:
            self.assertEqual(img.format, "PNG")
            self.assertGreater(img.size[0], 10)
            self.assertGreater(img.size[1], 10)
        spec_meta = json.loads(Path(str(spec_png) + ".meta.json").read_text(encoding="utf-8"))
        self.assertEqual(spec_meta["plot_type"], "spectrogram")
        self.assertEqual(spec_meta["format"], "png")

        x_line = np.linspace(0.0, 1.0, 10, dtype=np.float64)
        y_line = x_line**2
        x_line_path = self.tmp_path / "line_x.npy"
        y_line_path = self.tmp_path / "line_y.npy"
        np.save(x_line_path, x_line)
        np.save(y_line_path, y_line)

        line_png = self.tmp_path / "line.png"
        line_result = save_matplotlib_plot(
            out_ref=to_uri(line_png),
            plot_type="plot",
            x_ref=to_uri(x_line_path),
            y_ref=to_uri(y_line_path),
            title="Line Plot",
            grid=True,
        )
        self.assertTrue(line_result["ok"])
        with Image.open(line_png) as img:
            self.assertEqual(img.format, "PNG")

        scatter_jpg = self.tmp_path / "scatter.jpg"
        scatter_result = save_matplotlib_plot(
            out_ref=to_uri(scatter_jpg),
            plot_type="scatter",
            x_ref=to_uri(x_line_path),
            y_ref=to_uri(y_line_path),
            color="red",
        )
        self.assertTrue(scatter_result["ok"])
        with Image.open(scatter_jpg) as img:
            self.assertEqual(img.format, "JPEG")

        image_matrix = np.arange(16, dtype=np.float64).reshape(4, 4)
        image_path = self.tmp_path / "image_matrix.npy"
        np.save(image_path, image_matrix)

        imshow_png = self.tmp_path / "imshow.png"
        imshow_result = save_matplotlib_plot(
            out_ref=to_uri(imshow_png),
            plot_type="imshow",
            data_ref=to_uri(image_path),
            colorbar=True,
        )
        self.assertTrue(imshow_result["ok"])

        matshow_png = self.tmp_path / "matshow.png"
        matshow_result = save_matplotlib_plot(
            out_ref=to_uri(matshow_png),
            plot_type="matshow",
            data_ref=to_uri(image_path),
        )
        self.assertTrue(matshow_result["ok"])
        with Image.open(matshow_png) as img:
            self.assertEqual(img.format, "PNG")

    def test_tdoa_from_gcc_matches_gcc_phat_peak(self) -> None:
        fs = 8000.0
        delay_samples = 4
        x = np.zeros(256, dtype=np.float64)
        y = np.zeros(256, dtype=np.float64)
        x[50] = 1.0
        y[50 + delay_samples] = 1.0

        x_path = self.tmp_path / "x_tdoa.npy"
        y_path = self.tmp_path / "y_tdoa.npy"
        gcc_path = self.tmp_path / "gcc_tdoa.npy"
        tdoa_path = self.tmp_path / "tdoa.npy"
        np.save(x_path, x)
        np.save(y_path, y)

        gcc_result = gcc_phat(x_ref=to_uri(x_path), y_ref=to_uri(y_path), out_ref=to_uri(gcc_path), fs=fs, interp=1)
        self.assertTrue(gcc_result["ok"])

        tdoa_result = tdoa_from_gcc(gcc_ref=to_uri(gcc_path), out_ref=to_uri(tdoa_path), fs=fs)
        self.assertTrue(tdoa_result["ok"])
        self.assertAlmostEqual(abs(float(np.load(tdoa_path))), delay_samples / fs, places=8)

    def test_covariance_matrix_and_cross_spectral_matrix(self) -> None:
        fs = 4096.0
        t = np.arange(0, 4096, dtype=np.float64) / fs
        x0 = np.sin(2.0 * np.pi * 256.0 * t)
        x1 = 0.5 * np.sin(2.0 * np.pi * 256.0 * t + 0.3)
        x = np.stack((x0, x1), axis=0)

        x_path = self.tmp_path / "x_cov.npy"
        cov_path = self.tmp_path / "cov.npy"
        cov_norm_path = self.tmp_path / "cov_norm.npy"
        X_path = self.tmp_path / "X_stft.npy"
        csm_path = self.tmp_path / "csm.npy"
        np.save(x_path, x)
        write_meta(x_path, fs=fs, axis_time=-1, channels=["h0", "h1"])

        cov_result = covariance_matrix(x_ref=to_uri(x_path), out_ref=to_uri(cov_path), axis_time=-1, normalize=False)
        cov_norm_result = covariance_matrix(x_ref=to_uri(x_path), out_ref=to_uri(cov_norm_path), axis_time=-1, normalize=True)
        self.assertTrue(cov_result["ok"])
        self.assertTrue(cov_norm_result["ok"])
        cov = np.load(cov_path)
        cov_norm = np.load(cov_norm_path)
        self.assertEqual(cov.shape, (2, 2))
        self.assertTrue(np.allclose(cov, cov.T.conj()))
        self.assertTrue(np.allclose(np.diag(cov_norm), np.ones(2), atol=1e-6))

        stft_result = stft(
            x_ref=to_uri(x_path),
            out_ref=to_uri(X_path),
            fs=fs,
            frame_len=256,
            hop_len=128,
            n_fft=256,
            window="hann",
            center=True,
            pad_mode="reflect",
        )
        self.assertTrue(stft_result["ok"])

        csm_result = cross_spectral_matrix(
            X_ref=to_uri(X_path),
            out_ref=to_uri(csm_path),
            axis_freq=-2,
            axis_time=-1,
            average=True,
        )
        self.assertTrue(csm_result["ok"])
        csm = np.load(csm_path)
        self.assertEqual(csm.shape[1:], (2, 2))
        self.assertTrue(np.allclose(csm[:, 0, 1], np.conj(csm[:, 1, 0])))

    def test_steering_vector_returns_delay_samples(self) -> None:
        geometry = np.array([0.0, 2.0, 4.0], dtype=np.float64)
        geometry_path = self.tmp_path / "geometry.npy"
        steer_path = self.tmp_path / "steer.npy"
        np.save(geometry_path, geometry)

        result = steering_vector(
            out_ref=to_uri(steer_path),
            geometry_ref=to_uri(geometry_path),
            fs=10.0,
            azimuth_deg=0.0,
            elevation_deg=None,
            sound_speed=2.0,
        )
        self.assertTrue(result["ok"])
        delays = np.load(steer_path)
        self.assertTrue(np.allclose(delays, np.array([0.0, -10.0, -20.0], dtype=np.float64)))

    def test_csd_and_coherence(self) -> None:
        fs = 4096.0
        n = 4096
        t = np.arange(n, dtype=np.float64) / fs
        tone_hz = 375.0
        rng = np.random.default_rng(19)
        x = np.sin(2.0 * np.pi * tone_hz * t)
        y = 0.8 * x + 0.05 * rng.standard_normal(n)

        x_path = self.tmp_path / "x_csd.npy"
        y_path = self.tmp_path / "y_csd.npy"
        np.save(x_path, x)
        np.save(y_path, y)

        csd_out = self.tmp_path / "csd.npy"
        coh_out = self.tmp_path / "coh.npy"

        csd_result = csd(
            x_ref=to_uri(x_path),
            y_ref=to_uri(y_path),
            out_ref=to_uri(csd_out),
            fs=fs,
            nperseg=256,
            noverlap=128,
        )
        coh_result = coherence(
            x_ref=to_uri(x_path),
            y_ref=to_uri(y_path),
            out_ref=to_uri(coh_out),
            fs=fs,
            nperseg=256,
            noverlap=128,
        )

        self.assertTrue(csd_result["ok"])
        self.assertTrue(coh_result["ok"])

        pxy = np.load(csd_out)
        coh = np.load(coh_out)
        freqs = np.fft.rfftfreq(256, d=1.0 / fs)
        tone_bin = int(np.argmin(np.abs(freqs - tone_hz)))

        self.assertEqual(pxy.shape[-1], 129)
        self.assertEqual(coh.shape[-1], 129)
        self.assertTrue(np.iscomplexobj(pxy))
        self.assertTrue(np.all(np.isfinite(pxy)))
        self.assertTrue(np.all(np.isfinite(coh)))
        self.assertGreater(float(np.abs(pxy[tone_bin])), float(np.median(np.abs(pxy))))
        self.assertGreater(float(coh[tone_bin]), 0.9)

    def test_spectral_peak_pick_detects_known_lines(self) -> None:
        fs = 8000.0
        S = np.full((9, 3), 0.01, dtype=np.float64)
        S[2, 0] = 10.0
        S[5, 0] = 4.0
        S[4, 1] = 8.0
        S[6, 2] = 6.0

        S_path = self.tmp_path / "S_peaks.npy"
        peaks_path = self.tmp_path / "peaks.npy"
        np.save(S_path, S)
        write_meta(S_path, fs=fs, axis_time=-1, units="power")

        result = spectral_peak_pick(
            S_ref=to_uri(S_path),
            out_ref=to_uri(peaks_path),
            fs=fs,
            threshold_db=-12.0,
            max_peaks=2,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["count"], 4)

        peaks = np.load(peaks_path)
        self.assertEqual(peaks.shape, (4, 5))
        self.assertTrue(np.allclose(peaks[:, 0], np.array([0.0, 0.0, 1.0, 2.0])))
        self.assertTrue(np.allclose(peaks[:, 2], np.array([1000.0, 2500.0, 2000.0, 3000.0])))

        meta = json.loads(Path(str(peaks_path) + ".meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["columns"], ["time_index", "bin_index", "freq_hz", "value_linear", "level_db_rel_frame"])

    def test_spectral_peak_pick_uses_calibrated_freq_range_without_fs(self) -> None:
        S = np.full((7, 2), 0.01, dtype=np.float64)
        S[1, 0] = 8.0
        S[4, 0] = 5.0
        S[3, 1] = 7.0

        S_path = self.tmp_path / "S_peaks_cal.npy"
        peaks_path = self.tmp_path / "peaks_cal.npy"
        np.save(S_path, S)
        write_meta(
            S_path,
            fs=None,
            axis_time=-1,
            units="power",
            freq_range_hz=[1200.0, 2400.0],
            time_range_s=[5.0, 5.5],
        )

        result = spectral_peak_pick(
            S_ref=to_uri(S_path),
            out_ref=to_uri(peaks_path),
            threshold_db=-12.0,
            max_peaks=2,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["count"], 3)

        peaks = np.load(peaks_path)
        self.assertTrue(np.allclose(peaks[:, 2], np.array([1400.0, 2000.0, 1800.0])))

    def test_noise_floor_estimate_supports_median_and_percentile_modes(self) -> None:
        x = np.array(
            [
                [1.0, 2.0, 100.0, 2.0],
                [3.0, 4.0, 5.0, 6.0],
            ],
            dtype=np.float64,
        )
        x_path = self.tmp_path / "x_noise_floor.npy"
        median_out = self.tmp_path / "noise_floor_median.npy"
        percentile_out = self.tmp_path / "noise_floor_percentile.npy"
        np.save(x_path, x)
        write_meta(x_path, fs=4000.0, axis_time=-1, units="power", channels=["h0", "h1"])

        median_result = noise_floor_estimate(
            x_ref=to_uri(x_path),
            out_ref=to_uri(median_out),
            axis=-1,
            method="median",
        )
        percentile_result = noise_floor_estimate(
            x_ref=to_uri(x_path),
            out_ref=to_uri(percentile_out),
            axis=-1,
            method="percentile",
            percentile=25.0,
            keepdims=True,
        )

        self.assertTrue(median_result["ok"])
        self.assertTrue(percentile_result["ok"])
        self.assertTrue(np.allclose(np.load(median_out), np.array([2.0, 4.5], dtype=np.float64)))
        self.assertTrue(np.allclose(np.load(percentile_out), np.array([[1.75], [3.75]], dtype=np.float64)))

        median_meta = json.loads(Path(str(median_out) + ".meta.json").read_text(encoding="utf-8"))
        percentile_meta = json.loads(Path(str(percentile_out) + ".meta.json").read_text(encoding="utf-8"))
        self.assertEqual(median_meta["tool"], "noise_floor_estimate")
        self.assertEqual(median_meta["method"], "median")
        self.assertEqual(median_meta["percentile"], 50.0)
        self.assertEqual(percentile_meta["percentile"], 25.0)
        self.assertTrue(percentile_meta["keepdims"])

    def test_partial_track_links_peaks_across_frames(self) -> None:
        fs = 8000.0
        S = np.full((17, 4), 0.01, dtype=np.float64)
        for time_index, bin_index in enumerate([4, 5, 6, 5]):
            S[bin_index, time_index] = 10.0
            S[10, time_index] = 6.0

        S_path = self.tmp_path / "S_tracks.npy"
        tracks_path = self.tmp_path / "tracks.npy"
        np.save(S_path, S)
        write_meta(S_path, fs=fs, axis_time=-1, units="power")

        result = partial_track(S_ref=to_uri(S_path), out_ref=to_uri(tracks_path), fs=fs)
        self.assertTrue(result["ok"])
        self.assertEqual(result["track_count"], 2)

        tracks = np.load(tracks_path)
        self.assertEqual(tracks.shape, (8, 5))

        unique_track_ids, counts = np.unique(tracks[:, 0].astype(np.int64), return_counts=True)
        self.assertEqual(unique_track_ids.tolist(), [0, 1])
        self.assertEqual(counts.tolist(), [4, 4])

        moving_track = tracks[tracks[:, 0] == 0][:, 2]
        stable_track = tracks[tracks[:, 0] == 1][:, 2]
        self.assertEqual(moving_track.tolist(), [4.0, 5.0, 6.0, 5.0])
        self.assertEqual(stable_track.tolist(), [10.0, 10.0, 10.0, 10.0])

    def test_sideband_detect_finds_symmetric_pair(self) -> None:
        fs = 8000.0
        n_fft = 160
        n_bins = (n_fft // 2) + 1
        S = np.full((n_bins, 2), 0.01, dtype=np.float64)
        for time_index in range(2):
            S[19, time_index] = 4.0
            S[20, time_index] = 10.0
            S[21, time_index] = 4.0

        S_path = self.tmp_path / "S_sidebands.npy"
        sidebands_path = self.tmp_path / "sidebands.npy"
        np.save(S_path, S)
        write_meta(S_path, fs=fs, axis_time=-1, units="power")

        result = sideband_detect(
            S_ref=to_uri(S_path),
            out_ref=to_uri(sidebands_path),
            fs=fs,
            spacing_hz=50.0,
            tolerance_hz=1.0,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["count"], 2)

        sidebands = np.load(sidebands_path)
        self.assertEqual(sidebands.shape, (2, 8))
        self.assertTrue(np.allclose(sidebands[:, 1], 1000.0))
        self.assertTrue(np.allclose(sidebands[:, 2], 50.0))
        self.assertTrue(np.allclose(sidebands[:, 3], 950.0))
        self.assertTrue(np.allclose(sidebands[:, 4], 1050.0))

    def test_cepstrum_highlights_fundamental_period(self) -> None:
        fs = 8000.0
        t = np.arange(0, 1024, dtype=np.float64) / fs
        f0 = 200.0
        x = (
            np.cos(2.0 * np.pi * f0 * t)
            + 0.5 * np.cos(2.0 * np.pi * 2.0 * f0 * t)
            + 0.25 * np.cos(2.0 * np.pi * 3.0 * f0 * t)
        )

        x_path = self.tmp_path / "x_cepstrum.npy"
        c_path = self.tmp_path / "cepstrum.npy"
        np.save(x_path, x)
        write_meta(x_path, fs=fs)

        result = cepstrum(x_ref=to_uri(x_path), out_ref=to_uri(c_path), mode="real")
        self.assertTrue(result["ok"])

        c = np.load(c_path)
        peak_idx = int(np.argmax(c[5:128]) + 5)
        self.assertAlmostEqual(peak_idx, int(round(fs / f0)), delta=2)

    def test_modulation_spectrum_detects_envelope_rate(self) -> None:
        fs = 4000.0
        t = np.arange(0, 4096, dtype=np.float64) / fs
        mod_hz = 12.0
        carrier_hz = 700.0
        x = (1.0 + 0.6 * np.sin(2.0 * np.pi * mod_hz * t)) * np.cos(2.0 * np.pi * carrier_hz * t)

        x_path = self.tmp_path / "x_mod.npy"
        mod_path = self.tmp_path / "mod.npy"
        np.save(x_path, x)
        write_meta(x_path, fs=fs)

        result = modulation_spectrum(x_ref=to_uri(x_path), out_ref=to_uri(mod_path), fs=fs, nperseg=512, noverlap=256)
        self.assertTrue(result["ok"])

        mod_spec = np.load(mod_path)
        freqs = np.fft.rfftfreq(512, d=1.0 / fs)
        mod_bin = int(np.argmin(np.abs(freqs - mod_hz)))
        self.assertEqual(mod_spec.shape[-1], 257)
        self.assertGreater(float(mod_spec[mod_bin]), float(np.median(mod_spec[1:])))

    def test_lofar_spectrogram_highlights_tonal_line(self) -> None:
        fs = 4000.0
        t = np.arange(0, 4096, dtype=np.float64) / fs
        tone_hz = 312.5
        x = np.sin(2.0 * np.pi * tone_hz * t)

        x_path = self.tmp_path / "x_lofar.npy"
        lofar_path = self.tmp_path / "lofar.npy"
        np.save(x_path, x)
        write_meta(x_path, fs=fs)

        result = lofar_spectrogram(
            x_ref=to_uri(x_path),
            out_ref=to_uri(lofar_path),
            fs=fs,
            frame_len=256,
            hop_len=128,
            n_fft=256,
            averaging=3,
        )
        self.assertTrue(result["ok"])

        lofar = np.load(lofar_path)
        tone_bin = int(np.argmin(np.abs(np.fft.rfftfreq(256, d=1.0 / fs) - tone_hz)))
        self.assertEqual(lofar.shape[-2], 129)
        self.assertGreater(float(np.mean(lofar[tone_bin, :])), float(np.median(lofar)) + 10.0)

    def test_demon_demodulate_recovers_envelope(self) -> None:
        fs = 4000.0
        t = np.arange(0, 4096, dtype=np.float64) / fs
        mod_hz = 7.0
        carrier_hz = 500.0
        expected = 1.0 + 0.4 * np.sin(2.0 * np.pi * mod_hz * t)
        x = expected * np.cos(2.0 * np.pi * carrier_hz * t)

        x_path = self.tmp_path / "x_demon.npy"
        band_path = self.tmp_path / "band.npy"
        demon_path = self.tmp_path / "demon.npy"
        np.save(x_path, x)
        np.save(band_path, np.array([450.0, 550.0], dtype=np.float64))
        write_meta(x_path, fs=fs)

        result = demon_demodulate(
            x_ref=to_uri(x_path),
            out_ref=to_uri(demon_path),
            fs=fs,
            band_ref=to_uri(band_path),
            envelope_method="hilbert",
        )
        self.assertTrue(result["ok"])

        envelope = np.load(demon_path)
        corr = np.corrcoef(envelope[256:-256], expected[256:-256])[0, 1]
        self.assertGreater(float(corr), 0.95)

    def test_click_detect_and_pulse_train_detect(self) -> None:
        fs = 4000.0
        n = 4096
        x = np.zeros(n, dtype=np.float64)
        click_shape = np.array([0.0, 0.6, 1.0, 0.6, 0.0], dtype=np.float64)
        for center in [400, 1200, 2000, 2800]:
            start = center - 2
            x[start : start + click_shape.size] += click_shape

        x_path = self.tmp_path / "x_clicks.npy"
        clicks_path = self.tmp_path / "clicks.npy"
        trains_path = self.tmp_path / "trains.npy"
        np.save(x_path, x)
        write_meta(x_path, fs=fs)

        click_result = click_detect(
            x_ref=to_uri(x_path),
            out_ref=to_uri(clicks_path),
            fs=fs,
            threshold_db=6.0,
            min_width_ms=0.2,
            max_width_ms=3.0,
            refractory_ms=50.0,
        )
        self.assertTrue(click_result["ok"])
        self.assertEqual(click_result["count"], 4)

        click_table = np.load(clicks_path)
        self.assertEqual(click_table.shape, (4, 13))
        self.assertTrue(np.allclose(click_table[:, 7], np.array([0.1, 0.3, 0.5, 0.7]), atol=0.002))

        train_result = pulse_train_detect(
            events_ref=to_uri(clicks_path),
            out_ref=to_uri(trains_path),
            min_count=4,
            period_range_s=[0.18, 0.22],
            jitter_tol=0.1,
        )
        self.assertTrue(train_result["ok"])
        self.assertEqual(train_result["count"], 1)

        trains = np.load(trains_path)
        self.assertEqual(trains.shape, (1, 8))
        self.assertAlmostEqual(float(trains[0, 5]), 0.2, places=3)

    def test_ringdown_ping_detect_measures_hopped_pings(self) -> None:
        fs = 32000.0
        duration_s = 2.0
        n = int(round(duration_s * fs))
        x = np.zeros(n, dtype=np.float64)
        start_times = [0.20, 0.48, 0.83, 1.21]
        freqs_hz = [3450.0, 4725.0, 6180.0, 7420.0]
        ping_duration_s = 0.008
        tau_s = 0.0022
        amp = 0.9
        ping_len = int(round(ping_duration_s * fs))
        tt = np.arange(ping_len, dtype=np.float64) / fs
        for start_time_s, freq_hz in zip(start_times, freqs_hz, strict=True):
            start = int(round(start_time_s * fs))
            ping = amp * np.exp(-tt / tau_s) * np.sin(2.0 * np.pi * freq_hz * tt)
            x[start : start + ping_len] += ping

        x_path = self.tmp_path / "x_ringdown.npy"
        events_path = self.tmp_path / "ringdown_events.npy"
        np.save(x_path, x)
        write_meta(x_path, fs=fs)

        result = ringdown_ping_detect(
            x_ref=to_uri(x_path),
            out_ref=to_uri(events_path),
            fs=fs,
            band_hz=[3000.0, 8000.0],
            threshold_db=12.0,
            min_duration_ms=3.0,
            max_duration_ms=12.0,
            refractory_ms=60.0,
            max_bandwidth_hz=500.0,
            min_decay_r2=0.1,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["count"], 4)

        events = np.load(events_path)
        self.assertEqual(events.shape, (4, 15))
        self.assertTrue(np.allclose(events[:, 7], np.array(start_times), atol=0.01))
        self.assertTrue(np.all(np.abs(events[:, 9] - np.array(freqs_hz)) < 180.0))
        self.assertTrue(np.all(events[:, 10] <= 500.0))
        self.assertTrue(np.all(events[:, 14] >= 0.1))

    def test_soi_detect_identifies_dense_irregular_hopping_cluster(self) -> None:
        fs = 32000.0
        duration_s = 14.0
        n = int(round(duration_s * fs))
        x = np.zeros(n, dtype=np.float64)
        rng = np.random.default_rng(7)
        gaps_s = [0.12, 0.18, 0.27, 0.34, 0.44, 0.22, 0.39, 0.15]
        freqs_hz = [3225.0, 3650.0, 4180.0, 4630.0, 5175.0, 5810.0, 6440.0, 7080.0, 7740.0]
        ping_duration_s = 0.007
        tau_s = 0.002
        amp = 0.75
        ping_len = int(round(ping_duration_s * fs))
        tt = np.arange(ping_len, dtype=np.float64) / fs

        event_times: list[float] = []
        current_time_s = 0.8
        gap_idx = 0
        while current_time_s <= 12.0:
            event_times.append(current_time_s)
            current_time_s += gaps_s[gap_idx % len(gaps_s)]
            gap_idx += 1

        selected_freqs = rng.choice(freqs_hz, size=len(event_times), replace=True)
        for event_time_s, freq_hz in zip(event_times, selected_freqs.tolist(), strict=True):
            start = int(round(event_time_s * fs))
            ping = amp * np.exp(-tt / tau_s) * np.sin(2.0 * np.pi * float(freq_hz) * tt)
            x[start : start + ping_len] += ping

        x += 0.002 * rng.standard_normal(n)

        x_path = self.tmp_path / "x_soi.npy"
        soi_path = self.tmp_path / "soi_clusters.npy"
        np.save(x_path, x)
        write_meta(x_path, fs=fs)

        result = soi_detect(
            x_ref=to_uri(x_path),
            out_ref=to_uri(soi_path),
            fs=fs,
            band_hz=[3000.0, 8000.0],
            threshold_db=10.0,
            min_duration_ms=3.0,
            max_duration_ms=12.0,
            refractory_ms=60.0,
            max_bandwidth_hz=500.0,
            min_decay_r2=0.05,
            cluster_gap_s=0.7,
            gap_range_s=[0.1, 0.5],
            min_cluster_duration_s=10.0,
            max_cluster_duration_s=20.0,
            density_range_per_10s=[20.0, 150.0],
            min_events=20,
            min_hop_hz=150.0,
            score_threshold=0.6,
        )
        self.assertTrue(result["ok"])
        self.assertGreaterEqual(result["count"], 1)
        self.assertGreaterEqual(result["match_count"], 1)

        clusters = np.load(soi_path)
        best_idx = int(np.argmax(clusters[:, 16]))
        best = clusters[best_idx]
        self.assertGreaterEqual(float(best[4]), 10.0)
        self.assertLessEqual(float(best[4]), 20.0)
        self.assertGreaterEqual(float(best[5]), 20.0)
        self.assertGreaterEqual(float(best[9]), 0.6)
        self.assertGreaterEqual(float(best[13]), 0.8)
        self.assertGreaterEqual(float(best[14]), 0.8)
        self.assertGreaterEqual(float(best[16]), 0.6)
        self.assertEqual(float(best[17]), 1.0)

    def test_whistle_track_and_fm_sweep_detect(self) -> None:
        fs = 8000.0
        n_bins = 129
        n_frames = 24
        S = np.full((n_bins, n_frames), 0.01, dtype=np.float64)
        whistle_bins = np.round(np.linspace(20, 42, n_frames)).astype(int)
        for time_index, bin_index in enumerate(whistle_bins.tolist()):
            S[bin_index, time_index] = 12.0
            if bin_index + 1 < n_bins:
                S[bin_index + 1, time_index] = 5.0

        S_path = self.tmp_path / "S_whistle.npy"
        whistle_path = self.tmp_path / "whistle.npy"
        sweep_path = self.tmp_path / "sweep.npy"
        np.save(S_path, S)
        write_meta(S_path, fs=fs, axis_time=-1, units="power", hop_len=80)

        whistle_result = whistle_track(
            S_ref=to_uri(S_path),
            out_ref=to_uri(whistle_path),
            fs=fs,
            min_duration_s=0.1,
            min_bandwidth_hz=300.0,
            max_gap_s=0.02,
        )
        self.assertTrue(whistle_result["ok"])
        self.assertEqual(whistle_result["count"], 1)

        whistle_table = np.load(whistle_path)
        self.assertEqual(whistle_table.shape, (1, 13))
        self.assertGreater(float(whistle_table[0, 9]), 600.0)

        sweep_result = fm_sweep_detect(
            S_ref=to_uri(S_path),
            out_ref=to_uri(sweep_path),
            fs=fs,
            direction="up",
            min_duration_s=0.1,
            min_bandwidth_hz=400.0,
        )
        self.assertTrue(sweep_result["ok"])
        self.assertEqual(sweep_result["count"], 1)

        sweep_table = np.load(sweep_path)
        self.assertEqual(sweep_table.shape, (1, 12))
        self.assertEqual(float(sweep_table[0, 9]), 1.0)

    def test_whistle_track_uses_calibrated_axes_without_fs(self) -> None:
        S = np.full((6, 4), 0.01, dtype=np.float64)
        for time_index, bin_index in enumerate([1, 2, 3, 4]):
            S[bin_index, time_index] = 12.0

        S_path = self.tmp_path / "S_whistle_cal.npy"
        whistle_path = self.tmp_path / "whistle_cal.npy"
        np.save(S_path, S)
        write_meta(
            S_path,
            fs=None,
            axis_time=-1,
            units="power",
            freq_range_hz=[900.0, 1500.0],
            time_range_s=[10.0, 10.3],
        )

        result = whistle_track(
            S_ref=to_uri(S_path),
            out_ref=to_uri(whistle_path),
            min_duration_s=0.25,
            min_bandwidth_hz=200.0,
            max_gap_s=0.15,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["count"], 1)

        whistle_table = np.load(whistle_path)
        self.assertAlmostEqual(float(whistle_table[0, 4]), 0.4, places=6)
        self.assertAlmostEqual(float(whistle_table[0, 5]), 1020.0, places=6)
        self.assertAlmostEqual(float(whistle_table[0, 6]), 1380.0, places=6)

    def test_transient_call_segment_detects_two_bursts(self) -> None:
        fs = 4000.0
        t = np.arange(0, 2.0, 1.0 / fs, dtype=np.float64)
        x = np.zeros_like(t)
        idx1 = (t >= 0.20) & (t <= 0.28)
        idx2 = (t >= 1.00) & (t <= 1.12)
        x[idx1] = 0.8 * np.sin(2.0 * np.pi * 350.0 * t[idx1])
        x[idx2] = 0.8 * np.sin(2.0 * np.pi * 420.0 * t[idx2])

        x_path = self.tmp_path / "x_transient.npy"
        seg_path = self.tmp_path / "segments.npy"
        np.save(x_path, x)
        write_meta(x_path, fs=fs)

        result = transient_call_segment(
            x_ref=to_uri(x_path),
            out_ref=to_uri(seg_path),
            fs=fs,
            frame_len=128,
            hop_len=32,
            pad_s=0.01,
            merge_gap_s=0.03,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["count"], 2)

        segments = np.load(seg_path)
        self.assertEqual(segments.shape, (2, 9))
        self.assertAlmostEqual(float(segments[0, 4]), 0.19, delta=0.03)
        self.assertAlmostEqual(float(segments[1, 4]), 0.99, delta=0.03)

    def test_chorus_detect_identifies_dense_interval(self) -> None:
        fs = 4000.0
        n_bins = 65
        n_frames = 30
        S = np.full((n_bins, n_frames), 0.01, dtype=np.float64)
        S[10:34, 8:23] = 8.0

        S_path = self.tmp_path / "S_chorus.npy"
        chorus_path = self.tmp_path / "chorus.npy"
        np.save(S_path, S)
        write_meta(S_path, fs=fs, axis_time=-1, units="power", hop_len=400)

        result = chorus_detect(
            S_ref=to_uri(S_path),
            out_ref=to_uri(chorus_path),
            fs=fs,
            min_occupancy=0.3,
            min_duration_s=1.0,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["count"], 1)

        chorus_table = np.load(chorus_path)
        self.assertEqual(chorus_table.shape, (1, 9))
        self.assertAlmostEqual(float(chorus_table[0, 1]), 8.0, delta=1.0)
        self.assertGreater(float(chorus_table[0, 7]), 0.3)

    def test_biologic_periodicity_autocorr_and_event_ipi(self) -> None:
        fs = 2000.0
        t = np.arange(0, 4096, dtype=np.float64) / fs
        mod_hz = 5.0
        x = (1.0 + 0.5 * np.sin(2.0 * np.pi * mod_hz * t)) * np.cos(2.0 * np.pi * 250.0 * t)

        x_path = self.tmp_path / "x_period.npy"
        period_path = self.tmp_path / "period.npy"
        np.save(x_path, x)
        write_meta(x_path, fs=fs)

        autocorr_result = biologic_periodicity(
            x_ref=to_uri(x_path),
            out_ref=to_uri(period_path),
            fs=fs,
            method="autocorr",
            period_range_s=[0.1, 0.3],
        )
        self.assertTrue(autocorr_result["ok"])

        table = np.load(period_path)
        best_idx = int(np.argmax(table[:, 4]))
        self.assertAlmostEqual(float(table[best_idx, 3]), mod_hz, delta=0.5)

        click_table = np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.10, 0.0, 1.0, 1.0, 0.1, 6.0],
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.30, 0.0, 1.0, 1.0, 0.1, 6.0],
                [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 0.0, 1.0, 1.0, 0.1, 6.0],
                [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.70, 0.0, 1.0, 1.0, 0.1, 6.0],
            ],
            dtype=np.float64,
        )
        clicks_path = self.tmp_path / "click_table.npy"
        period_events_path = self.tmp_path / "period_events.npy"
        np.save(clicks_path, click_table)
        Path(str(clicks_path) + ".meta.json").write_text(
            json.dumps(
                {
                    "fs": fs,
                    "shape": list(click_table.shape),
                    "dtype": str(click_table.dtype),
                    "axis_time": None,
                    "units": "click-event-table",
                    "channels": [],
                    "tool": "test",
                    "version": "1.0.0-draft",
                    "columns": [
                        "event_id",
                        "channel_index",
                        "start_sample",
                        "end_sample",
                        "peak_sample",
                        "start_time_s",
                        "end_time_s",
                        "peak_time_s",
                        "width_ms",
                        "peak_value",
                        "energy",
                        "noise_floor",
                        "threshold_db_rel_noise_floor",
                    ],
                }
            ),
            encoding="utf-8",
        )

        event_result = biologic_periodicity(
            x_ref=to_uri(x_path),
            out_ref=to_uri(period_events_path),
            fs=fs,
            events_ref=to_uri(clicks_path),
            method="event_ipi",
            period_range_s=[0.15, 0.25],
        )
        self.assertTrue(event_result["ok"])
        event_table = np.load(period_events_path)
        self.assertTrue(np.any(np.isclose(event_table[:, 2], 0.2, atol=0.03)))
        self.assertTrue(np.all(event_table[:, 5] == 1.0))

    def test_bioacoustic_class_summary_prefers_impulsive_biologic(self) -> None:
        fs = 4000.0
        n = 4096
        x = np.zeros(n, dtype=np.float64)
        click_shape = np.array([0.0, 0.6, 1.0, 0.6, 0.0], dtype=np.float64)
        for center in [400, 1200, 2000, 2800]:
            start = center - 2
            x[start : start + click_shape.size] += click_shape

        x_path = self.tmp_path / "x_bio_summary.npy"
        clicks_path = self.tmp_path / "bio_clicks.npy"
        trains_path = self.tmp_path / "bio_trains.npy"
        period_path = self.tmp_path / "bio_period.npy"
        summary_path = self.tmp_path / "bio_summary.md"
        np.save(x_path, x)
        write_meta(x_path, fs=fs)

        click_detect(x_ref=to_uri(x_path), out_ref=to_uri(clicks_path), fs=fs, threshold_db=6.0, min_width_ms=0.2, max_width_ms=3.0, refractory_ms=50.0)
        pulse_train_detect(events_ref=to_uri(clicks_path), out_ref=to_uri(trains_path), min_count=4, period_range_s=[0.18, 0.22], jitter_tol=0.1)
        biologic_periodicity(x_ref=to_uri(x_path), out_ref=to_uri(period_path), fs=fs, events_ref=to_uri(clicks_path), method="event_ipi", period_range_s=[0.15, 0.25])

        result = bioacoustic_class_summary(
            x_ref=to_uri(x_path),
            out_ref=to_uri(summary_path),
            fs=fs,
            events_ref=to_uri(clicks_path),
            trains_ref=to_uri(trains_path),
            periodicity_ref=to_uri(period_path),
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["best_class"], "impulsive_biologic")

        summary_text = summary_path.read_text(encoding="utf-8")
        self.assertIn("Bioacoustic Class Summary", summary_text)
        self.assertIn("impulsive_biologic", summary_text)

    def test_harmonic_grouping_finds_single_family(self) -> None:
        fs = 8000.0
        n_fft = 160
        n_bins = (n_fft // 2) + 1
        S = np.full((n_bins, 1), 0.01, dtype=np.float64)
        S[4, 0] = 8.0
        S[8, 0] = 6.0
        S[12, 0] = 4.0
        S[16, 0] = 2.5

        S_path = self.tmp_path / "S_harmonics.npy"
        groups_path = self.tmp_path / "groups.npy"
        np.save(S_path, S)
        write_meta(S_path, fs=fs, axis_time=-1, units="power")

        result = harmonic_grouping(S_ref=to_uri(S_path), out_ref=to_uri(groups_path), fs=fs, tolerance_cents=25.0)
        self.assertTrue(result["ok"])
        self.assertEqual(result["group_count"], 1)

        groups = np.load(groups_path)
        self.assertEqual(groups.shape, (4, 8))
        self.assertTrue(np.allclose(groups[:, 2], 200.0))
        self.assertEqual(groups[:, 3].tolist(), [1.0, 2.0, 3.0, 4.0])

    def test_harmonic_grouping_uses_calibrated_freq_range_without_fs(self) -> None:
        S = np.full((8, 1), 0.01, dtype=np.float64)
        S[1, 0] = 8.0
        S[3, 0] = 6.0
        S[5, 0] = 4.0
        S[7, 0] = 2.5

        S_path = self.tmp_path / "S_harmonics_cal.npy"
        groups_path = self.tmp_path / "groups_cal.npy"
        np.save(S_path, S)
        write_meta(
            S_path,
            fs=None,
            axis_time=-1,
            units="power",
            freq_range_hz=[100.0, 800.0],
            time_range_s=[0.0, 0.0],
        )

        result = harmonic_grouping(S_ref=to_uri(S_path), out_ref=to_uri(groups_path), tolerance_cents=25.0)
        self.assertTrue(result["ok"])
        self.assertEqual(result["group_count"], 1)

        groups = np.load(groups_path)
        self.assertTrue(np.allclose(groups[:, 2], 200.0))
        self.assertEqual(groups[:, 3].tolist(), [1.0, 2.0, 3.0, 4.0])

    def test_tonal_track_links_single_tonal_path(self) -> None:
        fs = 8000.0
        S = np.full((17, 4), 0.01, dtype=np.float64)
        for time_index, bin_index in enumerate([5, 6, 7, 6]):
            S[bin_index, time_index] = 9.0

        S_path = self.tmp_path / "S_tonal.npy"
        tonal_path = self.tmp_path / "tonal_tracks.npy"
        np.save(S_path, S)
        write_meta(S_path, fs=fs, axis_time=-1, units="power")

        result = tonal_track(S_ref=to_uri(S_path), out_ref=to_uri(tonal_path), fs=fs)
        self.assertTrue(result["ok"])
        self.assertEqual(result["track_count"], 1)

        tracks = np.load(tonal_path)
        self.assertEqual(tracks.shape, (4, 5))
        self.assertEqual(tracks[:, 2].tolist(), [5.0, 6.0, 7.0, 6.0])

    def test_inharmonic_series_fit_affine(self) -> None:
        freqs = np.array([105.0, 205.0, 305.0, 405.0], dtype=np.float64)
        peaks_path = self.tmp_path / "inharmonic_peaks.npy"
        fit_path = self.tmp_path / "inharmonic_fit.npy"
        np.save(peaks_path, freqs)

        result = inharmonic_series_fit(peaks_ref=to_uri(peaks_path), out_ref=to_uri(fit_path), tolerance_hz=1.0)
        self.assertTrue(result["ok"])
        self.assertEqual(result["count"], 1)

        fit = np.load(fit_path)
        self.assertEqual(fit.shape, (1, 7))
        self.assertAlmostEqual(float(fit[0, 1]), 5.0, places=5)
        self.assertAlmostEqual(float(fit[0, 2]), 100.0, places=5)
        self.assertEqual(int(fit[0, 3]), 4)

    def test_intermodulation_detect_finds_sum_and_difference_products(self) -> None:
        freqs = np.array([50.0, 100.0, 150.0, 250.0, 350.0], dtype=np.float64)
        peaks_path = self.tmp_path / "intermod_peaks.npy"
        intermod_path = self.tmp_path / "intermod.npy"
        np.save(peaks_path, freqs)

        result = intermodulation_detect(peaks_ref=to_uri(peaks_path), out_ref=to_uri(intermod_path), max_order=2, tolerance_hz=0.5)
        self.assertTrue(result["ok"])
        self.assertGreaterEqual(result["count"], 2)

        intermod = np.load(intermod_path)
        predicted = intermod[:, 6]
        observed = intermod[:, 7]
        self.assertTrue(np.any(np.isclose(predicted, 250.0) & np.isclose(observed, 250.0)))
        self.assertTrue(np.any(np.isclose(predicted, 50.0) & np.isclose(observed, 50.0)))

    def test_order_track_places_peak_at_expected_order(self) -> None:
        fs = 4096.0
        t = np.arange(0, 4096, dtype=np.float64) / fs
        shaft_rate_hz = 32.0
        x = 0.4 * np.cos(2.0 * np.pi * shaft_rate_hz * t) + 1.0 * np.cos(2.0 * np.pi * 2.0 * shaft_rate_hz * t)

        x_path = self.tmp_path / "x_order.npy"
        shaft_path = self.tmp_path / "shaft.npy"
        order_path = self.tmp_path / "order.npy"
        np.save(x_path, x)
        np.save(shaft_path, np.array(shaft_rate_hz, dtype=np.float64))
        write_meta(x_path, fs=fs)

        result = order_track(
            x_ref=to_uri(x_path),
            out_ref=to_uri(order_path),
            fs=fs,
            shaft_rate_ref=to_uri(shaft_path),
        )
        self.assertTrue(result["ok"])

        order_table = np.load(order_path)
        peak_idx = int(np.argmax(order_table[:, 2]))
        self.assertAlmostEqual(float(order_table[peak_idx, 1]), 2.0, places=6)

    def test_bispectrum_detects_quadratic_coupling(self) -> None:
        fs = 2048.0
        t = np.arange(0, 4096, dtype=np.float64) / fs
        f_hz = 128.0
        s = np.cos(2.0 * np.pi * f_hz * t)
        x = s + (0.6 * (s**2))

        x_path = self.tmp_path / "x_bispec.npy"
        bispec_path = self.tmp_path / "bispec.npy"
        np.save(x_path, x)
        write_meta(x_path, fs=fs)

        result = bispectrum(x_ref=to_uri(x_path), out_ref=to_uri(bispec_path), fs=fs, nperseg=256, noverlap=128)
        self.assertTrue(result["ok"])

        B = np.load(bispec_path)
        target_bin = int(round(f_hz / (fs / 256.0)))
        self.assertEqual(B.shape, (129, 129))
        self.assertGreater(float(np.abs(B[target_bin, target_bin])), float(np.median(np.abs(B))) * 5.0)

    def test_cfar_detect_flags_spike(self) -> None:
        x = np.ones(64, dtype=np.float64)
        x[32] = 20.0
        x_path = self.tmp_path / "x_cfar.npy"
        det_path = self.tmp_path / "cfar.npy"
        np.save(x_path, x)
        write_meta(x_path, fs=1.0)

        result = cfar_detect(
            x_ref=to_uri(x_path),
            out_ref=to_uri(det_path),
            axis=-1,
            method="ca",
            guard_cells=1,
            reference_cells=4,
            pfa=1e-3,
        )
        self.assertTrue(result["ok"])
        det = np.load(det_path)
        self.assertEqual(int(det[32]), 1)
        self.assertGreaterEqual(result["count"], 1)

    def test_energy_detect_reduces_along_axis(self) -> None:
        x = np.stack(
            [
                np.full(32, 0.1, dtype=np.float64),
                np.full(32, 2.0, dtype=np.float64),
            ],
            axis=0,
        )
        x_path = self.tmp_path / "x_energy.npy"
        det_path = self.tmp_path / "energy.npy"
        np.save(x_path, x)
        write_meta(x_path, fs=1.0, axis_time=-1)

        result = energy_detect(x_ref=to_uri(x_path), out_ref=to_uri(det_path), axis=-1, threshold=1.0, normalize=False)
        self.assertTrue(result["ok"])
        det = np.load(det_path)
        self.assertEqual(det.shape, (2,))
        self.assertEqual(det.tolist(), [0, 1])

    def test_line_detect_summarizes_persistent_line(self) -> None:
        fs = 8000.0
        S = np.full((17, 4), 0.01, dtype=np.float64)
        for time_index, bin_index in enumerate([5, 6, 7, 6]):
            S[bin_index, time_index] = 9.0
        S[14, 0] = 4.0

        S_path = self.tmp_path / "S_line.npy"
        lines_path = self.tmp_path / "lines.npy"
        np.save(S_path, S)
        write_meta(S_path, fs=fs, axis_time=-1, units="power")

        result = line_detect(S_ref=to_uri(S_path), out_ref=to_uri(lines_path), method="hough")
        self.assertTrue(result["ok"])
        self.assertEqual(result["count"], 1)

        lines = np.load(lines_path)
        self.assertEqual(lines.shape, (1, 9))
        self.assertEqual(lines[0, 1:4].tolist(), [0.0, 3.0, 4.0])
        self.assertAlmostEqual(float(lines[0, 4]), 1250.0)
        self.assertAlmostEqual(float(lines[0, 5]), 1500.0)

    def test_line_detect_uses_calibrated_freq_range_without_fs(self) -> None:
        S = np.full((8, 4), 0.01, dtype=np.float64)
        for time_index, bin_index in enumerate([2, 3, 4, 3]):
            S[bin_index, time_index] = 9.0

        S_path = self.tmp_path / "S_line_cal.npy"
        lines_path = self.tmp_path / "lines_cal.npy"
        np.save(S_path, S)
        write_meta(
            S_path,
            fs=None,
            axis_time=-1,
            units="power",
            freq_range_hz=[1000.0, 1700.0],
            time_range_s=[20.0, 20.3],
        )

        result = line_detect(S_ref=to_uri(S_path), out_ref=to_uri(lines_path), method="hough")
        self.assertTrue(result["ok"])
        self.assertEqual(result["count"], 1)

        lines = np.load(lines_path)
        self.assertAlmostEqual(float(lines[0, 4]), 1200.0)
        self.assertAlmostEqual(float(lines[0, 5]), 1300.0)

    def test_line_detect_accepts_detection_mask(self) -> None:
        fs = 8000.0
        S = np.full((17, 4), 0.01, dtype=np.float64)
        det = np.zeros((17, 4), dtype=np.uint8)
        for time_index, bin_index in enumerate([5, 6, 7, 6]):
            S[bin_index, time_index] = 9.0
            det[bin_index, time_index] = 1
        for time_index in range(4):
            S[12, time_index] = 12.0

        S_path = self.tmp_path / "S_line_mask.npy"
        det_path = self.tmp_path / "det_line_mask.npy"
        lines_path = self.tmp_path / "lines_mask.npy"
        np.save(S_path, S)
        np.save(det_path, det)
        write_meta(S_path, fs=fs, axis_time=-1, units="power")

        result = line_detect(
            S_ref=to_uri(S_path),
            out_ref=to_uri(lines_path),
            det_ref=to_uri(det_path),
            method="hough",
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["count"], 1)

        lines = np.load(lines_path)
        self.assertAlmostEqual(float(lines[0, 4]), 1250.0)
        self.assertAlmostEqual(float(lines[0, 5]), 1500.0)

    def test_line_detect_accepts_threshold_ref(self) -> None:
        fs = 8000.0
        S = np.full((17, 4), 0.01, dtype=np.float64)
        thresholds = np.full((17, 4), 10.0, dtype=np.float64)
        for time_index, bin_index in enumerate([5, 6, 7, 6]):
            S[bin_index, time_index] = 11.0
        for time_index in range(4):
            S[12, time_index] = 9.0

        S_path = self.tmp_path / "S_line_threshold.npy"
        threshold_path = self.tmp_path / "threshold_line.npy"
        lines_path = self.tmp_path / "lines_threshold.npy"
        np.save(S_path, S)
        np.save(threshold_path, thresholds)
        write_meta(S_path, fs=fs, axis_time=-1, units="power")

        result = line_detect(
            S_ref=to_uri(S_path),
            out_ref=to_uri(lines_path),
            threshold_ref=to_uri(threshold_path),
            method="hough",
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["count"], 1)

        lines = np.load(lines_path)
        self.assertAlmostEqual(float(lines[0, 4]), 1250.0)
        self.assertAlmostEqual(float(lines[0, 5]), 1500.0)

    def test_snr_estimate_with_region_masks(self) -> None:
        x = np.ones(64, dtype=np.float64)
        x[24:40] = 4.0
        signal_mask = np.zeros(64, dtype=np.uint8)
        noise_mask = np.zeros(64, dtype=np.uint8)
        signal_mask[24:40] = 1
        noise_mask[:16] = 1

        x_path = self.tmp_path / "x_snr.npy"
        signal_path = self.tmp_path / "signal_mask.npy"
        noise_path = self.tmp_path / "noise_mask.npy"
        snr_path = self.tmp_path / "snr.npy"
        np.save(x_path, x)
        np.save(signal_path, signal_mask)
        np.save(noise_path, noise_mask)
        write_meta(x_path, fs=1.0)

        result = snr_estimate(
            x_ref=to_uri(x_path),
            out_ref=to_uri(snr_path),
            signal_region_ref=to_uri(signal_path),
            noise_region_ref=to_uri(noise_path),
            axis=-1,
        )
        self.assertTrue(result["ok"])
        snr = float(np.load(snr_path))
        self.assertAlmostEqual(snr, 10.0 * np.log10(16.0), places=5)

    def test_stft_and_istft_roundtrip(self) -> None:
        fs = 16000.0
        x = np.random.default_rng(7).standard_normal(4096).astype(np.float64)
        x_path = self.tmp_path / "x_stft.npy"
        np.save(x_path, x)

        stft_out = self.tmp_path / "stft.npy"
        istft_out = self.tmp_path / "istft.npy"

        stft_result = stft(
            x_ref=to_uri(x_path),
            out_ref=to_uri(stft_out),
            fs=fs,
            frame_len=256,
            hop_len=64,
            n_fft=256,
            window="hann",
            center=True,
            pad_mode="reflect",
        )
        self.assertTrue(stft_result["ok"])

        X = np.load(stft_out)
        self.assertEqual(X.shape[-2], 129)
        self.assertGreater(X.shape[-1], 0)

        istft_result = istft(
            X_ref=to_uri(stft_out),
            out_ref=to_uri(istft_out),
            fs=fs,
            frame_len=256,
            hop_len=64,
            n_fft=256,
            window="hann",
            center=True,
            length=x.shape[-1],
        )
        self.assertTrue(istft_result["ok"])

        x_hat = np.load(istft_out)
        noise = np.linalg.norm(x - x_hat)
        snr_db = 20.0 * np.log10(np.linalg.norm(x) / max(noise, 1e-15))
        self.assertGreaterEqual(snr_db, 60.0)

    def test_spl_and_log_mel_spectrogram(self) -> None:
        pressure = np.full(512, 2e-4, dtype=np.float64)
        pressure_path = self.tmp_path / "pressure.npy"
        np.save(pressure_path, pressure)
        write_meta(pressure_path, fs=8000.0, units="Pa")

        spl_out = self.tmp_path / "spl.npy"
        spl_result = spl(x_ref=to_uri(pressure_path), out_ref=to_uri(spl_out), ref_pa=2e-5, weighting="Z")
        self.assertTrue(spl_result["ok"])
        self.assertAlmostEqual(float(np.load(spl_out)), 20.0, places=5)

        fs = 8000.0
        t = np.arange(0, 1024, dtype=np.float64) / fs
        x = np.sin(2 * np.pi * 440.0 * t).astype(np.float64)
        x_path = self.tmp_path / "x_logmel.npy"
        np.save(x_path, x)

        logmel_out = self.tmp_path / "logmel.npy"
        logmel_result = log_mel_spectrogram(
            x_ref=to_uri(x_path),
            out_ref=to_uri(logmel_out),
            fs=fs,
            n_mels=32,
            frame_len=128,
            hop_len=32,
            fmin=0.0,
            fmax=fs / 2.0,
        )
        self.assertTrue(logmel_result["ok"])

        logmel = np.load(logmel_out)
        self.assertEqual(logmel.shape[-2], 32)
        self.assertGreater(logmel.shape[-1], 0)
        self.assertTrue(np.all(np.isfinite(logmel)))

    def test_gcc_phat_estimates_delay(self) -> None:
        fs = 8000.0
        delay_samples = 3
        x = np.zeros(256, dtype=np.float64)
        y = np.zeros(256, dtype=np.float64)
        x[40] = 1.0
        y[40 + delay_samples] = 1.0

        x_path = self.tmp_path / "x_gcc.npy"
        y_path = self.tmp_path / "y_gcc.npy"
        np.save(x_path, x)
        np.save(y_path, y)

        gcc_out = self.tmp_path / "gcc.npy"
        gcc_result = gcc_phat(
            x_ref=to_uri(x_path),
            y_ref=to_uri(y_path),
            out_ref=to_uri(gcc_out),
            fs=fs,
            interp=1,
        )
        self.assertTrue(gcc_result["ok"])
        self.assertGreater(np.load(gcc_out).shape[-1], 0)
        self.assertAlmostEqual(abs(float(gcc_result["tau_seconds"])), delay_samples / fs, places=8)

    def test_fir_apply_and_iir_apply(self) -> None:
        x = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        h = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        b = np.array([1.0], dtype=np.float64)
        a = np.array([1.0, -0.5], dtype=np.float64)

        x_path = self.tmp_path / "x_filter.npy"
        h_path = self.tmp_path / "h.npy"
        b_path = self.tmp_path / "b.npy"
        a_path = self.tmp_path / "a.npy"
        np.save(x_path, x)
        np.save(h_path, h)
        np.save(b_path, b)
        np.save(a_path, a)

        fir_out = self.tmp_path / "fir.npy"
        fir_result = fir_apply(x_ref=to_uri(x_path), h_ref=to_uri(h_path), out_ref=to_uri(fir_out), mode="full")
        self.assertTrue(fir_result["ok"])
        self.assertTrue(np.allclose(np.load(fir_out), np.convolve(x, h, mode="full")))

        iir_out = self.tmp_path / "iir.npy"
        iir_result = iir_apply(
            x_ref=to_uri(x_path),
            b_ref=to_uri(b_path),
            a_ref=to_uri(a_path),
            out_ref=to_uri(iir_out),
        )
        self.assertTrue(iir_result["ok"])
        self.assertTrue(np.allclose(np.load(iir_out), spsig.lfilter(b, a, x)))

        zi = np.array([0.0], dtype=np.float64)
        zi_path = self.tmp_path / "zi.npy"
        np.save(zi_path, zi)
        iir_with_state_out = self.tmp_path / "iir_state.npy"
        iir_state_result = iir_apply(
            x_ref=to_uri(x_path),
            b_ref=to_uri(b_path),
            a_ref=to_uri(a_path),
            out_ref=to_uri(iir_with_state_out),
            zi_ref=to_uri(zi_path),
        )
        self.assertTrue(iir_state_result["ok"])
        self.assertIn("zf_ref", iir_state_result)

    def test_fir_design_accepts_normalized_cutoff_and_filters_signal(self) -> None:
        fs = 8000.0
        t = np.arange(0, 4096, dtype=np.float64) / fs
        x = np.sin(2 * np.pi * 400.0 * t) + 0.75 * np.sin(2 * np.pi * 2400.0 * t)

        x_path = self.tmp_path / "x_lowpass.npy"
        taps_path = self.tmp_path / "lp_taps.npy"
        y_path = self.tmp_path / "y_lowpass.npy"
        np.save(x_path, x)
        write_meta(x_path, fs=fs)

        design_result = fir_design(
            out_ref=to_uri(taps_path),
            n=129,
            cutoff=0.4,
            fs=None,
            pass_zero=True,
            window="hann",
        )
        self.assertTrue(design_result["ok"])
        self.assertIn("normalized digital frequency", " ".join(design_result["warnings"]))

        taps = np.load(taps_path)
        self.assertEqual(taps.shape, (129,))

        apply_result = fir_apply(x_ref=to_uri(x_path), h_ref=to_uri(taps_path), out_ref=to_uri(y_path), mode="same")
        self.assertTrue(apply_result["ok"])

        X = np.fft.rfft(x)
        Y = np.fft.rfft(np.load(y_path))
        freqs = np.fft.rfftfreq(x.shape[-1], d=1.0 / fs)
        low_bin = int(np.argmin(np.abs(freqs - 400.0)))
        high_bin = int(np.argmin(np.abs(freqs - 2400.0)))

        low_gain = abs(Y[low_bin]) / max(abs(X[low_bin]), 1e-12)
        high_gain = abs(Y[high_bin]) / max(abs(X[high_bin]), 1e-12)
        self.assertGreater(low_gain, 0.8)
        self.assertLess(high_gain, 0.1)

    def test_iir_design_supports_ba_and_sos_outputs(self) -> None:
        fs = 8000.0
        t = np.arange(0, 4096, dtype=np.float64) / fs
        x = np.sin(2 * np.pi * 300.0 * t) + 0.5 * np.sin(2 * np.pi * 2500.0 * t)

        x_path = self.tmp_path / "x_iir.npy"
        sos_path = self.tmp_path / "filter_sos.npy"
        ba_path = self.tmp_path / "filter_ba.npz"
        y_sos_path = self.tmp_path / "y_sos.npy"
        y_ba_path = self.tmp_path / "y_ba.npy"
        np.save(x_path, x)
        write_meta(x_path, fs=fs)

        sos_design = iir_design(
            out_ref=to_uri(sos_path),
            ftype="butter",
            order=6,
            cutoff=0.4,
            output="sos",
        )
        self.assertTrue(sos_design["ok"])
        self.assertEqual(np.load(sos_path).shape[-1], 6)

        sos_apply_result = sos_apply(x_ref=to_uri(x_path), sos_ref=to_uri(sos_path), out_ref=to_uri(y_sos_path))
        self.assertTrue(sos_apply_result["ok"])

        ba_design = iir_design(
            out_ref=to_uri(ba_path),
            ftype="butter",
            order=4,
            cutoff=1600.0,
            fs=fs,
            output="ba",
        )
        self.assertTrue(ba_design["ok"])
        self.assertIn("#b", ba_design["b_ref"])
        self.assertIn("#a", ba_design["a_ref"])

        ba_apply_result = iir_apply(
            x_ref=to_uri(x_path),
            b_ref=ba_design["b_ref"],
            a_ref=ba_design["a_ref"],
            out_ref=to_uri(y_ba_path),
        )
        self.assertTrue(ba_apply_result["ok"])

        y_sos = np.load(y_sos_path)
        y_ba = np.load(y_ba_path)
        self.assertEqual(y_sos.shape, x.shape)
        self.assertEqual(y_ba.shape, x.shape)
        self.assertGreater(float(np.std(y_sos)), 0.1)
        self.assertGreater(float(np.std(y_ba)), 0.1)

    def test_resample_poly_and_decimate(self) -> None:
        x = np.random.default_rng(2).standard_normal(300).astype(np.float64)
        x_path = self.tmp_path / "x_resample.npy"
        np.save(x_path, x)
        write_meta(x_path, fs=12000.0)

        poly_out = self.tmp_path / "poly.npy"
        dec_out = self.tmp_path / "dec.npy"

        poly_result = resample_poly(x_ref=to_uri(x_path), out_ref=to_uri(poly_out), up=3, down=2)
        self.assertTrue(poly_result["ok"])
        y_poly = np.load(poly_out)
        self.assertEqual(y_poly.shape[-1], spsig.resample_poly(x, up=3, down=2).shape[-1])

        poly_meta = json.loads(Path(str(poly_out) + ".meta.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(float(poly_meta["fs"]), 18000.0)

        dec_result = decimate(x_ref=to_uri(x_path), out_ref=to_uri(dec_out), factor=3, ftype="fir", zero_phase=True)
        self.assertTrue(dec_result["ok"])
        y_dec = np.load(dec_out)
        self.assertEqual(y_dec.shape[-1], spsig.decimate(x, q=3, ftype="fir", zero_phase=True).shape[-1])

        dec_meta = json.loads(Path(str(dec_out) + ".meta.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(float(dec_meta["fs"]), 4000.0)

    def test_correlate_and_xcorr_normalized(self) -> None:
        x = np.zeros(64, dtype=np.float64)
        y = np.zeros(64, dtype=np.float64)
        x[15] = 1.0
        y[19] = 1.0

        x_path = self.tmp_path / "x_corr.npy"
        y_path = self.tmp_path / "y_corr.npy"
        np.save(x_path, x)
        np.save(y_path, y)

        corr_out = self.tmp_path / "corr.npy"
        xcorr_out = self.tmp_path / "xcorr.npy"

        corr_result = correlate(
            x_ref=to_uri(x_path),
            y_ref=to_uri(y_path),
            out_ref=to_uri(corr_out),
            mode="full",
            method="direct",
        )
        xcorr_result = xcorr_normalized(
            x_ref=to_uri(x_path),
            y_ref=to_uri(y_path),
            out_ref=to_uri(xcorr_out),
            max_lag=8,
        )

        self.assertTrue(corr_result["ok"])
        self.assertTrue(xcorr_result["ok"])

        corr = np.load(corr_out)
        xcorr = np.load(xcorr_out)
        corr_expected = spsig.correlate(x, y, mode="full", method="direct")
        lags = np.arange(-(y.shape[0] - 1), x.shape[0], dtype=np.int64)
        xcorr_expected = corr_expected / np.sqrt(np.sum(x**2) * np.sum(y**2))
        xcorr_expected = xcorr_expected[np.abs(lags) <= 8]

        self.assertTrue(np.allclose(corr, corr_expected))
        self.assertTrue(np.allclose(xcorr, xcorr_expected))
        self.assertAlmostEqual(float(np.max(np.abs(xcorr))), 1.0, places=7)

    def test_hilbert_and_instantaneous_features(self) -> None:
        fs = 4000.0
        n = 2048
        t = np.arange(n, dtype=np.float64) / fs
        tone_hz = 123.0
        x = np.cos(2.0 * np.pi * tone_hz * t)

        x_path = self.tmp_path / "x_hilbert.npy"
        np.save(x_path, x)
        write_meta(x_path, fs=fs)

        xa_out = self.tmp_path / "xa.npy"
        amp_out = self.tmp_path / "amp.npy"
        phase_out = self.tmp_path / "phase.npy"
        freq_out = self.tmp_path / "freq.npy"

        hilbert_result = hilbert(x_ref=to_uri(x_path), out_ref=to_uri(xa_out))
        self.assertTrue(hilbert_result["ok"])

        amp_result = instantaneous_amplitude(xa_ref=to_uri(xa_out), out_ref=to_uri(amp_out))
        phase_result = instantaneous_phase(xa_ref=to_uri(xa_out), out_ref=to_uri(phase_out), unwrap=True)
        freq_result = instantaneous_frequency(xa_ref=to_uri(xa_out), out_ref=to_uri(freq_out), fs=fs, diff_method="central")

        self.assertTrue(amp_result["ok"])
        self.assertTrue(phase_result["ok"])
        self.assertTrue(freq_result["ok"])

        xa = np.load(xa_out)
        amp = np.load(amp_out)
        phase = np.load(phase_out)
        inst_freq = np.load(freq_out)

        self.assertTrue(np.iscomplexobj(xa))
        self.assertTrue(np.allclose(np.real(xa), x, atol=1e-10))
        self.assertAlmostEqual(float(np.mean(amp[128:-128])), 1.0, places=2)
        self.assertGreater(float(np.median(np.diff(phase[128:-128]))), 0.0)
        self.assertAlmostEqual(float(np.mean(inst_freq[128:-128])), tone_hz, delta=1.0)

    def test_rms_peak_and_db_amplitude(self) -> None:
        x = np.array([1.0, -1.0, 2.0, -2.0], dtype=np.float32)
        x_path = self.tmp_path / "x.npy"
        np.save(x_path, x)

        rms_out = self.tmp_path / "rms.npy"
        peak_out = self.tmp_path / "peak.npy"
        db_out = self.tmp_path / "db.npy"

        rms_result = rms(x_ref=to_uri(x_path), out_ref=to_uri(rms_out))
        peak_result = peak(x_ref=to_uri(x_path), out_ref=to_uri(peak_out))
        db_result = db_amplitude(x_ref=to_uri(x_path), out_ref=to_uri(db_out), ref=1.0, amin=1e-12)

        self.assertTrue(rms_result["ok"])
        self.assertTrue(peak_result["ok"])
        self.assertTrue(db_result["ok"])

        self.assertAlmostEqual(float(np.load(rms_out)), float(np.sqrt((1 + 1 + 4 + 4) / 4)))
        self.assertAlmostEqual(float(np.load(peak_out)), 2.0)
        self.assertAlmostEqual(float(np.load(db_out)[0]), 0.0, places=6)
        self.assertAlmostEqual(float(np.load(db_out)[2]), 20.0 * np.log10(2.0), places=6)

    def test_invalid_reference_scheme_returns_error(self) -> None:
        result = rms(x_ref="/tmp/x.npy", out_ref=to_uri(self.tmp_path / "out.npy"))
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "E_REF_INVALID")

    def test_server_main_list_tools(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exit_code = acoustic_server.main(["--list-tools"])

        output = stdout.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertIn("stft\t", output)
        self.assertIn("gcc_phat\t", output)
        self.assertIn("fir_design\t", output)
        self.assertIn("iir_design\t", output)
        self.assertIn("sos_apply\t", output)
        self.assertIn("fft\t", output)
        self.assertIn("coherence\t", output)
        self.assertIn("instantaneous_frequency\t", output)
        self.assertIn("envelope\t", output)
        self.assertIn("spectral_peak_pick\t", output)
        self.assertIn("partial_track\t", output)
        self.assertIn("sideband_detect\t", output)
        self.assertIn("cepstrum\t", output)
        self.assertIn("modulation_spectrum\t", output)
        self.assertIn("click_detect\t", output)
        self.assertIn("ringdown_ping_detect\t", output)
        self.assertIn("pulse_train_detect\t", output)
        self.assertIn("soi_detect\t", output)
        self.assertIn("whistle_track\t", output)
        self.assertIn("fm_sweep_detect\t", output)
        self.assertIn("transient_call_segment\t", output)
        self.assertIn("chorus_detect\t", output)
        self.assertIn("biologic_periodicity\t", output)
        self.assertIn("bioacoustic_class_summary\t", output)
        self.assertIn("read_image\t", output)
        self.assertIn("crop_plot_region\t", output)
        self.assertIn("spectrogram_image_to_matrix\t", output)
        self.assertIn("save_matplotlib_plot\t", output)
        self.assertIn("save_spectrogram_image\t", output)
        self.assertIn("calibrate_spectrogram_axes\t", output)
        self.assertIn("summarize_spectrogram_matrix\t", output)
        self.assertIn("tdoa_from_gcc\t", output)
        self.assertIn("covariance_matrix\t", output)
        self.assertIn("cross_spectral_matrix\t", output)
        self.assertIn("steering_vector\t", output)
        self.assertIn("harmonic_grouping\t", output)
        self.assertIn("inharmonic_series_fit\t", output)
        self.assertIn("intermodulation_detect\t", output)
        self.assertIn("lofar_spectrogram\t", output)
        self.assertIn("demon_demodulate\t", output)
        self.assertIn("tonal_track\t", output)
        self.assertIn("order_track\t", output)
        self.assertIn("bispectrum\t", output)
        self.assertIn("cfar_detect\t", output)
        self.assertIn("energy_detect\t", output)
        self.assertIn("line_detect\t", output)
        self.assertIn("mean\t", output)
        self.assertIn("percentile\t", output)
        self.assertIn("snr_estimate\t", output)
        self.assertIn("noise_floor_estimate\t", output)
        self.assertIn("array_head\t", output)
        self.assertIn("topk_rows\t", output)
        self.assertIn("write_array_literal\t", output)
        self.assertIn("write_text\t", output)

    def test_list_files_non_recursive(self) -> None:
        root = self.tmp_path / "scan_root"
        nested = root / "nested"
        nested.mkdir(parents=True)
        (root / "a.txt").write_text("a", encoding="utf-8")
        (root / "b.npy").write_text("b", encoding="utf-8")
        (nested / "c.txt").write_text("c", encoding="utf-8")

        result = list_files(directory_path=str(root), recursive=False)
        self.assertTrue(result["ok"])
        self.assertEqual(result["count"], 2)
        self.assertEqual(
            result["files"],
            sorted([str((root / "a.txt").resolve()), str((root / "b.npy").resolve())]),
        )

    def test_list_files_recursive_and_not_found(self) -> None:
        root = self.tmp_path / "scan_recursive"
        nested = root / "nested"
        nested.mkdir(parents=True)
        (root / "a.txt").write_text("a", encoding="utf-8")
        (nested / "b.txt").write_text("b", encoding="utf-8")

        recursive_result = list_files(directory_path=str(root), recursive=True)
        self.assertTrue(recursive_result["ok"])
        self.assertEqual(recursive_result["count"], 2)
        self.assertEqual(
            recursive_result["files"],
            sorted([str((root / "a.txt").resolve()), str((nested / "b.txt").resolve())]),
        )

        missing_result = list_files(directory_path=str(self.tmp_path / "does_not_exist"), recursive=True)
        self.assertFalse(missing_result["ok"])
        self.assertEqual(missing_result["error"]["code"], "E_REF_NOT_FOUND")

    def test_write_and_read_wav(self) -> None:
        x = np.stack(
            [
                np.linspace(-0.25, 0.25, 1024, dtype=np.float32),
                np.linspace(0.25, -0.25, 1024, dtype=np.float32),
            ],
            axis=0,
        )
        x_path = self.tmp_path / "stereo.npy"
        np.save(x_path, x)

        wav_path = self.tmp_path / "audio.wav"
        write_result = write_wav(
            x_ref=to_uri(x_path),
            out_ref=to_uri(wav_path),
            fs=16000,
            axis_time=-1,
            subtype="FLOAT",
        )
        self.assertTrue(write_result["ok"])
        self.assertTrue(wav_path.exists())

        out_array = self.tmp_path / "read.npy"
        read_result = read_wav(in_ref=to_uri(wav_path), out_ref=to_uri(out_array), mono=False, dtype="float32")
        self.assertTrue(read_result["ok"])

        y = np.load(out_array)
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(np.allclose(y, x, atol=1e-6))

        meta = json.loads(Path(str(out_array) + ".meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["tool"], "read_wav")
        self.assertEqual(meta["fs"], 16000.0)

    def test_wav_sample_rate(self) -> None:
        x = np.linspace(-0.1, 0.1, 400, dtype=np.float32)
        x_path = self.tmp_path / "wav_sr.npy"
        np.save(x_path, x)

        wav_path = self.tmp_path / "wav_sr.wav"
        write_result = write_wav(
            x_ref=to_uri(x_path),
            out_ref=to_uri(wav_path),
            fs=2000,
            axis_time=-1,
            subtype="FLOAT",
        )
        self.assertTrue(write_result["ok"])

        sample_rate_result = wav_sample_rate(in_ref=to_uri(wav_path))
        self.assertTrue(sample_rate_result["ok"])
        self.assertEqual(sample_rate_result["sample_rate_hz"], 2000.0)
        self.assertEqual(sample_rate_result["frames"], 400)
        self.assertEqual(sample_rate_result["channels"], 1)
        self.assertAlmostEqual(sample_rate_result["duration_s"], 0.2)

    def test_write_and_read_text(self) -> None:
        answer_path = self.tmp_path / "answer.txt"
        write_result = write_text(text="Maximum dB is 4.2 dB", out_ref=to_uri(answer_path))
        self.assertTrue(write_result["ok"])
        self.assertTrue(answer_path.exists())
        self.assertEqual(answer_path.read_text(encoding="utf-8"), "Maximum dB is 4.2 dB")

        read_result = read_text(in_ref=to_uri(answer_path), max_chars=1024)
        self.assertTrue(read_result["ok"])
        self.assertEqual(read_result["text"], "Maximum dB is 4.2 dB")
        self.assertFalse(read_result["truncated"])

        read_truncated = read_text(in_ref=to_uri(answer_path), max_chars=8)
        self.assertTrue(read_truncated["ok"])
        self.assertEqual(read_truncated["text"], "Maximum ")
        self.assertTrue(read_truncated["truncated"])

    def test_scalar_to_text(self) -> None:
        scalar_path = self.tmp_path / "scalar.npy"
        np.save(scalar_path, np.array([3.14159], dtype=np.float64))

        answer_path = self.tmp_path / "scalar_answer.txt"
        result = scalar_to_text(
            x_ref=to_uri(scalar_path),
            out_ref=to_uri(answer_path),
            label="Maximum dB",
            units="dB",
            precision=2,
        )
        self.assertTrue(result["ok"])
        self.assertAlmostEqual(float(result["value"]), 3.14159, places=5)
        self.assertEqual(result["text"], "Maximum dB: 3.14 dB")
        self.assertEqual(answer_path.read_text(encoding="utf-8"), "Maximum dB: 3.14 dB\n")

        meta = json.loads(Path(str(answer_path) + ".meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["tool"], "scalar_to_text")
        self.assertEqual(meta["format"], "text")
        self.assertEqual(meta["value"], 3.14159)

    def test_write_array_literal_array_head_and_topk_rows(self) -> None:
        literal_path = self.tmp_path / "literal.npy"
        literal_result = write_array_literal(
            values=[[1.0, 5.0], [2.0, 3.0], [3.0, 9.0]],
            out_ref=to_uri(literal_path),
            dtype="float64",
            units="score",
        )
        self.assertTrue(literal_result["ok"])

        literal = np.load(literal_path)
        self.assertEqual(literal.shape, (3, 2))
        self.assertTrue(np.allclose(literal[:, 1], np.array([5.0, 3.0, 9.0], dtype=np.float64)))

        head_result = array_head(x_ref=to_uri(literal_path), rows=2, cols=2)
        self.assertTrue(head_result["ok"])
        self.assertEqual(head_result["shape"], [3, 2])
        self.assertEqual(head_result["values"], [[1.0, 5.0], [2.0, 3.0]])
        self.assertTrue(head_result["truncated_rows"])

        table_path = self.tmp_path / "lines.npy"
        table = np.array(
            [
                [10.0, 0.1, 12.0],
                [20.0, 0.2, 4.0],
                [30.0, 0.3, 18.0],
            ],
            dtype=np.float64,
        )
        np.save(table_path, table)
        write_meta(table_path, columns=["freq_hz", "drift_hz_s", "score"], axis_time=None, units="line-table", channels=[])

        top_path = self.tmp_path / "top.npy"
        top_result = topk_rows(x_ref=to_uri(table_path), out_ref=to_uri(top_path), k=2, column=2, descending=True)
        self.assertTrue(top_result["ok"])
        self.assertEqual(top_result["selected_indices"], [2, 0])
        self.assertEqual([row["score"] for row in top_result["rows"]], [18.0, 12.0])

        top = np.load(top_path)
        self.assertTrue(np.allclose(top[:, 0], np.array([30.0, 10.0], dtype=np.float64)))

    def test_mean_percentile_and_envelope(self) -> None:
        x = np.array([[1.0, 2.0, 3.0], [4.0, 6.0, 8.0]], dtype=np.float64)
        x_path = self.tmp_path / "stats.npy"
        np.save(x_path, x)

        mean_path = self.tmp_path / "mean.npy"
        mean_result = mean(x_ref=to_uri(x_path), out_ref=to_uri(mean_path), axis=-1, keepdims=False)
        self.assertTrue(mean_result["ok"])
        self.assertTrue(np.allclose(np.load(mean_path), np.array([2.0, 6.0], dtype=np.float64)))

        pct_path = self.tmp_path / "pct.npy"
        pct_result = percentile(x_ref=to_uri(x_path), out_ref=to_uri(pct_path), p=50.0, axis=-1, keepdims=False)
        self.assertTrue(pct_result["ok"])
        self.assertTrue(np.allclose(np.load(pct_path), np.array([2.0, 6.0], dtype=np.float64)))

        fs = 400.0
        t = np.arange(0, 1.0, 1.0 / fs, dtype=np.float64)
        carrier = 1.0 + 0.5 * np.sin(2.0 * np.pi * 5.0 * t)
        x_env = carrier * np.sin(2.0 * np.pi * 40.0 * t)
        env_path = self.tmp_path / "env_in.npy"
        np.save(env_path, x_env.astype(np.float64))
        write_meta(env_path, fs=fs, units="normalized")

        out_path = self.tmp_path / "env.npy"
        env_result = envelope(x_ref=to_uri(env_path), out_ref=to_uri(out_path), method="hilbert", lp_cutoff=10.0)
        self.assertTrue(env_result["ok"])

        envelope_out = np.load(out_path)
        corr = np.corrcoef(envelope_out, carrier)[0, 1]
        self.assertGreater(float(corr), 0.95)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is required for MP3 tests")
    def test_write_and_read_mp3(self) -> None:
        fs = 16000
        t = np.arange(0, fs // 4, dtype=np.float32) / fs
        x = (0.2 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
        x_path = self.tmp_path / "tone.npy"
        np.save(x_path, x)

        mp3_path = self.tmp_path / "tone.mp3"
        write_result = write_mp3(x_ref=to_uri(x_path), out_ref=to_uri(mp3_path), fs=fs, axis_time=-1, bitrate_kbps=128)
        self.assertTrue(write_result["ok"])
        self.assertTrue(mp3_path.exists())

        out_array = self.tmp_path / "tone_from_mp3.npy"
        read_result = read_mp3(in_ref=to_uri(mp3_path), out_ref=to_uri(out_array), mono=True, dtype="float32")
        self.assertTrue(read_result["ok"])

        y = np.load(out_array)
        self.assertEqual(y.ndim, 1)
        self.assertGreater(y.size, 0)
        self.assertGreater(float(np.max(np.abs(y))), 0.01)


if __name__ == "__main__":
    unittest.main()
