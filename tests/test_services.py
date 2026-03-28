from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from acoustic_mcp.services import (
    db_amplitude,
    fftfreq,
    list_files,
    peak,
    read_mp3,
    read_wav,
    rms,
    window_hann,
    write_mp3,
    write_wav,
)


def to_uri(path: Path) -> str:
    return f"file://{path}"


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
