from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from acoustic_mcp.services import db_amplitude, fftfreq, peak, rms, window_hann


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


if __name__ == "__main__":
    unittest.main()
