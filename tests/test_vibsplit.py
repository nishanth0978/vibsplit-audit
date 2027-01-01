import csv
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import savemat

from vibsplit_audit.data import read_manifest, validate_runs
from vibsplit_audit.evaluate import Holdout, _raw_overlap, evaluate, partition_runs
from vibsplit_audit.features import Windows, window_runs
from vibsplit_audit.simulate import simulate


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = simulate(42)

    def test_combined_split_excludes_partial_matches(self):
        split = partition_runs(self.runs, Holdout(("M07",), ("high",)))
        self.assertEqual((len(split.train), len(split.test), len(split.excluded)), (72, 6, 48))
        for field in ("run_id", "machine", "condition"):
            self.assertTrue(
                {getattr(run, field) for run in split.train}.isdisjoint(
                    getattr(run, field) for run in split.test
                )
            )
        self.assertTrue(all((r.machine == "M07") ^ (r.condition == "high") for r in split.excluded))

    def test_run_and_condition_holdouts(self):
        selected = tuple(run.run_id for run in self.runs if run.machine == "M07" and run.condition == "low")
        for holdout in (Holdout(runs=selected), Holdout(conditions=("low",))):
            with self.subTest(holdout=holdout):
                split = partition_runs(self.runs, holdout)
                self.assertFalse(split.excluded)
                self.assertEqual({r.condition for r in split.test}, {"low"})
                self.assertTrue({r.run_id for r in split.train}.isdisjoint(r.run_id for r in split.test))

    def test_unknown_groups_and_missing_classes_fail(self):
        with self.assertRaisesRegex(ValueError, "unknown machine"):
            partition_runs(self.runs, Holdout(machines=("missing",)))
        with self.assertRaisesRegex(ValueError, "must share"):
            partition_runs(self.runs, Holdout(runs=(self.runs[0].run_id,)))

    def test_preprocessing_uses_only_train_inputs(self):
        holdout = Holdout(("M07",), ("high",))
        options = dict(size=512, hop=256, seed=42, source="simulation")
        split = partition_runs(self.runs, holdout)
        original = evaluate(self.runs, holdout, **options)["grouped_evaluation"]
        changed = evaluate(
            split.train + [replace(run, samples=12 * run.samples) for run in split.test]
            + split.excluded, holdout, **options,
        )["grouped_evaluation"]
        self.assertEqual(original["preprocessing"], changed["preprocessing"])
        self.assertEqual(original["coefficients_in_feature_order"], changed["coefficients_in_feature_order"])
        features = window_runs(split.train, 512, 256).features
        np.testing.assert_allclose(original["preprocessing"]["mean_in_feature_order"], features.mean(axis=0))
        self.assertEqual(original["preprocessing"]["scaler_fit_windows"], len(features))
        self.assertTrue(any(row["review_flags"] for row in changed["run_predictions"]))

    def test_run_identity_and_sample_rate_checks(self):
        first, second = self.runs[:2]
        with self.assertRaisesRegex(ValueError, "duplicate run_id"):
            validate_runs([first, first], 512)
        with self.assertRaisesRegex(ValueError, "identical samples"):
            validate_runs([first, replace(second, samples=first.samples.copy())], 512)
        with self.assertRaisesRegex(ValueError, "one sampling rate"):
            validate_runs([first, replace(second, sample_rate_hz=1000)], 512)

    def test_signed_zero_is_not_a_distinct_recording(self):
        first, second = self.runs[:2]
        a = first.samples.copy()
        b = first.samples.copy()
        a[0], b[0] = 0.0, -0.0
        self.assertTrue(np.signbit(b[0]))
        with self.assertRaisesRegex(ValueError, "identical samples"):
            validate_runs([replace(first, samples=a), replace(second, samples=b)], 512)

    def test_excessive_window_work_is_rejected_before_feature_extraction(self):
        with (patch("vibsplit_audit.evaluate.MAX_WINDOWS", 10),
              patch("vibsplit_audit.evaluate.window_runs") as window):
            with self.assertRaisesRegex(ValueError, "window workload"):
                evaluate(
                    self.runs, Holdout(machines=("M07",), conditions=("high",)),
                    size=512, hop=256, seed=42, source="simulation",
                )
            window.assert_not_called()


class FeatureTests(unittest.TestCase):
    def test_sine_has_expected_rms_crest_kurtosis_and_frequency(self):
        run = simulate(42)[0]
        sine = 3.0 + 2.0 * np.sin(2 * np.pi * 64 * np.arange(512) / run.sample_rate_hz)
        result = window_runs([replace(run, samples=sine)], 512, 256)
        np.testing.assert_allclose(result.features[0, :4], [2 ** 0.5, 2 ** 0.5, -1.5, 64])
        self.assertEqual(result.starts.tolist(), [0])

    def test_constant_window_fails_with_run_id(self):
        run = replace(simulate(42)[0], samples=np.ones(512))
        with self.assertRaisesRegex(ValueError, f"{run.run_id}.*constant"):
            window_runs([run], 512, 256)

    def test_power_bands_assign_exact_boundary_bins(self):
        size = 120
        t = np.arange(size) / size
        samples = np.sin(2 * np.pi * 6 * t) + 2 * np.sin(2 * np.pi * 18 * t)
        run = replace(simulate(42)[0], samples=samples, sample_rate_hz=22_050)
        spectrum = np.abs(np.fft.rfft((samples - samples.mean()) * np.hanning(size))) ** 2
        spectrum[0] = 0
        spectrum[1:-1] *= 2
        result = window_runs([run], size, size).features[0]
        np.testing.assert_allclose(result[-2:], [
            spectrum[:6].sum() / spectrum.sum(),
            spectrum[18:].sum() / spectrum.sum(),
        ])

    def test_raw_overlap_counts_strict_intervals_on_the_same_run(self):
        def windows(run_ids, starts):
            return Windows(np.zeros((len(starts), 1)), np.array(["label"] * len(starts)),
                           np.array(run_ids), np.array(starts))
        train = windows(["a", "a"], [32, 96])
        test = windows(["a", "a", "a", "b"], [0, 31, 64, 31])
        self.assertEqual(_raw_overlap(train, test, 32), 1)


class CliTests(unittest.TestCase):
    def invoke(self, *args, io_encoding=None):
        return subprocess.run(
            [sys.executable, "-m", "vibsplit_audit", *map(str, args)],
            capture_output=True, text=True, check=False,
            encoding=io_encoding,
            env={**os.environ, "PYTHONIOENCODING": io_encoding} if io_encoding else None,
        )

    def test_non_ascii_output_path_with_legacy_stdout(self):
        with tempfile.TemporaryDirectory() as scratch:
            output = Path(scratch) / "\u62a5\u544a.json"
            result = self.invoke("demo", "--output", output, io_encoding="cp1252")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(r"\u62a5\u544a.json", result.stdout)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["source"], "simulation")

    def test_demo_report_replays_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as scratch:
            first = Path(scratch) / "first.json"
            second = Path(scratch) / "second.json"
            for output in (first, second):
                result = self.invoke("demo", "--output", output)
                self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            report = json.loads(first.read_text())
            grouped = report["grouped_evaluation"]
            self.assertEqual(report["source"], "simulation")
            self.assertEqual(grouped["shared_ids"], {"run_id": [], "machine": [], "condition": []})
            self.assertEqual(grouped["test_windows_with_overlapping_train_samples"], 0)
            self.assertEqual(grouped["preprocessing"]["scaler_fit_windows"], grouped["train_windows"])
            comparison = report["random_window_leakage_demo"]
            self.assertEqual(comparison["status"], "leakage_demonstration_only")
            self.assertEqual(comparison["test_windows"], grouped["test_windows"])
            self.assertGreater(comparison["test_windows_with_overlapping_train_samples"], 0)
            self.assertEqual(self.invoke("demo", "--output", first).returncode, 2)
            self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_evaluate_cli_loads_csv_and_mat_fixtures(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            rows = [["run_id", "machine", "condition", "label", "sample_rate_hz", "path", "mat_key"]]
            selected = [run for run in simulate(42) if run.machine in {"M01", "M02"} and run.condition == "low"]
            for index, run in enumerate(selected):
                row = [run.run_id, run.machine, run.condition, run.label, run.sample_rate_hz]
                if index % 2:
                    name = f"signal {index}.mat"
                    savemat(root / name, {"X105_DE_time": run.samples[:1024, None]}, do_compression=True)
                    rows.append(row + [name, "X105_DE_time"])
                else:
                    name = f"signal {index}.csv"
                    np.savetxt(root / name, run.samples[:1024], header="value", comments="")
                    rows.append(row + [name, ""])
            manifest, output = root / "manifest.csv", root / "report.json"
            with manifest.open("w", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerows(rows)
            args = ["evaluate", manifest, "--source", "simulation", "--test-machine", "M02", "--output", output]
            result = self.invoke(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(output.read_text())
            grouped = report["grouped_evaluation"]
            self.assertEqual(grouped["shared_ids"], {"run_id": [], "machine": [], "condition": ["low"]})
            self.assertEqual(grouped["test_windows_with_overlapping_train_samples"], 0)
            self.assertEqual(grouped["run_metrics"]["items"], 6)
            self.assertNotIn("random_window_leakage_demo", report)

    def test_manifest_rejects_bad_csv_and_missing_mat_key(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            manifest = root / "manifest.csv"
            header = ["run_id", "machine", "condition", "label", "sample_rate_hz", "path", "mat_key"]
            (root / "bad.csv").write_text("value,other\n0,0\n", encoding="utf-8")
            savemat(root / "bad.mat", {"other": np.arange(512)})
            for row_end in ("\n", "\r\n"):
                for signal, key, message in (
                    ("bad.csv", "", "signal CSV"),
                    ("bad.mat", "missing", "missing"),
                ):
                    with self.subTest(row_end=row_end, signal=signal):
                        with manifest.open("w", newline="", encoding="utf-8") as handle:
                            writer = csv.writer(handle, lineterminator=row_end)
                            writer.writerow(header)
                            writer.writerow(["r1", "machine", "low", "healthy", 1000, signal, key])
                        with self.assertRaisesRegex(ValueError, f"^manifest line 2: .*{message}"):
                            read_manifest(manifest)

    def test_external_signal_paths_require_opt_in(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            private = root / "signal.csv"
            private.write_text("value\n3\n4\n", encoding="utf-8")
            inputs = root / "inputs"
            inputs.mkdir()
            manifest = inputs / "manifest.csv"
            manifest.write_text(
                "run_id,machine,condition,label,sample_rate_hz,path\n"
                "r1,rig,high,ball,12000,../signal.csv\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "outside the manifest directory"):
                read_manifest(manifest)
            runs = read_manifest(manifest, allow_external_paths=True)
            np.testing.assert_array_equal(runs[0].samples, [3, 4])

    def test_csv_and_mat_share_a_bounded_sample_budget(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "first.csv").write_text("value\n1\n2\n", encoding="utf-8")
            savemat(root / "second.mat", {"signal": np.arange(5)}, do_compression=True)
            manifest = root / "manifest.csv"
            manifest.write_text(
                "run_id,machine,condition,label,sample_rate_hz,path,mat_key\n"
                "r1,rig,high,ball,12000,first.csv,\n"
                "r2,rig,low,ball,12000,second.mat,signal\n",
                encoding="utf-8",
            )
            with (patch("vibsplit_audit.data.MAX_SAMPLES", 6),
                  patch("vibsplit_audit.data.loadmat") as decode):
                with self.assertRaisesRegex(ValueError, "line 3.*4-sample budget"):
                    read_manifest(manifest)
                decode.assert_not_called()
            with patch("vibsplit_audit.data.MAX_SAMPLES", 1):
                with self.assertRaisesRegex(ValueError, "line 2.*1-sample budget"):
                    read_manifest(manifest)

    def test_malformed_mat_reports_a_cli_error_without_a_traceback(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "bad.mat").write_bytes(b"\x00\x00\x00")
            manifest = root / "manifest.csv"
            manifest.write_text(
                "run_id,machine,condition,label,sample_rate_hz,path,mat_key\n"
                "r1,rig,high,ball,12000,bad.mat,signal\n",
                encoding="utf-8",
            )
            result = self.invoke(
                "evaluate", manifest, "--source", "simulation", "--test-condition", "high",
                "--output", root / "report.json",
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("manifest line 2", result.stderr)
            self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
