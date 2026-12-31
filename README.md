# VibSplit Audit

VibSplit Audit is an offline Python CLI for evaluating rotating-machine vibration classifiers. It answers a specific question: how well does a baseline classify a recording when its run, machine, or operating condition was kept out of training? It saves split membership, feature preprocessing, per-run predictions, and review flags in an inspectable JSON report.

Use it for education and research. Field maintenance and safety decisions require independently validated systems.

## Quickstart

Use Python 3.11 or newer. From the extracted project directory, create and activate an environment:

| Platform | Create | Activate |
| --- | --- | --- |
| Windows PowerShell | `py -3.11 -m venv .venv` | `.\.venv\Scripts\Activate.ps1` |
| Linux/macOS | `python3 -m venv .venv` | `source .venv/bin/activate` |

```console
python -m pip install .
vibsplit-audit demo --output demo-report.json
python -m unittest discover -s tests -v
```

The demo runs locally on CPU and generates all of its signals from seed 42. Use a fresh output filename for each run. You can also invoke the CLI with `python -m vibsplit_audit`. If PowerShell blocks activation, run `.\.venv\Scripts\python.exe -m pip install .` and `.\.venv\Scripts\python.exe -m vibsplit_audit demo --output demo-report.json` directly.

```text
Source: simulation
Grouped split: 72 train runs, 6 test runs, 48 excluded runs
Grouped macro F1: 0.556 (run), 0.686 (window)
Review flags: 3/6 runs
Leakage demonstration only: random-window macro F1 0.876, 89/90 test windows share raw samples with training
Report: demo-report.json
```

The simulation produces healthy vibration, increased shaft-frequency amplitude for imbalance, and periodic impacts that excite a damped resonance. Machine gain, background vibration, shaft speed and noise vary. Signals use arbitrary units. Machine M07 at high speed is the test set. The baseline that always picks the most frequent training label scored 0.167 run-level macro F1. The classifier mislabeled both healthy test runs as impacts and flagged three of the six runs for review. The sample report is in [examples/demo-report.json](examples/demo-report.json).

## Evaluate your recordings

Create a UTF-8 CSV manifest with one row per independent recording, one sensor channel, and the same sample rate for every row. Use stable IDs for physical machines. If a single acquisition was divided into several files, join it into one recording before evaluation. Include only labeled recordings you have permission to use.

```csv
run_id,machine,condition,label,sample_rate_hz,path,mat_key
r01,rig-A,low,healthy,2048,signals/r01.csv,
r02,rig-A,low,imbalance,2048,signals/r02.mat,acceleration
```

Paths are resolved relative to the manifest directory. Use `--allow-external-paths` for a trusted manifest that refers to files outside that directory. Signal CSVs begin with the single header `value`, followed by one finite sample per line. MATLAB v4 and v5-family files use the exact `mat_key` for a numeric row or column vector. The example rows show the input format. Supply enough recordings to represent every class in both partitions.

The CLI accepts up to 1,024 recordings and 10 million decoded samples per manifest, with a 2 MiB limit for the manifest and 64 MiB per signal file. The evaluation limits window size to 65,536 samples and bounds the combined workload across windows, window samples and class scores. Increase the hop or reduce the number of recordings if your analysis reaches a workload limit.

```console
vibsplit-audit evaluate manifest.csv --source measured --test-machine rig-B --test-condition high --output held-out.json
```

Use `--test-run`, `--test-machine`, or `--test-condition` to hold out that grouping. Repeat a flag to select multiple values. A single grouping protects that axis plus run identity. When both machine and condition are selected, recordings matching both go to test, recordings matching neither go to train, and partial matches are excluded. Every selected value must occur in the test partition. The report lists overlaps on all three axes so you can see what was actually held out.

### Measured data example

Use the [CWRU data download hub](https://engineering.case.edu/bearingdatacenter/download-data-file) and the [12 kHz drive-end fault table](https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data). In the 0.007-inch fault section, download the inner race, ball, and centered outer race (@6:00) files for the four loads. Save the numeric filenames listed in [examples/cwru-12k.csv](examples/cwru-12k.csv) in `examples/cwru-files/`. The source provides downloadable data. No redistribution license was established from the source pages, so the package carries the manifest and instructions only.

```console
vibsplit-audit evaluate examples/cwru-12k.csv --source measured --test-condition 3hp --window 2048 --hop 1024 --output cwru-report.json
```

A local run on the 12 original files trained on nine recordings at 0–2 hp and held out three recordings at 3 hp. All three test recordings were classified correctly, with one recording for each of the three tested fault classes. Their 354 overlapping windows were also classified correctly. The same lab rig appears in both partitions, and the same seeded defects may recur across loads. This is a small adapter and load-holdout check on one rig. It provides no estimate of cross-machine, cross-specimen or field performance. [CWRU Bearing Data Center overview](https://engineering.case.edu/bearingdatacenter/welcome)

## Method

- Partition whole recordings before windowing. Report shared train/test IDs on every axis and the number of test windows that share samples with a training window of the same run. Reject reused signal files, repeated run IDs, and exactly duplicate decoded recordings. The grouping guarantee depends on accurate acquisition metadata. Different extracts from the same signal or repeated measurements on the same component can still be related.
- Compute DC-centered RMS, peak-to-RMS crest factor, and excess kurtosis on each full window. From the one-sided Hann-tapered FFT power, compute the strongest non-DC frequency, spectral centroid, and energy fractions below 10% and at or above 30% of Nyquist. Drop incomplete tails. Constant windows fail with the run ID so a flatline can be investigated.
- Fit a standard scaler and logistic regression on training windows only. Classifier weights give each training run equal total weight. Report the scaler statistics and number of fit windows. Coefficients correspond to features in standardized units, in the coefficient class order given in the report.
- Average class scores within each test run. Report macro F1, balanced accuracy, confusion matrices and predictions. Flag a run if its top mean score is below 0.60, fewer than two-thirds of its windows agree with the run label prediction, or more than 25% of its windows have a feature outside the training min/max. These inspection heuristics use uncalibrated scores and simple feature ranges. Three unflagged simulated predictions are too few to estimate reliability.
- The optional random-window comparison draws from the same eligible recordings with the same number of test windows. It counts shared run IDs and test windows with any training sample overlap. Its scores illustrate a flawed evaluation protocol. The size of the score difference also reflects the change in operating condition and machine mix.

### Scope and related tools

This is a fixed-baseline evaluation tool for labeled, single-channel recordings. It leaves out remaining useful life estimation, sensor synchronization, confidence calibration and online monitoring. Absolute frequency features depend on speed and sampling rate. Report measurements for the chosen rig, specimens, and operating range, and retain an independent test set when tuning settings.

[Vibdata](https://github.com/ivarejao/vibdata) offers a common interface for vibration datasets and transforms. [Bearing-fault-diagnosis-datasets](https://github.com/fonderxu/Bearing-fault-diagnosis-datasets) packages benchmark data loading and segmentation. VibSplit Audit's focus is a small, dataset-agnostic CLI with explicit pre-window holdouts, train-fit evidence, and a report that quantifies shared samples in a leaky comparison.

- [scikit-learn guidance on grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)
- [Impact of Data Leakage in Vibration Signals Used for Bearing Fault Diagnosis](https://prod-ms-be.lib.mcmaster.ca/server/api/core/bitstreams/464bbf81-0c76-4adc-9942-f07cc5a05954/content#page=1)

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and [TESTING.md](TESTING.md). Project code is released under the [MIT License](LICENSE). Codex assisted with research, implementation, documentation and tests for this initial draft.
