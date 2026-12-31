# Verification

Local verification used Linux x86_64, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. The test suite used one OpenBLAS and OpenMP thread. The GitHub Actions configuration targets Linux and Windows. The hosted workflow and Windows await execution.

```console
$ python -m unittest discover -s tests -v
Ran 16 tests
OK

$ vibsplit-audit demo --output demo-report.json
Source: simulation
Grouped split: 72 train runs, 6 test runs, 48 excluded runs
Grouped macro F1: 0.556 (run), 0.686 (window)
Review flags: 3/6 runs
Leakage demonstration only: random-window macro F1 0.876, 89/90 test windows share raw samples with training

$ vibsplit-audit evaluate examples/cwru-12k.csv --source measured --test-condition 3hp --window 2048 --hop 1024 --output cwru-report.json
Source: measured
Grouped split: 9 train runs, 3 test runs, 0 excluded runs
Grouped macro F1: 1.000 (run), 1.000 (window)
Review flags: 0/3 runs
```

Both grouped evaluations had zero split overlap in run IDs, held-out conditions and identical full raw windows. The synthetic split also held out a machine. The same CWRU rig appears on both sides of the measured split. The scaler fit 1,080 training windows in the simulation and 1,058 in the measured example. A held-out amplitude perturbation test checks that neither preprocessing nor classifier coefficients depend on test features.

The CWRU adapter was replayed with all 12 files available locally. The three held-out observations came from one lab rig, one per fault class. The 354 held-out windows overlap within those recordings. The source archive contains the manifest and instructions for access from Case Western Reserve University. The synthetic report is reproducible with the recorded environment and parameters.
