"""Read one sensor channel per recording, with explicit provenance metadata."""

import csv
from dataclasses import dataclass
from hashlib import sha256
from math import prod
from pathlib import Path
from stat import S_ISREG
from struct import error as StructError
from zlib import error as CompressionError

import numpy as np
from scipy.io import loadmat, whosmat
from scipy.io.matlab import MatReadError


@dataclass(frozen=True)
class Run:
    run_id: str
    machine: str
    condition: str
    label: str
    sample_rate_hz: float
    samples: np.ndarray


_REQUIRED = ("run_id", "machine", "condition", "label", "sample_rate_hz", "path")
_MAT_NUMERIC = {"double", "single", "int8", "uint8", "int16", "uint16",
                "int32", "uint32", "int64", "uint64"}
MAX_RUNS = 1024
MAX_SAMPLES = 10_000_000
MAX_SIGNAL_BYTES = 64 * 1024 * 1024
MAX_MANIFEST_BYTES = 2 * 1024 * 1024
MAX_METADATA_CHARS = 128


def _check_file(path: Path, limit: int) -> None:
    info = path.stat()
    if not S_ISREG(info.st_mode):
        raise ValueError("expected a regular file")
    if info.st_size > limit:
        raise ValueError(f"file exceeds the {limit // (1024 * 1024)} MiB size limit")


def _read_signal(path: Path, key: str, sample_limit: int) -> np.ndarray:
    suffix = path.suffix.lower()
    _check_file(path, MAX_SIGNAL_BYTES)
    if suffix == ".csv" and not key:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            if handle.readline(257).strip() != "value":
                raise ValueError("signal CSV must begin with the header 'value'")

            def samples():
                for index in range(sample_limit + 1):
                    line = handle.readline(257)
                    if not line:
                        return
                    if index == sample_limit:
                        raise ValueError(f"signal exceeds the remaining {sample_limit:,}-sample budget")
                    if len(line) > 256:
                        raise ValueError("signal CSV sample line exceeds 256 characters")
                    yield float(line)

            values = np.fromiter(samples(), dtype=np.float64)
    elif suffix == ".mat" and key:
        with path.open("rb") as handle:
            variables = [(shape, kind) for name, shape, kind in whosmat(handle) if name == key]
            if len(variables) != 1:
                raise ValueError(f"expected exactly one MAT variable {key!r}")
            shape, kind = variables[0]
            if (kind not in _MAT_NUMERIC or len(shape) != 2
                    or min(shape) != 1):
                raise ValueError("expected a nonempty, real-valued signal vector")
            if prod(shape) > sample_limit:
                raise ValueError(f"signal exceeds the remaining {sample_limit:,}-sample budget")
            handle.seek(0)
            values = np.asarray(loadmat(
                handle, variable_names=[key], verify_compressed_data_integrity=True
            )[key]).reshape(-1)
    else:
        raise ValueError("use .csv with an empty mat_key or .mat with a mat_key")
    if values.ndim != 1 or values.size == 0 or values.dtype.kind not in "fiu":
        raise ValueError("expected a nonempty, real-valued signal vector")
    values = values.astype(np.float64, copy=False)
    if not np.isfinite(values).all():
        raise ValueError("signal contains non-finite values")
    return values


def read_manifest(path: Path, *, allow_external_paths: bool = False) -> list[Run]:
    """Load CSV or MATLAB v4/v5-family files already present on disk."""
    manifest = path.resolve()
    _check_file(manifest, MAX_MANIFEST_BYTES)
    runs = []
    paths: set[Path] = set()
    remaining_samples = MAX_SAMPLES
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        columns = reader.fieldnames or []
        if "" in columns or len(set(columns)) != len(columns) or not set(_REQUIRED) <= set(columns):
            raise ValueError("manifest must include unique columns " + ", ".join(_REQUIRED))
        for row in reader:
            try:
                if len(runs) >= MAX_RUNS:
                    raise ValueError(f"manifest exceeds {MAX_RUNS} recordings")
                if None in row or any(row[column] is None for column in columns):
                    raise ValueError("row length does not match the header")
                if any(not row[field].strip() for field in _REQUIRED):
                    raise ValueError("required fields must be nonempty")
                for field in ("run_id", "machine", "condition", "label", "mat_key"):
                    value = row.get(field, "").strip()
                    if len(value) > MAX_METADATA_CHARS or (value and not value.isprintable()):
                        raise ValueError(f"{field} must have at most {MAX_METADATA_CHARS} printable characters")
                signal_path = (manifest.parent / row["path"].strip()).resolve()
                if not allow_external_paths and not signal_path.is_relative_to(manifest.parent):
                    raise ValueError("signal is outside the manifest directory; use --allow-external-paths for trusted inputs")
                if signal_path in paths:
                    raise ValueError("signal file appears in more than one row")
                paths.add(signal_path)
                samples = _read_signal(signal_path, row.get("mat_key", "").strip(), remaining_samples)
                remaining_samples -= samples.size
                runs.append(Run(
                    run_id=row["run_id"].strip(),
                    machine=row["machine"].strip(),
                    condition=row["condition"].strip(),
                    label=row["label"].strip(),
                    sample_rate_hz=float(row["sample_rate_hz"]),
                    samples=samples,
                ))
            except (ValueError, OSError, NotImplementedError, IndexError, TypeError, KeyError,
                    RuntimeError, EOFError, MatReadError, StructError, CompressionError) as exc:
                raise ValueError(f"manifest line {reader.line_num}: {exc}") from exc
    return sorted(runs, key=lambda run: run.run_id)


def validate_runs(runs: list[Run], window: int) -> float:
    """Check run identity, exact duplicate signals and a shared sampling rate."""
    if not runs:
        raise ValueError("provide at least one recording")
    rate = runs[0].sample_rate_hz
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("sample_rate_hz must be finite and positive")
    run_ids: set[str] = set()
    fingerprints: dict[str, str] = {}
    for run in runs:
        if run.run_id in run_ids:
            raise ValueError(f"duplicate run_id {run.run_id!r}")
        run_ids.add(run.run_id)
        if run.sample_rate_hz != rate:
            raise ValueError("all runs must share one sampling rate")
        if run.samples.size < window:
            raise ValueError(f"run {run.run_id!r} is shorter than one window")
        samples = run.samples.astype("<f8", copy=True)
        samples[samples == 0] = 0.0
        digest = sha256(samples).hexdigest()
        if digest in fingerprints:
            raise ValueError(f"runs {fingerprints[digest]!r} and {run.run_id!r} have identical samples")
        fingerprints[digest] = run.run_id
    return rate
