"""Generate illustrative acceleration signals in arbitrary units."""

import numpy as np

from .data import Run


def simulate(seed: int) -> list[Run]:
    rng = np.random.default_rng(seed)
    rate = 2048
    time = np.arange(4096) / rate
    runs = []
    shaft_rates = {"low": 24, "medium": 31, "high": 39}
    for machine_index in range(1, 8):
        machine = f"M{machine_index:02d}"
        gain = rng.uniform(0.55, 1.6)
        resonance = rng.uniform(350, 460)
        machine_harmonic = rng.uniform(0.04, 0.24)
        background_hz = rng.uniform(205, 275)
        for condition, speed in shaft_rates.items():
            for label in ("healthy", "imbalance", "impacts"):
                for replicate in range(1, 3):
                    shaft_hz = speed + rng.uniform(-1.0, 1.0)
                    phase = rng.uniform(0, 2 * np.pi)
                    amplitude = rng.uniform(0.13, 0.40)
                    if label == "imbalance":
                        amplitude += rng.uniform(0.16, 0.38)
                    signal = amplitude * np.sin(2 * np.pi * shaft_hz * time + phase)
                    signal += machine_harmonic * np.sin(4 * np.pi * shaft_hz * time)
                    signal += rng.uniform(0.02, 0.21) * np.sin(2 * np.pi * background_hz * time)
                    # Periodic impacts excite a damped mechanical resonance.
                    if label == "impacts":
                        period = 1.0 / (3.2 * shaft_hz)
                        since_impact = np.remainder(time + rng.uniform(0, period), period)
                        ringdown = np.exp(-since_impact / 0.0021)
                        signal += rng.uniform(0.30, 0.70) * ringdown * np.sin(
                            2 * np.pi * resonance * since_impact
                        )
                    signal = gain * signal + rng.normal(0, rng.uniform(0.045, 0.14), time.size)
                    runs.append(Run(
                        f"{machine}-{condition}-{label}-{replicate}", machine, condition, label,
                        rate, signal,
                    ))
    return runs
