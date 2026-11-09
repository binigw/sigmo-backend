"""Sigmo V2 — DSP pipeline verification harness.

Physically-modeled reference waveforms (NOT production data, never
persisted) validate that each DSP stage detects known injected fault
signatures:

  T1: fundamental tracking accuracy at 50 Hz and VFD 37.5 Hz
  T2: Zoom FFT resolves 2sf broken-rotor-bar sidebands at +/-2 Hz
  T3: Hilbert envelope recovers a 107 Hz BPFO bearing signature
  T4: THD computation matches analytically injected harmonics
  T5: phase unbalance and inrush gates
"""
from __future__ import annotations

import sys
import numpy as np

sys.path.insert(0, "/home/user/sigmo_v2")

from backend.config import DSP
from backend.dsp.pipeline import (
    analyze_three_phase,
    compute_thd_percent,
    detect_inrush,
    hilbert_envelope_spectrum,
    phase_current_unbalance_percent,
    track_fundamental,
    wavelet_denoise,
    zoom_fft,
    rotor_sideband_ratio_db,
)

FS = DSP.sampling_rate_hz
N = 32_768
T = np.arange(N) / FS
RNG = np.random.default_rng(42)  # measurement-noise model for the test rig


def sine(f: float, a: float = 10.0, phase: float = 0.0) -> np.ndarray:
    return a * np.sin(2 * np.pi * f * T + phase)


def noise(scale: float = 0.05) -> np.ndarray:
    return RNG.normal(0.0, scale, N)


failures: list[str] = []


def check(name: str, condition: bool, detail: str) -> None:
    tag = "PASS" if condition else "FAIL"
    print(f"[{tag}] {name}: {detail}")
    if not condition:
        failures.append(name)


# T1 — fundamental tracking (DOL 50 Hz and VFD 37.5 Hz)
for f_true in (50.0, 37.5):
    sig = sine(f_true) + noise()
    f_est, amp = track_fundamental(wavelet_denoise(sig), FS)
    check(
        f"T1 fundamental {f_true} Hz",
        abs(f_est - f_true) < 0.05,
        f"estimated {f_est:.4f} Hz (err {abs(f_est - f_true) * 1000:.1f} mHz)",
    )

# T2 — Zoom FFT resolves 2sf rotor sidebands (slip freq 2 Hz, -40 dB)
f1 = 50.0
sideband_amp = 10.0 * 10 ** (-40 / 20)
rotor_sig = (
    sine(f1)
    + sideband_amp * np.sin(2 * np.pi * (f1 - 2.0) * T)
    + sideband_amp * np.sin(2 * np.pi * (f1 + 2.0) * T)
    + noise()
)
zf, zm = zoom_fft(wavelet_denoise(rotor_sig), FS, center_hz=f1)
sb_db = rotor_sideband_ratio_db(zf, zm, f1)
check(
    "T2 rotor 2sf sideband detection",
    -46.0 < sb_db < -34.0,
    f"measured sideband ratio {sb_db:.1f} dB (injected -40 dB)",
)
healthy_zf, healthy_zm = zoom_fft(wavelet_denoise(sine(f1) + noise()), FS, f1)
healthy_db = rotor_sideband_ratio_db(healthy_zf, healthy_zm, f1)
check(
    "T2 healthy motor sideband floor",
    healthy_db < -50.0,
    f"healthy floor {healthy_db:.1f} dB (must be < -50 dB)",
)

# T3 — Hilbert envelope recovers BPFO 107 Hz modulation of a 1 kHz carrier
bpfo = 107.0
carrier = 0.5 * np.sin(2 * np.pi * 1000.0 * T)
bearing_sig = sine(f1) + carrier * (1.0 + 0.8 * np.sin(2 * np.pi * bpfo * T)) + noise()
ef, em = hilbert_envelope_spectrum(bearing_sig, FS)
band = (ef > 5.0)
peak_hz = float(ef[band][np.argmax(em[band])])
check(
    "T3 Hilbert envelope BPFO",
    abs(peak_hz - bpfo) < 1.0,
    f"envelope peak {peak_hz:.2f} Hz (injected {bpfo} Hz)",
)

# T4 — THD with injected 3rd (5%) and 5th (3%) harmonics -> 5.83%
thd_sig = sine(f1, 10.0) + sine(150.0, 0.5) + sine(250.0, 0.3) + noise(0.01)
thd = compute_thd_percent(thd_sig, FS, 50.0)
expected_thd = 100.0 * np.sqrt(0.5**2 + 0.3**2) / 10.0
check(
    "T4 THD accuracy",
    abs(thd - expected_thd) < 0.4,
    f"measured {thd:.2f}% (analytic {expected_thd:.2f}%)",
)

# T5 — unbalance + inrush gates
unb = phase_current_unbalance_percent((10.0, 10.0, 9.0))
check("T5 unbalance", abs(unb - 6.897) < 0.05, f"{unb:.3f}% (analytic 6.897%)")
inrush_sig = np.concatenate([sine(f1, 60.0)[: N // 4], sine(f1, 10.0)[: 3 * N // 4]])
check("T5 inrush detected", detect_inrush(inrush_sig), "6x startup surge flagged")
check("T5 steady not flagged", not detect_inrush(sine(f1) + noise()), "steady state clean")

# Full three-phase integration
result = analyze_three_phase(
    sine(f1, 10.0, 0.0) + noise(),
    sine(f1, 10.0, -2 * np.pi / 3) + noise(),
    sine(f1, 9.5, 2 * np.pi / 3) + noise(),
)
check(
    "T6 three-phase integration",
    abs(result.mean_fundamental_hz - 50.0) < 0.05
    and 3.0 < result.current_unbalance_percent < 4.0
    and not result.inrush_detected,
    f"fund {result.mean_fundamental_hz:.3f} Hz, unbalance "
    f"{result.current_unbalance_percent:.2f}%, inrush {result.inrush_detected}",
)

print()
if failures:
    print(f"RESULT: {len(failures)} FAILURE(S): {failures}")
    sys.exit(1)
print("RESULT: ALL DSP PIPELINE TESTS PASSED")
