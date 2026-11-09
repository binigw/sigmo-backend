"""Sigmo V2 — v6 feature-code physics validation (V6 ADDENDUM A1).

Run directly (repo harness convention):
    python3 tests/test_features_v6.py

Reconstructs the A1 synthetic validation after the snapshot-revert loss
(see OPTIMIZATION_REPORT.md section D): a VFD-style rig model with

  * supply fundamental f1 = 32 Hz (2-pole, slip ~3%),
  * shaft rate 31 Hz,
  * a bearing defect impulse train at 5.13x shaft (159.03 Hz) ringing a
    2.6 kHz structural resonance (tau = 0.5 ms decay),
  * a strong 4.0 kHz PWM switching carrier (common-mode, all phases),
  * seeded sensor noise.

and verifies the PWM-safe kurtogram + defect-comb features end-to-end:

  V0  kurtogram geometry (9 bands, 750 Hz - 6 kHz, documented centres)
  V1  117-name contract vs the preserved v6b corpus header (order + names)
  V2  carrier detection: _dominant_hf_carrier finds 4.0 kHz
  V3  PWM-safe band selection: carrier cluster excluded, 2.6 kHz
      resonance band (2250-3000 Hz) wins
  V4  DOL case (no carrier): selection still finds the resonance band
  V5  OUTER-like defect: defect order 5.13x recovered, clean comb
      (no +/-1x sideband energy), guarded 2nd peak = 2x comb line
  V6  INNER-like defect: same defect order, rotating-load-zone AM gives
      strong +/-1x sideband energy (opk1_sb1x_eng, pk2_sb1x_eng) — the
      inner/outer discriminator of A1
  V7  healthy window: finite features, no crash (NaN-safe paths)
  V8  low-sampling-rate gate: fs below the kurtogram floor leaves the
      hfenv block NaN by design (XGBoost-native)
  V9  determinism: identical input -> bit-identical feature dict

The synthetic is a physics fixture (deterministic, seeded), not mock
model output; every check runs the production extraction code.
"""
from __future__ import annotations

import csv
import gzip
import sys

sys.path.insert(0, "/home/user/sigmo_v2")

from pathlib import Path

import numpy as np  # noqa: E402
from scipy import signal as sig  # noqa: E402

from backend.ml.features import (  # noqa: E402
    FEATURE_NAMES,
    META_COLUMNS,
    _dominant_hf_carrier,
    _select_resonance_band,
    extract_window_features,
)

FS = 25_600.0
T = 4.0
N = int(FS * T)
F1 = 32.0          # supply fundamental (VFD, 2-pole)
F_SHAFT = 31.0     # shaft rate (slip 3.1%)
DEFECT_ORDER = 5.13
F_DEFECT = DEFECT_ORDER * F_SHAFT      # 159.03 Hz
F_RES = 2_600.0    # structural resonance
TAU = 0.5e-3       # ring decay constant
F_CARRIER = 4_000.0

_RESULTS: list[tuple[bool, str]] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    _RESULTS.append((cond, name))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def build_rig(inner_like: bool, with_carrier: bool, with_defect: bool,
              pwm_carrier: bool = True, seed: int = 42) -> np.ndarray:
    """Deterministic 3-phase VFD rig model -> (n, 3) currents."""
    rng = np.random.default_rng(seed)
    t = np.arange(N, dtype=np.float64) / FS

    # 3-phase fundamental with a small 1x-shaft AM (rotating load cue)
    am = 1.0 + 0.03 * np.cos(2.0 * np.pi * F_SHAFT * t)
    phases = np.empty((N, 3))
    for k, phi in enumerate((0.0, -2.0 * np.pi / 3.0, 2.0 * np.pi / 3.0)):
        phases[:, k] = am * np.sin(2.0 * np.pi * F1 * t + phi)

    # Bearing defect: impulse train at 5.13x shaft ringing the 2.6 kHz
    # resonance.  INNER-like: burst amplitude modulated by the rotating
    # load zone (1x shaft); OUTER-like: stationary (constant amplitude).
    if with_defect:
        spark = np.zeros(N)
        ring_len = int(0.004 * FS)
        t_ring = np.arange(ring_len) / FS
        ring = np.exp(-t_ring / TAU) * np.sin(2.0 * np.pi * F_RES * t_ring)
        period_samples = FS / F_DEFECT
        k = 0
        while True:
            i0 = int(round(k * period_samples))
            if i0 + ring_len > N:
                break
            spark[i0:i0 + ring_len] += ring
            k += 1
        if inner_like:
            load_zone = 0.60 + 0.40 * np.cos(2.0 * np.pi * F_SHAFT * t)
            spark *= load_zone
        spark *= 0.10
        phases += spark[:, None]

    # PWM switching carrier (common-mode, all legs).  pwm_carrier=True
    # models a realistic VFD output: the switching line plus a sideband
    # cluster at +/-2*f1 (duty-cycle modulation) whose beating envelope
    # is what traps an unguarded kurtogram.
    if with_carrier:
        carrier = 0.30 * np.sin(2.0 * np.pi * F_CARRIER * t)
        if pwm_carrier:
            carrier = carrier + 0.10 * np.sin(2.0 * np.pi * (F_CARRIER + 2 * F1) * t) \
                            + 0.10 * np.sin(2.0 * np.pi * (F_CARRIER - 2 * F1) * t)
        phases += carrier[:, None]

    # sensor noise
    phases += rng.normal(0.0, 0.005, size=phases.shape)
    return phases


def _band_scores(x: np.ndarray) -> dict[tuple[float, float], float]:
    """Per-band kurtogram scores, for the raw-trap verification."""
    from backend.ml.features import _envelope_spectrum_kurtosis
    out: dict[tuple[float, float], float] = {}
    for lo, hi in _KURTOGRAM_BANDS_HZ:
        sos = sig.butter(4, [lo, hi], btype="band", fs=FS, output="sos")
        env = np.abs(sig.hilbert(sig.sosfiltfilt(sos, x)))
        env = env - float(np.mean(env))
        out[(float(lo), float(hi))] = _envelope_spectrum_kurtosis(env, FS)
    return out


# ----------------------------------------------------------------------
print("== V0: kurtogram geometry ==")
from backend.ml.features import _KURTOGRAM_BANDS_HZ  # noqa: E402

centres = [0.5 * (lo + hi) for lo, hi in _KURTOGRAM_BANDS_HZ]
check("V0a 9 bands", len(_KURTOGRAM_BANDS_HZ) == 9)
check("V0b span 750 Hz - 6 kHz",
      min(lo for lo, _ in _KURTOGRAM_BANDS_HZ) == 750.0
      and max(hi for _, hi in _KURTOGRAM_BANDS_HZ) == 6000.0)
check("V0c centres incl. 2625 (v6b corpus median band)", 2625.0 in centres,
      f"centres={centres}")

# ----------------------------------------------------------------------
print("== V1: 117-name contract vs preserved v6b corpus ==")
_zzu_v6b_path = "/home/user/sigmo_v2/models/features_zzu_v6b.csv"
if not Path(_zzu_v6b_path).exists():          # corpora rest as .csv.gz
    _zzu_v6b_path += ".gz"
_opener = gzip.open if _zzu_v6b_path.endswith(".gz") else open
with _opener(_zzu_v6b_path, "rt") as fh:
    cols = next(csv.reader(fh))
csv_feat = [c for c in cols if c not in set(META_COLUMNS)]
check("V1a FEATURE_NAMES == 117", len(FEATURE_NAMES) == 117)
check("V1b exact order+name match vs v6b CSV", FEATURE_NAMES == csv_feat)

# ----------------------------------------------------------------------
print("== V2: PWM carrier detection ==")
rig = build_rig(inner_like=False, with_carrier=True, with_defect=True)
x_sum = rig.sum(axis=1)
carrier = _dominant_hf_carrier(x_sum, FS)
check("V2 carrier found at 4.0 kHz", carrier is not None
      and abs(carrier - F_CARRIER) <= 75.0, f"detected {carrier}")

# ----------------------------------------------------------------------
print("== V2b: the raw-kurtogram trap (why the exclusion is load-bearing) ==")
scores = _band_scores(x_sum)
raw_best = max(scores, key=scores.get)
carrier_band = (3750.0, 4500.0)
check("V2b unguarded kurtogram would pick the carrier band",
      raw_best == carrier_band,
      f"raw argmax {raw_best} (score {scores[raw_best]:.0f}) vs resonance "
      f"{scores[(2250.0, 3000.0)]:.0f}")

# ----------------------------------------------------------------------
print("== V3: PWM-safe band selection (carrier cluster excluded) ==")
band = _select_resonance_band(x_sum, FS)
check("V3a selection returns a band", band is not None)
if band is not None:
    lo, hi = band
    check("V3b resonance band wins (2250-3000 Hz)", (lo, hi) == (2250.0, 3000.0),
          f"selected ({lo}, {hi})")
    check("V3c selected band clear of the 4 kHz carrier cluster",
          hi < F_CARRIER - 300.0 or lo > F_CARRIER + 300.0)

# ----------------------------------------------------------------------
print("== V4: DOL case (no carrier) still finds the resonance ==")
rig_dol = build_rig(inner_like=False, with_carrier=False, with_defect=True)
band_dol = _select_resonance_band(rig_dol.sum(axis=1), FS)
check("V4 resonance band without carrier", band_dol == (2250.0, 3000.0),
      f"selected {band_dol}")
band_pure = _select_resonance_band(
    build_rig(inner_like=False, with_carrier=True, with_defect=True,
              pwm_carrier=False).sum(axis=1), FS
)
check("V4b pure-sine carrier variant also selects the resonance",
      band_pure == (2250.0, 3000.0), f"selected {band_pure}")

# ----------------------------------------------------------------------
print("== V5: OUTER-like defect — clean stationary comb ==")
outer = extract_window_features(rig, FS)
check("V5a band centre recorded", outer["hfenv_band_hz"] == 2625.0,
      f"band_hz={outer['hfenv_band_hz']}")
o1 = outer["hfenv_opk1_order"]
check("V5b defect order 5.13x recovered",
      o1 == o1 and abs(o1 - DEFECT_ORDER) <= 0.2, f"opk1_order={o1}")
e1 = outer["hfenv_opk1_sb1x_eng"]
check("V5c no +/-1x sideband energy (stationary defect)",
      e1 == e1 and e1 < 0.02, f"opk1_sb1x_eng={e1}")
p2 = outer["hfenv_pk2_order"]
check("V5d guarded 2nd peak = 2x comb line",
      p2 == p2 and abs(p2 - 2.0 * DEFECT_ORDER) <= 0.5, f"pk2_order={p2}")
p2e = outer["hfenv_pk2_sb1x_eng"]
check("V5e 2nd peak also sideband-free",
      p2e == p2e and p2e < 0.02, f"pk2_sb1x_eng={p2e}")

# ----------------------------------------------------------------------
print("== V6: INNER-like defect — rotating load-zone modulation ==")
rig_in = build_rig(inner_like=True, with_carrier=True, with_defect=True)
inner = extract_window_features(rig_in, FS)
check("V6a band centre recorded", inner["hfenv_band_hz"] == 2625.0,
      f"band_hz={inner['hfenv_band_hz']}")
i1 = inner["hfenv_opk1_order"]
check("V6b defect order 5.13x recovered",
      i1 == i1 and abs(i1 - DEFECT_ORDER) <= 0.2, f"opk1_order={i1}")
ie1 = inner["hfenv_opk1_sb1x_eng"]
check("V6c strong +/-1x sideband energy",
      ie1 == ie1 and ie1 >= 0.05, f"opk1_sb1x_eng={ie1:.4f}")
check("V6d inner/outer separation >= 4x (opk1)",
      ie1 >= 4.0 * max(e1, 1e-4), f"inner {ie1:.4f} vs outer {e1:.4f}")
ip2e = inner["hfenv_pk2_sb1x_eng"]
check("V6e 2nd peak carries the modulation too",
      ip2e == ip2e and ip2e >= 0.05, f"pk2_sb1x_eng={ip2e:.4f}")

# ----------------------------------------------------------------------
print("== V7: healthy window (carrier, no defect) — finite + no crash ==")
healthy = extract_window_features(
    build_rig(inner_like=False, with_carrier=True, with_defect=False), FS
)
check("V7a band selected and finite",
      healthy["hfenv_band_hz"] == healthy["hfenv_band_hz"])
check("V7b envelope kurtosis finite",
      healthy["hfenv_kurt"] == healthy["hfenv_kurt"])
check("V7c extraction returns all 117 keys",
      set(healthy.keys()) == set(FEATURE_NAMES))

# ----------------------------------------------------------------------
print("== V8: sub-kurtogram sampling rate -> hfenv block NaN by design ==")
short = build_rig(inner_like=False, with_carrier=True, with_defect=True)
# fs = 1600 Hz: Nyquist*0.98 = 784 Hz < 1500 Hz (first kurtogram band
# top) -> the hfenv block is skipped entirely by design (XGBoost NaN)
short_ds = sig.resample_poly(short, 1, 16, axis=0)
low = extract_window_features(short_ds, 1600.0)
hf_keys = [k for k in FEATURE_NAMES if k.startswith("hfenv_")]
check("V8 all hfenv features NaN at fs=1600",
      all(low[k] != low[k] for k in hf_keys))

# ----------------------------------------------------------------------
print("== V9: determinism (NaN-aware) ==")
again = extract_window_features(build_rig(inner_like=True, with_carrier=True,
                                           with_defect=True), FS)


def _nan_equal(a: dict, b: dict) -> bool:
    if a.keys() != b.keys():
        return False
    for k in a:
        va, vb = a[k], b[k]
        if va != va and vb != vb:
            continue
        if va != vb:
            return False
    return True


check("V9 identical repeat extraction", _nan_equal(again, inner))

# ----------------------------------------------------------------------
print()
failed = [n for ok, n in _RESULTS if not ok]
if failed:
    print(f"RESULT: {len(failed)} FAILED — {failed}")
    sys.exit(1)
print(f"RESULT: ALL V6 FEATURE PHYSICS TESTS PASSED ({len(_RESULTS)} checks)")
