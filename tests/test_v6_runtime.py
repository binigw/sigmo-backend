"""Sigmo V2 — v6 runtime test harness (V6 ADDENDUM A2/A3).

Run directly (repo harness convention):
    python3 tests/test_v6_runtime.py

Covers:
  B1-B6   TemporalVoteBuffer: depth/LRU validation, majority aggregation,
          stray-outlier rejection, recency tie-break, depth cap, LRU
          eviction, reset semantics, empty-stream aggregation.
  B7-B8   Active v5 bundle loads with v6 defaults (no bearing keys ->
          no reroute); classify_temporal end-to-end on a real corpus row.
  B9      FULL real-data integration of the A2/A3 wiring: trains a real
          stage-1 booster AND a real bearing specialist with the
          production trainer functions on the real corpus, builds a
          temporary v6 bundle with the specialist force-enabled (to
          exercise the wiring — the honest enable decision is separately
          computed by _bearing_submodel_metrics and asserted in B9d),
          loads it through ModelRuntime and verifies the reroute payload.
  B10     enabled-but-missing model_bearing.json -> load refuses.
  B11     _bearing_vector interaction math (NaN propagation + products).

The stage-1/specialist models in B9 are trained in-test on REAL corpus
rows with the production functions — no mock models, no fake data.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/home/user/sigmo_v2")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backend.ml.inference import ModelRuntime, TemporalVoteBuffer  # noqa: E402
from backend.ml.train import (  # noqa: E402
    BEARING_CLASSES,
    _bearing_submodel_metrics,
    _bearing_matrix,
    _fit_bearing_specialist,
    _fit_booster,
    load_features,
    split_grouped,
)
from backend.ml.features import CLASS_NAMES, FEATURE_NAMES, META_COLUMNS  # noqa: E402

_RESULTS: list[tuple[bool, str]] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    _RESULTS.append((cond, name))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


# ----------------------------------------------------------------------
print("== B1: TemporalVoteBuffer construction validation ==")
for bad_depth in (2, 4, 1, 0, -1):
    try:
        TemporalVoteBuffer(depth=bad_depth)
        check(f"B1 depth={bad_depth} rejected", False)
        break
    except ValueError:
        check(f"B1 depth={bad_depth} rejected", True)
try:
    TemporalVoteBuffer(max_streams=0)
    check("B1 max_streams=0 rejected", False)
except ValueError:
    check("B1 max_streams=0 rejected", True)

# ----------------------------------------------------------------------
print("== B2: majority aggregation + stray-outlier rejection ==")
vb = TemporalVoteBuffer(depth=5, max_streams=16)
agg = None
for v in ("A", "A", "B", "A", "A"):  # one stray outlier window
    agg = vb.push("s1", v)
check("B2a outlier rejected (aggregated stays A)",
      agg["aggregated_class"] == "A", str(agg))
check("B2b counts", agg["vote_count"] == 4 and agg["windows_buffered"] == 5)
check("B2c share 0.8 stable", agg["vote_share"] == 0.8 and agg["stable"] is True)

# ----------------------------------------------------------------------
print("== B3: recency tie-break ==")
vb2 = TemporalVoteBuffer(depth=5, max_streams=16)
for v in ("A", "B"):
    agg = vb2.push("t1", v)
check("B3a 1-1 tie -> most recent (B)", agg["aggregated_class"] == "B", str(agg))
check("B3b tie is not stable", agg["stable"] is False)
for v in ("A", "A", "B", "B"):
    agg = vb2.push("t2", v)
check("B3c 2-2 tie -> most recent (B)", agg["aggregated_class"] == "B", str(agg))

# ----------------------------------------------------------------------
print("== B4: depth cap (only last 5 verdicts buffered) ==")
vb3 = TemporalVoteBuffer(depth=5, max_streams=16)
for v in ("A", "A", "A", "A", "A", "B", "B"):  # oldest two A's fall off
    agg = vb3.push("d1", v)
check("B4a windows_buffered == 5", agg["windows_buffered"] == 5)
check("B4b 3A/2B -> A wins", agg["aggregated_class"] == "A" and agg["vote_count"] == 3)

# ----------------------------------------------------------------------
print("== B5: LRU eviction at max_streams ==")
vb4 = TemporalVoteBuffer(depth=5, max_streams=3)
for sid in ("s1", "s2", "s3"):
    vb4.push(sid, "A")
vb4.push("s4", "A")  # evicts s1 (least recently updated)
agg1 = vb4.aggregate("s1")
check("B5a s1 evicted (fresh aggregate)", agg1["windows_buffered"] == 0)
check("B5b s2 survived", vb4.aggregate("s2")["windows_buffered"] == 1)
vb4.push("s2", "A")          # touch s2 -> now s3 is LRU
vb4.push("s5", "A")          # evicts s3
check("B5c LRU order respected (s3 evicted after s2 touch)",
      vb4.aggregate("s3")["windows_buffered"] == 0
      and vb4.aggregate("s2")["windows_buffered"] == 2)

# ----------------------------------------------------------------------
print("== B6: empty aggregation + reset semantics ==")
vb5 = TemporalVoteBuffer(depth=5, max_streams=8)
agg = vb5.aggregate("unknown")
check("B6a unknown stream -> zeros/None",
      agg["aggregated_class"] is None and agg["windows_buffered"] == 0
      and agg["stable"] is False)
vb5.push("r1", "A"); vb5.push("r1", "A")
check("B6b reset known stream -> True", vb5.reset("r1") is True)
check("B6c reset unknown stream -> False", vb5.reset("r1") is False)
check("B6d history cleared", vb5.aggregate("r1")["windows_buffered"] == 0)

# ----------------------------------------------------------------------
print("== B7: active bundle loads; runtime mirrors its config ==")
rt = ModelRuntime()
v = rt.load()
# the runtime must load exactly the registry's active version (v5 OR v6
# lineage — whichever is active at test time)
_reg = json.loads((Path(rt.models_root) / "registry.json").read_text())
_active = [x["version"] for x in _reg["versions"] if x["active"]]
check("B7a loaded active version", v == _active[0], f"loaded {v}, active {_active}")
_feat = json.loads((Path(rt.models_root) / v / "features.json").read_text())
check("B7b runtime mirrors bundle bearing config",
      rt.bearing_classes == _feat.get("bearing_classes", [])
      and rt.rpm_interact_base == _feat.get("rpm_interact_base", [])
      and rt.bearing_submodel_enabled
      == bool(_feat.get("bearing_submodel_enabled", False))
      and (rt._bearing is None if not rt.bearing_submodel_enabled
           else rt._bearing is not None),
      f"enabled={rt.bearing_submodel_enabled}, "
      f"classes={rt.bearing_classes}")
# a real row from the ACTIVE corpus (v5 lineage: ZZU; v6c: MCC5 first
# part) — the active model's feature list is authoritative, NaN features
# must be present as NaN
row = load_features().iloc[0]
row = {k: (float(row[k]) if k in row.index else float("nan"))
       for k in rt.feature_names}
out = rt.classify(row)
check("B7c classify works, no bearing_submodel key",
      "predicted_class" in out and "bearing_submodel" not in out,
      f"{out['predicted_class']} {out['confidence']:.3f}")

# ----------------------------------------------------------------------
print("== B8: classify_temporal end-to-end on a real corpus row ==")
rt2 = ModelRuntime()
rt2.load()
res = rt2.classify_temporal("MOTOR-TEST-STREAM", row)
check("B8a keys present",
      {"predicted_class", "stream_id", "temporal_aggregation"} <= set(res),
      f"{res['predicted_class']}")
for w in ("HEALTHY", "HEALTHY", "HEALTHY", "HEALTHY"):
    res = rt2.classify_temporal("MOTOR-TEST-STREAM", row)
ta = res["temporal_aggregation"]
check("B8b aggregation accumulated 5 windows",
      ta["windows_buffered"] == 5 and ta["aggregated_class"] is not None, str(ta))
check("B8c stream isolation",
      rt2.classify_temporal("OTHER-STREAM", row)["temporal_aggregation"]
      ["windows_buffered"] == 1)
check("B8d reset_stream", rt2.reset_stream("MOTOR-TEST-STREAM") is True)

# ----------------------------------------------------------------------
print("== B9: FULL A2/A3 integration on real data (temporary bundle) ==")
dfc = load_features()
train_df, test_df = split_grouped(dfc)
booster = _fit_booster(train_df)
booster_b = _fit_bearing_specialist(train_df)
# the boosters above were fitted by the CURRENT module's _fit_booster,
# so their label space is the module contract (12 classes as of v6c) —
# NOT the active v5 bundle's 13-class list (index drift would corrupt
# every check below).
label_map = {c: i for i, c in enumerate(CLASS_NAMES)}
# stage-1 macro-F1 on held-out (needed for the honest gate)
from sklearn.metrics import f1_score  # noqa: E402

y_test = test_df["label"].map(label_map).to_numpy()
x_test = test_df[FEATURE_NAMES].to_numpy(np.float64)
import xgboost as xgb  # noqa: E402

pred1 = np.asarray(np.argmax(booster.predict(
    xgb.DMatrix(x_test, feature_names=FEATURE_NAMES, nthread=-1)), axis=1))
stage1_macro = float(f1_score(y_test, pred1, average="macro", zero_division=0))
bm = _bearing_submodel_metrics(booster, booster_b, test_df, stage1_macro)
check("B9a gating math computed on real data",
      isinstance(bm["composed_end_to_end"]["macro_f1"], float)
      and bm["stage1_macro_f1"] == stage1_macro,
      f"stage1 {stage1_macro:.4f} vs composed "
      f"{bm['composed_end_to_end']['macro_f1']:.4f} -> enabled={bm['enabled']}")
check("B9b specialist sees 125 input columns", bm["input_columns"] == 125)

# Build a temporary v6 bundle with the specialist FORCE-ENABLED to
# exercise the reroute wiring (the honest production decision is bm's).
tmp = Path(tempfile.mkdtemp(prefix="sigmo_v6rt_"))
vdir = tmp / "v6.testbundle"
vdir.mkdir()
booster.save_model(vdir / "model.json")
booster_b.save_model(vdir / "model_bearing.json")
src_v5 = Path(rt2.models_root) / "v5.20260921.212717"
shutil.copy(src_v5 / "gate.joblib", vdir / "gate.joblib")
(vdir / "features.json").write_text(json.dumps({
    "feature_names": FEATURE_NAMES,
    "class_names": sorted(label_map, key=label_map.get),
    "iso_motor_features": [],
    "bearing_classes": list(BEARING_CLASSES),
    "rpm_interact_base": bm["rpm_interact_base"],
    "bearing_submodel_enabled": True,
}, indent=2))
(vdir / "metrics.json").write_text(json.dumps({
    "version": "v6.testbundle", "bearing_submodel": bm,
    "note": "temporary integration-test bundle; force-enabled reroute",
}, indent=2))
(tmp / "registry.json").write_text(json.dumps({
    "versions": [{"version": "v6.testbundle", "trained_at": "test",
                  "accuracy": None, "macro_f1": None, "active": True}]
}))
rt3 = ModelRuntime(models_root=tmp)
loaded = rt3.load()
check("B9c force-enabled bundle loads",
      loaded == "v6.testbundle" and rt3.bearing_submodel_enabled is True
      and rt3._bearing is not None and rt3.bearing_classes == list(BEARING_CLASSES))

# Find held-out bearing rows whose stage-1 verdict is a bearing class
# (i.e., rows the production system would reroute).
bearing_rows = test_df[test_df["label"].isin(BEARING_CLASSES)]
rerouted = None
for _, r in bearing_rows.iterrows():
    feats = {k: float(r[k]) for k in FEATURE_NAMES}
    out = rt3.classify(feats)
    if "bearing_submodel" in out:
        rerouted = (r, out)
        break
check("B9d reroute engaged on a bearing-verdict row", rerouted is not None)
if rerouted is not None:
    r, out = rerouted
    blk = out["bearing_submodel"]
    check("B9e stage-1 verdict preserved in the block",
          blk["stage1_predicted_class"] in BEARING_CLASSES
          and blk["rerouted"] is True)
    check("B9f final verdict is a bearing class",
          out["predicted_class"] in BEARING_CLASSES, out["predicted_class"])
    check("B9g top-level == specialist verdict",
          out["predicted_class"] == blk["predicted_class"]
          and abs(out["confidence"] - blk["confidence"]) < 1e-12)
    check("B9h class_index consistent",
          out["class_index"] == rt3.class_names.index(out["predicted_class"]))
    check("B9i specialist probabilities over 3 bearing classes",
          set(blk["probabilities"]) == set(BEARING_CLASSES))
# a healthy/other row must NOT be rerouted
other = test_df[~test_df["label"].isin(BEARING_CLASSES)].iloc[0]
out_o = rt3.classify({k: float(other[k]) for k in FEATURE_NAMES})
check("B9j non-bearing verdict not rerouted",
      "bearing_submodel" not in out_o, out_o["predicted_class"])

# ----------------------------------------------------------------------
print("== B10: enabled-but-missing model_bearing.json refuses to load ==")
(vdir / "model_bearing.json").unlink()
rt4 = ModelRuntime(models_root=tmp)
try:
    rt4.load()
    check("B10 load refuses on missing specialist artifact", False)
except FileNotFoundError as exc:
    check("B10 load refuses on missing specialist artifact",
          "model_bearing.json" in str(exc))

# ----------------------------------------------------------------------
print("== B11: _bearing_vector interaction math ==")
rt3b = ModelRuntime(models_root=tmp)  # bundle now lacks model_bearing.json
rt3b.bearing_classes = list(BEARING_CLASSES)
rt3b.rpm_interact_base = ["eband_1p0x", "hfenv_opk1_sb1x_eng"]
rt3b.feature_names = ["rpm_est", "eband_1p0x", "hfenv_opk1_sb1x_eng"]
v_full = rt3b._bearing_vector({"rpm_est": 1500.0, "eband_1p0x": 2.0,
                               "hfenv_opk1_sb1x_eng": 0.5})
check("B11a products correct",
      np.allclose(v_full, [[1500.0, 2.0, 0.5, 3000.0, 750.0]]), str(v_full))
v_nan = rt3b._bearing_vector({"rpm_est": float("nan"), "eband_1p0x": 2.0,
                              "hfenv_opk1_sb1x_eng": 0.5})
check("B11b NaN rpm_est -> NaN interactions (values kept)",
      v_nan[0, 0] != v_nan[0, 0] and v_nan[0, 3] != v_nan[0, 3]
      and v_nan[0, 4] != v_nan[0, 4] and v_nan[0, 1] == 2.0)
v_nan2 = rt3b._bearing_vector({"rpm_est": 1500.0, "eband_1p0x": 2.0,
                               "hfenv_opk1_sb1x_eng": float("nan")})
check("B11c NaN base feature -> that interaction NaN only",
      v_nan2[0, 3] == 3000.0 and v_nan2[0, 4] != v_nan2[0, 4])

# _bearing_matrix trainer-side consistency (125 cols, names align)
xm, cols = _bearing_matrix(train_df.head(3))
check("B11d trainer matrix 125 cols with rpm_x_* names",
      xm.shape[1] == 125 and cols[117] == "rpm_x_eband_1p0x"
      and cols[-1] == "rpm_x_esnr_6p0x")

shutil.rmtree(tmp, ignore_errors=True)

# ----------------------------------------------------------------------
print()
failed = [n for ok, n in _RESULTS if not ok]
if failed:
    print(f"RESULT: {len(failed)} FAILED — {failed}")
    sys.exit(1)
print(f"RESULT: ALL V6 RUNTIME TESTS PASSED ({len(_RESULTS)} checks)")
