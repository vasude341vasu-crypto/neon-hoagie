"""
Neon Hoagie Regression ML — Dynamic Multi-Family ONNX Exporter (`to_onnx.py`).

ZERO-RECOMPILATION ARCHITECTURE:
  Fuses all 20 boosters (4 orthogonal regression families x 5 seeds) into JUST 4 compact,
  pure MT5-compatible (`ir_version=4`, `ai.onnx.ml=1`, `[1, 60] -> [1, 1]`) ONNX files:
    1. `<prefix>_xgb_ev.onnx`  (5-seed fused XGBoost Monotone L2 Blended-EV Regressor)
    2. `<prefix>_lgb_ev.onnx`  (5-seed fused LightGBM Monotone L2 Blended-EV Regressor)
    3. `<prefix>_cb_ev.onnx`   (5-seed fused CatBoost Oblivious RMSE Blended-EV Regressor)
    4. `<prefix>_lgb_mfe.onnx` (5-seed fused LightGBM Huber MFE Excursion Regressor)

  Deploys BOTH bundles atomically (`.onnx` first, `*_meta.csv` last via `os.replace`) to:
    - `%APPDATA%\\MetaQuotes\\Terminal\\Common\\Files\\NeonHoagie\\`  (Live Charts + Strategy Tester!)
    - `<Terminal>\\MQL5\\Files\\NeonHoagie\\`                         (Local MQL5 Files mirror)
    - `./models/`                                                     (Project archive)

Usage:
  python to_onnx.py             # Export Live + Strict-2026-OOS ONNX bundles & verify full parity
  python to_onnx.py --compile   # Also compile `.mq5` -> `.ex5` via MetaEditor64
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import List, Tuple

import lightgbm as lgb
import numpy as np
import onnx
import onnxruntime as ort
import xgboost as xgb
from catboost import CatBoostRegressor
from onnx import helper
from onnxmltools import convert_lightgbm, convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType

import config as C
import mt5_utils as U
from strategy import FEATURES, build_dataset
from train import compute_profile_score, filter_institutional_universe

OUT_MQH = os.path.join(C.BASE_DIR, "neon_hoagie_meta.mqh")


def _normalize_reg_onnx(model: onnx.ModelProto, n_feat: int) -> onnx.ModelProto:
    """Normalize any single-output TreeEnsembleRegressor ONNX to pure single-node MT5 ir=4, ai.onnx.ml=1."""
    m = copy.deepcopy(model)
    m.ir_version = 4

    reg_node = None
    for nd in m.graph.node:
        if nd.op_type == "TreeEnsembleRegressor":
            reg_node = copy.deepcopy(nd)
            break
    if reg_node is None:
        raise RuntimeError("TreeEnsembleRegressor node not found")

    # Strip any redundant Identity/Cast nodes -> 1 single pure TreeEnsembleRegressor node
    del m.graph.node[:]
    del reg_node.input[:]
    reg_node.input.append("input")
    del reg_node.output[:]
    reg_node.output.append("output")
    m.graph.node.append(reg_node)

    # Pure MT5-compatible opsets: ai.onnx.ml v1 (+ default v9)
    del m.opset_import[:]
    op_def = m.opset_import.add()
    op_def.domain = ""
    op_def.version = 9
    op_ml = m.opset_import.add()
    op_ml.domain = "ai.onnx.ml"
    op_ml.version = 1

    # Standardize input "input" shape ["N", n_feat]
    m.graph.input[0].name = "input"
    in_dims = m.graph.input[0].type.tensor_type.shape.dim
    del in_dims[:]
    d0 = in_dims.add()
    d0.dim_param = "N"
    d1 = in_dims.add()
    d1.dim_value = int(n_feat)

    # Standardize output "output" shape ["N", 1]
    m.graph.output[0].name = "output"
    out_dims = m.graph.output[0].type.tensor_type.shape.dim
    del out_dims[:]
    od0 = out_dims.add()
    od0.dim_param = "N"
    od1 = out_dims.add()
    od1.dim_value = 1

    return m


def _fuse_tree_regressors(models: List[onnx.ModelProto], n_feat: int) -> onnx.ModelProto:
    """Fuse N TreeEnsembleRegressor ONNX models (averaging their outputs) into ONE ONNX node."""
    normed = [_normalize_reg_onnx(m, n_feat) for m in models]
    n_models = len(normed)
    if n_models == 1:
        onnx.checker.check_model(normed[0])
        return normed[0]

    scale = 1.0 / float(n_models)
    merged = copy.deepcopy(normed[0])

    def get_reg_node(m):
        for nd in m.graph.node:
            if nd.op_type == "TreeEnsembleRegressor":
                return nd
        raise RuntimeError("TreeEnsembleRegressor node not found")

    base_node = get_reg_node(merged)
    attr_map = {a.name: a for a in base_node.attribute}

    int_keys = [
        "nodes_treeids", "nodes_nodeids", "nodes_featureids",
        "nodes_truenodeids", "nodes_falsenodeids",
        "nodes_missing_value_tracks_true",
        "target_treeids", "target_nodeids", "target_ids",
    ]
    float_keys = ["nodes_values", "target_weights", "nodes_hitrates"]
    str_keys = ["nodes_modes"]

    acc = {k: [] for k in int_keys + float_keys + str_keys}
    base_val_sum = None
    tree_offset = 0

    for m in normed:
        nd = get_reg_node(m)
        am = {a.name: a for a in nd.attribute}
        nt = list(am["nodes_treeids"].ints)
        tt = list(am["target_treeids"].ints)
        max_tid = max(nt) if nt else -1

        acc["nodes_treeids"].extend([t + tree_offset for t in nt])
        acc["target_treeids"].extend([t + tree_offset for t in tt])
        for k in ["nodes_nodeids", "nodes_featureids", "nodes_truenodeids",
                  "nodes_falsenodeids", "nodes_missing_value_tracks_true",
                  "target_nodeids", "target_ids"]:
            if k in am:
                acc[k].extend(list(am[k].ints))
        if "nodes_hitrates" in am:
            acc["nodes_hitrates"].extend(list(am["nodes_hitrates"].floats))
        acc["nodes_values"].extend(list(am["nodes_values"].floats))
        acc["target_weights"].extend([w * scale for w in am["target_weights"].floats])
        acc["nodes_modes"].extend(list(am["nodes_modes"].strings))

        if "base_values" in am:
            bv = np.array(list(am["base_values"].floats), dtype=np.float64) * scale
            base_val_sum = bv if base_val_sum is None else (base_val_sum + bv)

        tree_offset += max_tid + 1

    for k in int_keys:
        if k in attr_map:
            del attr_map[k].ints[:]
            attr_map[k].ints.extend(acc[k])

    if "nodes_hitrates" in attr_map and acc["nodes_hitrates"]:
        del attr_map["nodes_hitrates"].floats[:]
        attr_map["nodes_hitrates"].floats.extend(acc["nodes_hitrates"])

    for k in ["nodes_values", "target_weights"]:
        del attr_map[k].floats[:]
        attr_map[k].floats.extend(acc[k])

    del attr_map["nodes_modes"].strings[:]
    attr_map["nodes_modes"].strings.extend(acc["nodes_modes"])

    if base_val_sum is not None:
        if "base_values" in attr_map:
            del attr_map["base_values"].floats[:]
            attr_map["base_values"].floats.extend([float(x) for x in base_val_sum])
        else:
            base_node.attribute.append(helper.make_attribute("base_values", [float(x) for x in base_val_sum]))

    onnx.checker.check_model(merged)
    return merged


def export_quad_bundle(prefix_in: str, prefix_out: str, n_seeds: int, n_feat: int):
    """Load 20 saved boosters (`models/<prefix_in>_*`), fuse into 4 ONNX models, return objects + paths."""
    xgb_models, lgb_models, cb_models, mfe_models = [], [], [], []
    xgb_onx_list, lgb_onx_list, cb_onx_list, mfe_onx_list = [], [], [], []

    for i in range(n_seeds):
        # 1. XGBoost
        mx = xgb.XGBRegressor()
        mx.load_model(os.path.join(C.MODEL_DIR, f"{prefix_in}_xgb_s{i}.json"))
        xgb_models.append(mx)
        xgb_onx_list.append(
            convert_xgboost(mx, initial_types=[("input", FloatTensorType([None, n_feat]))], target_opset=9)
        )

        # 2. LightGBM EV
        ml = lgb.Booster(model_file=os.path.join(C.MODEL_DIR, f"{prefix_in}_lgb_s{i}.txt"))
        lgb_models.append(ml)
        lgb_onx_list.append(
            convert_lightgbm(ml, initial_types=[("input", FloatTensorType([None, n_feat]))], target_opset=9)
        )

        # 3. CatBoost EV
        mc = CatBoostRegressor()
        mc.load_model(os.path.join(C.MODEL_DIR, f"{prefix_in}_cb_s{i}.cbm"))
        cb_models.append(mc)
        fd, tmp_cb = tempfile.mkstemp(prefix=f"nh_{prefix_in}_cb_{i}_", suffix=".onnx")
        os.close(fd)
        try:
            mc.save_model(tmp_cb, format="onnx")
            cb_onx_list.append(onnx.load(tmp_cb))
        finally:
            if os.path.exists(tmp_cb):
                os.remove(tmp_cb)

        # 4. LightGBM MFE
        mm = lgb.Booster(model_file=os.path.join(C.MODEL_DIR, f"{prefix_in}_mfe_s{i}.txt"))
        mfe_models.append(mm)
        mfe_onx_list.append(
            convert_lightgbm(mm, initial_types=[("input", FloatTensorType([None, n_feat]))], target_opset=9)
        )

    p_xgb = os.path.join(C.MODEL_DIR, f"{prefix_out}_xgb_ev.onnx")
    p_lgb = os.path.join(C.MODEL_DIR, f"{prefix_out}_lgb_ev.onnx")
    p_cb = os.path.join(C.MODEL_DIR, f"{prefix_out}_cb_ev.onnx")
    p_mfe = os.path.join(C.MODEL_DIR, f"{prefix_out}_lgb_mfe.onnx")

    onnx.save(_fuse_tree_regressors(xgb_onx_list, n_feat), p_xgb)
    onnx.save(_fuse_tree_regressors(lgb_onx_list, n_feat), p_lgb)
    onnx.save(_fuse_tree_regressors(cb_onx_list, n_feat), p_cb)
    onnx.save(_fuse_tree_regressors(mfe_onx_list, n_feat), p_mfe)

    return (
        (xgb_models, lgb_models, cb_models, mfe_models),
        [p_xgb, p_lgb, p_cb, p_mfe],
    )


def verify_full_parity(label: str, models_tuple, onnx_paths: List[str], cal: dict, X_mat: np.ndarray, acs: np.ndarray):
    """Verify ONNX Runtime against native XGBoost + LightGBM + CatBoost on ALL setups & ALL 3 profiles."""
    xgb_ms, lgb_ms, cb_ms, mfe_ms = models_tuple
    p_xgb, p_lgb, p_cb, p_mfe = onnx_paths

    # Native predictions
    nx = np.mean([m.predict(X_mat) for m in xgb_ms], axis=0).astype(np.float64)
    nl = np.mean([m.predict(X_mat) for m in lgb_ms], axis=0).astype(np.float64)
    nc = np.mean([m.predict(X_mat) for m in cb_ms], axis=0).astype(np.float64)
    nm = np.mean([m.predict(X_mat) for m in mfe_ms], axis=0).astype(np.float64)

    # ONNX Runtime predictions
    ox = ort.InferenceSession(p_xgb).run(None, {"input": X_mat})[0].reshape(-1).astype(np.float64)
    ol = ort.InferenceSession(p_lgb).run(None, {"input": X_mat})[0].reshape(-1).astype(np.float64)
    oc = ort.InferenceSession(p_cb).run(None, {"input": X_mat})[0].reshape(-1).astype(np.float64)
    om = ort.InferenceSession(p_mfe).run(None, {"input": X_mat})[0].reshape(-1).astype(np.float64)

    sc_nat_hyb = compute_profile_score(nx, nl, nc, nm, acs, cal, "hyb50_eq")
    sc_onx_hyb = compute_profile_score(ox, ol, oc, om, acs, cal, "hyb50_eq")
    sc_nat_pac = compute_profile_score(nx, nl, nc, nm, acs, cal, "perac_himfe")
    sc_onx_pac = compute_profile_score(ox, ol, oc, om, acs, cal, "perac_himfe")
    sc_nat_glb = compute_profile_score(nx, nl, nc, nm, acs, cal, "global_legacy")
    sc_onx_glb = compute_profile_score(ox, ol, oc, om, acs, cal, "global_legacy")

    dx = np.abs(ox - nx)
    dl = np.abs(ol - nl)
    dc = np.abs(oc - nc)
    dm = np.abs(om - nm)
    ds = np.abs(sc_onx_hyb - sc_nat_hyb)

    flips_hyb = int(((sc_nat_hyb >= cal["profiles"]["hyb50_eq"]["threshold_top8"]) != (sc_onx_hyb >= cal["profiles"]["hyb50_eq"]["threshold_top8"])).sum())
    flips_pac = int(((sc_nat_pac >= cal["profiles"]["perac_himfe"]["threshold_top8"]) != (sc_onx_pac >= cal["profiles"]["perac_himfe"]["threshold_top8"])).sum())
    flips_glb = int(((sc_nat_glb >= cal["profiles"]["global_legacy"]["threshold_top8"]) != (sc_onx_glb >= cal["profiles"]["global_legacy"]["threshold_top8"])).sum())
    flips = max(flips_hyb, flips_pac, flips_glb)

    print(
        f"  [{label}] Full-Dataset ONNX Parity ({len(X_mat):,d} setups):\n"
        f"    XGB EV  (5-seed fused) : max|diff|={dx.max():.2e} | mean={dx.mean():.2e} | size={os.path.getsize(p_xgb)//1024:4d} KB\n"
        f"    LGB EV  (5-seed fused) : max|diff|={dl.max():.2e} | mean={dl.mean():.2e} | size={os.path.getsize(p_lgb)//1024:4d} KB\n"
        f"    CB  EV  (5-seed fused) : max|diff|={dc.max():.2e} | mean={dc.mean():.2e} | size={os.path.getsize(p_cb)//1024:4d} KB\n"
        f"    LGB MFE (5-seed fused) : max|diff|={dm.max():.2e} | mean={dm.mean():.2e} | size={os.path.getsize(p_mfe)//1024:4d} KB\n"
        f"    Composite Score (W5)   : max|diff|={ds.max():.2e} | mean={ds.mean():.2e}\n"
        f"    Trade Decision Flips   : W5={flips_hyb} | W7={flips_pac} | A0={flips_glb} / {len(X_mat):,d} ({100.0*(1.0 - flips/max(len(X_mat),1)):.4f}% exact)"
    )
    if flips > max(5, int(0.001 * len(X_mat))):
        sys.exit(f"  ERROR: [{label}] ONNX parity failed ({flips} flips)!")

    # Pick a clean non-boundary self-test vector for MQL5 startup parity verification
    st_idx = max(0, len(X_mat) - 250)
    return {
        "x": X_mat[st_idx].tolist(),
        "ac": int(acs[st_idx]),
        "xgb": float(ox[st_idx]),
        "lgb": float(ol[st_idx]),
        "cb": float(oc[st_idx]),
        "mfe": float(om[st_idx]),
        "score": float(sc_onx_hyb[st_idx]),
        "score_hyb50": float(sc_onx_hyb[st_idx]),
        "score_perac": float(sc_onx_pac[st_idx]),
        "score_global": float(sc_onx_glb[st_idx]),
    }


def format_meta_csv(meta: dict, cal: dict, build_tag: str, onnx_prefix: str, st: dict) -> str:
    w = cal["weights"]
    ho_dt = meta["holdout_start_date"].replace("-", ".")
    specs = meta.get("symbol_specs", {})
    lines = [
        f"trained_at,{meta['trained_at']}",
        f"build_tag,{build_tag}",
        f"architecture,{meta['architecture']}",
        f"onnx_prefix,{onnx_prefix}",
        f"nfeat,{meta['n_features']}",
        f"nsym,{len(meta['symbols'])}",
        f"holdout_start,{ho_dt}",
        f"train_start,{cal['train_start'].replace('-', '.')}",
        f"train_end,{cal['val_end'].replace('-', '.')}",
        f"threshold_top5,{cal['threshold_top5']:.8f}",
        f"threshold_top8,{cal['threshold_top8']:.8f}",
        f"threshold_top10,{cal['threshold_top10']:.8f}",
        f"th_hyb50_top5,{cal['profiles']['hyb50_eq']['threshold_top5']:.8f}",
        f"th_hyb50_top8,{cal['profiles']['hyb50_eq']['threshold_top8']:.8f}",
        f"th_hyb50_top10,{cal['profiles']['hyb50_eq']['threshold_top10']:.8f}",
        f"th_perac_top5,{cal['profiles']['perac_himfe']['threshold_top5']:.8f}",
        f"th_perac_top8,{cal['profiles']['perac_himfe']['threshold_top8']:.8f}",
        f"th_perac_top10,{cal['profiles']['perac_himfe']['threshold_top10']:.8f}",
        f"th_global_top5,{cal['profiles']['global_legacy']['threshold_top5']:.8f}",
        f"th_global_top8,{cal['profiles']['global_legacy']['threshold_top8']:.8f}",
        f"th_global_top10,{cal['profiles']['global_legacy']['threshold_top10']:.8f}",
        f"fx_cross_buffer,{cal['fx_cross_buffer']:.6f}",
        f"w_xgb,{w['xgb']:.6f}",
        f"w_lgb,{w['lgb']:.6f}",
        f"w_cb,{w['cb']:.6f}",
        f"w_mfe,{w['mfe']:.6f}",
        f"xgb_mu,{cal['xgb_mu']:.10f}",
        f"xgb_sd,{cal['xgb_sd']:.10f}",
        f"lgb_mu,{cal['lgb_mu']:.10f}",
        f"lgb_sd,{cal['lgb_sd']:.10f}",
        f"cb_mu,{cal['cb_mu']:.10f}",
        f"cb_sd,{cal['cb_sd']:.10f}",
        f"mfe_mu,{cal['mfe_mu']:.10f}",
        f"mfe_sd,{cal['mfe_sd']:.10f}",
        f"session_start_hour,{meta['session_start_hour']}",
        f"session_end_hour,{meta['session_end_hour']}",
        f"eod_close_hour,{meta['eod_close_hour']}",
        f"min_inside_bars,{meta['min_inside_bars']}",
        f"max_lookback_bars,{meta['max_lookback_bars']}",
        f"max_spread_to_risk,{meta['max_spread_to_risk']:.4f}",
        f"max_gap_chase_ratio,{meta['max_gap_chase_ratio']:.4f}",
        f"default_be_r,{meta['default_be_r']:.4f}",
        f"default_be_buf_r,{meta['default_be_buf_r']:.4f}",
        f"default_lock2_trig_r,{meta['default_lock2_trigger_r']:.4f}",
        f"default_lock2_prof_r,{meta['default_lock2_profit_r']:.4f}",
        f"default_tp_r,{meta['default_tp_r']:.4f}",
        f"selftest_ac,{st['ac']}",
        f"selftest_xgb,{st['xgb']:.8f}",
        f"selftest_lgb,{st['lgb']:.8f}",
        f"selftest_cb,{st['cb']:.8f}",
        f"selftest_mfe,{st['mfe']:.8f}",
        f"selftest_score,{st['score']:.8f}",
        f"selftest_score_hyb50,{st['score_hyb50']:.8f}",
        f"selftest_score_perac,{st['score_perac']:.8f}",
        f"selftest_score_global,{st['score_global']:.8f}",
        "SELFTEST_X," + ",".join(f"{float(v):.8f}" for v in st["x"]),
    ]
    for row in cal["ac_cal"]:
        lines.append(
            f"AC_CAL,{row['ac']},{row['xgb_mu']:.10f},{row['xgb_sd']:.10f},"
            f"{row['lgb_mu']:.10f},{row['lgb_sd']:.10f},"
            f"{row['cb_mu']:.10f},{row['cb_sd']:.10f},"
            f"{row['mfe_mu']:.10f},{row['mfe_sd']:.10f}"
        )
    for j, fn in enumerate(meta["features"]):
        lines.append(f"FEAT,{j},{fn}")
    for idx, sym in enumerate(meta["symbols"]):
        ac = C.asset_class(sym)
        ac_code = C.ASSET_CODES.index(ac)
        broker = specs.get(sym, {}).get("broker", sym)
        psy_sc = C.PSY_SCALE.get(sym, 0.0)
        lines.append(f"SYM,{idx},{sym},{broker},{ac_code},{psy_sc:.4f}")
    return "\n".join(lines) + "\n"


def atomic_write_text(dst_path: str, content: str) -> None:
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    tmp = dst_path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)
    os.replace(tmp, dst_path)


def deploy_bundle(onnx_files: List[str], meta_name: str, meta_text: str, dest_dirs: List[str]) -> None:
    """Copy `.onnx` binaries FIRST, then atomically replace `*_meta.csv` LAST for safe live hot-reload."""
    for d in dest_dirs:
        if not d:
            continue
        os.makedirs(d, exist_ok=True)
        for fp in onnx_files:
            dst = os.path.join(d, os.path.basename(fp))
            if os.path.abspath(fp) != os.path.abspath(dst):
                tmp = dst + ".tmp"
                shutil.copy2(fp, tmp)
                os.replace(tmp, dst)
        atomic_write_text(os.path.join(d, meta_name), meta_text)


def write_header_mqh(meta: dict) -> None:
    lines = [
        "// Lightweight path & schema constants for Neon Hoagie Regression EA (Zero-Recompile Dynamic ONNX).",
        "// All weights, thresholds, calibration stats, and symbols load dynamically from Common\\Files\\NeonHoagie\\!",
        f"#define NH_DEFAULT_NFEAT {meta['n_features']}",
        f'#define NH_LIVE_DIR       "{C.ONNX_FOLDER}"',
        f'#define NH_OOS_DIR        "{C.ONNX_FOLDER}\\\\oos"',
        f'#define NH_LIVE_META_FILE "{C.ONNX_FOLDER}\\\\neon_hoagie_meta.csv"',
        f'#define NH_OOS_META_FILE  "{C.ONNX_FOLDER}\\\\oos\\\\neon_hoagie_oos_meta.csv"',
        "",
    ]
    atomic_write_text(OUT_MQH, "\n".join(lines))


def compile_mq5(mq5_filename: str) -> bool:
    if not C.MT5_TERMINAL_PATH:
        print(f"  (MT5_TERMINAL_PATH not set - skipping compile for {mq5_filename})")
        return False
    me_path = os.path.join(os.path.dirname(C.MT5_TERMINAL_PATH), "metaeditor64.exe")
    mq5_file = os.path.join(C.BASE_DIR, mq5_filename)
    log_file = os.path.join(C.LOG_DIR, f"compile_{mq5_filename.replace('.mq5', '')}.log")
    if not (os.path.exists(me_path) and os.path.exists(mq5_file)):
        print(f"  (MetaEditor64 or {mq5_filename} not found - skipping compile)")
        return False
    ex5 = mq5_file.replace(".mq5", ".ex5")
    bak = ex5 + ".bak"
    if os.path.exists(bak):
        os.remove(bak)
    if os.path.exists(ex5):
        os.replace(ex5, bak)
    if os.path.exists(log_file):
        os.remove(log_file)
    # MetaEditor64 requires quotes AFTER the colon (/compile:"..." /log:"...") for paths with spaces
    cmd_str = f'"{me_path}" /compile:"{mq5_file}" /log:"{log_file}"'
    subprocess.run(cmd_str, check=False)
    for _ in range(30):
        if os.path.exists(ex5) and os.path.getsize(ex5) > 0:
            break
        time.sleep(0.2)
    log_txt = ""
    if os.path.exists(log_file):
        with open(log_file, "rb") as lf:
            raw = lf.read()
        log_txt = raw.decode("utf-16", errors="ignore") if b"\x00" in raw[:20] else raw.decode("utf-8", errors="ignore")
    if os.path.exists(ex5) and os.path.getsize(ex5) > 0:
        if os.path.exists(bak):
            os.remove(bak)
        summary = [ln.strip() for ln in log_txt.splitlines() if "Result:" in ln]
        res_note = f" | {summary[-1]}" if summary else ""
        print(f"  [COMPILE OK] {os.path.basename(ex5):45s} ({os.path.getsize(ex5):9,d} bytes){res_note}")
        return True
    else:
        if os.path.exists(bak):
            os.replace(bak, ex5)
            print(f"  [COMPILE ERROR] {mq5_filename} failed — restored previous working .ex5! Log {log_file}:")
        else:
            print(f"  [COMPILE ERROR] {mq5_filename} failed! Log {log_file}:")
        if log_txt:
            print(log_txt[-3000:])
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile", action="store_true", help="Compile MQL5 EAs via MetaEditor64")
    args = ap.parse_args()

    if not os.path.exists(C.META_FILE):
        sys.exit("model_meta.json not found - run `python train.py` first.")
    with open(C.META_FILE, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    if meta["features"] != FEATURES:
        sys.exit("Feature list mismatch between model_meta.json and strategy.py!")

    df_all, _ = build_dataset(cached=True)
    df_clean = filter_institutional_universe(df_all)
    X_mat = df_clean[FEATURES].to_numpy(dtype=np.float32)
    acs = df_clean["asset_code"].to_numpy(dtype=np.int32)

    n_seeds = int(meta["n_seeds"])
    n_feat = int(meta["n_features"])
    mql5_dir, common_dir = U.get_mt5_files_dirs()

    print(f"1. Exporting Live Production Quad Regression ONNX ({len(meta['symbols'])} symbols, {n_feat} features, {n_seeds} seeds x 4 heads) ...")
    prod_ms, prod_onx = export_quad_bundle("prod", "hoagie_prod", n_seeds, n_feat)
    st_prod = verify_full_parity("LIVE_PRODUCTION", prod_ms, prod_onx, meta["prod_cal"], X_mat, acs)
    prod_csv = format_meta_csv(meta, meta["prod_cal"], "LIVE_PRODUCTION", f"{C.ONNX_FOLDER}\\hoagie_prod", st_prod)
    deploy_bundle(prod_onx, "neon_hoagie_meta.csv", prod_csv, [C.MODEL_DIR, mql5_dir, common_dir])

    print(f"\n2. Exporting Strict 2026 OOS Holdout Quad Regression ONNX (trained strictly < {meta['holdout_start_date']}) ...")
    oos_ms, oos_onx = export_quad_bundle("oos", "hoagie_oos", n_seeds, n_feat)
    st_oos = verify_full_parity("OOS_HOLDOUT_2026", oos_ms, oos_onx, meta["oos_cal"], X_mat, acs)
    oos_csv = format_meta_csv(meta, meta["oos_cal"], "OOS_HOLDOUT", f"{C.ONNX_FOLDER}\\oos\\hoagie_oos", st_oos)
    oos_dests = [
        os.path.join(C.MODEL_DIR, "oos"),
        os.path.join(mql5_dir, "oos") if mql5_dir else None,
        os.path.join(common_dir, "oos") if common_dir else None,
    ]
    deploy_bundle(oos_onx, "neon_hoagie_oos_meta.csv", oos_csv, oos_dests)

    write_header_mqh(meta)
    print(f"\n3. Dynamic ONNX Bundles Deployed Successfully:")
    if common_dir:
        print(f"   Common\\Files (Live + Tester) : {common_dir}")
    if mql5_dir:
        print(f"   MQL5\\Files   (Local Mirror)  : {mql5_dir}")

    if args.compile:
        print("\n4. Compiling MQL5 Expert Advisors via MetaEditor64 ...")
        compile_mq5("Neon_Hoagie_Regression.mq5")
        compile_mq5("Neon_Hoagie_Regression_OOS_Backtest.mq5")


if __name__ == "__main__":
    main()
