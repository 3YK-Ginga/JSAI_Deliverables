#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""evaluate_ccm.py

CCM の L4 内的状態候補(評価用に4ラベルへ射影したもの)と、本人自己申告ラベル
(neutral / agree / disagree / confused)との一致度を評価する。

本評価は L4 を絶対的な正解とするものではなく、本人自己申告(self-report reference
label)を参照基準として L4 の収束的妥当性を検討するための予備的評価である。

実行例:
    python evaluate_ccm.py --outputs_dir outputs --labels_dir labels \
        --output_dir evaluation_outputs
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

# ===========================================================================
# 設定
# ===========================================================================

SELF_REPORT_LABELS = ["neutral", "agree", "disagree", "confused"]

# 4クラス評価のラベル順(混同行列・指標で固定)
LABEL_ORDER = ["agree", "disagree", "confused", "neutral"]

# ラベル粒度。希少クラス(disagree/confused)の評価バランスを取るため、
# 4クラスに加えて統合粒度でも評価する。map は 4クラス→統合クラスの対応。
LABEL_GRANULARITIES = {
    "full4": {
        "order": ["agree", "disagree", "confused", "neutral"],
        "map": {"agree": "agree", "disagree": "disagree",
                "confused": "confused", "neutral": "neutral"},
    },
    # agree / neutral / non_aligned(=disagree+confused)
    "merge3_valence": {
        "order": ["agree", "neutral", "non_aligned"],
        "map": {"agree": "agree", "neutral": "neutral",
                "disagree": "non_aligned", "confused": "non_aligned"},
    },
    # agree vs other(収束が認められる軸)
    "binary_agree": {
        "order": ["agree", "other"],
        "map": {"agree": "agree", "neutral": "other",
                "disagree": "other", "confused": "other"},
    },
}

EVALUATION_SCHEMES = ["strict", "context_aware"]
EVALUATION_METHODS = ["row_level", "duration_weighted"]

PRIMARY_OVERLAP_THRESHOLD = 0.5
OVERLAP_THRESHOLDS = [0.3, 0.5, 0.7]

BOOTSTRAP_N = 2000
BOOTSTRAP_RANDOM_SEED = 42

# 主評価条件
PRIMARY_SCHEME = "context_aware"
PRIMARY_METHOD = "row_level"

# --- strict 射影 ---------------------------------------------------------
STRICT_L4_TO_SELF_REPORT = {
    "受容・安定聴取": "agree",
    "不同意・抵抗": "disagree",
    "判断保留・思考中": "confused",
    "抑制的聴取": "neutral",
    "関与・反応": "ambiguous",
    "緊張・防衛": "ambiguous",
    "推定不可": "ambiguous",
}

# --- context_aware 射影 --------------------------------------------------
CONTEXT_AWARE_BASE_MAP = {
    "受容・安定聴取": "agree",
    "不同意・抵抗": "disagree",
    "判断保留・思考中": "confused",
    "抑制的聴取": "neutral",
    "推定不可": "ambiguous",
}

# 既知の L4 ラベル一覧(未知検出用)
KNOWN_L4_LABELS = {
    "受容・安定聴取", "不同意・抵抗", "判断保留・思考中", "抑制的聴取",
    "関与・反応", "緊張・防衛", "推定不可",
}

VALID_PARTICIPANTS = {"A", "B", "C", "D"}

INPUT_ENCODING = "utf-8-sig"
OUTPUT_ENCODING = "utf-8-sig"

# しきい値(少なすぎ判定)
MIN_EVAL_COUNT_WARN = 30
LOW_EVAL_RATE_WARN = 0.2

logger = logging.getLogger("evaluate_ccm")

# 入力検証レコード(input_validation_report.csv 用)
_VALIDATION_ROWS: list[dict] = []


def _record_validation(session_key: str, file_type: str, level: str, issue: str,
                       detail: str = "") -> None:
    _VALIDATION_ROWS.append({
        "session_key": session_key,
        "file_type": file_type,
        "level": level,
        "issue": issue,
        "detail": detail,
    })
    msg = f"[{level}] {session_key} ({file_type}): {issue} {detail}".strip()
    if level == "ERROR":
        logger.error(msg)
    elif level == "WARNING":
        logger.warning(msg)
    else:
        logger.info(msg)


# ===========================================================================
# 時刻パース
# ===========================================================================

def parse_time_to_seconds(value) -> float:
    """'17.1', '00:17.1', '00:01:17.1', '1:17.1' などを秒へ変換する。

    変換不能な場合は NaN を返す。
    """
    if value is None:
        return float("nan")
    if isinstance(value, (int, float)):
        if pd.isna(value):
            return float("nan")
        return float(value)
    s = str(value).strip()
    if s == "" or s.lower() in ("nan", "none"):
        return float("nan")
    try:
        if ":" in s:
            parts = s.split(":")
            parts = [p.strip() for p in parts]
            if len(parts) == 2:  # MM:SS(.s)
                m, sec = parts
                return float(m) * 60.0 + float(sec)
            if len(parts) == 3:  # HH:MM:SS(.s)
                h, m, sec = parts
                return float(h) * 3600.0 + float(m) * 60.0 + float(sec)
            return float("nan")
        return float(s)
    except (ValueError, TypeError):
        return float("nan")


# ===========================================================================
# ファイル発見・対応付け
# ===========================================================================

_CCM_RE = re.compile(r"^(?P<date>\d+)_session0*(?P<num>\d+)_CCM$", re.IGNORECASE)
_LABEL_RE = re.compile(r"^(?P<date>\d+)_session0*(?P<num>\d+)_label$", re.IGNORECASE)


def normalize_session_key(path: Path, file_type: str) -> str | None:
    """ファイル名から正規化した session_key を作る。

    session1 と session01 を同一視する。戻り値は '{date}_session{n}'。
    対象外ファイル(例: *_CCM_with_details)は None を返す。
    """
    stem = path.stem
    pattern = _CCM_RE if file_type == "ccm" else _LABEL_RE
    m = pattern.match(stem)
    if not m:
        return None
    return f"{m.group('date')}_session{int(m.group('num'))}"


def discover_input_files(outputs_dir: Path, labels_dir: Path) -> pd.DataFrame:
    """CCM ファイルと本人申告ラベルファイルを発見し、対応表を作る。"""
    ccm_map: dict[str, Path] = {}
    label_map: dict[str, Path] = {}

    for p in sorted(outputs_dir.glob("*.csv")):
        key = normalize_session_key(p, "ccm")
        if key is not None:
            ccm_map[key] = p

    for p in sorted(labels_dir.glob("*.csv")):
        key = normalize_session_key(p, "label")
        if key is not None:
            label_map[key] = p

    all_keys = sorted(set(ccm_map) | set(label_map))
    rows = []
    for key in all_keys:
        ccm_path = ccm_map.get(key)
        label_path = label_map.get(key)
        if ccm_path is not None and label_path is not None:
            status = "matched"
        elif ccm_path is not None:
            status = "ccm_only"
        else:
            status = "label_only"
        date, num = key.split("_session")
        rows.append({
            "session_key": key,
            "date": date,
            "session_num": int(num),
            "ccm_path": str(ccm_path) if ccm_path else "",
            "label_path": str(label_path) if label_path else "",
            "status": status,
        })

    manifest = pd.DataFrame(rows)
    return manifest


# ===========================================================================
# 入力検証
# ===========================================================================

def validate_ccm_df(df: pd.DataFrame, session_key: str) -> pd.DataFrame:
    """CCM データフレームを検証し、整形して返す。"""
    required = ["start", "end", "phase", "speaker", "listener", "L2", "L3", "L4", "text"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        _record_validation(session_key, "ccm", "ERROR", "必須列不足", str(missing))
        raise ValueError(f"{session_key}: CCM 必須列不足 {missing}")

    out = df.copy()
    out["ccm_start"] = out["start"].map(parse_time_to_seconds)
    out["ccm_end"] = out["end"].map(parse_time_to_seconds)

    n_bad_time = int(out["ccm_start"].isna().sum() + out["ccm_end"].isna().sum())
    if n_bad_time:
        _record_validation(session_key, "ccm", "WARNING", "start/end変換失敗",
                           f"{n_bad_time}件")

    out["speaker"] = out["speaker"].astype(str).str.strip().str.upper()
    out["listener"] = out["listener"].astype(str).str.strip().str.upper()

    bad_part = out[~out["speaker"].isin(VALID_PARTICIPANTS)
                   | ~out["listener"].isin(VALID_PARTICIPANTS)]
    if len(bad_part):
        _record_validation(session_key, "ccm", "WARNING", "speaker/listenerがA-D以外",
                           f"{len(bad_part)}件")

    n_self = int((out["speaker"] == out["listener"]).sum())
    if n_self:
        _record_validation(session_key, "ccm", "WARNING", "speaker==listener",
                           f"{n_self}件")

    bad_order = out[~(out["ccm_start"] < out["ccm_end"])]
    if len(bad_order):
        _record_validation(session_key, "ccm", "WARNING", "start>=end",
                           f"{len(bad_order)}件")

    for col in ["L2", "L3", "L4"]:
        n_na = int(out[col].isna().sum())
        if n_na:
            _record_validation(session_key, "ccm", "WARNING", f"{col}欠損", f"{n_na}件")

    out["phase"] = pd.to_numeric(out["phase"], errors="coerce")
    bad_phase = out[~out["phase"].isin(range(1, 7))]
    if len(bad_phase):
        _record_validation(session_key, "ccm", "WARNING", "phaseが1-6以外",
                           f"{len(bad_phase)}件")

    unknown_l4 = sorted(set(out["L4"].dropna()) - KNOWN_L4_LABELS)
    if unknown_l4:
        _record_validation(session_key, "ccm", "WARNING", "未知のL4ラベル",
                           str(unknown_l4))

    out["session_key"] = session_key
    # 有効な区間のみ保持
    valid = out[(out["ccm_start"] < out["ccm_end"])
                & out["speaker"].isin(VALID_PARTICIPANTS)
                & out["listener"].isin(VALID_PARTICIPANTS)
                & out["L4"].notna()].copy()
    return valid


def validate_label_df(df: pd.DataFrame, session_key: str) -> pd.DataFrame:
    """本人申告ラベルデータフレームを検証する。"""
    required = ["start", "end", "userA", "userB", "userC", "userD"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        _record_validation(session_key, "label", "ERROR", "必須列不足", str(missing))
        raise ValueError(f"{session_key}: label 必須列不足 {missing}")

    out = df.copy()
    out["label_start"] = out["start"].map(parse_time_to_seconds)
    out["label_end"] = out["end"].map(parse_time_to_seconds)

    n_bad = int(out["label_start"].isna().sum() + out["label_end"].isna().sum())
    if n_bad:
        _record_validation(session_key, "label", "WARNING", "start/end変換失敗",
                           f"{n_bad}件")

    bad_order = out[~(out["label_start"] < out["label_end"])]
    if len(bad_order):
        _record_validation(session_key, "label", "WARNING", "start>=end",
                           f"{len(bad_order)}件")
    return out


def reshape_self_report_labels(df: pd.DataFrame, session_key: str) -> pd.DataFrame:
    """横持ち本人申告ラベルを縦持ちへ変換する。"""
    user_to_listener = {"userA": "A", "userB": "B", "userC": "C", "userD": "D"}
    records = []
    n_unknown = 0
    for _, r in df.iterrows():
        ls, le = r["label_start"], r["label_end"]
        if pd.isna(ls) or pd.isna(le) or not (ls < le):
            continue
        for col, listener in user_to_listener.items():
            if col not in df.columns:
                continue
            val = r[col]
            if pd.isna(val):
                continue
            label = str(val).strip().lower()
            if label == "":
                continue
            if label not in SELF_REPORT_LABELS:
                n_unknown += 1
                continue
            records.append({
                "session_key": session_key,
                "label_start": float(ls),
                "label_end": float(le),
                "listener": listener,
                "self_report_label": label,
            })
    if n_unknown:
        _record_validation(session_key, "label", "WARNING", "未知の本人申告ラベル",
                           f"{n_unknown}件(除外)")
    return pd.DataFrame(records, columns=[
        "session_key", "label_start", "label_end", "listener", "self_report_label"
    ])


# ===========================================================================
# L4 → 評価用4ラベル射影
# ===========================================================================

def project_l4_to_eval_label_strict(row: pd.Series) -> dict:
    """strict 方式の評価ラベルを返す。"""
    l4 = row["L4"]
    lab = STRICT_L4_TO_SELF_REPORT.get(l4)
    if lab is None:
        return {"label": "ambiguous", "rule": "strict:unknown_L4"}
    return {"label": lab, "rule": f"strict:{l4}->{lab}"}


def project_l4_to_eval_label_context_aware(row: pd.Series) -> dict:
    """context_aware 方式の評価ラベルを返す。"""
    l4 = row["L4"]
    l2 = row.get("L2")
    phase = row.get("phase")
    listener = row.get("listener")

    # 判断保留・思考中 は L2 文脈で射影(既定は confused)
    # 支援 → agree。反論 は「反駁を聞く=不同意」とは収束しないため neutral(提案1/S3)。
    if l4 == "判断保留・思考中":
        if l2 == "支援":
            return {"label": "agree", "rule": "ctx:判断保留・思考中&支援->agree"}
        if l2 == "反論":
            return {"label": "neutral", "rule": "ctx:判断保留・思考中&反論->neutral"}
        return {"label": "confused", "rule": "ctx:判断保留・思考中->confused"}

    if l4 in CONTEXT_AWARE_BASE_MAP:
        lab = CONTEXT_AWARE_BASE_MAP[l4]
        return {"label": lab, "rule": f"base:{l4}->{lab}"}

    if l4 == "関与・反応":
        if l2 == "支援":
            return {"label": "agree", "rule": "ctx:関与・反応&支援->agree"}
        if l2 == "反論":
            return {"label": "disagree", "rule": "ctx:関与・反応&反論->disagree"}
        if l2 == "発案":
            return {"label": "ambiguous", "rule": "ctx:関与・反応&発案->ambiguous"}
        return {"label": "ambiguous", "rule": "ctx:関与・反応&other->ambiguous"}

    if l4 == "緊張・防衛":
        try:
            phase_i = int(phase)
        except (TypeError, ValueError):
            phase_i = -1
        direct_target = (phase_i == 3 and listener == "C") or \
                        (phase_i == 4 and listener == "A")
        # 反論/直接反駁対象の文脈でも、聞き手の自己申告は不同意に収束しないため
        # neutral とする(提案1/S3)。それ以外は ambiguous。
        if l2 == "反論" or direct_target:
            return {"label": "neutral", "rule": "ctx:緊張・防衛&(反論/直接対象)->neutral"}
        return {"label": "ambiguous", "rule": "ctx:緊張・防衛&other->ambiguous"}

    return {"label": "ambiguous", "rule": "ctx:unknown_L4"}


def add_eval_labels(ccm_df: pd.DataFrame) -> pd.DataFrame:
    """両方式の評価ラベル列を付与する。"""
    out = ccm_df.copy()
    strict = out.apply(project_l4_to_eval_label_strict, axis=1)
    ctx = out.apply(project_l4_to_eval_label_context_aware, axis=1)
    out["L4_eval_label_strict"] = [d["label"] for d in strict]
    out["L4_eval_rule_strict"] = [d["rule"] for d in strict]
    out["L4_eval_label_context_aware"] = [d["label"] for d in ctx]
    out["L4_eval_rule_context_aware"] = [d["rule"] for d in ctx]
    return out


# ===========================================================================
# 区間重なり計算
# ===========================================================================

def _overlap_metrics(ccm_start, ccm_end, label_start, label_end) -> dict:
    overlap_sec = max(0.0, min(ccm_end, label_end) - max(ccm_start, label_start))
    ccm_len = ccm_end - ccm_start
    label_len = label_end - label_start
    union = max(ccm_end, label_end) - min(ccm_start, label_start)
    return {
        "overlap_sec": overlap_sec,
        "overlap_ratio_ccm": overlap_sec / ccm_len if ccm_len > 0 else 0.0,
        "overlap_ratio_label": overlap_sec / label_len if label_len > 0 else 0.0,
        "intersection_over_union": overlap_sec / union if union > 0 else 0.0,
    }


# ===========================================================================
# 評価方法A:行単位(最大重なり)
# ===========================================================================

def build_row_level_matches(
    ccm_df: pd.DataFrame,
    labels_long_df: pd.DataFrame,
    overlap_threshold: float,
    scheme: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """各 CCM 行に最大重なりの本人申告ラベルを対応付ける。"""
    eval_col = f"L4_eval_label_{scheme}"
    label_groups: dict[tuple, list] = {}
    for _, lr in labels_long_df.iterrows():
        label_groups.setdefault((lr["session_key"], lr["listener"]), []).append(lr)

    matches = []
    unmatched = []
    for _, row in ccm_df.iterrows():
        key = (row["session_key"], row["listener"])
        cands = label_groups.get(key, [])
        cs, ce = row["ccm_start"], row["ccm_end"]

        scored = []
        for lr in cands:
            ov = _overlap_metrics(cs, ce, lr["label_start"], lr["label_end"])
            if ov["overlap_sec"] > 0:
                scored.append((ov, lr))

        if not scored:
            unmatched.append({
                "session_key": row["session_key"],
                "ccm_start": cs, "ccm_end": ce, "listener": row["listener"],
                "L4": row["L4"], "L4_eval_label": row[eval_col],
                "evaluation_scheme": scheme, "overlap_threshold": overlap_threshold,
                "reason": "no_overlapping_label",
            })
            continue

        max_ov = max(s[0]["overlap_sec"] for s in scored)
        tied = [s for s in scored if abs(s[0]["overlap_sec"] - max_ov) < 1e-9]
        tied_labels = {s[1]["self_report_label"] for s in tied}
        ambiguous_match = len(tied_labels) > 1
        best_ov, best_lr = tied[0]

        accepted = (best_ov["overlap_sec"] > 0
                    and best_ov["overlap_ratio_ccm"] >= overlap_threshold
                    and not ambiguous_match)

        matches.append({
            "session_key": row["session_key"],
            "ccm_start": cs, "ccm_end": ce, "listener": row["listener"],
            "L2": row["L2"], "L3": row["L3"], "L4": row["L4"],
            "L4_eval_label": row[eval_col],
            "self_report_start": best_lr["label_start"],
            "self_report_end": best_lr["label_end"],
            "self_report_label": best_lr["self_report_label"],
            "overlap_sec": best_ov["overlap_sec"],
            "overlap_ratio_ccm": best_ov["overlap_ratio_ccm"],
            "overlap_ratio_label": best_ov["overlap_ratio_label"],
            "intersection_over_union": best_ov["intersection_over_union"],
            "ambiguous_match": ambiguous_match,
            "accepted": accepted,
            "evaluation_scheme": scheme,
            "overlap_threshold": overlap_threshold,
            "text": row.get("text", ""),
        })

    cols_m = ["session_key", "ccm_start", "ccm_end", "listener", "L2", "L3", "L4",
              "L4_eval_label", "self_report_start", "self_report_end",
              "self_report_label", "overlap_sec", "overlap_ratio_ccm",
              "overlap_ratio_label", "intersection_over_union", "ambiguous_match",
              "accepted", "evaluation_scheme", "overlap_threshold", "text"]
    cols_u = ["session_key", "ccm_start", "ccm_end", "listener", "L4",
              "L4_eval_label", "evaluation_scheme", "overlap_threshold", "reason"]
    return (pd.DataFrame(matches, columns=cols_m),
            pd.DataFrame(unmatched, columns=cols_u))


# ===========================================================================
# 評価方法B:原子区間(時間重み付き)
# ===========================================================================

def build_atomic_intervals(
    ccm_df: pd.DataFrame,
    labels_long_df: pd.DataFrame,
    scheme: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """CCM 区間と本人申告区間を原子区間へ分割し、時間重み付き評価対象を作る。"""
    eval_col = f"L4_eval_label_{scheme}"
    matches = []
    exclusions = []

    keys = set(zip(ccm_df["session_key"], ccm_df["listener"])) | \
        set(zip(labels_long_df["session_key"], labels_long_df["listener"]))

    for (skey, listener) in sorted(keys):
        ccm_sub = ccm_df[(ccm_df["session_key"] == skey)
                         & (ccm_df["listener"] == listener)]
        lab_sub = labels_long_df[(labels_long_df["session_key"] == skey)
                                 & (labels_long_df["listener"] == listener)]
        if ccm_sub.empty or lab_sub.empty:
            continue

        boundaries = set()
        for _, r in ccm_sub.iterrows():
            boundaries.add(round(float(r["ccm_start"]), 6))
            boundaries.add(round(float(r["ccm_end"]), 6))
        for _, r in lab_sub.iterrows():
            boundaries.add(round(float(r["label_start"]), 6))
            boundaries.add(round(float(r["label_end"]), 6))
        bnds = sorted(boundaries)

        for t0, t1 in zip(bnds[:-1], bnds[1:]):
            if t1 - t0 <= 1e-9:
                continue
            mid = (t0 + t1) / 2.0
            # この原子区間で有効な CCM 評価ラベル
            ccm_active = ccm_sub[(ccm_sub["ccm_start"] <= mid)
                                 & (ccm_sub["ccm_end"] > mid)]
            lab_active = lab_sub[(lab_sub["label_start"] <= mid)
                                 & (lab_sub["label_end"] > mid)]
            if ccm_active.empty or lab_active.empty:
                continue

            eval_labels = set(ccm_active[eval_col])
            sr_labels = set(lab_active["self_report_label"])

            if len(eval_labels) > 1:
                exclusions.append({
                    "session_key": skey, "listener": listener,
                    "atom_start": t0, "atom_end": t1, "duration_sec": t1 - t0,
                    "evaluation_scheme": scheme, "reason": "ccm_eval_label_conflict",
                    "detail": str(sorted(eval_labels)),
                })
                continue
            if len(sr_labels) > 1:
                exclusions.append({
                    "session_key": skey, "listener": listener,
                    "atom_start": t0, "atom_end": t1, "duration_sec": t1 - t0,
                    "evaluation_scheme": scheme, "reason": "self_report_conflict",
                    "detail": str(sorted(sr_labels)),
                })
                continue

            eval_label = next(iter(eval_labels))
            sr_label = next(iter(sr_labels))
            if eval_label == "ambiguous":
                exclusions.append({
                    "session_key": skey, "listener": listener,
                    "atom_start": t0, "atom_end": t1, "duration_sec": t1 - t0,
                    "evaluation_scheme": scheme, "reason": "ambiguous_eval_label",
                    "detail": eval_label,
                })
                continue

            matches.append({
                "session_key": skey, "listener": listener,
                "atom_start": t0, "atom_end": t1, "duration_sec": t1 - t0,
                "L4_eval_label": eval_label, "self_report_label": sr_label,
                "evaluation_scheme": scheme,
            })

    cols_m = ["session_key", "listener", "atom_start", "atom_end", "duration_sec",
              "L4_eval_label", "self_report_label", "evaluation_scheme"]
    cols_e = ["session_key", "listener", "atom_start", "atom_end", "duration_sec",
              "evaluation_scheme", "reason", "detail"]
    return (pd.DataFrame(matches, columns=cols_m),
            pd.DataFrame(exclusions, columns=cols_e))


# ===========================================================================
# 指標
# ===========================================================================

def compute_classification_metrics(y_true, y_pred, sample_weight=None,
                                   labels=None) -> dict:
    """分類指標を計算する(labels 未指定時は4クラス LABEL_ORDER)。"""
    labels = list(labels) if labels is not None else LABEL_ORDER
    y_true = list(y_true)
    y_pred = list(y_pred)
    if len(y_true) == 0:
        out = {k: float("nan") for k in
               ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall",
                "macro_f1", "weighted_f1", "cohen_kappa"]}
        out["n_samples"] = 0
        out["total_weight"] = 0.0
        for lab in labels:
            out[f"precision_{lab}"] = float("nan")
            out[f"recall_{lab}"] = float("nan")
            out[f"f1_{lab}"] = float("nan")
            out[f"support_{lab}"] = 0.0
        return out

    sw = None if sample_weight is None else np.asarray(sample_weight, dtype=float)

    acc = accuracy_score(y_true, y_pred, sample_weight=sw)
    try:
        bal = balanced_accuracy_score(y_true, y_pred, sample_weight=sw)
    except ValueError:
        bal = float("nan")
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0,
        sample_weight=sw)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0,
        sample_weight=sw)
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0,
        sample_weight=sw)
    try:
        kappa = cohen_kappa_score(y_true, y_pred, labels=labels, sample_weight=sw)
    except ValueError:
        kappa = float("nan")

    # support(重み付き)
    cm = confusion_matrix(y_true, y_pred, labels=labels, sample_weight=sw)
    support = cm.sum(axis=1)

    out = {
        "accuracy": float(acc),
        "balanced_accuracy": float(bal),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "cohen_kappa": float(kappa),
        "n_samples": int(len(y_true)),
        "total_weight": float(sw.sum()) if sw is not None else float(len(y_true)),
    }
    for i, lab in enumerate(labels):
        out[f"precision_{lab}"] = float(p[i])
        out[f"recall_{lab}"] = float(r[i])
        out[f"f1_{lab}"] = float(f1[i])
        out[f"support_{lab}"] = float(support[i])
    return out


def compute_confusion_matrices(y_true, y_pred, sample_weight=None, labels=None
                               ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """カウント混同行列と正規化(行=true)混同行列を返す。"""
    labels = list(labels) if labels is not None else LABEL_ORDER
    sw = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    cm = confusion_matrix(y_true, y_pred, labels=labels, sample_weight=sw)
    cm = np.asarray(cm, dtype=float)
    counts = pd.DataFrame(cm, index=labels, columns=labels)
    with np.errstate(invalid="ignore", divide="ignore"):
        row_sums = cm.sum(axis=1, keepdims=True)
        norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)
    normalized = pd.DataFrame(norm, index=labels, columns=labels)
    return counts, normalized


# ===========================================================================
# カバレッジ
# ===========================================================================

def compute_coverage_report(ccm_df, row_matches, scheme, threshold) -> pd.DataFrame:
    """行単位評価のカバレッジを overall / session / L4 別に集計する。"""
    eval_col = f"L4_eval_label_{scheme}"
    rows = []

    def _cov_record(level, group, sub_ccm, sub_match):
        total = len(sub_ccm)
        non_amb = int((sub_ccm[eval_col] != "ambiguous").sum())
        overlapped = len(sub_match)
        thr_met = int((sub_match["overlap_ratio_ccm"] >= threshold).sum()) \
            if overlapped else 0
        final = int(((sub_match["accepted"])
                     & (sub_match["L4_eval_label"] != "ambiguous")
                     & (sub_match["self_report_label"].isin(LABEL_ORDER))).sum()) \
            if overlapped else 0
        amb_excl = int((sub_ccm[eval_col] == "ambiguous").sum())
        no_interval = total - overlapped
        insufficient = int((sub_match["overlap_ratio_ccm"] < threshold).sum()) \
            if overlapped else 0
        conflict = int(sub_match["ambiguous_match"].sum()) if overlapped else 0
        rows.append({
            "level": level, "group": group,
            "evaluation_scheme": scheme, "evaluation_method": "row_level",
            "overlap_threshold": threshold,
            "ccm_total_rows": total,
            "non_ambiguous_eval_rows": non_amb,
            "overlapped_rows": overlapped,
            "threshold_met_rows": thr_met,
            "final_evaluated_rows": final,
            "evaluation_rate": final / total if total else float("nan"),
            "ambiguous_excluded": amb_excl,
            "no_interval_match": no_interval,
            "insufficient_overlap": insufficient,
            "label_conflict": conflict,
        })

    _cov_record("overall", "ALL", ccm_df, row_matches)

    for skey, g in ccm_df.groupby("session_key"):
        m = row_matches[row_matches["session_key"] == skey]
        _cov_record("session", skey, g, m)

    for l4, g in ccm_df.groupby("L4"):
        m = row_matches[row_matches["L4"] == l4]
        _cov_record("L4", l4, g, m)

    return pd.DataFrame(rows)


# ===========================================================================
# ブートストラップ信頼区間(セッション単位)
# ===========================================================================

def compute_session_bootstrap_ci(per_session, n_boot, seed, scheme, method,
                                 threshold) -> pd.DataFrame:
    """セッション単位ブートストラップで Macro-F1 と kappa の信頼区間を出す。

    per_session: dict[session_key] -> dict(y_true, y_pred, weight)
    """
    session_keys = list(per_session.keys())
    n_sessions = len(session_keys)
    rng = np.random.default_rng(seed)

    warning = ""
    if n_sessions < 5:
        warning = f"セッション数={n_sessions} と少なく、信頼区間は不安定で予備的である"

    macro_f1s, kappas = [], []
    for _ in range(n_boot):
        chosen = rng.choice(session_keys, size=n_sessions, replace=True)
        yt, yp, w = [], [], []
        for sk in chosen:
            d = per_session[sk]
            yt.extend(d["y_true"])
            yp.extend(d["y_pred"])
            if d["weight"] is not None:
                w.extend(d["weight"])
        if len(yt) == 0:
            continue
        sw = w if len(w) == len(yt) and len(w) > 0 else None
        _, _, mf1, _ = precision_recall_fscore_support(
            yt, yp, labels=LABEL_ORDER, average="macro", zero_division=0,
            sample_weight=sw)
        try:
            kp = cohen_kappa_score(yt, yp, labels=LABEL_ORDER, sample_weight=sw)
        except ValueError:
            kp = float("nan")
        macro_f1s.append(mf1)
        kappas.append(kp)

    def _ci(arr):
        arr = np.asarray([x for x in arr if not np.isnan(x)], dtype=float)
        if len(arr) == 0:
            return float("nan"), float("nan"), float("nan")
        return float(np.mean(arr)), float(np.percentile(arr, 2.5)), \
            float(np.percentile(arr, 97.5))

    mf1_mean, mf1_lo, mf1_hi = _ci(macro_f1s)
    kp_mean, kp_lo, kp_hi = _ci(kappas)

    return pd.DataFrame([
        {"metric": "macro_f1", "mean": mf1_mean, "ci_low": mf1_lo, "ci_high": mf1_hi,
         "n_sessions": n_sessions, "n_bootstrap": n_boot,
         "evaluation_scheme": scheme, "evaluation_method": method,
         "overlap_threshold": threshold, "warning": warning},
        {"metric": "cohen_kappa", "mean": kp_mean, "ci_low": kp_lo, "ci_high": kp_hi,
         "n_sessions": n_sessions, "n_bootstrap": n_boot,
         "evaluation_scheme": scheme, "evaluation_method": method,
         "overlap_threshold": threshold, "warning": warning},
    ])


# ===========================================================================
# ラベル粒度(クラス統合)
# ===========================================================================

def map_granularity(series, granularity: str):
    """4クラスラベルを指定粒度へ写像する。"""
    mapping = LABEL_GRANULARITIES[granularity]["map"]
    return [mapping.get(x, x) for x in series]


# ===========================================================================
# Leave-One-Session-Out 検証
# ===========================================================================

def compute_loso_metrics(eval_df, scheme, method, threshold,
                         granularity="full4", weight_col=None) -> pd.DataFrame:
    """セッションを1つずつ held-out にした汎化性能を出す。

    固定ルール評価のため予測はfoldに依存しないが、各 held-out セッションでの
    指標(test)と残りセッションでの指標(train view)を比較し、セッション間の
    安定性・汎化ギャップを定量化する(過剰適合の確認用)。
    """
    order = LABEL_GRANULARITIES[granularity]["order"]
    sessions = sorted(eval_df["session_key"].unique())
    rows = []
    for held in sessions:
        test = eval_df[eval_df["session_key"] == held]
        train = eval_df[eval_df["session_key"] != held]
        tw = test[weight_col] if weight_col else None
        rw = train[weight_col] if weight_col else None
        tm = compute_classification_metrics(
            map_granularity(test["self_report_label"], granularity),
            map_granularity(test["L4_eval_label"], granularity), tw, order)
        rm_ = compute_classification_metrics(
            map_granularity(train["self_report_label"], granularity),
            map_granularity(train["L4_eval_label"], granularity), rw, order)
        rows.append({
            "held_out_session": held,
            "evaluation_scheme": scheme, "evaluation_method": method,
            "overlap_threshold": threshold, "granularity": granularity,
            "n_test": int(len(test)), "n_train": int(len(train)),
            "test_accuracy": tm["accuracy"],
            "test_balanced_accuracy": tm["balanced_accuracy"],
            "test_macro_f1": tm["macro_f1"],
            "test_cohen_kappa": tm["cohen_kappa"],
            "train_macro_f1": rm_["macro_f1"],
            "train_cohen_kappa": rm_["cohen_kappa"],
            "gap_macro_f1": rm_["macro_f1"] - tm["macro_f1"],
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        summary = {
            "held_out_session": "MEAN±STD",
            "evaluation_scheme": scheme, "evaluation_method": method,
            "overlap_threshold": threshold, "granularity": granularity,
            "n_test": int(df["n_test"].mean()), "n_train": int(df["n_train"].mean()),
            "test_accuracy": df["test_accuracy"].mean(),
            "test_balanced_accuracy": df["test_balanced_accuracy"].mean(),
            "test_macro_f1": df["test_macro_f1"].mean(),
            "test_cohen_kappa": df["test_cohen_kappa"].mean(),
            "train_macro_f1": df["train_macro_f1"].mean(),
            "train_cohen_kappa": df["train_cohen_kappa"].mean(),
            "gap_macro_f1": df["gap_macro_f1"].mean(),
        }
        df = pd.concat([df, pd.DataFrame([summary])], ignore_index=True)
    return df


# ===========================================================================
# 図
# ===========================================================================

def _plot_confusion(counts_df, normalized_df, title, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(counts_df, annot=True, fmt=".1f", cmap="Blues",
                xticklabels=LABEL_ORDER, yticklabels=LABEL_ORDER, ax=axes[0],
                cbar=True)
    axes[0].set_title(f"{title}\n(counts)")
    axes[0].set_xlabel("L4_eval_label (predicted)")
    axes[0].set_ylabel("self-report reference label")
    sns.heatmap(normalized_df, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                xticklabels=LABEL_ORDER, yticklabels=LABEL_ORDER, ax=axes[1],
                cbar=True)
    axes[1].set_title(f"{title}\n(row-normalized)")
    axes[1].set_xlabel("L4_eval_label (predicted)")
    axes[1].set_ylabel("self-report reference label")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_figures(cm_store, coverage_overall_df, sensitivity_df, fig_dir) -> None:
    """必須の図を保存する。"""
    fig_dir.mkdir(parents=True, exist_ok=True)

    spec_cms = [
        ("strict", "row_level", PRIMARY_OVERLAP_THRESHOLD,
         "confusion_matrix_strict_row_level_0.5.png",
         "strict / row_level / overlap>=0.5"),
        ("context_aware", "row_level", PRIMARY_OVERLAP_THRESHOLD,
         "confusion_matrix_context_aware_row_level_0.5.png",
         "context_aware / row_level / overlap>=0.5"),
        ("strict", "duration_weighted", None,
         "confusion_matrix_strict_duration_weighted.png",
         "strict / duration_weighted"),
        ("context_aware", "duration_weighted", None,
         "confusion_matrix_context_aware_duration_weighted.png",
         "context_aware / duration_weighted"),
    ]
    for scheme, method, thr, fname, title in spec_cms:
        key = (scheme, method, thr)
        if key in cm_store:
            counts, norm = cm_store[key]
            _plot_confusion(counts, norm, title, fig_dir / fname)

    # coverage_by_session
    if not coverage_overall_df.empty:
        sess = coverage_overall_df[coverage_overall_df["level"] == "session"].copy()
        if not sess.empty:
            sess = sess[(sess["evaluation_scheme"] == PRIMARY_SCHEME)
                        & (sess["overlap_threshold"] == PRIMARY_OVERLAP_THRESHOLD)]
        if not sess.empty:
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.bar(sess["group"], sess["evaluation_rate"], color="steelblue")
            ax.set_ylabel("evaluation rate (coverage)")
            ax.set_xlabel("session")
            ax.set_title(f"Coverage by session "
                         f"({PRIMARY_SCHEME} / row_level / >=0.5)")
            ax.set_ylim(0, 1)
            plt.xticks(rotation=30, ha="right")
            fig.tight_layout()
            fig.savefig(fig_dir / "coverage_by_session.png", dpi=150)
            plt.close(fig)

    # macro_f1_by_overlap_threshold
    if not sensitivity_df.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        for scheme in EVALUATION_SCHEMES:
            sub = sensitivity_df[sensitivity_df["evaluation_scheme"] == scheme]
            sub = sub.sort_values("overlap_threshold")
            if not sub.empty:
                ax.plot(sub["overlap_threshold"], sub["macro_f1"],
                        marker="o", label=scheme)
        ax.set_xlabel("overlap threshold")
        ax.set_ylabel("Macro-F1")
        ax.set_title("Macro-F1 by overlap threshold (row_level)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "macro_f1_by_overlap_threshold.png", dpi=150)
        plt.close(fig)


# ===========================================================================
# main
# ===========================================================================

def _setup_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    logger.addHandler(fh)
    logger.addHandler(ch)


def _get_eval_arrays(scheme, method, threshold, row_store, atomic_store):
    """評価用 (df, y_true, y_pred, weight) を返す。"""
    if method == "row_level":
        df = row_store[(scheme, threshold)]
        sel = df[(df["accepted"])
                 & (df["L4_eval_label"] != "ambiguous")
                 & (df["self_report_label"].isin(LABEL_ORDER))].copy()
        return sel, sel["self_report_label"], sel["L4_eval_label"], None
    else:
        df = atomic_store[scheme]
        sel = df[(df["L4_eval_label"].isin(LABEL_ORDER))
                 & (df["self_report_label"].isin(LABEL_ORDER))].copy()
        return sel, sel["self_report_label"], sel["L4_eval_label"], sel["duration_sec"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CCM の L4 と本人自己申告ラベルの一致度を評価する。")
    parser.add_argument("--outputs_dir", type=Path, default=Path("outputs"))
    parser.add_argument("--labels_dir", type=Path, default=Path("labels"))
    parser.add_argument("--output_dir", type=Path, default=Path("evaluation_outputs"))
    parser.add_argument("--primary_overlap_threshold", type=float,
                        default=PRIMARY_OVERLAP_THRESHOLD)
    parser.add_argument("--overlap_thresholds", type=float, nargs="+",
                        default=OVERLAP_THRESHOLDS)
    parser.add_argument("--bootstrap_n", type=int, default=BOOTSTRAP_N)
    parser.add_argument("--bootstrap_seed", type=int, default=BOOTSTRAP_RANDOM_SEED)
    args = parser.parse_args()

    out_dir = args.output_dir
    tables = out_dir / "tables"
    figures = out_dir / "figures"
    logs = out_dir / "logs"
    configs = out_dir / "configs"
    for d in (tables, figures, logs, configs):
        d.mkdir(parents=True, exist_ok=True)

    _setup_logging(logs / "evaluation_log.txt")
    logger.info("=== evaluate_ccm 開始 ===")

    thresholds = sorted(set(args.overlap_thresholds))
    primary_thr = args.primary_overlap_threshold

    # 設定保存
    config = {
        "outputs_dir": str(args.outputs_dir),
        "labels_dir": str(args.labels_dir),
        "output_dir": str(out_dir),
        "self_report_labels": SELF_REPORT_LABELS,
        "label_order": LABEL_ORDER,
        "evaluation_schemes": EVALUATION_SCHEMES,
        "evaluation_methods": EVALUATION_METHODS,
        "overlap_thresholds": thresholds,
        "primary_overlap_threshold": primary_thr,
        "primary_scheme": PRIMARY_SCHEME,
        "primary_method": PRIMARY_METHOD,
        "bootstrap_n": args.bootstrap_n,
        "bootstrap_seed": args.bootstrap_seed,
        "strict_map": STRICT_L4_TO_SELF_REPORT,
        "context_aware_base_map": CONTEXT_AWARE_BASE_MAP,
    }
    (configs / "evaluation_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- ファイル発見 ---
    manifest = discover_input_files(args.outputs_dir, args.labels_dir)
    manifest.to_csv(tables / "session_manifest.csv", index=False,
                    encoding=OUTPUT_ENCODING)

    n_ccm_files = int((manifest["ccm_path"] != "").sum())
    n_label_files = int((manifest["label_path"] != "").sum())
    matched = manifest[manifest["status"] == "matched"]
    unmatched_files = manifest[manifest["status"] != "matched"]
    for _, r in unmatched_files.iterrows():
        _record_validation(r["session_key"], r["status"], "WARNING",
                           "セッションファイルの片方が欠損", r["status"])

    # --- 読み込み・検証・射影 ---
    ccm_frames = []
    label_long_frames = []
    for _, r in matched.iterrows():
        skey = r["session_key"]
        ccm_raw = pd.read_csv(r["ccm_path"], encoding=INPUT_ENCODING)
        lab_raw = pd.read_csv(r["label_path"], encoding=INPUT_ENCODING)
        ccm_v = validate_ccm_df(ccm_raw, skey)
        lab_v = validate_label_df(lab_raw, skey)
        lab_long = reshape_self_report_labels(lab_v, skey)
        ccm_frames.append(ccm_v)
        label_long_frames.append(lab_long)

    pd.DataFrame(_VALIDATION_ROWS).to_csv(
        tables / "input_validation_report.csv", index=False, encoding=OUTPUT_ENCODING)

    if not ccm_frames:
        logger.error("対応できたセッションがありません。終了します。")
        print("対応できたセッションがありません。manifest を確認してください。")
        return

    ccm_all = pd.concat(ccm_frames, ignore_index=True)
    labels_long = pd.concat(label_long_frames, ignore_index=True)
    ccm_all = add_eval_labels(ccm_all)

    # ccm_with_eval_labels.csv
    eval_label_cols = [
        "session_key", "ccm_start", "ccm_end", "phase", "speaker", "listener",
        "L2", "L3", "L4",
        "L4_eval_label_strict", "L4_eval_rule_strict",
        "L4_eval_label_context_aware", "L4_eval_rule_context_aware", "text",
    ]
    ccm_all.reindex(columns=eval_label_cols).to_csv(
        tables / "ccm_with_eval_labels.csv", index=False, encoding=OUTPUT_ENCODING)

    # --- 行単位対応付け(scheme x threshold) ---
    row_store: dict[tuple, pd.DataFrame] = {}
    all_matches, all_unmatched = [], []
    for scheme in EVALUATION_SCHEMES:
        for thr in thresholds:
            m, u = build_row_level_matches(ccm_all, labels_long, thr, scheme)
            row_store[(scheme, thr)] = m
            all_matches.append(m)
            all_unmatched.append(u)
    pd.concat(all_matches, ignore_index=True).to_csv(
        tables / "row_level_matches.csv", index=False, encoding=OUTPUT_ENCODING)
    pd.concat(all_unmatched, ignore_index=True).to_csv(
        tables / "row_level_unmatched.csv", index=False, encoding=OUTPUT_ENCODING)

    # --- 原子区間対応付け(scheme) ---
    atomic_store: dict[str, pd.DataFrame] = {}
    all_atomic, all_atomic_excl = [], []
    for scheme in EVALUATION_SCHEMES:
        am, ae = build_atomic_intervals(ccm_all, labels_long, scheme)
        atomic_store[scheme] = am
        all_atomic.append(am)
        all_atomic_excl.append(ae)
    pd.concat(all_atomic, ignore_index=True).to_csv(
        tables / "atomic_interval_matches.csv", index=False, encoding=OUTPUT_ENCODING)
    pd.concat(all_atomic_excl, ignore_index=True).to_csv(
        tables / "atomic_interval_exclusions.csv", index=False, encoding=OUTPUT_ENCODING)

    # --- 指標計算(全組み合わせ) ---
    metrics_overall_rows = []
    metrics_by_session_rows = []
    metrics_by_class_rows = []
    cm_store: dict[tuple, tuple] = {}

    def _eval_combo(scheme, method, threshold):
        sel, y_true, y_pred, weight = _get_eval_arrays(
            scheme, method, threshold, row_store, atomic_store)
        thr_label = threshold if threshold is not None else "NA"

        if len(y_true) == 0:
            _record_validation(f"{scheme}/{method}/{thr_label}", "metrics",
                               "WARNING", "評価対象件数が0", "")
        elif len(y_true) < MIN_EVAL_COUNT_WARN:
            _record_validation(f"{scheme}/{method}/{thr_label}", "metrics",
                               "WARNING", "評価対象件数が少なすぎる", f"{len(y_true)}件")

        metrics = compute_classification_metrics(y_true, y_pred, weight)
        base = {"evaluation_scheme": scheme, "evaluation_method": method,
                "overlap_threshold": thr_label}
        metrics_overall_rows.append({**base, **metrics})

        # support0クラス警告
        for lab in LABEL_ORDER:
            if metrics[f"support_{lab}"] == 0 and len(y_true) > 0:
                _record_validation(f"{scheme}/{method}/{thr_label}", "metrics",
                                   "WARNING", "特定クラスのsupportが0", lab)
            metrics_by_class_rows.append({
                **base, "class": lab,
                "precision": metrics[f"precision_{lab}"],
                "recall": metrics[f"recall_{lab}"],
                "f1": metrics[f"f1_{lab}"],
                "support": metrics[f"support_{lab}"],
            })

        # 混同行列
        if len(y_true) > 0:
            counts, norm = compute_confusion_matrices(y_true, y_pred, weight)
        else:
            counts = pd.DataFrame(0.0, index=LABEL_ORDER, columns=LABEL_ORDER)
            norm = counts.copy()
        cm_store[(scheme, method, threshold)] = (counts, norm)
        # 行単位は閾値をファイル名に含め、duration_weighted は閾値非依存なので含めない
        if threshold is not None:
            cname = f"confusion_matrix_{scheme}_{method}_{threshold}"
        else:
            cname = f"confusion_matrix_{scheme}_{method}"
        counts.to_csv(tables / f"{cname}_counts.csv", encoding=OUTPUT_ENCODING)
        norm.to_csv(tables / f"{cname}_normalized.csv", encoding=OUTPUT_ENCODING)

        # セッション別
        if len(sel) > 0:
            wcol = "duration_sec" if method == "duration_weighted" else None
            for skey, g in sel.groupby("session_key"):
                w = g[wcol] if wcol else None
                sm = compute_classification_metrics(
                    g["self_report_label"], g["L4_eval_label"], w)
                metrics_by_session_rows.append(
                    {**base, "session_key": skey, **sm})

    for scheme in EVALUATION_SCHEMES:
        for thr in thresholds:
            _eval_combo(scheme, "row_level", thr)
        _eval_combo(scheme, "duration_weighted", None)

    metrics_overall = pd.DataFrame(metrics_overall_rows)
    metrics_overall.to_csv(tables / "metrics_overall.csv", index=False,
                           encoding=OUTPUT_ENCODING)
    pd.DataFrame(metrics_by_session_rows).to_csv(
        tables / "metrics_by_session.csv", index=False, encoding=OUTPUT_ENCODING)
    pd.DataFrame(metrics_by_class_rows).to_csv(
        tables / "metrics_by_class.csv", index=False, encoding=OUTPUT_ENCODING)

    # --- ラベル粒度別指標(希少クラスのバランス確認) ---
    granularity_rows = []
    granularity_class_rows = []
    for scheme in EVALUATION_SCHEMES:
        combos = [("row_level", thr) for thr in thresholds]
        combos.append(("duration_weighted", None))
        for method, threshold in combos:
            sel, y_true, y_pred, weight = _get_eval_arrays(
                scheme, method, threshold, row_store, atomic_store)
            thr_label = threshold if threshold is not None else "NA"
            for gran, spec in LABEL_GRANULARITIES.items():
                order = spec["order"]
                yt = map_granularity(y_true, gran)
                yp = map_granularity(y_pred, gran)
                gm = compute_classification_metrics(yt, yp, weight, order)
                base = {"evaluation_scheme": scheme, "evaluation_method": method,
                        "overlap_threshold": thr_label, "granularity": gran,
                        "n_classes": len(order)}
                core = {k: gm[k] for k in
                        ["accuracy", "balanced_accuracy", "macro_precision",
                         "macro_recall", "macro_f1", "weighted_f1", "cohen_kappa",
                         "n_samples"]}
                granularity_rows.append({**base, **core})
                for lab in order:
                    granularity_class_rows.append({
                        **base, "class": lab,
                        "precision": gm[f"precision_{lab}"],
                        "recall": gm[f"recall_{lab}"],
                        "f1": gm[f"f1_{lab}"],
                        "support": gm[f"support_{lab}"],
                    })
                # 主評価条件は統合粒度の混同行列も保存
                if (scheme == PRIMARY_SCHEME and method == PRIMARY_METHOD
                        and threshold == primary_thr and gran != "full4"
                        and len(yt) > 0):
                    c, n = compute_confusion_matrices(yt, yp, weight, order)
                    cname = (f"confusion_matrix_{scheme}_{method}_"
                             f"{primary_thr}_{gran}")
                    c.to_csv(tables / f"{cname}_counts.csv", encoding=OUTPUT_ENCODING)
                    n.to_csv(tables / f"{cname}_normalized.csv",
                             encoding=OUTPUT_ENCODING)
    metrics_by_granularity = pd.DataFrame(granularity_rows)
    metrics_by_granularity.to_csv(
        tables / "metrics_by_granularity.csv", index=False, encoding=OUTPUT_ENCODING)
    pd.DataFrame(granularity_class_rows).to_csv(
        tables / "metrics_by_class_granularity.csv", index=False,
        encoding=OUTPUT_ENCODING)

    # --- LOSO 検証(各 scheme × row_level/primary_thr × 全粒度) ---
    loso_frames = []
    for scheme in EVALUATION_SCHEMES:
        sel_l, _, _, _ = _get_eval_arrays(
            scheme, "row_level", primary_thr, row_store, atomic_store)
        if len(sel_l) == 0:
            continue
        for gran in LABEL_GRANULARITIES:
            loso_frames.append(compute_loso_metrics(
                sel_l, scheme, "row_level", primary_thr, granularity=gran))
    loso_metrics = pd.concat(loso_frames, ignore_index=True) if loso_frames \
        else pd.DataFrame()
    if not loso_metrics.empty:
        loso_metrics.to_csv(tables / "loso_metrics.csv", index=False,
                            encoding=OUTPUT_ENCODING)

    # --- カバレッジ ---
    coverage_frames = []
    for scheme in EVALUATION_SCHEMES:
        for thr in thresholds:
            cov = compute_coverage_report(ccm_all, row_store[(scheme, thr)],
                                          scheme, thr)
            coverage_frames.append(cov)
    coverage_all = pd.concat(coverage_frames, ignore_index=True)
    coverage_all.to_csv(tables / "coverage_report.csv", index=False,
                        encoding=OUTPUT_ENCODING)

    # 評価対象率が極端に低い警告
    cov_primary = coverage_all[(coverage_all["level"] == "overall")
                               & (coverage_all["evaluation_scheme"] == PRIMARY_SCHEME)
                               & (coverage_all["overlap_threshold"] == primary_thr)]
    if not cov_primary.empty:
        rate = float(cov_primary.iloc[0]["evaluation_rate"])
        if rate < LOW_EVAL_RATE_WARN:
            _record_validation("PRIMARY", "coverage", "WARNING",
                               "評価対象率が極端に低い", f"{rate:.3f}")

    # --- 感度分析(Macro-F1 vs threshold, row_level) ---
    sens_rows = []
    for scheme in EVALUATION_SCHEMES:
        for thr in thresholds:
            row = metrics_overall[
                (metrics_overall["evaluation_scheme"] == scheme)
                & (metrics_overall["evaluation_method"] == "row_level")
                & (metrics_overall["overlap_threshold"] == thr)]
            if not row.empty:
                sens_rows.append({
                    "evaluation_scheme": scheme, "overlap_threshold": thr,
                    "macro_f1": float(row.iloc[0]["macro_f1"]),
                    "accuracy": float(row.iloc[0]["accuracy"]),
                    "cohen_kappa": float(row.iloc[0]["cohen_kappa"]),
                    "n_samples": int(row.iloc[0]["n_samples"]),
                })
    sensitivity_df = pd.DataFrame(sens_rows)
    sensitivity_df.to_csv(tables / "overlap_threshold_sensitivity.csv", index=False,
                          encoding=OUTPUT_ENCODING)

    # --- 不一致例 ---
    primary_matches = row_store[(PRIMARY_SCHEME, primary_thr)]
    mis = primary_matches[(primary_matches["accepted"])
                          & (primary_matches["L4_eval_label"] != "ambiguous")
                          & (primary_matches["self_report_label"].isin(LABEL_ORDER))
                          & (primary_matches["L4_eval_label"]
                             != primary_matches["self_report_label"])].copy()
    mis_cols = ["session_key", "listener", "ccm_start", "ccm_end", "L2", "L3", "L4",
                "L4_eval_label", "self_report_label", "overlap_sec",
                "overlap_ratio_ccm", "text"]
    mis.reindex(columns=mis_cols).to_csv(
        tables / "misclassification_examples.csv", index=False,
        encoding=OUTPUT_ENCODING)

    # --- ブートストラップ CI(主評価条件) ---
    sel_p, yt_p, yp_p, w_p = _get_eval_arrays(
        PRIMARY_SCHEME, PRIMARY_METHOD, primary_thr, row_store, atomic_store)
    per_session = {}
    for skey, g in sel_p.groupby("session_key"):
        per_session[skey] = {
            "y_true": list(g["self_report_label"]),
            "y_pred": list(g["L4_eval_label"]),
            "weight": None,
        }
    if per_session:
        boot = compute_session_bootstrap_ci(
            per_session, args.bootstrap_n, args.bootstrap_seed,
            PRIMARY_SCHEME, PRIMARY_METHOD, primary_thr)
        boot.to_csv(tables / "bootstrap_ci.csv", index=False,
                    encoding=OUTPUT_ENCODING)
    else:
        boot = pd.DataFrame()

    # --- 図 ---
    save_figures(cm_store, coverage_all, sensitivity_df, figures)

    # --- 研究上の注意 ---
    notes = [
        "本評価はL4の絶対的な正解率ではなく、本人自己申告4分類(self-report reference "
        "label)に対する一致度・収束的妥当性の予備的評価である。",
        "本人申告区間とCCM区間は異なるため、時間重なりによって対応付けている。",
        "strict方式では曖昧なL4を除外するため、精度と同時にカバレッジ(評価対象率)を"
        "確認する必要がある。",
        "context_aware方式はL2や反駁文脈を利用するため、strict方式より評価対象率は"
        "上がるが、射影規則への依存が増える。",
        f"対応セッション数={len(matched)} と少なく、結果は予備的評価として扱う必要がある。",
        "自己申告の disagree/confused は希少かつL4と収束しにくいため、4クラスに加えて"
        "統合粒度(merge3_valence / binary_agree)でもバランスを確認すること。"
        "希少クラスの精度を4セッションに合わせて無理に上げると過剰適合になる。",
        "LOSO(leave-one-session-out)の held-out 指標とtrain指標の差(汎化ギャップ)を"
        "確認し、セッション間ばらつきが大きい場合はルール調整の効果をノイズと区別すること。",
    ]
    for n in notes:
        logger.info("[研究上の注意] " + n)

    # --- 品質確認サマリ ---
    _print_summary(args, manifest, n_ccm_files, n_label_files, matched,
                   unmatched_files, ccm_all, labels_long, coverage_all,
                   metrics_overall, boot, primary_thr, out_dir, notes,
                   metrics_by_granularity, loso_metrics)

    logger.info("=== evaluate_ccm 終了 ===")


def _print_summary(args, manifest, n_ccm_files, n_label_files, matched,
                   unmatched_files, ccm_all, labels_long, coverage_all,
                   metrics_overall, boot, primary_thr, out_dir, notes,
                   metrics_by_granularity=None, loso_metrics=None) -> None:
    def _cov(scheme):
        c = coverage_all[(coverage_all["level"] == "overall")
                         & (coverage_all["evaluation_scheme"] == scheme)
                         & (coverage_all["overlap_threshold"] == primary_thr)]
        if c.empty:
            return 0, float("nan")
        return int(c.iloc[0]["final_evaluated_rows"]), \
            float(c.iloc[0]["evaluation_rate"])

    strict_n, strict_rate = _cov("strict")
    ctx_n, ctx_rate = _cov("context_aware")

    pm = metrics_overall[
        (metrics_overall["evaluation_scheme"] == PRIMARY_SCHEME)
        & (metrics_overall["evaluation_method"] == PRIMARY_METHOD)
        & (metrics_overall["overlap_threshold"] == primary_thr)]

    print("\n" + "=" * 64)
    print("  CCM L4 ⇔ 本人自己申告ラベル 一致度評価 サマリ")
    print("=" * 64)
    print(f"発見CCMファイル数        : {n_ccm_files}")
    print(f"発見ラベルファイル数      : {n_label_files}")
    print(f"対応できたセッション数    : {len(matched)}")
    if len(unmatched_files):
        print("対応できなかったファイル  :")
        for _, r in unmatched_files.iterrows():
            print(f"    {r['session_key']} ({r['status']})")
    else:
        print("対応できなかったファイル  : なし")
    print(f"CCM総行数(評価対象)     : {len(ccm_all)}")
    print(f"本人申告ラベル総件数      : {len(labels_long)}")
    print(f"strict 評価対象          : {strict_n} 件 ({strict_rate:.1%})")
    print(f"context_aware 評価対象    : {ctx_n} 件 ({ctx_rate:.1%})")
    print(f"\n主評価条件 [{PRIMARY_SCHEME} / {PRIMARY_METHOD} / overlap>={primary_thr}]:")
    if not pm.empty:
        row = pm.iloc[0]
        print(f"    Accuracy          : {row['accuracy']:.3f}")
        print(f"    Balanced Accuracy : {row['balanced_accuracy']:.3f}")
        print(f"    Macro-F1          : {row['macro_f1']:.3f}")
        print(f"    Cohen's kappa     : {row['cohen_kappa']:.3f}")
        print(f"    評価件数          : {int(row['n_samples'])}")
    if not boot.empty:
        print("\n  セッション単位ブートストラップ95%CI:")
        for _, br in boot.iterrows():
            print(f"    {br['metric']:<12}: {br['mean']:.3f} "
                  f"[{br['ci_low']:.3f}, {br['ci_high']:.3f}]")
        warn_txt = boot.iloc[0]["warning"]
        if warn_txt:
            print(f"    注意: {warn_txt}")

    # ラベル粒度別(希少クラスのバランス確認)
    if metrics_by_granularity is not None and not metrics_by_granularity.empty:
        g = metrics_by_granularity[
            (metrics_by_granularity["evaluation_scheme"] == PRIMARY_SCHEME)
            & (metrics_by_granularity["evaluation_method"] == PRIMARY_METHOD)
            & (metrics_by_granularity["overlap_threshold"] == primary_thr)]
        if not g.empty:
            print("\n  ラベル粒度別(主評価条件) acc / balanced / macro-F1 / kappa:")
            for _, r in g.iterrows():
                print(f"    {r['granularity']:<14}"
                      f"({int(r['n_classes'])}クラス): "
                      f"{r['accuracy']:.3f} / {r['balanced_accuracy']:.3f} / "
                      f"{r['macro_f1']:.3f} / {r['cohen_kappa']:+.3f}")

    # LOSO(汎化・過剰適合の確認)
    if loso_metrics is not None and not loso_metrics.empty:
        lo = loso_metrics[(loso_metrics["evaluation_scheme"] == PRIMARY_SCHEME)
                          & (loso_metrics["granularity"] == "full4")
                          & (loso_metrics["held_out_session"] == "MEAN±STD")]
        if not lo.empty:
            r = lo.iloc[0]
            print("\n  LOSO(leave-one-session-out, 4クラス, 主評価条件):")
            print(f"    held-out 平均 macro-F1 = {r['test_macro_f1']:.3f} / "
                  f"kappa = {r['test_cohen_kappa']:+.3f}")
            print(f"    train(残3) 平均 macro-F1 = {r['train_macro_f1']:.3f} / "
                  f"汎化ギャップ(train-test) = {r['gap_macro_f1']:+.3f}")
            folds = loso_metrics[
                (loso_metrics["evaluation_scheme"] == PRIMARY_SCHEME)
                & (loso_metrics["granularity"] == "full4")
                & (loso_metrics["held_out_session"] != "MEAN±STD")]
            spread = f"{folds['test_macro_f1'].min():.3f}..{folds['test_macro_f1'].max():.3f}"
            print(f"    held-out macro-F1 のセッション間ばらつき: [{spread}]")

    print("\n研究上の注意:")
    for n in notes:
        print("  - " + n)

    print("\n出力ファイル一覧:")
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            print(f"    {p.relative_to(out_dir)}")
    print("=" * 64)


if __name__ == "__main__":
    main()
