#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""create_ccm.py

l3_mapping.csv を入力として L1(状況/フェーズ)・L2(役割)・L3(行動)を統合し、
ルールベースで L4(内的状態候補)を付与した最終成果物 CCM.csv を出力する。

本実装は L3 が 3 クラスタ(C1, C2, C3)で確定した後の L4 推定実装である。
K を変更した場合は L3_NAME_MAP と CONTEXT_L3_TO_L4_RULES を再設計すること。

実行例:
    python create_ccm.py --input l3_mapping.csv --output_dir .
    python create_ccm.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


# ===========================================================================
# 設定部
# ===========================================================================

# 入出力の文字コード
INPUT_ENCODING = "utf-8-sig"
OUTPUT_ENCODING = "utf-8-sig"

# 再現性のためのソート順
SORT_COLUMNS = ["date", "session", "start", "end", "utterance_id", "listener"]

# --- L3: 3 クラスタ確定版 -------------------------------------------------
# K=3 前提。差し替えはこの辞書を変更するだけでよい。
L3_NAME_MAP = {
    "C1": "顔向き変動・表情身体反応型",
    "C2": "正面安定・低動作型",
    "C3": "顔向き変動・低表情型",
}
L3_UNASSIGNED = "L3未割当"
# resolve 後に許可される L3 ラベル(L3未割当 を除く)
L3_VALID_LABELS = set(L3_NAME_MAP.values())

# --- L4 ラベル ------------------------------------------------------------
L4_LABELS = [
    "関与・反応",
    "受容・安定聴取",
    "判断保留・思考中",
    "不同意・抵抗",
    "緊張・防衛",
    "抑制的聴取",
    "推定不可",
]
L4_LABEL_SET = set(L4_LABELS)

# --- L2 ------------------------------------------------------------------
L2_EXPECTED = {"発案", "支援", "反論"}
L2_UNKNOWN = "unknown"

# --- L1 フェーズ定義(phase 番号で固定)----------------------------------
# フェーズ順は必ず A -> C -> B -> D -> C -> A を正とする。
PHASE_INFO = {
    1: {"speaker": "A", "phase_name": "AのテーマXに対する賛成意見", "phase_type": "opinion"},
    2: {"speaker": "C", "phase_name": "CのテーマXに対する反対意見", "phase_type": "opinion"},
    3: {"speaker": "B", "phase_name": "BによるCへの反駁", "phase_type": "rebuttal"},
    4: {"speaker": "D", "phase_name": "DによるAへの反駁", "phase_type": "rebuttal"},
    5: {"speaker": "C", "phase_name": "Cの総括", "phase_type": "summary"},
    6: {"speaker": "A", "phase_name": "Aの総括", "phase_type": "summary"},
}
CANONICAL_SPEAKER_ORDER = [PHASE_INFO[p]["speaker"] for p in range(1, 7)]  # A C B D C A
N_PHASES = 6

# 反駁フェーズの直接対象者(phase 番号 -> listener)
REBUTTAL_TARGET = {3: "C", 4: "A"}

# --- 参加者の陣営(固定)-------------------------------------------------
SIDE_MAP = {
    "A": "pro",
    "B": "pro",
    "C": "con",
    "D": "con",
}

# --- 文脈カテゴリ一覧 -----------------------------------------------------
CONTEXT_CATEGORIES = {
    "unassigned",
    "direct_rebuttal_target",
    "team_rebuttal_affected",
    "next_speaker_preparation",
    "receiving_argument",
    "receiving_support",
    "summary_integration",
    "neutral_initiation",
    "fallback",
}

# ===========================================================================
# context_category x L3 -> L4 対応表
# ===========================================================================
# key: context_category
#   value: dict(L3ラベル or "any" -> dict(L4, secondary, confidence, rationale))
CONTEXT_L3_TO_L4_RULES = {
    "unassigned": {
        "any": {
            "L4": "推定不可",
            "secondary": "",
            "confidence": "low",
            "rationale": "L3クラスタが未割当のためL4を推定しない",
        },
    },
    "direct_rebuttal_target": {
        "顔向き変動・表情身体反応型": {
            "L4": "不同意・抵抗", "secondary": "緊張・防衛", "confidence": "high",
            "rationale": "自分の意見が直接反駁される場面で、顔向き・表情・身体動作を伴う反応が大きい",
        },
        "正面安定・低動作型": {
            "L4": "緊張・防衛", "secondary": "抑制的聴取", "confidence": "medium",
            "rationale": "自分の意見が直接反駁される場面で、外的反応を抑えて安定して聞いている",
        },
        "顔向き変動・低表情型": {
            "L4": "判断保留・思考中", "secondary": "緊張・防衛", "confidence": "medium",
            "rationale": "自分の意見が直接反駁される場面で、顔向きは変動するが表情反応は小さい",
        },
    },
    "team_rebuttal_affected": {
        "顔向き変動・表情身体反応型": {
            "L4": "不同意・抵抗", "secondary": "関与・反応", "confidence": "medium",
            "rationale": "自陣営の意見が反駁される場面で、非言語的反応が大きい",
        },
        "正面安定・低動作型": {
            "L4": "抑制的聴取", "secondary": "判断保留・思考中", "confidence": "medium",
            "rationale": "自陣営への反駁を外的反応を抑えて聞いている",
        },
        "顔向き変動・低表情型": {
            "L4": "判断保留・思考中", "secondary": "不同意・抵抗", "confidence": "medium",
            "rationale": "自陣営への反駁に対し、顔向きは変動するが表情反応は小さい",
        },
    },
    "next_speaker_preparation": {
        "顔向き変動・表情身体反応型": {
            "L4": "関与・反応", "secondary": "判断保留・思考中", "confidence": "medium",
            "rationale": "次発話を控えた場面で、発話内容に対して非言語的反応が強く出ている",
        },
        "正面安定・低動作型": {
            "L4": "抑制的聴取", "secondary": "判断保留・思考中", "confidence": "medium",
            "rationale": "次に発話する役割があり、反応を抑えて聞いている可能性がある",
        },
        "顔向き変動・低表情型": {
            "L4": "判断保留・思考中", "secondary": "抑制的聴取", "confidence": "high",
            "rationale": "次に発話する役割があり、対立内容を聞きながら判断・準備している可能性が高い",
        },
    },
    "receiving_argument": {
        "顔向き変動・表情身体反応型": {
            "L4": "不同意・抵抗", "secondary": "関与・反応", "confidence": "medium",
            "rationale": "自分に対して反論機能を持つ発話に対し、表情・身体反応が大きい",
        },
        "正面安定・低動作型": {
            "L4": "抑制的聴取", "secondary": "判断保留・思考中", "confidence": "medium",
            "rationale": "反論機能を持つ発話を外的反応を抑えて聞いている",
        },
        "顔向き変動・低表情型": {
            "L4": "判断保留・思考中", "secondary": "不同意・抵抗", "confidence": "medium",
            "rationale": "反論機能を持つ発話に対し、顔向きは変動するが表情反応は小さい",
        },
    },
    "receiving_support": {
        "顔向き変動・表情身体反応型": {
            "L4": "関与・反応", "secondary": "受容・安定聴取", "confidence": "medium",
            "rationale": "自分または自陣営を支援する発話に対して非言語的反応が大きい",
        },
        "正面安定・低動作型": {
            "L4": "受容・安定聴取", "secondary": "抑制的聴取", "confidence": "high",
            "rationale": "支援的発話を正面安定・低動作で聞いている",
        },
        "顔向き変動・低表情型": {
            "L4": "判断保留・思考中", "secondary": "受容・安定聴取", "confidence": "medium",
            "rationale": "支援的発話に対して顔向きは変動するが表情反応は小さく、判断・処理中の可能性がある",
        },
    },
    "summary_integration": {
        "顔向き変動・表情身体反応型": {
            "L4": "関与・反応", "secondary": "判断保留・思考中", "confidence": "medium",
            "rationale": "総括場面で発話内容に対する非言語的反応が大きい",
        },
        "正面安定・低動作型": {
            "L4": "受容・安定聴取", "secondary": "抑制的聴取", "confidence": "medium",
            "rationale": "総括場面で安定して聞いている",
        },
        "顔向き変動・低表情型": {
            "L4": "判断保留・思考中", "secondary": "抑制的聴取", "confidence": "medium",
            "rationale": "総括場面で顔向きは変動するが表情反応は小さく、内容を統合・判断している可能性がある",
        },
    },
    "neutral_initiation": {
        "顔向き変動・表情身体反応型": {
            "L4": "関与・反応", "secondary": "判断保留・思考中", "confidence": "medium",
            "rationale": "新しい発話内容に対して非言語的反応が大きい",
        },
        "正面安定・低動作型": {
            "L4": "受容・安定聴取", "secondary": "抑制的聴取", "confidence": "medium",
            "rationale": "新しい発話内容を正面安定・低動作で聞いている",
        },
        "顔向き変動・低表情型": {
            "L4": "判断保留・思考中", "secondary": "抑制的聴取", "confidence": "medium",
            "rationale": "新しい発話内容に対して顔向きは変動するが表情反応は小さい",
        },
    },
    "fallback": {
        "any": {
            "L4": "判断保留・思考中", "secondary": "抑制的聴取", "confidence": "low",
            "rationale": "明確な文脈条件に該当しないため、保守的に判断保留として扱う",
        },
    },
}

# 最低限必要な入力列
REQUIRED_COLUMNS = [
    "date", "session", "utterance_id", "start", "end",
    "speaker", "listener", "text", "L2_to_listener",
]
# L3_cluster または L3_label のどちらかが必要

# CCM.csv の列順(固定)
CCM_COLUMNS = ["start", "end", "phase", "speaker", "listener", "L2", "L3", "L4", "text"]

# CCM_with_details.csv の列順
CCM_DETAIL_COLUMNS = [
    "date", "session", "utterance_id", "start", "end",
    "phase", "phase_name", "phase_type",
    "speaker", "listener", "speaker_side", "listener_side", "side_relation",
    "is_next_speaker", "is_previous_speaker",
    "is_rebuttal_target", "is_team_rebuttal_affected",
    "context_category",
    "L2", "L3", "L3_cluster", "L3_cluster_prob",
    "L4", "L4_secondary", "L4_confidence", "L4_rule_id", "L4_rationale",
    "text",
]


# ===========================================================================
# 警告ユーティリティ
# ===========================================================================

_WARNINGS: list[str] = []


def warn(msg: str) -> None:
    """警告を記録し、標準エラーに分かりやすく表示する。"""
    _WARNINGS.append(msg)
    print(f"[警告] {msg}", file=sys.stderr)


# ===========================================================================
# 1. 入力読み込みと検証
# ===========================================================================

def load_l3_mapping(path: Path) -> pd.DataFrame:
    """l3_mapping.csv を読み込み、列の存在を検証する。"""
    if not path.exists():
        raise FileNotFoundError(f"入力ファイルが見つかりません: {path}")

    df = pd.read_csv(path, encoding=INPUT_ENCODING)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            "入力ファイルに必要な列がありません: "
            + ", ".join(missing)
            + f"\n(実際の列: {list(df.columns)})"
        )

    if ("L3_cluster" not in df.columns) and ("L3_label" not in df.columns):
        raise ValueError(
            "入力ファイルに 'L3_cluster' または 'L3_label' のどちらかが必要です。"
        )

    # 任意列が無い場合は補う
    for col in ["L3_cluster", "L3_label", "L3_cluster_prob",
                "excluded_from_clustering", "exclusion_reason"]:
        if col not in df.columns:
            df[col] = pd.NA

    return df


def normalize_speaker(x) -> str:
    """speaker / listener を正規化する(前後空白除去・大文字化)。"""
    if pd.isna(x):
        return ""
    return str(x).strip().upper()


# ===========================================================================
# 2. フェーズ付与
# ===========================================================================

def assign_phases(df: pd.DataFrame) -> pd.DataFrame:
    """発話単位で speaker ブロックを作り、phase 1〜6 を付与して元データに結合する。

    返り値は phase, phase_name, phase_type 列が追加された df。
    検証用情報は df.attrs['phase_check'] に DataFrame として格納する。
    """
    work = df.copy()
    work["speaker"] = work["speaker"].map(normalize_speaker)
    work["listener"] = work["listener"].map(normalize_speaker)

    # 発話単位データ(date, session, utterance_id 単位)
    utt = (
        work.sort_values(["date", "session", "start", "end", "utterance_id"])
        .drop_duplicates(subset=["date", "session", "utterance_id"], keep="first")
        [["date", "session", "utterance_id", "speaker", "start", "end"]]
        .reset_index(drop=True)
    )

    phase_records = []   # (date, session, utterance_id, phase)
    check_records = []   # 検証用

    for (date, session), g in utt.groupby(["date", "session"], sort=False):
        g = g.sort_values(["start", "end", "utterance_id"])
        block_speakers = []
        prev_speaker = None
        cur_phase = 0
        for _, r in g.iterrows():
            sp = r["speaker"]
            if sp != prev_speaker:
                cur_phase += 1
                block_speakers.append(sp)
                prev_speaker = sp
            phase_records.append((date, session, r["utterance_id"], cur_phase))

        n_blocks = len(block_speakers)
        order_ok = block_speakers == CANONICAL_SPEAKER_ORDER
        block_warnings = []
        if n_blocks != N_PHASES:
            msg = (f"{date}/{session}: speakerブロック数が {n_blocks} です"
                   f"(期待: {N_PHASES})。")
            warn(msg)
            block_warnings.append(f"block_count={n_blocks}")
        if not order_ok:
            msg = (f"{date}/{session}: speakerブロック順 {block_speakers} が "
                   f"正の順序 {CANONICAL_SPEAKER_ORDER} と一致しません。")
            warn(msg)
            block_warnings.append("order_mismatch")

        check_records.append({
            "date": date,
            "session": session,
            "n_blocks": n_blocks,
            "block_order": "->".join(block_speakers),
            "expected_order": "->".join(CANONICAL_SPEAKER_ORDER),
            "order_ok": order_ok,
            "warning": "; ".join(block_warnings) if block_warnings else "",
        })

    phase_df = pd.DataFrame(
        phase_records, columns=["date", "session", "utterance_id", "phase"]
    )

    # 元データに結合
    out = work.merge(phase_df, on=["date", "session", "utterance_id"], how="left")

    # phase 番号から phase_name / phase_type を付与
    out["phase_name"] = out["phase"].map(
        lambda p: PHASE_INFO.get(int(p), {}).get("phase_name", "") if pd.notna(p) else ""
    )
    out["phase_type"] = out["phase"].map(
        lambda p: PHASE_INFO.get(int(p), {}).get("phase_type", "") if pd.notna(p) else ""
    )

    out.attrs["phase_check"] = pd.DataFrame(check_records)
    return out


# ===========================================================================
# 3. 陣営・派生文脈変数
# ===========================================================================

def add_role_context(df: pd.DataFrame) -> pd.DataFrame:
    """陣営および派生文脈変数を付与する。"""
    out = df.copy()

    out["speaker_side"] = out["speaker"].map(lambda s: SIDE_MAP.get(s, "unknown"))
    out["listener_side"] = out["listener"].map(lambda s: SIDE_MAP.get(s, "unknown"))
    out["side_relation"] = out.apply(
        lambda r: "same" if r["speaker_side"] == r["listener_side"] else "opposite",
        axis=1,
    )

    # 各 (date, session) ごとの phase -> 実際の発話者 を構築
    next_speaker_map = {}
    prev_speaker_map = {}
    for (date, session), g in out.groupby(["date", "session"], sort=False):
        phase_speaker = (
            g.dropna(subset=["phase"])
            .groupby("phase")["speaker"].first()
            .to_dict()
        )
        for phase, sp in phase_speaker.items():
            next_speaker_map[(date, session, phase)] = phase_speaker.get(phase + 1)
            prev_speaker_map[(date, session, phase)] = phase_speaker.get(phase - 1)

    def _is_next(r):
        if pd.isna(r["phase"]):
            return False
        ns = next_speaker_map.get((r["date"], r["session"], r["phase"]))
        return bool(ns is not None and r["listener"] == ns)

    def _is_prev(r):
        if pd.isna(r["phase"]):
            return False
        ps = prev_speaker_map.get((r["date"], r["session"], r["phase"]))
        return bool(ps is not None and r["listener"] == ps)

    out["is_next_speaker"] = out.apply(_is_next, axis=1)
    out["is_previous_speaker"] = out.apply(_is_prev, axis=1)

    def _is_rebuttal_target(r):
        if pd.isna(r["phase"]):
            return False
        p = int(r["phase"])
        return bool(p in REBUTTAL_TARGET and r["listener"] == REBUTTAL_TARGET[p])

    def _is_team_affected(r):
        if pd.isna(r["phase"]):
            return False
        p = int(r["phase"])
        if p not in REBUTTAL_TARGET:
            return False
        target = REBUTTAL_TARGET[p]
        if r["listener"] == target:
            return False
        # 直接対象と同陣営で、本人ではない聞き手
        return bool(SIDE_MAP.get(r["listener"]) == SIDE_MAP.get(target))

    out["is_rebuttal_target"] = out.apply(_is_rebuttal_target, axis=1)
    out["is_team_rebuttal_affected"] = out.apply(_is_team_affected, axis=1)

    return out


# ===========================================================================
# 4. L2 正規化
# ===========================================================================

def normalize_l2(df: pd.DataFrame) -> pd.DataFrame:
    """L2_to_listener を L2 列にする。欠損は unknown とする。

    想定外ラベルはそのまま保持する(L4推定では発案に近い中立文脈として扱う)。
    """
    out = df.copy()

    def _norm(x):
        if pd.isna(x) or str(x).strip() == "":
            return L2_UNKNOWN
        return str(x).strip()

    out["L2"] = out["L2_to_listener"].map(_norm)

    unexpected = sorted(
        set(out.loc[~out["L2"].isin(L2_EXPECTED | {L2_UNKNOWN}), "L2"])
    )
    if unexpected:
        warn(f"想定外のL2ラベルを検出しました(中立扱い): {unexpected}")

    return out


# ===========================================================================
# 5. L3 ラベル解決
# ===========================================================================

def _is_unnamed_label(label) -> bool:
    """L3_label が未命名 / 未命名_Cx 形式 / 欠損かどうか。"""
    if pd.isna(label):
        return True
    s = str(label).strip()
    if s == "":
        return True
    if s.startswith("未命名"):
        return True
    return False


def resolve_l3_label(df: pd.DataFrame) -> pd.DataFrame:
    """出力用 L3 ラベルを決定する。

    - L3_label を優先。未命名 / 未命名_Cx / 欠損なら L3_cluster から L3_NAME_MAP で解決。
    - クラスタ欠損 / 想定外 / excluded_from_clustering=True なら L3 = "L3未割当"。
    """
    out = df.copy()

    def _excluded(v) -> bool:
        if pd.isna(v):
            return False
        if isinstance(v, str):
            return v.strip().lower() in ("true", "1", "yes")
        return bool(v)

    resolved = []
    n_unassigned = 0
    n_unexpected = 0

    for _, r in out.iterrows():
        cluster = r.get("L3_cluster")
        cluster = None if pd.isna(cluster) else str(cluster).strip()
        excluded = _excluded(r.get("excluded_from_clustering"))

        if excluded:
            resolved.append(L3_UNASSIGNED)
            n_unassigned += 1
            continue

        if cluster is None or cluster == "":
            resolved.append(L3_UNASSIGNED)
            n_unassigned += 1
            continue

        if cluster not in L3_NAME_MAP:
            # 想定外クラスタ
            n_unexpected += 1
            n_unassigned += 1
            resolved.append(L3_UNASSIGNED)
            continue

        label = r.get("L3_label")
        if _is_unnamed_label(label):
            resolved.append(L3_NAME_MAP[cluster])
        else:
            resolved.append(str(label).strip())

    out["L3"] = resolved

    if n_unexpected:
        warn(f"想定外のL3クラスタを {n_unexpected} 件検出しました(L3未割当として扱う)。")

    out.attrs["n_l3_unassigned"] = int((out["L3"] == L3_UNASSIGNED).sum())
    out.attrs["n_l3_unexpected"] = n_unexpected
    return out


# ===========================================================================
# 6. 文脈カテゴリ決定(第1段階)
# ===========================================================================

def assign_context_category(row: pd.Series) -> str:
    """L1/L2/派生変数から context_category を決定する。優先順位は上から。"""
    l3 = row.get("L3")
    l2 = row.get("L2")
    phase_type = row.get("phase_type")
    side_relation = row.get("side_relation")

    # Context 0: unassigned
    if l3 == L3_UNASSIGNED:
        return "unassigned"

    # Context 1: direct_rebuttal_target
    if bool(row.get("is_rebuttal_target")) and l2 == "反論":
        return "direct_rebuttal_target"

    # Context 2: team_rebuttal_affected
    if bool(row.get("is_team_rebuttal_affected")) and (
        l2 == "反論" or phase_type == "rebuttal"
    ):
        return "team_rebuttal_affected"

    # Context 3: next_speaker_preparation
    if (
        bool(row.get("is_next_speaker"))
        and phase_type in ("opinion", "rebuttal")
        and (l2 == "反論" or side_relation == "opposite")
    ):
        return "next_speaker_preparation"

    # Context 4: receiving_argument
    if l2 == "反論":
        return "receiving_argument"

    # Context 5: receiving_support
    if l2 == "支援":
        return "receiving_support"

    # Context 6: summary_integration
    if phase_type == "summary":
        return "summary_integration"

    # Context 7: neutral_initiation(発案 / unknown / 想定外ラベル)
    if l2 == "発案" or l2 not in L2_EXPECTED:
        return "neutral_initiation"

    # Context 8: fallback
    return "fallback"


# ===========================================================================
# 7. L4 推定(第2段階)
# ===========================================================================

def _make_rule_id(context_category: str, l3_key: str) -> str:
    return f"{context_category}|{l3_key}"


def infer_l4_from_context_and_l3(row: pd.Series) -> dict:
    """context_category と L3 から L4 候補を決定する。"""
    context = row.get("context_category")
    l3 = row.get("L3")

    rules = CONTEXT_L3_TO_L4_RULES.get(context)
    if rules is None:
        # 未定義カテゴリ(通常発生しない)。保守的に fallback。
        rules = CONTEXT_L3_TO_L4_RULES["fallback"]
        context = "fallback"

    if "any" in rules:
        rule = rules["any"]
        l3_key = "any"
    elif l3 in rules:
        rule = rules[l3]
        l3_key = l3
    else:
        # L3 が対応表に無い(想定外)。保守的に fallback。
        rule = CONTEXT_L3_TO_L4_RULES["fallback"]["any"]
        context = "fallback"
        l3_key = "any"

    return {
        "L4": rule["L4"],
        "L4_secondary": rule["secondary"],
        "L4_confidence": rule["confidence"],
        "L4_rationale": rule["rationale"],
        "L4_rule_id": _make_rule_id(context, l3_key),
    }


def apply_l4_rules(df: pd.DataFrame) -> pd.DataFrame:
    """context_category と L4 関連列を付与する。"""
    out = df.copy()
    out["context_category"] = out.apply(assign_context_category, axis=1)

    l4_results = out.apply(infer_l4_from_context_and_l3, axis=1)
    l4_df = pd.DataFrame(list(l4_results), index=out.index)
    for col in ["L4", "L4_secondary", "L4_confidence", "L4_rationale", "L4_rule_id"]:
        out[col] = l4_df[col]

    return out


# ===========================================================================
# 8. 出力生成
# ===========================================================================

def _rulebook_dataframe() -> pd.DataFrame:
    """CONTEXT_L3_TO_L4_RULES を CSV 風のルールテーブルにする。"""
    rows = []
    for context, rules in CONTEXT_L3_TO_L4_RULES.items():
        for l3_key, rule in rules.items():
            rows.append({
                "rule_id": _make_rule_id(context, l3_key),
                "context_category": context,
                "L3": l3_key,
                "L4": rule["L4"],
                "L4_secondary": rule["secondary"],
                "L4_confidence": rule["confidence"],
                "L4_rationale": rule["rationale"],
            })
    return pd.DataFrame(rows)


def _distribution(df: pd.DataFrame, by: str | None) -> pd.DataFrame:
    """L4 分布を集計する。"""
    if by is None:
        out = (
            df["L4"].value_counts()
            .rename_axis("L4").reset_index(name="count")
            .sort_values(["count", "L4"], ascending=[False, True])
        )
        return out
    out = (
        df.groupby([by, "L4"]).size().reset_index(name="count")
        .sort_values([by, "L4"])
    )
    return out


def _session_prefix(date, session) -> str:
    """セッション別ファイル名の接頭辞(例: 20220117_session1)。"""
    return f"{date}_{session}"


def create_ccm_outputs(df: pd.DataFrame, output_dir: Path) -> None:
    """成果物 CSV を出力する。

    - 行データ(CCM.csv, CCM_with_details.csv)はセッションごとに
      output_dir/outputs/ へ出力する(例: 20220117_session1_CCM.csv)。
    - 集計系(phase_check, rulebook, L4分布)は全体で1つだけ output_dir に出力する。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    sessions_dir = output_dir / "outputs"
    sessions_dir.mkdir(parents=True, exist_ok=True)

    sorted_df = df.sort_values(SORT_COLUMNS).reset_index(drop=True)

    def _save(frame: pd.DataFrame, path: Path) -> None:
        frame.to_csv(path, index=False, encoding=OUTPUT_ENCODING)

    # --- セッションごとの行データ ---
    session_files: list[str] = []
    for (date, session), g in sorted_df.groupby(["date", "session"], sort=True):
        prefix = _session_prefix(date, session)

        ccm = g[CCM_COLUMNS].copy()
        ccm_name = f"{prefix}_CCM.csv"
        _save(ccm, sessions_dir / ccm_name)
        session_files.append(ccm_name)

        detail = g.reindex(columns=CCM_DETAIL_COLUMNS).copy()
        detail_name = f"{prefix}_CCM_with_details.csv"
        _save(detail, sessions_dir / detail_name)
        session_files.append(detail_name)

    df.attrs["session_files"] = session_files

    # --- 全体の集計系 ---
    phase_check = df.attrs.get("phase_check", pd.DataFrame())
    _save(phase_check, output_dir / "CCM_phase_check.csv")

    _save(_rulebook_dataframe(), output_dir / "CCM_rulebook.csv")

    _save(_distribution(sorted_df, None), output_dir / "CCM_l4_distribution_overall.csv")
    _save(_distribution(sorted_df, "phase"), output_dir / "CCM_l4_distribution_by_phase.csv")
    _save(_distribution(sorted_df, "L2"), output_dir / "CCM_l4_distribution_by_L2.csv")
    _save(_distribution(sorted_df, "L3"), output_dir / "CCM_l4_distribution_by_L3.csv")


# ===========================================================================
# 9. 品質確認
# ===========================================================================

def run_quality_checks(df: pd.DataFrame) -> None:
    """仕様の品質確認項目をチェックし、問題があれば警告を出す。"""
    ccm = df[CCM_COLUMNS]

    # 列順
    if list(ccm.columns) != CCM_COLUMNS:
        warn(f"CCM.csv の列順が指定と異なります: {list(ccm.columns)}")

    # phase が 1〜6 以外
    bad_phase = df.loc[~df["phase"].isin(range(1, N_PHASES + 1)), "phase"]
    if len(bad_phase) > 0:
        warn(f"phase が 1〜6 以外の行が {len(bad_phase)} 件あります: "
             f"{sorted(bad_phase.dropna().unique())}")

    # L4 が許可ラベル以外
    bad_l4 = df.loc[~df["L4"].isin(L4_LABEL_SET), "L4"]
    if len(bad_l4) > 0:
        warn(f"許可されていないL4ラベルが {len(bad_l4)} 件あります: "
             f"{sorted(bad_l4.unique())}")

    # speaker == listener
    n_same = int((df["speaker"] == df["listener"]).sum())
    if n_same > 0:
        warn(f"speaker == listener の行が {n_same} 件あります。")

    # start < end
    n_bad_time = int((~(df["start"] < df["end"])).sum())
    if n_bad_time > 0:
        warn(f"start < end が成り立たない行が {n_bad_time} 件あります。")

    # context_category が定義済み以外
    bad_ctx = df.loc[~df["context_category"].isin(CONTEXT_CATEGORIES), "context_category"]
    if len(bad_ctx) > 0:
        warn(f"未定義の context_category が {len(bad_ctx)} 件あります: "
             f"{sorted(bad_ctx.unique())}")

    # L3 が L3未割当 以外で 3 ラベル以外
    allowed_l3 = L3_VALID_LABELS | {L3_UNASSIGNED}
    bad_l3 = df.loc[~df["L3"].isin(allowed_l3), "L3"]
    if len(bad_l3) > 0:
        warn(f"想定外のL3ラベルが {len(bad_l3)} 件あります: {sorted(bad_l3.unique())}")


def print_summary(input_rows: int, df: pd.DataFrame, output_dir: Path) -> None:
    """品質確認サマリと出力ファイル一覧を表示する。"""
    phase_check = df.attrs.get("phase_check", pd.DataFrame())
    n_phase_warn = (
        int((phase_check["warning"] != "").sum()) if "warning" in phase_check else 0
    )
    n_unassigned = df.attrs.get("n_l3_unassigned", int((df["L3"] == L3_UNASSIGNED).sum()))
    n_unexpected = df.attrs.get("n_l3_unexpected", 0)

    aggregate_files = [
        "CCM_phase_check.csv",
        "CCM_rulebook.csv",
        "CCM_l4_distribution_overall.csv",
        "CCM_l4_distribution_by_phase.csv",
        "CCM_l4_distribution_by_L2.csv",
        "CCM_l4_distribution_by_L3.csv",
    ]
    session_files = df.attrs.get("session_files", [])

    print("\n" + "=" * 60)
    print("  CCM 生成サマリ")
    print("=" * 60)
    print(f"入力行数            : {input_rows}")
    print(f"出力行数            : {len(df)}")
    print(f"セッション数        : {df.groupby(['date', 'session']).ngroups}")
    print(f"フェーズ付与警告数  : {n_phase_warn}")
    print(f"L3未割当件数        : {n_unassigned}")
    print(f"想定外L3件数        : {n_unexpected}")
    print("L4ラベル別件数      :")
    l4_counts = df["L4"].value_counts()
    for label in L4_LABELS:
        if label in l4_counts.index:
            print(f"    {label:<12}: {int(l4_counts[label])}")
    # 一覧に無いラベルがあれば表示
    for label, cnt in l4_counts.items():
        if label not in L4_LABEL_SET:
            print(f"    {label:<12}: {int(cnt)} (想定外)")

    def _line_count(path: Path):
        try:
            return sum(1 for _ in path.open(encoding=OUTPUT_ENCODING)) - 1
        except Exception:
            return "?"

    print(f"出力ファイル一覧    : (出力先 {output_dir})")
    print(f"  [セッション別] {output_dir / 'outputs'} に {len(session_files)} 件")
    for name in session_files:
        path = output_dir / "outputs" / name
        if path.exists():
            print(f"    outputs/{name:<42} ({_line_count(path)} 行)")
        else:
            print(f"    outputs/{name:<42} (未生成)")
    print("  [全体集計]")
    for name in aggregate_files:
        path = output_dir / name
        if path.exists():
            print(f"    {name:<50} ({_line_count(path)} 行)")
        else:
            print(f"    {name:<50} (未生成)")

    if _WARNINGS:
        print(f"\n警告 {len(_WARNINGS)} 件が発生しました(詳細は上記参照)。")
    else:
        print("\n警告はありませんでした。")
    print("=" * 60)


# ===========================================================================
# main
# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="l3_mapping.csv から CCM.csv を生成する(L4 ルールベース推定)。"
    )
    parser.add_argument(
        "--input", type=Path, default=Path("l3_mapping.csv"),
        help="入力 l3_mapping.csv のパス(既定: ./l3_mapping.csv)",
    )
    parser.add_argument(
        "--output_dir", type=Path, default=Path("."),
        help="出力ディレクトリ(既定: カレントディレクトリ)",
    )
    args = parser.parse_args()

    print(f"入力ファイル  : {args.input}")
    print(f"出力ディレクトリ: {args.output_dir}")

    df_raw = load_l3_mapping(args.input)
    input_rows = len(df_raw)

    df = assign_phases(df_raw)
    df = add_role_context(df)
    df = normalize_l2(df)
    df = resolve_l3_label(df)
    df = apply_l4_rules(df)

    run_quality_checks(df)
    create_ccm_outputs(df, args.output_dir)
    print_summary(input_rows, df, args.output_dir)


if __name__ == "__main__":
    main()
