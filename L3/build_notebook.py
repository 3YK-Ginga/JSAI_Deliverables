# -*- coding: utf-8 -*-
"""Generator for L3_implementation.ipynb (research-grade L3 behavior analysis notebook)."""
import json
from pathlib import Path

CELLS = []  # list of ("md"|"code", content)


def md(text):
    CELLS.append(("md", text))


def code(text):
    CELLS.append(("code", text))


# ===================================================================
# 1. Overview
# ===================================================================
md(r'''# L3：行動レイヤー 非言語行動クラスタリング Notebook

ディベート型協働学習における参加者の**非言語行動（L3：行動レイヤー）**を映像から抽出し、
教師なしクラスタリング（GMM）で行動パターン候補を作成し、各発話区間 × 各聞き手へマッピングする実装です。

このNotebookは上から順に実行すれば、
**入力探索 → 検証 → フレーム特徴抽出 → 発話区間集約 → 品質管理 → 個人内標準化 → モデル選択 → クラスタ安定性 → 最終GMM → 命名支援 → マッピング → L2×L3集計 → 出力保存** まで完了します。

---
## 研究上の重要な注意（必読）

- 本実装の **L3 は内的状態ではなく、観測可能な非言語行動** である。
- L3クラスタは「不安」「関心」「納得」などの**心理状態を直接表すものではない**。
- クラスタ名は特徴量の傾向に基づき「顔向き低下・静止型」「うなずき反応型」などの**行動名**として**人間が命名**する（Notebookは自動命名しない）。
- **L2 はクラスタリングには使わず**、クラスタリング後のL4解釈・集計に使う。
- 参加者やテーマが違っても比較できるよう、**全セッション共通のクラスタ辞書**を作る（セッションごとに作り直さない）。
- クラスタリング結果は必ず**代表例動画を目視確認**して命名する。
- 所属確率が低いサンプルは既存クラスタで説明しにくい可能性があるため、**確認対象**とする。
- 各発話区間では**発話者以外の3人を「聞き手」**として分析し、発話者の行動はL3に含めない。
- 音声特徴は使わない（映像特徴のみ）。

### 二層特徴量設計（SPEC追補）
- 各発話区間について、**全区間特徴**（区間全体の要約）と**ピーク窓特徴**（最も反応が強い3秒窓の要約）の二層構造で特徴量を抽出している。
- ピーク窓は**反応強度スコア（頭部動作＋身体動作）が最大の窓**として自動選定される。
- **コントラスト特徴**（`ctr_`）は「普段の行動からの逸脱度」を表し、短い反応が長い発話区間に埋もれることを防ぐ。
- ピーク窓の3秒は、うなずき1サイクル（0.5〜1.5秒）を2回程度含む長さとして設定している。
- 発話区間が3秒未満の場合、ピーク窓＝全区間となり、コントラスト特徴は0になる。

### ネガティブ系非言語特徴（SPEC追補）
- `frown_ratio` は感情推定ではなく**眉-まぶた間距離の幾何学的指標**である。「怒り」「困惑」ではなく「眉下降傾向」として扱う。
- `lip_press_ratio` は感情推定ではなく**唇間距離の幾何学的指標**である。「緊張」「不満」ではなく「口閉鎖傾向」として扱う。
- `lean_back_ratio` は心理状態ではなく**鼻-肩中点位置の幾何学的指標**である。「拒否」「距離を取る」ではなく「後傾傾向」として扱う。
- これらの閾値（`FROWN_THRESHOLD`/`LIP_PRESS_THRESHOLD`/`LEAN_BACK_THRESHOLD`）は**暫定**であり、6b章の分布ヒストグラムを確認して調整すること。
- 使用したFaceMeshランドマーク番号は MediaPipe 公式の領域セットに属することを**検証済み**（107/336=眉内側, 159/386=上まぶた, 6=鼻根, 152=オトガイ, 13/14=上下唇内側）。
- これらの追加でフレーム特徴parquetのスキーマが変わるため、初回は `FORCE_REEXTRACT=True`（または自動再抽出）で全動画を再抽出する。

## GPU方針
本研究はGPU搭載環境でのみ実行を許可する。CUDAが使えない場合、CPUフォールバックは行わず初期セルで即座に停止する。
''')

# ===================================================================
# 2. Environment and GPU validation
# ===================================================================
md(r'''## 2. Environment and GPU validation

依存ライブラリのバージョン確認と GPU/CUDA 検証を行う。
`torch.cuda.is_available()` が False の場合は `RuntimeError` で停止する（CPUフォールバックしない）。
''')

code(r'''# --- (Optional) dependency install -------------------------------------------
# On Windows the CUDA build of torch is environment-specific, so we assume a
# CUDA-enabled torch is ALREADY installed and prioritize VERIFICATION over install.
# Uncomment & edit to install the rest if needed, then restart the kernel.
#
# %pip install opencv-python mediapipe scipy scikit-learn pandas numpy matplotlib seaborn tqdm joblib pyarrow psutil
# # CUDA torch example (choose the build matching your CUDA toolkit):
# %pip install torch --index-url https://download.pytorch.org/whl/cu126
print("If the imports/GPU cells below fail, run (and edit) the %pip line above.")''')

code(r'''import sys, platform, importlib, json

REQUIRED = ["torch", "cv2", "mediapipe", "scipy", "sklearn", "pandas", "numpy",
            "matplotlib", "seaborn", "tqdm", "joblib", "pyarrow", "psutil"]
OPTIONAL = ["cupy", "hdbscan"]

def _ver(mod):
    try:
        m = importlib.import_module(mod)
        return getattr(m, "__version__", "unknown")
    except Exception as e:
        return f"NOT INSTALLED ({e.__class__.__name__})"

print("Python  :", sys.version.replace("\n", " "))
print("Platform:", platform.platform())
print("Required libraries:")
version_info = {}
for mod in REQUIRED:
    v = _ver(mod); version_info[mod] = v; print(f"  {mod:12s}: {v}")
print("Optional libraries:")
for mod in OPTIONAL:
    v = _ver(mod); version_info[mod] = v; print(f"  {mod:12s}: {v}")''')

code(r'''import subprocess
import torch

print("=" * 70)
print("GPU / CUDA VALIDATION")
print("=" * 70)
print("torch version :", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

# Hard stop: GPU is mandatory for this experiment. No CPU fallback.
if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is required for this experiment. Aborting.")

DEVICE = torch.device("cuda:0")
_props = torch.cuda.get_device_properties(0)
print("torch CUDA ver:", torch.version.cuda)
print("GPU count     :", torch.cuda.device_count())
print("GPU name      :", torch.cuda.get_device_name(0))
print("GPU memory    : %.1f GB" % (_props.total_memory / 1e9))

# nvidia-smi
try:
    smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30)
    print("\n--- nvidia-smi ---")
    print(smi.stdout)
except Exception as e:
    print("nvidia-smi failed:", e)

# OpenCV CUDA support
import cv2
print("OpenCV version:", cv2.__version__)
try:
    n_cuda = cv2.cuda.getCudaEnabledDeviceCount()
    print("OpenCV CUDA-enabled devices:", n_cuda)
except Exception as e:
    print("OpenCV CUDA not available (standard pip build is CPU-only):", e.__class__.__name__)

# CuPy (optional)
try:
    import cupy as cp
    print("CuPy version:", cp.__version__, "| GPU devices:", cp.cuda.runtime.getDeviceCount())
except Exception as e:
    print("CuPy not available (optional):", e.__class__.__name__)

# NOTE: MediaPipe legacy Solutions on Windows typically run face/pose on CPU;
# GPU usage is environment dependent. This experiment is still only PERMITTED on
# a GPU-equipped machine (enforced by the torch.cuda check above).
gpu_info = {
    "torch_version": torch.__version__,
    "torch_cuda_version": torch.version.cuda,
    "gpu_name": torch.cuda.get_device_name(0),
    "gpu_count": torch.cuda.device_count(),
}''')

# ===================================================================
# 3. Configuration
# ===================================================================
md(r'''## 3. Configuration

すべての設定値を1箇所に集約する。再現性のため乱数シードを固定する。
中間成果物が存在する場合は再計算しない（`FORCE_*` フラグで強制再実行可能）。
''')

code(r'''from pathlib import Path
import numpy as np, random

# ----------------------------- MAIN SWITCHES -----------------------------
DEBUG = False                  # default: process ALL data (set True for a quick smoke test)

FORCE_REEXTRACT     = False    # re-extract frame features even if parquet cache exists
FORCE_REAGGREGATE   = False    # re-aggregate segment features even if l3_feature_table.csv exists
FORCE_RESTANDARDIZE = False    # re-standardize even if l3_feature_table_with_z.csv exists
FORCE_REFIT_GMM     = False    # re-fit GMM even if gmm_l3_model.joblib exists

# ----------------------------- DEBUG LIMITS ------------------------------
DEBUG_MAX_SESSIONS = 1
DEBUG_MAX_UTTERANCES_PER_SESSION = 10
DEBUG_VIDEO_MAX_SECONDS = 60

# ----------------------------- PATHS -------------------------------------
PROJECT_ROOT = Path.cwd()
DATA_ROOT    = PROJECT_ROOT / "data"
OUTPUT_ROOT  = PROJECT_ROOT / ("outputs_l3_debug" if DEBUG else "outputs_l3")

DIR_CACHE  = OUTPUT_ROOT / "cache_frame_features"
DIR_FIG    = OUTPUT_ROOT / "figures"
DIR_MODEL  = OUTPUT_ROOT / "models"
DIR_TABLE  = OUTPUT_ROOT / "tables"
DIR_LOG    = OUTPUT_ROOT / "logs"
DIR_CONFIG = OUTPUT_ROOT / "configs"
for d in [DIR_CACHE, DIR_FIG, DIR_MODEL, DIR_TABLE, DIR_LOG, DIR_CONFIG]:
    d.mkdir(parents=True, exist_ok=True)

# ----------------------------- RANDOM SEED -------------------------------
RANDOM_STATE = 42
random.seed(RANDOM_STATE); np.random.seed(RANDOM_STATE)

# ----------------------------- VIDEO / EXTRACTION ------------------------
SAMPLE_FPS = 5                 # frames per second sampled from each video

# ----------------------------- HEAD ORIENTATION --------------------------
YAW_SIDE_THRESHOLD   = 15.0    # deg ; |rel_yaw| above -> looking to the side
PITCH_DOWN_THRESHOLD = 12.0    # deg ; rel_pitch beyond -> looking down
DOWN_SIGN = 1                  # flip to -1 if the pitch sign is inverted in your setup

# ----------------------------- NOD / SHAKE PEAKS -------------------------
PEAK_MIN_DISTANCE_SEC  = 0.35
PEAK_PROMINENCE_STD    = 0.50
PEAK_MIN_AMPLITUDE_DEG = 2.0

# ----------------------------- EXPRESSION / BODY -------------------------
SMILE_THRESHOLD      = 0.40    # mouth_width / face_width threshold
BODY_STILL_THRESHOLD = 0.01    # normalized body motion below this -> "still"

# ----------------------------- SEGMENT / QC ------------------------------
MIN_SEGMENT_SEC          = 3.0
QC_MIN_VALID_FACE_RATIO  = 0.7
QC_MIN_FRAMES            = 5

# ----------------------------- PEAK WINDOW (sub-window reactivity) --------
# Two-layer features: segment-wide (seg) + most-reactive 3s peak window (pw) + contrast (ctr).
PEAK_WINDOW_SEC      = 3.0   # length of the peak reaction window (sec)
PEAK_WINDOW_STEP_SEC = 1.0   # sliding step (sec)

# ----------------------------- NEGATIVE EXPRESSION FEATURES ---------------
# Geometric (NOT emotion) indicators. Thresholds are provisional -> tune from the
# distribution histograms produced at the end of Chapter 6 (re-aggregate after editing).
FROWN_THRESHOLD     = 0.23   # brow_eye_ratio below this -> "brow lowered" frame (data-tuned; ~lower 10%)
LIP_PRESS_THRESHOLD = 0.0007 # lip_gap_ratio below this -> "lips pressed" frame (data-tuned; ~lower 25%)
LEAN_BACK_THRESHOLD = 0.15   # nose-shoulder deviation (shoulder-normalized) above this -> "lean back"
LEAN_BACK_SIGN      = 1      # flip to -1 if lean direction is inverted in your camera setup

# ----------------------------- MEDIAPIPE ---------------------------------
FACE_MIN_DET_CONF   = 0.5
FACE_MIN_TRACK_CONF = 0.5
POSE_MIN_DET_CONF   = 0.5
POSE_MIN_TRACK_CONF = 0.5
POSE_VIS_THRESH     = 0.5

# ----------------------------- CLUSTERING (GMM) --------------------------
GMM_COVARIANCE_TYPE = "diag"
GMM_N_INIT          = 30
GMM_K_RANGE         = list(range(2, 9))   # compare K = 2..8
BEST_K              = 3                    # final K (chosen after model-selection + stability review)

# Optional PCA on the z-features BEFORE GMM. The seg/pw/ctr layers are highly
# redundant; reducing them stabilizes finer (higher-K) solutions.
#   USE_PCA=False -> cluster on raw z-features (original SPEC behavior; stable K=3)
#   USE_PCA=True  -> cluster on PCA components (retains PCA_VAR variance); gives a
#                    reproducible K=5 (subsample ARI ~0.71 vs ~0.57 on raw features).
# Cluster interpretation is unchanged: summaries are still reported in the original
# 32 features / z-features (grouped by the assigned cluster).
USE_PCA = False
PCA_VAR = 0.90    # fraction of variance retained when USE_PCA (e.g. 0.90 -> ~16 comps)

# ----------------------------- STABILITY ---------------------------------
STABILITY_N_REPEATS      = 20
STABILITY_SUBSAMPLE_FRAC = 0.8

# ----------------------------- REPRESENTATIVES ---------------------------
N_REPRESENTATIVES = 5
# Diversify representatives across people/videos so a cluster can be compared
# ACROSS different participants (not just the single most-prototypical person).
# At most this many representatives may come from the same video (date-session-listener).
REPRESENTATIVE_MAX_PER_VIDEO = 1

# ----------------------------- FEATURE COLUMNS ---------------------------
# (1) Segment-wide features (column names UNCHANGED from the original SPEC -> file compatibility)
SEG_FEATURES = [
    "forward_ratio", "down_ratio", "side_ratio",
    "head_motion_mean", "head_motion_std",
    "nod_count_per_min", "shake_count_per_min",
    "smile_ratio", "expression_change_mean",
    "body_motion_mean", "stillness_ratio",
    # negative-expression features (addendum)
    "frown_ratio", "lip_press_ratio", "lean_back_ratio",
]
# (2) Peak-window features (most-reactive 3s window inside the utterance)
PW_FEATURES = [
    "pw_forward_ratio", "pw_down_ratio", "pw_side_ratio",
    "pw_head_motion_mean",
    "pw_nod_detected", "pw_shake_detected",
    "pw_smile_ratio", "pw_body_motion_mean",
    # negative-expression features (addendum)
    "pw_frown_ratio", "pw_lip_press_ratio", "pw_lean_back_ratio",
]
# (3) Contrast features (peak window minus segment-wide = deviation from baseline behavior)
CTR_FEATURES = [
    "ctr_head_motion_mean", "ctr_body_motion_mean",
    "ctr_smile_ratio", "ctr_forward_ratio",
    # negative-expression features (addendum)
    "ctr_frown_ratio", "ctr_lip_press_ratio", "ctr_lean_back_ratio",
]
# Peak-window meta: SAVED to tables but NOT used as clustering input.
PW_META_FEATURES = ["pw_onset_ratio", "pw_reactivity_score"]

# Final clustering input = segment + peak-window + contrast features.
CLUSTER_FEATURES = SEG_FEATURES + PW_FEATURES + CTR_FEATURES
# columns NOT used for clustering (kept for QC / interpretation):
#   pw_onset_ratio, pw_reactivity_score, valid_face_ratio, valid_pose_ratio,
#   n_frames, L2_to_listener, speaker, listener, date, session, utterance_id, text

PERSONS = ["A", "B", "C", "D"]

print("DEBUG       =", DEBUG)
print("OUTPUT_ROOT =", OUTPUT_ROOT)
print("Clustering features (%d) = %d seg + %d pw + %d ctr" %
      (len(CLUSTER_FEATURES), len(SEG_FEATURES), len(PW_FEATURES), len(CTR_FEATURES)))
print(CLUSTER_FEATURES)''')

code(r'''import logging
from datetime import datetime

LOG_PATH = DIR_LOG / "run_log.txt"
logger = logging.getLogger("L3")
logger.setLevel(logging.INFO)
logger.handlers.clear()
_fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
_fh = logging.FileHandler(LOG_PATH, encoding="utf-8"); _fh.setFormatter(_fmt)
_sh = logging.StreamHandler(); _sh.setFormatter(_fmt)
logger.addHandler(_fh); logger.addHandler(_sh)

logger.info("=" * 60)
logger.info("L3 run started. DEBUG=%s OUTPUT_ROOT=%s", DEBUG, OUTPUT_ROOT)
if DEBUG:
    logger.warning("DEBUG MODE ON: limited sessions/utterances/seconds. Outputs -> %s", OUTPUT_ROOT.name)
logger.info("Library versions: %s", version_info)
logger.info("GPU info: %s", gpu_info)''')

# ===================================================================
# 4. Discover input files
# ===================================================================
md(r'''## 4. Discover input files

`data/<date>/<session>/` を走査し、A/B/C/D の4本の動画とL2分類済みCSVを探す。
sessionフォルダ名はゼロ埋め（`session01`）でも、ファイル名側はゼロ埋めなし（`session1`）でも許容するため glob で柔軟に探索する。
''')

code(r'''import re, pandas as pd

def parse_session_number(folder_name):
    m = re.search(r"session0*(\d+)", folder_name, re.IGNORECASE)
    return int(m.group(1)) if m else None

def discover_sessions(data_root: Path) -> pd.DataFrame:
    rows = []
    if not data_root.exists():
        raise FileNotFoundError(f"DATA_ROOT does not exist: {data_root}")
    for date_dir in sorted([p for p in data_root.iterdir() if p.is_dir()]):
        date = date_dir.name
        for sess_dir in sorted([p for p in date_dir.iterdir() if p.is_dir()]):
            snum = parse_session_number(sess_dir.name)
            if snum is None:
                continue
            session = f"session{snum}"   # normalized (NOT zero-padded)
            videos = {}
            for person in PERSONS:
                cands = sorted(sess_dir.glob(f"*_{person}.mp4")) + sorted(sess_dir.glob(f"*_{person}.MP4"))
                videos[person] = str(cands[0]) if cands else None
            csvs = sorted(sess_dir.glob("*_classified.csv"))
            rows.append({
                "date": date, "session": session, "session_folder": sess_dir.name,
                "folder": str(sess_dir),
                "video_A": videos["A"], "video_B": videos["B"],
                "video_C": videos["C"], "video_D": videos["D"],
                "csv": str(csvs[0]) if csvs else None,
            })
    return pd.DataFrame(rows)

manifest = discover_sessions(DATA_ROOT)
manifest.to_csv(DIR_TABLE / "all_sessions_manifest.csv", index=False, encoding="utf-8-sig")
logger.info("Discovered %d session folders", len(manifest))
manifest''')

# ===================================================================
# 5. Validate sessions and CSV files
# ===================================================================
md(r'''## 5. Validate sessions and CSV files

各セッションに4本の動画 + 1本のCSVがそろっているか検証する。CSVは必須列・時間変換・`end > start`・
speaker正規化を検証し、`utterance_id`（`{date}_{session}_U0001`）を付与する。
不備のあるセッションは除外し、理由を `session_validation_report.csv` に記録する。

時間形式は `17.1` / `00:17.1` / `00:01:17.1` / `0:17.1` / `1:17.1` に対応する。
L2ラベルの NaN/空文字は `unknown` に変換し、想定外ラベルは保持しつつ警告ログに残す。
''')

code(r'''import numpy as np

def parse_time_to_seconds(val):
    """Convert '17.1','00:17.1','00:01:17.1','0:17.1','1:17.1' or numeric to float seconds."""
    if val is None:
        return np.nan
    if isinstance(val, (int, float)):
        return np.nan if (isinstance(val, float) and np.isnan(val)) else float(val)
    s = str(val).strip()
    if s == "" or s.lower() == "nan":
        return np.nan
    if ":" not in s:
        try:
            return float(s)
        except ValueError:
            return np.nan
    try:
        parts = [float(p) for p in s.split(":")]
    except ValueError:
        return np.nan
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    return np.nan

def normalize_speaker(val):
    """Normalize 'A'/'userA'/'user A' -> 'A'. Returns None if unrecognized."""
    if val is None:
        return None
    s = str(val).strip().upper()
    m = re.search(r"([ABCD])\s*$", s)
    return m.group(1) if m else None

REQUIRED_CSV_COLS = ["speaker", "start", "end", "text", "userA", "userB", "userC", "userD"]
KNOWN_L2 = {"発案", "支援", "反論"}

def load_and_validate_csv(csv_path: Path, date: str, session: str):
    issues = []
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED_CSV_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns {missing}")

    df["start_sec"] = df["start"].apply(parse_time_to_seconds)
    df["end_sec"]   = df["end"].apply(parse_time_to_seconds)
    df["speaker_norm"] = df["speaker"].apply(normalize_speaker)

    n_bad_time = int((df["start_sec"].isna() | df["end_sec"].isna()).sum())
    if n_bad_time:
        issues.append(f"{n_bad_time} rows with unparsable start/end")
    n_bad_order = int((df["end_sec"] <= df["start_sec"]).sum())
    if n_bad_order:
        issues.append(f"{n_bad_order} rows with end<=start")
    n_bad_spk = int(df["speaker_norm"].isna().sum())
    if n_bad_spk:
        issues.append(f"{n_bad_spk} rows with unrecognized speaker")

    # L2 labels: NaN/empty -> 'unknown'; unexpected -> keep + warn
    for col in ["userA", "userB", "userC", "userD"]:
        vals = df[col].astype("object")
        vals = vals.apply(lambda x: "unknown" if (x is None or (isinstance(x, float) and np.isnan(x)) or str(x).strip() == "") else str(x).strip())
        unexpected = set(vals.unique()) - KNOWN_L2 - {"unknown"}
        if unexpected:
            issues.append(f"{col} unexpected L2 labels: {sorted(unexpected)}")
            logger.warning("CSV %s col %s unexpected L2 labels: %s", csv_path.name, col, sorted(unexpected))
        df[col] = vals

    df = df.reset_index(drop=True)
    df["valid_row"] = (
        (~df["start_sec"].isna()) & (~df["end_sec"].isna()) &
        (df["end_sec"] > df["start_sec"]) & (~df["speaker_norm"].isna())
    )
    df["utterance_id"] = [f"{date}_{session}_U{i + 1:04d}" for i in range(len(df))]
    return df, issues''')

code(r'''validation_rows = []
valid_sessions = []   # list of session dicts (paths + loaded df)

for _, r in manifest.iterrows():
    date, session = r["date"], r["session"]
    problems = []
    for p in PERSONS:
        vp = r[f"video_{p}"]
        if not vp or not Path(vp).exists():
            problems.append(f"missing video {p}")
    if not r["csv"] or not Path(r["csv"]).exists():
        problems.append("missing csv")

    csv_issues, df = [], None
    if r["csv"] and Path(r["csv"]).exists():
        try:
            df, csv_issues = load_and_validate_csv(Path(r["csv"]), date, session)
        except Exception as e:
            problems.append(f"csv error: {e}")

    status = "OK" if not problems else "EXCLUDED"
    validation_rows.append({
        "date": date, "session": session, "status": status,
        "problems": "; ".join(problems),
        "csv_issues": "; ".join(csv_issues),
        "n_utterances": (len(df) if df is not None else 0),
    })
    if status == "OK":
        valid_sessions.append({**r.to_dict(), "date": date, "session": session, "df": df})

val_report = pd.DataFrame(validation_rows)
val_report.to_csv(DIR_TABLE / "session_validation_report.csv", index=False, encoding="utf-8-sig")
logger.info("Validation: %d OK, %d excluded",
            int((val_report.status == "OK").sum()), int((val_report.status != "OK").sum()))

if DEBUG:
    valid_sessions = valid_sessions[:DEBUG_MAX_SESSIONS]
    logger.warning("DEBUG: limited to %d session(s): %s",
                   len(valid_sessions), [(s["date"], s["session"]) for s in valid_sessions])
val_report''')

# ===================================================================
# 6. Frame-level video feature extraction
# ===================================================================
md(r'''## 6. Frame-level video feature extraction

OpenCVで動画を逐次読み込み（同時に複数動画をメモリへ載せない）、MediaPipe Legacy Solutions
（`face_mesh.FaceMesh`, `pose.Pose`）でフレーム単位特徴を抽出し、動画ごとに parquet キャッシュする。
キャッシュが存在し `FORCE_REEXTRACT=False` なら再抽出しない。

**MediaPipe API方針:** Tasks API ではなく Legacy Solutions API を使用する（Windowsで安定）。
ただし検出処理は関数に分離し、将来 Tasks API へ差し替えやすい構造にしている。

**カメラ内部パラメータの近似（明記）:** 実カメラの内部パラメータは不明のため画像サイズから近似する。
`focal_length = image_width`、`optical center = (image_width/2, image_height/2)`、`distortion = zeros`。
このため顔向きは厳密な視線ではなく**顔向きの代理指標**として扱う。

**⚠ parquetスキーマ変更の注意（ネガティブ特徴追補）:** フレーム特徴に `brow_eye_ratio` / `lip_gap_ratio` /
`nose_shoulder_diff` を追加したため、**既存キャッシュとは互換性がない**。追補適用後の初回は
**`FORCE_REEXTRACT = True`** にして全動画を再抽出すること（完了後 `False` に戻す）。
本Notebookは安全のため、旧スキーマのキャッシュを検出した場合は `FORCE_REEXTRACT` の値に関わらず自動で再抽出する。
''')

code(r'''import cv2
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh
mp_pose = mp.solutions.pose

# --- FaceMesh landmark indices used for solvePnP (6-point model) & metrics ---
LM_NOSE_TIP, LM_CHIN = 1, 152
LM_LEFT_EYE_CORNER, LM_RIGHT_EYE_CORNER = 33, 263
LM_MOUTH_LEFT, LM_MOUTH_RIGHT = 61, 291
LM_FACE_LEFT, LM_FACE_RIGHT = 234, 454   # cheeks (face width for smile metric)

# --- Negative-expression landmark indices (verified against MediaPipe FaceMesh region sets) ---
#   107=right inner brow, 159=right upper eyelid, 336=left inner brow, 386=left upper eyelid
#   6=nasion (nose bridge), 152=chin -> face_height ; 13=upper-lip inner, 14=lower-lip inner
LM_BROW_R, LM_EYELID_R = 107, 159
LM_BROW_L, LM_EYELID_L = 336, 386
LM_NASION = 6
LM_LIP_UPPER, LM_LIP_LOWER = 13, 14

def _lm_dist(a, b, w, h):
    """Euclidean pixel distance between two FaceMesh landmarks."""
    return float(np.hypot((a.x - b.x) * w, (a.y - b.y) * h))

# Generic 3D face model points (mm), nose tip at origin
MODEL_POINTS_3D = np.array([
    (0.0,    0.0,    0.0),     # nose tip
    (0.0,   -330.0, -65.0),    # chin
    (-225.0, 170.0, -135.0),   # left eye corner
    (225.0,  170.0, -135.0),   # right eye corner
    (-150.0, -150.0, -125.0),  # left mouth corner
    (150.0, -150.0, -125.0),   # right mouth corner
], dtype=np.float64)
DIST_COEFFS = np.zeros((4, 1), dtype=np.float64)   # distortion = zeros (approximation)

def camera_matrix_from_size(w, h):
    """Approximate camera intrinsics: focal_length = image_width, center = image center."""
    f = float(w)
    return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], dtype=np.float64)

def head_pose_from_landmarks(face_lms, w, h, cam_mtx):
    """solvePnP -> (pitch, yaw, roll) in degrees, or None on failure."""
    try:
        idx = [LM_NOSE_TIP, LM_CHIN, LM_LEFT_EYE_CORNER, LM_RIGHT_EYE_CORNER, LM_MOUTH_LEFT, LM_MOUTH_RIGHT]
        image_pts = np.array([[face_lms[i].x * w, face_lms[i].y * h] for i in idx], dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(MODEL_POINTS_3D, image_pts, cam_mtx, DIST_COEFFS,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        rmat, _ = cv2.Rodrigues(rvec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)   # degrees
        return float(angles[0]), float(angles[1]), float(angles[2])
    except Exception:
        return None

def smile_metric_from_landmarks(face_lms, w, h):
    """mouth_width / face_width (NOT emotion). NaN on failure."""
    try:
        ml = np.array([face_lms[LM_MOUTH_LEFT].x * w, face_lms[LM_MOUTH_LEFT].y * h])
        mr = np.array([face_lms[LM_MOUTH_RIGHT].x * w, face_lms[LM_MOUTH_RIGHT].y * h])
        fl = np.array([face_lms[LM_FACE_LEFT].x * w, face_lms[LM_FACE_LEFT].y * h])
        fr = np.array([face_lms[LM_FACE_RIGHT].x * w, face_lms[LM_FACE_RIGHT].y * h])
        face_w = np.linalg.norm(fl - fr)
        if face_w < 1e-6:
            return np.nan
        return float(np.linalg.norm(ml - mr) / face_w)
    except Exception:
        return np.nan

def face_vector_from_landmarks(face_lms, w, h):
    """Translation+scale normalized face landmark vector (for expression-change)."""
    pts = np.array([[lm.x * w, lm.y * h] for lm in face_lms], dtype=np.float64)
    pts = pts - pts.mean(axis=0)
    scale = np.sqrt((pts ** 2).sum(axis=1)).mean()
    if scale < 1e-6:
        return None
    return (pts / scale).flatten()

# Pose landmarks (upper body)
POSE_IDX = {
    "nose": mp_pose.PoseLandmark.NOSE.value,
    "lsh": mp_pose.PoseLandmark.LEFT_SHOULDER.value,
    "rsh": mp_pose.PoseLandmark.RIGHT_SHOULDER.value,
    "lel": mp_pose.PoseLandmark.LEFT_ELBOW.value,
    "rel": mp_pose.PoseLandmark.RIGHT_ELBOW.value,
    "lwr": mp_pose.PoseLandmark.LEFT_WRIST.value,
    "rwr": mp_pose.PoseLandmark.RIGHT_WRIST.value,
}
POSE_NAMES = ["nose", "lsh", "rsh", "lel", "rel", "lwr", "rwr"]''')

code(r'''import time as _time

def cache_path_for(date, session, person):
    return DIR_CACHE / f"frame_features_{date}_{session}_{person}.parquet"

def extract_frame_features(video_path, date, session, person):
    """Stream a single video at SAMPLE_FPS, run FaceMesh+Pose, return (DataFrame, quality dict).

    NOTE: processes one video at a time (no concurrent video loading). Detection failures
    are recorded as invalid frames / NaN (they do not stop the run).
    """
    video_path = str(video_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if src_fps <= 0:
        src_fps = 30.0
    step = max(1, int(round(src_fps / SAMPLE_FPS)))
    max_frame = total_frames
    if DEBUG and DEBUG_VIDEO_MAX_SECONDS:
        limit = int(DEBUG_VIDEO_MAX_SECONDS * src_fps)
        max_frame = min(total_frames, limit) if total_frames > 0 else limit

    rows, prev_face_vec, t0 = [], None, _time.time()
    face = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True,
                                 min_detection_confidence=FACE_MIN_DET_CONF,
                                 min_tracking_confidence=FACE_MIN_TRACK_CONF)
    pose = mp_pose.Pose(static_image_mode=False, model_complexity=1,
                        min_detection_confidence=POSE_MIN_DET_CONF,
                        min_tracking_confidence=POSE_MIN_TRACK_CONF)
    fidx, n_proc, cam_mtx = -1, 0, None
    try:
        while True:
            if not cap.grab():
                break
            fidx += 1
            if max_frame > 0 and fidx >= max_frame:
                break
            if fidx % step != 0:
                continue
            ret, frame = cap.retrieve()
            if not ret:
                break
            h, w = frame.shape[:2]
            if cam_mtx is None:
                cam_mtx = camera_matrix_from_size(w, h)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            fres = face.process(rgb)
            pres = pose.process(rgb)

            row = {"frame_idx": fidx, "time_sec": fidx / src_fps}
            # ---- face ----
            if fres.multi_face_landmarks:
                lms = fres.multi_face_landmarks[0].landmark
                # negative-expression geometry (computed whenever a face is detected; share face_height)
                face_height = _lm_dist(lms[LM_NASION], lms[LM_CHIN], w, h)
                if face_height > 1e-6:
                    brow_eye = (_lm_dist(lms[LM_BROW_R], lms[LM_EYELID_R], w, h)
                                + _lm_dist(lms[LM_BROW_L], lms[LM_EYELID_L], w, h)) / 2.0 / face_height
                    lip_gap = _lm_dist(lms[LM_LIP_UPPER], lms[LM_LIP_LOWER], w, h) / face_height
                else:
                    brow_eye = lip_gap = np.nan
                row["brow_eye_ratio"] = brow_eye
                row["lip_gap_ratio"] = lip_gap
                hp = head_pose_from_landmarks(lms, w, h, cam_mtx)
                if hp is not None:
                    row["face_valid"] = True
                    row["pitch"], row["yaw"], row["roll"] = hp
                else:
                    row["face_valid"] = False
                    row["pitch"] = row["yaw"] = row["roll"] = np.nan
                row["smile_metric"] = smile_metric_from_landmarks(lms, w, h)
                fv = face_vector_from_landmarks(lms, w, h)
                if fv is not None and prev_face_vec is not None and len(fv) == len(prev_face_vec):
                    row["expr_change"] = float(np.linalg.norm(fv - prev_face_vec))
                else:
                    row["expr_change"] = np.nan
                prev_face_vec = fv if fv is not None else prev_face_vec
            else:
                row["face_valid"] = False
                row["pitch"] = row["yaw"] = row["roll"] = np.nan
                row["smile_metric"] = np.nan
                row["expr_change"] = np.nan
                row["brow_eye_ratio"] = np.nan
                row["lip_gap_ratio"] = np.nan
                prev_face_vec = None
            # ---- pose ----
            if pres.pose_landmarks:
                pl = pres.pose_landmarks.landmark
                coords = {name: (pl[i].x * w, pl[i].y * h, pl[i].visibility) for name, i in POSE_IDX.items()}
                lsh, rsh, nose_p = coords["lsh"], coords["rsh"], coords["nose"]
                if lsh[2] < POSE_VIS_THRESH or rsh[2] < POSE_VIS_THRESH:
                    ok_pose, shoulder_w = False, np.nan
                else:
                    shoulder_w = float(np.hypot(lsh[0] - rsh[0], lsh[1] - rsh[1]))
                    ok_pose = shoulder_w >= 1e-6
                    if not ok_pose:
                        shoulder_w = np.nan
                row["pose_valid"] = ok_pose
                row["shoulder_width"] = shoulder_w
                # nose vs shoulder-midpoint vertical diff (pixels) for lean-back
                if ok_pose and nose_p[2] >= POSE_VIS_THRESH:
                    row["nose_shoulder_diff"] = float(nose_p[1] - (lsh[1] + rsh[1]) / 2.0)
                else:
                    row["nose_shoulder_diff"] = np.nan
                for name in POSE_NAMES:
                    row[f"{name}_x"], row[f"{name}_y"] = coords[name][0], coords[name][1]
            else:
                row["pose_valid"] = False
                row["nose_shoulder_diff"] = np.nan
                row["shoulder_width"] = np.nan
                for name in POSE_NAMES:
                    row[f"{name}_x"] = row[f"{name}_y"] = np.nan
            rows.append(row)
            n_proc += 1
    finally:
        cap.release(); face.close(); pose.close()

    fdf = pd.DataFrame(rows)
    quality = {
        "date": date, "session": session, "person": person, "video_path": video_path,
        "src_fps": round(src_fps, 3), "total_frames": total_frames, "sampled_frames": n_proc,
        "sample_fps": SAMPLE_FPS, "elapsed_sec": round(_time.time() - t0, 2),
        "face_detect_rate": float(fdf["face_valid"].mean()) if len(fdf) else 0.0,
        "pose_detect_rate": float(fdf["pose_valid"].mean()) if len(fdf) else 0.0,
        "cached": False,
    }
    return fdf, quality''')

code(r'''from tqdm.auto import tqdm
import pyarrow.parquet as pq

# Frame columns that MUST be present; if a cached parquet predates a schema change
# (e.g. negative-expression features added), it is re-extracted automatically.
REQUIRED_FRAME_COLS = {"brow_eye_ratio", "lip_gap_ratio", "nose_shoulder_diff"}

def _cache_is_current(cpath):
    try:
        return REQUIRED_FRAME_COLS.issubset(set(pq.read_schema(cpath).names))
    except Exception:
        return False

frame_quality_rows = []
for sess in valid_sessions:
    date, session = sess["date"], sess["session"]
    for person in PERSONS:
        vp = sess[f"video_{person}"]
        cpath = cache_path_for(date, session, person)
        if cpath.exists() and not FORCE_REEXTRACT and _cache_is_current(cpath):
            logger.info("Cache hit, skip extraction: %s", cpath.name)
            try:
                meta = pd.read_parquet(cpath, columns=["face_valid", "pose_valid"])
                frame_quality_rows.append({
                    "date": date, "session": session, "person": person, "video_path": vp,
                    "sampled_frames": len(meta),
                    "face_detect_rate": float(meta["face_valid"].mean()) if len(meta) else 0.0,
                    "pose_detect_rate": float(meta["pose_valid"].mean()) if len(meta) else 0.0,
                    "cached": True})
            except Exception as e:
                logger.warning("Could not read cache %s: %s", cpath.name, e)
            continue
        logger.info("Extracting %s %s person %s ...", date, session, person)
        try:
            fdf, q = extract_frame_features(vp, date, session, person)
            fdf.to_parquet(cpath, index=False)
            frame_quality_rows.append(q)
            logger.info("  -> %d frames | face=%.2f pose=%.2f | %.1fs",
                        q["sampled_frames"], q["face_detect_rate"], q["pose_detect_rate"], q["elapsed_sec"])
        except Exception as e:
            logger.error("Extraction FAILED for %s %s %s: %s", date, session, person, e)
            frame_quality_rows.append({"date": date, "session": session, "person": person,
                                       "video_path": vp, "error": str(e)})

frame_quality = pd.DataFrame(frame_quality_rows)
frame_quality.to_csv(DIR_TABLE / "frame_extraction_quality.csv", index=False, encoding="utf-8-sig")
frame_quality''')

md(r'''### 6b. Negative-feature threshold tuning (distribution histograms)

追加したネガティブ系特徴の閾値（`FROWN_THRESHOLD`/`LIP_PRESS_THRESHOLD`/`LEAN_BACK_THRESHOLD`）は**暫定値**である。
キャッシュ済みフレーム特徴parquetから `brow_eye_ratio` / `lip_gap_ratio` / 後傾偏差の分布を描き、暫定閾値の位置を縦線で示す。

**調整手順:** 下のヒストグラムで閾値が分布上の妥当な位置にあるかを目視確認し、必要なら3章で閾値を変更して
`FORCE_REAGGREGATE = True` で再集約する（再抽出は不要、フレーム特徴は据え置き）。

**ランドマーク検証:** 使用したFaceMesh番号は MediaPipe の領域セット（眉/目/唇/顔輪郭/鼻）に属することを実装時に検証済み:
107=右眉内側, 159=右上まぶた, 336=左眉内側, 386=左上まぶた, 6=鼻根, 152=オトガイ, 13/14=上/下唇内側。
''')

code(r'''import matplotlib.pyplot as plt

# Pool per-frame negative-feature values from cached parquet (no video reload).
be_all, lg_all, lean_all = [], [], []
for cpath in sorted(DIR_CACHE.glob("*.parquet")):
    try:
        d = pd.read_parquet(cpath, columns=["brow_eye_ratio", "lip_gap_ratio",
                                            "nose_shoulder_diff", "shoulder_width"])
    except Exception:
        continue
    be_all.append(d["brow_eye_ratio"].dropna().to_numpy())
    lg_all.append(d["lip_gap_ratio"].dropna().to_numpy())
    nsd, sw = d["nose_shoulder_diff"], d["shoulder_width"]
    msh = float(sw[sw.notna()].median()) if sw.notna().any() else np.nan
    base = float(nsd[nsd.notna()].median()) if nsd.notna().any() else np.nan
    if not np.isnan(msh) and msh > 1e-6 and not np.isnan(base):
        lean_all.append(LEAN_BACK_SIGN * (nsd.dropna().to_numpy() - base) / msh)
be_all = np.concatenate(be_all) if be_all else np.array([])
lg_all = np.concatenate(lg_all) if lg_all else np.array([])
lean_all = np.concatenate(lean_all) if lean_all else np.array([])

def _thr_hist(data, thr, title, fname, thr_name, xlim=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    if len(data):
        ax.hist(data, bins=80, color="steelblue", alpha=0.85)
        ax.axvline(thr, color="red", ls="--", lw=2, label=f"{thr_name}={thr}")
        ax.legend()
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_title(title); ax.set_xlabel("value"); ax.set_ylabel("frames")
    fig.tight_layout(); fig.savefig(DIR_FIG / fname, dpi=150); plt.show()

_thr_hist(be_all, FROWN_THRESHOLD, "brow_eye_ratio  (frown if < threshold)",
          "frown_brow_eye_ratio_distribution.png", "FROWN_THRESHOLD")
_thr_hist(lg_all, LIP_PRESS_THRESHOLD, "lip_gap_ratio  (lip-press if < threshold)",
          "lip_press_gap_ratio_distribution.png", "LIP_PRESS_THRESHOLD")
_thr_hist(lean_all, LEAN_BACK_THRESHOLD, "nose-shoulder deviation  (lean-back if > threshold)",
          "lean_back_diff_distribution.png", "LEAN_BACK_THRESHOLD",
          xlim=(np.nanpercentile(lean_all, 1), np.nanpercentile(lean_all, 99)) if len(lean_all) else None)
print("brow_eye n=%d  lip_gap n=%d  lean_dev n=%d" % (len(be_all), len(lg_all), len(lean_all)))''')

# ===================================================================
# 7. Segment-level L3 feature aggregation
# ===================================================================
md(r'''## 7. Segment-level L3 feature aggregation

フレーム特徴を CSV の `start`/`end` で発話区間に集約する。各発話区間では**発話者を除外し、聞き手のみ**を処理する
（speaker=A の区間では B,C,D が対象）。集約は必要な人物のキャッシュのみ読み込み、巨大な単一DataFrameを常時保持しない。

顔向きは**各人物の映像全体の pitch/yaw 中央値**を基準とした相対値で算出する。
うなずき/首振りは `scipy.signal.find_peaks` を用い、peaks と valleys の少ない方を周期運動数として1分あたりに正規化する。

**二層特徴量設計（SPEC追補）:** 各発話区間について、(1) 区間全体の **全区間特徴**（既存の列名のまま）に加え、
(2) 区間内を `PEAK_WINDOW_SEC`(3秒) 窓で `PEAK_WINDOW_STEP_SEC`(1秒) ずつスライドさせ、
反応強度スコア（頭部動作＋身体動作、肩幅正規化済み）が最大の窓＝**ピーク窓**から `pw_` 特徴を、
(3) ピーク窓と全区間の差分＝**コントラスト特徴** `ctr_`（普段からの逸脱度）を計算する。
窓は短いため `nod`/`shake` は二値検出（`pw_nod_detected`/`pw_shake_detected`）とし、`head_motion_std` は窓からは出さない。
`duration < PEAK_WINDOW_SEC` の場合はピーク窓＝全区間（`ctr_*`=0, `pw_onset_ratio`=0）。
顔無効フレームが過半数の窓はスキップし、全窓スキップ時は `pw_` をNaN（品質管理で補完・除外）とする。
これらの処理は既存のフレーム特徴parquetから計算するため**動画の再読み込みは不要**。
''')

code(r'''from scipy.signal import find_peaks

def count_periodic_per_min(series, sample_fps, duration_sec):
    """nod/shake count per minute from a 1D angle series (deg)."""
    x = np.asarray(series, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 3 or duration_sec <= 0:
        return 0.0
    std = x.std()
    if std < 1e-6:               # essentially no movement
        return 0.0
    xc = x - np.median(x)        # center
    distance = max(1, int(round(PEAK_MIN_DISTANCE_SEC * sample_fps)))
    prominence = PEAK_PROMINENCE_STD * std
    peaks, _ = find_peaks(xc, distance=distance, prominence=prominence)
    valleys, _ = find_peaks(-xc, distance=distance, prominence=prominence)
    # amplitude filter: drop peaks/valleys smaller than PEAK_MIN_AMPLITUDE_DEG
    peaks = [i for i in peaks if abs(xc[i]) >= PEAK_MIN_AMPLITUDE_DEG]
    valleys = [i for i in valleys if abs(xc[i]) >= PEAK_MIN_AMPLITUDE_DEG]
    motion_count = min(len(peaks), len(valleys))
    return motion_count / duration_sec * 60.0

# ---- small reusable metric helpers (shared by segment + peak-window) ----
def _rel_orientation_ratios(face, bp, by):
    rel_pitch = face["pitch"] - bp
    rel_yaw = face["yaw"] - by
    fwd = ((rel_yaw.abs() < YAW_SIDE_THRESHOLD) & (rel_pitch.abs() < PITCH_DOWN_THRESHOLD)).mean()
    dwn = ((DOWN_SIGN * rel_pitch) > PITCH_DOWN_THRESHOLD).mean()
    sde = (rel_yaw.abs() > YAW_SIDE_THRESHOLD).mean()
    return float(fwd), float(dwn), float(sde)

def _head_motion_mean(face):
    ang = face[["pitch", "yaw", "roll"]].to_numpy()
    if len(ang) >= 2:
        return float(np.nanmean(np.linalg.norm(np.diff(ang, axis=0), axis=1)))
    return np.nan

def _smile_ratio(face):
    sm = face["smile_metric"].to_numpy(); sm = sm[~np.isnan(sm)]
    return float((sm > SMILE_THRESHOLD).mean()) if len(sm) else np.nan

def _body_motion_mean(posev, msh):
    if len(posev) >= 2 and msh is not None and not np.isnan(msh) and msh > 1e-6:
        xs = posev[[f"{nm}_x" for nm in POSE_NAMES]].to_numpy()
        ys = posev[[f"{nm}_y" for nm in POSE_NAMES]].to_numpy()
        pts = np.stack([xs, ys], axis=-1)
        per_frame = np.linalg.norm(np.diff(pts, axis=0), axis=2).mean(axis=1) / msh
        return float(np.nanmean(per_frame))
    return np.nan

def _negative_ratios(frames, lean_baseline, msh):
    """frown_ratio, lip_press_ratio, lean_back_ratio over a frame subset (addendum: negative features)."""
    be = frames["brow_eye_ratio"].to_numpy(dtype=float); be = be[~np.isnan(be)]
    frown = float((be < FROWN_THRESHOLD).mean()) if len(be) else np.nan
    lg = frames["lip_gap_ratio"].to_numpy(dtype=float); lg = lg[~np.isnan(lg)]
    lip = float((lg < LIP_PRESS_THRESHOLD).mean()) if len(lg) else np.nan
    if (msh is not None and not np.isnan(msh) and msh > 1e-6
            and lean_baseline is not None and not np.isnan(lean_baseline)):
        ns = frames["nose_shoulder_diff"].to_numpy(dtype=float); ns = ns[~np.isnan(ns)]
        if len(ns):
            dev = LEAN_BACK_SIGN * (ns - lean_baseline) / msh
            lean = float((dev > LEAN_BACK_THRESHOLD).mean())
        else:
            lean = np.nan
    else:
        lean = np.nan
    return frown, lip, lean

def _count_cycles(series):
    """Raw nod/shake cycle count (not per-minute) for short windows -> used for detection."""
    x = np.asarray(series, dtype=float); x = x[~np.isnan(x)]
    if len(x) < 3:
        return 0
    std = x.std()
    if std < 1e-6:
        return 0
    xc = x - np.median(x)
    distance = max(1, int(round(PEAK_MIN_DISTANCE_SEC * SAMPLE_FPS)))
    prominence = PEAK_PROMINENCE_STD * std
    peaks, _ = find_peaks(xc, distance=distance, prominence=prominence)
    valleys, _ = find_peaks(-xc, distance=distance, prominence=prominence)
    peaks = [i for i in peaks if abs(xc[i]) >= PEAK_MIN_AMPLITUDE_DEG]
    valleys = [i for i in valleys if abs(xc[i]) >= PEAK_MIN_AMPLITUDE_DEG]
    return min(len(peaks), len(valleys))

def _window_metrics(w, bp, by, msh, lean_baseline):
    """Compute peak-window raw metrics from a frame subset DataFrame `w`."""
    face = w[w["face_valid"] == True]
    posev = w[w["pose_valid"] == True]
    if len(face) > 0:
        fwd, dwn, sde = _rel_orientation_ratios(face, bp, by)
        hm = _head_motion_mean(face)
        sr = _smile_ratio(face)
        nod = _count_cycles(face["pitch"].to_numpy())
        shk = _count_cycles(face["yaw"].to_numpy())
    else:
        fwd = dwn = sde = hm = sr = np.nan
        nod = shk = 0
    bm = _body_motion_mean(posev, msh)
    frown, lip, lean = _negative_ratios(w, lean_baseline, msh)
    return {"forward_ratio": fwd, "down_ratio": dwn, "side_ratio": sde,
            "head_motion_mean": hm, "smile_ratio": sr,
            "body_motion_mean": bm, "nod_count": nod, "shake_count": shk,
            "frown_ratio": frown, "lip_press_ratio": lip, "lean_back_ratio": lean}

def _safe_sub(a, b):
    if a is None or b is None or (isinstance(a, float) and np.isnan(a)) or (isinstance(b, float) and np.isnan(b)):
        return np.nan
    return float(a) - float(b)

def select_and_aggregate_peak_window(seg, bp, by, msh, lean_baseline, start, duration, seg_out):
    """Slide a PEAK_WINDOW_SEC window over `seg`, pick the most-reactive one, and
    return a dict of pw_* / ctr_* / meta features. `seg_out` holds segment-wide features."""
    keys_pw = PW_FEATURES   # pw_* clustering features (incl. negative-expression ones)
    keys_ctr = CTR_FEATURES  # ctr_* clustering features (incl. negative-expression ones)
    res = {}
    seg_frames = seg.reset_index(drop=True)
    n = len(seg_frames)
    window_frames = max(1, int(PEAK_WINDOW_SEC * SAMPLE_FPS))
    step_frames = max(1, int(PEAK_WINDOW_STEP_SEC * SAMPLE_FPS))

    whole_window = (duration < PEAK_WINDOW_SEC) or (n <= window_frames)
    chosen, chosen_start_idx = None, 0
    if n == 0:
        chosen = None
    elif whole_window:
        chosen, chosen_start_idx = seg_frames, 0
    else:
        best_score = -np.inf
        for s in range(0, n - window_frames + 1, step_frames):
            w = seg_frames.iloc[s:s + window_frames]
            if int((w["face_valid"] == True).sum()) * 2 < len(w):   # majority of frames face-invalid -> skip
                continue
            wm = _window_metrics(w, bp, by, msh, lean_baseline)
            hm = 0.0 if (wm["head_motion_mean"] is None or np.isnan(wm["head_motion_mean"])) else wm["head_motion_mean"]
            bm = 0.0 if (wm["body_motion_mean"] is None or np.isnan(wm["body_motion_mean"])) else wm["body_motion_mean"]
            score = hm + bm
            if score > best_score:    # strictly greater -> ties keep the earliest window
                best_score, chosen, chosen_start_idx = score, w, s

    if chosen is None or len(chosen) == 0:
        for k in keys_pw + keys_ctr:
            res[k] = np.nan
        res["pw_onset_ratio"] = np.nan
        res["pw_reactivity_score"] = np.nan
        return res

    wm = _window_metrics(chosen, bp, by, msh, lean_baseline)
    res["pw_forward_ratio"] = wm["forward_ratio"]
    res["pw_down_ratio"] = wm["down_ratio"]
    res["pw_side_ratio"] = wm["side_ratio"]
    res["pw_head_motion_mean"] = wm["head_motion_mean"]
    res["pw_nod_detected"] = 1.0 if wm["nod_count"] >= 1 else 0.0
    res["pw_shake_detected"] = 1.0 if wm["shake_count"] >= 1 else 0.0
    res["pw_smile_ratio"] = wm["smile_ratio"]
    res["pw_body_motion_mean"] = wm["body_motion_mean"]
    res["pw_frown_ratio"] = wm["frown_ratio"]
    res["pw_lip_press_ratio"] = wm["lip_press_ratio"]
    res["pw_lean_back_ratio"] = wm["lean_back_ratio"]
    hm = 0.0 if (wm["head_motion_mean"] is None or np.isnan(wm["head_motion_mean"])) else wm["head_motion_mean"]
    bm = 0.0 if (wm["body_motion_mean"] is None or np.isnan(wm["body_motion_mean"])) else wm["body_motion_mean"]
    res["pw_reactivity_score"] = float(hm + bm)
    if whole_window:
        res["pw_onset_ratio"] = 0.0
        for k in keys_ctr:
            res[k] = 0.0
    else:
        wt = float(chosen.iloc[0]["time_sec"])
        res["pw_onset_ratio"] = float(min(1.0, max(0.0, (wt - start) / duration))) if duration > 0 else 0.0
        res["ctr_head_motion_mean"] = _safe_sub(res["pw_head_motion_mean"], seg_out.get("head_motion_mean"))
        res["ctr_body_motion_mean"] = _safe_sub(res["pw_body_motion_mean"], seg_out.get("body_motion_mean"))
        res["ctr_smile_ratio"] = _safe_sub(res["pw_smile_ratio"], seg_out.get("smile_ratio"))
        res["ctr_forward_ratio"] = _safe_sub(res["pw_forward_ratio"], seg_out.get("forward_ratio"))
        res["ctr_frown_ratio"] = _safe_sub(res["pw_frown_ratio"], seg_out.get("frown_ratio"))
        res["ctr_lip_press_ratio"] = _safe_sub(res["pw_lip_press_ratio"], seg_out.get("lip_press_ratio"))
        res["ctr_lean_back_ratio"] = _safe_sub(res["pw_lean_back_ratio"], seg_out.get("lean_back_ratio"))
    return res

def session_baselines(fdf):
    """Per-video baselines: median pitch/yaw (face), median shoulder width and
    median nose-shoulder diff (pose), used as personal references."""
    face = fdf[fdf["face_valid"] == True]
    bp = float(face["pitch"].median()) if len(face) else 0.0
    by = float(face["yaw"].median()) if len(face) else 0.0
    posev = fdf[fdf["pose_valid"] == True]
    msh = float(posev["shoulder_width"].median()) if len(posev) else np.nan
    nsd = fdf["nose_shoulder_diff"]
    lean_baseline = float(nsd.median()) if nsd.notna().any() else np.nan
    return bp, by, msh, lean_baseline

def aggregate_segment(fdf, baseline_pitch, baseline_yaw, median_shoulder, lean_baseline, start, end):
    """Aggregate one listener's frame features over [start, end)."""
    seg = fdf[(fdf["time_sec"] >= start) & (fdf["time_sec"] < end)]
    n = len(seg)
    out = {"n_frames": int(n)}
    if n == 0:
        for c in CLUSTER_FEATURES:
            out[c] = np.nan
        for c in PW_META_FEATURES:
            out[c] = np.nan
        out["valid_face_ratio"] = 0.0
        out["valid_pose_ratio"] = 0.0
        return out

    out["valid_face_ratio"] = float((seg["face_valid"] == True).mean())
    out["valid_pose_ratio"] = float((seg["pose_valid"] == True).mean())
    duration = end - start
    face = seg[seg["face_valid"] == True]

    # ---- head orientation (relative to per-video baseline) ----
    if len(face) > 0:
        rel_pitch = face["pitch"] - baseline_pitch
        rel_yaw = face["yaw"] - baseline_yaw
        forward = (rel_yaw.abs() < YAW_SIDE_THRESHOLD) & (rel_pitch.abs() < PITCH_DOWN_THRESHOLD)
        down = (DOWN_SIGN * rel_pitch) > PITCH_DOWN_THRESHOLD
        side = rel_yaw.abs() > YAW_SIDE_THRESHOLD
        out["forward_ratio"] = float(forward.mean())
        out["down_ratio"] = float(down.mean())
        out["side_ratio"] = float(side.mean())
        # head motion: frame-to-frame diff norm of (pitch,yaw,roll)
        ang = face[["pitch", "yaw", "roll"]].to_numpy()
        if len(ang) >= 2:
            d = np.linalg.norm(np.diff(ang, axis=0), axis=1)
            out["head_motion_mean"] = float(np.nanmean(d))
            out["head_motion_std"] = float(np.nanstd(d))
        else:
            out["head_motion_mean"] = np.nan
            out["head_motion_std"] = np.nan
        out["nod_count_per_min"] = count_periodic_per_min(face["pitch"].to_numpy(), SAMPLE_FPS, duration)
        out["shake_count_per_min"] = count_periodic_per_min(face["yaw"].to_numpy(), SAMPLE_FPS, duration)
        sm = face["smile_metric"].to_numpy(); sm = sm[~np.isnan(sm)]
        out["smile_ratio"] = float((sm > SMILE_THRESHOLD).mean()) if len(sm) else np.nan
        ec = face["expr_change"].to_numpy(); ec = ec[~np.isnan(ec)]
        out["expression_change_mean"] = float(ec.mean()) if len(ec) else np.nan
    else:
        for c in ["forward_ratio", "down_ratio", "side_ratio", "head_motion_mean", "head_motion_std",
                  "nod_count_per_min", "shake_count_per_min", "smile_ratio", "expression_change_mean"]:
            out[c] = np.nan

    # ---- body motion (normalized by per-video median shoulder width) ----
    posev = seg[seg["pose_valid"] == True]
    if len(posev) >= 2 and median_shoulder is not None and not np.isnan(median_shoulder) and median_shoulder > 1e-6:
        xs = posev[[f"{nm}_x" for nm in POSE_NAMES]].to_numpy()
        ys = posev[[f"{nm}_y" for nm in POSE_NAMES]].to_numpy()
        pts = np.stack([xs, ys], axis=-1)                  # (frames, 7, 2)
        per_frame = np.linalg.norm(np.diff(pts, axis=0), axis=2).mean(axis=1) / median_shoulder
        out["body_motion_mean"] = float(np.nanmean(per_frame))
        out["stillness_ratio"] = float((per_frame < BODY_STILL_THRESHOLD).mean())
    else:
        out["body_motion_mean"] = np.nan
        out["stillness_ratio"] = np.nan

    # ---- negative-expression features (addendum): frown / lip-press / lean-back ----
    fr, lp, lb = _negative_ratios(seg, lean_baseline, median_shoulder)
    out["frown_ratio"] = fr
    out["lip_press_ratio"] = lp
    out["lean_back_ratio"] = lb

    # ---- peak-window (pw_) + contrast (ctr_) features (SPEC addendum) ----
    pw = select_and_aggregate_peak_window(seg, baseline_pitch, baseline_yaw,
                                          median_shoulder, lean_baseline, start, duration, out)
    out.update(pw)
    return out''')

code(r'''agg_path = DIR_TABLE / "l3_feature_table.csv"
_need_agg = FORCE_REAGGREGATE or not agg_path.exists()
if not _need_agg:
    l3_feature_table = pd.read_csv(agg_path, encoding="utf-8-sig",
                                   dtype={"date": str, "session": str, "utterance_id": str, "speaker": str, "listener": str})
    _missing = [c for c in CLUSTER_FEATURES + PW_META_FEATURES if c not in l3_feature_table.columns]
    if _missing:
        logger.warning("Existing l3_feature_table.csv lacks new columns %s -> forcing re-aggregation.", _missing)
        _need_agg = True
    else:
        logger.info("Loaded existing l3_feature_table.csv (%d rows). Set FORCE_REAGGREGATE=True to rebuild.",
                    len(l3_feature_table))
if _need_agg:
    all_rows = []
    for sess in valid_sessions:
        date, session = sess["date"], sess["session"]
        df = sess["df"]
        df_valid = df[df["valid_row"]].copy()
        if DEBUG:
            df_valid = df_valid.head(DEBUG_MAX_UTTERANCES_PER_SESSION)
        # load only this session's caches (<=4 small parquet files)
        frames, baselines = {}, {}
        for p in PERSONS:
            cpath = cache_path_for(date, session, p)
            if cpath.exists():
                fdf = pd.read_parquet(cpath)
                frames[p] = fdf
                baselines[p] = session_baselines(fdf)
            else:
                frames[p] = None
                baselines[p] = (0.0, 0.0, np.nan, np.nan)
        for _, u in tqdm(df_valid.iterrows(), total=len(df_valid), desc=f"{date} {session}"):
            spk, start, end = u["speaker_norm"], u["start_sec"], u["end_sec"]
            for listener in PERSONS:
                if listener == spk:
                    continue
                fdf = frames[listener]
                if fdf is None:
                    continue
                bp, by, msh, lean_baseline = baselines[listener]
                feats = aggregate_segment(fdf, bp, by, msh, lean_baseline, start, end)
                row = {
                    "date": date, "session": session, "utterance_id": u["utterance_id"],
                    "speaker": spk, "listener": listener, "start": start, "end": end,
                    "duration": end - start, "text": u["text"],
                    "L2_to_listener": u[f"user{listener}"],
                    "video_path": sess[f"video_{listener}"],
                }
                row.update(feats)
                all_rows.append(row)
        del frames   # free session caches before moving on
    l3_feature_table = pd.DataFrame(all_rows)
    l3_feature_table.to_csv(agg_path, index=False, encoding="utf-8-sig")
    logger.info("Saved l3_feature_table.csv with %d rows", len(l3_feature_table))

print("rows:", len(l3_feature_table))
l3_feature_table.head()''')

# ===================================================================
# 8. Quality control and exclusion logic
# ===================================================================
md(r'''## 8. Quality control and exclusion logic

欠損補完 → 除外判定 → 品質レポート。
補完は (1) 同一 `date-session-listener` の中央値、(2) 全体中央値、の順。それでも列が全欠損ならエラー。
除外条件: `valid_face_ratio < 0.7` / `n_frames < 5` / `duration < MIN_SEGMENT_SEC` /
ピーク窓が全くとれない（`no_valid_peak_window`）/ 補完後も必須特徴量が欠損。
除外行も `l3_feature_table.csv` には残し、`excluded_from_clustering` と `exclusion_reason` を付与する。
''')

code(r'''from collections import Counter

def impute_features(df, cols):
    df = df.copy()
    df[cols] = df.groupby(["date", "session", "listener"])[cols].transform(lambda g: g.fillna(g.median()))
    df[cols] = df[cols].fillna(df[cols].median())   # global median fallback
    return df

# Capture peak-window availability BEFORE imputation (all pw_ features NaN -> no valid window)
no_peak_window = l3_feature_table[PW_FEATURES].isna().all(axis=1).to_numpy()

l3_feature_table = impute_features(l3_feature_table, CLUSTER_FEATURES)
l3_feature_table["_no_peak_window"] = no_peak_window

# Hard error only if an entire feature column is unusable (cannot impute at all)
allnan_cols = [c for c in CLUSTER_FEATURES if l3_feature_table[c].isna().all()]
if allnan_cols:
    raise RuntimeError(f"Feature columns entirely missing even after imputation: {allnan_cols}")

def exclusion_reason(row):
    reasons = []
    if row["valid_face_ratio"] < QC_MIN_VALID_FACE_RATIO:
        reasons.append("low_face_ratio")
    if row["n_frames"] < QC_MIN_FRAMES:
        reasons.append("too_few_frames")
    if row["duration"] < MIN_SEGMENT_SEC:
        reasons.append("too_short")
    if bool(row["_no_peak_window"]):
        reasons.append("no_valid_peak_window")
    if row[CLUSTER_FEATURES].isna().any():
        reasons.append("missing_features")
    return ";".join(reasons)

l3_feature_table["exclusion_reason"] = l3_feature_table.apply(exclusion_reason, axis=1)
l3_feature_table["excluded_from_clustering"] = l3_feature_table["exclusion_reason"] != ""
l3_feature_table = l3_feature_table.drop(columns=["_no_peak_window"])

n_total = len(l3_feature_table)
n_excl = int(l3_feature_table["excluded_from_clustering"].sum())
logger.info("QC: total=%d valid=%d excluded=%d", n_total, n_total - n_excl, n_excl)

# ---- quality report (tidy long format) ----
rc = Counter()
for r in l3_feature_table["exclusion_reason"]:
    if r:
        for part in r.split(";"):
            rc[part] += 1
qrows = [("summary", "total_rows", n_total),
         ("summary", "valid_rows", n_total - n_excl),
         ("summary", "excluded_rows", n_excl)]
for k, v in rc.items():
    qrows.append(("exclusion_reason", k, v))
if "face_detect_rate" in frame_quality.columns:
    fq = frame_quality.dropna(subset=["face_detect_rate"])
    for (d, s), g in fq.groupby(["date", "session"]):
        qrows.append(("session_face_rate", f"{d}_{s}", round(float(g["face_detect_rate"].mean()), 4)))
        qrows.append(("session_pose_rate", f"{d}_{s}", round(float(g["pose_detect_rate"].mean()), 4)))
for (d, s, l), g in l3_feature_table.groupby(["date", "session", "listener"]):
    qrows.append(("participant_valid_rate", f"{d}_{s}_{l}", round(float(g["valid_face_ratio"].mean()), 4)))

quality_report = pd.DataFrame(qrows, columns=["section", "key", "value"])
quality_report.to_csv(DIR_TABLE / "l3_quality_report.csv", index=False, encoding="utf-8-sig")
# persist exclusion columns into the feature table on disk
l3_feature_table.to_csv(DIR_TABLE / "l3_feature_table.csv", index=False, encoding="utf-8-sig")
quality_report''')

# ===================================================================
# 9. Within-participant standardization
# ===================================================================
md(r'''## 9. Within-participant standardization

クラスタリング前に、参加者ごと（`date`-`session`-`listener` 単位）に特徴量を z-score 化する。
平均・標準偏差は**除外されていない有効行のみ**から推定し、全行へ適用する。標準偏差0には `1e-8` を加える。
クラスタリングには z 特徴量のみを使う。
''')

code(r'''zpath = DIR_TABLE / "l3_feature_table_with_z.csv"
Z_FEATURES = [f"z_{c}" for c in CLUSTER_FEATURES]

_need_z = FORCE_RESTANDARDIZE or not zpath.exists()
if not _need_z:
    l3_z = pd.read_csv(zpath, encoding="utf-8-sig",
                       dtype={"date": str, "session": str, "utterance_id": str, "speaker": str, "listener": str})
    if [c for c in Z_FEATURES if c not in l3_z.columns]:
        logger.warning("Existing z-table lacks new z_ columns -> re-standardizing.")
        _need_z = True
    else:
        logger.info("Loaded existing l3_feature_table_with_z.csv. Set FORCE_RESTANDARDIZE=True to rebuild.")
if not _need_z:
    pass
else:
    l3_z = l3_feature_table.copy()
    valid_mask = ~l3_feature_table["excluded_from_clustering"]
    keys = list(zip(l3_z["date"], l3_z["session"], l3_z["listener"]))
    base = l3_feature_table[valid_mask] if valid_mask.any() else l3_feature_table
    for c in CLUSTER_FEATURES:
        zc = f"z_{c}"
        means = base.groupby(["date", "session", "listener"])[c].mean()
        stds = base.groupby(["date", "session", "listener"])[c].std(ddof=0)
        global_mean = float(base[c].mean())
        m = np.array([means.get(k, global_mean) for k in keys], dtype=float)
        sd = np.array([stds.get(k, 0.0) for k in keys], dtype=float)
        sd = np.where(np.isnan(sd), 0.0, sd) + 1e-8
        l3_z[zc] = (l3_z[c].to_numpy(dtype=float) - m) / sd
    l3_z.to_csv(zpath, index=False, encoding="utf-8-sig")
    logger.info("Saved z-table with columns %s", Z_FEATURES)

l3_z[["utterance_id", "listener", "excluded_from_clustering"] + Z_FEATURES[:3]].head()''')

# ===================================================================
# 10. GMM model selection
# ===================================================================
md(r'''## 10. GMM model selection

主手法は Gaussian Mixture Model（`covariance_type="diag"`, `random_state=42`, `n_init=30`）。
K=2〜8 を比較し BIC / AIC / silhouette / Calinski-Harabasz / Davies-Bouldin / クラスタサイズ / 最小クラスタ比率を保存する。

**PCAオプション:** `USE_PCA=True` の場合、z特徴を**PCA（分散 `PCA_VAR` 保持）で次元削減**してからGMMにかける。
seg/pw/ctr の3層は冗長で、生32次元では高Kが不安定になるため。PCA経由では K=5 のサブサンプル安定性が
ARI≈0.71（生特徴の≈0.57）まで改善する。BIC等のモデル選択指標もこの空間で評価する。
クラスタの解釈は従来どおり**元32特徴／z特徴の平均**（13章の要約）で行う。
''')

code(r'''from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.decomposition import PCA

cluster_df = l3_z[~l3_z["excluded_from_clustering"]].copy().reset_index(drop=True)
Z_MATRIX = cluster_df[Z_FEATURES].to_numpy(dtype=float)

# Optionally reduce the (redundant) z-feature space with PCA before clustering.
if USE_PCA:
    pca = PCA(n_components=PCA_VAR, random_state=RANDOM_STATE).fit(Z_MATRIX)
    X = pca.transform(Z_MATRIX)
    logger.info("PCA enabled: %d z-features -> %d components (%.1f%% variance retained)",
                Z_MATRIX.shape[1], X.shape[1], 100.0 * pca.explained_variance_ratio_.sum())
else:
    pca = None
    X = Z_MATRIX
    logger.info("PCA disabled: clustering on %d raw z-features", X.shape[1])

n_samples = X.shape[0]
logger.info("Clustering input: %d rows x %d dims", n_samples, X.shape[1])
if n_samples < 3:
    raise RuntimeError(f"Too few valid rows for clustering ({n_samples}). Check extraction/QC.")

ms_rows = []
for k in GMM_K_RANGE:
    if k >= n_samples:
        logger.warning("Skip K=%d (>= n_samples=%d)", k, n_samples)
        continue
    gm = GaussianMixture(n_components=k, covariance_type=GMM_COVARIANCE_TYPE,
                         n_init=GMM_N_INIT, random_state=RANDOM_STATE, reg_covar=1e-6)
    labels = gm.fit_predict(X)
    sizes = np.bincount(labels, minlength=k)
    rec = {"K": k, "BIC": gm.bic(X), "AIC": gm.aic(X), "converged": bool(gm.converged_),
           "min_cluster_ratio": float(sizes.min() / len(labels)), "cluster_sizes": sizes.tolist()}
    if len(set(labels)) > 1:
        rec["silhouette"] = float(silhouette_score(X, labels))
        rec["calinski_harabasz"] = float(calinski_harabasz_score(X, labels))
        rec["davies_bouldin"] = float(davies_bouldin_score(X, labels))
    else:
        rec["silhouette"] = rec["calinski_harabasz"] = rec["davies_bouldin"] = np.nan
    ms_rows.append(rec)
    logger.info("K=%d BIC=%.1f AIC=%.1f sil=%.3f min_ratio=%.3f",
                k, rec["BIC"], rec["AIC"], rec["silhouette"], rec["min_cluster_ratio"])

gmm_model_selection = pd.DataFrame(ms_rows)
gmm_model_selection.to_csv(DIR_TABLE / "gmm_model_selection.csv", index=False, encoding="utf-8-sig")
gmm_model_selection''')

code(r'''import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")

# BIC / AIC
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(gmm_model_selection["K"], gmm_model_selection["BIC"], marker="o", label="BIC")
ax.plot(gmm_model_selection["K"], gmm_model_selection["AIC"], marker="s", label="AIC")
ax.set_xlabel("K"); ax.set_ylabel("score"); ax.set_title("GMM BIC / AIC"); ax.legend()
fig.tight_layout(); fig.savefig(DIR_FIG / "gmm_bic_aic.png", dpi=150); plt.show()

# silhouette
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(gmm_model_selection["K"], gmm_model_selection["silhouette"], marker="o", color="green")
ax.set_xlabel("K"); ax.set_ylabel("silhouette"); ax.set_title("GMM silhouette")
fig.tight_layout(); fig.savefig(DIR_FIG / "gmm_silhouette.png", dpi=150); plt.show()

# cluster size distribution at current BEST_K (preview)
_k = min(BEST_K, n_samples - 1)
prev = GaussianMixture(n_components=_k, covariance_type=GMM_COVARIANCE_TYPE,
                       n_init=GMM_N_INIT, random_state=RANDOM_STATE, reg_covar=1e-6).fit_predict(X)
vals, counts = np.unique(prev, return_counts=True)
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar([f"C{v + 1}" for v in vals], counts, color="steelblue")
ax.set_title(f"Cluster size distribution (preview, K={_k})"); ax.set_ylabel("count")
fig.tight_layout(); fig.savefig(DIR_FIG / "gmm_cluster_size_distribution.png", dpi=150); plt.show()''')

# ===================================================================
# 11. Cluster stability analysis
# ===================================================================
md(r'''## 11. Cluster stability analysis

セッション単位でサブサンプリングを繰り返し GMM を再学習し、参照モデルとの **Adjusted Rand Index**、
クラスタ中心のずれ（最適割当後の平均距離）、最小クラスタ比率の安定性を評価する。
Kごとの安定性・クラスタサイズの安定性・極端に不安定なクラスタの有無を確認する。
''')

code(r'''from sklearn.metrics import adjusted_rand_score
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

def mean_center_shift(ref_means, means):
    cost = cdist(ref_means, means)
    r, c = linear_sum_assignment(cost)
    return float(cost[r, c].mean())

uniq_sessions = list(cluster_df.groupby(["date", "session"]).groups.keys())
row_keys = list(zip(cluster_df["date"], cluster_df["session"]))
rng = np.random.RandomState(RANDOM_STATE)

stab_rows = []
for k in GMM_K_RANGE:
    if k >= n_samples:
        continue
    ref = GaussianMixture(n_components=k, covariance_type=GMM_COVARIANCE_TYPE,
                          n_init=10, random_state=RANDOM_STATE, reg_covar=1e-6).fit(X)
    ref_labels = ref.predict(X)
    aris, shifts, minratios = [], [], []
    for _ in range(STABILITY_N_REPEATS):
        n_take = min(len(uniq_sessions), max(1, int(round(len(uniq_sessions) * STABILITY_SUBSAMPLE_FRAC))))
        take_idx = rng.choice(len(uniq_sessions), size=n_take, replace=False)
        take = {uniq_sessions[i] for i in take_idx}
        mask = np.array([kk in take for kk in row_keys])
        Xi = X[mask]
        if len(Xi) < k + 2:
            continue
        gm = GaussianMixture(n_components=k, covariance_type=GMM_COVARIANCE_TYPE,
                             n_init=5, random_state=int(rng.randint(0, 1_000_000)), reg_covar=1e-6).fit(Xi)
        li = gm.predict(Xi)
        aris.append(adjusted_rand_score(ref_labels[mask], li))
        shifts.append(mean_center_shift(ref.means_, gm.means_))
        sizes = np.bincount(li, minlength=k)
        minratios.append(sizes.min() / len(li))
    stab_rows.append({
        "K": k,
        "mean_ARI": float(np.mean(aris)) if aris else np.nan,
        "std_ARI": float(np.std(aris)) if aris else np.nan,
        "mean_center_shift": float(np.mean(shifts)) if shifts else np.nan,
        "mean_min_cluster_ratio": float(np.mean(minratios)) if minratios else np.nan,
        "min_min_cluster_ratio": float(np.min(minratios)) if minratios else np.nan,
        "n_valid_repeats": len(aris),
    })
    logger.info("Stability K=%d mean_ARI=%.3f", k, stab_rows[-1]["mean_ARI"])

cluster_stability_report = pd.DataFrame(stab_rows)
cluster_stability_report.to_csv(DIR_TABLE / "cluster_stability_report.csv", index=False, encoding="utf-8-sig")
cluster_stability_report''')

# ===================================================================
# 12. Fit final GMM
# ===================================================================
md(r'''## 12. Fit final GMM

**モデル選択表（10章）と安定性レポート（11章）を確認した上で、3章の `BEST_K` を編集**し、
`FORCE_REFIT_GMM=True` にして本章以降を再実行してください。
最終GMMを学習し、各行に `L3_cluster`(C1..) / `L3_cluster_prob`(最大所属確率) / 各クラスタ所属確率を付与する。

**既定構成:** `USE_PCA=True` ＋ `BEST_K=5`（PCA(分散90%)→GMM。安定した5クラスタが得られる構成）。
生32特徴で安定なK=3に戻したい場合は `USE_PCA=False` ＋ `BEST_K=3` とし、`FORCE_REFIT_GMM=True` で再実行する。
GMMは（PCA使用時は）PCA空間で学習・保存し、`models/pca_l3.joblib` に変換器も保存する。`X` の次元が変わると自動で再学習される。
''')

code(r'''import joblib

model_path = DIR_MODEL / "gmm_l3_model.joblib"
if X.shape[0] <= BEST_K:
    raise RuntimeError(f"BEST_K={BEST_K} >= n_samples={X.shape[0]}. Reduce BEST_K.")

_refit = FORCE_REFIT_GMM or not model_path.exists()
if not _refit:
    final_gmm = joblib.load(model_path)
    if final_gmm.means_.shape[1] != X.shape[1]:
        logger.warning("Loaded GMM was trained on %d features but input now has %d (feature set changed) -> refitting.",
                       final_gmm.means_.shape[1], X.shape[1])
        _refit = True
    elif final_gmm.n_components != BEST_K:
        logger.warning("Loaded GMM K=%d != BEST_K=%d -> refitting with BEST_K.", final_gmm.n_components, BEST_K)
        _refit = True
    else:
        logger.info("Loaded existing GMM (K=%d). Set FORCE_REFIT_GMM=True to refit.", final_gmm.n_components)
if _refit:
    final_gmm = GaussianMixture(n_components=BEST_K, covariance_type=GMM_COVARIANCE_TYPE,
                                n_init=GMM_N_INIT, random_state=RANDOM_STATE, reg_covar=1e-6).fit(X)
    joblib.dump(final_gmm, model_path)
    logger.info("Fitted & saved final GMM (K=%d) on %s input", BEST_K, "PCA" if USE_PCA else "raw z")

# Persist the PCA transform (if used) so the clustering pipeline is fully reproducible.
pca_path = DIR_MODEL / "pca_l3.joblib"
if USE_PCA and pca is not None:
    joblib.dump(pca, pca_path)
elif pca_path.exists():
    pca_path.unlink()   # remove stale PCA model when running without PCA

K = final_gmm.n_components
probs = final_gmm.predict_proba(X)
labels = probs.argmax(axis=1)
cluster_df["L3_cluster"] = [f"C{l + 1}" for l in labels]
cluster_df["L3_cluster_prob"] = probs.max(axis=1)
for j in range(K):
    cluster_df[f"L3_cluster_prob_C{j + 1}"] = probs[:, j]

with open(DIR_MODEL / "feature_columns.json", "w", encoding="utf-8") as f:
    json.dump({"cluster_features": CLUSTER_FEATURES, "z_features": Z_FEATURES, "best_k": int(K),
               "use_pca": bool(USE_PCA), "pca_var": (PCA_VAR if USE_PCA else None),
               "n_pca_components": (int(X.shape[1]) if USE_PCA else None)},
              f, ensure_ascii=False, indent=2)

logger.info("Assigned clusters. sizes=%s", cluster_df["L3_cluster"].value_counts().to_dict())
cluster_df[["utterance_id", "listener", "L3_cluster", "L3_cluster_prob"]].head()''')

# ===================================================================
# 13. Cluster summary and naming support
# ===================================================================
md(r'''## 13. Cluster summary and naming support

Notebookは**自動命名しない**。`L3_NAME_MAP` は初期値 `未命名_Cx`。
`l3_cluster_summary_z.csv`（z特徴の傾向）とヒートマップ、`l3_cluster_representatives.csv`（各クラスタの代表例）を見て、
**人間が観測可能な行動名**（例: 「顔向き低下・静止型」「うなずき反応型」）を `L3_NAME_MAP` に記入し、本章を再実行してください。

代表例には元動画パス・start・end を含め、命名時に動画を目視確認できるようにする。
**代表例は人ごとの比較ができるよう、所属確率順に選びつつ「同一動画(date-session-listener)あたり最大
`REPRESENTATIVE_MAX_PER_VIDEO` 件」に制限**して、できるだけ多くの異なる参加者にまたがるようにしている。
''')

code(r'''# === Edit these names AFTER reviewing summaries & representatives, then re-run this cell. ===
# Use observable BEHAVIOR names (NOT psychological states like 不安/関心/納得).
L3_NAME_MAP = {f"C{j + 1}": f"未命名_C{j + 1}" for j in range(K)}
# Example after review:
# L3_NAME_MAP = {"C1": "顔向き低下・静止型", "C2": "うなずき反応型", ...}
print("L3_NAME_MAP (edit me):", L3_NAME_MAP)

cluster_df["L3_label"] = cluster_df["L3_cluster"].map(L3_NAME_MAP)

# ---- cluster summaries ----
summary_raw = cluster_df.groupby("L3_cluster")[CLUSTER_FEATURES].mean()
summary_raw.insert(0, "n", cluster_df.groupby("L3_cluster").size())
summary_raw = summary_raw.reset_index()
summary_raw.to_csv(DIR_TABLE / "l3_cluster_summary_raw.csv", index=False, encoding="utf-8-sig")

summary_z = cluster_df.groupby("L3_cluster")[Z_FEATURES].mean()
summary_z.insert(0, "n", cluster_df.groupby("L3_cluster").size())
summary_z = summary_z.reset_index()
summary_z.to_csv(DIR_TABLE / "l3_cluster_summary_z.csv", index=False, encoding="utf-8-sig")

# ---- heatmap of mean z-features (now includes seg + pw_ + ctr_ columns) ----
hm = summary_z.set_index("L3_cluster")[Z_FEATURES]
fig, ax = plt.subplots(figsize=(max(12, 0.7 * len(Z_FEATURES)), 1.5 + 0.7 * K))
sns.heatmap(hm, annot=True, fmt=".2f", center=0, cmap="RdBu_r", ax=ax)
ax.set_title("Cluster mean z-features (basis for behavioral naming)")
fig.tight_layout(); fig.savefig(DIR_FIG / "cluster_summary_heatmap.png", dpi=150); plt.show()

# ---- representatives: high-prob BUT diversified across people/videos ----
# Pure top-N by probability tends to return the same prototypical person repeatedly,
# which prevents comparing a cluster ACROSS different participants. We therefore pick
# in probability order while capping how many come from the same video
# (date-session-listener), so the representatives span as many distinct people as possible.
rep_cols = (["date", "session", "utterance_id", "speaker", "listener", "start", "end", "duration",
             "text", "L2_to_listener", "video_path", "L3_cluster", "L3_label", "L3_cluster_prob"]
            + CLUSTER_FEATURES + PW_META_FEATURES + Z_FEATURES)

def select_diverse_representatives(sub, n, max_per_video):
    sub = sub.sort_values("L3_cluster_prob", ascending=False)
    counts, keep = {}, []
    # pass 1: take highest-prob rows while respecting the per-video cap
    for idx, vp in zip(sub.index, sub["video_path"]):
        if counts.get(vp, 0) < max_per_video:
            keep.append(idx); counts[vp] = counts.get(vp, 0) + 1
        if len(keep) >= n:
            break
    # pass 2: if a cluster has fewer distinct videos than n, fill remaining by prob
    if len(keep) < n:
        for idx in sub.index:
            if idx not in keep:
                keep.append(idx)
                if len(keep) >= n:
                    break
    return sub.loc[keep]

reps = [select_diverse_representatives(cluster_df[cluster_df["L3_cluster"] == c],
                                       N_REPRESENTATIVES, REPRESENTATIVE_MAX_PER_VIDEO)[rep_cols]
        for c in sorted(cluster_df["L3_cluster"].unique())]
representatives = pd.concat(reps, ignore_index=True)
representatives.to_csv(DIR_TABLE / "l3_cluster_representatives.csv", index=False, encoding="utf-8-sig")
for c, g in representatives.groupby("L3_cluster"):
    logger.info("  %s representatives span %d distinct videos/people", c, g["video_path"].nunique())
logger.info("Saved cluster summaries & %d representatives", len(representatives))
summary_z''')

# ===================================================================
# 14. L3 mapping output
# ===================================================================
md(r'''## 14. L3 mapping output

各発話区間 × 各聞き手へ L3 クラスタを割り当てた `l3_mapping.csv`（縦持ち）と、
発話区間ごとに4人を横並びにした `l3_mapping_wide.csv` を作成する。
除外行は `L3_cluster=NaN`、発話者本人の列は明示的に `"SPEAKER"` を入れる。
''')

code(r'''assign_cols = (["utterance_id", "listener", "L3_cluster", "L3_label", "L3_cluster_prob"]
               + [f"L3_cluster_prob_C{j + 1}" for j in range(K)])
mapping = l3_z.merge(cluster_df[assign_cols], on=["utterance_id", "listener"], how="left")

map_cols = (["date", "session", "utterance_id", "speaker", "listener", "start", "end", "duration",
             "text", "L2_to_listener", "L3_cluster", "L3_label", "L3_cluster_prob",
             "excluded_from_clustering", "exclusion_reason"] + CLUSTER_FEATURES + PW_META_FEATURES + Z_FEATURES)
l3_mapping = mapping[map_cols].copy()
# excluded rows have no merged cluster -> ensure NaN (already NaN from left-merge)
l3_mapping.to_csv(DIR_TABLE / "l3_mapping.csv", index=False, encoding="utf-8-sig")

# ---- wide format ----
wide_rows = []
for (d, s, uid), g in l3_mapping.groupby(["date", "session", "utterance_id"]):
    spk = g["speaker"].iloc[0]
    row = {"date": d, "session": s, "utterance_id": uid, "speaker": spk,
           "start": g["start"].iloc[0], "end": g["end"].iloc[0], "text": g["text"].iloc[0]}
    for p in PERSONS:
        if p == spk:
            row[f"{p}_L3_cluster"] = "SPEAKER"
            row[f"{p}_L3_label"] = "SPEAKER"
        else:
            gp = g[g["listener"] == p]
            if len(gp):
                row[f"{p}_L3_cluster"] = gp["L3_cluster"].iloc[0]
                row[f"{p}_L3_label"] = gp["L3_label"].iloc[0]
            else:
                row[f"{p}_L3_cluster"] = np.nan
                row[f"{p}_L3_label"] = np.nan
    wide_rows.append(row)
l3_mapping_wide = pd.DataFrame(wide_rows)
l3_mapping_wide.to_csv(DIR_TABLE / "l3_mapping_wide.csv", index=False, encoding="utf-8-sig")
logger.info("Saved l3_mapping.csv (%d rows) & l3_mapping_wide.csv (%d rows)",
            len(l3_mapping), len(l3_mapping_wide))
l3_mapping_wide.head()''')

# ===================================================================
# 15. L2 x L3 analysis
# ===================================================================
md(r'''## 15. L2 × L3 analysis

L2機能ラベル（`unknown` を含む）ごとにどのL3行動クラスタが出やすいかなど、各種分布を集計する。
クラスタが付与された（除外されていない）行のみを対象とする。
''')

code(r'''clustered = l3_mapping[(~l3_mapping["excluded_from_clustering"]) & l3_mapping["L3_cluster"].notna()].copy()

# 1) L2 -> L3
l2_l3 = pd.crosstab(clustered["L2_to_listener"], clustered["L3_cluster"], normalize="index")
l2_l3.to_csv(DIR_TABLE / "l2_l3_distribution.csv", encoding="utf-8-sig")

# 2) session -> L3
clustered["ds"] = clustered["date"].astype(str) + "_" + clustered["session"].astype(str)
session_l3 = pd.crosstab(clustered["ds"], clustered["L3_cluster"], normalize="index")
session_l3.to_csv(DIR_TABLE / "session_l3_distribution.csv", encoding="utf-8-sig")

# 3) participant -> L3
clustered["dsl"] = clustered["ds"] + "_" + clustered["listener"].astype(str)
participant_l3 = pd.crosstab(clustered["dsl"], clustered["L3_cluster"], normalize="index")
participant_l3.to_csv(DIR_TABLE / "participant_l3_distribution.csv", encoding="utf-8-sig")

# 4) date/theme -> L3
date_l3 = pd.crosstab(clustered["date"], clustered["L3_cluster"], normalize="index")
date_l3.to_csv(DIR_TABLE / "theme_or_date_l3_distribution.csv", encoding="utf-8-sig")

# ---- figures ----
for tbl, name, title in [(l2_l3, "l2_l3_distribution", "L2 -> L3 distribution"),
                         (session_l3, "session_l3_distribution", "Session L3 distribution"),
                         (participant_l3, "participant_l3_distribution", "Participant L3 distribution")]:
    fig, ax = plt.subplots(figsize=(1.2 * (K + 2), max(3, 0.4 * len(tbl))))
    sns.heatmap(tbl, annot=True, fmt=".2f", cmap="viridis", ax=ax)
    ax.set_title(title)
    fig.tight_layout(); fig.savefig(DIR_FIG / f"{name}.png", dpi=150); plt.show()

l2_l3''')

# ===================================================================
# 16. Save outputs and config
# ===================================================================
md(r'''## 16. Save outputs and config

全設定値を `l3_config.json` に保存し、生成された主要ファイル一覧を表示する。
''')

code(r'''config = {
    "DEBUG": DEBUG, "RANDOM_STATE": RANDOM_STATE, "SAMPLE_FPS": SAMPLE_FPS,
    "DEBUG_MAX_SESSIONS": DEBUG_MAX_SESSIONS,
    "DEBUG_MAX_UTTERANCES_PER_SESSION": DEBUG_MAX_UTTERANCES_PER_SESSION,
    "DEBUG_VIDEO_MAX_SECONDS": DEBUG_VIDEO_MAX_SECONDS,
    "YAW_SIDE_THRESHOLD": YAW_SIDE_THRESHOLD, "PITCH_DOWN_THRESHOLD": PITCH_DOWN_THRESHOLD,
    "DOWN_SIGN": DOWN_SIGN,
    "PEAK_MIN_DISTANCE_SEC": PEAK_MIN_DISTANCE_SEC, "PEAK_PROMINENCE_STD": PEAK_PROMINENCE_STD,
    "PEAK_MIN_AMPLITUDE_DEG": PEAK_MIN_AMPLITUDE_DEG,
    "SMILE_THRESHOLD": SMILE_THRESHOLD, "BODY_STILL_THRESHOLD": BODY_STILL_THRESHOLD,
    "MIN_SEGMENT_SEC": MIN_SEGMENT_SEC, "QC_MIN_VALID_FACE_RATIO": QC_MIN_VALID_FACE_RATIO,
    "QC_MIN_FRAMES": QC_MIN_FRAMES,
    "PEAK_WINDOW_SEC": PEAK_WINDOW_SEC, "PEAK_WINDOW_STEP_SEC": PEAK_WINDOW_STEP_SEC,
    "FROWN_THRESHOLD": FROWN_THRESHOLD, "LIP_PRESS_THRESHOLD": LIP_PRESS_THRESHOLD,
    "LEAN_BACK_THRESHOLD": LEAN_BACK_THRESHOLD, "LEAN_BACK_SIGN": LEAN_BACK_SIGN,
    "SEG_FEATURES": SEG_FEATURES, "PW_FEATURES": PW_FEATURES, "CTR_FEATURES": CTR_FEATURES,
    "PW_META_FEATURES": PW_META_FEATURES,
    "GMM_COVARIANCE_TYPE": GMM_COVARIANCE_TYPE, "GMM_N_INIT": GMM_N_INIT,
    "GMM_K_RANGE": GMM_K_RANGE, "BEST_K": int(BEST_K),
    "USE_PCA": bool(USE_PCA), "PCA_VAR": PCA_VAR,
    "n_pca_components": (int(X.shape[1]) if USE_PCA else None),
    "STABILITY_N_REPEATS": STABILITY_N_REPEATS, "STABILITY_SUBSAMPLE_FRAC": STABILITY_SUBSAMPLE_FRAC,
    "N_REPRESENTATIVES": N_REPRESENTATIVES, "REPRESENTATIVE_MAX_PER_VIDEO": REPRESENTATIVE_MAX_PER_VIDEO,
    "CLUSTER_FEATURES": CLUSTER_FEATURES, "Z_FEATURES": Z_FEATURES,
    "L3_NAME_MAP": L3_NAME_MAP,
    "FORCE": {"REEXTRACT": FORCE_REEXTRACT, "REAGGREGATE": FORCE_REAGGREGATE,
              "RESTANDARDIZE": FORCE_RESTANDARDIZE, "REFIT_GMM": FORCE_REFIT_GMM},
    "library_versions": version_info, "gpu_info": gpu_info,
    "n_valid_sessions": len(valid_sessions),
    "n_feature_rows": int(len(l3_feature_table)),
    "n_clustered_rows": int(len(cluster_df)),
    "timestamp": datetime.now().isoformat(),
}
with open(DIR_CONFIG / "l3_config.json", "w", encoding="utf-8") as f:
    json.dump(config, f, ensure_ascii=False, indent=2)
logger.info("Saved l3_config.json")

print("\n=== Generated outputs under", OUTPUT_ROOT.name, "===")
for sub in [DIR_TABLE, DIR_FIG, DIR_MODEL, DIR_CONFIG, DIR_LOG]:
    print(f"\n[{sub.name}]")
    for p in sorted(sub.glob("*")):
        print("   -", p.relative_to(OUTPUT_ROOT))
print(f"\n[cache_frame_features] {len(list(DIR_CACHE.glob('*.parquet')))} parquet file(s)")''')

# ===================================================================
# 17. Interpretation notes
# ===================================================================
md(r'''## 17. Interpretation notes — 実行手順・出力の意味・命名手順

### 実行手順
1. CUDA対応の `torch` を導入済みの環境（GPU必須）で本Notebookを開く。
2. 上から順にセルを実行する。GPUが無ければ2章で停止する。
3. **10章のモデル選択表・図**（`gmm_model_selection.csv`, `gmm_bic_aic.png`, `gmm_silhouette.png`）と
   **11章の安定性**（`cluster_stability_report.csv`）を確認する。
4. 妥当な K を決め、**3章の `BEST_K` を編集** → `FORCE_REFIT_GMM=True` にして12章以降を再実行。
5. **13章の `l3_cluster_summary_z.csv` とヒートマップ・`l3_cluster_representatives.csv`** を見て
   `L3_NAME_MAP` に**行動名**を記入し13章を再実行。
6. 16章で `l3_config.json` と出力一覧を保存。

### 入力ファイル配置
```
project_root/
├─ L3_implementation.ipynb
├─ data/<date>/<session>/{date}_session{n}_{A,B,C,D}.mp4 + *_script_classified.csv
└─ outputs_l3(_debug)/
```

### 主要出力の意味
- `tables/l3_cluster_summary_z.csv` — 各クラスタの特徴傾向（**人間が行動名を付けるための表**）。
- `tables/l3_cluster_representatives.csv` — 各クラスタの代表例（**動画確認用**: video_path/start/end 付き）。
- `tables/l3_mapping.csv` — 各発話区間 × 各聞き手の L3 割当（縦持ち）。
- `tables/l3_mapping_wide.csv` — 発話区間ごとに4人を横並び（発話者は `SPEAKER`）。
- `tables/l2_l3_distribution.csv` — L2機能ごとに出やすいL3行動。
- `tables/cluster_stability_report.csv` — クラスタの安定性。

### クラスタ命名の手順
1. `l3_cluster_summary_z.csv` / ヒートマップで各クラスタの相対的な特徴（顔向き・うなずき・静止など）を読む。
2. `l3_cluster_representatives.csv` の各代表例について、`video_path` を `start`〜`end` の区間で目視確認する。
3. 心理状態名ではなく**観測可能な行動名**（例「顔向き低下・静止型」「うなずき反応型」）を `L3_NAME_MAP` に記入。
4. 13章を再実行して `L3_label` を更新。命名は全セッション共通辞書として一度だけ行う。

### 代表例動画の確認方法
代表例行の `video_path` の動画を開き、`start`（秒）〜`end`（秒）を再生する。
聞き手（`listener`）の非言語行動を観察して命名根拠とする。

### 次に人間が確認すべき点
- **所属確率 `L3_cluster_prob` が低い行**は既存クラスタで説明しにくい可能性 → 重点確認。
- `cluster_stability_report.csv` の `mean_ARI` が低い / 最小クラスタ比率が極端に小さい K は再検討。
- 顔/姿勢検出率が低いセッション（`l3_quality_report.csv`）は閾値や撮影条件を再確認。
- `DOWN_SIGN` の符号が環境と一致しているか（down_ratio の妥当性）を確認。
''')


# -------------------- build notebook json --------------------
def to_source(text):
    return text.splitlines(keepends=True)

nb = {
    "cells": [],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
for i, (kind, content) in enumerate(CELLS):
    cid = f"cell{i:02d}"
    if kind == "md":
        nb["cells"].append({"cell_type": "markdown", "id": cid, "metadata": {}, "source": to_source(content)})
    else:
        nb["cells"].append({"cell_type": "code", "id": cid, "metadata": {}, "execution_count": None,
                            "outputs": [], "source": to_source(content)})

out = Path("L3_implementation.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Wrote {out} with {len(nb['cells'])} cells "
      f"({sum(1 for k,_ in CELLS if k=='code')} code, {sum(1 for k,_ in CELLS if k=='md')} markdown)")
