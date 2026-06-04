from pathlib import Path, PureWindowsPath
import subprocess
import pandas as pd


CSV_PATH = Path("outputs_l3") / "tables" / "l3_cluster_representatives.csv"
OUT_DIR = Path("mvout")

OUT_DIR.mkdir(exist_ok=True)


def to_local_video_path(video_path: str) -> Path:
    """
    l3.csv 内の Windows パス:
        D:\\labv2\\L3\\data\\20220117\\session01\\20220117_session1_A.mp4

    を、現在の作業ディレクトリ配下の:
        data/20220117/session01/20220117_session1_A.mp4

    に変換する。
    """
    p = PureWindowsPath(str(video_path))

    parts = p.parts
    if "data" not in parts:
        raise ValueError(f"'data' が video_path に含まれていません: {video_path}")

    data_index = parts.index("data")
    return Path(*parts[data_index:])


def make_output_name(video_path: Path, utterance_id: str) -> str:
    """
    例:
        video_path.name = 20220117_session1_A.mp4
        utterance_id = U0003

    出力:
        20220117_session1_U0003.mp4
    """
    stem = video_path.stem

    # 末尾の _A, _B, _C, _D を取り除く
    base = stem.rsplit("_", 1)[0]

    return f"{base}_{utterance_id}.mp4"


df = pd.read_csv(CSV_PATH)

required_columns = {"video_path", "start", "end", "utterance_id"}
missing = required_columns - set(df.columns)

if missing:
    raise ValueError(f"CSV に必要な列がありません: {missing}")

for idx, row in df.iterrows():
    video_path = to_local_video_path(row["video_path"])
    start = float(row["start"])
    end = float(row["end"])
    utterance_id = str(row["utterance_id"])

    if end <= start:
        print(f"[SKIP] row {idx}: end <= start ({start} - {end})")
        continue

    if not video_path.exists():
        print(f"[SKIP] row {idx}: 動画が見つかりません: {video_path}")
        continue

    duration = end - start

    out_name = make_output_name(video_path, utterance_id)
    out_path = OUT_DIR / out_name

    cmd = [
        "ffmpeg",
        "-y",
        "-ss", str(start),
        "-i", str(video_path),
        "-t", str(duration),
        "-c:v", "libx264",
        "-c:a", "aac",
        "-movflags", "+faststart",
        str(out_path),
    ]

    print(f"[RUN] {video_path}  {start:.2f}-{end:.2f} -> {out_path}")

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    if result.returncode != 0:
        print(f"[ERROR] row {idx}: {video_path}")
        print(result.stderr)
    else:
        print(f"[OK] {out_path}")