#!/usr/bin/env python3
"""
Align an existing transcript CSV to an audio file with stable-ts, using
speaker-block start/end boundaries already written in the CSV.

Input CSV columns expected:
    speaker,text,start,end,userA,userB,userC,userD

Expected boundary format:
    - For each contiguous speaker block, the first row has start.
    - The last row of that same block has end.
    - Rows inside the block can have blank start/end.

Output CSV columns:
    speaker,start,end,text,userA,userB,userC,userD

Example:
    python align_transcript_csv_by_blocks.py \
      --audio audio.wav \
      --input-csv 20251125_session1_script_classified.csv \
      --output-csv aligned.csv \
      --model large-v3 \
      --language ja \
      --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

INPUT_REQUIRED_COLUMNS = ["speaker", "text", "start", "end", "userA", "userB", "userC", "userD"]
OUTPUT_COLUMNS = ["speaker", "start", "end", "text", "userA", "userB", "userC", "userD"]

_IGNORE_CHARS_RE = re.compile(
    r"[\s\u3000\n\r\t"
    r"、。，．,.!?！？"
    r"『』「」\"'“”‘’"
    r"（）()［］\[\]【】{}<>〈〉《》"
    r"：:；;・…〜~\-—–_]"
)


@dataclass
class SpeakerBlock:
    block_id: int
    speaker: str
    row_indices: list[int]
    start: float
    end: float


@dataclass
class TimedUnit:
    text: str
    start: float
    end: float

    @property
    def norm(self) -> str:
        return normalize_text(self.text)


def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    if isinstance(text, float) and math.isnan(text):
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = _IGNORE_CHARS_RE.sub("", s)
    return s.lower()


def is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip() == ""


def parse_time_to_seconds(value: Any) -> float | None:
    """Parse 17.1, 00:17.1, 01:15.6, or 01:02:03.4 into seconds."""
    if is_blank(value):
        return None
    s = str(value).strip()
    try:
        return float(s)
    except ValueError:
        pass

    parts = s.split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"Invalid time value: {value!r}") from exc

    if len(nums) == 2:
        minutes, seconds = nums
        return minutes * 60 + seconds
    if len(nums) == 3:
        hours, minutes, seconds = nums
        return hours * 3600 + minutes * 60 + seconds
    raise ValueError(f"Invalid time value: {value!r}")


def format_seconds(seconds: float | None, ndigits: int = 3) -> str:
    if seconds is None:
        return ""
    return f"{float(seconds):.{ndigits}f}"


def read_input_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in INPUT_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Input CSV is missing required columns: {missing}. "
            f"Expected: {INPUT_REQUIRED_COLUMNS}"
        )
    df = df[INPUT_REQUIRED_COLUMNS].copy()
    df["speaker"] = df["speaker"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    return df


def build_speaker_blocks(df: pd.DataFrame) -> list[SpeakerBlock]:
    """Build contiguous blocks split when speaker changes."""
    blocks: list[SpeakerBlock] = []
    if df.empty:
        return blocks

    current_indices = [df.index[0]]
    current_speaker = str(df.loc[df.index[0], "speaker"])

    for idx in df.index[1:]:
        speaker = str(df.loc[idx, "speaker"])
        if speaker == current_speaker:
            current_indices.append(idx)
        else:
            blocks.append(_make_block(df, len(blocks), current_speaker, current_indices))
            current_speaker = speaker
            current_indices = [idx]

    blocks.append(_make_block(df, len(blocks), current_speaker, current_indices))
    return blocks


def _make_block(df: pd.DataFrame, block_id: int, speaker: str, indices: list[int]) -> SpeakerBlock:
    start_candidates = []
    end_candidates = []
    for idx in indices:
        st = parse_time_to_seconds(df.loc[idx, "start"])
        en = parse_time_to_seconds(df.loc[idx, "end"])
        if st is not None:
            start_candidates.append((idx, st))
        if en is not None:
            end_candidates.append((idx, en))

    if not start_candidates or not end_candidates:
        raise ValueError(
            f"Speaker block {block_id} ({speaker}, rows {indices[0]}-{indices[-1]}) needs "
            "at least one start and one end value. Put start on the first row and end on the last row of the block."
        )

    start_idx, start = start_candidates[0]
    end_idx, end = end_candidates[-1]
    if end <= start:
        raise ValueError(
            f"Speaker block {block_id} ({speaker}, rows {indices[0]}-{indices[-1]}) has end <= start: "
            f"start={start}, end={end}"
        )

    if start_idx != indices[0] or end_idx != indices[-1]:
        print(
            f"Warning: block {block_id} ({speaker}) uses start from row {start_idx} and end from row {end_idx}. "
            f"Recommended: start row {indices[0]}, end row {indices[-1]}."
        )

    return SpeakerBlock(block_id=block_id, speaker=speaker, row_indices=indices, start=start, end=end)


def load_stable_model(model_name: str, device: str | None):
    try:
        import stable_whisper
    except ImportError as exc:
        raise SystemExit(
            "stable-ts is not installed. Install it with:\n"
            "  pip install -U stable-ts\n"
            "You also need ffmpeg available on PATH."
        ) from exc

    if device:
        return stable_whisper.load_model(model_name, device=device)
    return stable_whisper.load_model(model_name)


def ffmpeg_extract_audio(audio: Path, start: float, end: float, out_wav: Path) -> None:
    duration = max(0.01, end - start)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(audio),
        "-ac",
        "1",
        "-ar",
        "16000",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True)


def result_to_dict(result: Any) -> dict[str, Any]:
    if hasattr(result, "to_dict"):
        return result.to_dict()
    if hasattr(result, "json"):
        return json.loads(result.json())
    if isinstance(result, dict):
        return result
    raise TypeError(f"Unsupported stable-ts result type: {type(result)!r}")


def extract_timed_units(result_dict: dict[str, Any]) -> list[TimedUnit]:
    units: list[TimedUnit] = []

    for seg in result_dict.get("segments", []):
        for w in seg.get("words", []) or []:
            text = w.get("word") or w.get("text") or ""
            start = w.get("start")
            end = w.get("end")
            if text and start is not None and end is not None and normalize_text(text):
                units.append(TimedUnit(str(text), float(start), float(end)))

    if units:
        return units

    for seg in result_dict.get("segments", []):
        text = seg.get("text") or ""
        start = seg.get("start")
        end = seg.get("end")
        if text and start is not None and end is not None and normalize_text(text):
            units.append(TimedUnit(str(text), float(start), float(end)))

    return units


def build_char_timeline(units: Iterable[TimedUnit]) -> tuple[str, list[tuple[int, int, float, float]]]:
    parts: list[str] = []
    spans: list[tuple[int, int, float, float]] = []
    cursor = 0

    for unit in units:
        n = unit.norm
        if not n:
            continue
        c0 = cursor
        c1 = cursor + len(n)
        parts.append(n)
        spans.append((c0, c1, unit.start, unit.end))
        cursor = c1

    return "".join(parts), spans


def time_at_char(spans: list[tuple[int, int, float, float]], char_idx: int, side: str) -> float | None:
    if not spans:
        return None

    if char_idx <= spans[0][0]:
        return spans[0][2]
    if char_idx >= spans[-1][1]:
        return spans[-1][3]

    for c0, c1, t0, t1 in spans:
        if c0 <= char_idx <= c1:
            if c1 == c0:
                return t0 if side == "start" else t1
            ratio = (char_idx - c0) / (c1 - c0)
            return t0 + ratio * (t1 - t0)

    for i in range(len(spans) - 1):
        _, c1, _, t1 = spans[i]
        c2, _, t2, _ = spans[i + 1]
        if c1 < char_idx < c2:
            return t1 if side == "start" else t2

    return None


def proportional_row_times(row_texts: list[str], block_start: float, block_end: float) -> list[tuple[float, float]]:
    lengths = [max(1, len(normalize_text(t))) for t in row_texts]
    total = sum(lengths)
    duration = block_end - block_start
    times = []
    cursor = block_start
    for i, length in enumerate(lengths):
        if i == len(lengths) - 1:
            nxt = block_end
        else:
            nxt = block_start + duration * (sum(lengths[: i + 1]) / total)
        times.append((cursor, nxt))
        cursor = nxt
    return times


def map_block_rows_to_times(
    row_texts: list[str],
    block_start: float,
    block_end: float,
    aligned_norm: str,
    spans: list[tuple[int, int, float, float]],
    fallback: str,
) -> list[tuple[float, float, str]]:
    if not spans or not aligned_norm:
        if fallback == "proportional":
            return [(s, e, "proportional_no_alignment") for s, e in proportional_row_times(row_texts, block_start, block_end)]
        raise RuntimeError("No timed units were found in stable-ts result for this block.")

    rows_out: list[tuple[float, float, str]] = []
    search_pos = 0

    for row_text in row_texts:
        target = normalize_text(row_text)
        if not target:
            rows_out.append((block_start, block_start, "empty"))
            continue

        found = aligned_norm.find(target, search_pos)
        if found == -1:
            if fallback != "proportional":
                raise RuntimeError(f"Could not match row text in aligned result: {row_text[:80]!r}")
            found = search_pos
            note = "approx"
        else:
            note = "exact"

        start_char = found
        end_char = min(found + len(target), len(aligned_norm))
        local_start = time_at_char(spans, start_char, "start")
        local_end = time_at_char(spans, end_char, "end")
        search_pos = end_char

        if local_start is None or local_end is None or local_end < local_start:
            if fallback != "proportional":
                raise RuntimeError(f"Could not assign timestamp for row text: {row_text[:80]!r}")
            rows_out.append((math.nan, math.nan, "needs_proportional"))
        else:
            rows_out.append((block_start + local_start, block_start + local_end, note))

    if any(math.isnan(s) or math.isnan(e) for s, e, _ in rows_out):
        prop = proportional_row_times(row_texts, block_start, block_end)
        rows_out = [
            (ps, pe, "proportional_fallback") if math.isnan(s) or math.isnan(e) else (s, e, note)
            for (s, e, note), (ps, pe) in zip(rows_out, prop)
        ]

    # Keep every row inside the manually provided block, and force exact block boundaries.
    clipped: list[tuple[float, float, str]] = []
    for i, (s, e, note) in enumerate(rows_out):
        s = max(block_start, min(float(s), block_end))
        e = max(block_start, min(float(e), block_end))
        if i == 0:
            s = block_start
        if i == len(rows_out) - 1:
            e = block_end
        if e < s:
            e = s
        clipped.append((s, e, note))
    return clipped


def align_block(model: Any, wav_path: Path, transcript: str, language: str) -> dict[str, Any]:
    result = model.align(str(wav_path), transcript, language=language)
    return result_to_dict(result)


def align_csv_by_blocks(
    audio: Path,
    input_csv: Path,
    output_csv: Path,
    model_name: str,
    language: str,
    device: str | None,
    debug_json: Path | None,
    temp_dir: Path | None,
    keep_temp: bool,
    fallback: str,
    ndigits: int,
    model: Any = None,
) -> None:
    df = read_input_csv(input_csv)
    blocks = build_speaker_blocks(df)
    print(f"Found {len(blocks)} speaker blocks.")

    if model is None:
        model = load_stable_model(model_name, device)
    out_df = df.copy()
    debug_payload: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(dir=temp_dir) as td:
        workdir = Path(td)

        for block in blocks:
            row_texts = [str(df.loc[idx, "text"]) for idx in block.row_indices]
            transcript = "\n".join(row_texts)
            wav_path = workdir / f"block_{block.block_id:03d}_{block.speaker}.wav"

            print(
                f"Aligning block {block.block_id + 1}/{len(blocks)}: "
                f"{block.speaker} {block.start:.3f}-{block.end:.3f}s, rows {block.row_indices[0]}-{block.row_indices[-1]}"
            )

            ffmpeg_extract_audio(audio, block.start, block.end, wav_path)

            try:
                result_dict = align_block(model, wav_path, transcript, language)
                units = extract_timed_units(result_dict)
                aligned_norm, spans = build_char_timeline(units)
                row_times = map_block_rows_to_times(
                    row_texts=row_texts,
                    block_start=block.start,
                    block_end=block.end,
                    aligned_norm=aligned_norm,
                    spans=spans,
                    fallback=fallback,
                )
                status = "aligned"
            except Exception as exc:
                if fallback != "proportional":
                    raise
                print(f"Warning: block {block.block_id} alignment failed; using proportional fallback. Reason: {exc}")
                result_dict = {"error": str(exc)}
                row_times = [(s, e, "proportional_block_error") for s, e in proportional_row_times(row_texts, block.start, block.end)]
                row_times[0] = (block.start, row_times[0][1], row_times[0][2])
                row_times[-1] = (row_times[-1][0], block.end, row_times[-1][2])
                status = "proportional_fallback"

            for idx, (s, e, note) in zip(block.row_indices, row_times):
                out_df.loc[idx, "start"] = format_seconds(s, ndigits)
                out_df.loc[idx, "end"] = format_seconds(e, ndigits)

            if debug_json:
                debug_payload.append(
                    {
                        "block_id": block.block_id,
                        "speaker": block.speaker,
                        "rows": [int(i) for i in block.row_indices],
                        "start": block.start,
                        "end": block.end,
                        "status": status,
                        "row_times": [
                            {
                                "row": int(idx),
                                "start": format_seconds(s, ndigits),
                                "end": format_seconds(e, ndigits),
                                "match": note,
                            }
                            for idx, (s, e, note) in zip(block.row_indices, row_times)
                        ],
                        "stable_ts_result": result_dict,
                    }
                )

            if keep_temp:
                saved = Path.cwd() / wav_path.name
                os.replace(wav_path, saved)
                print(f"Saved temporary block audio: {saved}")

    out_df = out_df[OUTPUT_COLUMNS]
    out_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"Wrote: {output_csv}")

    if debug_json:
        debug_json.write_text(json.dumps(debug_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote debug JSON: {debug_json}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fill transcript CSV start/end times with stable-ts using manually provided speaker-block boundaries."
    )
    parser.add_argument("--audio", required=True, type=Path, help="Input audio path, e.g. audio.wav/mp3/m4a")
    parser.add_argument("--input-csv", required=True, type=Path, help="Input CSV path")
    parser.add_argument("--output-csv", required=True, type=Path, help="Output CSV path")
    parser.add_argument("--model", default="large-v3", help="Whisper model name. Default: large-v3")
    parser.add_argument("--language", default="ja", help="Language code. Default: ja")
    parser.add_argument("--device", default=None, help="Optional device, e.g. cuda or cpu")
    parser.add_argument("--debug-json", default=None, type=Path, help="Optional path to save per-block debug result JSON")
    parser.add_argument("--temp-dir", default=None, type=Path, help="Optional temporary directory for sliced block audio")
    parser.add_argument("--keep-temp", action="store_true", help="Keep sliced block wav files in the current directory")
    parser.add_argument(
        "--fallback",
        choices=["proportional", "error"],
        default="proportional",
        help="Fallback if a row cannot be matched. Default: proportional",
    )
    parser.add_argument("--ndigits", type=int, default=3, help="Decimal places for output seconds. Default: 3")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    align_csv_by_blocks(
        audio=args.audio,
        input_csv=args.input_csv,
        output_csv=args.output_csv,
        model_name=args.model,
        language=args.language,
        device=args.device,
        debug_json=args.debug_json,
        temp_dir=args.temp_dir,
        keep_temp=args.keep_temp,
        fallback=args.fallback,
        ndigits=args.ndigits,
    )


if __name__ == "__main__":
    main()
