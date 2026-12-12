#!/usr/bin/env python3
"""CLI: transcribe an audio file to a sibling .txt via faster-whisper."""

import argparse
import sys
from pathlib import Path

from faster_whisper import WhisperModel
from tqdm import tqdm


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:d}:{s:02d}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Transcribe an audio file. Writes <filename>.txt next to the input."
    )
    parser.add_argument("audio", type=Path, help="Path to the audio file")
    parser.add_argument(
        "--model",
        default="base",
        help="Whisper model: tiny, base, small, medium, large-v3, turbo. Default: base",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Language code (e.g. ru, en). Auto-detect if omitted.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=("cpu", "cuda", "auto"),
        help="Inference device. Default: cpu",
    )
    args = parser.parse_args()

    audio = args.audio.resolve()
    if not audio.is_file():
        print(f"Error: file not found: {audio}", file=sys.stderr)
        return 1

    # interview.mp3 → interview.mp3.txt (same folder)
    out = audio.with_name(audio.name + ".txt")

    device = args.device
    if device == "auto":
        device = "cuda"
    compute_type = "float16" if device == "cuda" else "int8"

    print(f"Loading model '{args.model}' ({device}, {compute_type})...")
    try:
        model = WhisperModel(args.model, device=device, compute_type=compute_type)
    except Exception:
        if device != "cpu":
            print("GPU load failed, falling back to CPU int8...", file=sys.stderr)
            model = WhisperModel(args.model, device="cpu", compute_type="int8")
        else:
            raise

    print(f"Transcribing {audio.name}...")
    segments, info = model.transcribe(
        str(audio),
        language=args.language,
        vad_filter=True,
        beam_size=5,
    )
    print(
        f"Detected language: {info.language} "
        f"({info.language_probability:.2f}), "
        f"duration {format_duration(info.duration)}"
    )

    total = max(float(info.duration), 0.001)
    lines = []
    last_end = 0.0
    with tqdm(
        total=total,
        unit="s",
        desc="Progress",
        bar_format=(
            "{desc}: {percentage:3.0f}%|{bar}| "
            "{n:.0f}/{total:.0f}s [{elapsed}<{remaining}]"
        ),
    ) as pbar:
        for segment in segments:
            text = (segment.text or "").strip()
            if text:
                lines.append(text)
            end = float(segment.end or 0.0)
            if end > last_end:
                pbar.update(end - last_end)
                last_end = end
        if last_end < total:
            pbar.update(total - last_end)

    out.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
