#!/usr/bin/env python3
"""CLI: transcribe audio/video to a sibling .txt via faster-whisper."""

import argparse
import os
import sys
from pathlib import Path

import av
import ctranslate2
import numpy as np
from faster_whisper import BatchedInferencePipeline, WhisperModel

# Audio + common video containers (PyAV reads the first audio stream).
SUPPORTED_EXTENSIONS = frozenset(
    {
        ".aac",
        ".aif",
        ".aiff",
        ".flac",
        ".m4a",
        ".mp3",
        ".ogg",
        ".opus",
        ".wav",
        ".wma",
        ".webm",
        ".mp4",
        ".mov",
        ".avi",
        ".mkv",
        ".m4v",
    }
)


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:d}:{s:02d}"


def add_nvidia_dll_dirs() -> None:
    """Make pip-installed CUDA 12 libs visible to ctranslate2 on Windows."""
    try:
        import nvidia  # type: ignore
    except ImportError:
        return

    root = Path(nvidia.__path__[0])
    bin_dirs = [
        root / "cublas" / "bin",
        root / "cudnn" / "bin",
        root / "cuda_runtime" / "bin",
        root / "cuda_nvrtc" / "bin",
    ]
    path_prefix = []
    for d in bin_dirs:
        if not d.is_dir():
            continue
        path_prefix.append(str(d))
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(d))
    if path_prefix:
        os.environ["PATH"] = os.pathsep.join(path_prefix) + os.pathsep + os.environ.get(
            "PATH", ""
        )


def cuda_available() -> bool:
    try:
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def resolve_device(requested: str) -> tuple[str, str]:
    """Return (device, compute_type). Prefer NVIDIA CUDA when available."""
    # Prefer NVIDIA over any other GPU ordering quirks on Windows laptops.
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    if requested == "cpu":
        return "cpu", "int8"
    if requested == "cuda":
        if not cuda_available():
            raise RuntimeError(
                "CUDA requested, but no CUDA device found by ctranslate2. "
                "Install a CUDA build of ctranslate2 and NVIDIA drivers."
            )
        return "cuda", "float16"
    # auto
    if cuda_available():
        return "cuda", "float16"
    return "cpu", "int8"


def describe_device(device: str) -> str:
    if device != "cuda":
        return "CPU"
    try:
        # WhisperModel uses device_index=0 by default — that is the NVIDIA GPU
        # ctranslate2 sees (AMD iGPU is not a CUDA device).
        count = ctranslate2.get_cuda_device_count()
        return f"CUDA:0 (NVIDIA, {count} device(s) visible)"
    except Exception:
        return "CUDA"


def probe_cuda_runtime(model: WhisperModel) -> None:
    """Fail fast if cuBLAS/cuDNN DLLs are missing (encode needs them)."""
    features = np.zeros(
        (1, model.model.n_mels, model.feature_extractor.nb_max_frames),
        dtype=np.float32,
    )
    model.encode(features)


def load_model(
    model_name: str,
    device: str,
    compute_type: str,
    *,
    allow_cpu_fallback: bool,
    batch_size_override: int | None,
) -> tuple[WhisperModel, str, str, int]:
    batch_size = batch_size_override
    if batch_size is None:
        batch_size = 8 if device == "cuda" else 4

    print(
        f"Loading model '{model_name}' "
        f"({describe_device(device)}, {compute_type})..."
    )
    model = WhisperModel(
        model_name,
        device=device,
        device_index=0,
        compute_type=compute_type,
    )

    if device == "cuda":
        try:
            probe_cuda_runtime(model)
        except Exception as exc:
            msg = str(exc)
            missing_cuda_lib = any(
                token in msg.lower()
                for token in ("cublas", "cudnn", "nvrtc", "cudart")
            )
            if not allow_cpu_fallback or not missing_cuda_lib:
                raise
            print(
                f"CUDA runtime incomplete ({exc}).\n"
                "Falling back to CPU. For GPU: pip install nvidia-cublas-cu12 "
                '"nvidia-cudnn-cu12==9.*"\n'
                "Or install CUDA 12 Toolkit + cuDNN 9, then reopen the terminal.",
                file=sys.stderr,
            )
            device = "cpu"
            compute_type = "int8"
            batch_size = batch_size_override or 4
            model = WhisperModel(model_name, device=device, compute_type=compute_type)

    return model, device, compute_type, batch_size


def ensure_media_ok(path: Path) -> None:
    """Validate extension and that the container has a decodable audio stream."""
    suffix = path.suffix.lower()
    if suffix and suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported format '{suffix}'. Supported: {supported}"
        )

    try:
        with av.open(str(path), mode="r") as container:
            if not container.streams.audio:
                raise ValueError(
                    f"No audio stream in {path.name}. "
                    "Video/audio file must contain a soundtrack."
                )
    except av.FFmpegError as exc:
        raise ValueError(f"Cannot open media file: {exc}") from exc


def transcribe_one(
    pipeline: BatchedInferencePipeline,
    media: Path,
    *,
    language: str | None,
    batch_size: int,
) -> Path:
    """Transcribe one file. Returns output .txt path. Raises on failure."""
    ensure_media_ok(media)
    out = media.with_name(media.name + ".txt")

    print(
        f"Transcribing {media.name} (batched, batch_size={batch_size})...\n"
        "Decoding audio track + VAD first (can take a while on long files)..."
    )
    segments, info = pipeline.transcribe(
        str(media),
        language=language,
        vad_filter=True,
        beam_size=5,
        batch_size=batch_size,
        log_progress=True,
    )
    print(
        f"Detected language: {info.language} "
        f"({info.language_probability:.2f}), "
        f"duration {format_duration(info.duration)} "
        f"(speech {format_duration(info.duration_after_vad)})"
    )

    lines = []
    for segment in segments:
        text = (segment.text or "").strip()
        if text:
            lines.append(text)

    out.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    print(f"Saved: {out}")
    return out


def main() -> int:
    add_nvidia_dll_dirs()

    parser = argparse.ArgumentParser(
        description=(
            "Transcribe audio/video file(s) (mp3/wav/m4a/mp4/mov/avi/…). "
            "Writes <filename>.txt next to each input. "
            "Pass multiple paths for batch mode (errors skip to the next file)."
        )
    )
    parser.add_argument(
        "media",
        nargs="+",
        type=Path,
        help="One or more audio/video files (audio track is transcribed)",
    )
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
        default="auto",
        choices=("cpu", "cuda", "auto"),
        help="Inference device: auto (NVIDIA CUDA if available), cuda, or cpu. Default: auto",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batched decode size (default: 8 on cuda, 4 on cpu).",
    )
    args = parser.parse_args()

    paths = [p.resolve() for p in args.media]
    total = len(paths)
    print(f"Batch: {total} file(s)")

    try:
        device, compute_type = resolve_device(args.device)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    try:
        model, device, compute_type, batch_size = load_model(
            args.model,
            device,
            compute_type,
            allow_cpu_fallback=(args.device != "cuda"),
            batch_size_override=args.batch_size,
        )
    except Exception as exc:
        if device != "cpu" and args.device != "cuda":
            print(
                f"GPU load failed ({exc}); falling back to CPU int8...",
                file=sys.stderr,
            )
            model, device, compute_type, batch_size = load_model(
                args.model,
                "cpu",
                "int8",
                allow_cpu_fallback=False,
                batch_size_override=args.batch_size or 4,
            )
        else:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    # Batched path chunks long audio (~30s) so STFT does not OOM on multi-hour files.
    pipeline = BatchedInferencePipeline(model=model)

    ok = 0
    failed = 0
    for index, media in enumerate(paths, start=1):
        print(f"\n=== [{index}/{total}] {media.name} ===")
        if not media.is_file():
            print(f"Error: file not found: {media}", file=sys.stderr)
            failed += 1
            continue
        try:
            transcribe_one(
                pipeline,
                media,
                language=args.language,
                batch_size=batch_size,
            )
            ok += 1
        except Exception as exc:
            print(f"Error: {media.name}: {exc}", file=sys.stderr)
            print("Skipping to next file...", file=sys.stderr)
            failed += 1

    print(f"\nDone. OK: {ok}, failed: {failed}, total: {total}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
