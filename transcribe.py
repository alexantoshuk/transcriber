#!/usr/bin/env python3
"""CLI: transcribe an audio file to a sibling .txt via GigaAM."""

import argparse
import os
import sys
from pathlib import Path
from typing import Optional


def load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def resolve_hf_token(cli_token: Optional[str]) -> Optional[str]:
    if cli_token:
        os.environ["HF_TOKEN"] = cli_token
        return cli_token
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        value = os.environ.get(key)
        if value:
            os.environ.setdefault("HF_TOKEN", value)
            return value
    try:
        from huggingface_hub import get_token

        token = get_token()
    except Exception:
        token = None
    if token:
        os.environ["HF_TOKEN"] = token
    return token


def patch_hf_hub_auth_token() -> None:
    """pyannote 3.x still passes use_auth_token=; newer huggingface_hub only accepts token=."""
    import huggingface_hub
    import huggingface_hub.file_download as file_download

    def _wrap(fn):
        if getattr(fn, "_use_auth_token_patched", False):
            return fn

        def wrapped(*args, **kwargs):
            if "use_auth_token" in kwargs:
                auth = kwargs.pop("use_auth_token")
                kwargs.setdefault("token", auth)
            return fn(*args, **kwargs)

        wrapped._use_auth_token_patched = True  # type: ignore[attr-defined]
        return wrapped

    for mod in (huggingface_hub, file_download):
        if hasattr(mod, "hf_hub_download"):
            mod.hf_hub_download = _wrap(mod.hf_hub_download)
        if hasattr(mod, "snapshot_download"):
            mod.snapshot_download = _wrap(mod.snapshot_download)

    # Modules that already did `from huggingface_hub import hf_hub_download`
    for name in (
        "pyannote.audio.core.pipeline",
        "pyannote.audio.core.model",
    ):
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "hf_hub_download"):
            mod.hf_hub_download = _wrap(mod.hf_hub_download)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Transcribe an audio file. Writes <name>.txt next to the input."
    )
    parser.add_argument("audio", type=Path, help="Path to the audio file")
    parser.add_argument(
        "--model",
        default="ctc",
        help="GigaAM model: ctc, rnnt, v2_ctc, v2_rnnt, v1_ctc, v1_rnnt. Default: ctc",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help="Hugging Face token for pyannote VAD (long-form). Or set HF_TOKEN / put it in .env",
    )
    args = parser.parse_args()

    load_dotenv(Path.cwd() / ".env")
    load_dotenv(Path(__file__).resolve().parent / ".env")
    token = resolve_hf_token(args.hf_token)
    patch_hf_hub_auth_token()
    import gigaam  # after hub patch so pyannote binds the shim

    patch_hf_hub_auth_token()  # also patch already-imported pyannote modules

    audio = args.audio.resolve()
    if not audio.is_file():
        print(f"Error: file not found: {audio}", file=sys.stderr)
        return 1

    # interview.mp3 → interview.txt (same folder)
    out = audio.with_name(audio.stem + ".txt")

    print(f"Loading model '{args.model}'...")
    model = gigaam.load_model(args.model)

    print(f"Transcribing {audio.name}...")
    if token:
        try:
            recognition_result = model.transcribe_longform(str(audio))
        except Exception as exc:
            print(
                "Long-form failed (usually pyannote gated access not accepted yet).\n"
                "  1) Open https://huggingface.co/pyannote/voice-activity-detection\n"
                "     and click Agree / Accept while logged in as the token owner.\n"
                "  2) Same for https://huggingface.co/pyannote/segmentation\n"
                "  3) Wait a minute, then retry.\n"
                f"Details: {exc}",
                file=sys.stderr,
            )
            return 1
        lines = []
        for utterance in recognition_result:
            transcription = (utterance.get("transcription") or "").strip()
            if transcription:
                lines.append(transcription)
        text = "\n".join(lines).strip()
    else:
        print(
            "HF_TOKEN not set — using short-form transcribe (best for ≤30s).\n"
            "For long audio: put HF_TOKEN=hf_... in .env (see README).",
            file=sys.stderr,
        )
        text = (model.transcribe(str(audio)) or "").strip()

    out.write_text(text + "\n", encoding="utf-8")
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
