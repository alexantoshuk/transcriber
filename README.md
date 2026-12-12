# Transcriber

Simple CLI: pass an audio or video file in, get a `.txt` transcript next to it.

```
interview.mp3  →  interview.mp3.txt
meeting.mp4    →  meeting.mp4.txt
```

Uses [faster-whisper](https://pypi.org/project/faster-whisper/) — a fast Whisper build with punctuation and casing. No separate FFmpeg install (decoding via PyAV). For video, the **audio track** is transcribed.

## Requirements

- Python ≥ 3.9
- For NVIDIA GPU: CUDA 12 libs (`nvidia-cublas-cu12`, `nvidia-cudnn-cu12` from `requirements.txt`). Drivers alone are not enough.

## Install

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

```bash
python transcribe.py path/to/audio.mp3
python transcribe.py path/to/video.mp4
python transcribe.py a.mp3 b.mp4 c.mov
```

Output: `path/to/file.ext.txt` next to each input (one segment per line).

Batch mode: pass multiple paths; if one file fails, the error is printed and the rest continue.

Supported formats include: `mp3`, `wav`, `m4a`, `flac`, `ogg`, `opus`, `webm`, `mp4`, `mov`, `avi`, `mkv`, `m4v`.

### Options

| Option | Description |
|--------|-------------|
| `--model` | Model: `tiny`, `base` (default), `small`, `medium`, `large-v3`, `turbo` |
| `--language` | Language code, e.g. `ru` or `en`. Omit to auto-detect |
| `--device` | `auto` (default: NVIDIA CUDA if available, else CPU), `cuda`, or `cpu` |

```bash
python transcribe.py meeting.mp4 --model small --language ru
```

### Drag and drop (Windows)

Drop one or more audio/video files onto `Transcribe.cmd` (uses `--language ru` by default). Failed files are skipped; the rest keep going.

## Layout

```
transcriber/
├── transcribe.py      # CLI
├── Transcribe.cmd     # Windows drag-and-drop helper
├── requirements.txt
└── README.md
```
