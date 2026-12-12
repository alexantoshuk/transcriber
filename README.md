# Transcriber

Simple CLI: pass an audio file in, get a `.txt` transcript next to it.

```
interview.mp3  →  interview.mp3.txt
```

Uses [faster-whisper](https://pypi.org/project/faster-whisper/) — a fast Whisper build with punctuation and casing. No separate FFmpeg install (decoding via PyAV).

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
```

Output: `path/to/audio.mp3.txt` (one segment per line).

### Options

| Option | Description |
|--------|-------------|
| `--model` | Model: `tiny`, `base` (default), `small`, `medium`, `large-v3`, `turbo` |
| `--language` | Language code, e.g. `ru` or `en`. Omit to auto-detect |
| `--device` | `auto` (default: NVIDIA CUDA if available, else CPU), `cuda`, or `cpu` |

```bash
python transcribe.py meeting.wav --model small --language ru
```

### Drag and drop (Windows)

Drop an audio file onto `Transcribe.cmd` (uses `--language ru` by default).

## Layout

```
transcriber/
├── transcribe.py      # CLI
├── Transcribe.cmd     # Windows drag-and-drop helper
├── requirements.txt
└── README.md
```
