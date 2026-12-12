# Transcriber

Простой CLI: на вход — аудиофайл, на выход — `.txt` с текстом рядом с ним.

```
interview.mp3  →  interview.mp3.txt
```

Использует [faster-whisper](https://pypi.org/project/faster-whisper/) — быстрый Whisper с пунктуацией и регистром. FFmpeg отдельно ставить не нужно (декодирование через PyAV).

## Требования

- Python ≥ 3.9

## Установка

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Использование

```bash
python transcribe.py path/to/audio.mp3
```

Результат: `path/to/audio.mp3.txt` (каждый сегмент с новой строки).

### Опции

| Опция | Описание |
|-------|----------|
| `--model` | Модель: `tiny`, `base` (по умолчанию), `small`, `medium`, `large-v3`, `turbo` |
| `--language` | Язык, например `ru` или `en`. Без флага — автоопределение |
| `--device` | `cpu` (по умолчанию), `cuda`, `auto` |

```bash
python transcribe.py meeting.wav --model small --language ru
```

## Структура

```
transcriber/
├── transcribe.py      # CLI
├── requirements.txt
└── README.md
```
