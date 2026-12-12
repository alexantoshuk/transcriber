# Transcriber

Простой CLI: на вход — аудиофайл, на выход — `.txt` с текстом рядом с ним.

```
interview.mp3  →  interview.txt
```

Использует [GigaAM](https://pypi.org/project/gigaam/) (`transcribe_longform`) — ASR для русского языка с VAD для длинных записей.

## Требования

- Python ≥ 3.8
- [FFmpeg](https://ffmpeg.org/) в `PATH`
- Токен Hugging Face (`HF_TOKEN`) — нужен для pyannote VAD:
  1. [Создать токен](https://huggingface.co/settings/tokens)
  2. Принять условия доступа:
     - [pyannote/voice-activity-detection](https://huggingface.co/pyannote/voice-activity-detection)
     - [pyannote/segmentation](https://huggingface.co/pyannote/segmentation)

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

Без токена работает short-form (удобно для коротких клипов ≤30 с).
Для длинных записей нужен `HF_TOKEN` — long-form через pyannote VAD.

Создай файл `.env` в корне проекта:

```env
HF_TOKEN=hf_...
```

Или в PowerShell на сессию (не `set` — в PowerShell это не работает):

```powershell
$env:HF_TOKEN = "hf_..."
```

```bash
python transcribe.py path/to/audio.mp3
```

Результат: `path/to/audio.txt` (при long-form — каждая реплика с новой строки).

### Опции

| Опция | Описание |
|-------|----------|
| `--model` | Модель GigaAM: `ctc` (по умолчанию), `rnnt`, `v2_ctc`, `v2_rnnt`, `v1_ctc`, `v1_rnnt` |
| `--hf-token` | Hugging Face токен (альтернатива `.env` / переменной окружения) |

```bash
python transcribe.py meeting.wav --model rnnt
```

## Структура

```
transcriber/
├── transcribe.py      # CLI
├── requirements.txt
└── README.md
```
