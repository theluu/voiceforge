# VoiceForge

VoiceForge is a Vietnamese speech-data pipeline with TTS and ASR. It collects openly licensed audio, cuts long recordings
into clips, checks their quality, drafts transcripts for a person to review, and exports versioned training sets. It also
contains the fine-tuning and evaluation code used to choose the models in the app.

[![Overview: system and data](docs/voiceforge_overview_1_he_thong.png)](docs/voiceforge_overview.pdf)

Full overview in Vietnamese, 3 pages: [PDF](docs/voiceforge_overview.pdf)
([models](docs/voiceforge_overview_2_model.png), [training and evaluation](docs/voiceforge_overview_3_train_danh_gia.png)).

## At a glance

| Part | What is used |
|---|---|
| TTS in the app | VieNeu-TTS v3 Nano, 48M parameters, flow matching, 24 kHz |
| ASR in the app | Zipformer 30M, RNN-Transducer, int8 |
| Segmentation | Silero VAD |
| Backend | FastAPI, SQLAlchemy, PostgreSQL 16 (Compose) or SQLite, Typer CLI |
| Inference | ONNX Runtime, sherpa-onnx, faster-whisper; CPU only |
| Training | PyTorch, Hugging Face Transformers, Lightning (Piper) on a Kaggle T4 |
| Interface | Plain HTML, CSS and JavaScript |

The app runs pretrained models made by others, and no LLM. Two fine-tuning runs were done in December 2026. Neither result
is used in the app:

| Run | Test | Before | After | Model in the app |
|---|---|---|---|---|
| Whisper small (ASR), 26.4 h of speech | WER, FOSD, 835 sentences | 24.7% | 20.4% | 5.3% |
| | WER, FLEURS, 857 sentences | 19.6% | 17.9% | 6.6% |
| Piper (TTS), 56 min of one voice | WER, 60 sentences | 5.4% | 32.7% | not measured on this test |
| | Similarity to the target voice | 0.13 | 0.82 | not applicable |

The ASR run improved its base model but stayed far behind Zipformer, whose authors list FPT and FLEURS among their training
data. The TTS run learned the voice but lost clarity. Settings, data splits and limits are in
[training/README.md](training/README.md) (Vietnamese).

## Quick start

Requirements: Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
cp .env.example .env
voiceforge init
uvicorn voiceforge.api:app --reload
```

Or run everything, with PostgreSQL, in Docker:

```bash
docker compose up -d --build
```

Open `http://127.0.0.1:8088` for the reviewer UI and `http://127.0.0.1:8088/docs` for the interactive API when using
Docker Compose (port `8000` when running Uvicorn directly). Models are downloaded on first use. A minimal workflow:

```bash
curl -X POST http://127.0.0.1:8088/v1/utterances \
  -F audio=@sample.wav \
  -F speaker_id=speaker-01 \
  -F session_id=session-2026-01 \
  -F source_type=recorded \
  -F source_ref=consent-v1 \
  -F license_name=private-consent \
  -F 'reference_text=Xin chào Việt Nam'
```

Use the returned ID to call `/process`, then `/review`; finally create an immutable export through `POST /v1/datasets/exports`.

## What is implemented

- Provenance fields are mandatory at ingest. WAV, MP3, M4A/AAC, FLAC and OGG/Opus are
  preserved as immutable raw uploads, then normalized with FFmpeg to mono 22.05 kHz PCM WAV.
- Raw files are UUID-named, never edited, SHA-256 indexed, and duplicate uploads are rejected.
- QC measures duration, channel count, sample rate, peak, clipping and near-silence. Clips cut from long recordings also
  get an SNR estimate and a check for cuts inside a word.
- Review supports `passed`, `rejected`, and `needs_review`; passed samples require text.
- Dataset export includes only passed samples and writes JSONL plus a summary.
- Split assignment is deterministic by `session_id`, preventing a session from leaking across splits.
- Optional API-key authentication is enabled by setting `VOICEFORGE_API_KEY`.

## Collecting and cutting speech

```bash
voiceforge collect sources.toml --dry-run   # show every decision, download nothing
voiceforge collect sources.toml             # in Docker: docker compose exec -T api voiceforge collect - < sources.toml
```

**Collection** (`voiceforge/collect.py`, format in `sources.example.toml`) reads Wikimedia Commons categories or direct links.

- Only licences that allow cutting and reuse are accepted (CC0, public domain, CC BY, CC BY-SA). ND, NC and unknown
  licences are refused before any download. NC can be allowed per source.
- Each item keeps its source page, licence and speaker. Reruns skip what is already stored, so the command suits cron:
  `0 2 * * * cd /path/to/TTS && docker compose exec -T api voiceforge collect - < sources.toml`
- Requests are spaced out and retried; a server asking for a break of more than 60 s ends that source until the next run; interrupted downloads resume; direct links respect robots.txt; Commons files are
  checked against their SHA-1. Every run writes a report with reasons to `data/collections/`.
- Licence labels on open-upload sites such as Internet Archive are entered by the uploader and can be wrong. Check them
  yourself before adding a direct link.

**Cutting** (`voiceforge/segment.py`; UI: "Tải lên" → "File dài, tự động cắt câu", or `POST /v1/recordings`) runs Silero
VAD, joins speech across the shortest pauses into clips of 2-12 s, estimates SNR, and writes an ASR draft. Drafts are never
exported until a person approves them. Clips keep the recording ID and their start and end times. A failed job continues
where it stopped.

Measured on 100 human FOSD sentences (one voice) joined with 0.6-1.2 s pauses, 6.9 minutes in total, i7-9750H:

| Measure | Result |
|---|---|
| Clips | 90, median 3.6 s, longest 9.4 s |
| Sentences split at a pause inside the sentence | 15 / 100 |
| Clips holding more than one sentence | 9 / 90 |
| Clips flagged as possibly cut inside a word | 7 / 90 |
| WER of the drafts | 7.8% |
| Time | 2 s to cut, 21 s to transcribe |

The pauses are artificial, so expect worse results on spontaneous speech. Speakers are not separated: upload recordings
with one speaker each.

## Evaluation metrics

- `GET /v1/metrics` (UI: "Chỉ số đánh giá"): QC clean rate, review progress, acceptance rate, transcript
  coverage, duration histogram, speech-rate outliers, per-speaker hours, split preview, and ASR-vs-transcript
  WER/CER per utterance (stored when ASR is run).
- `POST /v1/tts/benchmarks`: fixed 50-sentence Vietnamese set (`voiceforge/benchmark_vi.json`). TTS output is
  transcribed by ASR and scored with WER/CER; RTF is measured. Listening MOS (1-5) is entered by a human via
  `PATCH /v1/tts/benchmarks/{id}/ratings`. Runs are saved under `data/evaluations/`.
- Compare runs only with the same ASR, sentence set and normalization; all three are stored or fixed per run.

## Vietnamese speech

- **Text front end** (`voiceforge/vi_text.py`): reads numbers, dates, times, money, units and abbreviations, and
  inserts pauses at punctuation. The voice model silently drops digits, f/j/w/z and punctuation without it.
  Pronunciations of loanwords and abbreviations live in `voiceforge/lexicon_vi.json`; edit it, then rebuild.
- **ASR** defaults to `hynt/Zipformer-30M-RNNT-6000h`. 0.3 s of silence is added to its input, because it often dropped
  the last word: WER on 100 FOSD clips fell from 8.6% to 7.3% (95% interval of the change: -2.1 to -0.5 points). The table
  below was measured before that change. Corpus WER measured here on human speech, int8 on CPU:

  | Model | FOSD (30 clips) | FLEURS test (15 clips) |
  |---|---|---|
  | Zipformer 30M | 8.4% | 4.9% |
  | Whisper large-v3-turbo | 13.8% | 7.5% |
  | Whisper small | 22.7% | 19.1% |

  The Zipformer authors list FPT and FLEURS among their training data, so its scores may be optimistic. Its output
  has no punctuation. Its licence is CC BY-NC-ND 4.0; for commercial use set `VOICEFORGE_ASR_MODEL=large-v3-turbo`.
- **TTS** defaults to VieNeu-TTS v3 Nano (`pnnbao-ump/VieNeu-TTS-v3-Nano`, Apache 2.0, voice `Mai Anh`; change it
  with `VOICEFORGE_TTS_VOICE`). It is a preview release and its author rates its English as weak. Blind test with one
  listener and 14 sentences, "which sounds best"; RTF measured on an i7-9750H:

  | Voice | Chosen best | RTF (threads) |
  |---|---|---|
  | VieNeu v3 Nano | 7 / 14 | 0.25 (6), 0.38 (4, in the app) |
  | VieNeu v3 Turbo | 7 / 14 | 0.65 (default threads) |
  | Piper VAIS1000, 11/2026 version | 0 / 14 | not measured |

  Nano was chosen over Turbo because it is 2.6 times faster. In-app benchmark: mean WER 3.0% on 50 sentences, part of
  it only reading style (8h30 read as "tám giờ ba mươi phút").
  `VOICEFORGE_TTS_MODEL=csukuangfj/vits-piper-vi_VN-vais1000-medium` switches back to the previous voice (RTF 0.11) and
  `facebook/mms-tts-vie` also works. Piper needs `sherpa-onnx` 1.x: 2.x dropped the built-in phonemizer. Review the
  eSpeak NG (GPL) terms before distributing a product with Piper.
- `VOICEFORGE_CPU_THREADS` (default 4) caps CPU use. On a 12-thread laptop, 4 threads were faster than 12.

## Current boundaries

- FFmpeg performs decoding/normalization. A production deployment should additionally verify
  content MIME, sandbox decoding and scan uploads before processing.
- Other processing is synchronous to keep local setup small. The next deployment step is a Redis/Celery worker with idempotent jobs.
- SQLite is the development default. Compose uses PostgreSQL.
- Long recordings are cut in a background thread of the API process, one at a time. A restart stops the job; it can be continued.
- ASR and TTS in the app run on CPU with pretrained models. The fine-tuned models are not included in this repository.

## Project layout

| Path | Content |
|---|---|
| `voiceforge/` | API, pipeline, collection, segmentation, TTS/ASR, metrics, CLI and web page |
| `training/` | Data preparation, fine-tuning, evaluation and the Kaggle notebooks |
| `tests/` | Automated tests |
| `docs/` | Overview, architecture and data card |
| `data/` | Local audio, exports and reports; ignored by git |

## Commands and tests

```bash
voiceforge init
voiceforge process UTTERANCE_ID
voiceforge segment RECORDING_ID
voiceforge collect sources.toml
voiceforge export v0.1.0
pytest -q
ruff check .
```

## Data governance

Never commit raw voice data. A public URL is not proof of training permission. `source_ref` and `license_name` are required, but an operator must still validate consent/license terms. Remove an utterance and all derived artifacts if consent is withdrawn; a production version should add an auditable deletion workflow and retention policy.

See [docs/DATA_CARD.md](docs/DATA_CARD.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

