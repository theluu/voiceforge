# Architecture

```mermaid
flowchart LR
  Sources[Licensed sources] --> Collect[collect: licence, robots, dedupe]
  Collect --> Raw
  Client --> API[FastAPI]
  API --> DB[(SQLite / PostgreSQL)]
  API --> Raw[Immutable raw WAV]
  API --> QC[PCM WAV QC]
  Raw -->|long recordings| Segment[VAD cut, SNR, ASR draft]
  Segment --> QC
  QC --> Review[Human review]
  Review --> Export[Versioned JSONL export]
  Export --> Train[External TTS recipe]
```

The database stores metadata, state, QC results and provenance—not audio binary. Files live beneath `data/raw`; versioned manifests live beneath `data/exports/<version>`.

State flow:

`uploaded → preprocessing → qc_pending | needs_review | rejected → passed | rejected → exported`

Export split assignment hashes the session ID. Every utterance from the same session therefore stays in one split. For multi-speaker generalization, change the grouping key to speaker ID and record that policy with the dataset version.

## Next production increments

1. Add Alembic migrations and PostgreSQL integration tests.
2. Move decode/resample, cutting, ASR and QC from the API process into retry-limited Celery tasks.
3. Add content-based MIME detection, malware scanning and object storage.
4. Add reviewer authentication, audit records and withdrawal/deletion workflows.
5. Implement a versioned Vietnamese text normalizer and Whisper QC adapter.
6. Add a licensed VITS adapter only after confirming its model/data license.

