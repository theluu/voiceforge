from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VOICEFORGE_", env_file=".env")

    database_url: str = "sqlite:///./voiceforge.db"
    data_root: Path = Path("data")
    max_upload_mb: int = 100
    target_sample_rate: int = 22_050
    min_duration_sec: float = 0.4
    max_duration_sec: float = 30.0
    # Cutting long recordings into clips (voiceforge/segment.py)
    max_recording_mb: int = 500
    max_recording_hours: float = 2.0
    clip_min_sec: float = 2.0
    clip_max_sec: float = 12.0
    api_key: str = ""
    # A Whisper size such as "small" or "large-v3-turbo" also works (and allows commercial use).
    asr_model: str = "hynt/Zipformer-30M-RNNT-6000h"
    # "csukuangfj/vits-piper-vi_VN-vais1000-medium" (faster), "facebook/mms-tts-vie" or the path of
    # a fine-tuned copy of the latter also work.
    tts_model: str = "pnnbao-ump/VieNeu-TTS-v3-Nano"
    tts_voice: str = "Mai Anh"  # VieNeu preset voice; the other models have a single voice
    cpu_threads: int = 4  # measured on 12 logical cores: 4 threads beat 12 and leave room for other apps
    model_cache: Path = Path("data/models")

    def create_directories(self) -> None:
        for name in ("raw", "processed", "exports", "models", "generated", "evaluations"):
            (self.data_root / name).mkdir(parents=True, exist_ok=True)


settings = Settings()

