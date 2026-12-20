"""Generate finetune_kaggle.ipynb from the source files so the notebook never drifts from them."""

import ast
import json
from pathlib import Path

HERE = Path(__file__).parent
PIPER_VERSION = "1.9.2"
PIPER_COMMIT = "d38c23a6bfcd8f35341a01f44136883a622402bd"  # tag v1.9.2; the wheel omits the alignment source
CHECKPOINTS = "rhasspy/piper-checkpoints"
CHECKPOINTS_REVISION = "dc082ede31f897db5142ea53d2a5474347a3a40e"
CHECKPOINT = "vi/vi_VN/vais1000/medium/epoch=1499-step=90000.ckpt"
CHECKPOINT_SHA256 = "ba71b41690b2e097b4dfcd0363b55da3cae7e26afe30e885ab6283fd2449aa2e"
VOICES = "rhasspy/piper-voices"
VOICES_REVISION = "fec14c5593f04daee96577858146fbe02efa85b3"
VOICE = "vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.onnx"
SPEAKER_REPO = "csukuangfj/speaker-embedding-models"
SPEAKER_REVISION = "7829dca2f727a909e19d85983779c16db91a8f98"
SPEAKER_MODEL = "wespeaker_en_voxceleb_resnet34_LM.onnx"

INTERNET_CHECK = """
import socket
try: socket.create_connection(("pypi.org", 443), timeout=10).close()
except OSError: raise SystemExit("Chưa bật Internet: Settings → Turn on internet")
"""
# Kaggle ships CUDA 13, CTranslate2 (faster-whisper) loads libcublas.so.12. It goes to its own folder
# so that the CUDA 13 packages PyTorch uses stay untouched.
CUBLAS_12 = """
import ctypes, os, subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", "/tmp/cuda12", "nvidia-cublas-cu12==12.8.4.1"], check=True)
cublas = "/tmp/cuda12/nvidia/cublas/lib"
for name in ("libcublasLt.so.12", "libcublas.so.12"):  # cho kernel này
    ctypes.CDLL(f"{cublas}/{name}", mode=ctypes.RTLD_GLOBAL)
os.environ["LD_LIBRARY_PATH"] = f"{cublas}:" + os.environ.get("LD_LIBRARY_PATH", "")  # cho các lệnh chạy riêng
"""

# Same architecture flags as the base checkpoint: use_mrd and vowel_clusters must not change.
CONFIG = {
    "seed_everything": 0,
    "trainer": {
        "accelerator": "gpu",
        "devices": 1,
        "precision": "32-true",
        "max_epochs": 3,
        "check_val_every_n_epoch": 10,
        "log_every_n_steps": 20,
        "enable_progress_bar": False,
        "default_root_dir": "/kaggle/working/run",
    },
    "model": {
        "sample_rate": 22050,
        "use_mrd": True,
        "use_sdp": True,
        "mos_metric": "none",
        "warmstart_ckpt": "/tmp/piper/base.ckpt",
    },
    "data": {
        "voice_name": "fosd",
        "csv_path": "/kaggle/working/train.csv",
        "audio_dir": "/kaggle/working/clips",
        "espeak_voice": "vi",
        "vowel_clusters": json.dumps(
            [["a", "ɪ"], ["a", "ʊ"], ["e", "ɪ"], ["o", "ʊ"], ["ɔ", "ɪ"]], ensure_ascii=False
        ),
        "cache_dir": "/tmp/piper/cache",
        "config_path": "/kaggle/working/fosd.onnx.json",
        "batch_size": 16,
        "validation_split": 0.04,
        "num_test_examples": 5,
        "num_workers": 2,
    },
}


def text_metrics_source() -> str:
    """Extract the metric helpers from voiceforge/speech.py so both score text the same way."""
    source = (HERE.parent / "voiceforge" / "speech.py").read_text(encoding="utf-8")
    wanted = {"normalize_vi", "edit_distance"}
    parts = ["import re\n\nfrom vi_text import to_spoken"]
    for node in ast.parse(source).body:
        name = getattr(node, "name", None) or (
            node.targets[0].id if isinstance(node, ast.Assign) else None
        )
        if name in wanted:
            parts.append(ast.get_source_segment(source, node))
            wanted.remove(name)
    if wanted:
        raise ValueError(f"Missing from speech.py: {wanted}")
    return "\n\n\n".join(parts) + "\n"


def build() -> dict:
    cells = []

    def add(kind: str, text: str) -> None:
        cell = {"cell_type": kind, "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
        if kind == "code":
            cell |= {"execution_count": None, "outputs": []}
        cells.append(cell)

    def embed(name: str, content: str) -> None:
        add("code", f"%%writefile /kaggle/working/{name}\n{content}")

    add("markdown", """
# VoiceForge: fine-tune Piper tiếng Việt trên FOSD

Trước khi chạy: **Settings → Accelerator → GPU T4** và **Internet → On** (cần xác minh số điện thoại).

Cách chạy: bấm **Save Version → Save & Run All** để chạy nền, không cần mở máy. Notebook tự dừng nếu một bước kiểm tra thất bại.

- Dữ liệu: FPT Open Speech Dataset, Copyright 2018 FPT Corporation, FPT Public License.
- Model gốc: Piper VAIS1000 bản 11/2026, dữ liệu giọng CC BY 4.0. Piper và eSpeak NG: GPL-3.0.
""")
    add("code", """
# Số giờ dành cho train. Phiên Kaggle tối đa 12 giờ, phần còn lại dành cho chuẩn bị và đánh giá.
TRAIN_HOURS = 9
EPOCHS = 0      # 0 = tự tính theo tốc độ đo được ở bước chạy thử
RESUME = ""     # train tiếp: đường dẫn tới last.ckpt của lần trước, và đặt EPOCHS đúng bằng lần trước
!nvidia-smi --query-gpu=name,memory.total --format=csv
!python --version
import subprocess, sys
# Chạy trong tiến trình riêng để kernel không giữ thư viện cũ trước khi cài đặt. GPU quá cũ cũng báo lỗi tại đây.
check = "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.zeros(1, device='cuda') + 1)"
assert subprocess.run([sys.executable, "-c", check]).returncode == 0, "Chưa bật GPU T4"
""" + INTERNET_CHECK)
    embed("progress.py", (HERE / "progress.py").read_text(encoding="utf-8"))
    embed("fosd.py", (HERE / "fosd.py").read_text(encoding="utf-8"))
    for name in ("vi_text.py", "lexicon_vi.json"):
        embed(name, (HERE.parent / "voiceforge" / name).read_text(encoding="utf-8"))
    embed("text_metrics.py", text_metrics_source())
    embed("evaluate_tts.py", (HERE / "evaluate.py").read_text(encoding="utf-8"))
    embed("train_piper.py", (HERE / "train_piper.py").read_text(encoding="utf-8"))
    embed("benchmark.json", (HERE.parent / "voiceforge" / "benchmark_vi.json").read_text(encoding="utf-8"))
    add("markdown", "## 1. Cài đặt và tải model gốc")
    add("code", f"""
%cd /kaggle/working
import time
from progress import bar, run, step
step(1, 7, "Cài đặt thư viện")
!pip install -q "piper-tts[train]=={PIPER_VERSION}" "faster-whisper>=1.1,<2" "av<19" "sherpa-onnx>=1.12,<2" soxr soundfile
!git clone -q https://github.com/OHF-Voice/piper1-gpl.git /tmp/piper-src && git -C /tmp/piper-src checkout -q {PIPER_COMMIT}
!cd /tmp/piper-src && bash build_monotonic_align.sh 2>&1 | tail -2
import glob, importlib.util, os, shutil
built = glob.glob("/tmp/piper-src/src/piper_tts/train/vits/monotonic_align/monotonic_align/core*.so")
assert built, "Không biên dịch được monotonic_align"
importlib.invalidate_caches()
package = os.path.dirname(importlib.util.find_spec("piper_tts").origin)
target = f"{{package}}/train/vits/monotonic_align/monotonic_align"
os.makedirs(target, exist_ok=True); shutil.copy(built[0], target)
!python -c "import piper_tts.train.vits.lightning; print('piper train OK')"
""" + CUBLAS_12)
    add("code", f"""
step(2, 7, "Tải model gốc Piper (khoảng 850 MB)")
import hashlib, json, subprocess
from pathlib import Path
from huggingface_hub import hf_hub_download
Path("/tmp/piper").mkdir(exist_ok=True)
checkpoint = hf_hub_download("{CHECKPOINTS}", "{CHECKPOINT}", repo_type="dataset", revision="{CHECKPOINTS_REVISION}")
with open(checkpoint, "rb") as stream:
    assert hashlib.file_digest(stream, "sha256").hexdigest() == "{CHECKPOINT_SHA256}", "Checkpoint sai checksum"
if not os.path.exists("/tmp/piper/base.ckpt"): os.symlink(checkpoint, "/tmp/piper/base.ckpt")
for suffix in ("", ".json"):
    path = hf_hub_download("{VOICES}", "{VOICE}" + suffix, revision="{VOICES_REVISION}")
    shutil.copy(path, "/tmp/piper/base.onnx" + suffix)
base = json.loads(Path("/tmp/piper/base.onnx.json").read_text(encoding="utf-8"))
speaker_model = hf_hub_download("{SPEAKER_REPO}", "{SPEAKER_MODEL}", revision="{SPEAKER_REVISION}")
""")
    add("markdown", "## 2. Dữ liệu: một giọng, khoảng 1.000 câu")
    add("code", """
step(3, 7, "Tải dataset FOSD và cắt clip")
import fosd
if not Path("fosd/summary.json").exists():
    shard = hf_hub_download(fosd.MIRROR, fosd.SHARD, repo_type="dataset")
    fosd.build(Path(shard), Path("fosd"))
summary = json.loads(Path("fosd/summary.json").read_text()); print(json.dumps(summary, indent=1))
assert {k: v["clips"] for k, v in summary["splits"].items()} == {"train": 910, "validation": 40, "test": 60}
""")
    add("markdown", """
### Kiểm tra transcript bằng ASR
Câu có CER cao bị loại khỏi tập train và ghi vào `transcript_review.csv` để bạn nghe lại. ASR không phải nhãn chuẩn.
Tập test không được dùng ở bước này và không bao giờ được đưa vào train.
""")
    add("code", """
step(4, 7, "ASR nghe lại từng clip để loại câu sai transcript")
import csv
from faster_whisper import WhisperModel
from text_metrics import normalize_vi, edit_distance
from vi_text import to_spoken
Path("clips").mkdir(exist_ok=True)
asr = WhisperModel("large-v3", device="cuda", compute_type="float16"); kept, flagged = [], []
total, started = 950, time.time()
for split in ("train", "validation"):
    for r in csv.DictReader(open(f"fosd/{split}/metadata.csv", encoding="utf-8")):
        source = f"fosd/{split}/{r['file_name']}"
        segments, _ = asr.transcribe(source, language="vi", beam_size=5)
        hyp = " ".join(s.text.strip() for s in segments)
        ref = normalize_vi(r["text"]); cer = edit_distance(list(ref), list(normalize_vi(hyp))) / len(ref)
        (flagged if cer > 0.2 else kept).append({**r, "asr": hyp, "cer": round(cer, 3)})
        shutil.copy(source, "clips/")
        if (done := len(kept) + len(flagged)) % 50 == 0:
            bar(done, total, started, f"giữ {len(kept)}, loại {len(flagged)} | {r['text'][:40]}")
del asr
print("giữ", len(kept), "| cần nghe lại", len(flagged))
assert len(kept) > 650, "Quá nhiều câu bị loại: kiểm tra lại trước khi train"
with open("transcript_review.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, ["file_name", "text", "asr", "cer"]); w.writeheader(); w.writerows(flagged)
# Cùng bước chuẩn hóa văn bản như lúc app tổng hợp giọng nói.
with open("train.csv", "w", encoding="utf-8", newline="") as f:
    csv.writer(f, delimiter="|").writerows([r["file_name"], to_spoken(r["text"])] for r in kept)
test_names = {r["file_name"] for r in csv.DictReader(open("fosd/test/metadata.csv", encoding="utf-8"))}
assert not test_names & {r["file_name"] for r in kept}
""")
    add("markdown", """
## 3. Chạy thử 3 epoch, rồi chạy thử cả phần export và đánh giá
Mục đích là phát hiện lỗi trong vài phút thay vì sau nhiều giờ train. Bước này cũng đo tốc độ để tính số epoch.
""")
    add("code", "step(5, 7, 'Chạy thử 3 epoch, export và đánh giá thử')\nconfig = json.loads(r\'\'\'" + json.dumps(CONFIG, ensure_ascii=False, indent=1) + """\'\'\')
def export(run_dir, output):
    last = sorted(Path(run_dir).glob("lightning_logs/*/checkpoints/last.ckpt"), key=os.path.getmtime)[-1]
    run(f"python -m piper_tts.train.export_onnx --checkpoint {last} --output-file {output} 2>&1 | tail -5")
    voice = json.loads(Path("fosd.onnx.json").read_text(encoding="utf-8"))
    for key in ("phoneme_id_map", "num_symbols"):  # khác model gốc là đọc sai âm
        assert voice[key] == base[key], key
    assert sorted(voice["vowel_clusters"]) == sorted(base["vowel_clusters"])
    voice.update(inference=base["inference"], language=base["language"], dataset="fosd")
    Path(f"{output}.json").write_text(json.dumps(voice, ensure_ascii=False, indent=2), encoding="utf-8")
    return last
def evaluate(voice, output, extra=""):
    run(f"python evaluate_tts.py --dataset fosd --benchmark benchmark.json --baseline /tmp/piper/base.onnx "
        f"--finetuned {voice} --speaker-model {speaker_model} --output {output} {extra}")

config["trainer"].update(default_root_dir="/tmp/piper/smoke", check_val_every_n_epoch=3)
Path("smoke.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
Path("/tmp/piper/smoke.jsonl").unlink(missing_ok=True)
run("python train_piper.py fit --config smoke.json 2>&1 | tee /tmp/piper/smoke.log | tail -40",
    SAVE_EVERY="3", EPOCH_LOG="/tmp/piper/smoke.jsonl")
log = Path("/tmp/piper/smoke.log").read_text()
# Trọng số không nạp được sẽ train từ giá trị ngẫu nhiên mà không báo lỗi.
assert "[warmstart] Copied" in log and "(0 skipped" in log, "Model gốc không được nạp đầy đủ"
epochs = [json.loads(x) for x in Path("/tmp/piper/smoke.jsonl").read_text().splitlines()]
assert len(epochs) == 3 and all(e["loss_g"] == e["loss_g"] for e in epochs), epochs
export("/tmp/piper/smoke", "/tmp/piper/smoke.onnx")
evaluate("/tmp/piper/smoke.onnx", "/tmp/piper/smoke_eval", "--limit 3")
seconds = epochs[1]["seconds"]  # epoch đầu gồm cả khởi động, epoch cuối gồm cả validation
if not EPOCHS:
    EPOCHS = max(10, min(2000, int(TRAIN_HOURS * 3600 / (seconds * 1.1)) // 10 * 10))
print(f"{seconds:.0f} giây/epoch -> {EPOCHS} epoch, khoảng {EPOCHS * seconds / 3600:.1f} giờ")
shutil.rmtree("/tmp/piper/smoke")""")
    add("markdown", """
## 4. Train
Learning rate giảm dần theo `EPOCHS`, nên model ở epoch cuối là model cần dùng. Hướng dẫn của Piper gợi ý khoảng 2.000 epoch
cho tập dữ liệu dưới 5 giờ; một phiên Kaggle có thể không đủ. Đọc kết quả ở bước 5 trước khi quyết định train dài hơn.

Hết bộ nhớ GPU: giảm `batch_size` xuống 8. Bị ngắt giữa chừng: tải `last.ckpt`, đưa lên Kaggle làm Input, đặt `RESUME` và `EPOCHS`.
""")
    add("code", """
step(6, 7, f"Train {EPOCHS} epoch")
config["trainer"].update(max_epochs=EPOCHS, check_val_every_n_epoch=10, default_root_dir="/kaggle/working/run", max_time=f"00:{TRAIN_HOURS + 1:02d}:00:00")
Path("train.json").write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
resume = f"--ckpt_path {RESUME}" if RESUME else ""
run(f"python train_piper.py fit --config train.json {resume} 2>&1 | tee train.log | grep --line-buffered -E \\"█|░|warmstart|Resuming|Vocoder|Error|error\\"",
    EPOCH_LOG="epochs.jsonl")
done = json.loads(Path("epochs.jsonl").read_text().splitlines()[-1])["epoch"] + 1
print("Đã train", done, "/", EPOCHS, "epoch")
Path("voice").mkdir(exist_ok=True)
last = export("run", "voice/vi_VN-fosd-medium.onnx")
shutil.copy(last, "last.ckpt")
""")
    add("markdown", """
## 5. So sánh: giọng người, model gốc và model fine-tune
- `wer`/`cer`: đọc đúng chữ. Dòng `human` cho biết ASR tự sai bao nhiêu.
- `similarity_to_target_voice`: giống giọng FOSD đến đâu. Fine-tune thành công khi `finetuned` tiến gần `human` và WER không tăng.
""")
    add("code", 'step(7, 7, "So sánh giọng người, model gốc và model fine-tune")\nevaluate("voice/vi_VN-fosd-medium.onnx", "evaluation")')
    add("code", """
import matplotlib.pyplot as plt
rows = [json.loads(x) for x in Path("epochs.jsonl").read_text().splitlines()]
for key in ("train_mel", "val_mel"):
    points = [(r["epoch"], r[key]) for r in rows if key in r]
    plt.plot(*zip(*points), label=key)
plt.xlabel("epoch"); plt.ylabel("mel L1"); plt.legend(); plt.savefig("evaluation/loss.png"); plt.show()
from IPython.display import Audio, display
for i in (0, 1, 60, 80):
    for name in ("baseline", "finetuned"):
        print(i, name); display(Audio(f"evaluation/{name}/{i:03d}.wav"))
""")
    add("code", """
# Tải voiceforge_result.zip ở mục Output. last.ckpt (khoảng 850 MB) chỉ cần khi muốn train tiếp.
Path("voice/LICENSES.txt").write_text(
    "Training audio: FPT Open Speech Dataset, Copyright 2018 FPT Corporation, FPT Public License.\\n"
    "Base voice: rhasspy/piper-checkpoints vi_VN vais1000 medium; VAIS-1000 corpus, CC BY 4.0.\\n"
    "Trained with piper-tts (GPL-3.0-or-later).\\n", encoding="utf-8")
run("zip -qr voiceforge_result.zip voice evaluation transcript_review.csv fosd/summary.json train.json epochs.jsonl && ls -lh voiceforge_result.zip")
shutil.rmtree("run"); shutil.rmtree("clips")
""")
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


if __name__ == "__main__":
    target = HERE / "finetune_kaggle.ipynb"
    target.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(target)
