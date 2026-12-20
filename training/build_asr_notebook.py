"""Generate finetune_asr_kaggle.ipynb from the source files so the notebook never drifts from them."""

import json
from pathlib import Path

from build_notebook import CUBLAS_12, INTERNET_CHECK, text_metrics_source

HERE = Path(__file__).parent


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
# VoiceForge: fine-tune Whisper small cho tiếng Việt

Trước khi chạy: **Settings → Accelerator → GPU T4** và **Internet → On** (cần xác minh số điện thoại).

Cách chạy: bấm **Save Version → Save & Run All** để chạy nền, không cần mở máy. Notebook tự dừng nếu một bước kiểm tra thất bại.

- Train: FPT Open Speech Dataset, Copyright 2018 FPT Corporation, FPT Public License.
- Chọn model và test thêm trên FLEURS tiếng Việt (CC BY 4.0). FLEURS không được dùng để train.
- Model gốc: `openai/whisper-small`, Apache-2.0.
""")
    add("code", """
# Số giờ dành cho train. Phiên Kaggle tối đa 12 giờ, phần còn lại dành cho chuẩn bị và đánh giá.
TRAIN_HOURS = 8
MAX_EPOCHS = 3
!nvidia-smi --query-gpu=name,memory.total --format=csv
!python --version
import os, subprocess, sys
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # với T4 x2, dùng một GPU để tốc độ đo được là đúng
# Chạy trong tiến trình riêng để kernel không giữ thư viện cũ trước khi cài đặt. GPU quá cũ cũng báo lỗi tại đây.
check = "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.zeros(1, device='cuda') + 1)"
assert subprocess.run([sys.executable, "-c", check]).returncode == 0, "Chưa bật GPU T4"
""" + INTERNET_CHECK)
    for name in ("vi_text.py", "lexicon_vi.json"):
        embed(name, (HERE.parent / "voiceforge" / name).read_text(encoding="utf-8"))
    embed("text_metrics.py", text_metrics_source())
    embed("evaluate_tts.py", (HERE / "evaluate.py").read_text(encoding="utf-8"))
    for name in ("progress.py", "fosd_asr.py", "train_whisper.py", "evaluate_asr.py"):
        embed(name, (HERE / name).read_text(encoding="utf-8"))
    add("markdown", "## 1. Cài đặt")
    add("code", """
%cd /kaggle/working
import json, shutil
from pathlib import Path
from progress import run
run('pip install -q "transformers==4.57.6" "accelerate>=1.1,<2" "faster-whisper>=1.1,<2" "av<19" "sherpa-onnx>=1.12,<2" soxr soundfile')
WORK = Path("/tmp/asr"); WORK.mkdir(exist_ok=True)
""" + CUBLAS_12)
    add("markdown", """
## 2. Dữ liệu
- Train: khoảng 23.000 câu FOSD (26 giờ). Đã loại clip im lặng, câu có chữ số và câu trùng với tập đánh giá.
- Test FOSD: 4 giọng không có trong tập train. Test FLEURS: nguồn thu hoàn toàn khác.
""")
    add("code", """
from huggingface_hub import hf_hub_download
import fosd_asr
if not (WORK / "data/summary.json").exists():
    shutil.rmtree(WORK / "data", ignore_errors=True)
    shards = [Path(hf_hub_download(fosd_asr.MIRROR, f, repo_type="dataset", revision=fosd_asr.REVISION)) for f in fosd_asr.SHARDS]
    fleurs = {k: Path(hf_hub_download(fosd_asr.FLEURS, f, repo_type="dataset", revision=fosd_asr.FLEURS_REVISION))
              for k, f in fosd_asr.FLEURS_FILES.items()}
    fosd_asr.build(shards, fleurs, WORK / "data", workers=os.cpu_count())
summary = json.loads((WORK / "data/summary.json").read_text()); print(json.dumps(summary, indent=1))
clips = {k: v["clips"] for k, v in summary["splits"].items()}
assert clips["fosd_test"] == 835 and clips["fosd_validation"] == 200
assert clips["fleurs_validation"] == 361 and clips["fleurs_test"] == 857
assert 23000 < clips["fosd_train"] <= 23139  # số câu loại do trùng chữ phụ thuộc cả vào FLEURS test
""")
    add("markdown", """
## 3. Chạy thử 20 bước, rồi chạy thử cả phần chuyển đổi và đánh giá
Mục đích là phát hiện lỗi trong vài phút thay vì sau nhiều giờ train. Bước này cũng đo tốc độ để tính số bước train.
""")
    add("code", """
def convert(model, output):
    run(f"ct2-transformers-converter --model {model} --output_dir {output} --copy_files tokenizer.json preprocessor_config.json "
        "--quantization float16 --force")
run(f"python train_whisper.py --data {WORK}/data --output {WORK}/smoke --max-steps 20 --eval-steps 20 2>&1 | tail -15")
smoke = json.loads((WORK / "smoke/training.json").read_text())
convert(WORK / "smoke/model", WORK / "smoke/ct2")
run(f"python evaluate_asr.py --data {WORK}/data --finetuned {WORK}/smoke/ct2 --limit 3 --output {WORK}/smoke/evaluation")
CHECKS = 12  # số lần đánh giá trong lúc train
budget = TRAIN_HOURS * 3600 - CHECKS * smoke["eval_seconds"] * 1.2
STEPS = int(min(MAX_EPOCHS * smoke["steps_per_epoch"], budget / (smoke["step_seconds"] * 1.1)))
assert STEPS >= 500, f"Quá chậm: chỉ đủ {STEPS} bước"
EVERY = STEPS // CHECKS
STEPS = EVERY * CHECKS  # để bước cuối cũng được đánh giá
print(f"{smoke['step_seconds']:.2f} giây/bước -> {STEPS} bước = {STEPS / smoke['steps_per_epoch']:.1f} epoch, "
      f"khoảng {(STEPS * smoke['step_seconds'] + CHECKS * smoke['eval_seconds']) / 3600:.1f} giờ")
shutil.rmtree(WORK / "smoke")
""")
    add("markdown", """
## 4. Train
Bản được giữ là bản có WER trung bình thấp nhất trên hai tập validation: một giọng FOSD lạ và FLEURS.

Hết bộ nhớ GPU: thêm `--batch-size 4 --accumulation 4` vào cả lệnh chạy thử và lệnh dưới đây.
""")
    add("code", """
run(f"python train_whisper.py --data {WORK}/data --output {WORK}/run --max-steps {STEPS} --eval-steps {EVERY} 2>&1 "
    "| tee train.log | grep --line-buffered -E \\"'eval_wer|'loss'|rror\\"")
shutil.copy(WORK / "run/training.json", "training.json")
convert(WORK / "run/model", "whisper-small-vi-ct2")
shutil.copytree(WORK / "run/model", "whisper-small-vi", dirs_exist_ok=True)
Path("whisper-small-vi-ct2/LICENSES.txt").write_text(
    "Base model: openai/whisper-small, Apache-2.0.\\n"
    "Training audio: FPT Open Speech Dataset, Copyright 2018 FPT Corporation, FPT Public License.\\n", encoding="utf-8")
result = json.loads(Path("training.json").read_text())
print("trước:", result["before"], "| tốt nhất:", result["best_wer"], result["best_checkpoint"])
""")
    add("markdown", """
## 5. So sánh trên tập test
- `fosd_test`: giọng lạ, cùng nguồn thu với tập train. `fleurs_test`: nguồn lạ, gần thực tế hơn.
- `wer_change_95ci`: khoảng tin cậy 95% của chênh lệch WER. Khoảng chứa 0 thì không kết luận là có thay đổi.
- Nếu `fosd_test` giảm mà `fleurs_test` tăng, model chỉ quen với FOSD chứ không giỏi tiếng Việt hơn.
- Tác giả Zipformer có dùng dữ liệu FPT và FLEURS để train, nên điểm của nó ở đây có thể cao hơn thực tế.
""")
    add("code", 'run(f"python evaluate_asr.py --data {WORK}/data --finetuned whisper-small-vi-ct2 --output evaluation_asr")')
    add("code", """
import matplotlib.pyplot as plt
for key in ("eval_wer_fosd", "eval_wer_fleurs"):
    points = [(r["step"], r[key]) for r in result["history"] if key in r]
    plt.plot(*zip(*points), marker="o", label=key)
plt.xlabel("step"); plt.ylabel("WER"); plt.legend(); plt.savefig("evaluation_asr/wer.png"); plt.show()
# Tải voiceforge_asr_result.zip ở mục Output. Thư mục whisper-small-vi chỉ cần khi muốn fine-tune tiếp.
shutil.copy(WORK / "data/summary.json", "evaluation_asr/dataset_summary.json")
run("zip -qr voiceforge_asr_result.zip whisper-small-vi-ct2 evaluation_asr training.json && ls -lh voiceforge_asr_result.zip")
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
    target = HERE / "finetune_asr_kaggle.ipynb"
    target.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(target)
