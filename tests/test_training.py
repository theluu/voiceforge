import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

from voiceforge import vi_text
from voiceforge.speech import error_rates, normalize_vi
from voiceforge.vi_text import number_to_vi

TRAINING = Path(__file__).parent.parent / "training"


def load(name):
    spec = importlib.util.spec_from_file_location(f"training_{name}", TRAINING / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("value", "words"),
    [
        (0, "không"),
        (10, "mười"),
        (12, "mười hai"),
        (15, "mười lăm"),
        (21, "hai mươi mốt"),
        (105, "một trăm linh năm"),
        (1005, "một nghìn không trăm linh năm"),
        (2026, "hai nghìn không trăm hai mươi sáu"),
        (3_500_000, "ba triệu năm trăm nghìn"),
    ],
)
def test_number_to_vi(value, words):
    assert number_to_vi(value) == words


def test_digits_match_spoken_numbers():
    assert error_rates("tháng mười hai", "Tháng 12.")["wer"] == 0
    assert normalize_vi("giá 3.500.000 đồng") == "giá ba triệu năm trăm nghìn đồng"


def test_only_the_selected_voice_is_used():
    fosd = load("fosd")
    prefix = "FPTOpenSpeechData_Set002_V0.1_"
    assert fosd.clip_index(f"{prefix}010769.mp3") == 10769
    assert fosd.clip_index(f"{prefix}010768.mp3") is None
    assert fosd.clip_index(f"{prefix}011449.mp3") is None
    assert fosd.clip_index("FPTOpenSpeechData_Set001_V0.1_010800.mp3") is None


def test_splits_are_fixed_size_and_order_independent():
    fosd = load("fosd")
    names = [f"clip-{i}" for i in range(500)]
    splits = fosd.assign_splits(names)
    assert splits == fosd.assign_splits(names[::-1])
    assert list(splits.values()).count("test") == fosd.TEST_SIZE
    assert list(splits.values()).count("validation") == fosd.VALIDATION_SIZE


def test_evaluation_scores_and_blind_key(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "vi_text", vi_text)
    stub = types.ModuleType("text_metrics")
    exec(load("build_notebook").text_metrics_source(), stub.__dict__)  # noqa: S102
    monkeypatch.setitem(sys.modules, "text_metrics", stub)
    evaluate = load("evaluate")
    bad = [evaluate.score("xin chào việt nam", "xin chào") for _ in range(10)]
    good = [evaluate.score("xin chào việt nam", "Xin chào, Việt Nam") for _ in range(10)]
    assert evaluate.corpus_rates(bad)["wer"] == 0.5
    assert evaluate.paired_bootstrap(bad, good, 200) == {"low": -0.5, "high": -0.5, "significant": True}
    assert not evaluate.paired_bootstrap(bad, bad, 200)["significant"]
    for rows, tag in ((bad, "baseline"), (good, "finetuned")):
        for i, row in enumerate(rows):
            path = tmp_path / f"{tag}{i}.wav"
            path.write_text(tag)
            row.update(audio=str(path), text="x")
    evaluate.write_ab_test(bad, good, tmp_path / "ab")
    for pair, order in json.loads((tmp_path / "ab/key.json").read_text()).items():
        for letter, system in order.items():
            assert (tmp_path / f"ab/{pair}_{letter}.wav").read_text() == system


@pytest.mark.parametrize(
    ("notebook", "builder"),
    [("finetune_kaggle", "build_notebook"), ("finetune_asr_kaggle", "build_asr_notebook")],
)
def test_notebook_is_up_to_date_and_valid_python(notebook, builder, monkeypatch):
    monkeypatch.syspath_prepend(str(TRAINING))
    committed = json.loads((TRAINING / f"{notebook}.ipynb").read_text(encoding="utf-8"))
    assert committed == load(builder).build()
    for cell in committed["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or source.splitlines()[0].endswith(".json"):
            continue
        lines = [x for x in source.splitlines() if not x.startswith(("%", "!"))]
        compile("\n".join(lines), "cell", "exec")


def test_asr_split_keeps_held_out_voices_out_of_training():
    place = load("fosd_asr").place
    clip = "FPTOpenSpeechData_Set00{}_V0.1_{:06d}.mp3".format
    assert place(clip(2, 3772)) == ("test", "B")
    assert place(clip(2, 9200)) == ("validation", "V")
    assert place(clip(2, 11799)) is None  # same voice as a test voice
    assert place(clip(2, 3771)) is None  # too close to a voice boundary
    assert place(clip(2, 3000)) == ("train", "Set002")
    assert place(clip(1, 3772)) == ("train", "Set001")  # blocks exist only in Set002
    assert place("other.mp3") is None


def test_asr_labels_have_one_style():
    label_text = load("fosd_asr").label_text
    assert label_text("Tôi quyết tâm, “quyết tâm” lắm !") == "tôi quyết tâm quyết tâm lắm"


def test_asr_scores_group_readings_of_one_sentence(monkeypatch):
    monkeypatch.setitem(sys.modules, "evaluate_tts", types.SimpleNamespace(
        corpus_rates=None, paired_bootstrap=None, score=None
    ))
    row = {"word_errors": 1, "words": 4, "char_errors": 2, "chars": 10}
    grouped = load("evaluate_asr").by_sentence([{"text": "a", **row}, {"text": "a", **row}, {"text": "b", **row}])
    assert [g["words"] for g in grouped] == [8, 4]


def test_training_config_keeps_the_base_architecture():
    config = load("build_notebook").CONFIG
    assert config["model"]["use_mrd"] and config["model"]["sample_rate"] == load("fosd").SAMPLE_RATE
    # Piper expects JSON text here; without it diphthongs get different phoneme ids than the base voice
    assert ["a", "ɪ"] in json.loads(config["data"]["vowel_clusters"])
    load("train_piper")  # importable without the training dependencies


def test_run_shows_every_line_and_stops_on_failure(capsys):
    progress = load("progress")
    progress.run("printf '█░ 50%%\\n   in_sample_rate: 22050\\n'; echo $STAGE; echo late >&2", STAGE="train")
    assert capsys.readouterr().out.splitlines()[1:] == ["█░ 50%", "train", "late"]
    with pytest.raises(progress.subprocess.CalledProcessError):
        progress.run("false | cat")
