import pytest

from voiceforge.metrics import BENCHMARK_SET
from voiceforge.speech import error_rates
from voiceforge.vi_text import split_phrases, to_spoken

READABLE = set(" '-–abcdeghiklmnopqrstuvxyàáâãèéêìíòóôõùúýăđĩũơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ")


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("Ngày 25/12/2026", "ngày hai mươi lăm tháng mười hai năm hai nghìn không trăm hai mươi sáu"),
        ("ngày 5/4", "ngày mùng năm tháng tư"),
        ("lúc 8h30", "lúc tám giờ ba mươi"),
        ("lúc 14:05", "lúc mười bốn giờ năm"),
        ("từ 9 giờ đến 21 giờ", "từ chín giờ đến hai mươi mốt giờ"),
        ("3.500.000đ", "ba triệu năm trăm nghìn đồng"),
        ("5,2 tỷ đồng", "năm phẩy hai tỷ đồng"),
        ("$20", "hai mươi đô la"),
        ("tăng 12,5%", "tăng mười hai phẩy năm phần trăm"),
        ("10-15%", "mười đến mười lăm phần trăm"),
        ("2 - 3 giờ", "hai đến ba giờ"),
        ("tỷ số 2-1", "tỷ số hai một"),
        ("60km/h", "sáu mươi ki lô mét trên giờ"),
        ("0912345678", "không chín một hai ba bốn năm sáu bảy tám"),
        ("UBND TP.HCM", "ủy ban nhân dân thành phố hồ chí minh"),
        ("ai dùng AI", "ai dùng ây ai"),
        ("cây ATM", "cây a tê mờ"),
        ("tại VIỆT NAM", "tại việt nam"),
        ("email qua Facebook", "i meo qua phây búc"),
    ],
)
def test_to_spoken(written, spoken):
    assert to_spoken(written) == spoken


def test_every_benchmark_sentence_is_fully_readable_by_the_voice_model():
    for item in BENCHMARK_SET:
        phrases = split_phrases(to_spoken(item["text"]))
        assert phrases, item
        assert set("".join(p for p, _ in phrases)) <= READABLE, (item, phrases)


def test_phrases_keep_every_word_and_pause_at_punctuation():
    text = "vâng, đúng rồi, tôi hiểu. cảm ơn bạn!"
    phrases = split_phrases(text)
    assert phrases == [("vâng đúng rồi", 0.15), ("tôi hiểu", 0.4), ("cảm ơn bạn", 0.0)]
    assert split_phrases("...") == []


def test_loanwords_match_in_either_spelling():
    assert error_rates("gửi qua Facebook", "gửi qua phây búc")["wer"] == 0


def test_unreadable_text_is_rejected(client):
    assert client.post("/v1/tts/synthesize", json={"text": "..."}).status_code == 422
