# Fine-tune TTS và ASR tiếng Việt

- TTS: Piper VAIS1000, notebook `finetune_kaggle.ipynb` (các mục ngay dưới đây).
- ASR: Whisper small, notebook `finetune_asr_kaggle.ipynb` ([xem cuối trang](#asr-fine-tune-whisper-small)).

**Trạng thái:** đã train 240 epoch trên Kaggle (19/12/2026, 8,5 giờ, 905 câu). Kết quả không đạt, không dùng trong app:

| ASR chấm: Whisper large-v3 | WER 60 câu FOSD | WER 50 câu benchmark | Độ giống giọng FOSD |
|---|---|---|---|
| Giọng người | 15,0% | - | 0,83 |
| Model gốc | 5,4% | 3,0% | 0,13 |
| Fine-tune | 32,7% | 23,7% | 0,82 |

Giống giọng nhưng đọc kém rõ. Nguyên nhân khả dĩ, chưa kiểm chứng: vocoder mới học khoảng 25 lượt dữ liệu, Piper cảnh báo
dưới khoảng 150 lượt thường bị underfit.

## Dữ liệu

[FPT Open Speech Dataset](https://data.mendeley.com/datasets/k9sxg2twv4/4) (Copyright 2018 FPT Corporation, FPT Public License;
cho phép sửa đổi và dùng thương mại nếu giữ thông báo bản quyền). Đọc qua mirror `doof-ferb/fpt_fosd`, có kiểm tra SHA-256.

FOSD không có mã người nói. Speaker embedding cho thấy Set002 gồm các khối liên tục khoảng 1.000 clip mỗi giọng.
Project dùng khối `010769`-`011799`, giọng đồng nhất nhất (cosine trung vị tới tâm khoảng 0,84) và SNR ước lượng khoảng 61 dB.

| Split | Clip | Phút |
|---|---|---|
| train | 910 | 56,0 |
| validation | 40 | 2,5 |
| test | 60 | 3,7 |

Đã loại 4 clip khác giọng hoặc gần như trống, 16 clip có chữ số hay chữ f/j/w/z (không chắc người đọc phát âm thế nào), 1 clip sai thời lượng.

Audio gốc 48 kHz, được chuyển về 22,05 kHz theo yêu cầu của Piper `medium`.

## Model gốc

Checkpoint train Piper VAIS1000 bản 11/2026 (`rhasspy/piper-checkpoints`, ghim revision và SHA-256), train bằng `piper-tts` 1.9.2.

Không dùng checkpoint 2023, tức giọng app dùng trước VieNeu. Nó được train với ký hiệu thanh ngang (`1`, `7`), còn bộ tách âm hiện nay
không sinh ra hai ký hiệu này: chỉ 13/1000 câu train gốc cho ra đúng chuỗi phoneme cũ. Đo trên 50 câu, trung bình 3 lượt:

| Giọng | WER (Zipformer 30M) | WER (VietASR 68M) |
|---|---|---|
| Bản 2023, phoneme thiếu thanh ngang (như app trước VieNeu) | 2,5% | 4,1% |
| Bản 2023, khôi phục thanh ngang bằng luật | 1,0% | 3,0% |
| Bản 11/2026 | 0,5% | 2,4% |

Giọng fine-tune cần `piper-tts` để chạy. sherpa-onnx không gộp nguyên âm đôi (`vowel_clusters`) như lúc train.

## Chạy trên Kaggle

1. Vào kaggle.com → Create → New Notebook → File → Import Notebook → chọn `finetune_kaggle.ipynb`.
2. Settings: Accelerator **GPU T4**, Internet **On**.
3. **Save Version → Save & Run All** để chạy nền. Notebook tự chạy thử 3 epoch cùng export và đánh giá, rồi mới train thật.
4. Tải `voiceforge_result.zip` ở mục Output. Giữ `last.ckpt` nếu muốn train tiếp.

Mặc định train 9 giờ; số epoch được tính từ tốc độ đo ở bước chạy thử. Piper gợi ý khoảng 2.000 epoch cho dữ liệu dưới 5 giờ,
nên có thể cần nhiều hơn một phiên.

Notebook được sinh từ mã nguồn: sửa `fosd.py`, `evaluate.py`, `train_piper.py` hoặc `build_notebook.py` rồi chạy
`python training/build_notebook.py`.

## Đánh giá

- WER/CER của giọng người, model gốc và model fine-tune trên cùng câu, cùng ASR. Dòng giọng người cho biết ASR tự sai bao nhiêu.
- Độ giống giọng FOSD (cosine speaker embedding). Giọng người là mức trần, model gốc là mức sàn.
- Khoảng tin cậy 95% cho chênh lệch WER. Khoảng này chứa 0 thì không kết luận là có thay đổi.
- `evaluation/ab_test`: 20 cặp nghe mù. Chấm vào `answers.csv` trước khi mở `key.json`.

## Giới hạn

- Chỉ một giọng và một nguồn thu, nên test đo câu mới chứ không đo người nói mới.
- Transcript train được lọc bằng ASR, chưa được người nghe duyệt.
- Giấy phép: dữ liệu FOSD theo FPT Public License, giọng gốc VAIS-1000 CC BY 4.0, `piper-tts` và eSpeak NG theo GPL-3.0.

## ASR: fine-tune Whisper small

**Trạng thái:** đã train 3 epoch trên Kaggle (20/12/2026, 3 giờ 10 phút). Tốt hơn Whisper small gốc nhưng kém xa Zipformer, không
dùng trong app:

| WER | Test FOSD (835 câu) | Test FLEURS (857 câu) |
|---|---|---|
| Whisper small gốc | 24,7% | 19,6% |
| Fine-tune | 20,4% | 17,9% |
| Zipformer 30M (app) | 5,3% | 6,6% |

Cuối quá trình train có dấu hiệu overfit. Tác giả Zipformer có dùng dữ liệu FPT và FLEURS để train nên điểm của nó có thể lạc quan.

| Tập | Clip | Giờ | Ghi chú |
|---|---|---|---|
| Train (FOSD) | khoảng 23.100 | 26,4 | Nhiều giọng |
| Validation (FOSD) | 200 | 0,24 | 1 giọng lạ |
| Validation (FLEURS) | 361 | 1,19 | Nguồn khác |
| Test (FOSD) | 835 | 1,11 | 4 giọng lạ |
| Test (FLEURS) | 857 | 3,0 | Nguồn khác, 347 câu do nhiều người đọc |

- **Chia theo giọng.** Set001 trộn nhiều giọng xuyên suốt nên không tách được. Các giọng giữ lại lấy từ Set002, vốn thu theo khối.
  So với mẫu 1/18 số clip ngoài khối, độ giống cao nhất là 0,59; trong cùng một khối, trung vị là 0,69-0,84.
- **Đã loại:** 388 clip im lặng nhưng vẫn có transcript, 286 câu có chữ số hoặc ký hiệu, 1.011 clip cùng giọng hoặc sát ranh giới khối,
  và các câu train trùng chữ với tập đánh giá.
- **Nhãn** là chữ thường không dấu câu, nên bản fine-tune sẽ không viết hoa và không có dấu câu.
- **Chọn bản tốt nhất** bằng WER trung bình của FOSD và FLEURS validation, không dùng tập test.

Chạy trên Kaggle giống phần TTS; mặc định train tối đa 8 giờ hoặc 3 epoch. Kết quả nằm trong `voiceforge_asr_result.zip`.
Sửa mã nguồn xong thì chạy `python training/build_asr_notebook.py`. Chỉ đưa vào app nếu thắng Zipformer 30M trên cả hai tập test.
