# VoiceForge: Speech Data Pipeline và TTS tiếng Việt

## 1. Tóm tắt dự án

**Mục tiêu:** xây một hệ thống thu thập, kiểm định, xử lý và quản lý dữ liệu giọng nói có thể tái lập; sau đó dùng dữ liệu đã được duyệt để fine-tune một mô hình TTS tiếng Việt có sẵn và đánh giá chất lượng đầu ra.

**Thông điệp phỏng vấn:** “Tôi không bắt đầu bằng việc huấn luyện TTS từ số 0. Tôi xây pipeline dữ liệu trước, dùng một mô hình pretrained có giấy phép phù hợp làm baseline, rồi fine-tune khi dữ liệu và tiêu chí đánh giá đã đủ tốt. Cách này thực tế hơn về dữ liệu, GPU, thời gian và khả năng kiểm soát chất lượng.”

- Phạm vi bản portfolio: một giọng tiếng Việt, một speaker, văn bản tiếng Việt chuẩn hóa, sinh lời nói từ văn bản.
- Thành phần chính: thu âm có đồng thuận, nhập audio có giấy phép, chuẩn hóa, VAD/chia đoạn, ASR hỗ trợ tạo transcript nháp, kiểm tra chất lượng, duyệt thủ công, quản lý phiên bản dataset, fine-tune/evaluate TTS.
- Không tuyên bố tạo mô hình TTS từ đầu hoặc đạt chất lượng production nếu chưa có thực nghiệm tương ứng.

## 2. Vì sao không huấn luyện từ đầu?

Huấn luyện TTS từ đầu cần lượng dữ liệu có transcript chính xác và đồng nhất lớn, compute GPU, chuyên môn về kiến trúc/huấn luyện âm thanh, cùng nhiều vòng đánh giá. Chất lượng thấp có thể xuất phát từ dữ liệu, transcript, chuẩn hóa tiếng Việt, alignment, cấu hình train hoặc model; vì vậy khởi đầu từ số 0 khiến khó cô lập nguyên nhân.

### Lộ trình khuyến nghị

1. **MVP:** dựng pipeline dữ liệu, lấy một mô hình TTS pretrained mã nguồn mở có giấy phép thương mại/phi thương mại phù hợp, chạy inference baseline.
2. **Fine-tuning:** fine-tune trên một tập dữ liệu giọng Việt được cấp phép, có transcript đã kiểm định. Nếu dữ liệu ít, thử speaker adaptation/LoRA hoặc phương pháp tinh chỉnh được model hỗ trợ.
3. **So sánh:** cùng tập test, cùng câu đầu vào, so baseline và fine-tuned bằng metric tự động và nghe đánh giá mù.
4. **Mở rộng:** thêm giọng, vùng miền hoặc phong cách chỉ sau khi pipeline một giọng hoạt động ổn định.
5. **Huấn luyện từ đầu:** chỉ xem xét khi có dữ liệu lớn, quyền sử dụng rõ, compute phù hợp và lý do sản phẩm cần kiến trúc/khả năng mà model có sẵn không đáp ứng.

**Lưu ý chọn model:** kiểm tra model card, license của code và weights, yêu cầu dữ liệu, ngôn ngữ hỗ trợ, khả năng fine-tune, VRAM, tốc độ inference và điều khoản sử dụng giọng. Không chọn model chỉ vì điểm benchmark hoặc demo nghe hay.

## 3. Mục tiêu và tiêu chí hoàn thành

### Mục tiêu kỹ thuật

- Nhập audio từ thu âm nội bộ có đồng thuận hoặc nguồn online có giấy phép và nguồn gốc xác minh được.
- Chuẩn hóa audio thành định dạng thống nhất, lưu metadata và checksum.
- Tạo transcript nháp bằng ASR, nhưng luôn giữ bước người duyệt trước khi dữ liệu vào tập train.
- Phát hiện lỗi phổ biến: file hỏng, im lặng, clipping, quá ngắn/dài, speech không rõ, transcript trống, lệch transcript-audio, trùng lặp.
- Tách train/validation/test theo speaker/session để hạn chế rò rỉ dữ liệu.
- Chạy baseline TTS, fine-tune một model phù hợp, tái lập được cấu hình và checkpoint.
- Báo cáo chất lượng, lỗi, thời gian xử lý, tỷ lệ phải duyệt lại và giới hạn của kết quả.

### Definition of Done cho portfolio

- Có sơ đồ kiến trúc, README hướng dẫn chạy, Docker Compose, cấu hình mẫu và data card.
- Có pipeline ingest → validate → preprocess → ASR draft → human review → dataset version.
- Có báo cáo QC với số liệu thực đo trên dataset nhỏ được phép sử dụng.
- Có inference baseline và fine-tuned cùng bộ câu kiểm thử.
- Có bảng metric tự động, mẫu nghe so sánh và ghi rõ đánh giá chủ quan.
- Có theo dõi nguồn dữ liệu, consent/license, phiên bản dữ liệu/model và cấu hình.
- Không đưa dữ liệu cá nhân/giọng nói người khác lên repo hoặc demo công khai khi chưa được phép.

## 4. Luồng xử lý tổng thể

```mermaid
flowchart TD
    A[Thu âm có đồng thuận] --> C[Ingest và kiểm tra nguồn]
    B[Audio online có giấy phép] --> C
    C --> D[Checksum, metadata, lưu raw bất biến]
    D --> E[Chuẩn hóa audio]
    E --> F[VAD và chia đoạn]
    F --> G[ASR tạo transcript nháp]
    G --> H[QC tự động]
    H --> I[Người duyệt transcript và audio]
    I --> J[Dataset version và split]
    J --> K[Baseline TTS]
    J --> L[Fine-tune TTS]
    K --> M[Đánh giá tự động và nghe]
    L --> M
    M --> N[Model registry và báo cáo]
```

## 5. Thu thập dữ liệu

### 5.1 Thu âm thủ công

- Chuẩn bị kịch bản câu đa dạng: âm đầu/cuối, thanh điệu, số, ngày tháng, tên riêng, chữ viết tắt, câu hỏi, câu dài/ngắn.
- Ghi rõ mục tiêu giọng: tiếng Việt chuẩn hoặc vùng miền cụ thể; tốc độ và phong cách đọc trung tính.
- Dùng phòng yên tĩnh, micro cố định, khoảng cách nhất quán; ghi âm WAV mono, ưu tiên 16-bit PCM và sample rate theo yêu cầu model (ví dụ 22.05 kHz hoặc 24 kHz).
- Thu metadata: `speaker_id` giả danh, `session_id`, ngày ghi, thiết bị, sample rate, kịch bản, consent version, quyền sử dụng, người vận hành.
- Cho người đọc nghe lại một số mẫu; thu lại đoạn nhiễu, sai lời hoặc phát âm bất thường.
- Consent phải nêu mục đích, phạm vi lưu trữ, quyền rút lại, có/không dùng để huấn luyện và có/không chia sẻ demo.

### 5.2 Thu thập tự động qua mạng

- Chỉ nhận dữ liệu có license/điều khoản cho phép đúng mục đích; lưu URL nguồn, ngày lấy, license, attribution và checksum.
- Tuân thủ robots.txt, điều khoản dịch vụ, giới hạn truy cập và pháp luật; không vượt paywall hoặc lấy nội dung riêng tư.
- Không mặc định rằng audio công khai đồng nghĩa với quyền dùng để train hoặc clone giọng.
- Lưu bản ghi provenance theo từng file để có thể loại bỏ dữ liệu khi license không hợp lệ.

### 5.3 Mẫu metadata

| Trường | Ý nghĩa |
|---|---|
| `utterance_id` | ID duy nhất, không chứa thông tin cá nhân |
| `audio_path` | Đường dẫn object storage hoặc file nội bộ |
| `transcript` | Transcript đã duyệt |
| `speaker_id` | Mã giả danh; không lưu tên thật trong dataset train |
| `language` / `locale` | Ví dụ `vi-VN`, vùng giọng nếu biết và được phép |
| `duration_sec` | Thời lượng audio |
| `sample_rate_hz` | Sample rate gốc/chuẩn hóa |
| `source_type` | `recorded` hoặc `licensed_online` |
| `source_ref` | Consent record hoặc URL/license reference |
| `qc_status` | `pending`, `passed`, `rejected`, `needs_review` |
| `split` | `train`, `validation`, `test` |
| `dataset_version` | Phiên bản dataset tạo ra bản ghi |

## 6. Làm sạch và xử lý audio

### Các bước

1. Kiểm tra codec, số kênh, sample rate, duration, file rỗng/hỏng.
2. Chuyển sang mono và sample rate mục tiêu; giữ bản gốc bất biến.
3. Chuẩn hóa biên độ khi cần, không áp dụng noise reduction mạnh làm biến dạng giọng.
4. Dùng VAD để phát hiện vùng speech và khoảng lặng; tạo segment với ngưỡng tối thiểu/tối đa theo model.
5. Tạo waveform/spectrogram phục vụ kiểm tra; không cắt cụt âm đầu/cuối.
6. Chạy ASR tạo transcript nháp; transcript gốc và transcript ASR phải là hai trường riêng.
7. Kiểm tra text/audio mismatch bằng ASR confidence, độ dài transcript, tỷ lệ ký tự/speech duration và review thủ công.
8. Chạy kiểm tra duplicate bằng checksum và fingerprint/perceptual similarity; tránh loại nhầm các câu giống nhau nhưng khác speaker.
9. Chỉ xuất manifest training từ các mẫu `passed` và có quyền sử dụng hợp lệ.

### Chuẩn hóa tiếng Việt

- Quy định viết hoa, dấu câu, chữ số, ngày giờ, tiền tệ, đơn vị đo, chữ viết tắt và cách đọc từ tiếng Anh.
- Tách **text hiển thị** khỏi **spoken form** khi cách đọc khác cách viết.
- Không tự động bỏ dấu, đổi chính tả hoặc chuẩn hóa tên riêng khi chưa có quy tắc và kiểm duyệt.
- Lưu phiên bản text normalizer; thay đổi quy tắc có thể làm thay đổi cách phát âm và kết quả train.

## 7. Kiểm soát chất lượng dữ liệu

### QC tự động

- Tệp đọc được, thời lượng trong ngưỡng, sample rate/channel đúng.
- Clipping, peak, RMS/loudness, tỷ lệ silence và noise estimate.
- VAD speech duration so với tổng thời lượng.
- ASR confidence và chỉ số lệch transcript tham khảo (WER/CER trên phần được người duyệt).
- Transcript rỗng, ký tự lỗi, ký tự lạ, lặp từ bất thường, câu quá dài/ngắn.
- Trùng file qua SHA-256; near-duplicate qua audio fingerprint.
- Phân phối độ dài câu, speaker, phiên thu, vùng giọng và các nhóm câu; phát hiện mất cân bằng.

### QC thủ công

Người duyệt nghe audio đồng thời đọc transcript, đánh dấu:

- Đúng lời / sai lời / thiếu hoặc thừa từ.
- Có nhiều người nói, tiếng nền, nhạc hoặc tiếng vọng.
- Phát âm không tự nhiên, đọc nhầm, ngập ngừng hoặc cảm xúc ngoài mục tiêu.
- Đầu/cuối câu bị cắt, VAD chia sai.
- Có dữ liệu cá nhân nhạy cảm hoặc giọng chưa có consent phù hợp.

### Nguyên tắc

- ASR chỉ hỗ trợ gán nhãn, không được xem là ground truth.
- Tách `pass`, `reject`, `needs_review`; không ép mọi mẫu vào train.
- Đặt ngưỡng ban đầu rồi hiệu chỉnh qua review sample; ghi lại lý do mỗi lần reject.
- Báo cáo tỷ lệ lỗi và tỷ lệ reviewer disagreement, không chỉ báo cáo số giờ audio.

## 8. Dataset split và quản trị phiên bản

- Chia theo `speaker_id` hoặc ít nhất theo session, không chia ngẫu nhiên từng câu nếu cùng speaker/session có thể lọt vào nhiều split.
- Test set khóa riêng, không dùng chọn checkpoint/hyperparameter.
- Gắn phiên bản cho raw manifest, transcript, normalizer, preprocessing config và split.
- Mỗi lần export dataset sinh manifest bất biến, số lượng mẫu, tổng giờ, checksum, QC summary và changelog.
- Raw data có quyền truy cập hạn chế; dataset public chỉ chứa dữ liệu được phép phát hành.

## 9. Fine-tune và đánh giá TTS

### Quy trình

1. Chọn pretrained TTS hỗ trợ tiếng Việt hoặc adaptation phù hợp; xác minh license và model card.
2. Chạy baseline trên bộ câu test trước khi train.
3. Chốt tập train/validation/test và cấu hình preprocessing tương thích model.
4. Fine-tune theo hướng dẫn model; thử một cấu hình nhỏ trước, theo dõi loss và sample nghe định kỳ.
5. Lưu checkpoint, seed, dependency versions, config, dataset version và GPU/runtime.
6. Chọn checkpoint bằng validation và nghe đánh giá; không tối ưu chỉ theo training loss.
7. So sánh baseline và fine-tuned trên đúng cùng prompt/câu test.

### Chỉ số

| Nhóm | Cách đo | Diễn giải |
|---|---|---|
| Độ chính xác nội dung | ASR đầu ra TTS rồi tính WER/CER | Phản ánh từ bị sai/mất/thêm; phụ thuộc chất lượng ASR tiếng Việt |
| Độ tự nhiên | MOS hoặc preference test với người nghe | Cần hướng dẫn thống nhất, đủ người nghe; báo cáo cách lấy mẫu |
| Độ giống speaker | Speaker embedding similarity, nếu phù hợp và có consent | Chỉ số phụ trợ, không thay đánh giá người nghe |
| Tốc độ | RTF, latency p50/p95 | RTF < 1 nghĩa là tổng hợp nhanh hơn thời lượng audio trên cấu hình đo |
| Độ ổn định | Tỷ lệ lỗi, timeout, audio rỗng, lỗi phát âm | Đo trên nhiều câu và nhiều lần chạy |
| Độ bao phủ | Theo nhóm câu/âm vị/độ dài/số/tên riêng | Tìm vùng dữ liệu hoặc phát âm còn yếu |

Không bịa điểm số trước khi chạy; công bố quy mô test, thiết bị, model, sampling settings và giới hạn đánh giá.

## 10. Kiến trúc triển khai portfolio

### Bản MVP đơn máy

- Python 3.11+
- FastAPI: upload, trạng thái job, dataset manifest và inference API.
- PostgreSQL: metadata, trạng thái QC, dataset versions; không lưu audio binary trong DB.
- Local filesystem hoặc S3-compatible object storage: raw, processed, exports.
- Redis + Celery/RQ: xử lý nền cho decode, VAD, ASR và QC.
- Docker Compose: API, worker, PostgreSQL, Redis, object storage tùy chọn.
- Streamlit hoặc giao diện nhỏ: nghe audio, xem transcript, accept/reject/edit.
- CLI: ingest batch, run pipeline, export dataset, evaluate model.

### Luồng job

`uploaded → validated → preprocessing → asr_draft → qc_pending → human_review → approved/rejected → dataset_exported`

Các job cần idempotent, có retry có giới hạn, log có `job_id`/`utterance_id`, lưu lỗi có thể xử lý lại. Không đưa audio hoặc transcript nhạy cảm vào log.

### Cấu trúc repo gợi ý

```text
voiceforge/
├── app/
│   ├── api/
│   ├── db/
│   ├── schemas/
│   ├── services/
│   └── workers/
├── pipeline/
│   ├── ingest/
│   ├── audio/
│   ├── vad/
│   ├── asr/
│   ├── qc/
│   └── export/
├── tts/
│   ├── baseline.py
│   ├── finetune.py
│   ├── inference.py
│   └── evaluation.py
├── reviewer_ui/
├── configs/
├── migrations/
├── tests/
├── data/                 # gitignored; chỉ dữ liệu được phép
├── Dockerfile
├── compose.yaml
├── Makefile
└── README.md
```

## 11. API đề xuất

- `POST /v1/utterances`: upload file + metadata/provenance.
- `GET /v1/utterances/{id}`: trạng thái và QC summary.
- `POST /v1/utterances/{id}/process`: enqueue preprocess/ASR/QC.
- `PATCH /v1/utterances/{id}/review`: transcript correction, pass/reject và reason.
- `POST /v1/datasets/exports`: tạo export theo version/split/filter.
- `GET /v1/datasets/{version}`: manifest metadata và QC summary.
- `POST /v1/tts/synthesize`: text → audio với model/version cụ thể.
- `POST /v1/evaluations`: chạy evaluation trên test manifest.

API cần auth, giới hạn kích thước/loại file, kiểm tra MIME thực tế, rate limit, audit trail và phân quyền. Không public endpoint clone giọng người khác.

## 12. Bảo mật, quyền riêng tư và trách nhiệm

- Có consent rõ cho thu âm và mục đích huấn luyện; tách quyền dùng nội bộ khỏi quyền phát hành công khai.
- Hạn chế quyền truy cập raw audio; mã hóa khi lưu/truyền nếu triển khai ra môi trường dùng thật.
- Dùng speaker ID giả danh; tách thông tin định danh khỏi dữ liệu train.
- Có retention/deletion policy và quy trình xử lý yêu cầu rút consent.
- Không dùng giọng người khác để tạo bản sao giọng khi chưa được cho phép.
- Kiểm tra license riêng cho dữ liệu, code, weights và voice samples.
- Thêm cảnh báo/nhãn nguồn khi demo audio tổng hợp để tránh gây hiểu nhầm.

## 13. Kế hoạch triển khai theo giai đoạn

### Giai đoạn 1 — Thiết kế và dữ liệu thử (1–2 ngày)

- Chọn một speaker có đồng thuận, phạm vi nội dung, quy tắc transcript và model mục tiêu.
- Tạo schema metadata, consent/provenance record, data card.
- Thu một tập nhỏ có kiểm soát hoặc dùng corpus có license rõ.

### Giai đoạn 2 — Ingest, preprocess, QC (3–5 ngày)

- Implement CLI/API ingest, checksum, chuẩn hóa audio, VAD và report QC.
- Thêm ASR transcript nháp và giao diện duyệt tối thiểu.
- Kiểm tra lỗi trên audio sạch, nhiễu, file sai định dạng, im lặng và câu bị cắt.

### Giai đoạn 3 — Dataset export và baseline (2–3 ngày)

- Export manifest phiên bản hóa, split chống leakage.
- Chạy model pretrained, lưu sample và cấu hình inference.
- Xây script tạo WER/CER, RTF và gói câu nghe đánh giá.

### Giai đoạn 4 — Fine-tune và báo cáo (tùy GPU/dữ liệu)

- Fine-tune theo tài liệu model đã chọn; theo dõi VRAM, thời gian, checkpoint.
- So sánh baseline với fine-tuned cùng test set.
- Ghi rõ chất lượng dữ liệu, giới hạn lượng mẫu và kế hoạch cải thiện.

## 14. Rủi ro kỹ thuật và cách trả lời

| Rủi ro | Cách giảm thiểu |
|---|---|
| Transcript ASR sai | Chỉ là bản nháp; human review; audit mẫu theo confidence thấp và nhóm câu khó |
| Dữ liệu mạng không rõ quyền | Chặn ingest nếu thiếu license/provenance; ưu tiên tự thu có consent |
| Tiếng Việt chuẩn hóa không nhất quán | Version hóa text normalizer; thống nhất spoken form; review tên riêng/số liệu |
| Dataset nhỏ hoặc lệch giọng | Báo rõ phạm vi; mở rộng có kiểm soát; không khẳng định tổng quát ngoài speaker/domain |
| Train loss tốt nhưng giọng kém | Nghe mẫu, đo trên held-out set, xem alignment/phát âm và so baseline |
| Leakage giữa train/test | Split theo speaker/session, khóa test set |
| GPU hạn chế | Inference CPU/GPU theo model; chọn adaptation nhẹ, batch nhỏ, mixed precision nếu được hỗ trợ |
| Fine-tuning làm giảm chất lượng | Giữ baseline/checkpoint; so sánh regression; chọn checkpoint theo validation + nghe |

## 15. Câu hỏi phỏng vấn có thể gặp

**Vì sao không tự xây model TTS từ đầu?**  
Vì mục tiêu portfolio là chứng minh khả năng xây pipeline dữ liệu và triển khai quy trình speech có kiểm soát. Pretrained + fine-tune giúp giảm yêu cầu dữ liệu/compute và cho phép đánh giá lợi ích của dữ liệu. Chỉ train từ đầu khi có đủ dữ liệu, tài nguyên và lý do sản phẩm rõ.

**ASR có thể tự gán nhãn toàn bộ không?**  
ASR giúp tạo transcript nháp và ưu tiên mẫu cần review, nhưng không phải nhãn chuẩn. Sai transcript sẽ làm hỏng supervision của TTS, nhất là dấu thanh, tên riêng, số và từ tiếng Anh.

**Bạn đánh giá dữ liệu tốt bằng cách nào?**  
Kết hợp kiểm tra định dạng/tín hiệu, VAD, clipping/noise, transcript mismatch, trùng lặp, phân phối dataset và review nghe. Báo cáo tỷ lệ pass/reject/review cùng lý do.

**Bạn tránh data leakage thế nào?**  
Tách theo speaker hoặc session, giữ test set riêng và không dùng nó để chọn checkpoint hay chỉnh hyperparameter.

**Metric nào quan trọng cho TTS?**  
WER/CER qua ASR để kiểm tra nội dung, MOS/preference để đánh giá tự nhiên, RTF/latency cho vận hành, cùng kiểm tra phát âm theo nhóm câu. Không có một metric đơn lẻ đủ thay đánh giá nghe.

**Làm sao xử lý dữ liệu online?**  
Chỉ ingest khi xác định được license cho mục đích train, lưu provenance, tuân thủ điều khoản/robots và loại dữ liệu không rõ quyền. Publicly accessible không đồng nghĩa với quyền dùng để huấn luyện.

**Khi model phát âm sai tên riêng hoặc chữ số?**  
Kiểm tra text normalization/spoken form, độ phủ ví dụ trong dữ liệu, transcript và cách chia đoạn; tạo test set chuyên biệt. Có thể xử lý normalization trước TTS nếu quy tắc sản phẩm cho phép.

**Bạn cải thiện pipeline theo hướng nào?**  
Theo dõi thời gian/job failure, retry và idempotency; dùng QC để ưu tiên review; chạy batch/worker; cache kết quả theo checksum + config version; theo dõi chi phí và throughput.

## 16. Cách trình bày dự án trong CV sau khi đã làm thật

Chỉ điền số liệu sau khi chạy và đo được:

> Built a versioned Vietnamese speech-data pipeline for licensed/consented recordings, including audio validation, VAD segmentation, ASR-assisted transcript drafting, human review, and dataset QC. Fine-tuned a pretrained TTS model on **[X hours / Y utterances]** and evaluated it against a held-out **[speaker/session]** test set using **[WER/CER, MOS/preference, RTF]**.

Nếu chỉ hoàn thành pipeline mà chưa fine-tune, ghi đúng phạm vi: “implemented speech data ingestion, preprocessing, QC, and human-review workflow; evaluated pretrained TTS baseline.”

## 17. Phạm vi MVP nên làm trước

1. Một speaker, một locale tiếng Việt, một nguồn dữ liệu hợp lệ.
2. Ingest WAV + metadata + consent/provenance.
3. Validate → resample → VAD → ASR draft → QC report.
4. Màn duyệt transcript/audio với pass/reject/edit.
5. Export dataset version và split theo session.
6. Chạy pretrained TTS baseline.
7. Fine-tune nếu model/license/dữ liệu/GPU cho phép.
8. So sánh cùng bộ test và xuất report.

MVP này khớp trực tiếp với các trách nhiệm trong JD, đồng thời cho thấy nền tảng backend/production của ứng viên mà không phóng đại kinh nghiệm TTS.

---

# Cập nhật triển khai: ngôn ngữ, dataset, model, môi trường và metric

Phần này chốt một lựa chọn thực tế cho bản portfolio. Đây là cấu hình đề xuất; cần kiểm tra lại model card, license và phiên bản phần mềm tại thời điểm triển khai.

## 18. Phạm vi project đã chốt

- **Ngôn ngữ:** tiếng Việt `vi-VN`.
- **Mục tiêu TTS:** một giọng đọc tiếng Việt rõ, ổn định; bản MVP không làm voice cloning và không tuyên bố hỗ trợ nhiều vùng giọng.
- **Môi trường thực nghiệm:** bắt đầu bằng **Kaggle Notebook GPU** để nạp dataset công khai và lưu notebook/artifact trong cùng môi trường. Có thể dùng **Google Colab** nếu Kaggle thiếu GPU, bộ nhớ, dung lượng hoặc cần nối Google Drive. Không chạy train nặng trên CPU Mac.
- **Dataset chính cho TTS:** **FPT Open Speech Dataset (FOSD)**, khoảng 30 giờ, 25,921 đoạn audio tiếng Việt cùng transcript và mốc bắt đầu/kết thúc. Trang Mendeley mô tả audio MP3, transcript UTF-8 và điều khoản FPT Public License cho phép sử dụng, sửa đổi, phân phối kể cả thương mại với điều kiện giữ thông báo bản quyền/permission.
- **Dataset phụ để smoke test ASR/QC:** **VIVOS**, khoảng 15 giờ tiếng Việt, đã có audio/transcript; nguồn chính thức ghi rõ chỉ dùng cho mục đích học thuật và license CC BY-NC-SA 4.0. Không trộn vào project có mục đích thương mại; nếu dùng trong portfolio thì ghi attribution và tuân thủ share-alike.

### Nguồn tham khảo chính

- FOSD (trang dataset và license): https://data.mendeley.com/datasets/k9sxg2twv4/4
- VIVOS (mô tả, giới hạn sử dụng và license): https://zenodo.org/records/7068130
- Kaggle Notebook docs (GPU): https://www.kaggle.com/docs/notebooks
- Kaggle efficient GPU usage: https://www.kaggle.com/docs/efficient-gpu-usage

**Không dùng dataset có license không rõ, mâu thuẫn hoặc không cho phép mục đích dự án.** Dataset public không mặc nhiên cho phép commercial use. Không dùng dữ liệu online thu thập tùy tiện làm nguồn train. Nếu mở rộng bằng web ingestion, cần allowlist nguồn, kiểm tra điều khoản/license, lưu provenance và từ chối dữ liệu không đủ quyền.

## 19. Dataset đã có nhãn chưa?

**Có.** FOSD cung cấp cặp audio–transcript và mốc thời gian của từng phát ngôn; tức đã có nhãn nội dung lời nói ở cấp utterance. Không cần tự gán nhãn toàn bộ từ đầu.

Tuy nhiên, “đã có transcript” không có nghĩa là mọi mẫu đều sạch và chính xác tuyệt đối. Pipeline vẫn phải:

1. Đọc file audio và metadata, đối chiếu tên file/ID với transcript.
2. Kiểm tra file lỗi, thời lượng, sample rate, kênh, im lặng, clipping và vùng speech.
3. Dùng ASR chạy lại để tạo **transcript kiểm tra độc lập**, không ghi đè transcript gốc.
4. Tính chênh lệch transcript tham chiếu và ASR hypothesis để xếp hàng ưu tiên review.
5. Người duyệt nghe các trường hợp lệch nhiều, câu quá ngắn/dài, tên riêng, số, từ tiếng Anh hoặc mẫu QC cảnh báo; sửa transcript nếu cần.
6. Gắn nhãn `passed`, `rejected`, `needs_review`; chỉ `passed` mới được export sang train.

### Nhãn trong project

- `reference_text`: transcript gốc từ FOSD, giữ bất biến.
- `asr_hypothesis`: transcript do ASR tạo ra để đối chiếu.
- `approved_text`: transcript sau khi người duyệt xác nhận/sửa.
- `qc_status`: trạng thái QC.
- `start_time`, `end_time`: mốc segment nếu có trong metadata gốc.
- `review_reason`: lý do sửa/loại/chuyển review.

ASR là công cụ hỗ trợ kiểm tra, không phải người gán nhãn chuẩn. Tập dữ liệu đã được gán transcript nên mục tiêu project là **kiểm định và cải thiện nhãn**, không tuyên bố tự động gán nhãn tất cả.

## 20. Model TTS được dùng

### Lựa chọn đề xuất: VITS tiếng Việt pretrained rồi fine-tune

Dùng checkpoint VITS có hỗ trợ tiếng Việt và recipe fine-tune được tác giả công bố; sau đó fine-tune trên các cặp `audio + approved_text` của FOSD. Trước khi chọn checkpoint cụ thể, kiểm tra:

- Có hỗ trợ tiếng Việt và cách chuẩn hóa văn bản phù hợp.
- Model card ghi rõ nguồn training data và license của weights/code.
- Cho phép fine-tuning và mục đích dùng trong portfolio.
- Có recipe tương thích phiên bản PyTorch/Python và GPU khả dụng.
- Khả năng xử lý speaker: nếu checkpoint là multi-speaker, xác định speaker ID/embedding; không gộp speaker mà bỏ metadata.

**VITS** là kiến trúc neural TTS end-to-end, thường gồm text/phoneme encoder, latent/acoustic modeling và waveform decoder; không bắt buộc phải tạo mel-spectrogram rồi chạy vocoder riêng như một số pipeline khác. Cấu trúc chính xác phụ thuộc implementation/checkpoint.

Nếu không tìm được checkpoint tiếng Việt có license và recipe fine-tune đủ rõ, phương án thay thế là **FOSD + recipe Tacotron 2 tiếng Việt đã công bố** để tái lập baseline; đây là lựa chọn học thuật/portfolio dễ giải thích nhưng có thể cũ hơn về kiến trúc và chất lượng triển khai. Không ghi “đã fine-tune VITS” cho tới khi notebook thật sự chạy thành công.

### Không train từ đầu trong MVP

FOSD khoảng 30 giờ là hữu ích cho thử nghiệm TTS tiếng Việt, nhưng với một dự án cá nhân thì transfer learning/fine-tune pretrained model có rủi ro và chi phí thấp hơn. Train từ đầu cần nhiều quyết định về kiến trúc, tokenizer/phonemizer, alignment, vocoder, dữ liệu và GPU, khó phân biệt lỗi model với lỗi pipeline. Project chọn pretrained + fine-tuning để tập trung vào đúng JD: chất lượng dữ liệu, pipeline, đánh giá và phối hợp model.

## 21. ASR model và cách dùng

Chọn một model ASR pretrained hỗ trợ tiếng Việt, chẳng hạn Whisper multilingual, làm **công cụ QC transcript**, không phải mục tiêu chính để train trong project. Lưu tên checkpoint, phiên bản thư viện, cấu hình decoding và ngày chạy để kết quả tái lập được.

ASR sinh `asr_hypothesis`. So sánh với `reference_text`/`approved_text` để tính WER/CER; các mẫu có sai khác cao được đẩy lên review. Do ASR cũng có thể sai, không tự động kết luận transcript gốc sai chỉ dựa trên WER/CER.

## 22. Kaggle hay Google Colab?

### Bắt đầu với Kaggle

- Dùng Kaggle Notebook GPU cho lần chạy đầu: môi trường notebook tiện, dataset public có thể gắn làm input, artifact/checkpoint có thể lưu ở output.
- Kaggle có quota, giới hạn session, GPU và storage thay đổi theo tài khoản/thời điểm. Kiểm tra quota trong tài khoản trước khi chạy; không giả định luôn có một loại GPU hoặc số giờ cố định.
- Đặt checkpoint và log thường xuyên vào khu vực output/persistent phù hợp; session bị ngắt thì có thể resume.
- FOSD tổng dung lượng và giải nén có thể chiếm đáng kể storage; kiểm tra dung lượng trước khi tải toàn bộ. Có thể bắt đầu với subset nhỏ để chạy pipeline, sau đó chạy toàn bộ.

### Chuyển sang Colab khi cần

Dùng Colab khi Kaggle không cấp GPU phù hợp/đủ quota, cần lưu dữ liệu trong Google Drive hoặc muốn làm notebook tương tác. Runtime miễn phí có giới hạn và có thể ngắt; không xem Drive mount như ổ đĩa tốc độ cao để train trực tiếp. Copy dữ liệu cần đọc nhiều sang runtime local khi phù hợp và checkpoint định kỳ về Drive.

### Nguyên tắc vận hành notebook

- Bắt đầu bằng 100–500 mẫu cho smoke test pipeline, sau đó subset vài giờ audio để thử recipe.
- Pin dependencies và ghi GPU/runtime; notebook phải có bước khôi phục checkpoint.
- Lưu output trung gian, config và log; không chỉ dựa vào trạng thái RAM của phiên.
- GPU thực tế và VRAM phụ thuộc phiên được cấp. Kiểm tra bằng `nvidia-smi`; giảm batch size hoặc dùng mixed precision nếu recipe hỗ trợ.
- Chỉ chạy fine-tune toàn bộ sau khi loader, preprocessing, train step, checkpoint và inference đã hoạt động trên subset.

## 23. Metric: dùng gì, không dùng gì?

Danh sách metric phân loại/hồi quy/RAG/LLM là kiến thức nền hữu ích, nhưng không dùng tất cả cho mọi project. Với TTS, metric chính phải phản ánh **độ đúng nội dung, chất lượng nghe và tốc độ sinh tiếng nói**.

| Metric | Vai trò trong project | Cách hiểu |
|---|---|---|
| **WER** | Metric nội dung chính | Chạy ASR trên audio TTS, so transcript ASR với câu đầu vào; tính lỗi thay thế, xóa, chèn trên số từ. Thấp hơn thường tốt hơn. |
| **CER** | Metric nội dung bổ trợ | Tương tự WER nhưng tính theo ký tự; hữu ích khi ranh giới từ tiếng Việt hoặc chuẩn hóa có thể ảnh hưởng kết quả. Thấp hơn thường tốt hơn. |
| **MOS** | Chất lượng cảm nhận | Người nghe chấm độ tự nhiên/chất lượng theo thang đã định; báo số người nghe, số câu, cách lấy mẫu và độ bất định. Không thể thay bằng loss. |
| **Preference / AB test** | So sánh hai model | Người nghe chọn audio A/B hoặc đánh giá tie; hữu ích để so baseline và fine-tuned. Hoán đổi thứ tự audio để giảm thiên lệch. |
| **RTF và latency p50/p95** | Hiệu năng | Thời gian tạo audio chia cho độ dài audio, cộng latency theo mẫu; thấp hơn thường nhanh hơn. Báo GPU/CPU và cấu hình sinh. |
| **Tỷ lệ lỗi theo nhóm** | Chẩn đoán | Báo riêng số, tên riêng, câu dài, dấu câu, từ mượn/tiếng Anh và các hiện tượng thanh điệu. |
| **Training/validation loss** | Theo dõi train | Dùng theo recipe model để phát hiện hội tụ/overfit; không phải kết luận cuối về chất lượng giọng. |

### Không dùng trực tiếp trong báo cáo TTS

- **Accuracy, Precision, Recall, F1, ROC-AUC:** metric classification; chỉ dùng nếu có một tác vụ phụ thành phân loại rõ ràng (ví dụ classifier phát hiện file clipping), không phải đánh giá giọng TTS tổng thể.
- **MAE, MSE, RMSE, R²:** metric regression; có thể một số loss nội bộ mô hình dùng phép đo sai số liên tục, nhưng không cho biết người nghe thấy giọng tự nhiên hay lời đọc đúng không.
- **Precision@K, Recall@K, MRR, NDCG:** retrieval/ranking; không phù hợp với sinh audio.
- **Perplexity, BLEU, ROUGE:** ngôn ngữ/machine translation/summarization; không đo trực tiếp chất lượng waveform TTS.

### Công thức báo cáo tối thiểu

- `WER = (S + D + I) / N`, trong đó S là thay thế, D là xóa, I là chèn, N là số từ tham chiếu.
- `CER = (S_char + D_char + I_char) / N_char`.
- `RTF = thời_gian_sinh_audio / thời_lượng_audio_đầu_ra`.
- Báo MOS/preference trên mẫu test cố định, không cherry-pick câu tốt.

**Cẩn trọng với WER/CER tiếng Việt:** thống nhất tiền xử lý văn bản trước khi so sánh (Unicode NFC, viết hoa, dấu câu, chữ số/chữ đọc thành lời, khoảng trắng và quy tắc tách từ). Lưu nguyên văn bản gốc và normalized text để kết quả có thể tái lập.

### Evaluation protocol

1. Khóa test set theo speaker/session, không dùng để chọn checkpoint.
2. Sinh audio baseline và fine-tuned cho cùng danh sách câu, cùng điều kiện decoding.
3. Tính WER/CER qua cùng ASR checkpoint và cùng text normalization.
4. Lấy mẫu nghe mù A/B; nếu làm MOS, dùng hướng dẫn và thang điểm nhất quán.
5. Báo RTF/latency cùng loại GPU, batch size, sample rate, độ dài câu và settings.
6. Báo cả metric tổng thể lẫn phân tích lỗi; không tuyên bố cải thiện nếu chỉ một metric tốt lên nhưng chất lượng nghe hoặc độ đúng nội dung giảm.

## 24. Quy trình fine-tune cụ thể

1. Tải FOSD từ trang phát hành chính thức; ghi dataset version, URL, license notice, checksum và ngày tải.
2. Parse audio/transcript/timestamps thành manifest; giữ raw audio và transcript gốc bất biến.
3. Chuẩn hóa audio theo yêu cầu của checkpoint; không resample tùy tiện nếu recipe yêu cầu sample rate cụ thể.
4. Chuẩn hóa text bằng quy tắc versioned; tạo `approved_text` sau QC.
5. Split train/validation/test theo speaker/session theo khả năng metadata; không để utterance cùng speaker/session lọt ngẫu nhiên sang nhiều split nếu mục tiêu là đo generalization.
6. Chạy inference pretrained trên tập test trước fine-tune để có baseline.
7. Fine-tune pretrained checkpoint bằng recipe chính thức, khởi đầu subset nhỏ; theo dõi loss, checkpoint, VRAM và sample nghe.
8. Chọn checkpoint trên validation, không chọn dựa trên test.
9. Đánh giá baseline và fine-tuned theo WER/CER, MOS/preference, RTF và nhóm lỗi.
10. Lưu model card cho kết quả: data version, model/base checkpoint, license, config, environment, metric, hạn chế và ví dụ lỗi.

## 25. Cách giải thích khi phỏng vấn

> “Tôi chọn tiếng Việt để project sát với môi trường ứng dụng. Tôi dùng FOSD làm nguồn có sẵn audio–transcript và timestamp, nên không mất công gán nhãn toàn bộ từ đầu. Tôi vẫn xây khâu QC: giữ transcript gốc, chạy ASR tạo hypothesis, so sánh để tìm mẫu nghi vấn rồi người duyệt nghe và xác nhận. Sau đó tôi fine-tune một pretrained TTS có hỗ trợ tiếng Việt, thay vì train từ đầu. Tôi đánh giá bằng WER/CER qua ASR, MOS hoặc preference test với người nghe, RTF/latency và phân tích lỗi theo nhóm. Accuracy/F1 dành cho classification, MAE/RMSE cho regression, còn MRR/NDCG cho retrieval nên không dùng làm metric tổng thể cho TTS.”

Nêu rõ chỉ những kết quả đã chạy và đo được. Nếu chưa fine-tune được trên GPU, trình bày pipeline, baseline inference và kế hoạch fine-tune; không biến kế hoạch thành thành tích đã hoàn thành.

---

# Cập nhật chính xác: liên hệ với JD, lượng tử hóa và triển khai thực tế

## 26. JD xác nhận điều gì và project portfolio giả định điều gì?

JD xác nhận đây là vị trí **Text-to-Speech Engineer thuộc AI Conversation Team**. Công việc bắt đầu với thu thập dữ liệu giọng nói (ghi âm thủ công và thu thập online), làm sạch/chia đoạn/gán nhãn tự động, kiểm tra và xác thực dữ liệu; tiếp đó phát triển pipeline/công cụ, dần hỗ trợ huấn luyện và đánh giá TTS, phối hợp các nhóm AI.

JD **không công bố**:

- Tên sản phẩm/dự án khách hàng cụ thể mà vị trí sẽ làm.
- Dataset nội bộ hoặc corpus mà FPT đang sử dụng.
- Ngôn ngữ/giọng ưu tiên cho nhiệm vụ cụ thể.
- Kiến trúc/model TTS, framework, GPU, cloud hay phương pháp lượng tử hóa nội bộ.
- Chỉ số nghiệm thu, mức latency/QPS hoặc điều kiện triển khai production.

Do thuộc AI Conversation Team, có thể suy luận vai trò liên quan đến công nghệ tiếng nói trong các sản phẩm hội thoại. FPT công khai FPT.AI Engage là giải pháp voicebot dùng speech recognition, speech synthesis và NLP cho cuộc gọi khách hàng; tuy nhiên, **không có căn cứ công khai để khẳng định vị trí tuyển dụng này được phân vào Engage**. Cũng có thể nhóm phát triển Speech dùng chung hoặc phục vụ dự án khác.

### Cách nói đúng khi phỏng vấn

> “Tôi thấy JD đặt vị trí trong AI Conversation Team và mô tả công việc dữ liệu speech cùng hỗ trợ phát triển TTS. Tôi suy đoán đầu ra có thể phục vụ voicebot hoặc nền tảng hội thoại, nhưng JD không nêu sản phẩm cụ thể nên tôi muốn hỏi team đang ưu tiên use case, ngôn ngữ và chất lượng nào.”

**FOSD trong project cá nhân:** đây là dataset công khai được đề xuất để ứng viên thực hành pipeline; JD không yêu cầu FOSD và không nói FPT dùng FOSD nội bộ. Hãy giới thiệu đúng là “dataset portfolio tôi chọn”, không nói như kinh nghiệm dự án FPT.

**Liên hệ sản phẩm công khai để đọc thêm:**

- JD: https://fptsmartcloud.com/job_opportunity/text-to-speech-engineer/
- FPT.AI Engage: https://fptcloud.com/product/fpt-ai-engage/
- FPT.AI Speech TTS documentation: https://docs.fpt.ai/docs/en/speech/documentation/text-to-speech/

## 27. Lượng tử hóa (quantization) trong TTS

Lượng tử hóa là chuyển một phần hoặc toàn bộ trọng số/activation của model từ biểu diễn độ chính xác cao như FP32/FP16 sang thấp hơn như INT8, INT4 hoặc định dạng tối ưu cho phần cứng. Mục đích thường là giảm dung lượng model, giảm băng thông bộ nhớ và đôi khi tăng tốc inference.

Lượng tử hóa **không đồng nghĩa** với fine-tuning. Fine-tuning cập nhật trọng số để model thích nghi dữ liệu/nhiệm vụ; quantization thay cách biểu diễn/tính toán để triển khai hiệu quả hơn. Có thể fine-tune trước rồi quantize, hoặc QAT (quantization-aware training) nếu công cụ và model hỗ trợ.

### Những gì có thể lượng tử hóa trong hệ thống TTS

Tùy kiến trúc cụ thể, hệ thống có thể có text encoder/acoustic model, decoder và vocoder. Cần kiểm tra từng module và runtime; không mặc định mọi thành phần đều quantize được hoặc đều tăng tốc.

| Cách | Quy trình | Khi phù hợp | Rủi ro/chú ý |
|---|---|---|---|
| **FP16/BF16 inference** | Load/convert model sang half precision nếu backend hỗ trợ | GPU inference; thường là bước tối ưu đầu tiên | Thiết bị phải hỗ trợ dtype; có thể lỗi numerical ở một số phép toán |
| **Dynamic INT8** | Quantize các lớp được runtime hỗ trợ khi inference | Thử nghiệm nhanh, thường phù hợp một số lớp Linear/CPU | Không phải mọi Conv/attention/audio op đều được hỗ trợ; tốc độ tùy CPU/runtime |
| **Static INT8 PTQ** | Chạy calibration trên tập audio/text đại diện, thu activation range, convert graph | Khi cần inference INT8 ổn định trên backend hỗ trợ | Chất lượng có thể giảm; phải hiệu chỉnh/calibrate đúng domain |
| **QAT** | Chèn fake-quant trong quá trình train/fine-tune rồi convert | Khi PTQ giảm chất lượng quá nhiều và cần INT8 | Tốn thời gian, recipe phức tạp; chỉ khả thi khi model stack hỗ trợ |
| **Weight-only INT8/INT4** | Trọng số được nén, activation có thể vẫn FP16/FP32 | Giảm kích thước weights/VRAM | Backend TTS có thể không hỗ trợ; INT4 có thể gây lỗi phát âm/prosody |

### Quy trình quantization đề xuất cho portfolio

1. Chốt checkpoint fine-tuned và khóa tập đánh giá.
2. Đo baseline FP32/FP16: WER/CER, nghe A/B hoặc MOS, RTF/latency, peak RAM/VRAM và kích thước model.
3. Kiểm tra backend chính thức của model (PyTorch, ONNX Runtime, TensorRT hoặc runtime tác giả cung cấp) và danh sách operator được hỗ trợ.
4. Thử FP16 trước trên GPU; đây thường là phương án ít xâm lấn hơn INT8/INT4.
5. Nếu cần triển khai CPU hoặc giảm kích thước thêm, thử PTQ INT8 trên một subset calibration đại diện cho câu ngắn/dài, số, tên riêng và câu có từ vay mượn.
6. Nếu INT8 làm giảm chất lượng đáng kể, thử QAT chỉ khi stack hỗ trợ; nếu không, giữ FP16/FP32 hoặc tối ưu kiến trúc/serving khác.
7. So sánh lại cùng test set và cùng điều kiện; không chỉ nhìn dung lượng checkpoint.
8. Chỉ phát hành artifact đã qua regression test về phát âm, audio rỗng, clipping, latency và lỗi runtime.

### Báo cáo quantization cần có

- Dtype trước/sau, module được quantize, framework/runtime và phiên bản.
- Kích thước checkpoint và peak RAM/VRAM.
- WER/CER, MOS/preference (nếu có), RTF/latency p50/p95.
- Thiết bị, batch size, sample rate, độ dài câu và decoding settings.
- Nhóm câu bị giảm chất lượng: dấu thanh, tên riêng, chữ số, câu dài, âm đầu/cuối.

Không ghi “INT8 nhanh hơn X lần” hoặc “chất lượng không giảm” trước khi benchmark trên phần cứng đích. Kết quả phụ thuộc model, operators, backend, CPU/GPU và dữ liệu calibration.

## 28. Đưa model TTS vào triển khai thực tế

### Kiến trúc serving tham khảo

```mermaid
flowchart LR
    A[Client hoặc Voicebot] --> B[API Gateway]
    B --> C[TTS Service]
    C --> D[Text normalization]
    D --> E[Model runtime]
    E --> F[Audio postprocess]
    F --> G[Object storage hoặc stream]
    G --> A
    C --> H[Metrics, logs, tracing]
```

Sơ đồ này là kiến trúc tham khảo cho project, không khẳng định là kiến trúc FPT đang chạy.

### Luồng request thực tế

1. Client gửi text, language/locale, voice ID và correlation ID.
2. API xác thực, validate payload, giới hạn độ dài và kiểm tra ngôn ngữ/voice được phép.
3. Text normalizer chuẩn hóa số, ngày giờ, chữ viết tắt và ký hiệu theo locale; giữ cả input và normalized form trong trace phù hợp chính sách dữ liệu.
4. Chọn model/version/voice; đưa job qua queue nếu câu dài hoặc tải cao, hoặc xử lý đồng bộ/stream nếu cần hội thoại thời gian thực.
5. Model runtime sinh waveform; postprocess kiểm tra sample rate, peak/clipping, silence, định dạng và chia chunk nếu cần.
6. Trả audio bytes/stream hoặc URL có hạn dùng; không lưu audio vĩnh viễn mặc định nếu sản phẩm không cần.
7. Ghi latency, lỗi, RTF, model version, audio duration, queue time và tài nguyên; tránh log raw text/audio có thông tin cá nhân nếu không cần thiết.

### Thành phần triển khai

- **API:** FastAPI có thể dùng cho portfolio; production có thể dùng serving stack phù hợp hệ thống và thông lượng.
- **Inference:** PyTorch eager/script, ONNX Runtime hoặc TensorRT chỉ khi model graph/operator tương thích và benchmark xác nhận có lợi.
- **Container:** Docker image pin version; tách model artifact khỏi image nếu cần cập nhật model độc lập.
- **GPU serving:** một hay nhiều worker theo VRAM/QPS; batching có thể tăng throughput nhưng cần kiểm soát latency.
- **CPU serving:** chỉ khi benchmark đạt mục tiêu latency; quantization có thể giúp nhưng phải xác minh backend hỗ trợ.
- **Queue:** dùng cho tác vụ batch/offline; hội thoại real-time cần hạn chế queue delay và có timeout/backpressure.
- **Storage:** lưu model versioned artifact; audio output có TTL nếu cần lưu.
- **Observability:** request rate, error rate, p50/p95 latency, queue time, RTF, GPU utilization/VRAM, audio generation failure.

### Triển khai từng bước

1. **Notebook prototype:** chạy inference và fine-tuning subset trong Kaggle/Colab; lưu config/checkpoint/evaluation.
2. **Local service:** tạo FastAPI endpoint `/synthesize`, đóng gói Docker, test một request và tải audio về nghe.
3. **Load test:** tạo tải concurrency tăng dần; đo latency p50/p95, throughput, lỗi, RAM/VRAM và queue time.
4. **Tối ưu:** thử chunking/streaming, batch, FP16 hoặc INT8 nếu cần; mỗi thay đổi phải chạy lại quality regression.
5. **Staging:** triển khai phiên bản model bất biến, health/readiness checks, timeout, giới hạn request và rollback.
6. **Canary/rollout:** chuyển một phần traffic, so sánh quality/latency/error với bản đang chạy; mở rộng khi đạt ngưỡng.
7. **Production operations:** theo dõi drift về text/domain/voice, quản lý consent, version/rollback, bảo vệ audio/text và xử lý yêu cầu xóa dữ liệu.

### Chỉ số production nên theo dõi

- TTS request success/error rate và tỷ lệ audio rỗng/hỏng.
- End-to-end latency p50/p95, queue delay, throughput và RTF.
- CPU/GPU utilization, peak memory/VRAM, số worker và chi phí mỗi phút audio.
- WER/CER trên tập kiểm thử định kỳ được phép lưu; kiểm tra nghe định kỳ các lỗi phát âm.
- Regression theo model version, locale, voice và nhóm câu.

### Những câu cần hỏi team tuyển dụng

- Vị trí phục vụ sản phẩm nào hoặc nền tảng Speech dùng chung nào? Có phải voicebot/contact center không?
- Ngôn ngữ, vùng giọng và voice nào đang ưu tiên?
- Team dùng corpus nội bộ, thu mới hay licensed online data? Quy trình consent/license và annotation ra sao?
- TTS stack/model/runtime hiện tại là gì; vai trò này làm data pipeline, fine-tune hay cả serving?
- Chỉ tiêu chất lượng và hiệu năng là gì: MOS, pronunciation, latency, throughput, real-time/streaming?
- Deployment chạy trên GPU cloud, on-prem, CPU hay edge? Có cần quantization không?
- Nhóm dùng framework/tool nào và quy trình review/evaluation ra sao?
