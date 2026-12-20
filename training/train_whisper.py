"""Fine-tune Whisper on the sets built by fosd_asr.py.

The best checkpoint is chosen by the mean WER of an unseen FOSD voice and the FLEURS validation set.
Using FOSD alone would reward a model that only memorises the style of that corpus.
"""

import argparse
import csv
import json
import time
from pathlib import Path

from text_metrics import edit_distance, normalize_vi


def read(path: Path, limit: int | None = None) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if limit and limit < len(rows):  # spread over the file instead of taking its first rows
        rows = [rows[i * len(rows) // limit] for i in range(limit)]
    return rows


def wer(references: list[str], hypotheses: list[str]) -> float:
    pairs = [(normalize_vi(r).split(), normalize_vi(h).split()) for r, h in zip(references, hypotheses, strict=True)]
    return sum(edit_distance(r, h) for r, h in pairs) / sum(len(r) for r, _ in pairs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--eval-steps", type=int, default=500)
    parser.add_argument("--eval-clips", type=int, default=150, help="clips from each validation set")
    parser.add_argument("--model", default="openai/whisper-small")
    parser.add_argument("--revision", default="973afd24965f72e36ca33b3055d56a652f456b4d")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    import soundfile as sf
    import torch
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        TrainerCallback,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    cuda = torch.cuda.is_available()
    processor = WhisperProcessor.from_pretrained(args.model, revision=args.revision)
    # from_pretrained(language=...) and generation_config.update(language=...) are silently ignored in
    # transformers 4.57, which leaves the language tokens out of the labels. Set them directly, check.
    processor.tokenizer.set_prefix_tokens(language="vietnamese", task="transcribe")
    prefix = "<|startoftranscript|><|vi|><|transcribe|><|notimestamps|>"
    if not processor.tokenizer.decode(processor.tokenizer("a").input_ids).startswith(prefix):
        raise RuntimeError("Labels do not start with the Vietnamese transcription tokens")
    model = WhisperForConditionalGeneration.from_pretrained(args.model, revision=args.revision)
    model.generation_config.language = "vi"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.update({"apply_spec_augment": True, "mask_time_prob": 0.05, "mask_feature_prob": 0.05})
    model.config.forced_decoder_ids = None  # language and task are set above
    model.config.use_cache = False

    def collate(rows):
        audio = [sf.read(r["audio"], dtype="float32")[0] for r in rows]
        batch = processor.feature_extractor(audio, sampling_rate=16_000, return_tensors="pt")
        labels = processor.tokenizer(
            [r["text"] for r in rows], return_tensors="pt", padding=True, truncation=True, max_length=448
        )
        ids = labels.input_ids.masked_fill(labels.attention_mask.ne(1), -100)
        if (ids[:, 0] == model.config.decoder_start_token_id).all():
            ids = ids[:, 1:]  # the model adds this token itself when it shifts the labels
        return {"input_features": batch.input_features, "labels": ids}

    train = read(args.data / "fosd_train.csv")
    fosd = read(args.data / "fosd_validation.csv", args.eval_clips)
    fleurs = read(args.data / "fleurs_validation.csv", args.eval_clips)
    validation = fosd + fleurs

    def metrics(prediction):
        ids = prediction.predictions
        ids[ids == -100] = processor.tokenizer.pad_token_id
        texts = processor.tokenizer.batch_decode(ids, skip_special_tokens=True)
        references = [r["text"] for r in validation]  # evaluation keeps this order
        split = len(fosd)
        scores = {
            "wer_fosd": wer(references[:split], texts[:split]),
            "wer_fleurs": wer(references[split:], texts[split:]),
        }
        return {**scores, "wer": sum(scores.values()) / 2}

    step_seconds: list[float] = []

    class StepTimer(TrainerCallback):
        def on_step_begin(self, *_, **__):
            self.started = time.perf_counter()

        def on_step_end(self, *_, **__):
            step_seconds.append(time.perf_counter() - self.started)

    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir=str(args.output / "checkpoints"),
            max_steps=args.max_steps,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.accumulation,
            per_device_eval_batch_size=16,
            learning_rate=args.learning_rate,
            warmup_steps=min(500, args.max_steps // 10),
            fp16=cuda,
            eval_strategy="steps",
            eval_steps=args.eval_steps,
            save_steps=args.eval_steps,
            save_only_model=True,
            save_total_limit=1,  # the best checkpoint is kept in addition to the latest
            load_best_model_at_end=True,
            metric_for_best_model="wer",
            greater_is_better=False,
            predict_with_generate=True,
            generation_max_length=225,
            logging_steps=25,
            dataloader_num_workers=args.workers,
            remove_unused_columns=False,
            label_names=["labels"],
            report_to=[],
            disable_tqdm=True,
            seed=0,
        ),
        train_dataset=train,
        eval_dataset=validation,
        data_collator=collate,
        compute_metrics=metrics,
        callbacks=[StepTimer()],
    )
    before = trainer.evaluate()
    print({k: round(v, 4) for k, v in before.items() if "wer" in k}, flush=True)
    trainer.train()

    model.config.use_cache = True
    trainer.save_model(str(args.output / "model"))
    processor.save_pretrained(args.output / "model")
    settled = sorted(step_seconds[len(step_seconds) // 3 :])  # the first steps include start-up work
    report = {
        "train_clips": len(train),
        "steps_per_epoch": len(train) // (args.batch_size * args.accumulation),
        "max_steps": args.max_steps,
        "step_seconds": settled[len(settled) // 2],
        "eval_seconds": before["eval_runtime"],
        "before": {k: v for k, v in before.items() if "wer" in k},
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_wer": trainer.state.best_metric,
        "history": trainer.state.log_history,
    }
    (args.output / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
