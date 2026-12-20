"""Run Piper's trainer with two changes: fewer checkpoints and a log of seconds per epoch.

Piper keeps up to 11 checkpoints of about 850 MB and rewrites one after every epoch. Kaggle allows
20 GB of output, and writing that often costs more time than a short epoch. The learning rate is
annealed over the run, so the last checkpoint is the one to use.
"""

import json
import os
import time
from pathlib import Path

SAVE_EVERY = int(os.environ.get("SAVE_EVERY", "10"))
EPOCH_LOG = Path(os.environ.get("EPOCH_LOG", "epochs.jsonl"))


def callbacks() -> list:
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint
    from progress import bar

    class EpochLog(Callback):
        def on_train_start(self, trainer, module):
            self.train_started, self.first_epoch = time.time(), trainer.current_epoch

        def on_train_epoch_start(self, trainer, module):
            self.started = time.perf_counter()

        def on_train_epoch_end(self, trainer, module):
            metrics = {
                k: round(float(v), 4)
                for k, v in trainer.callback_metrics.items()
                if k in ("loss_g", "loss_d", "train_mel", "val_mel", "val_vocoder_mel")
            }
            row = {
                "epoch": trainer.current_epoch,
                "seconds": round(time.perf_counter() - self.started, 2),
                **metrics,
            }
            with EPOCH_LOG.open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            total = trainer.max_epochs - self.first_epoch
            done = trainer.current_epoch + 1 - self.first_epoch
            if done % max(1, total // 100) == 0 or done == total:
                note = f"epoch {row['epoch'] + 1}, train_mel={metrics.get('train_mel')}, val_mel={metrics.get('val_mel')}"
                bar(done, total, self.train_started, note)

    return [
        EpochLog(),
        ModelCheckpoint(
            monitor=None,
            save_top_k=1,
            every_n_epochs=SAVE_EVERY,
            save_on_train_epoch_end=True,
            filename="last",
            enable_version_counter=False,
        ),
    ]


if __name__ == "__main__":
    from piper_tts.train import __main__ as piper_train

    piper_train._default_callbacks = callbacks
    piper_train.main()
