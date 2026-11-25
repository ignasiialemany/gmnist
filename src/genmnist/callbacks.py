"""Callbacks shared by every method: sample grids during training, sample files at inference."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import lightning as L
import torch
from lightning.pytorch.callbacks import BasePredictionWriter, Callback, WeightAveraging
from torch import Tensor
from torchvision.utils import make_grid, save_image


@contextmanager
def fixed_seed(seed: int, device: torch.device) -> Iterator[None]:
    """Run a block with a fixed random seed, then restore the random state it interrupted.

    `device` is where the block draws its random numbers; a GPU keeps its own random
    state, separate from the CPU's, which has to be saved and restored as well.
    """
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(seed)
    try:
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)


class SampleGrid(Callback):
    """Log a grid of generated images after validation epochs.

    The grid is drawn from the same random seed every time, so successive grids show the
    same noise being turned into better images as training progresses. Grids go to the
    logger (TensorBoard) and, as PNG files, to `<run dir>/samples/`.

    If the run uses a weight-averaging (EMA) callback, two grids are drawn from the same
    noise: `raw` from the weights being trained, and `ema` from their moving average.

    Args:
        num_samples: images in the grid; a perfect square gives a square grid.
        every_n_epochs: how often to draw a grid.
        seed: the fixed seed the grid is drawn from.
    """

    def __init__(self, num_samples: int = 64, every_n_epochs: int = 1, seed: int = 0):
        self.num_samples = num_samples
        self.every_n_epochs = every_n_epochs
        self.seed = seed

    # `on_validation_end` runs after every callback's `on_validation_epoch_end`, so by
    # now a weight-averaging callback has put the raw weights back into `pl_module`.
    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if trainer.sanity_checking or trainer.fast_dev_run or trainer.logger is None:
            return
        if (trainer.current_epoch + 1) % self.every_n_epochs != 0:
            return

        models = {"": pl_module}
        averaged = self._averaged_model(trainer)
        if averaged is not None:
            models = {"_raw": pl_module, "_ema": averaged.eval()}

        out_dir = Path(trainer.log_dir) / "samples"
        out_dir.mkdir(parents=True, exist_ok=True)
        for suffix, model in models.items():
            with fixed_seed(self.seed, pl_module.device), torch.no_grad():
                samples = model.sample(self.num_samples)
            grid = make_grid(samples.clamp(0, 1), nrow=int(self.num_samples**0.5), pad_value=0.5)
            experiment = trainer.logger.experiment
            if hasattr(experiment, "add_image"):
                experiment.add_image(f"samples{suffix}", grid, global_step=trainer.global_step)
            save_image(grid, out_dir / f"epoch_{trainer.current_epoch + 1:03d}{suffix}.png")

    @staticmethod
    def _averaged_model(trainer: L.Trainer) -> L.LightningModule | None:
        """The averaged copy of the model kept by a WeightAveraging callback, if any."""
        for callback in trainer.callbacks:
            if isinstance(callback, WeightAveraging):
                # Lightning exposes no public accessor for the averaged copy.
                averaged = callback._average_model
                return None if averaged is None else averaged.module
        return None


class SampleWriter(BasePredictionWriter):
    """Save what `predict` generates: all samples as a tensor file, plus a PNG grid.

    Writes to `output_dir`:
        samples.pt  uint8 tensor (N, 1, 32, 32), values 0-255, read later by evaluation
        grid.png    the first `grid_samples` images, for looking at

    Args:
        output_dir: folder to write into; created if missing.
        grid_samples: how many images go in the PNG grid.
    """

    def __init__(self, output_dir: str, grid_samples: int = 64):
        super().__init__(write_interval="epoch")
        self.output_dir = Path(output_dir)
        self.grid_samples = grid_samples

    def write_on_epoch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        predictions: Sequence[Any],
        batch_indices: Sequence[Any],
    ) -> None:
        samples: Tensor = torch.cat([p.cpu() for p in predictions]).clamp(0, 1)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # Stored as 8-bit, like real image files, so every method is compared after the
        # same quantisation.
        torch.save((samples * 255).round().to(torch.uint8), self.output_dir / "samples.pt")
        grid = samples[: self.grid_samples]
        save_image(grid, self.output_dir / "grid.png", nrow=int(len(grid) ** 0.5), pad_value=0.5)
        print(f"Wrote {len(samples)} samples to {self.output_dir}/")
