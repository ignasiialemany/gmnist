"""The interface every generative method in this repo implements.

A method is two functions:

    loss(x, labels)  how to train: a scalar to minimise, given a batch of real images
                     and their digits, which most methods ignore
    sample(n)        how to generate: n new images

Everything Lightning needs (training/validation/test steps, the optimiser, the predict
step used for generation) is written once here in terms of those two functions, so a
method's own file contains only its math.

The data contract is the same in both directions: `loss` receives images in [0, 1] of
shape (B, 1, 32, 32), and `sample` returns images in [0, 1] of that same shape. Any
change of space a method needs (for example [-1, 1] for diffusion) happens inside it.
"""

import lightning as L
import torch
from torch import Tensor


class GenerativeModel(L.LightningModule):
    def __init__(self, lr: float = 1e-3, weight_decay: float = 0.0):
        super().__init__()
        self.lr = lr
        self.weight_decay = weight_decay

    # --- what a method implements -------------------------------------------------

    def loss(self, x: Tensor, labels: Tensor | None = None) -> tuple[Tensor, dict[str, Tensor]]:
        """Return the scalar training loss for a batch, plus extra metrics to log.

        `labels` are the images' digits, shape (B,). Methods that do not use them ignore
        the argument.
        """
        raise NotImplementedError

    def sample(self, n: int) -> Tensor:
        """Generate `n` images in [0, 1], shape (n, 1, 32, 32)."""
        raise NotImplementedError

    def log_prob(self, x: Tensor) -> Tensor:
        """Log-likelihood of each image, for the methods that have one."""
        raise NotImplementedError(f"{type(self).__name__} has no tractable likelihood")

    # --- Lightning plumbing, shared by every method -------------------------------

    def _step(self, batch: tuple[Tensor, Tensor], stage: str) -> Tensor:
        x, labels = batch
        loss, metrics = self.loss(x, labels)
        self.log(f"{stage}/loss", loss, prog_bar=True, batch_size=x.shape[0])
        self.log_dict({f"{stage}/{k}": v for k, v in metrics.items()}, batch_size=x.shape[0])
        return loss

    def training_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        return self._step(batch, "val")

    def test_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        return self._step(batch, "test")

    def predict_step(self, batch: int, batch_idx: int) -> Tensor:
        # The predict dataloader yields batch sizes, not images: see data.SampleCounts.
        return self.sample(int(batch))

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
