"""Autoencoder: the baseline the VAE grows out of. Notes: docs/vae.md

An encoder compresses an image x into a short code z, and a decoder rebuilds the image
from the code. Training asks for one thing only, that the rebuilt image match the
original:

    z = encoder(x),      loss = -log p(x|z)

Compared with the VAE there is no distribution over z: no variance, no noise added to
the code, and no KL term pulling the codes towards a prior. So nothing in training says
which z are valid, and the model has no built-in way to generate. To sample at all,
this class measures where the codes of the training images are, and draws z from
Gaussians fitted to them, independent in each latent dimension:

    one Gaussian for all codes     needs no labels, like the VAE's prior
    one Gaussian per digit         follows each digit's own group of codes, using the labels

The measurement is one pass of the training images through the encoder, repeated at the
end of every epoch so that each checkpoint's statistics match its own encoder. Training
itself never sees them: the loss is the reconstruction term alone.
"""

from collections.abc import Iterable
from itertools import islice

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from genmnist.models.base import GenerativeModel

NUM_DIGITS = 10


class Autoencoder(GenerativeModel):
    """
    Args:
        net: provides `encode(x) -> (mean, logvar)`, `decode(z) -> logits`, `latent_dim`,
            the same interface the VAE uses. The mean is taken as the code and the
            log-variance is ignored, so the two models can share one network.
        lr: learning rate.
        per_digit: what `sample` draws from when it is not told which digits to draw.
            False: the one Gaussian fitted to all codes. True: a random digit for each
            image, then that digit's own Gaussian. Both sets of statistics are always
            measured, so this only affects sampling.
    """

    code_mean: Tensor
    code_var: Tensor
    digit_mean: Tensor
    digit_var: Tensor

    def __init__(self, net: nn.Module, lr: float = 1e-3, per_digit: bool = False):
        super().__init__(lr=lr)
        # `per_digit` is kept out of the checkpoint: `predict` restores the saved
        # hyperparameters over the config's, which would undo an edit made after training.
        self.save_hyperparameters(ignore=["net", "per_digit"])
        self.net = net
        self.per_digit = per_digit
        # Mean and variance of each latent dimension over the training codes, which
        # `sample` draws from: over all codes, and over each digit's codes (row d is
        # digit d). Filled in by `measure_codes`. Buffers, so they are saved in
        # checkpoints with the weights.
        self.register_buffer("code_mean", torch.zeros(net.latent_dim))
        self.register_buffer("code_var", torch.ones(net.latent_dim))
        self.register_buffer("digit_mean", torch.zeros(NUM_DIGITS, net.latent_dim))
        self.register_buffer("digit_var", torch.ones(NUM_DIGITS, net.latent_dim))

    def loss(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        # The code is a deterministic function of the image: no sampling, unlike the VAE.
        z, _ = self.net.encode(x)

        # Reconstruction term, -log p(x|z) for a Bernoulli decoder: binary cross-entropy
        # between the decoder's pixel probabilities and the image, summed over pixels.
        logits = self.net.decode(z)
        recon = F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(dim=(1, 2, 3))

        loss = recon.mean()
        # Logged as `recon` too, under the VAE's name for the same quantity, so the two
        # models' curves overlay in TensorBoard.
        return loss, {"recon": loss}

    def on_train_batch_end(self, outputs: object, batch: object, batch_idx: int) -> None:
        # After the last weight update of each epoch, and before that epoch's validation,
        # sample grid and checkpoint: all three then see statistics that match the encoder.
        if self.trainer.is_last_batch:
            # One epoch's worth of batches, as many as the trainer was told to run.
            loader, num_batches = self.trainer.train_dataloader, self.trainer.num_training_batches
            self.measure_codes(islice(loader, num_batches))

    @torch.no_grad()
    def measure_codes(self, batches: Iterable[tuple[Tensor, Tensor]]) -> None:
        """Encode batches of (images, digits) and store where their codes are.

        Replaces the stored statistics with the mean and variance of these codes: over
        all of them, and over each digit's own. The labels only decide which group a
        code is counted in.
        """
        codes, digits = [], []
        for x, labels in batches:
            codes.append(self.net.encode(x.to(self.device))[0])
            digits.append(labels.to(self.device))
        codes, digits = torch.cat(codes), torch.cat(digits)

        self._fit(self.code_mean, self.code_var, codes)
        for digit in range(NUM_DIGITS):
            self._fit(self.digit_mean[digit], self.digit_var[digit], codes[digits == digit])

    @staticmethod
    def _fit(mean: Tensor, var: Tensor, codes: Tensor) -> None:
        """Store the mean and variance of `codes`, each latent dimension on its own."""
        if len(codes) < 2:  # a variance needs at least two codes
            return
        mean[:] = codes.mean(dim=0)
        var[:] = codes.var(dim=0)

    @torch.no_grad()
    def sample(self, n: int, labels: Tensor | None = None) -> Tensor:
        """Generate `n` images. `labels`, shape (n,), chooses the digit of each one."""
        noise = torch.randn(n, self.net.latent_dim, device=self.device)
        if labels is None and self.per_digit:
            labels = torch.randint(NUM_DIGITS, (n,), device=self.device)

        if labels is None:
            # One Gaussian for every code: z ~ N(code_mean, diag(code_var)).
            mean, var = self.code_mean, self.code_var
        else:
            # Each image's own digit d: z ~ N(digit_mean[d], diag(digit_var[d])).
            labels = labels.to(self.device)
            mean, var = self.digit_mean[labels], self.digit_var[labels]
        z = mean + var.sqrt() * noise

        # As in the VAE, return the Bernoulli means rather than sampling each pixel.
        return torch.sigmoid(self.net.decode(z))
