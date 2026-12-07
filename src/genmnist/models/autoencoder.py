"""Autoencoder: the baseline the VAE grows out of. Notes: docs/vae.md

An encoder compresses an image x into a short code z, and a decoder rebuilds the image
from the code. Training asks for one thing only, that the rebuilt image match the
original:

    z = encoder(x),      loss = -log p(x|z)

Compared with the VAE there is no distribution over z: no variance, no noise added to
the code, and no KL term pulling the codes towards a prior. So nothing in training says
which z are valid, and the model has no built-in way to generate. To sample at all,
this class fits Gaussians, independent in each latent dimension, to the codes it met
during training, and draws z from them:

    one Gaussian for all codes     needs no labels, like the VAE's prior
    one Gaussian per digit         follows each digit's own group of codes, using the labels
"""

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
        code_momentum: how far the running statistics of the codes move towards each
            training batch's statistics; they average over roughly 1 / code_momentum
            batches.
        per_digit: what `sample` draws from when it is not told which digits to draw.
            False: the one Gaussian fitted to all codes. True: a random digit for each
            image, then that digit's own Gaussian. Both sets of statistics are always
            tracked, so this only affects sampling.
    """

    code_mean: Tensor
    code_var: Tensor
    digit_mean: Tensor
    digit_var: Tensor

    def __init__(
        self,
        net: nn.Module,
        lr: float = 1e-3,
        code_momentum: float = 0.01,
        per_digit: bool = False,
    ):
        super().__init__(lr=lr)
        # `per_digit` is kept out of the checkpoint: `predict` restores the saved
        # hyperparameters over the config's, which would undo an edit made after training.
        self.save_hyperparameters(ignore=["net", "per_digit"])
        self.net = net
        self.code_momentum = code_momentum
        self.per_digit = per_digit
        # Mean and variance of each latent dimension over the training codes, which
        # `sample` draws from: over all codes, and over each digit's codes (row d is
        # digit d). Buffers, so they are saved in checkpoints with the weights.
        self.register_buffer("code_mean", torch.zeros(net.latent_dim))
        self.register_buffer("code_var", torch.ones(net.latent_dim))
        self.register_buffer("digit_mean", torch.zeros(NUM_DIGITS, net.latent_dim))
        self.register_buffer("digit_var", torch.ones(NUM_DIGITS, net.latent_dim))

    def loss(self, x: Tensor, labels: Tensor | None = None) -> tuple[Tensor, dict[str, Tensor]]:
        # The code is a deterministic function of the image: no sampling, unlike the VAE.
        z, _ = self.net.encode(x)

        # Reconstruction term, -log p(x|z) for a Bernoulli decoder: binary cross-entropy
        # between the decoder's pixel probabilities and the image, summed over pixels.
        logits = self.net.decode(z)
        recon = F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(dim=(1, 2, 3))

        # Record where the codes are, in training only. This watches the codes without
        # changing them: the labels never reach the loss, only these statistics.
        if self.training:
            self._track(self.code_mean, self.code_var, z)
            if labels is not None:
                for digit in labels.unique().tolist():
                    codes = z[labels == digit]
                    self._track(self.digit_mean[digit], self.digit_var[digit], codes)

        loss = recon.mean()
        # Logged as `recon` too, under the VAE's name for the same quantity, so the two
        # models' curves overlay in TensorBoard.
        return loss, {"recon": loss}

    @torch.no_grad()
    def _track(self, mean: Tensor, var: Tensor, codes: Tensor) -> None:
        """Move stored statistics a small step towards those of one batch of codes.

        A moving average, the way batch norm follows its inputs: each batch counts for a
        fraction `code_momentum`, so the stored value averages over the recent batches
        and keeps up as the encoder changes.
        """
        if len(codes) < 2:  # a variance needs at least two codes
            return
        m = self.code_momentum
        mean[:] = (1 - m) * mean + m * codes.mean(dim=0)
        var[:] = (1 - m) * var + m * codes.var(dim=0)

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
