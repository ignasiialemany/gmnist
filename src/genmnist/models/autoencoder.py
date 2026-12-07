"""Autoencoder: the baseline the VAE grows out of. Notes: docs/vae.md

An encoder compresses an image x into a short code z, and a decoder rebuilds the image
from the code. Training asks for one thing only, that the rebuilt image match the
original:

    z = encoder(x),      loss = -log p(x|z)

Compared with the VAE there is no distribution over z: no variance, no noise added to
the code, and no KL term pulling the codes towards a prior. So nothing in training says
which z are valid, and the model has no built-in way to generate. To sample at all,
this class fits the simplest distribution it can to the codes it met during training,
an independent Gaussian per latent dimension, and draws z from that.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from genmnist.models.base import GenerativeModel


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
    """

    code_mean: Tensor
    code_var: Tensor

    def __init__(self, net: nn.Module, lr: float = 1e-3, code_momentum: float = 0.01):
        super().__init__(lr=lr)
        self.save_hyperparameters(ignore=["net"])
        self.net = net
        self.code_momentum = code_momentum
        # Mean and variance of each latent dimension over the training codes, which
        # `sample` draws from. Buffers, so they are saved in checkpoints with the weights.
        self.register_buffer("code_mean", torch.zeros(net.latent_dim))
        self.register_buffer("code_var", torch.ones(net.latent_dim))

    def loss(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        # The code is a deterministic function of the image: no sampling, unlike the VAE.
        z, _ = self.net.encode(x)

        # Reconstruction term, -log p(x|z) for a Bernoulli decoder: binary cross-entropy
        # between the decoder's pixel probabilities and the image, summed over pixels.
        logits = self.net.decode(z)
        recon = F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(dim=(1, 2, 3))

        # Follow where the codes are, the way batch norm follows its inputs: a moving
        # average of each batch's statistics, updated in training only.
        if self.training:
            with torch.no_grad():
                self.code_mean.lerp_(z.mean(dim=0), self.code_momentum)
                self.code_var.lerp_(z.var(dim=0, unbiased=False), self.code_momentum)

        loss = recon.mean()
        # Logged as `recon` too, under the VAE's name for the same quantity, so the two
        # models' curves overlay in TensorBoard.
        return loss, {"recon": loss}

    @torch.no_grad()
    def sample(self, n: int) -> Tensor:
        # z ~ N(code_mean, diag(code_var)): the Gaussian fitted to the training codes.
        noise = torch.randn(n, self.net.latent_dim, device=self.device)
        z = self.code_mean + self.code_var.sqrt() * noise
        # As in the VAE, return the Bernoulli means rather than sampling each pixel.
        return torch.sigmoid(self.net.decode(z))
