"""Variational autoencoder (Kingma & Welling, 2013). Notes: docs/vae.md

Generative story: draw a latent z ~ N(0, I), then draw each pixel from a Bernoulli whose
probability the decoder computes from z. Training cannot maximise log p(x) directly,
because that needs an integral over every z, so it maximises a lower bound on it, the
ELBO, using an encoder q(z|x) that proposes which z could have produced x:

    log p(x) >= E_{q(z|x)}[ log p(x|z) ] - KL( q(z|x) || p(z) )
                 reconstruction             how far the encoder strays from the prior
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from genmnist.models.base import GenerativeModel


class VAE(GenerativeModel):
    """
    Args:
        net: provides `encode(x) -> (mean, logvar)`, `decode(z) -> logits`, `latent_dim`.
        beta: weight on the KL term. 1 is the standard VAE; larger values pull the
            encoder harder towards the prior at the expense of reconstruction.
        lr: learning rate.
    """

    def __init__(self, net: nn.Module, beta: float = 1.0, lr: float = 1e-3):
        super().__init__(lr=lr)
        self.save_hyperparameters(ignore=["net"])
        self.net = net
        self.beta = beta

    def loss(self, x: Tensor, labels: Tensor | None = None) -> tuple[Tensor, dict[str, Tensor]]:
        # Encoder: the parameters of q(z|x) = N(mean, diag(exp(logvar))).
        mean, logvar = self.net.encode(x)

        # Reparameterisation trick: write the sample as a deterministic function of
        # (mean, logvar) and independent noise, so gradients flow back to the encoder.
        z = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)

        # Reconstruction term, -log p(x|z) for a Bernoulli decoder: binary cross-entropy
        # between the decoder's pixel probabilities and the image, summed over pixels.
        logits = self.net.decode(z)
        recon = F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(dim=(1, 2, 3))

        # KL( N(mean, var) || N(0, I) ), in closed form, summed over latent dimensions.
        kl = 0.5 * (mean.pow(2) + logvar.exp() - 1.0 - logvar).sum(dim=1)

        loss = (recon + self.beta * kl).mean()
        metrics = {
            "recon": recon.mean(),
            "kl": kl.mean(),
            # The ELBO proper (beta = 1), in nats per image, whatever beta trains with.
            "elbo": -(recon + kl).mean(),
        }
        return loss, metrics

    @torch.no_grad()
    def sample(self, n: int) -> Tensor:
        z = torch.randn(n, self.net.latent_dim, device=self.device)
        # Return the Bernoulli means rather than sampling each pixel: sampling would
        # add independent salt-and-pepper noise on top of the image the decoder drew.
        return torch.sigmoid(self.net.decode(z))
