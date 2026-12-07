"""Denoising diffusion (DDPM: Ho et al., 2020; DDIM: Song et al., 2020). Notes: docs/ddpm.md

A fixed forward process destroys an image x_0 by adding Gaussian noise over T steps,
until x_T is indistinguishable from pure noise. Any intermediate x_t can be written
directly in terms of x_0:

    x_t = sqrt(abar_t) * x_0 + sqrt(1 - abar_t) * eps,      eps ~ N(0, I)

where abar_t ("alpha-bar") falls from about 1 at t = 0 to about 0 at t = T. A network is
trained to recover eps from x_t. Generation starts from pure noise and uses the
network's noise estimate to step back towards an image, one noise level at a time.

Indexing: there are T noise levels with indices t = 0 .. T-1; index t means "t + 1
noising steps applied". The network receives (t + 1) / T, a number in (0, 1].
"""

import math
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from genmnist.data import IMAGE_SHAPE
from genmnist.models.base import GenerativeModel

# --- noise schedules: how much noise each forward step adds --------------------------


def linear_beta_schedule(timesteps: int) -> Tensor:
    """The DDPM paper's schedule: beta rises linearly from 1e-4 to 0.02 over 1000 steps.

    For other step counts the range is rescaled so the total noise added stays the same.
    """
    scale = 1000 / timesteps
    return torch.linspace(scale * 1e-4, scale * 0.02, timesteps, dtype=torch.float64)


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> Tensor:
    """Nichol & Dhariwal (2021): choose alpha-bar to follow a squared cosine.

    Destroys the image more gradually than the linear schedule, which spends many of its
    last steps on images that are already almost pure noise.
    """
    steps = torch.arange(timesteps + 1, dtype=torch.float64) / timesteps
    alpha_bar = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
    return betas.clamp(max=0.999)


SCHEDULES = {"linear": linear_beta_schedule, "cosine": cosine_beta_schedule}


# --- sampler steps: given x_t and an estimate of the clean image, produce x_{t_prev} ---
#
# Both take the noise levels as alpha-bar values: `ab` for the current level and
# `ab_prev` for the level being stepped to (1.0 when stepping to a clean image).


def ancestral_step(x_t: Tensor, x0_hat: Tensor, ab: Tensor, ab_prev: Tensor, noise: Tensor):
    """One DDPM reverse step: sample x_{t-1} from q(x_{t-1} | x_t, x_0 = x0_hat).

    If x_0 were known, the forward process could be inverted exactly: the distribution
    of x_{t-1} given x_t and x_0 is a Gaussian with the mean and variance below
    (DDPM paper, eq. 6-7). The sampler plugs in the network's estimate of x_0.
    """
    alpha = ab / ab_prev  # the single-step alpha_t = 1 - beta_t
    beta = 1 - alpha
    mean = (ab_prev.sqrt() * beta * x0_hat + alpha.sqrt() * (1 - ab_prev) * x_t) / (1 - ab)
    variance = beta * (1 - ab_prev) / (1 - ab)
    return mean + variance.sqrt() * noise


def ddim_step(
    x_t: Tensor, x0_hat: Tensor, ab: Tensor, ab_prev: Tensor, noise: Tensor, eta: float = 0.0
):
    """One DDIM step (DDIM paper, eq. 12), which may jump over many noise levels.

    Rebuild a noisy image at the target level from the clean-image estimate, reusing the
    noise the network found in x_t instead of drawing fresh noise. With eta = 0 the step
    is deterministic; with eta = 1 it has the same distribution as `ancestral_step`.
    """
    eps_hat = (x_t - ab.sqrt() * x0_hat) / (1 - ab).sqrt()  # the noise implied by x0_hat
    sigma = eta * ((1 - ab_prev) / (1 - ab)).sqrt() * (1 - ab / ab_prev).sqrt()
    return (
        ab_prev.sqrt() * x0_hat  # the clean image, scaled for the target noise level
        + (1 - ab_prev - sigma**2).sqrt() * eps_hat  # the same noise, pointing back to x_t
        + sigma * noise  # optional fresh noise
    )


class DDPM(GenerativeModel):
    """
    Args:
        net: `net(x, t) -> tensor like x`, with t in [0, 1]; trained to predict noise.
        timesteps: T, the number of noise levels.
        schedule: "linear" or "cosine".
        sampler: "ancestral" walks back through all T levels, drawing fresh noise at
            each; "ddim" visits only `sample_steps` of them.
        sample_steps: number of network calls per sample for the "ddim" sampler.
        ddim_eta: 0 makes DDIM deterministic, 1 makes it as random as ancestral sampling.
        lr: learning rate.

    The three sampler arguments do not affect training, so they can be changed in the
    config after training and used with an existing checkpoint.
    """

    def __init__(
        self,
        net: nn.Module,
        timesteps: int = 1000,
        schedule: Literal["linear", "cosine"] = "linear",
        sampler: Literal["ancestral", "ddim"] = "ddim",
        sample_steps: int = 50,
        ddim_eta: float = 0.0,
        lr: float = 2e-4,
    ):
        super().__init__(lr=lr)
        self.save_hyperparameters(ignore=["net"])
        self.net = net
        self.timesteps = timesteps
        self.sampler = sampler
        self.sample_steps = sample_steps
        self.ddim_eta = ddim_eta

        betas = SCHEDULES[schedule](timesteps)
        # alpha-bar_t: the fraction of the original image's variance left at level t.
        alphas_bar = torch.cumprod(1 - betas, dim=0)
        self.register_buffer("alphas_bar", alphas_bar.float())

    def _net_time(self, t: Tensor) -> Tensor:
        """Convert noise-level indices 0..T-1 to the network's time input in (0, 1]."""
        return (t + 1) / self.timesteps

    # --- training ---------------------------------------------------------------------

    def loss(self, x: Tensor, labels: Tensor | None = None) -> tuple[Tensor, dict[str, Tensor]]:
        x0 = 2 * x - 1  # [0, 1] -> [-1, 1], centred like the noise it will be mixed with

        # A random noise level for each image, and the noise to add.
        t = torch.randint(0, self.timesteps, (x0.shape[0],), device=x0.device)
        eps = torch.randn_like(x0)

        # Jump straight to noise level t (no need to apply t steps one at a time).
        ab = self.alphas_bar[t].view(-1, 1, 1, 1)
        x_t = ab.sqrt() * x0 + (1 - ab).sqrt() * eps

        # The "simple" DDPM loss: mean squared error between true and predicted noise.
        eps_hat = self.net(x_t, self._net_time(t))
        return F.mse_loss(eps_hat, eps), {}

    # --- sampling ---------------------------------------------------------------------

    def _predict_x0(self, x_t: Tensor, t: int) -> Tensor:
        """The network's estimate of the clean image behind x_t, via its noise estimate."""
        t_batch = torch.full((x_t.shape[0],), t, device=x_t.device)
        eps_hat = self.net(x_t, self._net_time(t_batch))
        ab = self.alphas_bar[t]
        x0_hat = (x_t - (1 - ab).sqrt() * eps_hat) / ab.sqrt()  # the forward formula, solved
        # Real images lie in [-1, 1]. At high noise levels the estimate can stray far
        # outside, since the division by sqrt(alpha-bar) magnifies any error.
        return x0_hat.clamp(-1, 1)

    @torch.no_grad()
    def sample(self, n: int) -> Tensor:
        if self.sampler == "ancestral":
            levels = list(range(self.timesteps - 1, -1, -1))
        else:
            # `sample_steps` levels evenly spaced from the noisiest down to 0.
            levels = torch.linspace(self.timesteps - 1, 0, self.sample_steps).round().int().tolist()

        x = torch.randn(n, *IMAGE_SHAPE, device=self.device)  # x_T: pure noise
        for i, t in enumerate(levels):
            ab = self.alphas_bar[t]
            # The level being stepped to; after the last level comes the clean image.
            ab_prev = self.alphas_bar[levels[i + 1]] if i + 1 < len(levels) else torch.ones_like(ab)
            x0_hat = self._predict_x0(x, t)
            noise = torch.randn_like(x)
            if self.sampler == "ancestral":
                x = ancestral_step(x, x0_hat, ab, ab_prev, noise)
            else:
                x = ddim_step(x, x0_hat, ab, ab_prev, noise, eta=self.ddim_eta)

        return ((x + 1) / 2).clamp(0, 1)  # [-1, 1] -> [0, 1]
