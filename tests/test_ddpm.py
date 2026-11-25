"""Checks on the pieces of diffusion that fail silently: schedules and sampler steps."""

import pytest
import torch
from torch import nn

from genmnist.data import IMAGE_SHAPE
from genmnist.models import DDPM
from genmnist.models.ddpm import SCHEDULES, ancestral_step, ddim_step


@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("timesteps", [1000, 200])
def test_schedule_goes_from_clean_image_to_pure_noise(schedule, timesteps):
    betas = SCHEDULES[schedule](timesteps)
    alphas_bar = torch.cumprod(1 - betas, dim=0)
    assert betas.shape == (timesteps,)
    assert (betas > 0).all() and (betas < 1).all()
    assert (alphas_bar[1:] < alphas_bar[:-1]).all()  # signal only ever decreases
    assert alphas_bar[0] > 0.99  # level 0 is almost the clean image
    assert alphas_bar[-1] < 1e-3  # the last level is almost pure noise


def test_ddim_with_eta_one_is_the_ancestral_step():
    # In double precision, so the comparison is not limited by rounding at the noisiest
    # levels, where alpha-bar is around 1e-5.
    g = torch.Generator().manual_seed(0)
    shape = (4, *IMAGE_SHAPE)
    x_t, x0_hat, noise = (torch.randn(shape, generator=g, dtype=torch.float64) for _ in range(3))
    alphas_bar = torch.cumprod(1 - SCHEDULES["linear"](1000), dim=0)
    for t in [999, 500, 1]:
        ab, ab_prev = alphas_bar[t], alphas_bar[t - 1]
        expected = ancestral_step(x_t, x0_hat, ab, ab_prev, noise)
        actual = ddim_step(x_t, x0_hat, ab, ab_prev, noise, eta=1.0)
        assert torch.allclose(actual, expected, atol=1e-9)


def test_final_step_returns_the_clean_image_estimate():
    g = torch.Generator().manual_seed(0)
    x_t, x0_hat, noise = (torch.randn(4, *IMAGE_SHAPE, generator=g) for _ in range(3))
    ab, clean = torch.tensor(0.9), torch.tensor(1.0)
    assert torch.allclose(ancestral_step(x_t, x0_hat, ab, clean, noise), x0_hat, atol=1e-6)
    assert torch.allclose(ddim_step(x_t, x0_hat, ab, clean, noise), x0_hat, atol=1e-6)


class OracleNet(nn.Module):
    """A perfect noise predictor for a dataset containing one image.

    Since x_t = sqrt(ab) * x0 + sqrt(1 - ab) * eps, knowing x0 gives eps exactly.
    """

    def __init__(self, x0: torch.Tensor, alphas_bar: torch.Tensor):
        super().__init__()
        self.x0, self.alphas_bar = x0, alphas_bar

    def forward(self, x_t: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        t = (time * len(self.alphas_bar)).round().long() - 1
        ab = self.alphas_bar[t].view(-1, 1, 1, 1)
        return (x_t - ab.sqrt() * self.x0) / (1 - ab).sqrt()


@pytest.mark.parametrize(
    "sampler_args",
    [
        {"sampler": "ancestral"},
        {"sampler": "ddim", "sample_steps": 7},
        {"sampler": "ddim", "sample_steps": 7, "ddim_eta": 1.0},
    ],
    ids=["ancestral", "ddim", "ddim-eta1"],
)
def test_samplers_recover_the_image_given_a_perfect_noise_predictor(sampler_args):
    image = torch.rand(1, *IMAGE_SHAPE, generator=torch.Generator().manual_seed(0))
    model = DDPM(net=nn.Identity(), timesteps=100, **sampler_args)
    model.net = OracleNet(2 * image - 1, model.alphas_bar)
    torch.manual_seed(0)
    samples = model.sample(3)
    assert torch.allclose(samples, image.expand(3, -1, -1, -1), atol=1e-3)


def test_training_target_is_the_noise_that_was_added():
    """With the oracle as the network, the loss on its own image is zero."""
    image = torch.rand(1, *IMAGE_SHAPE, generator=torch.Generator().manual_seed(0))
    model = DDPM(net=nn.Identity(), timesteps=100)
    model.net = OracleNet(2 * image - 1, model.alphas_bar)
    loss, _ = model.loss(image.expand(8, -1, -1, -1))
    assert loss < 1e-6
