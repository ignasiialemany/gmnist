"""scripts/vae_theory_data.py: the curves it reads from a run's logs and the images it
renders from a model, checked on small untrained models."""

import numpy as np
import pytest
import torch
from torch.utils.tensorboard import SummaryWriter

import vae_theory_data as theory
from genmnist.data import IMAGE_SHAPE
from genmnist.models import VAE, Autoencoder
from genmnist.nn import ConvVAENet
from vae_latent_sweep import Cell


def test_read_curves_keeps_the_loss_terms_of_both_stages(tmp_path):
    writer = SummaryWriter(str(tmp_path))
    for step, value in ((49, 200.0), (99, 150.0)):
        writer.add_scalar("train/recon", value, step)
        writer.add_scalar("train/loss", value, step)
    writer.add_scalar("val/kl", 12.5, 99)
    writer.add_scalar("epoch", 0, 99)
    writer.close()

    curves = theory.read_curves(tmp_path)
    assert set(curves) == {"train/recon", "val/kl"}  # not `loss`, not Lightning's `epoch`
    assert curves["train/recon"].tolist() == [[49, 200.0], [99, 150.0]]
    assert curves["val/kl"].tolist() == [[99, 12.5]]


def test_first_of_each_digit():
    labels = torch.tensor([3, 1, 0, 1, 2, 0, 9, 8, 7, 6, 5, 4, 3])
    images = torch.arange(len(labels), dtype=torch.float32)[:, None]
    picked = theory.first_of_each_digit(images, labels)
    assert picked[:, 0].tolist() == [2, 1, 4, 0, 11, 10, 9, 8, 7, 6]


@pytest.fixture
def originals() -> torch.Tensor:
    return torch.rand(10, *IMAGE_SHAPE, generator=torch.Generator().manual_seed(0))


def test_render_cell_of_a_vae(originals):
    torch.manual_seed(0)
    model = VAE(net=ConvVAENet(latent_dim=3, width=8)).eval()
    images = theory.render_cell(model, Cell(3, 1.0), originals)

    assert {name: value.shape for name, value in images.items()} == {
        "recon": (10, 32, 32),
        "samples": (32, 32, 32),
        "recon_noisy": (5, 10, 32, 32),
        "walk": (2, 9, 32, 32),
    }
    assert all(value.dtype == np.uint8 for value in images.values())

    # `recon` decodes the code itself, the centre of q(z|x).
    expected = torch.sigmoid(model.net.decode(model.net.encode(originals)[0]))
    assert np.array_equal(images["recon"], theory.to_bytes(expected))
    # A walk starts at one original's reconstruction and ends at the other's.
    for walk, (start, end) in zip(images["walk"], theory.WALKS, strict=True):
        assert np.array_equal(walk[0], images["recon"][start])
        assert np.array_equal(walk[-1], images["recon"][end])
    # The noisy reconstructions are draws: they differ from each other.
    assert not np.array_equal(images["recon_noisy"][0], images["recon_noisy"][1])
    # The same call gives the same draws.
    again = theory.render_cell(model, Cell(3, 1.0), originals)
    assert all(np.array_equal(images[name], again[name]) for name in images)


def test_render_cell_of_an_autoencoder_has_no_noisy_reconstructions(originals):
    torch.manual_seed(0)
    model = Autoencoder(net=ConvVAENet(latent_dim=3, width=8)).eval()
    assert set(theory.render_cell(model, Cell(3), originals)) == {"recon", "samples", "walk"}


def test_render_planes_lays_the_grid_out_like_a_plot(originals):
    torch.manual_seed(0)
    model = VAE(net=ConvVAENet(latent_dim=2, width=8)).eval()
    planes = theory.render_planes(model, [(originals, torch.zeros(10))])
    assert planes["plane_prior"].shape == planes["plane_codes"].shape == (15, 15, 32, 32)

    def image_at(first: float, second: float) -> np.ndarray:
        return theory.to_bytes(
            theory.decode(model, torch.tensor([[first, second]], dtype=torch.float32))
        )[0]

    # Top-left is the smallest first coordinate and the largest second one.
    radius = theory.PRIOR_RADIUS
    assert np.array_equal(planes["plane_prior"][0, 0], image_at(-radius, radius))
    assert np.array_equal(planes["plane_prior"][-1, -1], image_at(radius, -radius))
    assert np.array_equal(planes["plane_prior"][7, 7], image_at(0.0, 0.0))

    left, right, bottom, top = planes["plane_codes_range"].tolist()
    assert left < right and bottom < top
    assert np.array_equal(planes["plane_codes"][0, -1], image_at(right, top))
