"""The contract every generative model must meet, checked on small untrained networks."""

import pytest
import torch

from genmnist.data import IMAGE_SHAPE
from genmnist.models import DDPM, VAE, Autoencoder, GenerativeModel
from genmnist.nn import ConvVAENet, UNet


def make_autoencoder() -> Autoencoder:
    return Autoencoder(net=ConvVAENet(latent_dim=8, width=8))


def make_vae() -> VAE:
    return VAE(net=ConvVAENet(latent_dim=8, width=8))


def make_unet() -> UNet:
    net = UNet(channels=8, num_res_blocks=1)
    # The output layer starts at zero, which would make every gradient behind it zero too.
    torch.nn.init.normal_(net.out_conv.weight, std=0.1)
    return net


def make_ddpm() -> DDPM:
    return DDPM(net=make_unet(), timesteps=20, sampler="ddim", sample_steps=4)


def make_ddpm_ancestral() -> DDPM:
    return DDPM(net=make_unet(), timesteps=20, sampler="ancestral")


MODEL_FACTORIES = {
    "autoencoder": make_autoencoder,
    "vae": make_vae,
    "ddpm": make_ddpm,
    "ddpm-ancestral": make_ddpm_ancestral,
}


@pytest.fixture(params=MODEL_FACTORIES)
def model(request) -> GenerativeModel:
    torch.manual_seed(0)
    return MODEL_FACTORIES[request.param]()


@pytest.fixture
def images() -> torch.Tensor:
    return torch.rand(4, *IMAGE_SHAPE, generator=torch.Generator().manual_seed(0))


def test_loss_is_a_finite_scalar_with_gradients(model, images):
    loss, metrics = model.loss(images)
    assert loss.shape == ()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(v) for v in metrics.values())
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_sample_returns_images_in_unit_range(model):
    samples = model.eval().sample(5)
    assert samples.shape == (5, *IMAGE_SHAPE)
    assert samples.min() >= 0.0 and samples.max() <= 1.0
    assert not samples.requires_grad


def test_vae_metrics_are_consistent_with_the_loss(images):
    torch.manual_seed(0)
    model = make_vae()
    model.beta = 4.0
    loss, m = model.loss(images)
    # loss = reconstruction + beta * KL, while the reported ELBO always uses beta = 1.
    assert torch.allclose(loss, m["recon"] + 4.0 * m["kl"])
    assert torch.allclose(m["elbo"], -(m["recon"] + m["kl"]))
    assert m["kl"] >= 0


def test_vae_kl_is_zero_when_the_encoder_outputs_the_prior(images):
    model = make_vae()
    # Zero the encoder's last layer, so it outputs mean 0 and log-variance 0: exactly N(0, I).
    last = model.net.encoder[-1]
    torch.nn.init.zeros_(last.weight)
    torch.nn.init.zeros_(last.bias)
    _, m = model.loss(images)
    assert m["kl"].abs() < 1e-6


def test_autoencoder_loss_has_no_randomness(images):
    model = make_autoencoder()
    first, _ = model.loss(images)
    second, _ = model.loss(images)
    # Unlike the VAE, no noise is added to the code, so the same batch gives the same loss.
    assert torch.equal(first, second)


def test_autoencoder_tracks_code_statistics_in_training_only(images):
    model = make_autoencoder()
    codes, _ = model.net.encode(images)

    model.eval().loss(images)
    assert torch.equal(model.code_mean, torch.zeros(8))
    assert torch.equal(model.code_var, torch.ones(8))

    model.train().loss(images)
    # One update moves the statistics from their start, (0, 1), towards the batch's.
    m = model.code_momentum
    assert torch.allclose(model.code_mean, m * codes.mean(dim=0))
    assert torch.allclose(model.code_var, (1 - m) + m * codes.var(dim=0, unbiased=False))


def test_autoencoder_samples_from_the_tracked_code_statistics():
    model = make_autoencoder().eval()
    # With zero variance every draw is the mean code, so every sample is its decoding.
    model.code_mean.fill_(3.0)
    model.code_var.zero_()
    expected = torch.sigmoid(model.net.decode(torch.full((1, 8), 3.0)))
    assert torch.allclose(model.sample(2), expected.expand(2, -1, -1, -1))
