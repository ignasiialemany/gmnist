"""The contract every generative model must meet, checked on small untrained networks."""

import pytest
import torch

from genmnist.data import IMAGE_SHAPE
from genmnist.models import DDPM, VAE, Autoencoder, GenerativeModel
from genmnist.nn import ConvVAENet, UNet


def make_autoencoder() -> Autoencoder:
    return Autoencoder(net=ConvVAENet(latent_dim=8, width=8))


def make_autoencoder_per_digit() -> Autoencoder:
    return Autoencoder(net=ConvVAENet(latent_dim=8, width=8), per_digit=True)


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
    "autoencoder-per-digit": make_autoencoder_per_digit,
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


@pytest.fixture
def labels() -> torch.Tensor:
    """Digits for `images`: two 3s, then two 7s."""
    return torch.tensor([3, 3, 7, 7])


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


def test_autoencoder_loss_leaves_the_code_statistics_alone(images):
    model = make_autoencoder().train()
    model.loss(images)
    # Nothing is tracked while training: the statistics come from `measure_codes` alone.
    assert torch.equal(model.code_mean, torch.zeros(8))
    assert torch.equal(model.code_var, torch.ones(8))


def test_autoencoder_measures_the_mean_and_variance_of_its_codes(images, labels):
    model = make_autoencoder()
    codes, _ = model.net.encode(images)
    # Two batches of two images: the statistics are over all four codes together.
    model.measure_codes([(images[:2], labels[:2]), (images[2:], labels[2:])])
    assert torch.allclose(model.code_mean, codes.mean(dim=0))
    assert torch.allclose(model.code_var, codes.var(dim=0))


def test_autoencoder_measures_each_digit_from_its_own_codes(images):
    model = make_autoencoder()
    codes, _ = model.net.encode(images)
    # The 3s and the 7s are split across the two batches.
    model.measure_codes([(images[:2], torch.tensor([3, 7])), (images[2:], torch.tensor([7, 3]))])
    threes, sevens = codes[[0, 3]], codes[[1, 2]]
    assert torch.allclose(model.digit_mean[3], threes.mean(dim=0))
    assert torch.allclose(model.digit_var[3], threes.var(dim=0))
    assert torch.allclose(model.digit_mean[7], sevens.mean(dim=0))
    assert torch.allclose(model.digit_var[7], sevens.var(dim=0))
    # Digits that were not among the images keep their starting statistics.
    others = [d for d in range(10) if d not in (3, 7)]
    assert torch.equal(model.digit_mean[others], torch.zeros(8, 8))
    assert torch.equal(model.digit_var[others], torch.ones(8, 8))


def test_autoencoder_skips_a_digit_with_a_single_code(images):
    model = make_autoencoder()
    model.measure_codes([(images, torch.tensor([3, 3, 3, 7]))])
    # One code has no variance to measure, so digit 7 keeps its starting statistics.
    assert torch.equal(model.digit_mean[7], torch.zeros(8))
    assert torch.equal(model.digit_var[7], torch.ones(8))
    assert not torch.equal(model.digit_mean[3], torch.zeros(8))


def decode_constant_code(model: Autoencoder, value: float) -> torch.Tensor:
    """The image the decoder draws for the code whose every entry is `value`."""
    return torch.sigmoid(model.net.decode(torch.full((1, 8), value)))[0]


def test_autoencoder_samples_from_the_measured_code_statistics():
    model = make_autoencoder().eval()
    # With zero variance every draw is the mean code, so every sample is its decoding.
    model.code_mean.fill_(3.0)
    model.code_var.zero_()
    samples = model.sample(2)
    assert torch.allclose(samples[0], decode_constant_code(model, 3.0))
    assert torch.allclose(samples[1], decode_constant_code(model, 3.0))


def test_autoencoder_samples_the_digits_it_is_asked_for():
    model = make_autoencoder().eval()
    # Give digit d the mean code (d, d, ..., d) and no variance.
    model.digit_mean.copy_(torch.arange(10.0)[:, None].expand(10, 8))
    model.digit_var.zero_()
    samples = model.sample(3, labels=torch.tensor([2, 5, 5]))
    assert torch.allclose(samples[0], decode_constant_code(model, 2.0))
    assert torch.allclose(samples[1], decode_constant_code(model, 5.0))
    assert torch.allclose(samples[2], decode_constant_code(model, 5.0))


def test_autoencoder_per_digit_draws_from_the_digit_statistics_by_default():
    model = make_autoencoder_per_digit().eval()
    # Every digit shares one mean code, so any random digit decodes to the same image,
    # which the overall statistics (left at mean 0) would not produce.
    model.digit_mean.fill_(4.0)
    model.digit_var.zero_()
    assert torch.allclose(model.sample(1)[0], decode_constant_code(model, 4.0))
