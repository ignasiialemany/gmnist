# generative-mnist

Generative modelling methods on MNIST, each implemented from scratch in plain PyTorch
and trained through one command-line interface, so that the methods can be read,
swapped and compared side by side.

The aim is understanding rather than state-of-the-art samples: each method's math lives
in one file, next to a note that derives it and maps every equation to its code.

## Methods

| Method | Status | Code | Notes |
| --- | --- | --- | --- |
| Variational autoencoder | trained | [`models/vae.py`](src/genmnist/models/vae.py) | [`docs/vae.md`](docs/vae.md) |
| Autoencoder (the VAE's baseline; reconstructs, but has no prior to generate from) | trained | [`models/autoencoder.py`](src/genmnist/models/autoencoder.py) | [`docs/vae.md`](docs/vae.md#the-autoencoder-baseline) |
| Diffusion (DDPM, with DDIM sampling) | implemented; full-size training run pending | [`models/ddpm.py`](src/genmnist/models/ddpm.py) | [`docs/ddpm.md`](docs/ddpm.md) |
| Flow matching | planned | | |
| Normalizing flow (RealNVP) | planned | | |

A shared evaluation (Fréchet distance in the feature space of a small MNIST classifier,
digit coverage, sampling cost, likelihoods) is planned once all four methods are in.

## Samples

| VAE |
| --- |
| ![VAE samples](docs/images/vae.png) |

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer.

```bash
uv sync
```

MNIST is downloaded into `data/` the first time anything runs.

## Usage

Each method has one self-contained config in `configs/`. To change a hyperparameter,
edit the YAML file.

```bash
# train
uv run genmnist fit --config configs/vae.yaml

# watch losses and sample grids
uv run tensorboard --logdir runs

# generate 10,000 samples from a trained checkpoint
uv run genmnist predict --config configs/vae.yaml \
    --ckpt_path runs/vae/version_0/checkpoints/last.ckpt
```

Where things end up:

- `runs/<method>/version_N/`: TensorBoard logs, the resolved config, checkpoints
  (`last.ckpt` and `best.ckpt`), and a PNG sample grid every few epochs in `samples/`.
- `outputs/<method>/`: what `predict` writes. `grid.png` is for looking at;
  `samples.pt` holds all generated images as a `uint8` tensor.

Experiments that need several runs are scripts in `scripts/`. The first one trains an
autoencoder and a VAE for each β in a grid over the latent size, 28 runs in all, then
encodes the test set with each of them:

```bash
# train the cells that are not finished yet, four at a time (about 40 minutes on one GPU)
uv run python scripts/vae_latent_sweep.py train

# write every model's codes of the 10,000 test images, and a table of results
uv run python scripts/vae_latent_sweep.py encode
```

- `runs/vae_sweep/<cell>/`: one ordinary training run per cell, named by latent size
  and model: `z32_ae`, `z32_beta0.5`, ...
- `outputs/vae_sweep/`: `latents.npz` holds the codes of every cell, the size of the
  noise each VAE adds around them, and the digit labels; `results.csv` holds each cell's
  reconstruction loss, KL and number of active latent dimensions.

A second script reads the same trained models and writes what the figures of the VAE
notes are drawn from:

```bash
uv run python scripts/vae_theory_data.py
```

- `outputs/vae_sweep/curves.npz`: the loss terms each run logged while it trained.
- `outputs/vae_sweep/images.npz`: for each cell, reconstructions of one test image per
  digit, generated samples, images decoded along the line between two codes, and for
  latent size 2 the whole latent plane decoded on a grid.

[`notebooks/vae_theory.ipynb`](notebooks/vae_theory.ipynb) goes from the theory of the VAE
to these runs: it derives the ELBO and the loss step by step, and after each piece
measures the same thing in the trained models. It reads the files the two scripts write,
loads a few of the trained models, and runs on a CPU in about a minute:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.record_timing=False notebooks/vae_theory.ipynb
```

## How the repo is organised

```
src/genmnist/
  data/        MNIST datamodule: images in [0, 1], padded to 32x32, same for every model
  models/      one LightningModule per method
    base.py         GenerativeModel: the shared train/val/optimiser code
    autoencoder.py  the VAE's baseline: reconstruction loss only
    vae.py
    ddpm.py
  nn/          plain torch networks, with no Lightning in them
  callbacks.py sample grids during training, sample files at inference
  cli.py       the `genmnist` command (LightningCLI)
configs/       one YAML per method
scripts/       experiments made of several training runs
  vae_latent_sweep.py  autoencoder and VAE over a grid of latent size and beta
  vae_theory_data.py   loss curves and decoded images of that grid, for the figures
notebooks/     theory and figures, drawn from the files the scripts write
  vae_theory.ipynb     the VAE from its probability model to the trained runs
docs/          one note per method
tests/
```

Every method subclasses `GenerativeModel` and implements two functions:

```python
def loss(self, x):
    """x: real images in [0, 1], shape (B, 1, 32, 32). Returns (scalar loss, metrics to log)."""


def sample(self, n):
    """Returns n generated images in [0, 1], shape (n, 1, 32, 32)."""
```

The base class turns those into training, validation, test and predict steps. A
method's network is passed to its constructor, so the config decides which network a
method uses. Adding a method means one file in `models/`, one YAML in `configs/`, and
nothing else.

## Tests

```bash
uv run pytest
```

The suite runs on CPU in a few seconds. It checks the data contract, that every model's
`loss` and `sample` meet the interface above, that every config in `configs/` can train
a batch, and the method-specific math that fails silently when wrong (for diffusion:
the noise schedules and the sampler steps).
