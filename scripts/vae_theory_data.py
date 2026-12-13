"""What the VAE theory notebook draws, computed once from the sweep's trained models.

    uv run python scripts/vae_theory_data.py    # reads runs/vae_sweep/, writes outputs/vae_sweep/

Needs the grid of `scripts/vae_latent_sweep.py` to be trained. Writes two files:

    outputs/vae_sweep/curves.npz    the loss terms each run logged while it trained
    outputs/vae_sweep/images.npz    images each model decodes

In `curves.npz` the array `<cell>/<stage>/<term>` has one row per logged point, as
(training step, value). `stage` is `train` or `val`; `term` is `recon`, and for a VAE
also `kl` and `elbo`. Validation is logged once per epoch, at the epoch's last step.

`images.npz` holds images as bytes, 0 to 255, shape (..., 32, 32):

    originals             (10, 32, 32)       the first test image of each digit, 0 to 9
    <cell>/recon          (10, 32, 32)       each original decoded from its code
    <cell>/recon_noisy    (5, 10, 32, 32)    VAE: decoded from 5 draws of z ~ q(z|x) each
    <cell>/samples        (32, 32, 32)       what `model.sample` generates
    <cell>/walk           (2, 9, 32, 32)     decoded along the line between two codes:
                                             a 4 to a 9, and a 0 to a 7
    <cell>/plane_prior    (15, 15, 32, 32)   latent size 2: z over a grid of the plane,
    <cell>/plane_codes    (15, 15, 32, 32)   row 0 at the top (largest second coordinate)
    <cell>/plane_codes_range    (4,)         that grid's left, right, bottom, top

`plane_prior` covers the square that holds the prior's 95% circle, ±2.45 in both
directions. `plane_codes` covers where the model's own test codes are, from their 1st
to their 99th percentile in each direction.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch import Tensor

from genmnist.data import MNISTDataModule
from genmnist.models import GenerativeModel
from vae_latent_sweep import CELLS, FINISHED, REPO, SWEEP, Cell, load_model

NUM_DIGITS = 10
NOISY_DRAWS = 5
NUM_SAMPLES = 32
WALKS = ((4, 9), (0, 7))  # two digits that look alike, and two that do not
WALK_STEPS = 9
PLANE_SIZE = 15
# The radius that holds 95% of a two-dimensional N(0, I): sqrt(-2 ln 0.05).
PRIOR_RADIUS = float(np.sqrt(-2 * np.log(0.05)))


def read_curves(run_dir: Path) -> dict[str, np.ndarray]:
    """The loss terms a run logged to TensorBoard, as `<stage>/<term>` -> (step, value) rows."""
    events = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})  # 0: keep every point
    events.Reload()
    curves = {}
    for tag in events.Tags()["scalars"]:
        stage, _, term = tag.partition("/")
        # `loss` is left out: it is `recon + beta * kl`, which the notebook can form itself.
        if stage in ("train", "val") and term != "loss":
            curves[tag] = np.array([[point.step, point.value] for point in events.Scalars(tag)])
    return curves


def first_of_each_digit(images: Tensor, labels: Tensor) -> Tensor:
    """The first image of each digit, 0 to 9, in that order."""
    return torch.stack([images[labels == digit][0] for digit in range(NUM_DIGITS)])


def to_bytes(images: Tensor) -> np.ndarray:
    """Images in [0, 1] with a channel axis, (..., 1, H, W), as bytes of shape (..., H, W)."""
    return (images.squeeze(-3) * 255).round().to(torch.uint8).cpu().numpy()


@torch.no_grad()
def decode(model: GenerativeModel, z: Tensor) -> Tensor:
    """The image the decoder draws for each z: the pixels' Bernoulli means."""
    return torch.sigmoid(model.net.decode(z))


def decode_plane(model: GenerativeModel, left: float, right: float, bottom: float, top: float):
    """Decode a `PLANE_SIZE` square grid of a two-dimensional latent space. Row 0 is `top`."""
    first = torch.linspace(left, right, PLANE_SIZE)
    second = torch.linspace(top, bottom, PLANE_SIZE)
    z = torch.stack(torch.meshgrid(first, second, indexing="xy"), dim=-1)  # (rows, columns, 2)
    images = decode(model, z.reshape(-1, 2).to(model.device))
    return images.reshape(PLANE_SIZE, PLANE_SIZE, *images.shape[1:])


@torch.no_grad()
def render_cell(model: GenerativeModel, cell: Cell, originals: Tensor) -> dict[str, np.ndarray]:
    """The images of one model, under the names the module docstring lists.

    `originals` is one image per digit, shape (10, 1, 32, 32), row d being digit d.
    """
    torch.manual_seed(0)  # the draws of z are random; fixed, so the images repeat
    originals = originals.to(model.device)
    mean, logvar = model.net.encode(originals)
    images = {"recon": decode(model, mean), "samples": model.sample(NUM_SAMPLES)}

    if cell.beta is not None:
        # What training shows the decoder: not the code but a draw around it.
        std = torch.exp(0.5 * logvar)
        noise = torch.randn(NOISY_DRAWS, *mean.shape, device=model.device)
        noisy = decode(model, (mean + std * noise).flatten(0, 1))
        images["recon_noisy"] = noisy.reshape(NOISY_DRAWS, NUM_DIGITS, *noisy.shape[1:])

    weights = torch.linspace(0, 1, WALK_STEPS, device=model.device)[:, None]
    images["walk"] = torch.stack(
        [decode(model, (1 - weights) * mean[a] + weights * mean[b]) for a, b in WALKS]
    )
    return {name: to_bytes(value) for name, value in images.items()}


@torch.no_grad()
def render_planes(
    model: GenerativeModel, batches: Sequence[tuple[Tensor, Tensor]]
) -> dict[str, np.ndarray]:
    """The two decoded grids of a model with latent size 2, and the range of the second."""
    codes = torch.cat([model.net.encode(x.to(model.device))[0] for x, _ in batches]).cpu()
    low, high = torch.quantile(codes, torch.tensor([0.01, 0.99]), dim=0).tolist()
    codes_range = (low[0], high[0], low[1], high[1])
    return {
        "plane_prior": to_bytes(
            decode_plane(model, -PRIOR_RADIUS, PRIOR_RADIUS, -PRIOR_RADIUS, PRIOR_RADIUS)
        ),
        "plane_codes": to_bytes(decode_plane(model, *codes_range)),
        "plane_codes_range": np.array(codes_range),
    }


def main(
    cells: Sequence[Cell] = CELLS,
    runs_dir: Path = REPO / "runs",
    out_dir: Path = REPO / "outputs" / SWEEP,
    data_dir: Path = REPO / "data",
) -> None:
    missing = [cell.name for cell in cells if not (cell.run_dir(runs_dir) / FINISHED).exists()]
    if missing:
        raise SystemExit(
            f"Not trained yet: {', '.join(missing)}. Run `scripts/vae_latent_sweep.py train` first."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = MNISTDataModule(data_dir=str(data_dir), batch_size=1000, num_workers=0)
    data.setup("test")
    batches = list(data.test_dataloader())
    originals = first_of_each_digit(*batches[0])

    curves, images = {}, {"originals": to_bytes(originals)}
    for cell in cells:
        run_dir = cell.run_dir(runs_dir)
        for tag, points in read_curves(run_dir).items():
            curves[f"{cell.name}/{tag}"] = points

        model = load_model(cell, run_dir).to(device).eval()
        rendered = render_cell(model, cell, originals)
        if cell.latent_dim == 2:
            rendered |= render_planes(model, batches)
        for name, value in rendered.items():
            images[f"{cell.name}/{name}"] = value
        print(cell.name, flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "curves.npz", **curves)
    np.savez_compressed(out_dir / "images.npz", **images)
    print(f"Wrote {out_dir / 'curves.npz'} and {out_dir / 'images.npz'}")


if __name__ == "__main__":
    main()
