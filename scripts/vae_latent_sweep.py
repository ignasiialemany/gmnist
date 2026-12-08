"""The grid of models behind the latent-space study: train it, then encode the test set.

    uv run python scripts/vae_latent_sweep.py train     # 28 runs, into runs/vae_sweep/
    uv run python scripts/vae_latent_sweep.py encode    # their codes, into outputs/vae_sweep/

The grid has one row per latent size and one column per model: an autoencoder, then a
VAE for each beta. Every cell is an ordinary training run of the `genmnist` command
with its config file's settings, changed only in latent size and beta, so it can be
opened in TensorBoard like any other run.

`train` skips the cells that are already finished, so it can be stopped and started
again. `encode` puts the 10,000 test images through each trained model and writes

    outputs/vae_sweep/latents.npz    the code of every image, per cell, and the digit labels
    outputs/vae_sweep/results.csv    per cell: reconstruction loss, KL, active dimensions

In `latents.npz` the array `<cell>` holds the codes, shape (10000, latent_dim). For a VAE
that is the centre of each image's q(z|x), and `<cell>_std` holds the standard deviation
of the noise its encoder adds around that centre, in the same shape.
"""

import argparse
import csv
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import Tensor

from genmnist.data import MNISTDataModule
from genmnist.models import VAE, Autoencoder, GenerativeModel
from genmnist.nn import ConvVAENet

REPO = Path(__file__).resolve().parents[1]

LATENT_DIMS = (2, 8, 32, 128)
BETAS = (0.1, 0.5, 1.0, 4.0, 6.0, 10.0)

SWEEP = "vae_sweep"  # the runs go in runs/vae_sweep/, the results in outputs/vae_sweep/
FINISHED = "finished"  # an empty file in a run's folder, written once it has trained to the end


@dataclass(frozen=True)
class Cell:
    """One model of the grid. Without a `beta` it is the autoencoder."""

    latent_dim: int
    beta: float | None = None

    @property
    def name(self) -> str:
        model = "ae" if self.beta is None else f"beta{self.beta:g}"
        return f"z{self.latent_dim}_{model}"

    def run_dir(self, runs_dir: Path) -> Path:
        return runs_dir / SWEEP / self.name

    def fit_args(self, runs_dir: Path) -> list[str]:
        """The arguments to `genmnist` that train this cell."""
        config = "autoencoder" if self.beta is None else "vae"
        args = [
            "fit",
            f"--config={REPO / 'configs' / f'{config}.yaml'}",
            f"--model.init_args.net.init_args.latent_dim={self.latent_dim}",
            # Together these three name the run's folder, `run_dir`.
            f"--trainer.logger.init_args.save_dir={runs_dir}",
            f"--trainer.logger.init_args.name={SWEEP}",
            f"--trainer.logger.init_args.version={self.name}",
            "--trainer.enable_progress_bar=false",
        ]
        if self.beta is not None:
            # Always passed, so the sweep does not depend on the beta in the config file.
            args.append(f"--model.init_args.beta={self.beta}")
        return args


CELLS = [Cell(latent_dim, beta) for latent_dim in LATENT_DIMS for beta in (None, *BETAS)]


# --- train ----------------------------------------------------------------------------


def train_cell(cell: Cell, runs_dir: Path, extra_args: Sequence[str] = ()) -> float:
    """Train one cell in a process of its own. Returns how many seconds it took."""
    run_dir = cell.run_dir(runs_dir)
    # A folder without the `finished` file is what an interrupted run left behind.
    # Training into it again would put second copies of the logs and checkpoints next
    # to the stale ones, so the cell starts again from an empty folder.
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)

    start = time.perf_counter()
    command = [sys.executable, "-m", "genmnist.cli", *cell.fit_args(runs_dir), *extra_args]
    with open(run_dir / "train.log", "w") as log:
        # cwd: the config files name the data folder relative to the repo.
        subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
    (run_dir / FINISHED).touch()
    return time.perf_counter() - start


def train(
    cells: Sequence[Cell],
    jobs: int,
    runs_dir: Path = REPO / "runs",
    extra_args: Sequence[str] = (),
) -> None:
    """Train every cell that is not finished yet, `jobs` of them at a time."""
    todo = [cell for cell in cells if not (cell.run_dir(runs_dir) / FINISHED).exists()]
    print(f"{len(cells) - len(todo)} of {len(cells)} cells are already trained.")
    print(f"Training {len(todo)}, {jobs} at a time, into {runs_dir / SWEEP}/", flush=True)

    failed = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(train_cell, cell, runs_dir, extra_args): cell for cell in todo}
        try:
            for count, future in enumerate(as_completed(futures), start=1):
                cell = futures[future]
                try:
                    print(f"[{count}/{len(todo)}] {cell.name}: {future.result():.0f} s", flush=True)
                except subprocess.CalledProcessError:
                    failed.append(cell.name)
                    log = cell.run_dir(runs_dir) / "train.log"
                    print(f"[{count}/{len(todo)}] {cell.name}: FAILED, see {log}", flush=True)
        except KeyboardInterrupt:
            pool.shutdown(cancel_futures=True)  # do not start the cells still waiting
            raise
    if failed:
        raise SystemExit(f"{len(failed)} cells failed: {', '.join(failed)}")


# --- encode ---------------------------------------------------------------------------


def load_model(cell: Cell, run_dir: Path) -> GenerativeModel:
    """The cell's trained model, with its network rebuilt from the config the run saved."""
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    net = ConvVAENet(**config["model"]["init_args"]["net"]["init_args"])
    model_class = Autoencoder if cell.beta is None else VAE
    # `best.ckpt` is the epoch with the lowest validation loss.
    return model_class.load_from_checkpoint(run_dir / "checkpoints" / "best.ckpt", net=net)


def count_active_dims(codes: Tensor, threshold: float = 0.01) -> int:
    """How many latent dimensions tell images apart.

    A dimension is active if the code's value in it changes from image to image: its
    variance over the images, shape (N, latent_dim), is above `threshold`. A dimension
    the KL term has switched off gives every image the prior's mean, 0, so its variance
    is close to 0.
    """
    return int((codes.var(dim=0) > threshold).sum())


@torch.no_grad()
def encode_cell(
    model: GenerativeModel, batches: Sequence[tuple[Tensor, Tensor]]
) -> tuple[Tensor, Tensor, dict[str, float]]:
    """The code of every image, the noise std around it, and the model's averaged loss terms.

    The noise std only means something for a VAE: the autoencoder never trains that output.
    """
    torch.manual_seed(0)  # the VAE's loss draws z at random; fixed, so the numbers repeat
    codes, noise_stds, totals, num_images = [], [], {}, 0
    for x, _ in batches:
        x = x.to(model.device)
        # The encoder's mean is the autoencoder's code, and the centre of the VAE's q(z|x).
        # Its log-variance gives the std of the noise the VAE adds: z = mean + std * noise.
        mean, logvar = model.net.encode(x)
        codes.append(mean.cpu())
        noise_stds.append(torch.exp(0.5 * logvar).cpu())
        # The same terms training logs: `recon`, and `kl` for the VAE.
        _, metrics = model.loss(x)
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + value.item() * len(x)
        num_images += len(x)
    metrics = {name: total / num_images for name, total in totals.items()}
    return torch.cat(codes), torch.cat(noise_stds), metrics


def encode(
    cells: Sequence[Cell],
    runs_dir: Path = REPO / "runs",
    out_dir: Path = REPO / "outputs" / SWEEP,
    data_dir: Path = REPO / "data",
) -> None:
    """Encode the test set with every cell, and write `latents.npz` and `results.csv`."""
    missing = [cell.name for cell in cells if not (cell.run_dir(runs_dir) / FINISHED).exists()]
    if missing:
        raise SystemExit(f"Not trained yet: {', '.join(missing)}. Run `train` first.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = MNISTDataModule(data_dir=str(data_dir), batch_size=1000, num_workers=0)
    data.setup("test")
    batches = list(data.test_dataloader())  # the 10,000 test images, loaded once for all cells
    labels = torch.cat([digits for _, digits in batches])

    latents, rows = {"labels": labels.numpy()}, []
    for cell in cells:
        model = load_model(cell, cell.run_dir(runs_dir)).to(device).eval()
        codes, noise_std, metrics = encode_cell(model, batches)
        latents[cell.name] = codes.numpy()
        if cell.beta is not None:
            latents[f"{cell.name}_std"] = noise_std.numpy()
        rows.append(
            {
                "cell": cell.name,
                "model": "autoencoder" if cell.beta is None else "vae",
                "latent_dim": cell.latent_dim,
                "beta": "" if cell.beta is None else cell.beta,
                "recon": round(metrics["recon"], 3),
                # The autoencoder has no distribution over z, so no KL.
                "kl": round(metrics["kl"], 3) if "kl" in metrics else "",
                "active_dims": count_active_dims(codes),
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "latents.npz", **latents)
    with open(out_dir / "results.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'cell':<14}{'recon':>9}{'kl':>9}{'active dims':>14}")
    for row in rows:
        active = f"{row['active_dims']} of {row['latent_dim']}"
        kl = "-" if row["kl"] == "" else f"{row['kl']:.2f}"
        print(f"{row['cell']:<14}{row['recon']:>9.2f}{kl:>9}{active:>14}")
    print(f"Wrote {out_dir / 'latents.npz'} and {out_dir / 'results.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="train every cell that is not finished")
    train_parser.add_argument("--jobs", type=int, default=4, help="cells to train at once")
    commands.add_parser("encode", help="encode the test set with every trained cell")
    args = parser.parse_args()

    if args.command == "train":
        train(CELLS, jobs=args.jobs)
    else:
        encode(CELLS)


if __name__ == "__main__":
    main()
