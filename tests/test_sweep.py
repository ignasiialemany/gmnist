"""scripts/vae_latent_sweep.py: which runs it launches, which it skips, and how it counts
active dimensions. Training and encoding themselves are the CLI's and the models' code."""

import pytest
import torch
import yaml

import vae_latent_sweep as sweep
from genmnist.cli import main
from genmnist.data import IMAGE_SHAPE
from genmnist.models import VAE
from genmnist.nn import ConvVAENet
from vae_latent_sweep import BETAS, CELLS, LATENT_DIMS, Cell, count_active_dims


def test_grid_has_an_autoencoder_and_a_vae_per_beta_for_each_latent_size():
    assert len(CELLS) == len(LATENT_DIMS) * (1 + len(BETAS)) == 28
    assert len({cell.name for cell in CELLS}) == 28  # each cell gets a run folder of its own


def test_cell_names():
    assert Cell(32).name == "z32_ae"
    assert Cell(32, 0.5).name == "z32_beta0.5"
    assert Cell(128, 10.0).name == "z128_beta10"


@pytest.mark.parametrize(
    ("cell", "model_class"),
    [(Cell(8), "genmnist.models.Autoencoder"), (Cell(8, 4.0), "genmnist.models.VAE")],
    ids=["autoencoder", "vae"],
)
def test_fit_args_resolve_to_the_intended_run(cell, model_class, tmp_path, capsys):
    # `--print_config` makes the real CLI resolve the arguments and print the outcome,
    # without training. A mistyped option name fails here.
    with pytest.raises(SystemExit) as exit_info:
        main([*cell.fit_args(tmp_path), "--print_config"])
    assert exit_info.value.code == 0
    config = yaml.safe_load(capsys.readouterr().out)

    model = config["model"]
    assert model["class_path"] == model_class
    assert model["init_args"]["net"]["init_args"]["latent_dim"] == 8
    if cell.beta is not None:
        # Whatever beta the config file holds, the cell's own is what trains.
        assert model["init_args"]["beta"] == 4.0
    logger = config["trainer"]["logger"]["init_args"]
    assert (tmp_path / logger["name"] / logger["version"]) == cell.run_dir(tmp_path)
    assert logger["save_dir"] == str(tmp_path)


def test_train_skips_finished_cells_and_retrains_the_rest(tmp_path, monkeypatch):
    finished, interrupted, new = Cell(2), Cell(2, 1.0), Cell(8)
    finished.run_dir(tmp_path).mkdir(parents=True)
    (finished.run_dir(tmp_path) / sweep.FINISHED).touch()
    # A run that was stopped part-way has a folder, and checkpoints, but no `finished` file.
    (interrupted.run_dir(tmp_path) / "checkpoints").mkdir(parents=True)
    (interrupted.run_dir(tmp_path) / "checkpoints" / "last.ckpt").touch()

    trained = []
    monkeypatch.setattr(sweep, "train_cell", lambda cell, *args: trained.append(cell) or 0.0)
    sweep.train([finished, interrupted, new], jobs=1, runs_dir=tmp_path)
    assert trained == [interrupted, new]


def test_a_failed_run_is_not_marked_finished_and_starts_from_an_empty_folder(tmp_path, monkeypatch):
    cell = Cell(2)
    stale = cell.run_dir(tmp_path) / "checkpoints" / "last.ckpt"
    stale.parent.mkdir(parents=True)
    stale.touch()

    def fail(command, **kwargs):
        assert not stale.exists()  # the interrupted run's files are gone before training
        raise sweep.subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(sweep.subprocess, "run", fail)
    with pytest.raises(SystemExit, match="z2_ae"):
        sweep.train([cell], jobs=1, runs_dir=tmp_path)
    assert not (cell.run_dir(tmp_path) / sweep.FINISHED).exists()


def test_encode_cell_returns_the_codes_and_the_noise_around_them():
    torch.manual_seed(0)
    model = VAE(net=ConvVAENet(latent_dim=3, width=8)).eval()
    generator = torch.Generator().manual_seed(0)
    batches = [(torch.rand(4, *IMAGE_SHAPE, generator=generator), torch.zeros(4)) for _ in range(2)]

    codes, noise_std, metrics = sweep.encode_cell(model, batches)
    mean, logvar = model.net.encode(torch.cat([x for x, _ in batches]))
    assert torch.allclose(codes, mean, atol=1e-6)  # the centre of q(z|x), for all 8 images
    assert torch.allclose(noise_std, logvar.exp().sqrt(), atol=1e-6)
    assert set(metrics) >= {"recon", "kl"}


def test_count_active_dims():
    generator = torch.Generator().manual_seed(0)
    codes = torch.zeros(1000, 4)
    codes[:, 0] = torch.randn(1000, generator=generator)  # varies across images: active
    codes[:, 1] = 3.0  # the same for every image, however far from 0
    codes[:, 2] = 0.01 * torch.randn(1000, generator=generator)  # variance 0.0001
    codes[:, 3] = 0.5 * torch.randn(1000, generator=generator)  # variance 0.25: active
    assert count_active_dims(codes) == 2
