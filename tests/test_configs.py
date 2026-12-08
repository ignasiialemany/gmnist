"""Every config in configs/ must run: one training batch, one validation batch, and a
small generation pass that writes sample files."""

from pathlib import Path

import lightning as L
import pytest
import torch
from lightning.pytorch.callbacks import EMAWeightAveraging
from lightning.pytorch.loggers import TensorBoardLogger

from genmnist.callbacks import SampleGrid, SampleWriter
from genmnist.cli import main
from genmnist.data import IMAGE_SHAPE, MNISTDataModule
from genmnist.models import DDPM, VAE, Autoencoder
from genmnist.nn import ConvVAENet, UNet

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"))


@pytest.mark.parametrize("config", CONFIGS, ids=lambda p: p.stem)
def test_config_trains_one_batch(config, data_dir, tmp_path):
    main(
        [
            "fit",
            f"--config={config}",
            f"--trainer.default_root_dir={tmp_path}",
            "--trainer.fast_dev_run=true",
            "--trainer.accelerator=cpu",
            "--trainer.enable_progress_bar=false",
            f"--data.data_dir={data_dir}",
            "--data.num_workers=0",
            "--data.batch_size=8",
        ]
    )


def test_predict_takes_per_digit_from_the_config_not_the_checkpoint(
    tmp_path, data_dir, monkeypatch
):
    seen = []
    original = Autoencoder.sample

    def spy(self, n, labels=None):
        seen.append(self.per_digit)
        return original(self, n, labels)

    monkeypatch.setattr(Autoencoder, "sample", spy)
    common = [
        f"--config={CONFIGS[0].parent / 'autoencoder.yaml'}",
        "--trainer.accelerator=cpu",
        "--trainer.enable_progress_bar=false",
        "--trainer.callbacks=[]",  # no sample files written outside tmp_path
        f"--data.data_dir={data_dir}",
        "--data.num_workers=0",
        "--data.batch_size=8",
        "--data.num_samples=4",
    ]
    # Train with the default, per_digit false, so that is what the checkpoint was made with.
    main(
        [
            "fit",
            *common,
            f"--trainer.logger.init_args.save_dir={tmp_path}",
            "--trainer.max_epochs=1",
            "--trainer.limit_train_batches=2",
            "--trainer.limit_val_batches=1",
        ]
    )
    checkpoint = next(tmp_path.rglob("*.ckpt"))

    main(["predict", *common, f"--ckpt_path={checkpoint}", "--model.init_args.per_digit=true"])
    assert seen == [True]


def test_checkpoints_hold_the_code_statistics_of_their_own_encoder(
    tmp_path, data_dir, monkeypatch
):
    passes = []
    original = Autoencoder.measure_codes

    def spy(self, batches):
        passes.append(list(batches))
        original(self, passes[-1])

    monkeypatch.setattr(Autoencoder, "measure_codes", spy)
    # The config's own callbacks, so the checkpoints are saved the way a real run saves them.
    main(
        [
            "fit",
            f"--config={CONFIGS[0].parent / 'autoencoder.yaml'}",
            f"--trainer.logger.init_args.save_dir={tmp_path}",
            "--trainer.accelerator=cpu",
            "--trainer.enable_progress_bar=false",
            "--trainer.max_epochs=2",
            "--trainer.limit_train_batches=2",
            "--trainer.limit_val_batches=1",
            f"--data.data_dir={data_dir}",
            "--data.num_workers=0",
            "--data.batch_size=8",
        ]
    )
    assert [len(batches) for batches in passes] == [2, 2]  # one pass per epoch

    def matches_its_encoder(checkpoint: Path, batches: list) -> bool:
        """Does measuring `batches` again, with the saved encoder, give the saved statistics?"""
        saved = torch.load(checkpoint)["state_dict"]
        model = Autoencoder(net=ConvVAENet())
        model.load_state_dict(saved)
        original(model, batches)
        return all(
            torch.allclose(getattr(model, name), saved[name], atol=1e-6)
            for name in ("code_mean", "code_var", "digit_mean", "digit_var")
        )

    # Measured any earlier than the epoch's last weight update, the statistics would
    # belong to an encoder that has since changed.
    checkpoints = {p.name: p for p in tmp_path.rglob("*.ckpt")}
    assert matches_its_encoder(checkpoints["last.ckpt"], passes[1])
    assert any(matches_its_encoder(checkpoints["best.ckpt"], batches) for batches in passes)


def test_predict_writes_samples_and_grid(tmp_path, data_dir):
    model = VAE(net=ConvVAENet(latent_dim=8, width=8))
    dm = MNISTDataModule(data_dir=data_dir, num_workers=0, num_samples=25, sample_batch_size=10)
    trainer = L.Trainer(
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        callbacks=[SampleWriter(output_dir=str(tmp_path), grid_samples=16)],
    )
    trainer.predict(model, datamodule=dm, return_predictions=False)

    samples = torch.load(tmp_path / "samples.pt")
    assert samples.shape == (25, *IMAGE_SHAPE)
    assert samples.dtype == torch.uint8
    assert (tmp_path / "grid.png").exists()


def run_two_batches(model, callbacks, tmp_path, data_dir) -> Path:
    """Train for one tiny epoch with a logger, and return the run folder."""
    dm = MNISTDataModule(data_dir=data_dir, num_workers=0, batch_size=8)
    trainer = L.Trainer(
        accelerator="cpu",
        max_epochs=1,
        limit_train_batches=2,
        limit_val_batches=1,
        num_sanity_val_steps=0,
        logger=TensorBoardLogger(tmp_path, name="run"),
        enable_checkpointing=False,
        enable_progress_bar=False,
        callbacks=callbacks,
    )
    trainer.fit(model, datamodule=dm)
    return Path(trainer.log_dir)


def test_sample_grid_writes_one_png_per_epoch(tmp_path, data_dir):
    model = VAE(net=ConvVAENet(latent_dim=8, width=8))
    run_dir = run_two_batches(model, [SampleGrid(num_samples=4)], tmp_path, data_dir)
    assert [p.name for p in (run_dir / "samples").iterdir()] == ["epoch_001.png"]


def test_sample_grid_writes_raw_and_ema_grids_when_weights_are_averaged(tmp_path, data_dir):
    model = DDPM(net=UNet(channels=8, num_res_blocks=1), timesteps=20, sample_steps=2)
    callbacks = [EMAWeightAveraging(decay=0.9, use_buffers=False), SampleGrid(num_samples=4)]
    run_dir = run_two_batches(model, callbacks, tmp_path, data_dir)
    names = sorted(p.name for p in (run_dir / "samples").iterdir())
    assert names == ["epoch_001_ema.png", "epoch_001_raw.png"]
