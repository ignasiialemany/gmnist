"""Every config in configs/ must run: one training batch, one validation batch, and a
small generation pass that writes sample files."""

from pathlib import Path

import lightning as L
import pytest
import torch

from genmnist.callbacks import SampleWriter
from genmnist.cli import main
from genmnist.data import IMAGE_SHAPE, MNISTDataModule
from genmnist.models import VAE
from genmnist.nn import ConvVAENet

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
