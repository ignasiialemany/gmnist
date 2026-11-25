"""Command-line entry point: `genmnist {fit,validate,test,predict} --config configs/<method>.yaml`.

The model is whichever LightningModule the config names by class path; the data is
always MNIST. `predict` generates samples, and needs `--ckpt_path <checkpoint>`.
"""

import lightning as L
from lightning.pytorch.cli import ArgsType, LightningCLI, SaveConfigCallback

from genmnist.data import MNISTDataModule


class SaveConfigOnFit(SaveConfigCallback):
    """Save the resolved config next to a training run's logs, and only for training."""

    def setup(self, trainer: L.Trainer, pl_module: L.LightningModule, stage: str) -> None:
        if stage == "fit":
            super().setup(trainer, pl_module, stage)


class GenMNISTCLI(LightningCLI):
    def before_instantiate_classes(self) -> None:
        # Generating samples logs nothing, but a logger would still open a new, empty
        # `runs/<method>/version_N` folder each time. The same config file is used for
        # training and generation, so the logger is switched off here for `predict`.
        if self.subcommand == "predict":
            self.config.predict.trainer.logger = False


def main(args: ArgsType = None) -> None:
    GenMNISTCLI(
        datamodule_class=MNISTDataModule,
        save_config_callback=SaveConfigOnFit,
        save_config_kwargs={"overwrite": True},
        args=args,
    )


if __name__ == "__main__":
    main()
