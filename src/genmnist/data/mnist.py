"""MNIST as a method-agnostic LightningDataModule.

Every model receives the same thing: images in [0, 1], padded from 28x28 to 32x32.
Each model converts to the space its method needs inside its own `loss`, so one data
config works unchanged with all of them.
"""

import lightning as L
import torch
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from torchvision.datasets import MNIST

IMAGE_SHAPE = (1, 32, 32)


class SampleCounts(Dataset):
    """The "dataset" used for generation: item i is how many samples batch i should hold.

    Generating needs no input images, but `Trainer.predict` needs a dataloader. This one
    yields batch sizes that add up to `num_samples`.
    """

    def __init__(self, num_samples: int, batch_size: int):
        full, rest = divmod(num_samples, batch_size)
        self.counts = [batch_size] * full + ([rest] if rest else [])

    def __len__(self) -> int:
        return len(self.counts)

    def __getitem__(self, i: int) -> int:
        return self.counts[i]


class MNISTDataModule(L.LightningDataModule):
    """MNIST with a fixed train/validation split and a held-out test set.

    Args:
        data_dir: where the dataset is downloaded to.
        batch_size: batch size for the train, validation and test loaders.
        num_workers: dataloader worker processes.
        val_size: how many of the 60,000 training images are held out for validation.
        split_seed: seed for the train/validation split, independent of the training seed
            so the split stays the same when the training seed changes.
        num_samples: how many images `predict` generates.
        sample_batch_size: how many images `predict` generates per batch.
    """

    def __init__(
        self,
        data_dir: str = "data",
        batch_size: int = 128,
        num_workers: int = 4,
        val_size: int = 5000,
        split_seed: int = 0,
        num_samples: int = 10000,
        sample_batch_size: int = 500,
    ):
        super().__init__()
        self.save_hyperparameters()
        # 28x28 -> 32x32 so the image halves cleanly (32 -> 16 -> 8); values in [0, 1].
        self.transform = transforms.Compose([transforms.Pad(2), transforms.ToTensor()])

    def prepare_data(self) -> None:
        MNIST(self.hparams.data_dir, train=True, download=True)
        MNIST(self.hparams.data_dir, train=False, download=True)

    def setup(self, stage: str | None = None) -> None:
        if stage in ("fit", "validate", None):
            full = MNIST(self.hparams.data_dir, train=True, transform=self.transform)
            sizes = [len(full) - self.hparams.val_size, self.hparams.val_size]
            generator = torch.Generator().manual_seed(self.hparams.split_seed)
            self.train_set, self.val_set = random_split(full, sizes, generator=generator)
        if stage in ("test", None):
            self.test_set = MNIST(self.hparams.data_dir, train=False, transform=self.transform)

    def _loader(self, dataset: Dataset, shuffle: bool) -> DataLoader:
        # Pinned host memory only speeds up copies to a GPU, and asking for it starts
        # CUDA, so request it only when the run is actually on one.
        on_gpu = self.trainer is not None and self.trainer.strategy.root_device.type == "cuda"
        return DataLoader(
            dataset,
            batch_size=self.hparams.batch_size,
            shuffle=shuffle,
            drop_last=shuffle,
            num_workers=self.hparams.num_workers,
            persistent_workers=self.hparams.num_workers > 0,
            pin_memory=on_gpu,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_set, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_set, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test_set, shuffle=False)

    def predict_dataloader(self) -> DataLoader:
        counts = SampleCounts(self.hparams.num_samples, self.hparams.sample_batch_size)
        return DataLoader(counts, batch_size=None)
