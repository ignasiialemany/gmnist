import torch

from genmnist.data import IMAGE_SHAPE, MNISTDataModule
from genmnist.data.mnist import SampleCounts


def make_datamodule(data_dir: str, **kwargs) -> MNISTDataModule:
    dm = MNISTDataModule(data_dir=data_dir, num_workers=0, **kwargs)
    dm.prepare_data()
    dm.setup()
    return dm


def test_split_sizes(data_dir):
    dm = make_datamodule(data_dir)
    assert (len(dm.train_set), len(dm.val_set), len(dm.test_set)) == (55000, 5000, 10000)


def test_split_is_the_same_every_time(data_dir):
    first = make_datamodule(data_dir).val_set.indices
    second = make_datamodule(data_dir).val_set.indices
    assert first == second


def test_batches_are_padded_images_in_unit_range(data_dir):
    dm = make_datamodule(data_dir, batch_size=16)
    x, labels = next(iter(dm.val_dataloader()))
    assert x.shape == (16, *IMAGE_SHAPE)
    assert x.dtype == torch.float32
    assert x.min() == 0.0 and x.max() == 1.0
    # The 2-pixel border added by padding is black.
    assert x[:, :, :2, :].sum() == 0 and x[:, :, :, -2:].sum() == 0
    assert labels.shape == (16,)


def test_sample_counts_add_up_to_the_requested_total():
    assert list(SampleCounts(1050, 500)) == [500, 500, 50]
    assert list(SampleCounts(1000, 500)) == [500, 500]
    assert list(SampleCounts(3, 500)) == [3]
