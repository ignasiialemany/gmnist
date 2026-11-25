import torch

from genmnist.data import IMAGE_SHAPE
from genmnist.nn import UNet


def make_unet() -> UNet:
    torch.manual_seed(0)
    net = UNet(channels=8, num_res_blocks=1, dropout=0.0)
    # The output layer starts at zero; give it weights so the output depends on the input.
    torch.nn.init.normal_(net.out_conv.weight, std=0.1)
    return net


def test_output_has_the_shape_of_the_input():
    net = make_unet()
    for batch in (1, 3):
        x, t = torch.randn(batch, *IMAGE_SHAPE), torch.rand(batch)
        assert net(x, t).shape == x.shape


def test_fresh_network_predicts_zero():
    net = UNet(channels=8, num_res_blocks=1)
    assert net(torch.randn(2, *IMAGE_SHAPE), torch.rand(2)).abs().max() == 0


def test_output_depends_on_time():
    net = make_unet().eval()
    x = torch.randn(1, *IMAGE_SHAPE)
    early, late = net(x, torch.tensor([0.1])), net(x, torch.tensor([0.9]))
    assert not torch.allclose(early, late, atol=1e-4)


def test_batch_items_do_not_affect_each_other():
    net = make_unet().eval()
    x, t = torch.randn(3, *IMAGE_SHAPE), torch.rand(3)
    together = net(x, t)
    alone = net(x[:1], t[:1])
    assert torch.allclose(together[:1], alone, atol=1e-5)
