"""A small time-conditioned U-Net, shared by diffusion and flow matching.

Signature: `net(x, t) -> tensor shaped like x`, where `x` is a batch of 32x32 images and
`t` is one number in [0, 1] per image saying where along the noise-to-data path that
image sits. What the output means (predicted noise, predicted velocity) is decided by
the method that trains the network, not by the network.

Layout, following the DDPM paper's network at reduced size:

    32x32 --ResBlocks--> 16x16 --ResBlocks--> 8x8 --ResBlocks + attention--> (middle)
      |                    |                   |
      +---- skip ----------+---- skip ---------+----> mirrored on the way back up

The downward path compresses the image to see large-scale structure; the upward path
restores resolution, and the skip connections hand it the fine detail lost on the way
down.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

GROUPS = 8  # GroupNorm groups; every channel count below is a multiple of this.


def sinusoidal_embedding(t: Tensor, dim: int, max_period: float = 10000.0) -> Tensor:
    """Encode a scalar per batch item as `dim` sines and cosines of different frequencies.

    Feeding the raw number t to the network works poorly: nearby values of t are hard to
    tell apart. Spreading t over many frequencies, as in Transformer position encodings,
    gives the network features that vary at every scale.
    """
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    angles = t[:, None].float() * freqs[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class ResBlock(nn.Module):
    """Two convolutions with a residual connection; the time embedding is added in between."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float):
        super().__init__()
        self.norm1 = nn.GroupNorm(GROUPS, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(GROUPS, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: Tensor, time_emb: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(time_emb)[:, :, None, None]  # one bias per channel, set by t
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    """Single-head self-attention over spatial positions, with a residual connection.

    Convolutions only see a small neighbourhood; attention lets every position of the
    8x8 feature map look at every other one, which helps keep a stroke globally coherent.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.GroupNorm(GROUPS, channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, kernel_size=1)
        self.out = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, c, h * w).unbind(dim=1)
        # (B, C, HW) -> (B, HW, C): a sequence of HW tokens with C features each.
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))
        attended = F.scaled_dot_product_attention(q, k, v)
        return x + self.out(attended.transpose(1, 2).reshape(b, c, h, w))


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class UNet(nn.Module):
    """
    Args:
        channels: width at full resolution.
        channel_mults: width multiplier at each resolution; its length sets how many
            resolutions there are. (1, 2, 2) means 32x32, 16x16, 8x8.
        num_res_blocks: residual blocks per resolution on the way down (one more on
            the way up).
        attention: add self-attention at the lowest resolution and in the middle.
        dropout: dropout inside each residual block.
        in_channels: image channels (1 for MNIST).
    """

    def __init__(
        self,
        channels: int = 64,
        channel_mults: tuple[int, ...] = (1, 2, 2),
        num_res_blocks: int = 2,
        attention: bool = True,
        dropout: float = 0.1,
        in_channels: int = 1,
    ):
        super().__init__()
        self.channels = channels
        time_dim = 4 * channels
        self.time_mlp = nn.Sequential(
            nn.Linear(channels, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim)
        )
        self.stem = nn.Conv2d(in_channels, channels, kernel_size=3, padding=1)

        last_level = len(channel_mults) - 1

        # Downward path. `skip_channels` records the width of every feature map saved
        # for the upward path, in the order they are produced.
        self.down = nn.ModuleList()
        skip_channels = [channels]
        ch = channels
        for level, mult in enumerate(channel_mults):
            for _ in range(num_res_blocks):
                self.down.append(ResBlock(ch, channels * mult, time_dim, dropout))
                ch = channels * mult
                if attention and level == last_level:
                    self.down.append(SelfAttention(ch))
                skip_channels.append(ch)
            if level != last_level:
                self.down.append(Downsample(ch))
                skip_channels.append(ch)

        self.middle = nn.ModuleList(
            [ResBlock(ch, ch, time_dim, dropout)]
            + ([SelfAttention(ch)] if attention else [])
            + [ResBlock(ch, ch, time_dim, dropout)]
        )

        # Upward path: each residual block takes the current features concatenated with
        # the most recently saved skip, consuming the skips in reverse order.
        self.up = nn.ModuleList()
        for level, mult in reversed(list(enumerate(channel_mults))):
            for _ in range(num_res_blocks + 1):
                self.up.append(
                    ResBlock(ch + skip_channels.pop(), channels * mult, time_dim, dropout)
                )
                ch = channels * mult
                if attention and level == last_level:
                    self.up.append(SelfAttention(ch))
            if level != 0:
                self.up.append(Upsample(ch))

        self.out_norm = nn.GroupNorm(GROUPS, ch)
        self.out_conv = nn.Conv2d(ch, in_channels, kernel_size=3, padding=1)
        # Start by predicting zero, so the first training steps are not dominated by a
        # randomly initialised output layer.
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        """x: (B, C, 32, 32). t: (B,) with values in [0, 1]."""
        # Scale t so the sinusoidal frequencies span a useful range, as they do for the
        # integer timesteps 0..1000 of the original DDPM network.
        time_emb = self.time_mlp(sinusoidal_embedding(1000.0 * t, self.channels))

        h = self.stem(x)
        skips = [h]
        for layer in self.down:
            if isinstance(layer, ResBlock):
                h = layer(h, time_emb)
                skips.append(h)
            elif isinstance(layer, Downsample):
                h = layer(h)
                skips.append(h)
            else:  # attention refines the residual block's output in place
                h = layer(h)
                skips[-1] = h

        for layer in self.middle:
            h = layer(h, time_emb) if isinstance(layer, ResBlock) else layer(h)

        for layer in self.up:
            if isinstance(layer, ResBlock):
                h = layer(torch.cat([h, skips.pop()], dim=1), time_emb)
            else:
                h = layer(h)

        return self.out_conv(F.silu(self.out_norm(h)))
