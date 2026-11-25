"""Convolutional encoder/decoder pair for the VAE."""

from torch import Tensor, nn


class ConvVAENet(nn.Module):
    """Encoder x -> (mean, log-variance) of q(z|x), and decoder z -> pixel logits.

    The encoder halves the image three times (32 -> 16 -> 8 -> 4) while widening the
    channels; the decoder mirrors it with transposed convolutions.

    Args:
        latent_dim: size of the latent vector z.
        width: channels after the first convolution; doubled at each downsampling.
    """

    def __init__(self, latent_dim: int = 32, width: int = 32):
        super().__init__()
        self.latent_dim = latent_dim
        w = width
        self.top_shape = (4 * w, 4, 4)
        top_features = 4 * w * 4 * 4

        self.encoder = nn.Sequential(
            nn.Conv2d(1, w, kernel_size=4, stride=2, padding=1),  # 32 -> 16
            nn.SiLU(),
            nn.Conv2d(w, 2 * w, kernel_size=4, stride=2, padding=1),  # 16 -> 8
            nn.SiLU(),
            nn.Conv2d(2 * w, 4 * w, kernel_size=4, stride=2, padding=1),  # 8 -> 4
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(top_features, 2 * latent_dim),
        )
        self.decoder_in = nn.Linear(latent_dim, top_features)
        self.decoder = nn.Sequential(
            nn.SiLU(),
            nn.ConvTranspose2d(4 * w, 2 * w, kernel_size=4, stride=2, padding=1),  # 4 -> 8
            nn.SiLU(),
            nn.ConvTranspose2d(2 * w, w, kernel_size=4, stride=2, padding=1),  # 8 -> 16
            nn.SiLU(),
            nn.ConvTranspose2d(w, 1, kernel_size=4, stride=2, padding=1),  # 16 -> 32
        )

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        mean, logvar = self.encoder(x).chunk(2, dim=1)
        return mean, logvar

    def decode(self, z: Tensor) -> Tensor:
        h = self.decoder_in(z).view(-1, *self.top_shape)
        return self.decoder(h)

    def forward(self, x: Tensor) -> Tensor:
        """Deterministic reconstruction logits, decoding the mean of q(z|x)."""
        mean, _ = self.encode(x)
        return self.decode(mean)
