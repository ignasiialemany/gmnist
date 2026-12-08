# Variational autoencoder

Code: [`src/genmnist/models/vae.py`](../src/genmnist/models/vae.py) ·
network: [`src/genmnist/nn/vae_net.py`](../src/genmnist/nn/vae_net.py) ·
config: [`configs/vae.yaml`](../configs/vae.yaml)

## The idea

Assume every image is produced in two steps: first a short vector of hidden causes $z$
is drawn from a simple distribution, then the image $x$ is drawn from a distribution
that depends on $z$.

$$z \sim p(z) = \mathcal{N}(0, I), \qquad x \sim p_\theta(x \mid z)$$

Here $z$ has 32 numbers and the **decoder** network, with weights $\theta$, turns $z$
into one Bernoulli probability per pixel: "how likely is this pixel to be on". If we
can train the decoder, generating is trivial: draw $z$ from the prior and decode it.

## The training objective

We would like to maximise the likelihood of the training images,

$$\log p_\theta(x) = \log \int p_\theta(x \mid z)\, p(z)\, dz ,$$

but the integral runs over every possible $z$ and cannot be computed. Almost all $z$
contribute nothing to a given image, so sampling $z$ from the prior to estimate it is
hopeless.

The fix is a second network, the **encoder** $q_\phi(z \mid x)$, which looks at an image
and proposes the region of latent space that could have produced it. It outputs the mean
and variance of a Gaussian:

$$q_\phi(z \mid x) = \mathcal{N}\big(\mu_\phi(x),\ \mathrm{diag}\,\sigma^2_\phi(x)\big)$$

Multiplying and dividing by $q_\phi$ inside the integral and applying Jensen's
inequality gives a lower bound on the log-likelihood, the **evidence lower bound**
(ELBO):

$$\log p_\theta(x) \;\ge\; \underbrace{\mathbb{E}_{q_\phi(z \mid x)}\big[\log p_\theta(x \mid z)\big]}_{\text{reconstruction}} \;-\; \underbrace{\mathrm{KL}\big(q_\phi(z \mid x)\,\|\,p(z)\big)}_{\text{regularisation}}$$

The two terms pull in opposite directions:

- **Reconstruction** rewards the encoder for giving each image its own precise code, so
  the decoder can reproduce it.
- **Regularisation** pulls every image's code distribution back towards the prior
  $\mathcal{N}(0, I)$. This is what makes generation work: at sampling time $z$ comes
  from the prior, so the decoder must have seen codes from all over that region.

The gap between the two sides of the bound is exactly
$\mathrm{KL}\big(q_\phi(z \mid x)\,\|\,p_\theta(z \mid x)\big)$: the bound is tight when
the encoder matches the true posterior.

The training loss is the negative ELBO, with a weight $\beta$ on the KL term
($\beta = 1$ is the standard VAE):

$$\mathcal{L}(x) = -\,\mathbb{E}_{q_\phi(z \mid x)}\big[\log p_\theta(x \mid z)\big] + \beta\,\mathrm{KL}\big(q_\phi(z \mid x)\,\|\,p(z)\big)$$

Three details make it computable:

1. **One sample estimates the expectation.** A single $z$ drawn from $q_\phi(z \mid x)$
   per image is enough, because the average over a minibatch smooths the noise.
2. **The reparameterisation trick.** Sampling is not differentiable, so $z$ is written
   as a deterministic function of the encoder outputs and independent noise,
   $z = \mu + \sigma \odot \varepsilon$ with $\varepsilon \sim \mathcal{N}(0, I)$.
   Gradients then flow through $\mu$ and $\sigma$ into the encoder.
3. **The KL term has a closed form** for two Gaussians, summed over latent dimensions:
   $\tfrac{1}{2} \sum_j \big(\mu_j^2 + \sigma_j^2 - 1 - \log \sigma_j^2\big)$.

With a Bernoulli decoder, $-\log p_\theta(x \mid z)$ is the binary cross-entropy between
the decoder's pixel probabilities and the image, summed over pixels.

## Sampling

1. Draw $z \sim \mathcal{N}(0, I)$.
2. Run the decoder once and take the sigmoid of its output.

The result is the Bernoulli *mean* for each pixel, not a sample from it. Sampling each
pixel independently would add salt-and-pepper noise on top of the image.

One network call per image makes this the cheapest sampler in the repo.

## Where each piece is in the code

| Math | Code |
| --- | --- |
| $\mu_\phi(x),\ \log \sigma^2_\phi(x)$ | `ConvVAENet.encode` |
| $z = \mu + \sigma \odot \varepsilon$ | `VAE.loss`, the line building `z` |
| $-\log p_\theta(x \mid z)$ | `VAE.loss`, `recon` |
| $\mathrm{KL}(q_\phi \,\|\, p)$ | `VAE.loss`, `kl` |
| negative ELBO with $\beta$ | `VAE.loss`, `loss` |
| $z \sim p(z)$, then decode | `VAE.sample` |

Training logs `recon`, `kl` and `elbo` separately, in nats per image, so the trade-off
between the two terms is visible in TensorBoard.

## Why the input is in [0, 1]

The Bernoulli decoder outputs a probability per pixel, and binary cross-entropy needs
targets in $[0, 1]$, so the VAE uses the images exactly as the datamodule provides them.

Strictly, a Bernoulli is a distribution over $\{0, 1\}$, and MNIST pixels are grey
levels in between. Treating a grey level as a "soft" target is a common shortcut that
works well because MNIST is nearly binary, but it means this ELBO is not a proper
log-likelihood of 8-bit images. That is why the results table reports it in its own
column instead of next to the flow's bits per dimension.

## Things to try

Each is an edit to `configs/vae.yaml`.

- **`beta: 4.0`**: the KL term falls and the reconstruction term rises; samples get
  smoother and more generic.
- **`beta: 0.1`**: reconstructions sharpen, but samples from the prior get worse,
  because the codes the decoder was trained on no longer cover the prior.
- **`latent_dim: 2`**: too small for good reconstructions, but shows how much the
  bottleneck matters.

All three are run and measured, over a grid of β and latent size, in
[Latent space across β and latent size](#latent-space-across-β-and-latent-size).

## What to expect

VAE samples are recognisable but soft. The decoder is trained to give the most probable
image for a *region* of latent space, and where several plausible digits share a region
it outputs their average.

![VAE samples](images/vae.png)

With the default config (30 epochs, about 14 minutes on an 8-core CPU), the validation
ELBO reaches about −96 nats per image: 72 from reconstruction and 25 from the KL term.

## The autoencoder baseline

Code: [`src/genmnist/models/autoencoder.py`](../src/genmnist/models/autoencoder.py) ·
config: [`configs/autoencoder.yaml`](../configs/autoencoder.yaml)

Remove everything variational from the VAE and a plain autoencoder is left. The encoder
outputs one code per image, with no variance and no noise added, and the loss is the
reconstruction term alone:

$$z = \mu_\phi(x), \qquad \mathcal{L}(x) = -\log p_\theta(x \mid z)$$

It uses the same network as the VAE, taking the encoder's mean output as the code and
ignoring the log-variance output, so the two models differ only in their loss.

With nothing pulling the codes anywhere, each image gets a precise code of its own, and
reconstruction is better than the VAE's: about 54 nats per image in validation, against
72 for the VAE's reconstruction term. Training the VAE with `beta: 0.0` ends in the same
place, also 54: with no KL term the encoder shrinks its noise until it is an autoencoder
in all but name.

What is lost is generation. Training never says which $z$ are valid, so there is no
prior to draw from. The codes of the training images have per-dimension means between
−3.6 and 2.4 and standard deviations between 1.5 and 3.1, nowhere near
$\mathcal{N}(0, I)$. To sample at all, `Autoencoder` measures the mean $m$ and variance
$s^2$ of each latent dimension over the codes of the training images, and draws from the
Gaussian they define:

$$z \sim \mathcal{N}\big(m,\ \mathrm{diag}\,s^2\big)$$

The measurement is one pass of the training images through the encoder, with no
gradients, and its result is saved in the checkpoint, so sampling needs no training
data. It runs after the last batch of every epoch, not only the final one, so that
every checkpoint carries the statistics of its own encoder.

| Autoencoder, $z$ from the Gaussian fitted to its codes | VAE, $z \sim \mathcal{N}(0, I)$ |
| --- | --- |
| ![Autoencoder samples](images/autoencoder.png) | ![VAE samples](images/vae.png) |

The autoencoder's samples are sharp strokes that mostly do not form digits. Matching the
centre and spread of the codes is not enough: the real codes fill only part of that
Gaussian, and the decoder was never trained on the rest. The KL term is what closes
those gaps, by making the decoder cover the whole prior during training. Its price is
the softer reconstructions above.

### One Gaussian per digit

The real codes are grouped by digit. A single Gaussian has to stretch over all ten
groups, so most of what it draws lands between them.
`Autoencoder` therefore also measures a mean $m_d$ and variance $s_d^2$ for the codes of
each digit $d$ separately, and can draw from the Gaussian of a chosen digit:

$$z \sim \mathcal{N}\big(m_d,\ \mathrm{diag}\,s_d^2\big)$$

![Autoencoder samples, one row per digit](images/autoencoder_per_digit.png)

Each row was asked for one digit, 0 at the top to 9 at the bottom. Most samples are now
the digit they were asked for: the 0s, 1s and 6s are clean, the 4s, 5s and 9s are rough.

Three things to know about it:

- **It uses the labels**, the only place in the repo that does. They never reach the
  loss: they only decide which digit's statistics a code is counted in, so the network
  is trained exactly as before and one checkpoint serves both ways of sampling.
- **It is conditional generation**, which the VAE here does not do. The comparison is no
  longer like for like: ten Gaussians and the labels, against one fixed prior and no
  labels.
- **No single latent dimension separates the digits.** Averaged over the dimensions, a
  digit's codes are centred only 0.34 to 0.56 standard deviations from the centre of
  all codes, and are 0.61 to 0.94 times as spread out. The groups only come apart across
  all 32 dimensions together. The rough rows are the same effect within a digit: its
  dimensions are drawn independently, though in the real codes they move together.

To generate random digits this way, set `per_digit: true` in
`configs/autoencoder.yaml` and re-run `predict` on the same checkpoint. To choose the
digits, call `sample` with labels, which is how the figure above was made:

```python
import torch
from genmnist.models import Autoencoder
from genmnist.nn import ConvVAENet

model = Autoencoder.load_from_checkpoint(
    "runs/autoencoder/version_0/checkpoints/last.ckpt", net=ConvVAENet()
)
digits = torch.arange(10).repeat_interleave(8)  # eight 0s, eight 1s, ..., eight 9s
images = model.sample(80, labels=digits)
```

### Where each piece is in the code

| Math | Code |
| --- | --- |
| $z = \mu_\phi(x)$ | `Autoencoder.loss`, the line building `z` |
| $-\log p_\theta(x \mid z)$ | `Autoencoder.loss`, `recon` |
| $m,\ s^2$ and $m_d,\ s_d^2$ | `Autoencoder.measure_codes`, run after the last batch of every epoch |
| $z \sim \mathcal{N}(m,\ \mathrm{diag}\,s^2)$, then decode | `Autoencoder.sample` |
| $z \sim \mathcal{N}(m_d,\ \mathrm{diag}\,s_d^2)$, then decode | `Autoencoder.sample`, given `labels` or with `per_digit: true` |

## Latent space across β and latent size

Notebook: [`notebooks/vae_latent_space.ipynb`](../notebooks/vae_latent_space.ipynb) ·
sweep: [`scripts/vae_latent_sweep.py`](../scripts/vae_latent_sweep.py)

What does β do to the codes? The sweep trains the autoencoder and a VAE for each β in
0.1, 0.5, 1, 4, 6 and 10, at latent sizes 2, 8, 32 and 128: 28 models with the same
network and the same 30 epochs. The figures show the codes of test images, meaning the
encoder's mean $\mu_\phi(x)$, coloured by digit. No model saw a label; the labels only
choose the colours.

### The digits group on their own

t-SNE lays codes out in two dimensions so that codes that were neighbours stay
neighbours. For the autoencoder at latent size 32:

![t-SNE of the autoencoder's codes, coloured by digit](images/vae_tsne_autoencoder.png)

Ten groups come out of a loss that only asks for the image back. Images of the same
digit look alike, so reconstructing them well puts their codes close together. The
groups that touch are the digits that look alike: 4 and 9, and 3, 5 and 8.

### β costs sharpness long before it costs the groups

The same picture for every model, with the latent size going down and β going across:

![t-SNE of the codes of every model of the grid](images/vae_tsne_grid.png)

The numbers of the latent size 32 row, on the test set:

| | autoencoder | β = 0.1 | β = 0.5 | β = 1 | β = 4 | β = 6 | β = 10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Reconstruction loss | 53.7 | 55.8 | 63.5 | 70.7 | 99.6 | 115.3 | 142.3 |
| KL | none | 68.0 | 35.0 | 24.5 | 10.2 | 7.1 | 3.9 |
| Dimensions in use, of 32 | 32 | 32 | 32 | 26 | 12 | 10 | 7 |
| 5-NN digit accuracy | 97.9% | 97.6% | 97.1% | 97.3% | 95.5% | 94.6% | 90.1% |
| Code std | 2.20 | 1.02 | 0.85 | 0.72 | 0.50 | 0.43 | 0.35 |
| Noise std | none | 0.19 | 0.55 | 0.68 | 0.86 | 0.90 | 0.94 |

- **Reconstruction loss** and **KL** are in nats per image.
- A **dimension is in use** when its code varies across images, with a variance above
  0.01.
- **5-NN digit accuracy** is the share of images whose digit is the most common one
  among the 5 images with the nearest codes. It is measured in the full latent space,
  so it checks the picture without depending on t-SNE.
- **Code std** is how far apart the codes of different images are, and **noise std** is
  the $\sigma_\phi(x)$ the encoder adds around one image's code. Both are averaged over
  the latent dimensions as a root mean square.

Three things to read off:

- **The groups survive a lot of β.** Through β = 6 the 5-NN accuracy stays at 94.6% or
  above, while the reconstruction loss has already doubled, from 54 to 115. Only at
  β = 10 do the look-alike digits start to merge.
- **β switches dimensions off.** At β = 1 the model uses 26 of its 32 dimensions, and
  also 26 when it is given 128. At β = 10 it uses 7.
- **The codes shrink, the noise grows, and together they stay at 1.** Combined as
  $\sqrt{\text{code std}^2 + \text{noise std}^2}$, the two give between 0.99 and 1.04
  in every VAE column. The KL term holds that total at the prior's std, and β decides
  how much of it is the image's own code and how much is noise.

### β moves the codes onto the prior

A t-SNE picture has no scale. At latent size 2 the autoencoder's codes are almost eight
times wider than those of the β = 10 VAE, and their two panels above are the same width.
So the prior cannot be drawn on that figure. The next one is the same grid in the codes'
own units, looking along the two directions in which each model's codes spread most.
The dashed circle holds 95% of the draws from the prior $\mathcal{N}(0, I)$. Its radius
is 2.45, not 2: along a single axis 95% of a normal is inside ±2, but a circle has to
hold both axes at once.

![The codes of every model to scale, with the prior's 95% circle](images/vae_prior_circle_grid.png)

- **The autoencoder's codes are not where the prior is.** Between 7% and 21% of them are
  inside the circle, which is why it cannot sample from $\mathcal{N}(0, I)$.
- **β moves the codes inside.** At latent size 32 the share goes from 69% at β = 0.1 to
  98% at β = 10.
- **With the noise added, the share settles at the prior's 95%.** That is the $z$ the
  decoder is trained on, and from β = 4 up between 92% and 95% of it is inside the
  circle, in every row. This match is what lets `sample` draw $z$ from the prior.
- **The price of a scale is the groups.** A flat view shows two directions out of 32, so
  digits that t-SNE pulls apart lie on top of each other here, and the dimensions that
  β switched off are not in the picture at all.

## Reference

Kingma & Welling, *Auto-Encoding Variational Bayes*, 2013.
[arXiv:1312.6114](https://arxiv.org/abs/1312.6114)
