# Denoising diffusion (DDPM and DDIM)

Code: [`src/genmnist/models/ddpm.py`](../src/genmnist/models/ddpm.py) ·
network: [`src/genmnist/nn/unet.py`](../src/genmnist/nn/unet.py) ·
config: [`configs/ddpm.yaml`](../configs/ddpm.yaml)

## The idea

Turning noise into an image in one step is hard. Turning a *slightly noisy* image into a
slightly less noisy one is easy. Diffusion breaks generation into many of these easy
steps.

Two processes are involved:

- A **forward process** that gradually destroys an image by adding Gaussian noise, until
  nothing but noise is left. It is fixed and has no learnable parameters.
- A **reverse process** that undoes it one step at a time. This is what the network
  learns, and running it from pure noise generates a new image.

## The forward process

Starting from a real image $x_0$, each step shrinks the image slightly and adds a little
noise. The amount is set by a schedule $\beta_1, \dots, \beta_T$ of small numbers:

$$q(x_t \mid x_{t-1}) = \mathcal{N}\big(\sqrt{1 - \beta_t}\; x_{t-1},\ \beta_t I\big)$$

Because every step is Gaussian, $t$ steps compose into a single Gaussian. With
$\alpha_t = 1 - \beta_t$ and $\bar\alpha_t = \prod_{s \le t} \alpha_s$:

$$x_t = \sqrt{\bar\alpha_t}\; x_0 + \sqrt{1 - \bar\alpha_t}\; \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I)$$

So $\bar\alpha_t$ is the fraction of the image's variance that survives at step $t$. It
starts near 1 (almost clean) and ends near 0 (almost pure noise). This closed form is
what makes training cheap: any noise level can be reached in one line, without
simulating the steps before it.

## The training objective

The reverse step $q(x_{t-1} \mid x_t)$ is unknown, because it depends on the whole data
distribution. But if we also knew the clean image, it would be a simple Gaussian:

$$q(x_{t-1} \mid x_t, x_0) = \mathcal{N}\big(\tilde\mu_t(x_t, x_0),\ \tilde\beta_t I\big)$$

with

$$\tilde\mu_t = \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1 - \bar\alpha_t}\, x_0 + \frac{\sqrt{\alpha_t}\,(1 - \bar\alpha_{t-1})}{1 - \bar\alpha_t}\, x_t, \qquad \tilde\beta_t = \frac{1 - \bar\alpha_{t-1}}{1 - \bar\alpha_t}\,\beta_t .$$

The model's reverse step $p_\theta(x_{t-1} \mid x_t)$ is a Gaussian too, and training
makes it match that target. As with the VAE, the starting point is a lower bound on
$\log p_\theta(x_0)$; here the "latents" are the noisy images $x_1, \dots, x_T$ and the
"encoder" is the fixed forward process. The bound splits into one term per step, each a
KL divergence between two Gaussians, which reduces to a squared distance between their
means.

Since $x_0$ and $\varepsilon$ determine each other given $x_t$, predicting the mean is
equivalent to predicting the noise. Writing the network as $\varepsilon_\theta(x_t, t)$,
each term becomes

$$w_t \,\big\| \varepsilon - \varepsilon_\theta(x_t, t) \big\|^2$$

for a weight $w_t$ that depends on the schedule. The DDPM paper found that simply
dropping the weights gives better samples, which leaves the loss used here:

$$\mathcal{L}_\text{simple} = \mathbb{E}_{x_0,\ t,\ \varepsilon}\Big[ \big\| \varepsilon - \varepsilon_\theta\big(\sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \varepsilon,\ t\big) \big\|^2 \Big]$$

In words: pick a training image, pick a random noise level, add that much noise, and ask
the network what noise was added.

Dropping the weights means the model is no longer trained on a likelihood bound, which
is why diffusion has no likelihood column in the results table.

## Sampling

Every sampler here follows the same pattern. Start from pure noise $x_T$, then repeat:

1. **Estimate the clean image.** Ask the network for the noise in $x_t$ and solve the
   forward formula for $x_0$:

   $$\hat x_0 = \frac{x_t - \sqrt{1 - \bar\alpha_t}\; \varepsilon_\theta(x_t, t)}{\sqrt{\bar\alpha_t}}$$

   The estimate is clipped to $[-1, 1]$, the range real images occupy. Early on it is a
   blurry guess; it sharpens as the noise level falls.

2. **Step to a lower noise level**, using $\hat x_0$. The two samplers differ only here.

### Ancestral sampling (DDPM)

Sample $x_{t-1}$ from the Gaussian $q(x_{t-1} \mid x_t, x_0 = \hat x_0)$ given above:
its mean is a weighted average of $\hat x_0$ and $x_t$, and fresh noise is added at
every step. It visits all $T$ levels, so one sample costs $T = 1000$ network calls.

### DDIM

DDIM observes that the trained network can be used with a different reverse process, one
that reuses the noise found in $x_t$ instead of replacing it:

$$x_{s} = \sqrt{\bar\alpha_{s}}\; \hat x_0 + \sqrt{1 - \bar\alpha_{s} - \sigma^2}\; \hat\varepsilon + \sigma z, \qquad z \sim \mathcal{N}(0, I)$$

where $s$ is the target noise level, $\hat\varepsilon$ is the noise implied by
$\hat x_0$, and

$$\sigma = \eta \sqrt{\frac{1 - \bar\alpha_s}{1 - \bar\alpha_t}} \sqrt{1 - \frac{\bar\alpha_t}{\bar\alpha_s}} .$$

Two things follow:

- **Steps can be skipped.** Nothing requires $s = t - 1$, so the sampler can visit 50
  levels instead of 1000 and still land on a clean image.
- **$\eta$ controls randomness.** With $\eta = 0$ no noise is added: the starting noise
  fully determines the image, so the sampler is a deterministic map from noise to
  images. With $\eta = 1$ and $s = t - 1$ the step is exactly the ancestral one.

The same checkpoint serves both samplers. Training fixes what the network knows about
noise; the sampler is a separate choice made afterwards.

## The noise schedule

- **Linear** (default): $\beta_t$ rises linearly from $10^{-4}$ to $0.02$, as in the
  DDPM paper.
- **Cosine**: $\bar\alpha_t$ follows a squared cosine, which destroys the image more
  gradually. The linear schedule reaches near-pure noise well before the last step, so
  many of its steps are spent on levels where there is little left to learn.

## EMA weights

The config keeps an exponential moving average (EMA) of the network weights and uses it
for validation, checkpoints and sampling. Sampling calls the network many times and
feeds each output into the next call, so small step-to-step fluctuations in the trained
weights accumulate into visible artefacts; averaging the weights over roughly the last
thousand steps removes most of that fluctuation.

During training two sample grids are logged from the same starting noise,
`samples_raw` and `samples_ema`, so the effect can be seen directly.

## Where each piece is in the code

| Math | Code |
| --- | --- |
| $\beta_t$ schedules | `linear_beta_schedule`, `cosine_beta_schedule` |
| $\bar\alpha_t$ | `DDPM.__init__`, the `alphas_bar` buffer |
| $x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \varepsilon$ | `DDPM.loss`, the line building `x_t` |
| $\mathcal{L}_\text{simple}$ | `DDPM.loss`, the `mse_loss` |
| $\hat x_0$ from the noise estimate | `DDPM._predict_x0` |
| $q(x_{t-1} \mid x_t, \hat x_0)$: $\tilde\mu_t$, $\tilde\beta_t$ | `ancestral_step` |
| the DDIM update and $\sigma$ | `ddim_step` |
| the loop over noise levels | `DDPM.sample` |

The tests in [`tests/test_ddpm.py`](../tests/test_ddpm.py) check the claims above that
are easy to get wrong: that DDIM with $\eta = 1$ equals the ancestral step, and that
both samplers return the original image exactly when given a perfect noise predictor.

## Why the input is in [-1, 1]

The forward process mixes the image with noise of mean 0 and variance 1. Rescaling
pixels from $[0, 1]$ to $[-1, 1]$ centres the image and gives it a comparable scale, so
the schedule's signal-to-noise ratio means what it was designed to mean. The conversion
happens at the top of `DDPM.loss` and is undone at the end of `DDPM.sample`.

## A note on time

The network takes a continuous time in $[0, 1]$ rather than an integer step, so that
flow matching can share it. DDPM passes $(t + 1)/T$: values near 0 mean almost clean,
and 1 means pure noise.

## Things to try

Each is an edit to `configs/ddpm.yaml`. The first three need no retraining: edit, then
run `predict` again on the same checkpoint.

- **`sample_steps: 10`, then `20`, `100`**: how few DDIM steps still give clean digits?
- **`sampler: ancestral`**: 1000 network calls per sample. Compare quality and time with
  DDIM at 50.
- **`ddim_eta: 1.0`**: stochastic sampling with few steps, which tends to be noisier
  than the deterministic version at the same step count.
- **`schedule: cosine`** (retrain): compare the loss curve and samples with linear.
- **Remove the EMA callback** (retrain): `predict` then uses the raw weights.

## What to expect

Not yet filled in: the default config has passed its tests and a reduced end-to-end run
on CPU, but has not been trained at full size.

## References

- Ho, Jain & Abbeel, *Denoising Diffusion Probabilistic Models*, 2020.
  [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
- Song, Meng & Ermon, *Denoising Diffusion Implicit Models*, 2020.
  [arXiv:2010.02502](https://arxiv.org/abs/2010.02502)
- Nichol & Dhariwal, *Improved Denoising Diffusion Probabilistic Models*, 2021
  (the cosine schedule). [arXiv:2102.09672](https://arxiv.org/abs/2102.09672)
