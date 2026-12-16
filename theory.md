# Theory

Here you can find explicit details on the analytical calculation of the optical nanofiber Green's function $\mathbf{G}(\vec{r}, \vec{r}', \omega)$.

An **optical nanofiber** is an optical fiber that has been stretched so that the radius of the fiber is in the same order of magnitude as the optical wavelengths $(\approx 10 - 100 \mu m)$. The stretching makes the cladding of the fiber become the core. Therefore, we place ourselves in a media where the index of refraction has the following step-index profile: 

_**Insert picture and index definition**_

## Nanofiber's scattering tensor: case 1 

_**Insert picture of case 1**_

For $r > a$  and  $r' > a$, with $a$ the nanofiber's radius:

```math
G(\vec{r}, \vec{r}', \omega) = \displaystyle \frac{i}{8\pi}\sum_{\nu = -\infty}^{\infty}\int_{-\infty}^{\infty} \displaystyle \frac{d\beta}{\eta_2^2} \left\{ \left[R_{MM} \vec{M}_{\nu}^{(1)}(\beta, \vec{r}) + R_{MN} \vec{N}_{\nu}^{(1)}(\beta, \vec{r}) \right] \otimes \vec{\bar{M}}_{\nu}^{(1)}(\beta, \vec{r}') + \left[ R_{NN} \vec{N}_{\nu}^{(1)}(\beta, \vec{r}) + R_{NM} \vec{M}_{\nu}^{(1)}(\beta, \vec{r}) \right] \otimes \vec{\bar{N}}_{\nu}^{(1)}(\beta, \vec{r}')\right\}
```

$\color{red}{\eta_2 = i\sqrt{\beta^2 - k_2^2}}$ and $k_2 = \omega/c$, we take this choice because we want $Im(\eta_2)>0$, in order to have decaying fields outside the fiber for $` k_2 < \beta < k_1 `$.

$\color{red}{\eta_1 = \sqrt{k_1^2 - \beta^2}}$ and $k_1 = n_f \omega/c$, we take this choice because we want $Re(\eta_1)>0$, in order to have radiative fields outside the fiber for $` \beta < k_2 `$.

$\beta$ : projection of $\vec{k}$ over the nanofiber's axis.

$|\beta| = \displaystyle \frac{\omega}{c} cos(\theta_0)$

## Nanofiber's scattering tensor: case 2

_**Insert picture of case 2**_

For $r < a$  and  $r' > a$, with $a$ the nanofiber's radius:

```math
G(\vec{r}, \vec{r}', \omega) = \displaystyle \frac{i}{8\pi}\sum_{\nu = -\infty}^{\infty}\int_{-\infty}^{\infty} \displaystyle \frac{d\beta}{\eta_2^2} \left\{ \left[T_{MM} \vec{M}_{\nu}(^{(1)}\beta, \vec{r}) + T_{MN} \vec{N}_{\nu}^{(1)}(\beta, \vec{r}) \right] \otimes \bar{\vec{M}}_{\nu}^{(1)}(\beta, \vec{r}') + \left[ T_{NN} \vec{N}_{\nu}^{(1)}(\beta, \vec{r}) + T_{MN} \vec{M}_{\nu}^{(1)}(\beta, \vec{r}) \right] \otimes \bar{\vec{N}}_{\nu}^{(1)}(\beta, \vec{r}')\right\}
```
