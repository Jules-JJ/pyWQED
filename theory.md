# Theory

Here you can find explicit details on the analytical calculation of the optical nanofiber Green's function $\overline{\textbf{G}}(\textbf{r}, \textbf{r}', \omega)$.

An **optical nanofiber** is an optical fiber that has been stretched so that the radius of the fiber is in the same order of magnitude as the optical wavelengths $(\approx 10 - 100 \mu m)$. The stretching makes the cladding of the fiber become the core. Therefore, we place ourselves in a media where the index of refraction has the following step-index profile: 

![step index profile](./Images/step_index.png)

Here we set $n_{1}=n_{\text{f}} \approx 1.45$.
## Nanofiber's scattering tensor: case 1 

![case 1](/Images/source_obs_outside.png)

For $r > a$  and  $r' > a$, with $a$ the nanofiber's radius:

```math
\begin{aligned}
\overline{\textbf{G}}(\textbf{r}, \textbf{r}', \omega) = \overline{\textbf{G}}_{\text{sc}}(\textbf{r}, \textbf{r}', \omega) = & \frac{\text{i}}{8\pi} \sum_{\nu = -\infty}^{\infty} \int_{-\infty}^{\infty} \frac{d\beta}{\eta_2^2} \\
	& \left\{ \left[R_{MM} \textbf{M}_{\nu}^{(1)}(\beta, \eta_{2}, \textbf{r}) + R_{MN} \textbf{N}_{\nu}^{(1)}(\beta, \eta_{2}, \textbf{r}) \right] \otimes \textbf{M}_{\nu}^{*(1)}(\beta, \eta_{2}, \textbf{r}') \right. \\ 
	& \left. + \left[ R_{NN} \textbf{N}_{\nu}^{(1)}(\beta, \eta_{2}, \textbf{r}) + R_{NM} \textbf{M}_{\nu}^{(1)}(\beta, \eta_{2}, \textbf{r}) \right] \otimes \textbf{N}_{\nu}^{*(1)}(\beta, \eta_{2}, \textbf{r}')\right\}
\end{aligned}
```

$\eta_2 = i\sqrt{\beta^2 - k_2^2}$ and $k_2 = \omega/c$, we take this choice because we want $Im(\eta_2)>0$, in order to have decaying fields outside the fiber for $` k_2 < \beta < k_1 `$.

$\eta_1 = \sqrt{k_1^2 - \beta^2}$ and $k_1 = n_f \omega/c$, we take this choice because we want $Re(\eta_1)>0$, in order to have radiative fields outside the fiber for $` \beta < k_2 `$.

$\beta$ : projection of $\textbf{k}$ over the nanofiber's axis.


## Nanofiber's scattering tensor: case 2

![case 2](/Images/source_outside_obs_inside.png)

For $r < a$  and  $r' > a$, with $a$ the nanofiber's radius:

```math
\begin{aligned}
\overline{\textbf{G}}(\textbf{r}, \textbf{r}', \omega) = \overline{\textbf{G}}_{\text{t}}(\textbf{r}, \textbf{r}', \omega) =  & \frac{\text{i}}{8\pi} \sum_{\nu = -\infty}^{\infty} \int_{-\infty}^{\infty} \frac{d\beta}{\eta_2^2}\\
		& \left\{ \left[T_{MM} \textbf{M}_{\nu}(\beta, \eta_{1}, \textbf{r}) + T_{MN} \textbf{N}_{\nu}(\beta, \eta_{1}, \textbf{r}) \right] \otimes \textbf{M}_{\nu}^{*(1)}(\beta, \eta_{2}, \textbf{r}') \right. \\ 
		& \left. + \left[ T_{NN} \textbf{N}_{\nu}(\beta, \eta_{1}, \textbf{r}) + T_{NM} \textbf{M}_{\nu}(\beta, \eta_{1}, \textbf{r}) \right] \otimes \textbf{N}_{\nu}^{*(1)}(\beta, \eta_{2}, \textbf{r}')\right\} 
\end{aligned}
```
