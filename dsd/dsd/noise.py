"""Log-linear noise schedule of MDLM (upstream ``noise_schedule.LogLinearNoise``).

Total noise  sigma(t) = -log(1 - (1 - eps) t),  t in [0, 1]
so the probability that a token is masked at time t is

    move_chance(t) = 1 - exp(-sigma(t)) = (1 - eps) t        (alpha_t = 1 - move_chance)

and the rate is  sigma'(t) = (1 - eps) / (1 - (1 - eps) t).
The continuous-time NELBO weight  sigma'(t) / expm1(sigma(t))  equals 1 / t
for every eps.
"""

from __future__ import annotations

import torch


class LogLinearNoise:
    def __init__(self, eps: float = 1e-3):
        self.eps = eps

    def total_noise(self, t: torch.Tensor) -> torch.Tensor:
        return -torch.log1p(-(1 - self.eps) * t)

    def rate_noise(self, t: torch.Tensor) -> torch.Tensor:
        return (1 - self.eps) / (1 - (1 - self.eps) * t)

    def move_chance(self, t: torch.Tensor) -> torch.Tensor:
        """Masking probability at time t, 1 - exp(-sigma(t))."""
        return -torch.expm1(-self.total_noise(t))

    def __call__(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.total_noise(t), self.rate_noise(t)
