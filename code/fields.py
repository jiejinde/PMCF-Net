"""Power flux, interpolation and local Fourier features."""
import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator

OFFSETS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
MODES = [(i, j) for i in (0, 1, 6) for j in (0, 1, 6)]


def flux(d):
    return .5 * np.real(d['E'][..., 0] * d['H'][..., 1].conj() - d['E'][..., 1] * d['H'][..., 0].conj())


def grid_sample(d, values, x, y):
    xx, yy = np.meshgrid(x, y, indexing='ij')
    return RegularGridInterpolator((d['x'], d['y']), values, bounds_error=True)(np.stack([xx, yy], -1))


def features(eps):
    rho = eps[:, 0]
    x = torch.linspace(-.5, .5, 64, device=rho.device)
    xx, yy = torch.meshgrid(x, x, indexing='ij')
    fill = rho.mean((-2, -1))
    gray = (4 * rho * (1 - rho)).mean((-2, -1))
    return torch.stack([
        torch.ones_like(fill),
        torch.tanh((fill - .2) / .15),
        torch.tanh(gray / .2),
        torch.tanh((rho * xx**2).mean((-2, -1)) / .03),
        torch.tanh((rho * yy**2).mean((-2, -1)) / .03),
        torch.tanh((rho * xx * yy).mean((-2, -1)) / .02)
    ], -1)


def field_features(t):
    modes = torch.fft.fft2(t, norm='ortho')
    low = torch.stack([modes[..., i, j] for i, j in MODES], -1)
    return torch.cat([torch.ones_like(low[..., :1])] +
                     [torch.roll(low, (i, j), (1, 2)) for i, j in OFFSETS], -1)
