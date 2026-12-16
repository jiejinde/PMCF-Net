"""Reciprocal sources, modal decomposition and pillar boundary derivatives."""
import numpy as np
import torch
from pathlib import Path
from pmcf.structure_renderer import BatchedYuanZhuStructureRenderer
from common import (
    PERIOD, CELL_SIDE, WAVES, CENTERS, OBJECTIVE_VERSION, read_fields, objective, read_json,
    save_json,
)
import csv
from scipy.interpolate import RegularGridInterpolator


def incoming_modes(e, h, n, wl):
    # e/h shape [x,y,3], wavelengths and coordinates in SI units.
    size = e.shape[0]
    k0 = 2 * np.pi / wl
    k = 2 * np.pi * np.fft.fftfreq(size, d=PERIOD * 1e-6 / size)
    kx, ky = np.meshgrid(k, k, indexing='ij')
    kz = np.sqrt(((n * k0)**2 - kx * kx - ky * ky).astype(complex))
    valid = (kz.real > .1 * n * k0) & (abs(kz.imag) < 1e-3)
    safe = np.where(valid, kz, 1.)
    E = np.fft.fft2(e[..., :2], axes=(0, 1))
    H = np.fft.fft2(h[..., :2], axes=(0, 1)) * 376.730313668
    m00 = -kx * ky / (k0 * safe)
    m01 = -(safe * safe + ky * ky) / (k0 * safe)
    m10 = (safe * safe + kx * kx) / (k0 * safe)
    m11 = kx * ky / (k0 * safe)
    result = np.stack([
        .5 * (E[..., 0] + (m00 * H[..., 0] + m01 * H[..., 1]) / (n * n)), .5 *
        (E[..., 1] + (m10 * H[..., 0] + m11 * H[..., 1]) / (n * n))
    ], -1)
    return result, valid, kz


def source_data(directory):
    """Form signed reciprocal source profiles for all design wavelengths."""
    directory = Path(directory).resolve()
    d = read_fields(directory / 'device_focal.npz', design=True)
    from power_budget import calculate
    matrix = torch.tensor(calculate(d)['full_pixel_efficiency'], requires_grad=True)
    loss, _ = objective(matrix)
    weights = -torch.autograd.grad(loss, matrix)[0].numpy()
    # Signed coefficients are essential: undesired bands must be suppressed.
    xx, yy = np.meshgrid(d['x'] * 1e6, d['y'] * 1e6, indexing='ij')
    mask = np.zeros((len(d['x']), len(d['y']), len(WAVES)))
    for q, (cx, cy) in enumerate(CENTERS):
        # Complete 4 um pixels tile the aperture. Half weights on shared
        # boundaries prevent counting a grid node twice.
        dx = abs(xx - cx)
        dy = abs(yy - cy)
        mx = np.where(np.isclose(dx, 2, atol=1e-9, rtol=0), .5, (dx < 2).astype(float))
        my = np.where(np.isclose(dy, 2, atol=1e-9, rtol=0), .5, (dy < 2).astype(float))
        mask += (mx * my)[..., None] * weights[:, q]
    E = (d['E'].conj() * mask[..., None])[:, :, None, :, :]
    H = (d['H'].conj() * mask[..., None])[:, :, None, :, :]
    with np.load(directory / 'volume_axes.npz') as v:
        axes = {k: v[k] for k in ['x', 'y', 'z', 'f']}
    configuration = dict(forward=str(directory),
                         loss=float(loss),
                         weights=weights.tolist(),
                         utility='negative full-pixel multispectral objective',
                         objective_version=OBJECTIVE_VERSION,
                         pixel_side_um=4,
                         source_profile_tolerance=.25)
    return d, E, H, axes, configuration


def boundary_derivative(directory, out, wave, epsilon):
    """One measured wavelength, using the unchanged boundary quadrature."""
    with np.load(directory / 'volume_axes.npz') as axes:
        coords = [axes[k].ravel() for k in ['x', 'y', 'z']]
    rows = list(csv.DictReader((directory / 'cylinders.csv').open()))
    theta = (np.arange(64) + .5) * 2 * np.pi / 64
    zv = np.linspace(max(0., coords[2].min()), min(1.2e-6, coords[2].max()), 49)
    offset = min(float(np.median(np.diff(coords[0]))), float(np.median(np.diff(coords[1])))) * .65
    raw = np.zeros((len(rows), 3), dtype=complex)
    normals = np.stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)], -1)[:, None, :]
    f_array = np.load(directory / f'volume_E_{int(wave)}.npy', mmap_mode='r')
    a_array = np.load(out / f'volume_E_{int(wave)}.npy', mmap_mode='r')
    if f_array.shape != a_array.shape:
        raise RuntimeError('Boundary field shape mismatch')
    interpF = RegularGridInterpolator(coords, f_array, bounds_error=True)
    interpA = RegularGridInterpolator(coords, a_array, bounds_error=True)
    for i, r in enumerate(rows):
        radius = float(r['diameter_nm']) * .5e-9
        cx = float(r['x_nm']) * 1e-9
        cy = float(r['y_nm']) * 1e-9
        fields = []
        for side in [-1, 1]:
            rr = max(radius + side * offset, radius * .45)
            xx = np.broadcast_to(cx + rr * np.cos(theta)[:, None], (64, len(zv)))
            yy = np.broadcast_to(cy + rr * np.sin(theta)[:, None], xx.shape)
            zz = np.broadcast_to(zv[None, :], xx.shape)
            pts = np.stack([xx, yy, zz], -1)
            f = interpF(pts)
            a = interpA(pts)
            fn = (f * normals).sum(-1)
            an = (a * normals).sum(-1)
            ep = epsilon if side < 0 else 1.
            fields.append((f - fn[..., None] * normals, a - an[..., None] * normals, ep * fn, ep * an))
        tf, ta, df, da = [(fields[0][j] + fields[1][j]) * .5 for j in range(4)]
        kernel = (epsilon - 1) * (tf * ta).sum(-1) + (1 - 1 / epsilon) * df * da
        edge = np.trapz(kernel, zv, axis=1) * radius * (2 * np.pi / 64)
        raw[i] = [(edge * np.cos(theta)).sum(), (edge * np.sin(theta)).sum(), .5 * edge.sum()]
    return raw, offset


def latent_gradient(directory, physical):
    """Shared geometry chain rule; physical has one summed xyz row per cylinder."""
    checkpoint = read_json(directory / 'config.json')['checkpoint']
    z = torch.load(checkpoint, map_location='cpu',
                   weights_only=True)['latents'].detach().requires_grad_(True)
    _, aux = BatchedYuanZhuStructureRenderer(nx=2, ny=2)(z, .001, False)
    rows = list(csv.DictReader((directory / 'cylinders.csv').open()))
    terms = []
    for i, r in enumerate(rows):
        cell = int(r['cell_x']) * CELL_SIDE + int(r['cell_y'])
        cylinder = int(r['cylinder'])
        name = 'params_double' if float(aux['gate2'][cell]) > .5 else 'params_single'
        terms.append((aux[name][cell, cylinder] * torch.tensor(physical[i], dtype=z.dtype)).sum())
    gradient = torch.autograd.grad(torch.stack(terms).sum(), z)[0]
    if not torch.isfinite(gradient).all():
        raise RuntimeError('Nonfinite adjoint gradient')
    return gradient, z.detach(), checkpoint


def shape_gradient(directory, out):
    # Same boundary perturbation kernel and sampling, generalized dimensions.
    forward = dict(np.load(directory / 'volume_axes.npz'))
    adjoint = dict(np.load(out / 'volume_axes.npz'))
    for key in ['x', 'y', 'z', 'f']:
        if forward[key].shape != adjoint[key].shape or not np.allclose(
                forward[key], adjoint[key], rtol=1e-9, atol=1e-15):
            raise RuntimeError('Shape derivative grid mismatch: ' + key)
    del forward, adjoint
    norm = dict(np.load(out / 'normalization.npz'))
    eps = norm['material_eps']
    omega = 2 * np.pi * norm['frequency']
    rows = list(csv.DictReader((directory / 'cylinders.csv').open()))
    raw = np.zeros((len(rows), len(WAVES), 3), dtype=complex)
    # Memory-mapped fields: two single-frequency volumes, never two multiband
    # copies. Spatial interpolation and boundary quadrature are unchanged.
    for iw, wave in enumerate(WAVES):
        raw[:, iw], offset = boundary_derivative(directory, out, wave, eps[iw])
        print(f'Shape derivative: {wave:.0f} nm complete', flush=True)
    physical = np.real(raw * (1j * omega * 8.8541878128e-12 / (2 * norm['pin']))[None, :, None]) * 1e-9
    gradient, z, checkpoint = latent_gradient(directory, physical.sum(1))
    temporary = out / 'gradient.pt.tmp'
    torch.save(dict(gradient=gradient, latents=z.detach(), checkpoint=checkpoint, validated=False),
               temporary)
    temporary.replace(out / 'gradient.pt')
    np.savez_compressed(out / 'shape_derivatives.npz',
                        raw_complex_by_wavelength=raw,
                        physical_gradient_by_wavelength=physical)
    save_json(
        out / 'gradient_report.json',
        dict(norm=float(gradient.norm()),
             max_abs=float(gradient.abs().max()),
             validated=False,
             interface_offset_nm=offset * 1e9))
