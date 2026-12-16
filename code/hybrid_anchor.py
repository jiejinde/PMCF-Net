"""Ten-band, 16 um generalization of FieldAnchor with exact flux anchoring."""
import numpy as np
import torch
from pathlib import Path
from common import (
    MATERIALS, PERIOD, CELL_SIDE, WAVES, CENTERS, read_fields, read_json, save_json,
)
from fields import grid_sample
from preopt import Optics


def measured_fields(directory, device='cuda'):
    near = read_fields(Path(directory) / 'device_near.npz', design=True)
    focal = read_fields(Path(directory) / 'device_focal.npz', design=True)
    if not np.allclose(near['frequency'], focal['frequency'], rtol=1e-10):
        raise ValueError('Frequency mismatch')
    amplitude = np.sqrt(2 * 376.730313668 * near['source_intensity'])
    x = (np.arange(320) - 159.5) * .05e-6
    measured = {}
    for prefix, d in [('near', near), ('focal', focal)]:
        for name in ['E', 'H']:
            sampled = grid_sample(d, d[name], x, x) / amplitude[None, None, :, None]
            measured[prefix + '_' + name] = torch.tensor(sampled.transpose(2, 0, 1, 3).copy(),
                                                         dtype=torch.complex64,
                                                         device=device)
    near_x = measured['near_E'][:, 6:-6, 6:-6, 0]
    measured['near_tiles'] = near_x.reshape(10, CELL_SIDE, 7, CELL_SIDE, 7).permute(0, 1, 3, 2,
                                                                                    4).contiguous()
    with np.load(Path(directory) / 'power_budget.npz') as data:
        waves = data['wavelength_nm']
        ids = [int(np.argmin(abs(waves - w))) for w in WAVES]
        measured['matrix'] = torch.tensor(data['full_pixel_efficiency'][ids],
                                          device=device,
                                          dtype=torch.float32)
    return measured


class FieldAnchor(torch.nn.Module):
    def __init__(self, reference, measured, out):
        super().__init__()
        device = reference.device
        self.register_buffer('anchor', reference.detach())
        self.register_buffer('E', measured['focal_E'])
        self.register_buffer('H', measured['focal_H'])
        self.register_buffer('reference_matrix', measured['matrix'])
        op = Optics(read_json(MATERIALS)['silica_n'])
        numerator = torch.zeros(10, dtype=torch.complex64, device=device)
        denominator = torch.zeros(10, device=device)
        pairs = []
        for name, impedance in [('E', 1.), ('H', 376.730313668)]:
            propagated = torch.fft.ifft2(
                torch.fft.fft2(measured['near_' + name], dim=(1, 2)) * op.transfer[..., None],
                dim=(1, 2)) * impedance
            target = measured['focal_' + name] * impedance
            numerator += (propagated.conj() * target).sum((1, 2, 3))
            denominator += propagated.abs().square().sum((1, 2, 3))
            pairs.append((propagated, target))
        factor = numerator / denominator.clamp_min(1e-20)
        num = torch.zeros_like(op.transfer)
        den = torch.zeros_like(op.transfer.real)
        for propagated, target in pairs:
            p = torch.fft.fft2(propagated, dim=(1, 2))
            a = torch.fft.fft2(target, dim=(1, 2))
            num += (p.conj() * a).sum(-1)
            den += p.abs().square().sum(-1)
        valid = op.transfer.abs() > .5
        ridge = 1e-4 * den.sum((1, 2), keepdim=True) / valid.sum((1, 2), keepdim=True).clamp_min(1)
        modal = (num + ridge * factor[:, None, None]) / (den + ridge)
        modal *= torch.clamp(1.5 / modal.abs().clamp_min(1e-12), max=1.)
        modal = torch.where(valid, modal, factor[:, None, None])
        target_power = sum(a.abs().square().sum((1, 2, 3)) for p, a in pairs).clamp_min(1e-20)
        before = sum((p - a).abs().square().sum((1, 2, 3)) for p, a in pairs)
        after = sum((torch.fft.ifft2(torch.fft.fft2(p, dim=(1, 2)) * modal[..., None], dim=(1, 2)) -
                     a).abs().square().sum((1, 2, 3)) for p, a in pairs)
        self.register_buffer('transfer', op.transfer * modal)
        x = (torch.arange(320, device=device) - 159.5) * .05
        xx, yy = torch.meshgrid(x, x, indexing='ij')
        masks = torch.stack([(abs(xx - cx) < 2) & (abs(yy - cy) < 2) for cx, cy in CENTERS]).float()
        self.register_buffer('masks', masks)
        k = 2 * torch.pi * torch.fft.fftfreq(320, d=.05, device=device)
        kx, ky = torch.meshgrid(k, k, indexing='ij')
        k0 = 2 * torch.pi / torch.tensor(WAVES * .001, device=device, dtype=torch.float32)[:, None,
                                                                                           None]
        n = op.n[:, None, None]
        kz = torch.sqrt(((n * k0)**2 - kx * kx - ky * ky).to(torch.complex64))
        valid = kz.abs() > .08 * n * k0
        safe = torch.where(valid, kz, torch.ones_like(kz))
        self.register_buffer('hx', -kx * ky / (k0 * safe * 376.730313668) * valid)
        self.register_buffer('hy', (kz + kx * kx / safe) / (k0 * 376.730313668) * valid)
        base = self.integrate(self.E[..., 0], self.E[..., 1], self.H[..., 0], self.H[..., 1])
        self.register_buffer('base_quadrature', base)
        err = float((base - self.reference_matrix).abs().max())
        if err > .003:
            raise RuntimeError(f'Focal anchor quadrature error too large: {err}')
        save_json(
            out / 'anchor_check.json',
            dict(max_quadrature_difference=err,
                 exact_matrix_residual_retained=True,
                 neighbor_gain='unity',
                 propagation_relative_error_before=torch.sqrt(before / target_power).cpu().tolist(),
                 propagation_relative_error_after=torch.sqrt(after / target_power).cpu().tolist(),
                 modal_gain_cap=1.5,
                 modal_ridge_fraction=1e-4))
        torch.save(
            dict(transfer=self.transfer.cpu(),
                 anchor=self.anchor.cpu(),
                 reference_matrix=self.reference_matrix.cpu()), out / 'field_anchor.pt')

    def integrate(self, ex, ey, hx, hy):
        flux = 376.730313668 * (ex * hy.conj() - ey * hx.conj()).real
        return torch.einsum('wxy,qxy->wq', flux, self.masks) * .05**2 / PERIOD**2

    def forward(self, t):
        delta = t - self.anchor
        delta = delta.permute(0, 1, 3, 2, 4).reshape(10, 308, 308)
        delta = torch.nn.functional.pad(delta, (6, 6, 6, 6))
        spectrum = torch.fft.fft2(delta) * self.transfer
        ex = self.E[..., 0] + torch.fft.ifft2(spectrum)
        hx = self.H[..., 0] + torch.fft.ifft2(spectrum * self.hx)
        hy = self.H[..., 1] + torch.fft.ifft2(spectrum * self.hy)
        return self.reference_matrix + self.integrate(ex, self.E[..., 1], hx, hy) - self.base_quadrature
