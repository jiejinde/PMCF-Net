"""Frozen original PMCF + phase head, periodic ASM, continuous topology VJP."""
import torch
from runtime import ROOT, WEIGHTS
from common import (
    MATERIALS, PERIOD, CELL_SIDE, WAVES, CENTERS, geometry, objective, read_json,
)
from pmcf.pmcf_bridge import StructuralPMCFModulator
import torch.nn.functional as F
import time


class Surrogate:
    def __init__(self, chunk=8, device="cuda"):
        # Match the original pre-optimization kernels. CalibratedSurrogate
        # switches to deterministic kernels before local differentiation.
        if str(device).startswith("cuda"):
            torch.backends.cudnn.benchmark = True
        self.chunk = chunk
        self.model = StructuralPMCFModulator(cell_side=CELL_SIDE,
                                             wavelengths_nm=WAVES,
                                             use_t_phase_calibration=True,
                                             device=device,
                                             pmcf_chunk_size=chunk)
        self.model.eval()

    def cells(self, z, temp):
        eps, aux = self.model.renderer(z, temp, False)
        n = len(eps)
        nw = len(WAVES)
        eb = eps[:, None].expand(-1, nw, -1, -1, -1).reshape(-1, 1, 64, 64)
        lb = self.model.lambda_norms[None].expand(n, -1).reshape(-1, 1)
        _, field, *_ = self.model.pmcf(eb, lb, correction_scale=1.)
        t = self.model.project_field(field).reshape(n, nw) / 1.6981656363559128
        tc = torch.stack([t.real, t.imag], -1)
        unit = self.model.t_phase_calibrator(eps, tc, self.model.lambda_norms[None, :,
                                                                              None].expand(n, -1, -1))
        fine = F.adaptive_avg_pool2d(field, 7).reshape(n, nw, 2, 7, 7) / 1.6981656363559128
        return torch.complex(fine[:, :, 0], fine[:, :, 1]) * torch.complex(
            unit[..., 0], unit[..., 1])[:, :, None, None], aux

    @torch.no_grad()
    def predict(self, z, temp):
        flat = z.reshape(-1, 10)
        return torch.cat(
            [self.cells(flat[i:i + self.chunk], temp)[0] for i in range(0, len(flat), self.chunk)])

    def vjp(self, z, cot, temp, beta):
        flat = z.reshape(-1, 10)
        grad = torch.zeros_like(flat)
        for i in range(0, len(flat), self.chunk):
            zz = flat[i:i + self.chunk].detach().requires_grad_(True)
            t, aux = self.cells(zz, temp)
            loss = (t.conj() *
                    cot[i:i + self.chunk]).real.sum() + beta * (4 * aux['gate2'] *
                                                                (1 - aux['gate2'])).sum() / len(flat)
            grad[i:i + self.chunk] = torch.autograd.grad(loss, zz)[0]
        return grad.reshape_as(z)


class Optics:
    def __init__(self, indices):
        n = torch.tensor(indices, device='cuda', dtype=torch.float32)
        wl = torch.tensor(WAVES * .001, device='cuda', dtype=torch.float32)
        k = 2 * torch.pi * torch.fft.fftfreq(320, d=.05, device='cuda')
        kx, ky = torch.meshgrid(k, k, indexing='ij')
        self.transfer = torch.exp(1j * torch.sqrt(
            ((2 * torch.pi * n / wl)[:, None, None]**2 - kx * kx - ky * ky).to(torch.complex64)) * 2.95)
        self.bare = 2 / (1 + n) * torch.exp(2j * torch.pi * (1.2 + n * .05) / wl)
        self.n = n
        x = (torch.arange(320, device='cuda') - 159.5) * .05
        xx, yy = torch.meshgrid(x, x, indexing='ij')
        self.masks = torch.stack([(abs(xx - cx) < 1) & (abs(yy - cy) < 1)
                                  for cx, cy in CENTERS]).float()

    def __call__(self, t):
        fine = t.permute(1, 0, 2, 3).reshape(10, CELL_SIDE, CELL_SIDE, 7,
                                             7).permute(0, 1, 3, 2, 4).reshape(10, 308, 308)
        field = self.bare[:, None, None].expand(-1, 320, 320).clone()
        field[:, 6:-6, 6:-6] = fine
        field = torch.fft.ifft2(torch.fft.fft2(field) * self.transfer)
        return torch.einsum('wxy,qxy->wq', self.n[:, None, None] * field.abs().square(),
                            self.masks) * .05**2 / PERIOD**2


def run(steps=160):
    out = ROOT / 'preopt'
    out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(4)
    net = Surrogate()
    op = Optics(read_json(MATERIALS)['silica_n'])
    # Start from preserved feasible single/double geometries, with small seeded
    # differences across tiles. Release gates continuously for new topology search.
    old = torch.load(WEIGHTS / 'seed.pt', map_location='cuda', weights_only=True)['latents']
    torch.manual_seed(20260927)
    z0 = old.clone() + .1 * torch.randn(44, 44, 10, device='cuda')
    z0[..., 9] = torch.logit(.2 + .6 * torch.sigmoid(4 * z0[..., 9])) / 4
    z = torch.nn.Parameter(z0)
    adam = torch.optim.Adam([z], lr=.025)
    start = time.time()
    best = float('inf')
    for step in range(steps):
        fraction = step / max(steps - 1, 1)
        temp = .01 * (.001 / .01)**min(1, fraction / .6)
        beta = .01 * (20 / .01)**fraction
        t = net.predict(z, temp).detach().requires_grad_(True)
        matrix = op(t)
        loss, parts = objective(matrix)
        cot = torch.autograd.grad(loss, t)[0]
        grad = net.vjp(z, cot, temp, beta)
        if not torch.isfinite(grad).all():
            raise RuntimeError('Nonfinite surrogate gradient')
        record = dict(step=step,
                      loss=float(loss),
                      seconds=time.time() - start,
                      temperature=temp,
                      beta=beta,
                      **parts)
        print(record, flush=True)
        g = torch.sigmoid(4 * z[..., 9])
        minor = float(torch.minimum(g, 1 - g).max())
        if minor < .001 and float(loss) < best:
            best = float(loss)
            torch.save(dict(latents=z.detach().cpu()), out / 'best.pt')
        adam.zero_grad(set_to_none=True)
        z.grad = grad
        torch.nn.utils.clip_grad_norm_([z], 5)
        adam.step()
        if (ROOT / 'STOP_AFTER_CURRENT').exists():
            break
    # Pure continuous penalty; no thresholding or hard gate in optimization.
    gate = torch.nn.Parameter(z[..., 9].detach().clone())
    opt = torch.optim.Adam([gate], lr=.04)
    for k in range(2000):
        g = torch.sigmoid(4 * gate)
        if float(torch.minimum(g, 1 - g).max()) < .0005:
            break
        penalty = (4 * g * (1 - g)).mean()
        opt.zero_grad()
        penalty.backward()
        opt.step()
    with torch.no_grad():
        z[..., 9].copy_(gate)
    geometry(z.detach().cpu())
    # Score the final purified geometry; the pre-update history is not its score.
    with torch.no_grad():
        final_matrix = op(net.predict(z, .001))
        final_loss, parts = objective(final_matrix)
    record = dict(loss=float(final_loss), hard_gate=False, validation='REQUIRES_FULL_FDTD', **parts)
    print(record, flush=True)
    if float(final_loss) < best:
        torch.save(dict(latents=z.detach().cpu()), out / 'best.pt')
    return out / 'best.pt'
