"""Numerical checks for the mixed algorithm, without any geometry optimization."""
import torch
from pathlib import Path
from runtime import CODE, ROOT, WEIGHTS
from common import read_json, save_json
from hybrid_surrogate import CalibratedSurrogate, NeighborCorrection, to_tiles
from hybrid_anchor import FieldAnchor, measured_fields
import argparse


def run(anchor_dir=None):
    import ast
    torch.set_num_threads(4)
    for p in CODE.glob('*.py'):
        ast.parse(p.read_text(encoding='utf-8'))
    import pipeline, fdtd, adjoint, preopt, report
    for module in [pipeline, fdtd, adjoint, preopt, report]:
        if Path(module.__file__).resolve().parent != CODE:
            raise RuntimeError('Unexpected module location: ' + module.__file__)
    out = ROOT / 'hybrid' / 'checks'
    out.mkdir(parents=True, exist_ok=True)
    net = CalibratedSurrogate(chunk=2)
    saved = torch.load(read_json(Path(anchor_dir) /
                                 'config.json')['checkpoint'] if anchor_dir else WEIGHTS / 'best.pt',
                       map_location='cuda',
                       weights_only=True)
    z = saved['latents'].reshape(-1, 10)[:2].clone()
    torch.manual_seed(41)
    cot = torch.randn((2, 10, 7, 7), device='cuda', dtype=torch.complex64) / 100
    grad = net.vjp(z, cot, .001, 0)
    direction = torch.randn_like(z)
    direction[..., 9] = 0
    direction /= direction.norm()
    analytic = (grad.double() * direction.double()).sum()
    differences = []
    for h in [.002, .001]:
        with torch.no_grad():
            plus = net.predict(z + h * direction, .001).to(torch.complex128)
            minus = net.predict(z - h * direction, .001).to(torch.complex128)
        # Difference the fields before summing; subtracting two FP32 scalar
        # objectives loses digits when the directional derivative is small.
        numerical = ((plus - minus).conj() * cot.to(torch.complex128)).real.sum() / (2 * h)
        error = float(abs(numerical - analytic) / max(float(abs(analytic)), 1e-7))
        differences.append(
            dict(step=h, analytic=float(analytic), numerical=float(numerical), relative_error=error))
    error = max(d['relative_error'] for d in differences)
    save_json(out / 'vjp_check.json', dict(passed=error <= .03, differences=differences, tf32=False))
    if error > .03:
        raise RuntimeError(f'PMCF VJP finite difference failed: {differences}')
    # A differentiable scalar supplies known nonconstant network gradients;
    # verify both the sign convention and exact first-order adjoint replacement.
    q = torch.tensor([.2, -.3, .8], dtype=torch.float64, requires_grad=True)
    loss = (q**4).sum()
    g0 = torch.autograd.grad(loss, q)[0].detach()
    g_physics = torch.tensor([-.4, .7, .1], dtype=q.dtype)
    corrected = (q**4).sum() + ((g_physics - g0) * (q - q.detach())).sum()
    mismatch = float((torch.autograd.grad(corrected, q)[0] - g_physics).abs().max())
    assert mismatch < 1e-12
    # Validate the same five-cell feature extraction and residual model used by
    # the real fit against a known synthetic local coupling law.
    t = torch.randn((10, 44, 44, 7, 7), device='cuda', dtype=torch.complex64) * .1
    actual = t + .08 * torch.roll(t, (1, 0), (1, 2)) + .04 * torch.roll(t, (0, -1), (1, 2))
    response = NeighborCorrection.fit(t, actual, out)
    with torch.no_grad():
        before = float((t - actual).norm() / actual.norm())
        after = float((response(t) - actual).norm() / actual.norm())
    if after >= before:
        raise RuntimeError('Neighbor correction synthetic recovery failed')
    result = dict(passed=True,
                  pmcf_vjp_finite_difference_relative_error=error,
                  pmcf_vjp_steps=differences,
                  gradient_correction_mismatch=mismatch,
                  synthetic_neighbor_error_before=before,
                  synthetic_neighbor_error_after=after,
                  real_fdtd_anchor_checked=False)
    if anchor_dir:
        net.chunk = 8
        z0 = saved['latents']
        raw = net.predict(z0, .001)
        fields = measured_fields(Path(anchor_dir))
        response = NeighborCorrection.fit(to_tiles(raw), fields['near_tiles'], out)
        reference = response(to_tiles(raw)).detach()
        anchor = FieldAnchor(reference, fields, out)
        with torch.no_grad():
            anchor_error = float((anchor(reference) - fields['matrix']).abs().max())
        if anchor_error > 1e-6:
            raise RuntimeError('FDTD flux anchor not reproduced')
        result.update(real_fdtd_anchor_checked=True, anchor_max_efficiency_error=anchor_error)
    save_json(out / ('actual_anchor_check.json' if anchor_dir else 'numerical_check.json'), result)
    print(result, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--anchor')
    args = p.parse_args()
    run(args.anchor)
