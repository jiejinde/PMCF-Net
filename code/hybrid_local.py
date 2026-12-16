"""Actual PMCF multi-step Adam proposals corrected by one full Maxwell gradient."""
import sys
import torch
from pathlib import Path
from runtime import ROOT
from common import objective, read_json, save_json
from hybrid_surrogate import CalibratedSurrogate, NeighborCorrection, to_tiles, weight_hashes
from hybrid_anchor import FieldAnchor, measured_fields
import argparse
import time


class NoProposal(RuntimeError):
    pass


def save_checkpoint(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def run(directory, adjoint, out, steps=30, radius=.25, lr=.01, previous=None):
    directory = Path(directory)
    adjoint = Path(adjoint)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    source = read_json(adjoint / 'source_check.json')
    if not source['passed']:
        raise RuntimeError('Adjoint source checks must pass')
    cert = torch.load(adjoint / 'gradient.pt', map_location='cuda', weights_only=True)
    if Path(cert['checkpoint']).resolve() != Path(read_json(
            directory / 'config.json')['checkpoint']).resolve():
        raise RuntimeError('Adjoint checkpoint does not match local anchor')
    z0 = cert['latents']
    g_adj = cert['gradient']
    if not torch.isfinite(g_adj).all() or g_adj.norm() == 0:
        raise RuntimeError('Invalid full-adjoint derivative')
    net = CalibratedSurrogate()
    before = weight_hashes(net)
    raw0 = net.predict(z0, .001).detach()
    fields = measured_fields(directory)
    response = NeighborCorrection.fit(to_tiles(raw0), fields['near_tiles'], out, previous)
    anchor = FieldAnchor(response(to_tiles(raw0)).detach(), fields, out)
    weights = torch.tensor(read_json(adjoint / 'config.json')['weights'], device='cuda', dtype=z0.dtype)
    t0 = raw0.detach().requires_grad_(True)
    initial_matrix = anchor(response(to_tiles(t0)))
    proxy0 = -(initial_matrix * weights).sum()
    g_net0 = net.vjp(z0, torch.autograd.grad(proxy0, t0)[0], .001, 0)
    # g_adj is the derivative of utility (-loss); all Adam gradients below
    # are loss derivatives. The linear correction leaves network curvature.
    correction = -g_adj - g_net0
    mismatch = float((g_net0 + correction + g_adj).norm() / g_adj.norm().clamp_min(1e-12))
    if mismatch > 1e-5:
        raise RuntimeError('Corrected anchor gradient does not match the adjoint')
    cosine = float((-g_net0 * g_adj).sum() / (g_net0.norm() * g_adj.norm()).clamp_min(1e-20))
    alignment = dict(relative_gradient_mismatch_after=mismatch,
                     cosine_before=cosine,
                     network_gradient_norm=float(g_net0.norm()),
                     adjoint_gradient_norm=float(g_adj.norm()),
                     formula='g_hybrid(z)=g_network(z)+[-g_adjoint_utility(z0)-g_network(z0)]',
                     frozen_power_weights=True,
                     networks_retrained=False,
                     steps=steps,
                     trust_radius=radius)
    save_json(out / 'gradient_alignment.json', alignment)
    torch.save(
        dict(correction=correction.cpu(),
             network_gradient=g_net0.cpu(),
             adjoint_utility_gradient=g_adj.cpu(),
             latents=z0.cpu(),
             weights=weights.cpu()), out / 'adjoint_loss_correction.pt')
    del t0, raw0, fields, g_net0
    z = torch.nn.Parameter(z0.detach().clone())
    adam = torch.optim.Adam([z], lr=lr)
    started = time.time()
    best = float('inf')
    history = []
    first_step = 1
    elapsed = 0.
    resume_path = out / 'resume.pt'
    if resume_path.exists():
        resume = torch.load(resume_path, map_location='cuda', weights_only=True)
        if resume['radius'] != radius or resume['steps'] != steps or resume[
                'source_checkpoint'] != cert['checkpoint']:
            raise RuntimeError('Inner-loop checkpoint belongs to another configuration')
        with torch.no_grad():
            z.copy_(resume['latents'])
        adam.load_state_dict(resume['adam'])
        history = resume['history']
        first_step = resume['step'] + 1
        elapsed = history[-1]['seconds'] if history else 0.
    if (out / 'best.pt').exists():
        best = torch.load(out / 'best.pt', map_location='cpu',
                          weights_only=True)['record']['corrected_proxy_loss']
    for step in range(first_step, steps + 1):
        t = net.predict(z, .001).detach().requires_grad_(True)
        matrix = anchor(response(to_tiles(t)))
        loss = -(matrix * weights).sum()
        beta = 2 * 10**(step / steps)
        gradient = net.vjp(z, torch.autograd.grad(loss, t)[0], .001, beta) + correction
        if not torch.isfinite(gradient).all():
            raise RuntimeError('Nonfinite hybrid gradient')
        adam.zero_grad(set_to_none=True)
        z.grad = gradient
        adam.step()
        with torch.no_grad():
            z[..., :9].copy_(
                torch.maximum(torch.minimum(z[..., :9], z0[..., :9] + radius), z0[..., :9] - radius))
        gate = torch.sigmoid(4 * z[..., 9])
        minor = float(torch.minimum(gate, 1 - gate).max())
        expected = float((g_adj * (z - z0)).sum())
        record = dict(step=step,
                      seconds=elapsed + time.time() - started,
                      beta=beta,
                      max_gate_minority=minor,
                      expected_linear_utility_gain=expected,
                      max_latent_change=float((z - z0)[..., :9].abs().max()),
                      pmcf_vjp_executed=True,
                      hard_gate=False)
        history.append(record)
        save_json(out / 'history.json', history)
        print(record, flush=True)
        if step in sorted(set([5, 15, steps])) and minor < .001 and expected > 0:
            with torch.no_grad():
                proposed_matrix = anchor(response(to_tiles(net.predict(z, .001))))
                corrected = -(proposed_matrix * weights).sum() + (correction * (z - z0)).sum()
                predicted_actual_loss, _ = objective(proposed_matrix)
            state = dict(latents=z.detach().cpu(),
                         record=dict(**record,
                                     corrected_proxy_loss=float(corrected),
                                     predicted_nonlinear_loss=float(predicted_actual_loss)),
                         hybrid=True,
                         networks_retrained=False,
                         source_checkpoint=cert['checkpoint'],
                         validation='REQUIRES_FULL_FDTD')
            save_checkpoint(out / f'candidate_{step}.pt', state)
            if float(corrected) < best and float(corrected) < float(proxy0):
                best = float(corrected)
                save_checkpoint(out / 'best.pt', state)
        save_checkpoint(
            resume_path,
            dict(step=step,
                 latents=z.detach(),
                 adam=adam.state_dict(),
                 history=history,
                 radius=radius,
                 steps=steps,
                 source_checkpoint=cert['checkpoint']))
        if (ROOT / 'hybrid' / 'STOP_AFTER_CURRENT').exists():
            break
    if before != weight_hashes(net):
        raise RuntimeError('Frozen weight files changed')
    if not (out / 'best.pt').exists():
        save_json(
            out / 'no_proposal.json',
            dict(steps_completed=len(history),
                 trust_radius=radius,
                 reason='No feasible descent proposal from mixed optimization'))
        raise NoProposal('No feasible descent proposal from mixed optimization')
    save_json(
        out / 'complete.json',
        dict(steps_completed=len(history),
             network_weights_unchanged=True,
             selected=str(out / 'best.pt'),
             pure_adjoint_fallback=False))
    return out / 'best.pt'


if __name__ == '__main__':
    torch.set_num_threads(4)
    p = argparse.ArgumentParser()
    p.add_argument('--forward', required=True)
    p.add_argument('--adjoint', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=30)
    p.add_argument('--radius', type=float, default=.25)
    p.add_argument('--previous')
    args = p.parse_args()
    try:
        run(args.forward, args.adjoint, args.out, args.steps, args.radius, previous=args.previous)
    except NoProposal as error:
        print(str(error), flush=True)
        sys.exit(21)
