"""Multispectral geometry, wavelength grid, objective and power normalization."""
from pathlib import Path
from runtime import ROOT, CODE
import numpy as np
import torch
from pmcf.structure_renderer import BatchedYuanZhuStructureRenderer

MATERIALS = ROOT / 'materials.json'
if not MATERIALS.is_file():
    MATERIALS = CODE / 'materials.json'
PERIOD = 16.0
CELL_SIDE = 44
PITCH = 0.350
RECEIVER_SIDE = 2.0  # Central diagnostic only. The hybrid objective uses full pixels.
WAVES = np.arange(450., 631., 20.)
FULL_WAVES = np.arange(400., 701., 10.)
# Row is increasing y, column is increasing x. Ten upper triangle classes.
TARGET_MAP = np.array([[450, 470, 490, 510], [470, 530, 550, 570], [490, 550, 590, 610],
                       [510, 570, 610, 630]])
CENTERS = [(x, y) for y in [-6., -2., 2., 6.] for x in [-6., -2., 2., 6.]]
TARGETS = TARGET_MAP.ravel()
CHANNELS = np.searchsorted(WAVES, TARGETS)
NAMES = [f'C{i+1:02d}' for i in range(16)]
OBJECTIVE_VERSION = 'pmcf_v3_fullpixel_conditioned_10band'


def save_json(path, data):
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def read_json(path):
    import json
    return json.loads(Path(path).read_text(encoding='utf-8'))


def geometry(z):
    if tuple(z.shape) != (CELL_SIDE, CELL_SIDE, 10) or not torch.isfinite(z).all():
        raise ValueError('Invalid multispectral latent shape or nonfinite parameters')
    _, aux = BatchedYuanZhuStructureRenderer(nx=2, ny=2)(z, .001, False)
    g = aux['gate2']
    if float(torch.minimum(g, 1 - g).max()) >= .001:
        raise ValueError('Analytic export requires continuously converged topology gates')
    rows = []
    for i in range(CELL_SIDE):
        for j in range(CELL_SIDE):
            cell = i * CELL_SIDE + j
            double = bool(g[cell] >= .5)
            params = aux['params_double' if double else 'params_single'][cell]
            for k in range(2 if double else 1):
                cx, cy, d = params[k].detach().tolist()
                rows.append(
                    dict(cell_x=i,
                         cell_y=j,
                         cylinder=k,
                         x_nm=(i - (CELL_SIDE - 1) / 2) * 350 + cx,
                         y_nm=(j - (CELL_SIDE - 1) / 2) * 350 + cy,
                         diameter_nm=d,
                         height_nm=1200))
    return rows


def objective(matrix, waves=WAVES):
    """Minimize spectral shape error, cross-class cosine similarity and low throughput.

    Each physical receiver is scored. Repeated target classes have equal total
    weight, so off-diagonal classes do not dominate the four diagonal classes.
    This differentiable scalar is also used to construct signed adjoint weights.
    """
    w = torch.as_tensor(waves, device=matrix.device, dtype=matrix.dtype)
    targets = torch.as_tensor(TARGETS, device=matrix.device, dtype=matrix.dtype)
    desired = torch.exp(-.5 * ((w[:, None] - targets[None, :]) / 12.)**2)
    desired = desired / desired.sum(0, keepdim=True)
    positive = matrix.clamp_min(1e-9)
    normalized = positive / positive.sum(0, keepdim=True)
    counts = torch.as_tensor(np.bincount(CHANNELS)[CHANNELS], device=matrix.device, dtype=matrix.dtype)
    class_weight = (1 / counts) / 10
    shape = (-(desired * torch.log(normalized)).sum(0) * class_weight).sum()
    ids = torch.argmin(abs(w[:, None] - targets[None, :]), dim=0)
    eta = positive[ids, torch.arange(16, device=matrix.device)]
    throughput = -(torch.log(eta) * class_weight).sum()
    profiles = positive.T / positive.T.norm(dim=1, keepdim=True).clamp_min(1e-9)
    cosine = profiles @ profiles.T
    different = torch.as_tensor(TARGETS[:, None] != TARGETS[None, :], device=matrix.device)
    pairweights = class_weight[:, None] * class_weight[None, :] * different
    diversity = (cosine.square() * pairweights).sum() / pairweights.sum()
    # Each column of A is the 16-pixel response to one target wavelength.
    # Normalizing columns removes source spectrum and balances ten spectral
    # degrees of freedom; throughput remains explicitly optimized above.
    target_ids = torch.argmin(abs(w[:, None] -
                                  torch.as_tensor(WAVES, device=w.device, dtype=w.dtype)[None, :]),
                              dim=0)
    if not torch.allclose(
            w[target_ids], torch.as_tensor(WAVES, device=w.device, dtype=w.dtype), atol=1e-4, rtol=0):
        raise ValueError('Objective requires all ten actual target wavelength samples')
    response = positive[target_ids].T
    response = response / response.norm(dim=0, keepdim=True).clamp_min(1e-9)
    gram = response.T @ response
    eye = torch.eye(len(WAVES), device=matrix.device, dtype=matrix.dtype)
    sign, logdet = torch.linalg.slogdet(gram + .001 * eye)
    if float(sign.detach()) <= 0:
        raise RuntimeError('Invalid spectral Gram matrix')
    conditioning = -logdet / len(WAVES)
    loss = shape + .25 * throughput + 1.5 * diversity + .6 * conditioning
    return loss, dict(shape=float(shape.detach()),
                      throughput=float(throughput.detach()),
                      diversity=float(diversity.detach()),
                      conditioning=float(conditioning.detach()),
                      objective_version=OBJECTIVE_VERSION,
                      min_target_efficiency=float(eta.min().detach()))


def read_fields(path, design=False):
    d = dict(np.load(path))
    order = np.argsort(299792458 / d['frequency'])
    if design:
        waves = 299792458 / d['frequency'][order] * 1e9
        ids = np.array([np.argmin(abs(waves - w)) for w in WAVES])
        if not np.allclose(waves[ids], WAVES, atol=1e-5):
            raise ValueError('Missing actual design wavelengths')
        order = order[ids]
    for key in ['E', 'H']:
        d[key] = d[key][:, :, order, :]
    for key in ['frequency', 'source_intensity', 'source_power']:
        d[key] = d[key][order]
    d['source_power'] = d['source_intensity'] * (PERIOD * 1e-6)**2
    return d


def efficiencies(d):
    from fields import flux, grid_sample
    values = flux(d)
    result = []
    for cx, cy in CENTERS:
        x = np.linspace(cx - RECEIVER_SIDE / 2, cx + RECEIVER_SIDE / 2, 161) * 1e-6
        y = np.linspace(cy - RECEIVER_SIDE / 2, cy + RECEIVER_SIDE / 2, 161) * 1e-6
        f = grid_sample(d, values, x, y)
        result.append(np.trapz(np.trapz(f, y, axis=1), x, axis=0) / d['source_power'])
    return np.stack(result, -1)
