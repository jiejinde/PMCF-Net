"""Numerical checks before the first costly Maxwell solve."""
import numpy as np
import torch
from runtime import CODE, ROOT, WEIGHTS
from common import (
    WAVES, FULL_WAVES, TARGETS, OBJECTIVE_VERSION, efficiencies, geometry, objective,
    save_json,
)


def run():
    from report import audit
    from adjoint import incoming_modes
    import ast
    for path in CODE.glob('*.py'):
        ast.parse(path.read_text(encoding='utf-8'))
    rng = np.random.default_rng(7)
    matrix = torch.tensor(.01 + .02 * rng.random((10, 16)), requires_grad=True, dtype=torch.float64)
    loss, _ = objective(matrix)
    grad = torch.autograd.grad(loss, matrix)[0]
    direction = torch.tensor(rng.normal(size=(10, 16)), dtype=torch.float64)
    direction /= direction.norm()
    h = 1e-6
    measured = (objective(matrix.detach() + h * direction)[0] -
                objective(matrix.detach() - h * direction)[0]) / (2 * h)
    predicted = (grad * direction).sum()
    assert torch.allclose(measured, predicted, rtol=1e-5, atol=1e-7), (measured, predicted)
    ideal = .03 * np.exp(-.5 * ((FULL_WAVES[:, None] - TARGETS[None, :]) / 8.)**2) + 1e-6
    identical = np.ones_like(ideal) * .01
    good = audit(ideal)
    bad = audit(identical)
    assert good['meets_10_distinct_criterion'] and good['all_10_target_peak_classes_matched']
    assert not bad['meets_10_distinct_criterion'] and bad['numerical_rank_at_5percent'] == 1
    assert objective(torch.tensor(ideal), FULL_WAVES)[0] < objective(torch.tensor(identical),
                                                                     FULL_WAVES)[0]
    # Plane wave propagating backward: H_y = -n E_x / Z0.
    n = 1.46
    e = np.zeros((32, 32, 3), complex)
    e[..., 0] = 1
    hfield = np.zeros_like(e)
    hfield[..., 1] = -n / 376.730313668
    incoming, valid, kz = incoming_modes(e, hfield, n, 530e-9)
    assert abs(incoming[0, 0, 0] - 1024) < 1e-8 and valid[0, 0]
    assert np.isclose(kz[0, 0], 2 * np.pi * n / 530e-9)
    outgoing, _, _ = incoming_modes(e, -hfield, n, 530e-9)
    assert np.linalg.norm(outgoing) < 1e-8
    # Uniform flux gives 4/256 in each receiver, independent of monitor grid.
    d = dict(x=np.linspace(-8e-6, 8e-6, 65),
             y=np.linspace(-8e-6, 8e-6, 65),
             frequency=299792458 / (WAVES * 1e-9),
             source_power=np.ones(10) * 256e-12)
    d['E'] = np.zeros((65, 65, 10, 3), complex)
    d['H'] = np.zeros_like(d['E'])
    d['E'][..., 0] = 1
    d['H'][..., 1] = 2
    assert np.allclose(efficiencies(d), 1 / 64, rtol=1e-12)
    from power_budget import calculate, constraint
    budget = calculate(d)
    assert np.allclose(budget['total_transmission'], 1., rtol=1e-12)
    assert np.allclose(budget['full_pixel_efficiency'], 1 / 16, rtol=1e-12)
    assert budget['power_partition_max_error'] < 1e-12
    assert constraint(np.full(31, .85))
    failure = np.full(31, .95)
    failure[0] = .849
    assert not constraint(failure)  # high average must not hide one bad band
    assert not constraint(np.full(10, .95))
    assert not constraint(np.full(31, np.nan))
    checkpoint = torch.load(WEIGHTS / 'best.pt', map_location='cpu', weights_only=True)
    rows = geometry(checkpoint['latents'])
    assert all(
        abs(r['x_nm']) + r['diameter_nm'] / 2 < 8000 and abs(r['y_nm']) + r['diameter_nm'] / 2 < 8000
        for r in rows)
    result = dict(passed=True,
                  objective_version=OBJECTIVE_VERSION,
                  objective_directional_derivative_relative_error=float(
                      abs((measured - predicted) / predicted)),
                  ideal_distinct_count=good['max_pairwise_distinct_count'],
                  identical_effective_rank=bad['numerical_rank_at_5percent'],
                  geometry_cylinders=len(rows),
                  tests=[
                      'syntax', 'objective derivative', 'spectral degeneracy rejection',
                      'backward source modal decomposition', 'receiver power normalization',
                      'checkpoint geometry', 'full-pixel power partition',
                      '85% reference diagnostic (not an acceptance gate)'
                  ])
    save_json(ROOT / 'preflight_check.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    run()
