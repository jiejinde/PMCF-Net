"""Ten-band coefficient and five-cell coupling corrections; networks frozen."""
import numpy as np
import torch
from pathlib import Path
from runtime import ROOT, WEIGHTS
from common import CELL_SIDE, WAVES, save_json
from preopt import Surrogate
from fields import features, field_features
import torch.nn.functional as F
import hashlib
import os

CALIBRATION = ROOT / 'cell_calibration'
COEFFICIENTS = Path(os.environ.get('PMCF_COEFFICIENTS', WEIGHTS / 'coefficients.pt')).resolve()


def weight_hashes(net):
    return {
        str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest()
        for p in [net.model.pmcf_weight_path, net.model.t_phase_calibration_weight_path]
    }


def fit_cell_coefficients(source):
    import h5py
    CALIBRATION.mkdir(parents=True, exist_ok=True)
    net = Surrogate(chunk=8)
    before = weight_hashes(net)
    source = Path(source).resolve()
    with h5py.File(source) as f:
        waves = f['wavelengths'][:].ravel()
        if waves.max() < 1.:
            waves = waves * 1e9
        if not np.allclose(waves, WAVES, atol=1e-4):
            raise ValueError('RCWA wavelengths do not match ten design bands')
        eps = f['eps'][:]
        target = f['Ex_real'][:] + 1j * f['Ex_imag'][:]
    target = F.adaptive_avg_pool2d(torch.from_numpy(
        target.real), 7).numpy() + 1j * F.adaptive_avg_pool2d(torch.from_numpy(target.imag), 7).numpy()
    if len(eps) != 300 or eps.shape[1:] != (64,64) or target.shape != (300,10,7,7):
        raise ValueError("Expected 300 density maps and the corresponding ten complex fields")
    predictions = []
    phi = []
    with torch.no_grad():
        for i in range(0, len(eps), 8):
            e = torch.tensor(eps[i:i + 8, None], device='cuda')
            b = len(e)
            eb = e[:, None].expand(-1, 10, -1, -1, -1).reshape(-1, 1, 64, 64)
            lb = net.model.lambda_norms[None].expand(b, -1).reshape(-1, 1)
            _, field, *_ = net.model.pmcf(eb, lb, correction_scale=1.)
            t = net.model.project_field(field).reshape(b, 10) / 1.6981656363559128
            unit = net.model.t_phase_calibrator(e, torch.stack([t.real, t.imag], -1),
                                                net.model.lambda_norms[None, :, None].expand(b, -1, -1))
            pooled = F.adaptive_avg_pool2d(field, 7).reshape(b, 10, 2, 7, 7) / 1.6981656363559128
            fine = torch.complex(pooled[:, :, 0], pooled[:, :, 1]) * torch.complex(
                unit[..., 0], unit[..., 1])[:, :, None, None]
            predictions.append(fine.cpu().numpy())
            phi.append(features(e).cpu().numpy())
    p = np.fft.fft2(np.concatenate(predictions), axes=(-2, -1), norm='ortho')
    y = np.fft.fft2(target, axes=(-2, -1), norm='ortho')
    phi = np.concatenate(phi)
    train, val, test = np.split(np.random.RandomState(1919).permutation(len(eps)), [180, 240])
    error = lambda a, b: float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-15))
    best = None
    trials = []
    for count in [1, 6]:
        for ridge in [.001, .01, .1, 1.]:
            coeff = np.empty((10, 7, 7, count), complex)
            for w in range(10):
                for ix in range(7):
                    for iy in range(7):
                        a = p[train, w, ix, iy, None] * phi[train, :count]
                        gram = a.conj().T @ a
                        reg = max(float(np.trace(gram).real / count), 1e-6) * ridge
                        prior = np.zeros(count, complex)
                        prior[0] = 1
                        coeff[w, ix,
                              iy] = np.linalg.solve(gram + reg * np.eye(count),
                                                    a.conj().T @ y[train, w, ix, iy] + reg * prior)
            corrected = p * np.einsum('bk,whjk->bwhj', phi[:, :count], coeff)
            loss = error(corrected[val], y[val])
            trials.append(dict(features=count, ridge=ridge, validation_error=loss))
            if best is None or loss < best[0]:
                best = (loss, coeff, corrected, count, ridge)
    _, coeff, corrected, count, ridge = best
    applied = error(corrected[val], y[val]) < error(p[val], y[val])
    if not applied:
        coeff = np.ones((10, 7, 7, 1), complex)
        corrected = p
        count = 1
    report = dict(
        wavelengths_nm=WAVES.tolist(),
        source=str(source),
        networks_retrained=False,
        network_hashes=before,
        weights_unchanged=before == weight_hashes(net),
        features=count,
        ridge=ridge,
        correction_applied=applied,
        trials=trials,
        train_ids=train.tolist(),
        validation_ids=val.tolist(),
        test_ids=test.tolist(),
        original_validation_error=error(p[val], y[val]),
        corrected_validation_error=error(corrected[val], y[val]),
        original_test_error=error(p[test], y[test]),
        corrected_test_error=error(corrected[test], y[test]),
        scope=
        'Held out from coefficient fitting; underlying pretrained PMCF may have seen these RCWA structures.'
    )
    if not report['weights_unchanged']:
        raise RuntimeError('Network weights changed unexpectedly')
    torch.save(dict(coefficients=torch.tensor(coeff, dtype=torch.complex64)),
               CALIBRATION / 'coefficients.pt')
    save_json(CALIBRATION / 'report.json', report)
    print('Ten-band frozen-network coefficient calibration complete', flush=True)


class CalibratedSurrogate(Surrogate):
    def __init__(self, chunk=8, device="cuda"):
        super().__init__(chunk=chunk, device=device)
        # Small geometry differences require repeatable FP32 kernels for local VJPs.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        self.coefficients = torch.load(COEFFICIENTS, map_location=device,
                                       weights_only=True)['coefficients']

    def cells(self, z, temp):
        raw, aux = super().cells(z, temp)
        eps = (1 - aux['gate2'][:, None, None]
               ) * aux['eps_single'] + aux['gate2'][:, None, None] * aux['eps_double']
        phi = features(eps[:, None])[:, :self.coefficients.shape[-1]]
        coeff = torch.einsum('bk,whjk->bwhj', phi.to(self.coefficients.dtype), self.coefficients)
        return torch.fft.ifft2(torch.fft.fft2(raw, norm='ortho') * coeff, norm='ortho'), aux


def to_tiles(cells):
    return cells.permute(1, 0, 2, 3).reshape(len(WAVES), CELL_SIDE, CELL_SIDE, 7, 7)


class NeighborCorrection(torch.nn.Module):
    """Fit 46 local features while preserving unsupported modes."""
    def __init__(self, coefficients):
        super().__init__()
        self.register_buffer('coefficients', coefficients)

    def forward(self, t):
        f = field_features(t)
        residual = torch.einsum('wxyk,wkh->wxyh', f, self.coefficients).reshape_as(t)
        return torch.fft.ifft2(torch.fft.fft2(t, norm='ortho') + residual, norm='ortho')

    @classmethod
    def fit(cls, t, actual, out, previous=None):
        x = field_features(t).detach().cpu().numpy().reshape(10, -1, 46).astype(complex)
        raw = torch.fft.fft2(t, norm='ortho').detach().cpu().numpy().reshape(10, -1, 49)
        y = torch.fft.fft2(actual, norm='ortho').detach().cpu().numpy().reshape(10, -1, 49) - raw
        ii, jj = np.indices((CELL_SIDE, CELL_SIDE))
        block = ((ii // 4) + 3 * (jj // 4)) % 10
        train = np.flatnonzero(block.ravel() < 6)
        val = np.flatnonzero((block.ravel() >= 6) & (block.ravel() < 8))
        test = np.flatnonzero(block.ravel() >= 8)
        delta_x = delta_y = None
        if previous is not None:
            with np.load(previous) as prev:
                delta_x = x - prev['features']
                delta_y = y - prev['residual_targets']
        coefficients = []
        reports = []
        for w in range(10):
            scale = np.sqrt(np.mean(abs(x[w, train])**2, axis=0))
            scale = np.maximum(scale, 1e-5)
            a = x[w] / scale
            fit_a = a[train]
            fit_y = y[w, train]
            if delta_x is not None:
                fit_a = np.concatenate([fit_a, 2 * delta_x[w, train] / scale])
                fit_y = np.concatenate([fit_y, 2 * delta_y[w, train]])
            error = lambda c, ids: float(
                np.linalg.norm(a[ids] @ c - y[w, ids]) / max(np.linalg.norm(y[w, ids] + raw[w, ids]),
                                                             1e-15))
            best = (error(np.zeros((46, 49), complex), val), np.zeros((46, 49), complex), None)
            for ridge in [.001, .01, .1, 1., 10.]:
                gram = fit_a.conj().T @ fit_a
                reg = ridge * max(float(np.trace(gram).real / 46), 1e-8)
                c = np.linalg.solve(gram + reg * np.eye(46), fit_a.conj().T @ fit_y)
                loss = error(c, val)
                if loss < best[0]:
                    best = (loss, c, ridge)
            _, c, ridge = best
            coefficients.append(c / scale[:, None])
            reports.append(
                dict(wavelength_nm=float(WAVES[w]),
                     ridge=ridge,
                     original_validation_error=error(np.zeros_like(c), val),
                     validation_error=error(c, val),
                     test_error=error(c, test),
                     identity_fallback=ridge is None))
        coeff = torch.tensor(np.asarray(coefficients), device=t.device, dtype=t.dtype)
        save_json(
            out / 'neighbor_fit.json',
            dict(
                reports=reports,
                features=46,
                outputs=49,
                training_cells=len(train),
                validation_cells=len(val),
                test_cells=len(test),
                periodic_roll=True,
                uses_finite_change_pairs=previous is not None,
                scope='Spatial blocks of current anchor; not independent geometry validation',
                adaptation=
                'Same 5-cell/9-mode features, additive residual preserves unconstrained Fourier modes'))
        torch.save(dict(coefficients=coeff.cpu()), out / 'neighbor_coefficients.pt')
        np.savez_compressed(out / 'neighbor_training.npz', features=x, residual_targets=y)
        return cls(coeff)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='Optional refit on user-supplied RCWA fields')
    p.add_argument('hdf5', type=Path)
    torch.set_num_threads(4)
    fit_cell_coefficients(p.parse_args().hdf5)
