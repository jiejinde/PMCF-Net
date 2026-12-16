"""Separate total transmitted power, full-pixel power and central receiver power."""
import numpy as np
from pathlib import Path
from runtime import ROOT
from common import (
    FULL_WAVES, CENTERS, TARGETS, CHANNELS, NAMES, read_fields, efficiencies, read_json,
    save_json,
)
from fields import flux, grid_sample
import csv

TRANSMISSION_FLOOR = .85


def rectangle(d, values, xmin, xmax, ymin, ymax):
    # Integrate the piecewise bilinear interpolant on native monitor nodes plus
    # exact boundaries. Shared pixel edges then partition the period exactly.
    def nodes(axis, lo, hi):
        source = np.ravel(d[axis])
        if lo < source[0] - 1e-15 or hi > source[-1] + 1e-15:
            raise ValueError('Focal monitor does not cover the entire period')
        return np.r_[lo, source[(source > lo) & (source < hi)], hi]

    x = nodes('x', xmin, xmax)
    y = nodes('y', ymin, ymax)
    sampled = grid_sample(d, values, x, y)
    return np.trapz(np.trapz(sampled, y, axis=1), x, axis=0) / d['source_power']


def calculate(d):
    values = flux(d)
    total = rectangle(d, values, -8e-6, 8e-6, -8e-6, 8e-6)
    pixels = np.stack([
        rectangle(d, values, (cx - 2) * 1e-6, (cx + 2) * 1e-6, (cy - 2) * 1e-6, (cy + 2) * 1e-6)
        for cx, cy in CENTERS
    ],
                      axis=1)
    receivers = efficiencies(d)
    error = float(np.max(abs(pixels.sum(1) - total)))
    if error > 1e-8:
        raise RuntimeError(f'Power partition failed: {error}')
    return dict(wavelength_nm=299792458 / d['frequency'] * 1e9,
                total_transmission=total,
                full_pixel_efficiency=pixels,
                central_receiver_efficiency=receivers,
                power_partition_max_error=error)


def constraint(total, wavelengths=FULL_WAVES):
    total = np.asarray(total, dtype=float)
    wavelengths = np.asarray(wavelengths, dtype=float)
    return bool(total.shape == (31, ) and wavelengths.shape == (31, )
                and np.allclose(wavelengths, FULL_WAVES, atol=1e-5, rtol=0)
                and np.isfinite(total).all() and np.all(total >= TRANSMISSION_FLOOR))


def summarize(data):
    total = data['total_transmission']
    waves = data['wavelength_nm']
    return dict(normalization='sourceintensity(f) * 256 um^2; not normalized by transmitted power',
                total_transmission_min=float(total.min()),
                total_transmission_max=float(total.max()),
                total_transmission_mean=float(total.mean()),
                worst_wavelength_nm=float(waves[np.argmin(total)]),
                per_wavelength_floor=TRANSMISSION_FLOOR,
                total_transmission_passed=constraint(total, waves),
                failing_wavelengths_nm=waves[total < TRANSMISSION_FLOOR].tolist(),
                full_pixel_mean_all_channels_all_wavelengths=float(
                    data['full_pixel_efficiency'].mean()),
                central_receiver_mean_all_channels_all_wavelengths=float(
                    data['central_receiver_efficiency'].mean()),
                central_receivers_sum_mean=float(data['central_receiver_efficiency'].sum(1).mean()),
                transmitted_outside_central_receivers_mean=float(
                    (total - data['central_receiver_efficiency'].sum(1)).mean()),
                power_partition_max_error=float(data['power_partition_max_error']))


def write(directory, data):
    directory = Path(directory)
    np.savez(directory / 'power_budget.npz', **data)
    result = summarize(data)
    save_json(directory / 'power_budget.json', result)
    with (directory / 'full_pixel_spectra.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['wavelength_nm', 'total_transmission'] + NAMES)
        writer.writerows(
            np.column_stack(
                [data['wavelength_nm'], data['total_transmission'], data['full_pixel_efficiency']]))
    return data, result


def analyze(directory):
    return write(directory, calculate(read_fields(Path(directory) / 'device_focal.npz')))


def ensure(directory):
    directory = Path(directory)
    if (directory / 'power_budget.npz').exists():
        data = dict(np.load(directory / 'power_budget.npz'))
        result = summarize(data)
        save_json(directory / 'power_budget.json', result)
    else:
        data, result = analyze(directory)
    report = read_json(directory / 'report.json')
    report.update(result)
    save_json(directory / 'report.json', report)
    return report


def render(directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from report import audit
    directory = Path(directory)
    data = dict(np.load(directory / 'power_budget.npz'))
    waves = data['wavelength_nm']
    matrix = data['full_pixel_efficiency']
    total = data['total_transmission']
    audit_result = audit(matrix, waves)
    save_json(directory / 'full_pixel_spectral_audit.json', audit_result)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(waves, total * 100, lw=2, label='Full-period transmission')
    axes[0].axhline(85, color='red', ls='--', label='85% reference (diagnostic only)')
    axes[0].set(xlim=(400, 700),
                ylim=(0, 103),
                xlabel='Wavelength (nm)',
                ylabel='Incident-power fraction (%)')
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=.2)
    axes[1].plot(waves, matrix.mean(1), label='Mean full 4 x 4 um pixel', lw=2)
    axes[1].plot(waves,
                 data['central_receiver_efficiency'].mean(1),
                 label='Mean central 2 x 2 um receiver',
                 lw=2)
    axes[1].set(xlim=(400, 700),
                ylim=(0, .075),
                xlabel='Wavelength (nm)',
                ylabel='Fraction of full-period incident power')
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=.2)
    fig.suptitle('Actual FDTD power budget | same structure, different integration areas')
    fig.tight_layout(rect=(0, 0, 1, .93))
    for ext in ['png', 'svg', 'pdf']:
        fig.savefig(directory / f'power_budget.{ext}', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(4, 4, figsize=(13, 10), sharex=True, sharey=True)
    colors = plt.get_cmap('tab10')(np.arange(10))
    for q, ax in enumerate(axes.flat):
        ax.plot(waves, matrix[:, q], color=colors[CHANNELS[q]], lw=1.8, marker='o', ms=2)
        ax.axvline(TARGETS[q], ls='--', color='.5', lw=.7)
        ax.set_title(
            f'{NAMES[q]} | target {TARGETS[q]} nm | peak {waves[np.argmax(matrix[:,q])]:.0f} nm',
            fontsize=9)
        ax.set_xlim(400, 700)
        ax.grid(alpha=.2)
    fig.text(.5, .025, 'Wavelength (nm)', ha='center')
    fig.text(.015,
             .5,
             'Full 4 x 4 um pixel power / full-period incident power',
             va='center',
             rotation=90)
    fig.suptitle('Whole-device FDTD | full-pixel spectra | NOT the central 2 x 2 um receivers',
                 fontsize=12)
    fig.tight_layout(rect=(.035, .045, 1, .95))
    for ext in ['png', 'svg', 'pdf']:
        fig.savefig(directory / f'full_pixel_spectra.{ext}', dpi=180)
    plt.close(fig)
    return audit_result


if __name__ == '__main__':
    _, result = analyze(ROOT / 'initial')
    print(result, flush=True)
