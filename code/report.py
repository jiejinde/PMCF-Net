"""Only measured spectra and structure figures; no focal field figures."""
import numpy as np
from pathlib import Path
from common import WAVES, FULL_WAVES, CENTERS, TARGETS, CHANNELS, NAMES, save_json
import csv
import itertools
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.collections import PatchCollection


def audit(matrix, waves=FULL_WAVES):
    positive = np.maximum(matrix, 0)
    norm = positive / np.maximum(np.linalg.norm(positive, axis=0, keepdims=True), 1e-15)
    cosine = norm.T @ norm
    # Maximum clique of pairwise distinguishable channels. This is a stated
    # engineering criterion, not a universal physical definition of independence.
    selected = []
    for size in range(16, 0, -1):
        for subset in itertools.combinations(range(16), size):
            if all(cosine[i, j] < .90 for i, j in itertools.combinations(subset, 2)):
                selected = list(subset)
                break
        if selected:
            break
    sv = np.linalg.svd(norm, compute_uv=False)
    rank = int(np.sum(sv > sv[0] * .05)) if sv[0] > 0 else 0
    peaks = np.asarray(waves)[np.argmax(matrix, axis=0)]
    matched = abs(peaks - TARGETS) <= 10 + 1e-6  # include the exact +/-10 nm grid boundary
    classes = sum(bool(matched[TARGETS == wave].any()) for wave in WAVES)
    ids = [int(np.argmin(abs(np.asarray(waves) - w))) for w in WAVES]
    if not np.allclose(np.asarray(waves)[ids], WAVES, atol=1e-5):
        raise ValueError('Missing design samples')
    response = positive[ids].T
    response = response / np.maximum(np.linalg.norm(response, axis=0, keepdims=True), 1e-15)
    design_sv = np.linalg.svd(response, compute_uv=False)
    relative = float(design_sv[-1] / max(design_sv[0], 1e-15))
    return dict(
        peak_wavelength_nm=peaks.tolist(),
        target_wavelength_nm=TARGETS.tolist(),
        peak_within_10nm=matched.tolist(),
        matched_target_classes=classes,
        pairwise_cosine=cosine.tolist(),
        max_pairwise_distinct_count=len(selected),
        distinct_channel_names=[NAMES[i] for i in selected],
        cosine_threshold=.90,
        singular_values=sv.tolist(),
        numerical_rank_at_5percent=rank,
        ten_band_relative_smallest_singular_value=relative,
        ten_band_condition_number=float(1 / max(relative, 1e-15)),
        ten_band_singular_values=design_sv.tolist(),
        meets_10_distinct_criterion=bool(len(selected) >= 10 and rank >= 10 and relative >= .05),
        all_10_target_peak_classes_matched=bool(classes == 10),
        note=
        'Distinctness and singular-value thresholds are explicit engineering diagnostics; spectral rank is noise dependent.'
    )


def render(directory, out=None):
    directory = Path(directory)
    out = Path(out) if out else directory
    out.mkdir(parents=True, exist_ok=True)
    data = np.load(directory / 'power_budget.npz')
    waves = data['wavelength_nm']
    matrix = data['full_pixel_efficiency']
    result = audit(matrix, waves)
    save_json(out / 'spectral_audit.json', result)
    with (out / 'spectra_16_channels.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['wavelength_nm'] + NAMES)
        w.writerows(np.column_stack([waves, matrix]))
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 10,
        'svg.fonttype': 'none',
        'pdf.fonttype': 42
    })
    colors = plt.get_cmap('tab10')(np.arange(10))
    fig, axes = plt.subplots(4, 4, figsize=(13, 10), sharex=True, sharey=True)
    for q, ax in enumerate(axes.flat):
        ax.plot(waves, matrix[:, q], color=colors[CHANNELS[q]], lw=1.8, marker='o', ms=2)
        ax.axvline(TARGETS[q], ls='--', color='.5', lw=.7)
        ax.set_title(
            f'{NAMES[q]} | target {TARGETS[q]} nm | peak {result["peak_wavelength_nm"][q]:.0f} nm',
            fontsize=9)
        ax.set_xlim(400, 700)
        ax.grid(alpha=.2)
    fig.text(.5, .025, 'Wavelength (nm)', ha='center')
    fig.text(.015, .5, 'Full-pixel power / incident power over 16 x 16 um', va='center', rotation=90)
    stage = 'baseline, before adjoint refinement' if directory.name == 'initial' else directory.name
    fig.suptitle(f'Whole-device FDTD | 400:10:700 nm | {stage}', fontsize=13)
    fig.tight_layout(rect=(.035, .045, 1, .95))
    for ext in ['png', 'svg', 'pdf']:
        fig.savefig(out / f'spectra_16_channels.{ext}', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for q in range(16):
        ax.plot(waves,
                matrix[:, q],
                label=f'{NAMES[q]} ({TARGETS[q]} nm)',
                color=colors[CHANNELS[q]],
                ls='-' if q // 4 <= q % 4 else '--',
                lw=1.5)
    ax.set(xlabel='Wavelength (nm)', ylabel='Fraction of full-period incident power', xlim=(400, 700))
    ax.grid(alpha=.2)
    ax.legend(ncol=4, fontsize=8)
    for ext in ['png', 'svg', 'pdf']:
        fig.savefig(out / f'spectra_overlay.{ext}', dpi=180)
    plt.close(fig)
    rows = list(csv.DictReader((directory / 'cylinders.csv').open()))
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    patches = [
        Circle((float(r['x_nm']) * .001, float(r['y_nm']) * .001),
               float(r['diameter_nm']) * .0005) for r in rows
    ]
    axes[0].add_collection(PatchCollection(patches, facecolor='#245b8a', edgecolor='none'))
    axes[0].set_title(f'Si3N4 cylinders | {len(rows)} pillars | height 1.2 um')
    for q, (cx, cy) in enumerate(CENTERS):
        axes[1].add_patch(
            Rectangle((cx - 2, cy - 2), 4, 4, facecolor=colors[CHANNELS[q]], alpha=.25, edgecolor='.5'))
        axes[1].text(cx, cy, f'{NAMES[q]}\n{TARGETS[q]} nm', ha='center', va='center', fontsize=10)
    axes[1].set_title('Target map | 4 x 4 um pixels | focus z = 4.2 um')
    for ax in axes:
        ax.set(xlim=(-8, 8), ylim=(-8, 8), xlabel='x (um)', ylabel='y (um)', aspect='equal')
        ax.set_xticks([-8, -4, 0, 4, 8])
        ax.set_yticks([-8, -4, 0, 4, 8])
    for ext in ['png', 'svg', 'pdf']:
        fig.savefig(out / f'structure.{ext}', dpi=220)
    plt.close(fig)
    return result
