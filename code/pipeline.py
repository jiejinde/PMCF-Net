"""Postprocessing and cache management for the hybrid loop."""
import numpy as np
from pathlib import Path
from runtime import CODE, ROOT
from common import WAVES, read_json, save_json
import shutil
import hashlib


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plot_safely(directory):
    from report import render
    from power_budget import render as render_budget
    # Reporting failure must not cancel a completed Maxwell calculation.
    try:
        render(directory)
        render_budget(directory)
    except Exception as exc:
        import traceback
        save_json(
            Path(directory) / 'plot_error.json', dict(error=str(exc), traceback=traceback.format_exc()))
        print('Plot warning: ' + str(exc), flush=True)


def full_pixel_audit(directory):
    from report import audit
    with np.load(Path(directory) / 'power_budget.npz') as data:
        result = audit(data['full_pixel_efficiency'], data['wavelength_nm'])
    save_json(Path(directory) / 'full_pixel_spectral_audit.json', result)
    return result


def prune_working_fields(directory):
    # Remove only known regenerable large files created by this campaign,
    # after another accepted anchor exists. Only intermediate simulation caches may be pruned.
    directory = Path(directory).resolve()
    if (ROOT / 'hybrid').resolve() not in directory.parents:
        raise ValueError('Refusing to prune outside the working campaign')
    if directory == ROOT / 'initial':
        return  # preserve the already delivered baseline for direct comparison
    removed = []
    for name in ['device.fsp', 'adjoint.fsp', 'design_volume.npz', 'layout.fsp'
                 ] + [f'volume_E_{int(w)}.npy' for w in WAVES]:
        if (directory / name).exists():
            removed.append(name)
        (directory / name).unlink(missing_ok=True)
    save_json(
        directory / 'cache_cleanup.json',
        dict(removed=removed,
             regenerable=True,
             preserved='checkpoint, spectra, geometry, solver reports, source/gradient checks'))


def package(state=None):
    from report import render
    from power_budget import ensure, render as render_budget
    state = state or read_json(ROOT / 'campaign.json')
    anchor = Path(state['anchor'])
    out = ROOT / 'result'
    out.mkdir(exist_ok=True)
    ensure(anchor)
    for src, dst in [('device.fsp', 'Multispectral_full_FDTD.fsp'), ('layout.fsp', 'layout.fsp'),
                     ('cylinders.csv', 'structure_cylinders.csv'), ('spectra.npz', 'spectra.npz'),
                     ('config.json', 'simulation_config.json'), ('report.json', 'solver_report.json'),
                     ('device_focal.npz', 'focal_fields_400_700nm.npz'),
                     ('power_budget.npz', 'power_budget.npz'),
                     ('power_budget.json', 'power_budget.json'),
                     ('full_pixel_spectra.csv', 'full_pixel_spectra.csv')]:
        shutil.copy2(anchor / src, out / dst)
    checkpoint = read_json(anchor / 'config.json')['checkpoint']
    shutil.copy2(checkpoint, out / 'optimized_structure.pt')
    render(anchor, out)
    audit = render_budget(out)
    state['delivered_anchor'] = str(anchor)
    state['stop_reason'] = state['status']
    state['status'] = 'TARGET_CRITERIA_MET' if audit['meets_10_distinct_criterion'] and audit[
        'all_10_target_peak_classes_matched'] else 'BEST_AVAILABLE_NOT_YET_TARGET_COMPLIANT'
    save_json(ROOT / 'campaign.json', state)
    save_json(
        out / 'provenance.json',
        dict(anchor=str(anchor),
             status=state['status'],
             history=state['history'],
             original_code=str(CODE),
             original_weights_unchanged=True))
