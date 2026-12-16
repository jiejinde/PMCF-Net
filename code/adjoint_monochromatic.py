"""Resumable single-profile adjoints; the objective and shape kernel are shared."""
import sys
import numpy as np
import torch
from pathlib import Path
from runtime import ROOT
from common import WAVES, read_json, save_json
from adjoint import source_data, incoming_modes, shape_gradient
from fields import grid_sample
from solver_runner import solve
from volume import extract_single
from runtime import FDTD
import argparse
import hashlib
import time
import os
import shutil
import re

METHOD = 'independent_single_profile_focused_pulse_v2'
ACCEPTANCE_POLICY = 'provisional_adjoint_2e-3_v1'
ADJOINT_SHUTOFF = 2e-3
TIME_LIMITS_FS = (1200, 2400, 4800)


class ValidationFailure(RuntimeError):
    pass


def progress(out, stage, **details):
    record = dict(stage=stage, pid=os.getpid(), updated_unix=time.time(), method=METHOD, **details)
    save_json(out / 'progress.json', record)
    print(record, flush=True)


def assert_axes(actual, expected, label):
    if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=0, atol=1e-14):
        raise ValidationFailure('Forward/adjoint grid mismatch: ' + label)


def residual_energy(attempt):
    path = Path(attempt) / 'adjoint.engine.log'
    if not path.exists():
        return None
    matches = re.findall(r'Auto Shutoff:\s*([0-9.eE+-]+)', path.read_text(errors='replace'))
    return float(matches[-1]) if matches else None


def acceptance(solver_status, error, configured_shutoff, residual):
    """Accept an approximate proposal derivative, never certify final spectra."""
    source = bool(np.isfinite(error) and error < .25)
    strict = bool(solver_status == 2 and 0 < configured_shutoff <= 1e-4)
    time_ok = bool((solver_status == 2 and 0 < configured_shutoff <= ADJOINT_SHUTOFF)
                   or (solver_status == 1 and residual is not None and np.isfinite(residual)
                       and 0 <= residual <= ADJOINT_SHUTOFF))
    return dict(passed=bool(source and time_ok),
                source_profile_passed=source,
                time_decay_passed=strict,
                time_acceptance_passed=time_ok,
                acceptance_policy=ACCEPTANCE_POLICY,
                accepted_for='provisional_gradient_only',
                provisional_time_truncation=bool(time_ok and not strict),
                accepted_residual_limit=ADJOINT_SHUTOFF,
                configured_shutoff=configured_shutoff,
                last_logged_residual_energy=residual,
                requires_converged_forward_validation=True)


def reusable_attempt(attempt, signature):
    if not attempt or not (attempt / 'adjoint.engine.json').exists() or not (attempt /
                                                                             'adjoint.fsp').exists():
        return False
    if read_json(attempt / 'adjoint.engine.json').get('exit_code') != 0:
        return False
    # New attempts have a launch signature even if extraction was interrupted.
    # Legacy v2 attempts carry the same signature in their source report.
    record_path = attempt / 'attempt_config.json'
    if not record_path.exists():
        record_path = attempt / 'source_check.json'
    if not record_path.exists() or read_json(record_path).get('context_id') != signature:
        return False
    failure = attempt / 'validation_failed.json'
    if failure.exists() and read_json(failure).get('failure_kind') != 'time_convergence':
        return False
    return True


def checked_report(sim, d, E, H, axes, iw, directory, attempt):
    f = float(d['frequency'][iw])
    wave = float(WAVES[iw])
    solver_status = int(np.ravel(sim.getresult('FDTD', 'status'))[0])
    for axis in ['x', 'y', 'z']:
        assert_axes(np.ravel(sim.getdata('design_volume', axis)), axes[axis], axis)
    frequencies = np.ravel(sim.getdata('design_volume', 'f'))
    if len(frequencies) != 1 or not np.isclose(frequencies[0], f, rtol=1e-10):
        raise ValidationFailure('Incorrect monitor frequency')
    with np.load(directory / 'mesh_axes.npz') as mesh:
        for axis in ['x', 'y', 'z']:
            assert_axes(np.ravel(sim.getresult('FDTD', axis)), mesh[axis], 'full ' + axis)
    pe = sim.getresult('incoming_probe', 'E')
    ph = sim.getresult('incoming_probe', 'H')
    for probe in [pe, ph]:
        if np.ravel(probe['f']).size != 1 or not np.isclose(np.ravel(probe['f'])[0], f, rtol=1e-10):
            raise ValidationFailure('Incorrect incoming-probe frequency')
    n = complex(
        np.ravel(sim.getfdtdindex('SiO2 (Glass) - Palik', f, 299792458 / 700e-9,
                                  299792458 / 400e-9))[0]).real
    eps = complex(
        np.ravel(
            sim.getfdtdindex('Si3N4 (Silicon Nitride) - Phillip', f, 299792458 / 700e-9,
                             299792458 / 400e-9))[0])**2
    x = (np.arange(320) - 159.5) * .05e-6
    probe = dict(x=np.ravel(pe['x']), y=np.ravel(pe['y']))
    obsE = grid_sample(probe, np.asarray(pe['E']).reshape(len(probe['x']), len(probe['y']), 3), x, x)
    obsH = grid_sample(probe, np.asarray(ph['H']).reshape(len(probe['x']), len(probe['y']), 3), x, x)
    wantedE = grid_sample(d, E[:, :, 0, iw, :], x, x)
    wantedH = -grid_sample(d, H[:, :, 0, iw, :], x, x)
    observed, valid, kz = incoming_modes(obsE, obsH, n, 299792458 / f)
    wanted, _, _ = incoming_modes(wantedE, wantedH, n, 299792458 / f)
    observed *= np.exp(-1j * kz * (4.2e-6 - float(np.ravel(pe['z'])[0])))[..., None]
    a = observed[valid]
    b = wanted[valid]
    if np.linalg.norm(a) < 1e-14 or np.linalg.norm(b) < 1e-14:
        raise ValidationFailure('Degenerate reciprocal source')
    scale = np.vdot(a, b) / np.vdot(a, a)
    error = float(np.linalg.norm(scale * a - b) / np.linalg.norm(b))
    report = dict(wavelength_nm=wave,
                  status=solver_status,
                  relative_error=error,
                  tolerance=.25,
                  **acceptance(solver_status, error, float(sim.getnamed('FDTD', 'auto shutoff min')),
                               residual_energy(attempt)),
                  simulation_time_fs=float(sim.getnamed('FDTD', 'simulation time')) * 1e15,
                  source_scale=[float(scale.real), float(scale.imag)],
                  material_eps=[float(eps.real), float(eps.imag)],
                  complete_mesh_matches=True,
                  frequency_dependent_profile=False)
    return report, scale


def configure(sim, d, E, H, iw, directory, attempt, time_limit_fs=1200):
    f = float(d['frequency'][iw])
    sim.load(str(directory / 'layout.fsp'))
    sim.cd(str(attempt))
    sim.eval('redrawoff;')
    sim.setnamed('source', 'enabled', False)
    sim.setnamed('focal', 'enabled', False)
    if sim.getnamednumber('near'):
        sim.setnamed('near', 'enabled', False)
    # Preserve the forward grid, material fit and boundaries. Only the
    # provisional adjoint has a relaxed time cutoff, used for proposal generation only.
    for prop, val in [('override simulation bandwidth for mesh generation', True),
                      ('mesh wavelength min', 400e-9), ('mesh wavelength max', 700e-9),
                      ('set simulation bandwidth', True), ('simulation wavelength min', 400e-9),
                      ('simulation wavelength max', 700e-9), ('simulation time', time_limit_fs * 1e-15),
                      ('auto shutoff min', ADJOINT_SHUTOFF)]:
        sim.setnamed('FDTD', prop, val)
    sim.setglobalmonitor('sample spacing', 'custom')
    sim.setglobalmonitor('custom frequency samples', np.array([f]))
    sim.setnamed('design_volume', 'sample spacing', 'custom')
    sim.setnamed('design_volume', 'custom frequency samples', np.array([f]))
    sim.addimportedsource()
    sim.set('name', 'router_adjoint')
    sim.set('injection axis', 'z')
    sim.set('direction', 'Backward')
    for key in ['x', 'y']:
        sim.putv('a' + key, d[key])
    sim.putv('az', np.array([4.2e-6]))
    sim.putv('af', np.array([f]))
    sim.putv('aE', E[:, :, :, iw:iw + 1, :])
    sim.putv('aH', H[:, :, :, iw:iw + 1, :])
    sim.eval(
        '''EM=rectilineardataset("single-frequency reciprocal",ax,ay,az);EM.addparameter("lambda",c/af,"f",af);
    EM.addattribute("E",pinch(aE,5,1),pinch(aE,5,2),pinch(aE,5,3));
    EM.addattribute("H",pinch(aH,5,1),pinch(aH,5,2),pinch(aH,5,3));select("router_adjoint");importdataset(EM);'''
    )
    sim.set('z', 4.2e-6)
    sim.set('frequency dependent profile', False)
    # Only this frequency contributes to this solve. The former 2.65 fs
    # broadband pulse also excited unrelated modes and had DC removal off.
    # Use a frequency-centred Gaussian pulse, without changing the FDTD grid,
    # material fit or physical source E/H at the target.
    sim.set('override global source settings', True)
    sim.set('set time domain', True)
    sim.set('pulse type', 'standard')
    sim.set('frequency', f)
    sim.set('pulselength', 30e-15)
    sim.set('offset', 90e-15)
    sim.set('eliminate dc', True)
    if bool(sim.get('frequency dependent profile')):
        raise ValidationFailure('Frequency interpolation still enabled')
    pulse = {
        k: sim.get(k)
        for k in [
            'frequency', 'pulselength', 'offset', 'eliminate dc', 'pulse type',
            'frequency dependent profile'
        ]
    }
    if not np.isclose(float(pulse['frequency']), f, rtol=1e-10) or not bool(pulse['eliminate dc']):
        raise ValidationFailure('Incorrect single-frequency pulse settings')
    save_json(attempt / 'source_pulse.json', pulse)
    sim.addpower()
    for prop, val in [('name', 'incoming_probe'), ('monitor type', 7), ('x span', 16e-6),
                      ('y span', 16e-6), ('z', 4.05e-6),
                      ('spatial interpolation', 'specified position')]:
        sim.set(prop, val)
    sim.setresource('FDTD', 1, 'threads', '8')


def run(directory, out):
    directory = Path(directory).resolve()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    d, E, H, axes, configuration = source_data(directory)
    checkpoint = Path(read_json(directory / 'config.json')['checkpoint'])
    signature = hashlib.sha256(checkpoint.read_bytes() +
                               np.asarray(configuration['weights'], dtype='<f8').tobytes() +
                               METHOD.encode()).hexdigest()
    configuration.update(method=METHOD,
                         context_id=signature,
                         checkpoint=str(checkpoint),
                         checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                         independent_solves_per_round=10,
                         material_and_mesh_band_nm=[400, 700],
                         pulse_fwhm_fs=30,
                         pulse_offset_fs=90,
                         eliminate_dc=True,
                         frequency_dependent_profile=False,
                         acceptance_policy=ACCEPTANCE_POLICY,
                         adjoint_shutoff=ADJOINT_SHUTOFF,
                         automatic_time_limits_fs=list(TIME_LIMITS_FS),
                         gradient_is_provisional=True,
                         forward_validation_shutoff=1e-4)
    save_json(out / 'config.json', configuration)
    save_json(
        out / 'source_check.json',
        dict(method=METHOD,
             context_id=signature,
             passed=False,
             partial=True,
             pending=True,
             reports=[],
             note='See mono wavelength reports for previous attempts'))
    completed = {}
    # Check the previously worst wavelength first, so a faulty replacement
    # source is detected before investing in the remaining nine solves.
    order = [int(np.where(WAVES == 530)[0][0])] + [i for i, w in enumerate(WAVES) if w != 530]
    for iw in order:
        wave = int(WAVES[iw])
        work = out / 'mono' / str(wave)
        work.mkdir(parents=True, exist_ok=True)
        done = work / 'complete.json'
        volume = out / f'volume_E_{wave}.npy'
        if done.exists():
            record = read_json(done)
            if record['context_id'] != signature:
                raise ValidationFailure('Cached wave belongs to another anchor')
            if record['passed'] and record.get(
                    'acceptance_policy') == ACCEPTANCE_POLICY and volume.exists() and volume.stat(
                    ).st_size == record['volume_bytes']:
                completed[wave] = record
                continue
        if (ROOT / 'hybrid' / 'STOP_AFTER_CURRENT').exists():
            raise InterruptedError('Stop requested at wavelength boundary')
        if shutil.disk_usage(out).free < 8 * 1024**3:
            raise RuntimeError('Need 8 GiB free for a single-profile adjoint')
        attempts = sorted(p for p in work.glob('attempt_*') if p.is_dir())
        # An engine-complete but not yet extracted solve can be read again.
        previous = attempts[-1] if attempts else None
        reuse = reusable_attempt(previous, signature)
        attempt = previous if reuse else work / f'attempt_{len(attempts)+1:02d}'
        attempt.mkdir(exist_ok=True)
        time_limit_fs = TIME_LIMITS_FS[0]
        if previous and (previous / 'attempt_config.json').exists():
            time_limit_fs = max(time_limit_fs,
                                read_json(previous / 'attempt_config.json')['time_limit_fs'])
        while True:
            if shutil.disk_usage(out).free < 8 * 1024**3:
                raise RuntimeError('Need 8 GiB free for a single-profile adjoint')
            progress(out,
                     'SINGLE_PROFILE_ADJOINT',
                     wavelength_nm=wave,
                     completed_wavelengths_nm=sorted(completed),
                     total_wavelengths=10,
                     directory=str(attempt),
                     reuse_completed_solve=reuse,
                     adjoint_shutoff=ADJOINT_SHUTOFF,
                     time_limit_fs=time_limit_fs)
            started = time.time()
            with FDTD(hide=True) as sim:
                if reuse:
                    sim.load(str(attempt / 'adjoint.fsp'))
                else:
                    save_json(
                        attempt / 'attempt_config.json',
                        dict(context_id=signature,
                             time_limit_fs=time_limit_fs,
                             adjoint_shutoff=ADJOINT_SHUTOFF,
                             acceptance_policy=ACCEPTANCE_POLICY))
                    configure(sim, d, E, H, iw, directory, attempt, time_limit_fs)
                    solve(sim, attempt / 'adjoint.fsp')
                report, scale = checked_report(sim, d, E, H, axes, iw, directory, attempt)
                report.update(context_id=signature, seconds=time.time() - started, attempt=str(attempt))
                prior = attempt / 'source_check.json'
                if prior.exists() and not (attempt / 'source_check_before_relaxation.json').exists():
                    shutil.copy2(prior, attempt / 'source_check_before_relaxation.json')
                save_json(prior, report)
                if report['passed']:
                    path = extract_single(sim, out, wave, scale)
                    if (attempt / 'validation_failed.json').exists():
                        save_json(
                            attempt / 'validation_recovered.json',
                            dict(acceptance_policy=ACCEPTANCE_POLICY,
                                 previous_failure_retained=True,
                                 new_report='source_check.json',
                                 updated_unix=time.time()))
                    break
                report['failure_kind'] = 'source_profile' if not report[
                    'source_profile_passed'] else 'time_convergence'
                save_json(attempt / 'validation_failed.json', report)
            # Time truncation is a recoverable numerical condition, not an
            # immediate campaign failure. Recompute only this wavelength.
            longer = [t for t in TIME_LIMITS_FS if t > report['simulation_time_fs'] + 1]
            if report['status'] == 1 and not report['time_acceptance_passed'] and longer:
                time_limit_fs = longer[0]
                progress(out,
                         'AUTOMATIC_TIME_EXTENSION',
                         wavelength_nm=wave,
                         completed_wavelengths_nm=sorted(completed),
                         previous_residual=report['last_logged_residual_energy'],
                         next_time_limit_fs=time_limit_fs)
                if (ROOT / 'hybrid' / 'STOP_AFTER_CURRENT').exists():
                    raise InterruptedError('Stop requested before extended solve')
                attempts = sorted(p for p in work.glob('attempt_*') if p.is_dir())
                attempt = work / f'attempt_{len(attempts)+1:02d}'
                attempt.mkdir()
                reuse = False
                continue
            save_json(
                out / 'source_check.json',
                dict(method=METHOD,
                     passed=False,
                     partial=True,
                     reports=[completed[w] for w in sorted(completed)] + [report],
                     failure_kind=report['failure_kind']))
            progress(out,
                     'VALIDATION_NEEDS_ATTENTION',
                     wavelength_nm=wave,
                     completed_wavelengths_nm=sorted(completed),
                     failure_kind=report['failure_kind'])
            raise ValidationFailure(
                f'Single-profile {wave} nm {report["failure_kind"]} check failed: {report}')
        report.update(volume_bytes=path.stat().st_size, volume=str(path))
        save_json(done, report)
        completed[wave] = report
        save_json(
            out / 'source_check.json',
            dict(method=METHOD,
                 passed=False,
                 partial=True,
                 reports=[completed[w] for w in sorted(completed)],
                 remaining_wavelengths_nm=[int(w) for w in WAVES if int(w) not in completed]))
        progress(out,
                 'WAVELENGTH_READY_FOR_PROVISIONAL_GRADIENT',
                 wavelength_nm=wave,
                 relative_error=report['relative_error'],
                 completed_wavelengths_nm=sorted(completed),
                 total_wavelengths=10,
                 provisional_time_truncation=report['provisional_time_truncation'])
    reports = [completed[int(w)] for w in WAVES]
    np.savez(out / 'volume_axes.npz', **axes)
    np.savez(out / 'normalization.npz',
             frequency=d['frequency'],
             pin=d['source_power'],
             material_eps=np.array([complex(*r['material_eps']) for r in reports]))
    save_json(
        out / 'source_check.json',
        dict(method=METHOD,
             passed=True,
             partial=False,
             reports=reports,
             acceptance_policy=ACCEPTANCE_POLICY,
             solver_statuses=[r['status'] for r in reports],
             all_strict_time_decay_passed=all(r['time_decay_passed'] for r in reports),
             provisional_wavelengths_nm=[
                 r['wavelength_nm'] for r in reports if r['provisional_time_truncation']
             ],
             requires_converged_forward_validation=True))
    save_json(
        out / 'volume_manifest.json',
        dict(wavelengths_nm=WAVES.tolist(),
             shape=[len(axes[k]) for k in ['x', 'y', 'z']] + [3],
             files=[f'volume_E_{int(w)}.npy' for w in WAVES],
             ordering='ascending wavelength',
             complete=True,
             context_id=signature))
    progress(out, 'SHAPE_GRADIENT', completed_wavelengths_nm=WAVES.tolist(), total_wavelengths=10)
    shape_gradient(directory, out)
    progress(out, 'ADJOINT_COMPLETE', completed_wavelengths_nm=WAVES.tolist(), total_wavelengths=10)


if __name__ == '__main__':
    torch.set_num_threads(4)
    p = argparse.ArgumentParser()
    p.add_argument('--forward', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    try:
        run(args.forward, args.out)
    except ValidationFailure as error:
        save_json(
            Path(args.out) / 'validation_failure.json', dict(error=str(error),
                                                             updated_unix=time.time()))
        print(str(error), flush=True)
        sys.exit(20)
