"""Offline checks of source isolation, unchanged objective, and restart control."""
import numpy as np
from pathlib import Path
from runtime import ROOT
from common import read_json, save_json
from adjoint_monochromatic import assert_axes, ValidationFailure, acceptance, reusable_attempt
import adjoint_monochromatic as mono
from unittest.mock import patch
from types import SimpleNamespace
import hybrid_campaign as campaign
import tempfile


def check_time_recovery(out):
    approximate = acceptance(1, .094, 1e-4, .001136)
    assert approximate['passed'] and approximate['provisional_time_truncation']
    assert not approximate['time_decay_passed'] and approximate['requires_converged_forward_validation']
    for status, error, threshold, residual in [(1, .1, 1e-4, .003), (1, .1, 1e-4, None),
                                               (2, .3, .002, .001), (2, float('nan'), .002, .001),
                                               (2, .1, .01, .001), (3, .1, .002, .001)]:
        assert not acceptance(status, error, threshold, residual)['passed']
    assert acceptance(2, .1, 1e-4, 1e-4)['time_decay_passed']
    assert acceptance(2, .1, .002, .002)['provisional_time_truncation']
    with tempfile.TemporaryDirectory(dir=out) as temporary:
        root = Path(temporary)
        attempt = root / 'attempt'
        attempt.mkdir()
        (attempt / 'adjoint.fsp').write_bytes(b'test')
        save_json(attempt / 'adjoint.engine.json', dict(exit_code=0))
        save_json(attempt / 'source_check.json', dict(context_id='correct'))
        save_json(attempt / 'validation_failed.json', dict(failure_kind='time_convergence'))
        assert reusable_attempt(attempt, 'correct') and not reusable_attempt(attempt, 'different')
        save_json(attempt / 'validation_failed.json', dict(failure_kind='source_profile'))
        assert not reusable_attempt(attempt, 'correct')

        # Exercise the real controller path: time-only failure -> longer solve
        # -> provisional field extraction -> full-gradient stage. No FDTD run.
        forward = root / 'forward'
        forward.mkdir()
        checkpoint = forward / 'z.pt'
        checkpoint.write_bytes(b'anchor')
        save_json(forward / 'config.json', dict(checkpoint=str(checkpoint)))
        d = dict(frequency=np.array([299792458 / 530e-9]), source_power=np.array([1.]))
        axes = {k: np.array([1.]) for k in ['x', 'y', 'z', 'f']}

        class Simulator:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

            def load(self, *a):
                pass

        def result(status, residual, time_fs, error=.1):
            return (dict(wavelength_nm=530,
                         status=status,
                         relative_error=error,
                         **acceptance(status, error, .002, residual),
                         simulation_time_fs=time_fs,
                         source_scale=[1., 0.],
                         material_eps=[4., 0.]), 1. + 0j)

        def extract(sim, directory, wave, scale):
            path = directory / f'volume_E_{wave}.npy'
            np.save(path, np.zeros((1, 1, 1, 3), complex))
            return path
        with patch.object(mono,'ROOT',root),patch.object(mono,'WAVES',np.array([530.])),\
             patch.object(mono,'source_data',return_value=(d,None,None,axes,dict(weights=[[1.]]))),\
             patch.object(mono,'FDTD',return_value=Simulator()),\
             patch.object(mono,'configure') as configure_mock,patch.object(mono,'solve') as solve_mock,\
             patch.object(mono,'checked_report',side_effect=[result(1,.004,1200),result(2,.0019,2400)]),\
             patch.object(mono,'extract_single',side_effect=extract),\
             patch.object(mono,'shape_gradient') as gradient_mock:
            mono.run(forward, root / 'result')
            assert [c.args[-1] for c in configure_mock.call_args_list] == [1200, 2400]
            assert solve_mock.call_count == 2 and gradient_mock.call_count == 1
            cert = read_json(root / 'result' / 'source_check.json')
            assert cert['passed'] and not cert['all_strict_time_decay_passed']
            assert cert['requires_converged_forward_validation']
        with patch.object(mono,'ROOT',root),patch.object(mono,'WAVES',np.array([530.])),\
             patch.object(mono,'source_data',return_value=(d,None,None,axes,dict(weights=[[1.]]))),\
             patch.object(mono,'FDTD',return_value=Simulator()),\
             patch.object(mono,'configure'),patch.object(mono,'solve'),\
             patch.object(mono,'checked_report',return_value=result(2,.0019,1200,.3)),\
             patch.object(mono,'extract_single') as extract_mock,patch.object(mono,'shape_gradient') as gradient_mock:
            try:
                mono.run(forward, root / 'bad_source')
            except ValidationFailure:
                pass
            else:
                raise AssertionError('Invalid source accepted under relaxed time cutoff')
            assert extract_mock.call_count == 0 and gradient_mock.call_count == 0


def run():
    out = ROOT / 'hybrid' / 'checks' / 'recovery'
    out.mkdir(parents=True, exist_ok=True)
    assert_axes(np.array([0., 1.]), np.array([0., 1.]), 'test')
    try:
        assert_axes(np.array([0., 1.1]), np.array([0., 1.]), 'test')
    except ValidationFailure:
        pass
    else:
        raise AssertionError('Invalid grid accepted')
    save_json(out / 'run_status.json', dict(stage='TEST_STAGE'))
    with patch.object(campaign,'WORK',out),patch.object(campaign,'ROOT',out),\
         patch.object(campaign,'stop_requested',return_value=False),\
         patch.object(campaign.time,'sleep'):
        with patch.object(campaign.subprocess,
                          'run',
                          side_effect=[SimpleNamespace(returncode=1),
                                       SimpleNamespace(returncode=0)]) as child:
            campaign.child('dummy.py')
            assert child.call_count == 2
        with patch.object(campaign.subprocess, 'run',
                          return_value=SimpleNamespace(returncode=1)) as child:
            try:
                campaign.child('dummy.py')
            except campaign.NeedsAttention:
                pass
            else:
                raise AssertionError('Three failed attempts not surfaced')
            assert child.call_count == 3
        with patch.object(campaign.subprocess, 'run',
                          return_value=SimpleNamespace(returncode=20)) as child:
            try:
                campaign.child('dummy.py')
            except campaign.NeedsAttention:
                pass
            else:
                raise AssertionError('Physical validation bypassed')
            assert child.call_count == 1
    check_time_recovery(out)


if __name__ == '__main__':
    from contextlib import redirect_stdout
    import io
    with redirect_stdout(io.StringIO()):
        run()
    print("Offline adjoint validation, time extension, retry and rejection checks passed.")
