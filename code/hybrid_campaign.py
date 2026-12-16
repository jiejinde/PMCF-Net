"""PMCF/near-field/adjoint corrected outer loop. No pure-adjoint fallback."""
import runtime
import torch
from pathlib import Path
from runtime import CODE, ROOT
from common import OBJECTIVE_VERSION, geometry, read_json, save_json
import argparse
import subprocess
import time
import os
import shutil

WORK = ROOT / 'hybrid'
ADOPT_ADJOINT_PID = None


class NeedsAttention(RuntimeError):
    pass


class NoProposal(RuntimeError):
    pass


def status(stage, **details):
    result = dict(details)
    result.update(stage=stage,
                  mode='PMCF_ADJOINT_HYBRID',
                  pid=os.getpid(),
                  updated_unix=time.time(),
                  objective_version=OBJECTIVE_VERSION)
    save_json(WORK / 'run_status.json', result)
    save_json(ROOT / 'run_status.json', result)
    print(result, flush=True)


def child(script, *args):
    global ADOPT_ADJOINT_PID
    command = [str(runtime.PYTHON), '-B', str(CODE / script), *map(str, args)]
    stage = read_json(WORK / 'run_status.json')
    for attempt in range(1, 4):
        if stop_requested():
            raise InterruptedError('User stop flag is present')
        if ADOPT_ADJOINT_PID is not None and script == 'adjoint_monochromatic.py':
            import psutil
            from types import SimpleNamespace
            existing = psutil.Process(ADOPT_ADJOINT_PID)
            actual = existing.cmdline()
            if [s.lower() for s in actual] != [s.lower() for s in command]:
                raise NeedsAttention('Existing stage PID does not match the intended command')
            details = {
                k: v
                for k, v in stage.items()
                if k not in ['stage', 'mode', 'pid', 'updated_unix', 'objective_version']
            }
            details.update(adopted_stage_pid=ADOPT_ADJOINT_PID, solver_uninterrupted=True)
            status(stage['stage'], **details)
            ADOPT_ADJOINT_PID = None
            while True:
                try:
                    code = existing.wait(timeout=1)
                    break
                except psutil.TimeoutExpired:
                    pass
            result = SimpleNamespace(returncode=code)
        else:
            result = subprocess.run(command, cwd=ROOT)
        if result.returncode == 0:
            return
        if result.returncode == 21:
            raise NoProposal(script + ' produced no feasible mixed proposal')
        record = dict(script=script,
                      args=list(map(str, args)),
                      exit_code=result.returncode,
                      attempt=attempt,
                      updated_unix=time.time())
        with (WORK / 'recovery_history.jsonl').open('a', encoding='utf-8') as log:
            import json
            log.write(json.dumps(record, ensure_ascii=False) + '\n')
        if result.returncode == 20:
            raise NeedsAttention('Physical validation failed; see wavelength validation report: ' +
                                 script)
        if attempt == 3:
            raise NeedsAttention('Stage failed after three attempts: ' + script)
        status('RETRY_WAIT', failed_stage=stage['stage'], retry_in_seconds=60, **record)
        for _ in range(60):
            if stop_requested():
                raise InterruptedError('User stop flag is present')
            time.sleep(1)
        details = {
            k: v
            for k, v in stage.items()
            if k not in ['stage', 'mode', 'pid', 'updated_unix', 'objective_version']
        }
        details['retry_attempt'] = attempt + 1
        status(stage['stage'], **details)


def stop_requested():
    return (WORK / 'STOP_AFTER_CURRENT').exists()


def wait_near(pid):
    import psutil
    anchor = ROOT / 'initial'
    if (anchor / 'device_near.npz').exists():
        return
    if not pid:
        child('hybrid_near.py')
        return
    status('NEAR_FIELD_MEASUREMENT', helper_pid=pid)
    while not (anchor / 'device_near.npz').exists():
        if stop_requested():
            raise RuntimeError('Stop requested while waiting for near measurement')
        try:
            process = psutil.Process(pid)
            if not any(str(CODE / 'hybrid_near.py').lower() == s.lower() for s in process.cmdline()):
                raise RuntimeError('Near-measurement PID was reused')
        except psutil.NoSuchProcess:
            if (anchor / 'device_near.npz').exists():
                return
            raise RuntimeError(
                'Near-field helper exited without validated data; inspect hybrid_near.stderr.log')
        time.sleep(10)


def score(directory):
    report = read_json(Path(directory) / 'report.json')
    if report['objective_version'] != OBJECTIVE_VERSION:
        raise RuntimeError('Incorrect objective version')
    return report


def prune_hybrid(directory):
    from pipeline import prune_working_fields
    directory = Path(directory).resolve()
    if directory == ROOT / 'initial':
        return
    if WORK.resolve() not in directory.parents:
        raise ValueError('Not a hybrid working directory')
    prune_working_fields(directory)
    report = read_json(directory / 'cache_cleanup.json')
    for name in ['device_focal.npz', 'device_near.npz']:
        path = directory / name
        if path.exists():
            path.unlink()
            report['removed'].append(name)
    for path in (directory / 'mono').glob('*/attempt_*/adjoint.fsp'):
        if directory not in path.resolve().parents:
            raise ValueError('Unexpected mono cache path')
        path.unlink()
        report['removed'].append(str(path.relative_to(directory)))
    save_json(directory / 'cache_cleanup.json', report)


def backtrack(proposal, reference, out, factor):
    proposed = torch.load(proposal, map_location='cpu', weights_only=True)
    original = torch.load(reference, map_location='cpu', weights_only=True)
    z0 = original['latents']
    z = z0 + factor * (proposed['latents'] - z0)
    geometry(z)
    state = dict(proposed)
    state['latents'] = z
    state['backtrack_factor'] = factor
    torch.save(state, out)
    return z - z0


def run(rounds=4, steps=30, near_pid=None):
    from pipeline import plot_safely, full_pixel_audit, package
    WORK.mkdir(exist_ok=True, parents=True)
    statepath = WORK / 'campaign.json'
    if statepath.exists():
        state = read_json(statepath)
    else:
        state = dict(mode='PMCF_ADJOINT_HYBRID',
                     objective_version=OBJECTIVE_VERSION,
                     anchor=str(ROOT / 'initial'),
                     next_round=1,
                     round=0,
                     radius=.25,
                     history=[],
                     previous_neighbor=None,
                     status='STARTING',
                     inner_steps=steps,
                     round_limit=rounds)
        save_json(statepath, state)
    if state['mode'] != 'PMCF_ADJOINT_HYBRID':
        raise RuntimeError('Wrong campaign type')
    if state.get('objective_version') != OBJECTIVE_VERSION or state['inner_steps'] != steps:
        raise NeedsAttention('Run configuration changed. Choose a new PMCF_RUN_DIR.')
    state['round_limit'] = rounds
    wait_near(near_pid)
    if not (WORK / 'checks' / 'actual_anchor_check.json').exists():
        status('VERIFYING_NETWORK_AND_REAL_FIELD_ANCHOR')
        child('hybrid_checks.py', '--anchor', state['anchor'])
    if not read_json(WORK / 'checks' / 'actual_anchor_check.json')['passed']:
        raise RuntimeError('Hybrid preflight failed')
    for r in range(state['next_round'], rounds + 1):
        if stop_requested():
            state['status'] = 'STOP_REQUESTED'
            break
        anchor = Path(state['anchor'])
        baseline = score(anchor)
        adj = WORK / f'r{r:03d}_adjoint'
        local = WORK / f'r{r:03d}_network'
        state.update(active_round=r, status='ADJOINT')
        save_json(statepath, state)
        cached = Path(state['last_adjoint']) if state.get('last_adjoint') else None
        if not (adj / 'gradient.pt').exists() and cached and (cached / 'gradient.pt').exists():
            prior = torch.load(cached / 'gradient.pt', map_location='cpu', weights_only=True)
            if Path(prior['checkpoint']).resolve() == Path(
                    read_json(anchor / 'config.json')['checkpoint']).resolve():
                adj.mkdir(parents=True, exist_ok=True)
                for name in ['gradient.pt', 'config.json', 'source_check.json']:
                    shutil.copy2(cached / name, adj / name)
                save_json(
                    adj / 'reuse.json',
                    dict(source=str(cached),
                         reason='Identical accepted anchor; reuse measured gradient'))
        if not (adj / 'gradient.pt').exists():
            status('HYBRID_ADJOINT_FDTD', round=r, anchor=str(anchor), directory=str(adj))
            child('adjoint_monochromatic.py', '--forward', anchor, '--out', adj)
        state['last_adjoint'] = str(adj)
        save_json(statepath, state)
        if stop_requested():
            state['status'] = 'STOP_REQUESTED'
            break
        proposal_ready = False
        for local_attempt in range(4):
            local = WORK / (f'r{r:03d}_network' +
                            ('' if local_attempt == 0 else f'_smaller{local_attempt}'))
            if (local / 'complete.json').exists():
                proposal_ready = True
                break
            state['status'] = 'PMCF_LOCAL_OPTIMIZATION'
            save_json(statepath, state)
            status('PMCF_LOCAL_OPTIMIZATION',
                   round=r,
                   steps=steps,
                   radius=state['radius'],
                   directory=str(local))
            args = [
                '--forward', anchor, '--adjoint', adj, '--out', local, '--steps', steps, '--radius',
                state['radius']
            ]
            if state['previous_neighbor']:
                args += ['--previous', state['previous_neighbor']]
            try:
                if (local / 'no_proposal.json').exists():
                    raise NoProposal('Previously exhausted proposal')
                child('hybrid_local.py', *args)
                proposal_ready = True
                break
            except NoProposal:
                exhausted = read_json(local / 'no_proposal.json')['trust_radius']
                state['radius'] = min(state['radius'], exhausted * .5)
                save_json(statepath, state)
        if not proposal_ready:
            state.update(round=r, next_round=r + 1, status='NO_PROPOSAL_REDUCE_RADIUS')
            save_json(statepath, state)
            prune_hybrid(adj)
            if state['radius'] < .002:
                state['status'] = 'TRUST_REGION_STALLED'
                break
            continue
        cert = torch.load(adj / 'gradient.pt', map_location='cpu', weights_only=True)
        accepted = False
        for trial in range(3):
            if stop_requested():
                break
            checkpoint = WORK / f'r{r:03d}_trial{trial}.pt'
            candidate = WORK / f'r{r:03d}_trial{trial}'
            if not checkpoint.exists():
                backtrack(local / 'best.pt', cert['checkpoint'], checkpoint, .5**trial)
            delta = torch.load(checkpoint, map_location='cpu',
                               weights_only=True)['latents'] - cert['latents']
            expected = float((cert['gradient'] * delta).sum())
            if expected <= 0:
                raise RuntimeError('Mixed proposal is not an adjoint descent direction')
            status('HYBRID_CANDIDATE_FORWARD_FDTD', round=r, trial=trial, directory=str(candidate))
            if not (candidate / 'report.json').exists():
                child('fdtd.py', '--checkpoint', checkpoint, '--out', candidate)
            from pipeline import fingerprint
            if read_json(candidate / 'config.json').get('checkpoint_sha256') != fingerprint(checkpoint):
                raise NeedsAttention('Candidate report and checkpoint fingerprint mismatch')
            result = score(candidate)
            gain = baseline['loss'] - result['loss']
            accepted = bool(
                gain > 1e-5 and result['status'] == 2
                and result['min_target_efficiency'] >= baseline['min_target_efficiency'] - .002
                and result['full_band_loss'] <= baseline['full_band_loss'] + 1e-5)
            record = dict(
                round=r,
                trial=trial,
                accepted=accepted,
                actual_gain=gain,
                predicted_linear_gain=expected,
                actual_over_predicted=gain / expected,
                loss=result['loss'],
                full_band_loss=result['full_band_loss'],
                total_transmission_min=result['total_transmission_min'],
                transmission_is_hard_constraint=False,
                proposal_method=
                f'{steps}-step PMCF local optimization with ten independently checked adjoints',
                candidate=str(candidate))
            state['history'].append(record)
            save_json(statepath, state)
            print(record, flush=True)
            if accepted:
                state.update(anchor=str(candidate),
                             previous_neighbor=str(local / 'neighbor_training.npz'),
                             radius=min(
                                 .5, state['radius'] * (.5**trial) *
                                 (1.15 if gain / expected > .25 else .85)))
                # Save the accepted state before releasing regenerable fields.
                state.update(round=r, next_round=r + 1, status='ACCEPTED')
                save_json(statepath, state)
                prune_hybrid(anchor)
                break
            prune_hybrid(candidate)
        prune_hybrid(adj)
        state.update(round=r, next_round=r + 1)
        if not accepted:
            state['radius'] *= .5
        save_json(statepath, state)
        report = full_pixel_audit(Path(state['anchor']))
        plot_safely(Path(state['anchor']))
        if report['meets_10_distinct_criterion'] and report['all_10_target_peak_classes_matched']:
            state['status'] = 'TARGET_CRITERIA_MET'
            break
        if state['radius'] < .002:
            state['status'] = 'TRUST_REGION_STALLED'
            break
    else:
        state['status'] = 'ROUND_LIMIT_REVIEW'
    save_json(statepath, state)
    status('PACKAGING_HYBRID_RESULT', anchor=state['anchor'], reason=state['status'])
    package(dict(state))
    save_json(statepath, state)
    status('FINISHED', outcome=state['status'], anchor=state['anchor'])


if __name__ == '__main__':
    import msvcrt
    WORK.mkdir(exist_ok=True, parents=True)
    p = argparse.ArgumentParser()
    p.add_argument('--rounds', type=int, default=4)
    p.add_argument('--steps', type=int, default=30)
    p.add_argument('--near-pid', type=int)
    p.add_argument('--adopt-adjoint-pid', type=int)
    args = p.parse_args()
    if args.rounds < 1 or args.steps < 1:
        p.error('Positive rounds and steps required')
    if not (ROOT / 'initial' / 'report.json').is_file():
        p.error('Run python code/main.py forward first')
    ADOPT_ADJOINT_PID = args.adopt_adjoint_pid
    with (ROOT / 'campaign.lock').open('a+b') as lock:
        if lock.tell() == 0:
            lock.write(b'0')
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        torch.set_num_threads(4)
        while True:
            try:
                run(args.rounds, args.steps, args.near_pid)
                break
            except InterruptedError:
                status('STOP_REQUESTED')
                break
            except Exception as exc:
                import traceback
                details = dict(error=str(exc),
                               traceback=traceback.format_exc(),
                               resume_file=str(WORK / 'RESUME_AFTER_FIX'),
                               checkpoint_preserved=True)
                save_json(WORK / 'attention_required.json', details)
                statepath = WORK / 'campaign.json'
                if statepath.exists():
                    state = read_json(statepath)
                    state.update(status='NEEDS_ATTENTION', error=str(exc))
                    save_json(statepath, state)
                # Retain the controller and byte-range lock. Do not silently
                # disappear, discard completed wavelengths, or bypass checks.
                status('NEEDS_ATTENTION', **details)
                while not (WORK / 'RESUME_AFTER_FIX').exists() and not stop_requested():
                    time.sleep(30)
                    save_json(WORK / 'supervisor_heartbeat.json',
                              dict(pid=os.getpid(), updated_unix=time.time(), stage='NEEDS_ATTENTION'))
                if stop_requested():
                    status('STOP_REQUESTED')
                    break
                (WORK / 'RESUME_AFTER_FIX').unlink()
                (WORK / 'attention_required.json').unlink(missing_ok=True)
