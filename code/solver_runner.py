"""Run the installed CPU engine directly, then reload its solved FSP in CAD."""
import runtime
import json
import subprocess
import time
from pathlib import Path


def solve(sim, path):
    path = Path(path).resolve()
    sim.save(str(path))
    command = [str(runtime.ENGINE), '-t', '8', str(path)]
    started = time.time()
    record = path.with_suffix('.engine.json')
    record.write_text(json.dumps(dict(command=command, status='RUNNING'), indent=2))
    with path.with_suffix('.engine.log').open('w') as log:
        result = subprocess.run(command, cwd=path.parent, stdout=log, stderr=subprocess.STDOUT)
    record.write_text(
        json.dumps(dict(command=command,
                        exit_code=result.returncode,
                        status='EXITED',
                        seconds=time.time() - started),
                   indent=2))
    result.check_returncode()
    sim.load(str(path))
