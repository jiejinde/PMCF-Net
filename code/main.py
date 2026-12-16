"""Command-line entry point for the PMCF-Net multispectral design workflow."""
import argparse
from pathlib import Path
import subprocess
import sys
import runtime

BASE = runtime.ROOT / "initial"


def positive_int(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def stage(name, *args):
    cmd = [sys.executable, "-B", str(runtime.CODE / name), *map(str, args)]
    subprocess.run(cmd, check=True)


def check_model():
    import torch
    from common import geometry
    from runtime import WEIGHTS
    from hybrid_surrogate import CalibratedSurrogate
    torch.set_num_threads(4)
    model = CalibratedSurrogate(chunk=2, device="cpu")
    z = torch.load(WEIGHTS / "best.pt", map_location="cpu", weights_only=True)["latents"]
    geometry(z)
    seed = torch.load(WEIGHTS / "seed.pt", map_location="cpu", weights_only=True)["latents"]
    assert seed.shape == z.shape == (44, 44, 10)
    sample = z.reshape(-1, 10)[:2].clone().requires_grad_(True)
    fields, _ = model.cells(sample, 0.001)
    grad = torch.autograd.grad(fields.abs().square().mean(), sample)[0]
    if (fields.shape != (2, 10, 7, 7) or not torch.isfinite(fields).all()
            or not torch.isfinite(grad).all() or grad.norm().item() == 0):
        raise RuntimeError("Invalid complex field or geometry gradient")
    print("CPU check passed: geometry, weights, calibrated fields and derivatives.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Run offline checks without launching FDTD")
    check.add_argument("--cuda", action="store_true", help="Also test GPU derivatives and coupling")
    check.add_argument("--solver", action="store_true", help="Check the Lumerical API and engine paths")
    pre = commands.add_parser("preopt", help="Optional surrogate-only initialization from seed.pt")
    pre.add_argument("--steps", type=positive_int, default=160)
    fwd = commands.add_parser("forward", help="Solve the full initial device with FDTD")
    fwd.add_argument("--checkpoint", type=Path, default=runtime.WEIGHTS / "best.pt")
    opt = commands.add_parser("optimize", help="Start or resume hybrid optimization after forward")
    opt.add_argument("--rounds", type=positive_int, default=4, help="Total outer-round budget")
    opt.add_argument("--steps", type=positive_int, default=30, help="Adam steps per proposal")
    args = parser.parse_args()
    print("Working directory:", runtime.ROOT, flush=True)
    if args.command == "check":
        if not __debug__:
            parser.error("Run the checks without the -O flag.")
        check_model()
        stage("check_numerics.py")
        stage("check_recovery.py")
        if args.cuda:
            stage("hybrid_checks.py")
        if args.solver:
            runtime.load_lumapi()
            print("Lumerical API imported and engine located. No simulation launched.")
        return
    if args.command in {"preopt", "optimize"}:
        import torch
        if not torch.cuda.is_available():
            parser.error("CUDA is required for optimization. Use check for the CPU smoke test.")
    if args.command == "preopt":
        from preopt import run
        print("Initialization saved to", run(args.steps))
        return
    if args.command == "forward":
        if BASE.exists() and any(BASE.iterdir()):
            parser.error("An initial run already exists. Use a fresh PMCF_RUN_DIR to start again.")
        if not args.checkpoint.is_file():
            parser.error("Missing geometry checkpoint: " + str(args.checkpoint))
        runtime.load_lumapi()
        stage("fdtd.py", "--checkpoint", args.checkpoint.resolve(), "--out", BASE)
        return
    if not (BASE / "report.json").is_file():
        parser.error("Run python code/main.py forward first in the same PMCF_RUN_DIR.")
    from common import read_json, OBJECTIVE_VERSION
    from pipeline import fingerprint
    from hybrid_surrogate import COEFFICIENTS
    cfg = read_json(BASE / "config.json")
    if (cfg["objective_version"] != OBJECTIVE_VERSION
            or cfg["checkpoint_sha256"] != fingerprint(Path(cfg["checkpoint"]))):
        parser.error("The initial checkpoint or objective changed. Use a new run directory.")
    if read_json(BASE / "report.json")["status"] != 2:
        parser.error("The initial forward simulation did not reach automatic shutoff.")
    if not COEFFICIENTS.is_file():
        parser.error("Missing calibration coefficients: " + str(COEFFICIENTS))
    runtime.load_lumapi()
    stage("hybrid_campaign.py", "--rounds", args.rounds, "--steps", args.steps)


if __name__ == "__main__":
    main()
