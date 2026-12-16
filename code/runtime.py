"""Portable input and output paths. Lumerical is needed only for full-wave work."""
import os
from pathlib import Path
import sys

PYTHON = Path(sys.executable)
CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
WEIGHTS = PROJECT / "preopt"
ROOT = Path(os.environ.get("PMCF_RUN_DIR", PROJECT.parent / (PROJECT.name + "-runs"))).expanduser().resolve()
if ROOT == PROJECT or PROJECT in ROOT.parents:
    raise ValueError("Set PMCF_RUN_DIR to a separate directory outside the source tree.")
os.environ["PMCF_RUN_DIR"] = str(ROOT)
if "PMCF_COEFFICIENTS" in os.environ:
    os.environ["PMCF_COEFFICIENTS"] = str(Path(os.environ["PMCF_COEFFICIENTS"]).expanduser().resolve())

LUM = Path(os.environ.get("LUMERICAL_ROOT", r"C:\Program Files\Lumerical\v241")).expanduser().resolve()
ENGINE = LUM / "bin" / "fdtd-engine.exe"
API = LUM / "api" / "python"
_dll_handles = []


def load_lumapi():
    if sys.platform != "win32":
        raise RuntimeError("The FDTD controller requires Windows and Ansys Lumerical FDTD.")
    if not ENGINE.is_file() or not (API / "lumapi.py").is_file():
        raise FileNotFoundError("Set LUMERICAL_ROOT to the installation containing bin/fdtd-engine.exe and api/python/lumapi.py.")
    if str(API) not in sys.path:
        sys.path.insert(0, str(API))
        for folder in [LUM / "bin", PYTHON.parent, PYTHON.parent / "Library/bin", PYTHON.parent / "DLLs"]:
            if folder.is_dir():
                os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")
                if hasattr(os, "add_dll_directory"):
                    _dll_handles.append(os.add_dll_directory(str(folder)))
    import lumapi
    return lumapi


def FDTD(**kwargs):
    return load_lumapi().FDTD(**kwargs)
