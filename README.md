# PMCF-Net

**Physics-informed surrogate modeling and end-to-end optimization for multiwavelength metasurface design**

[中文使用指南](readme/README.zh-CN.md) · [Simulation files](#open-the-simulation-files) · [Release preparation](readme/RELEASE.md)

PMCF-Net predicts complex optical fields from the geometry of a metasurface unit cell and the incident wavelength. This repository implements the multispectral design workflow from the paper. It includes the frozen network, phase calibration, differentiable propagation, full-device adjoint correction and forward FDTD validation. The paper's five figures and the two final Lumerical projects accompany the code.

![Design workflow from the paper](figure/Fig1.svg)

## Download and run a first check

Use **Code → Download ZIP** on GitHub and extract the archive, or clone the repository in PowerShell.

~~~powershell
git clone https://github.com/jiejinde/PMCF-Net.git
Set-Location PMCF-Net
~~~

Run the remaining commands from the extracted or cloned project root. The weights are included. The offline check uses the CPU and works without Lumerical, an RCWA dataset or either FSP file.

~~~powershell
conda create -n pmcf python=3.8 -y
conda activate pmcf
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r code/requirements.txt
python -B code/main.py check
~~~

This checks the geometry, a calibrated PMCF-Net prediction and its derivative, pixel power integration, the spectral objective and the adjoint controller's recovery logic.

## Run the multispectral optimization

The full workflow uses Windows, an NVIDIA GPU, a CUDA-enabled build of PyTorch and a licensed Ansys Lumerical FDTD installation with the Python API and CPU engine. The example uses the [PyTorch 2.4 CUDA 12.4 build](https://pytorch.org/get-started/previous-versions/) and Lumerical v241. Adjust the installation path to your machine.

If you installed the CPU build above, replace it in the same environment.

~~~powershell
python -m pip install --force-reinstall --no-deps torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
$env:LUMERICAL_ROOT = "C:\Program Files\Lumerical\v241"
$env:PMCF_RUN_DIR = Join-Path (Split-Path -Parent $PWD.Path) "PMCF-Net-runs"
python -B code/main.py check --cuda --solver
~~~

The last command checks the CUDA derivatives, neighbor correction, API import and engine location. It does not start an FDTD solve. Choose a new working directory with ample free space for the full-device fields. Keep the same directory across both stages.

~~~powershell
python -B code/main.py forward
python -B code/main.py optimize
~~~

1. **Forward simulation** builds the initial device from `preopt/best.pt` and records its near field, focal field and volume fields.
2. **Hybrid optimization** computes one adjoint per design wavelength. Local updates change the geometry while the network stays frozen. The controller uses a fresh forward simulation to decide whether to accept each proposal.

New files go to `PMCF_RUN_DIR`, outside the repository. The current status is in `hybrid/run_status.json`. The selected design is saved as `result/Multispectral_full_FDTD.fsp` under the same directory. After an interruption, rerun `optimize` with the original settings. Run `python code/main.py optimize --help` to see the iteration controls.

<details>
<summary>Optional initialization and coefficient fitting</summary>

To generate a new starting structure, use a fresh working directory and replace the default forward command with these two commands.

~~~powershell
python -B code/main.py preopt
python -B code/main.py forward --checkpoint (Join-Path $env:PMCF_RUN_DIR "preopt/best.pt")
~~~

Then run `python -B code/main.py optimize`. The optional initialization starts from `preopt/seed.pt`. Both checkpoints contain geometry variables only.

The supplied `preopt/coefficients.pt` is ready for use. To refit it from your own RCWA fields, run `python -B code/hybrid_surrogate.py PATH_TO_DATASET.h5`. The required HDF5 arrays are `eps` (300 × 64 × 64), `Ex_real` and `Ex_imag` (300 × 10 × 64 × 64), and `wavelengths` (450 to 630 nm in 20 nm steps). Set `PMCF_COEFFICIENTS` to the resulting `cell_calibration/coefficients.pt` before starting a fresh run.

</details>

## Open the simulation files

For an existing local copy, run `python code/fsp_files.py verify`. For a GitHub download, open [Releases](https://github.com/jiejinde/PMCF-Net/releases) and save the parts of the desired project in one directory. Keep the asset names unchanged. The script restores the FSP under `report/` and verifies its SHA-256 checksum.

~~~powershell
$parts = Read-Host "Directory containing the downloaded parts"
python code/fsp_files.py join --parts $parts --device multispectral
python code/fsp_files.py join --parts $parts --device rggb
~~~

Run only the command for the device you downloaded. Open the restored project in Lumerical FDTD. No Python environment beyond the standard library is needed for assembly.

## How the design works

The optimizer maps latent variables to single or paired silicon nitride pillars on silica. This parameterization constrains pillar dimensions, gaps and boundary clearances. PMCF-Net conditions its field predictions on wavelength and applies a correction based on a scalar Helmholtz residual. The model assembles the unit-cell fields, accounts for neighboring cells and propagates the field to the detector plane.

The multispectral objective uses the power collected by each full pixel, normalized by the power incident on the entire period. It combines spectral shape, throughput, similarity between distinct target classes and the conditioning of the response matrix. At a reference geometry, the full-wave adjoint gradient corrects the local surrogate gradient. The optimizer can then follow the device objective through multiple differentiable updates before the next full-wave evaluation.

| Directory | Contents |
| --- | --- |
| [code](code/) | Multispectral solver, network architecture, hybrid optimization and checks |
| [preopt](preopt/) | PMCF-Net weights, phase head, calibration coefficients and initial geometry parameters |
| `report/` | Final multispectral and sparse RGGB FDTD projects, restored from Releases |
| [figure](figure/) | [Fig. 1](figure/Fig1.svg) · [Fig. 2](figure/Fig2.svg) · [Fig. 3](figure/Fig3.svg) · [Fig. 4](figure/Fig4.svg) · [Fig. 5](figure/Fig5.svg) |
| [readme](readme/) | Chinese usage guide and instructions for packaging the FSP files |
