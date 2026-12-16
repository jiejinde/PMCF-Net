"""Whole 16 um periodic FDTD, with the original materials and CPU solver."""
import numpy as np
import torch
from pathlib import Path
from runtime import ROOT
from common import (
    PERIOD, WAVES, FULL_WAVES, OBJECTIVE_VERSION, read_fields, efficiencies, geometry,
    objective, save_json,
)
import csv
import time
import shutil
import hashlib
from runtime import FDTD
from solver_runner import solve


def materials():
    with FDTD(hide=True) as sim:
        f = 299792458 / (WAVES * 1e-9)
        n = np.asarray(
            sim.getfdtdindex('SiO2 (Glass) - Palik', f, 299792458 / 700e-9,
                             299792458 / 400e-9)).ravel()
        save_json(
            ROOT / 'materials.json',
            dict(wavelengths_nm=WAVES.tolist(), silica_n=n.real.tolist(), source_band_nm=[400, 700]))


def forward(checkpoint, out, volume=True):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(out).free < 16 * 1024**3:
        raise RuntimeError('Need 16 GiB free before whole-device solve')
    checkpoint = Path(checkpoint).resolve()
    z = torch.load(checkpoint, map_location='cpu', weights_only=True)['latents']
    rows = geometry(z)
    with (out / 'cylinders.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    started = time.time()
    with FDTD(hide=True) as sim:
        sim.cd(str(out))
        sim.eval('redrawoff;')
        sim.addfdtd()
        for k, v in [('dimension', '3D'), ('x span', PERIOD * 1e-6), ('y span', PERIOD * 1e-6),
                     ('z min', -1e-6), ('z max', 5.2e-6), ('mesh accuracy', 1),
                     ('simulation time', 1200e-15), ('auto shutoff min', 1e-4)]:
            sim.set(k, v)
        # Identical full-band material fit and meshing in forward and adjoint.
        for k, v in [('override simulation bandwidth for mesh generation', True),
                     ('mesh wavelength min', 400e-9), ('mesh wavelength max', 700e-9),
                     ('set simulation bandwidth', True), ('simulation wavelength min', 400e-9),
                     ('simulation wavelength max', 700e-9)]:
            sim.set(k, v)
        for axis in ['x', 'y', 'z']:
            for side in ['min', 'max']:
                sim.set(axis + ' ' + side + ' bc', 'PML' if axis == 'z' else 'Periodic')
        sim.addrect()
        for k, v in [('name', 'substrate'), ('material', 'SiO2 (Glass) - Palik'), ('x span', 18e-6),
                     ('y span', 18e-6), ('z min', 1.2e-6), ('z max', 6e-6)]:
            sim.set(k, v)
        commands = []
        for r in rows:
            commands.append(
                'addcircle; set("material","Si3N4 (Silicon Nitride) - Phillip"); '
                f'set("x",{r["x_nm"]*1e-9:.16g}); set("y",{r["y_nm"]*1e-9:.16g}); '
                f'set("radius",{r["diameter_nm"]*.5e-9:.16g}); set("z min",0); set("z max",1.2e-6);')
        sim.eval('\n'.join(commands))
        sim.addplane()
        for k, v in [('name', 'source'), ('injection axis', 'z'), ('direction', 'Forward'),
                     ('plane wave type', 'Bloch/periodic'), ('polarization angle', 0),
                     ('x span', 16e-6), ('y span', 16e-6), ('z', -.4e-6), ('wavelength start', 400e-9),
                     ('wavelength stop', 700e-9)]:
            sim.set(k, v)
        sim.setglobalmonitor('sample spacing', 'custom')
        sim.setglobalmonitor('custom frequency samples', 299792458 / (FULL_WAVES * 1e-9))
        sim.addpower()
        for k, v in [('name', 'focal'), ('monitor type', 7), ('x span', 16e-6), ('y span', 16e-6),
                     ('z', 4.2e-6), ('spatial interpolation', 'specified position')]:
            sim.set(k, v)
        from hybrid_near import add_near
        add_near(sim)
        if volume:
            sim.addprofile()
            for k, v in [('name', 'design_volume'), ('monitor type', 8), ('x span', 16e-6),
                         ('y span', 16e-6), ('z min', 0.), ('z max', 1.2e-6),
                         ('override global monitor settings', True), ('sample spacing', 'custom'),
                         ('custom frequency samples', 299792458 / (WAVES * 1e-9))]:
                sim.set(k, v)
            for component in ['Hx', 'Hy', 'Hz']:
                sim.set('output ' + component, False)
        sim.setresource('FDTD', 1, 'threads', '8')
        config = dict(checkpoint=str(checkpoint),
                      checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                      objective_version=OBJECTIVE_VERSION,
                      period_um=16,
                      pixel_side_um=4,
                      receiver_side_um=4,
                      diagnostic_side_um=2,
                      focal_plane_um=4.2,
                      focus_in_substrate_um=3,
                      mesh_accuracy=1,
                      local_mesh_enabled=False,
                      source_bandwidth_nm=[400, 700],
                      wavelengths_nm=FULL_WAVES.tolist(),
                      design_wavelengths_nm=WAVES.tolist(),
                      polarization='x',
                      simulation_time_fs=1200,
                      auto_shutoff=1e-4,
                      xy_bc='Periodic',
                      z_bc='PML',
                      cylinders=len(rows))
        save_json(out / 'config.json', config)
        sim.save(str(out / 'layout.fsp'))
        solve(sim, out / 'device.fsp')
        status = int(np.asarray(sim.getresult('FDTD', 'status')).ravel()[0])
        if status not in [1, 2]:
            raise RuntimeError(f'FDTD failed, status {status}')
        e = sim.getresult('focal', 'E')
        h = sim.getresult('focal', 'H')
        x = np.ravel(e['x'])
        y = np.ravel(e['y'])
        f = np.ravel(e['f'])
        if abs(float(np.ravel(e['z'])[0]) - 4.2e-6) > 1e-12:
            raise RuntimeError('Wrong monitor plane')
        E = np.asarray(e['E']).reshape(len(x), len(y), len(f), 3)
        H = np.asarray(h['H']).reshape(E.shape)
        np.savez_compressed(out / 'device_focal.npz',
                            x=x,
                            y=y,
                            z=np.ravel(e['z']),
                            frequency=f,
                            E=E,
                            H=H,
                            source_power=np.ravel(sim.sourcepower(f)),
                            source_intensity=np.ravel(sim.sourceintensity(f)))
        del e, h, E, H
        from hybrid_near import extract_plane
        extract_plane(sim, 'near', out / 'device_near.npz')
        if volume:
            from volume import extract
            extract(sim, out)
            np.savez(out / 'mesh_axes.npz',
                     **{k: np.ravel(sim.getresult('FDTD', k))
                        for k in ['x', 'y', 'z']})
    d = read_fields(out / 'device_focal.npz')
    matrix = efficiencies(d)
    from power_budget import calculate, write
    powers, budget = write(out, calculate(d))
    full_pixels = powers['full_pixel_efficiency']
    ids = [int(np.argmin(abs(FULL_WAVES - w))) for w in WAVES]
    loss, parts = objective(torch.tensor(full_pixels[ids]), WAVES)
    full_loss, _ = objective(torch.tensor(full_pixels), FULL_WAVES)
    report = dict(status=status,
                  seconds=time.time() - started,
                  loss=float(loss),
                  full_band_loss=float(full_loss),
                  **parts,
                  **budget)
    np.savez(out / 'spectra.npz', wavelength_nm=FULL_WAVES, efficiency=matrix)
    save_json(out / 'report.json', report)
    return report


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--materials', action='store_true')
    p.add_argument('--checkpoint')
    p.add_argument('--out')
    args = p.parse_args()
    if args.materials:
        materials()
    elif args.checkpoint and args.out:
        forward(args.checkpoint, args.out)
    else:
        p.error('Provide --checkpoint and --out, or --materials')
