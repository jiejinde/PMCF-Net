"""Add the missing 1.25 um reference-plane measurement without changing geometry."""
import numpy as np
from pathlib import Path
from runtime import ROOT
from common import WAVES, read_fields, save_json
from runtime import FDTD
from solver_runner import solve


def add_near(sim):
    if sim.getnamednumber('near'):
        sim.select('near')
        sim.delete()
    sim.addpower()
    for k, v in [('name', 'near'), ('monitor type', 7), ('x span', 16e-6), ('y span', 16e-6),
                 ('z', 1.25e-6), ('spatial interpolation', 'specified position'),
                 ('override global monitor settings', True), ('sample spacing', 'custom'),
                 ('custom frequency samples', 299792458 / (WAVES * 1e-9))]:
        sim.set(k, v)


def extract_plane(sim, name, path):
    e = sim.getresult(name, 'E')
    h = sim.getresult(name, 'H')
    x = np.ravel(e['x'])
    y = np.ravel(e['y'])
    f = np.ravel(e['f'])
    z = np.ravel(e['z'])
    expected = 1.25e-6 if name == 'near' else 4.2e-6
    if abs(z[0] - expected) > 1e-12:
        raise RuntimeError('Incorrect physical monitor plane')
    E = np.asarray(e['E']).reshape(len(x), len(y), len(f), 3)
    H = np.asarray(h['H']).reshape(E.shape)
    np.savez_compressed(path,
                        x=x,
                        y=y,
                        z=z,
                        frequency=f,
                        E=E,
                        H=H,
                        source_power=np.ravel(sim.sourcepower(f)),
                        source_intensity=np.ravel(sim.sourceintensity(f)))


def supplement(directory, out):
    directory = Path(directory)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (directory / 'device_near.npz').exists():
        return
    with FDTD(hide=True) as sim:
        sim.load(str(directory / 'layout.fsp'))
        sim.cd(str(out))
        sim.eval('redrawoff;')
        sim.setnamed('design_volume', 'enabled', False)
        add_near(sim)
        solve(sim, out / 'near_measurement.fsp')
        status = int(np.ravel(sim.getresult('FDTD', 'status'))[0])
        if status != 2:
            raise RuntimeError('Near-field measurement did not reach auto shutoff')
        with np.load(directory / 'mesh_axes.npz') as saved:
            for axis in ['x', 'y', 'z']:
                actual = np.ravel(sim.getresult('FDTD', axis))
                if actual.shape != saved[axis].shape or not np.allclose(
                        actual, saved[axis], atol=1e-14, rtol=0):
                    raise RuntimeError('Near-field measurement changed the FDTD grid')
        extract_plane(sim, 'near', out / 'device_near.npz')
        extract_plane(sim, 'focal', out / 'device_focal.npz')
    from power_budget import calculate
    repeat = calculate(read_fields(out / 'device_focal.npz'))
    original = dict(np.load(directory / 'power_budget.npz'))
    err = float(np.max(abs(repeat['full_pixel_efficiency'] - original['full_pixel_efficiency'])))
    save_json(
        out / 'repeat_check.json',
        dict(status=status,
             max_pixel_efficiency_difference=err,
             tolerance=1e-5,
             passed=err < 1e-5,
             geometry_unchanged=True))
    if err >= 1e-5:
        raise RuntimeError('Near-field replay does not reproduce the original focal spectrum')
    import shutil
    temporary = directory / 'device_near.npz.tmp'
    shutil.copy2(out / 'device_near.npz', temporary)
    temporary.replace(directory / 'device_near.npz')
    print('Near-field measurement validated and attached to the original anchor', flush=True)


if __name__ == '__main__':
    supplement(ROOT / 'initial', ROOT / 'hybrid' / 'near_measurement')
