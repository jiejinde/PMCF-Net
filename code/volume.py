"""Bounded-memory transfer of existing FDTD volume fields, one component at a time."""
import numpy as np
from pathlib import Path
from common import WAVES, save_json


def extract_single(sim, directory, wave, scale):
    """Atomically save one checked, normalized monochromatic volume."""
    directory = Path(directory)
    axes = {k: np.ravel(sim.getdata('design_volume', k)) for k in ['x', 'y', 'z', 'f']}
    if len(axes['f']) != 1 or not np.isclose(299792458 / axes['f'][0] * 1e9, wave, atol=1e-5, rtol=0):
        raise ValueError('Single-frequency volume does not match its wavelength')
    shape = tuple(len(axes[k]) for k in ['x', 'y', 'z']) + (3, )
    path = directory / f'volume_E_{int(wave)}.npy'
    temporary = path.with_suffix('.npy.tmp')
    array = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.complex128, shape=shape)
    for component, name in enumerate(['Ex', 'Ey', 'Ez']):
        values = np.asarray(sim.getdata('design_volume', name)).reshape(shape[:3])
        array[..., component] = values * scale
        del values
    array.flush()
    del array
    temporary.replace(path)
    return path


def extract(sim, directory, scales=None):
    directory = Path(directory)
    axes = {k: np.ravel(sim.getdata('design_volume', k)) for k in ['x', 'y', 'z', 'f']}
    np.savez(directory / 'volume_axes.npz', **axes)
    wavelengths = 299792458 / axes['f'] * 1e9
    order = [int(np.argmin(abs(wavelengths - w))) for w in WAVES]
    if len(wavelengths) != len(WAVES) or not np.allclose(wavelengths[order], WAVES, atol=1e-5):
        raise RuntimeError('Volume monitor wavelengths do not match the optimization wavelengths')
    shape = tuple(len(axes[k]) for k in ['x', 'y', 'z']) + (3, )
    paths = []
    for w in WAVES:
        path = directory / f'volume_E_{int(w)}.npy'
        array = np.lib.format.open_memmap(path, mode='w+', dtype=np.complex128, shape=shape)
        array.flush()
        del array
        paths.append(path)
    for component, name in enumerate(['Ex', 'Ey', 'Ez']):
        # getresult(E) would materialize three full multiband arrays in Python.
        sim.eval(f'pmcf_component=getdata("design_volume","{name}");')
        for iw, index in enumerate(order):
            sim.eval(f'pmcf_slice=pinch(pmcf_component,4,{index+1});')
            values = np.asarray(sim.getv('pmcf_slice')).reshape(shape[:3])
            array = np.lib.format.open_memmap(paths[iw], mode='r+')
            array[..., component] = values * (1 if scales is None else scales[iw])
            array.flush()
            del array, values
        sim.eval('clear(pmcf_component,pmcf_slice);')
    save_json(
        directory / 'volume_manifest.json',
        dict(wavelengths_nm=WAVES.tolist(),
             shape=list(shape),
             files=[p.name for p in paths],
             ordering='ascending wavelength',
             complete=True))
    return axes
