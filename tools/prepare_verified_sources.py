"""Generate compact tables for the five replacement datasets."""

from argparse import ArgumentParser
import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

from data.prepare.collection import DATA


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def save(name, splits, train_frames=None):
    arrays = {}
    for split, (x, y) in zip(("train", "validation", "test"), splits, strict=True):
        arrays[f"{split}_x"] = x.astype(np.float32)
        arrays[f"{split}_y"] = y.astype(np.float64)
    if train_frames is not None:
        arrays["frames"] = train_frames
    destination = DATA / "verified"
    destination.mkdir(exist_ok=True)
    path = destination / f"{name}.npz"
    np.savez_compressed(path, **arrays)
    print(path, [len(y) for _, y in splits], flush=True)


def navier_stokes_2d(sources):
    generator = load_source("discovery_data", sources / "equation-discovery/discovery/data.py")

    def trajectory(seed):
        x, t, omega, u, v = generator.vorticity_2d(n=96, t_end=4, n_t=81, seed=seed)
        k = np.fft.fftfreq(len(x), 1 / len(x))
        kx, ky = np.meshgrid(k, k, indexing="ij")
        omega_hat = np.fft.fft2(omega, axes=(0, 1))

        def derivative(multiplier):
            return np.fft.ifft2(multiplier[..., None] * omega_hat, axes=(0, 1)).real

        advection = u * derivative(1j * kx) + v * derivative(1j * ky)
        laplacian = derivative(-kx**2 - ky**2)
        probes = np.random.default_rng(42).choice(omega.shape[0] ** 2, 128, replace=False)
        return t, *(field.reshape(-1, len(t))[probes].T for field in (omega, advection, laplacian))

    def table(data, start, stop):
        t, omega, advection, laplacian = data
        inner = slice(start + 1, stop - 1)
        rate = np.gradient(omega[start:stop], t[start:stop], axis=0)[1:-1]
        return np.column_stack((advection[inner].ravel(), laplacian[inner].ravel())), rate.reshape(-1, 1)

    train = trajectory(2)
    test = trajectory(3)
    save("ns2d", (table(train, 0, 64), table(train, 64, 81), table(test, 0, 81)),
         np.repeat(np.arange(1, 63), 128))


def navier_stokes_3d(sources):
    source_dir = sources / "navier-stokes-dns/viz"
    load_source("diagnostics", source_dir / "diagnostics.py")
    load_source("scenarios", source_dir / "scenarios.py")
    solver = load_source("ns3d", source_dir / "ns3d.py")
    sim = solver.NS3D(N=48, nu=.02, scenario="tg")
    probes = tuple(np.random.default_rng(42).integers(sim.N, size=(3, 128)))
    rows = []
    for step in range(181):
        if step % 3 == 0:
            velocity = np.array(sim.velocity())
            omega = np.array(sim.vorticity())
            omega_hat = np.fft.fftn(omega, axes=(1, 2, 3))

            def inverse(field):
                return np.fft.ifftn(field, axes=(1, 2, 3)).real

            grad_omega = [inverse(1j * k * omega_hat) for k in sim.K]
            grad_velocity = [inverse(1j * k * np.asarray(sim.uh)) for k in sim.K]
            advection = sum(velocity[j] * grad_omega[j] for j in range(3))
            stretching = sum(omega[j] * grad_velocity[j] for j in range(3))
            laplacian = inverse(-sim.ksq * omega_hat)
            rows.append(np.column_stack([
                field[(slice(None), *probes)].T
                for field in (omega, advection, stretching, laplacian)
            ]))
        if step < 180:
            sim.step(dt=.01)
    fields = np.asarray(rows)

    def table(start, stop):
        omega = fields[start:stop, :, :3]
        rate = (omega[2:] - omega[:-2]) / .06
        return fields[start + 1:stop - 1, :, 3:].reshape(-1, 9), rate.reshape(-1, 3)

    save("ns3d", (table(0, 38), table(38, 49), table(49, 61)),
         np.repeat(np.arange(1, 37), 128))


def curl(field, difference):
    return np.stack((
        difference(field[..., 2], 1) - difference(field[..., 1], 2),
        difference(field[..., 0], 2) - difference(field[..., 2], 0),
        difference(field[..., 1], 0) - difference(field[..., 0], 1),
    ), axis=-1)


def maxwell_frequency():
    n = 64
    step = 2 * np.pi / n
    points = np.stack(np.meshgrid(*([step * np.arange(n)] * 3), indexing="ij"), axis=-1)
    electric = np.zeros(points.shape, dtype=complex)
    magnetic = np.zeros_like(electric)
    # Plane-wave modes from gkarpeev/maxwell, normalized to vacuum.
    for wave, polarization, amplitude in (
        ((1, 1, 0), (1, -1, 0), 1.0), ((0, 1, 1), (0, 1, -1), .7), ((1, 0, 1), (1, 0, -1), .4)
    ):
        k = np.asarray(wave)
        a = np.asarray(polarization) * (amplitude / np.linalg.norm(polarization))
        phase = np.exp(-1j * (points @ k))[..., None]
        electric += phase * a
        magnetic += phase * np.cross(k, a) / np.linalg.norm(k)

    def centered(field, axis):
        return (np.roll(field, -1, axis) - np.roll(field, 1, axis)) / (2 * step)

    predictors = np.stack((curl(magnetic, centered), curl(electric, centered)), axis=-1) / np.sqrt(2)
    targets = 1j * np.stack((electric, magnetic), axis=-1)

    def table(start, stop):
        def select(field):
            z = field[start + 1:stop - 1:2, ::8, ::8].reshape(-1, 2)
            return np.concatenate((z.real, z.imag))

        return select(predictors), select(targets)

    save("maxwell_frequency", (table(0, 38), table(38, 51), table(51, 64)))


def maxwell_time(sources):
    solver = load_source("maxwell_fdtd", sources / "maxwell/maxwell_fdtd.py")
    probes = tuple(np.random.default_rng(42).integers(18, 46, (3, 128)))

    def backward(field, axis):
        return field - np.roll(field, 1, axis)

    def forward(field, axis):
        return np.roll(field, -1, axis) - field

    def observe(sample, stop):
        grid = solver.arena_grid(10., sample, solver.ArenaConfig())
        grid.run(260, progress_bar=False)
        rows = []
        replay = None
        for step in range(260, stop):
            electric, magnetic = grid.E[probes].copy(), grid.H[probes].copy()
            curl_h = curl(grid.H, backward)[probes]
            grid.step()
            if step == 274:
                replay = grid.E[16:-16, 16:-16, 16:-16].copy()
            curl_e = curl(grid.E, forward)[probes]
            e_rate = (grid.E[probes] - electric) / grid.courant_number
            h_rate = (grid.H[probes] - magnetic) / grid.courant_number
            rows.append(np.stack((curl_h, curl_e, e_rate, h_rate), axis=-1))
        return np.asarray(rows), replay

    train, first = observe(0, 301)
    test, second = observe(1, 291)
    with np.load(DATA / "originals/04_pdearena_maxwell.npz") as source:
        for replay, published in zip((first, second), source["e"][:, 0], strict=True):
            np.testing.assert_allclose(replay, published, atol=1e-12, rtol=1e-9)

    def table(rows):
        flattened = rows.reshape(-1, 4)
        return flattened[:, :2], flattened[:, 2:]

    save("maxwell_time", (table(train[:28]), table(train[31:]), table(test)),
         np.repeat(np.arange(260, 288), probes[0].size * 3))


def acoustic(sources):
    def table(path, start, stop):
        with np.load(path) as source:
            p = source["p"][start:stop].astype(float)
            rho = source["rho"].astype(float)
            bulk = rho * source["c"].astype(float) ** 2
            t = source["t"][start:stop].astype(float)
        dy, dx = 2 / rho.shape[0], 2 / rho.shape[1]
        flux_x = 2 * np.diff(p, axis=2) / ((rho[:, :-1] + rho[:, 1:]) * dx)
        flux_y = 2 * np.diff(p, axis=1) / ((rho[:-1, :] + rho[1:, :]) * dy)
        div_x = np.diff(flux_x, axis=2)[1:-1, 1:-1, :] / dx
        div_y = np.diff(flux_y, axis=1)[1:-1, :, 1:-1] / dy
        k = bulk[1:-1, 1:-1]
        p = p[:, 1:-1, 1:-1]
        dt = np.diff(t)
        rate = np.diff(p, axis=0) / dt[:, None, None]
        p_tt = 2 * np.diff(rate, axis=0) / (dt[1:] + dt[:-1])[:, None, None]

        def sample(field, sigma):
            averaged = gaussian_filter(field, sigma)
            return averaged[..., 8:-8:16, 8:-8:16]

        sampled_k = sample(k, (2., 2.))

        def average(field):
            return sample(field, (1.4, 2., 2.))[6:-6]

        # A weighted flux retains the original product with K after averaging.
        fx = average(k * div_x) / sampled_k
        fy = average(k * div_y) / sampled_k
        x = np.column_stack((np.broadcast_to(sampled_k, fx.shape).ravel(), fx.ravel(), fy.ravel()))
        y = average(p_tt)
        return (x, y.reshape(-1, 1)), np.repeat(np.arange(start + 7, stop - 7), sampled_k.size)

    original = DATA / "10_acoustic_maze.npz"
    train, frames = table(original, 0, 80)
    validation, _ = table(original, 80, 101)
    test, _ = table(sources / "well_test_2.npz", 0, 101)
    save("acoustic_weak", (train, validation, test), frames)


def main():
    producers = {
        "ns2d": navier_stokes_2d, "ns3d": navier_stokes_3d,
        "maxwell_frequency": lambda _: maxwell_frequency(), "maxwell_time": maxwell_time,
        "acoustic_weak": acoustic,
    }
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=producers)
    parser.add_argument("--sources", type=Path, default=Path("data/source-checkouts"))
    args = parser.parse_args()
    producers[args.case](args.sources)


if __name__ == "__main__":
    main()
