"""Convert published fields and oscillation recordings into graph tables."""

from zipfile import ZipFile

import numpy as np
from scipy.constants import c, physical_constants
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree

from data.prepare.collection import DATA, add_case, features, partition

ORIGINALS = DATA / "originals"


def pdebench(arrays, metadata):
    with np.load(ORIGINALS / "01_pdebench_trajectory0.npz") as source:
        u, v = source["velocity"].astype(float).transpose(3, 0, 1, 2)
        fx, fy = source["force"].astype(float).transpose(2, 0, 1)
        time, grid = source["t"], source["x"]
    dx = grid[1] - grid[0]

    def derivative(field, axis):
        return (np.roll(field, -1, axis) - np.roll(field, 1, axis)) / (2 * dx)

    omega = derivative(v, -1) - derivative(u, -2)
    adv = u * derivative(omega, -1) + v * derivative(omega, -2)
    lap = sum((np.roll(omega, -1, axis) - 2*omega + np.roll(omega, 1, axis)) / dx**2
              for axis in (-2, -1))
    force = np.broadcast_to(derivative(fy, -1) - derivative(fx, -2), omega.shape)
    probes = np.random.default_rng(17).choice(128**2, 24, replace=False)

    def sample(field):
        return field.reshape(len(field), -1)[:, probes].ravel()

    splits = []
    for start, stop in ((0, 20), (20, 26), (26, 32)):
        interior = slice(start + 1, stop - 1)
        rate = np.gradient(omega[start:stop], time[start:stop], axis=0)[1:-1]
        splits.append((features(*(sample(term[interior]) for term in (adv, lap, force))),
                       features(sample(rate))))
    add_case(arrays, metadata, topic=1, name="t01_pdebench", kind="simulation",
             inputs=("omega_adv", "omega_lap", "curl_force"), outputs=("omega_t",),
             formulas=("nu * omega_lap + curl_force - omega_adv",), parameters=("nu",),
             zero_inputs=("curl_force",), splits=splits, train_frames=np.repeat(np.arange(1, 19), len(probes)))


def cloud_curl(points, field):
    """Estimate first derivatives using local linear regression in one material."""
    _, neighborhoods = cKDTree(points).query(points, k=32)
    result = np.empty_like(field)
    for i, ids in enumerate(neighborhoods):
        offsets = points[ids] - points[i]
        scale = np.linalg.norm(offsets, axis=0)
        design = features(np.ones(len(ids)), offsets / scale)
        jacobian = np.linalg.lstsq(design, field[ids], rcond=None)[0][1:] / scale[:, None]
        result[i] = (jacobian[1, 2] - jacobian[2, 1],
                     jacobian[2, 0] - jacobian[0, 2],
                     jacobian[0, 1] - jacobian[1, 0])
    return result


def emval(arrays, metadata):
    with np.load(ORIGINALS / "03_emval_frequency.npz") as source:
        air = source["air_mask"]
        points = source["points_m"][air] * (2*np.pi*float(source["frequency_hz"]) / c)
        electric = source["electric"][air]
        magnetic = source["magnetic"][air] * physical_constants["characteristic impedance of vacuum"][0]
    # Spatial splits are made before estimating any derivatives.
    order = np.argsort(points[:, 0])
    groups = np.split(order, (int(.6*len(order)), int(.8*len(order))))
    splits = []
    for idx in groups:
        e, h = electric[idx], magnetic[idx]
        curl_h = cloud_curl(points[idx], h)
        curl_e = cloud_curl(points[idx], e)
        if not splits:
            # EMVal does not specify the sign of its phasor convention.
            sign = min((-1, 1), key=lambda s: np.linalg.norm(curl_h - s*1j*e)**2
                                             + np.linalg.norm(curl_e + s*1j*h)**2)
        x = features(curl_h.ravel(), curl_e.ravel())
        y = features((sign*1j*e).ravel(), (sign*1j*h).ravel())
        splits.append((np.concatenate((x.real, x.imag)), np.concatenate((y.real, y.imag))))
    add_case(arrays, metadata, topic=3, name="t03_emval", kind="simulation",
             inputs=("curl_h", "curl_e"), outputs=("e_t", "h_t"),
             formulas=("curl_h", "-curl_e"), parameters=(), zero_inputs=("curl_e",), splits=splits)
    metadata[-1]["calibration"] = {"phasor_sign_train_only": sign}


def yee_curl(field, forward):
    def difference(component, axis):
        values = field[..., component]
        if forward:
            return np.roll(values, -1, axis) - values
        return values - np.roll(values, 1, axis)

    return np.stack((difference(2, 2) - difference(1, 3),
                     difference(0, 3) - difference(2, 1),
                     difference(1, 1) - difference(0, 2)), axis=-1)


def pdearena(arrays, metadata):
    with np.load(ORIGINALS / "04_pdearena_maxwell.npz") as source:
        electric, magnetic = (source[key].astype(float) for key in ("e", "h"))
    # Time in units dx/c. The public file stores only every 25th Yee step.
    dt = 25 * .99 / np.sqrt(3)
    probes = np.random.default_rng(17).choice(26**3, 64, replace=False)

    def select(field):
        interior = field[:, 3:-3, 3:-3, 3:-3, :]
        return interior.reshape(len(field), -1, 3)[:, probes, :].ravel()

    splits = []
    for trajectory, window in ((0, slice(0, 4)), (0, slice(4, 8)), (1, slice(None))):
        e, h = electric[trajectory, window], magnetic[trajectory, window]
        # Align the curl to the center of the opposite field's time interval.
        e_mid = .48*e[:-1] + .52*e[1:]
        h_mid = .52*h[:-1] + .48*h[1:]
        x = features(select(yee_curl(h_mid, False)), select(yee_curl(e_mid, True)))
        y = features(select(np.diff(e, axis=0)/dt), select(np.diff(h, axis=0)/dt))
        splits.append((x, y))
    add_case(arrays, metadata, topic=4, name="t04_pdearena", kind="simulation",
             inputs=("curl_h", "curl_e"), outputs=("e_t", "h_t"),
             formulas=("inverse_epsilon * curl_h", "-curl_e"), parameters=("inverse_epsilon",),
             zero_inputs=("curl_e",), splits=splits, train_frames=np.repeat(np.arange(3), len(probes)*3))


def membrane(arrays, metadata):
    with np.load(ORIGINALS / "09_membrane_hit1.npz") as source:
        time, pressure = source["time"], source["pressure"]
    step = float(np.median(np.diff(time)))
    splits = []
    for p, _ in partition(pressure, time, (int(.6*len(time)), int(.8*len(time)))):
        # Filter each interval independently and drop rows near each boundary.
        window = 101
        interior = slice(window//2, -(window//2))
        q, rate, acc = [savgol_filter(p, window, 3, deriv=d, delta=step)[interior][::8]
                        for d in (0, 1, 2)]
        splits.append((features(rate, -q), features(acc)))
    add_case(arrays, metadata, topic=9, name="t09_membrane_recording", kind="measurement",
             inputs=("mode_rate", "mode_lap"), outputs=("mode_tt",),
             formulas=("omega_squared * mode_lap - two_gamma * mode_rate + bias * 1",),
             parameters=("omega_squared", "two_gamma", "bias"), zero_inputs=("mode_rate",),
             splits=splits, train_frames=np.arange(len(splits[0][0])))


def pendulum(arrays, metadata):
    """Read the recorded angle and the derivatives supplied by Schmidt and Lipson."""
    with ZipFile(DATA.parent / "lab1/raw/invar_datasets.zip") as archive:
        with archive.open("real_pend_a_1.txt") as recording:
            _, time, angle, acceleration, angular_velocity = np.loadtxt(recording, comments="%").T
    train_end, validation_end = 3 * len(time) // 5, 4 * len(time) // 5
    splits = partition(features(angle, angular_velocity), features(acceleration),
                       (train_end, validation_end))
    add_case(arrays, metadata, topic=9, name="t09_pendulum_measurement", kind="measurement",
             inputs=("q", "q_t"), outputs=("q_tt",),
             formulas=("gravity * sin(q) + damping * q_t",),
             parameters=("gravity", "damping"), zero_inputs=("q_t",),
             splits=splits, train_frames=np.arange(train_end))
