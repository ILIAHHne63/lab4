"""Build the eleven-topic collection using local data and reproducible synthetic cases."""

from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from lab4_core.network.expressions import reference_graph
from lab4_core.network.graph import INPUTS, PARAMETERS


DATA = Path(__file__).resolve().parents[1] / "collection"
SPLITS = ("train", "validation", "test")
CASE_ROWS = 512


def add_case(arrays, metadata, *, topic, name, kind, inputs, outputs, formulas,
             parameters, zero_inputs, splits, train_frames=None, exact_weights=None):
    if len(parameters) > len(PARAMETERS):
        raise ValueError(f"Too many fitted parameters for {name}")
    reference = reference_graph(inputs, parameters, formulas)
    columns = [INPUTS.index(key) for key in inputs]
    for split, (x, y) in zip(SPLITS, splits, strict=True):
        if x.shape != (len(y), len(inputs)) or y.shape != (len(x), len(outputs)):
            raise ValueError(f"Unexpected table dimensions for {name}/{split}")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError(f"Nonfinite observations for {name}/{split}")
        wide = np.full((len(x), len(INPUTS)), np.nan, dtype=np.float32)
        wide[:, columns] = x
        if exact_weights is not None:
            verification = wide.astype(np.float64)
            verification[:, columns] = x
            offset, design, ids = reference.design(verification)
            expected = offset + design @ np.take(exact_weights, ids)
            np.testing.assert_allclose(expected, y, rtol=1e-10, atol=1e-10, err_msg=name)
            scale = np.maximum(np.sqrt(np.mean(y ** 2, axis=0)), 1e-12)
            # Fixed seeded measurement noise makes the covariance estimate meaningful.
            noise = np.random.default_rng(100 * topic + SPLITS.index(split))
            y = y + noise.normal(0, 0.0015, y.shape) * scale
        arrays[f"{name}_{split}_x"] = wide
        arrays[f"{name}_{split}_y"] = np.asarray(y, dtype=np.float64)
    if train_frames is not None:
        arrays[f"{name}_frames"] = np.asarray(train_frames)
    metadata.append(dict(
        name=name, topic=topic, kind=kind, inputs=inputs, outputs=outputs,
        parameter_names=parameters, zero_columns=[INPUTS.index(key) for key in zero_inputs],
        graph=dict(nodes=reference.nodes, roots=reference.roots),
    ))


def partition(x, y, boundaries=(320, 416)):
    first, second = boundaries
    return ((x[:first], y[:first]), (x[first:second], y[first:second]), (x[second:], y[second:]))


def features(*columns):
    return np.column_stack(columns)


def yeoh_basis(stretch, mode):
    if mode == "UT":
        invariant = stretch**2 + 2 / stretch
        derivative = 2 * (stretch - stretch**-2)
    elif mode == "ET":
        invariant = 2 * stretch**2 + stretch**-4
        derivative = 2 * (stretch - stretch**-5)
    else:
        invariant = stretch**2 + 1 + stretch**-2
        derivative = 2 * (stretch - stretch**-3)
    shifted = invariant - 3
    return features(derivative, 2 * shifted * derivative, 3 * shifted**2 * derivative)


def circuit_columns(frequency, tau):
    omega = 2 * np.pi * frequency
    return features(omega * tau, omega * 1e-5)


def circuit_response(frequency, tau, resistance, parallel_r, scaled_l):
    omega_tau, omega_scaled = circuit_columns(frequency, tau).T
    return resistance + parallel_r / (1 + 1j * omega_tau) + 1j * scaled_l * omega_scaled


# Fitted parameters are linear amplitudes. Keep them on SCALE nodes even in rational models.
RLC_FORMULAS = ("R0 * 1 + R1 * (1 / (1 + omega_tau * omega_tau))",
                "L_scaled * omega_scaled - R1 * (omega_tau / (1 + omega_tau * omega_tau))")
YEOH_FORMULA = "C10 * yeoh_1 + C20 * yeoh_2 + C30 * yeoh_3"
EOS_FORMULA = "gamma_minus_one * (energy - (momentum_x * momentum_x + momentum_y * momentum_y) / (rho + rho))"
ACOUSTIC_FORMULA = "bulk * (flux_x + flux_y)"


def synthetic_cases(arrays, metadata):
    rng = np.random.default_rng(17)
    rows = CASE_ROWS

    def add(topic, name, inputs, outputs, formulas, parameters, zero_inputs, x, y, weights, **options):
        add_case(arrays, metadata, topic=topic, name=name, kind="synthetic", inputs=inputs,
                 outputs=outputs, formulas=formulas, parameters=parameters, zero_inputs=zero_inputs,
                 splits=partition(x, y), exact_weights=weights, **options)

    # Local synthetic PDE samples with a known force, independent of the Taylor–Green degeneracy.
    advection, laplacian, force = rng.normal(size=(3, rows))
    nu = 0.08
    add(1, "t01_vorticity", ("omega_adv", "omega_lap", "curl_force"), ("omega_t",),
        ("nu * omega_lap + curl_force - omega_adv",), ("nu",), ("curl_force",),
        features(advection, laplacian, force), features(-advection + nu * laplacian + force), (nu,))

    advection, pressure_gradient, diffusion = rng.normal(size=(3, rows, 3))
    # These are sampled local terms of the momentum balance, not a simulated wake.
    add(2, "t02_momentum_3d", ("adv_x", "adv_y", "adv_z", "p_x", "p_y", "p_z",
                              "lap_u", "lap_v", "lap_w"), ("u_t", "v_t", "w_t"),
        tuple(f"nu * lap_{u} - adv_{d} - p_{d}" for u, d in zip("uvw", "xyz")),
        ("nu",), ("p_x", "p_y", "p_z"), features(advection, pressure_gradient, diffusion),
        nu * diffusion - advection - pressure_gradient, (nu,))

    phase = rng.uniform(-np.pi, np.pi, rows)
    field = np.exp(1j * phase)
    k_squared = 2.4
    add(3, "t03_helmholtz", ("em_real", "em_imag"), ("em_lap_real", "em_lap_imag"),
        ("-(k2 * em_real)", "-(k2 * em_imag)"), ("k2",), ("em_real",),
        features(field.real, field.imag), -k_squared * features(field.real, field.imag), (k_squared,))

    phases = rng.uniform(-np.pi, np.pi, (2, rows))
    k = rng.uniform(0.7, 2.3, (2, rows))
    epsilon = 4.0
    right, left = k * np.sin(phases)
    curl_e = right + left
    curl_h = np.sqrt(epsilon) * (left - right)
    add(4, "t04_maxwell", ("curl_h", "curl_e"), ("e_t", "h_t"),
        ("inverse_epsilon * curl_h", "-curl_e"), ("inverse_epsilon",), ("curl_e",),
        features(curl_h, curl_e), features(curl_h / epsilon, -curl_e), (1 / epsilon,))

    t = np.linspace(0, 28, rows)
    spring = -1.3
    damping = -0.12
    decay = damping / 2
    frequency = np.sqrt(-spring - decay**2)
    envelope = np.exp(decay * t)
    position = envelope * np.cos(frequency * t)
    speed = decay * position - frequency * envelope * np.sin(frequency * t)
    add(5, "t05_spring", ("q", "q_t"), ("q_tt",), ("k1 * q + damping * q_t",),
        ("k1", "damping"), ("q_t",), features(position, speed),
        features(spring * position + damping * speed), (spring, damping),
        train_frames=np.arange(320))

    frequency_hz = np.geomspace(1, 50_000, rows)
    frequency_hz = frequency_hz[rng.permutation(rows)]
    tau = 2e-3
    weights = (20., 55., 0.03)
    z = circuit_response(frequency_hz, tau, *weights)
    add(6, "t06_rlc", ("omega_tau", "omega_scaled"), ("z_re", "z_im"), RLC_FORMULAS,
        ("R0", "R1", "L_scaled"), ("omega_scaled",), circuit_columns(frequency_hz, tau),
        features(z.real, z.imag), weights)

    stretch = rng.uniform(1.05, 2.7, rows)
    modes = rng.choice(("UT", "ET", "PS"), rows)
    basis = np.empty((rows, 3))
    for mode in ("UT", "ET", "PS"):
        mask = modes == mode
        basis[mask] = yeoh_basis(stretch[mask], mode)
    weights = (0.32, 0.04, 0.003)
    add(7, "t07_yeoh", ("yeoh_1", "yeoh_2", "yeoh_3"), ("stress",), (YEOH_FORMULA,),
        ("C10", "C20", "C30"), ("yeoh_3",), basis, features(basis @ weights), weights)

    points = rng.uniform(0, 1, (rows, 3))
    t = rng.uniform(0, 3, rows)
    wave_speed = 1.15
    wavevectors = np.pi * np.array([[1, 1, 2], [2, 1, 1], [1, 3, 1]])
    frequencies = wave_speed * np.linalg.norm(wavevectors, axis=1)
    modes = np.sin(points @ wavevectors.T - t[:, None] * frequencies)
    derivatives = -modes @ (wavevectors**2)
    acceleration = -(modes @ frequencies**2)
    add(8, "t08_wave", ("wave_xx", "wave_yy", "wave_zz"), ("wave_tt",),
        ("c2 * (wave_xx + wave_yy + wave_zz)",), ("c2",), ("wave_zz",),
        derivatives, features(acceleration), (wave_speed**2,))

    t = np.linspace(0, 25, rows)
    damping = 0.16
    c2 = 1.45
    eigenvalue = 1.8
    frequency = np.sqrt(c2 * eigenvalue - damping**2)
    amplitude = np.exp(-damping * t) * np.cos(frequency * t)
    speed = -damping * amplitude - frequency * np.exp(-damping * t) * np.sin(frequency * t)
    mode_lap = -eigenvalue * amplitude
    add(9, "t09_membrane", ("mode_rate", "mode_lap"), ("mode_tt",),
        ("c2 * mode_lap - two_gamma * mode_rate",), ("c2", "two_gamma"), ("mode_rate",),
        features(speed, mode_lap), features(c2 * mode_lap - 2 * damping * speed),
        (c2, 2 * damping), train_frames=np.arange(320))

    bulk = rng.uniform(0.4, 1.5, rows)
    flux_x, flux_y = rng.normal(size=(2, rows))
    # Local pressure-balance samples with prescribed material and flux derivatives.
    add(10, "t10_acoustic", ("bulk", "flux_x", "flux_y"), ("acoustic_tt",), (ACOUSTIC_FORMULA,),
        (), ("flux_y",), features(bulk, flux_x, flux_y), features(bulk * (flux_x + flux_y)), ())

    divergence = rng.normal(size=(rows, 4))
    density = rng.uniform(0.6, 2.0, rows)
    mx, my = rng.normal(size=(2, rows))
    kinetic = (mx**2 + my**2) / (2 * density)
    energy = kinetic + rng.uniform(1.0, 4.0, rows)
    gamma_minus_one = 0.4
    # The flux divergences are observed features, so the graph does not reconstruct the flux law.
    add(11, "t11_euler", ("mass_div", "momentum_x_div", "momentum_y_div", "energy_div",
                         "rho", "momentum_x", "momentum_y", "energy"),
        ("rho_t", "momentum_x_t", "momentum_y_t", "energy_t", "pressure"),
        ("-mass_div", "-momentum_x_div", "-momentum_y_div", "-energy_div", EOS_FORMULA),
        ("gamma_minus_one",), ("momentum_y",), features(divergence, density, mx, my, energy),
        features(-divergence, gamma_minus_one * (energy - kinetic)), (gamma_minus_one,))


def published_cases(arrays, metadata):
    """Use a subset of published records with an explicit observation-to-equation map."""
    from openpyxl import load_workbook

    def add(topic, name, kind, inputs, outputs, formulas, parameters, zero_inputs, splits, **options):
        add_case(arrays, metadata, topic=topic, name=name, kind=kind, inputs=inputs, outputs=outputs,
                 formulas=formulas, parameters=parameters, zero_inputs=zero_inputs,
                 splits=splits, **options)

    with np.load(DATA / "05_spring.npz") as data:
        add(5, "t05_spring_measurement", "measurement", ("q", "q_t"), ("q_tt",),
            ("k1 * q + damping * q_t",), ("k1", "damping"), ("q_t",),
            partition(features(data["q"], data["q_t"]), features(data["q_tt"]), (556, 696)),
            train_frames=np.arange(556))

    with np.load(DATA / "06_rlc.npz") as data:
        frequencies = data["frequency_hz"]
        z = data["z_re"] + 1j * data["z_im"]
    order = np.random.default_rng(17).permutation(len(z))
    frequencies, z = frequencies[order], z[order]

    def calibration_cost(log_tau):
        # Conditional model. Calibrate only the denominator time constant on train.
        x = circuit_columns(frequencies[:30], np.exp(log_tau))
        a, b = x.T
        response = 1 / (1 + 1j * a)
        design = np.column_stack((np.ones(len(a)), response, 1j * b))
        system = np.vstack((design.real, design.imag))
        values = np.r_[z[:30].real, z[:30].imag]
        fitted, *_ = np.linalg.lstsq(system, values, rcond=None)
        return float(np.mean((system @ fitted - values)**2))

    calibration = minimize_scalar(calibration_cost, bounds=(-16, 2), method="bounded")
    if not calibration.success:
        raise RuntimeError("RLC time constant calibration failed")
    tau = float(np.exp(calibration.x))
    add(6, "t06_rlc_measurement", "measurement", ("omega_tau", "omega_scaled"), ("z_re", "z_im"),
        RLC_FORMULAS, ("R0", "R1", "L_scaled"), ("omega_scaled",),
        partition(circuit_columns(frequencies, tau), features(z.real, z.imag), (30, 39)))
    metadata[-1]["calibration"] = {"tau_train_only_s": tau}

    workbook = load_workbook(DATA / "07_treloar.xlsx", read_only=True, data_only=True)
    table = list(workbook["Sheet1"].iter_rows(min_row=6, max_col=9, values_only=True))
    workbook.close()
    mode_splits = []
    for mode, col in zip(("UT", "ET", "PS"), (0, 3, 6)):
        points = np.array([(row[col], row[col + 2]) for row in table
                           if isinstance(row[col], (int, float)) and isinstance(row[col + 2], (int, float))])
        rng = np.random.default_rng(31 + col)
        stretch, stress = points[rng.permutation(len(points))].T
        mode_splits.append(partition(yeoh_basis(stretch, mode), features(stress), (9, 11)))
    splits = [(np.concatenate([x for x, _ in split]), np.concatenate([y for _, y in split]))
              for split in zip(*mode_splits, strict=True)]
    add(7, "t07_yeoh_measurement", "measurement", ("yeoh_1", "yeoh_2", "yeoh_3"), ("stress",),
        (YEOH_FORMULA,), ("C10", "C20", "C30"), ("yeoh_3",), splits)

    with np.load(DATA / "11_euler_sample.npz") as data:
        train = data["eos_train"]
        test = data["eos_test"]
    add(11, "t11_euler_eos_published", "simulation", ("rho", "momentum_x", "momentum_y", "energy"),
        ("pressure",), (EOS_FORMULA,), ("gamma_minus_one",), ("momentum_y",),
        ((train[:700, :4], train[:700, 4:]), (train[700:, :4], train[700:, 4:]),
         (test[:, :4], test[:, 4:])))


def sampled_field_splits(x_fields, target, time, intervals, *, probes=8, flatten_components=False):
    """Keep splits temporal and choose the same interior probes in every interval."""
    cut = (slice(None), slice(3, -3), slice(3, -3), slice(3, -3))
    x_fields = [field[cut] for field in x_fields]
    target = target[cut]
    points = int(np.prod(target.shape[1:4]))
    locations = np.random.default_rng(42).choice(points, probes, replace=False)

    def select(field):
        channels = 1 if field.ndim == 4 else field.shape[-1]
        return field.reshape(len(field), points, channels)[:, locations]

    sampled_x = [select(field) for field in x_fields]
    sampled_y = select(target)
    splits = []
    for start, stop in intervals:
        rows = slice(start + 1, stop - 1)
        temporal = np.gradient(sampled_y[start:stop], time[start:stop], axis=0)[1:-1]
        predictors = [field[rows].reshape(-1, 1 if flatten_components else field.shape[-1])
                      for field in sampled_x]
        splits.append((features(*predictors),
                       temporal.reshape(-1, 1 if flatten_components else temporal.shape[-1])))
    start, stop = intervals[0]
    rows_per_frame = len(splits[0][0]) // (stop - start - 2)
    return splits, np.repeat(np.arange(start + 1, stop - 1), rows_per_frame)


def published_wave_case(arrays, metadata):
    with np.load(DATA / "originals/08_wave_meshkov.npz") as data:
        field = data["u"].astype(float)
        grid, time = [data[axis] for axis in "xyz"], data["t"]
    second_derivatives = []
    for i, axis in enumerate(grid, 1):
        gradient = np.gradient(field, axis, axis=i)
        second_derivatives.append(np.gradient(gradient, axis, axis=i))
    # Here the target is a second time derivative, calculated within each split.
    intervals = ((0, 180), (180, 240), (240, len(time)))
    splits = []
    for start, stop in intervals:
        wave_rate = np.gradient(field[start:stop], time[start:stop], axis=0)
        x_fields = [values[start:stop] for values in second_derivatives]
        parts, _ = sampled_field_splits(x_fields, wave_rate, time[start:stop], ((0, stop - start),))
        x, y = parts[0]
        # Drop the first and last derivative rows that touch one-sided time stencils.
        splits.append((x[8:-8], y[8:-8]))
    add_case(arrays, metadata, topic=8, name="t08_single_wave", kind="analytic",
             inputs=("wave_xx", "wave_yy", "wave_zz"), outputs=("wave_tt",),
             formulas=("c2 * (wave_xx + wave_yy + wave_zz)",), parameters=("c2",),
             zero_inputs=("wave_zz",), splits=splits, train_frames=np.repeat(np.arange(2, 178), 8))
