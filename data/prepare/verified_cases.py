"""Map the five verified tables to the same graph and intervention API."""

import numpy as np

from data.prepare.collection import ACOUSTIC_FORMULA, DATA, add_case


def verified_cases(arrays, metadata):
    def add(file, topic, name, kind, inputs, outputs, formulas, parameters, zero_inputs):
        with np.load(DATA / "verified" / f"{file}.npz") as source:
            splits = [(source[f"{part}_x"], source[f"{part}_y"])
                      for part in ("train", "validation", "test")]
            frames = source.get("frames")
        add_case(arrays, metadata, topic=topic, name=name, kind=kind,
                 inputs=inputs, outputs=outputs, formulas=formulas,
                 parameters=parameters, zero_inputs=zero_inputs, splits=splits, train_frames=frames)

    add("ns2d", 1, "t01_ns2d_spectral", "simulation",
        ("omega_adv", "omega_lap"), ("omega_t",), ("nu * omega_lap - omega_adv",),
        ("nu",), ("omega_adv",))
    add("ns3d", 2, "t02_ns3d_taylor_green", "simulation",
        tuple(f"vort_{term}_{axis}" for term in ("adv", "stretch", "lap") for axis in "xyz"),
        ("omega_x_t", "omega_y_t", "omega_z_t"),
        tuple(f"nu * vort_lap_{axis} + vort_stretch_{axis} - vort_adv_{axis}" for axis in "xyz"),
        ("nu",), ("vort_stretch_x", "vort_stretch_y", "vort_stretch_z"))
    add("maxwell_frequency", 3, "t03_maxwell_plane_waves", "analytic",
        ("curl_h", "curl_e"), ("e_t", "h_t"), ("curl_h", "-curl_e"),
        (), ("curl_e",))
    add("maxwell_time", 4, "t04_maxwell_yee_steps", "simulation",
        ("curl_h", "curl_e"), ("e_t", "h_t"), ("inverse_epsilon * curl_h", "-curl_e"),
        ("inverse_epsilon",), ("curl_e",))
    add("acoustic_weak", 10, "t10_acoustic_averaged", "simulation",
        ("bulk", "flux_x", "flux_y"), ("acoustic_tt",), (ACOUSTIC_FORMULA,),
        (), ("flux_y",))
