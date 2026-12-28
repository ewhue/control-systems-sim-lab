"""Numerical verification assertions across all 3 control simulation modules."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT_DIR / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pid_sim = _load_module("pid_sim", "01_pid_antiwindup_delay/pid_sim.py")
lqr_kalman = _load_module("lqr_kalman", "02_lqr_kalman_pendulum/lqr_kalman.py")
comp_study = _load_module("compensator_study", "03_lead_lag_noise_vs_delay/compensator_study.py")


def test_antiwindup_reduces_overshoot_and_settling_time():
    naive = pid_sim.simulate_antiwindup_pid("naive")
    clamping = pid_sim.simulate_antiwindup_pid("clamping")
    back_calc = pid_sim.simulate_antiwindup_pid("back_calc")

    assert clamping["overshoot_pct"] < naive["overshoot_pct"]
    assert back_calc["overshoot_pct"] < naive["overshoot_pct"]
    assert back_calc["settling_time"] < naive["settling_time"]


def test_bode_delay_phase_margin_formula_and_instability():
    bode = pid_sim.compute_bode_delay_margins()
    assert bode["pm0_deg"] > 20.0
    assert bode["tau_crit_s"] > 0.05

    # Formula check: PM(tau_crit) == 0 within numerical tolerance
    pm_at_crit = bode["pm0_deg"] - bode["omega_c"] * bode["tau_crit_s"] * 180.0 / np.pi
    assert abs(pm_at_crit) < 1e-6

    # Delay below critical stabilizes; delay well above critical oscillates/diverges from target
    stable_run = pid_sim.simulate_delayed_loop(0.02)
    unstable_run = pid_sim.simulate_delayed_loop(bode["tau_crit_s"] * 1.4)
    assert abs(stable_run["y"][-1] - 1.0) < 0.05
    assert np.std(unstable_run["y"][-100:]) > 0.1


def test_cart_pendulum_kalman_and_pbh_full_rank():
    A, B, C, _ = lqr_kalman.linearize_cart_pole()
    report = lqr_kalman.check_kalman_and_pbh(A, B, C)

    assert len(report["unstable_poles"]) == 1
    assert report["kalman_ctrb_rank"] == 4
    assert report["kalman_obsv_rank"] == 4
    assert report["pbh_ctrb_full"] is True
    assert report["pbh_obsv_full"] is True


def test_lqr_plus_kalman_beats_noisy_finite_difference_feedback():
    res_fd = lqr_kalman.simulate_pendulum_closed_loop(use_kalman=False)
    res_kf = lqr_kalman.simulate_pendulum_closed_loop(use_kalman=True)

    assert res_kf["est_rmse"] < res_fd["est_rmse"] * 0.5
    assert res_kf["du_std"] < res_fd["du_std"] * 0.5
    assert abs(res_kf["x_true"][-1, 2]) < 0.05


def test_lag_reduces_high_freq_noise_and_smith_reduces_delayed_overshoot():
    ll = comp_study.simulate_lead_vs_lag_noise()
    assert ll["lag"]["u_noise_std"] < ll["lead"]["u_noise_std"] * 0.35

    sm = comp_study.simulate_smith_predictor()
    assert sm["smith"]["overshoot_pct"] < sm["pi_only"]["overshoot_pct"]
    assert sm["smith"]["iae"] < sm["pi_only"]["iae"]
