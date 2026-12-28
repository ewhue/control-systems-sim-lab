"""
Module 01: Discrete PID Anti-Windup & Sampling/Processing Delay Phase-Margin Analysis.

Simulates a 2nd-order DC motor / inertial plant under actuator saturation:
- Compares Naive PID, Integral Separation, Clamping (Conditional Integration),
  and Back-Calculation Anti-Windup with derivative-on-measurement low-pass filtering.
- Computes open-loop Bode phase margin PM(tau) = PM_0 - omega_c * tau * 180 / pi
  and simulates closed-loop destabilization as pure delay tau grows (including
  vision/deblurring-scale latency bounds).
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

ROOT_DIR = Path(__file__).resolve().parents[1]


def discretize_plant(ts: float = 0.02) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """ZOH discretization of G(s) = 2.0 / ((0.6s + 1)(0.15s + 1))."""
    num = [2.0]
    den = [0.09, 0.75, 1.0]
    A, B, C, D = signal.tf2ss(num, den)
    Ad, Bd, Cd, Dd, _ = signal.cont2discrete((A, B, C, D), ts, method="zoh")
    return Ad, Bd, Cd, Dd


def simulate_antiwindup_pid(
    mode: str,
    ts: float = 0.02,
    t_end: float = 6.0,
    setpoint: float = 1.5,
    u_limit: float = 1.2,
    kp: float = 2.2,
    ki: float = 3.2,
    kd: float = 0.18,
    tf: float = 0.04,
) -> dict:
    """
    Run discrete PID with filtered derivative-on-measurement and actuator saturation.
    mode in {'naive', 'separation', 'clamping', 'back_calc'}.
    """
    Ad, Bd, Cd, _ = discretize_plant(ts)
    steps = int(round(t_end / ts))
    t = np.arange(steps) * ts

    x = np.zeros((2, 1))
    y_hist = np.zeros(steps)
    u_hist = np.zeros(steps)
    i_state = 0.0
    d_filt = 0.0
    y_prev = 0.0
    tt = 0.18  # back-calculation tracking time constant

    for k in range(steps):
        y = float((Cd @ x)[0, 0])
        y_hist[k] = y
        err = setpoint - y

        # Incomplete derivative on measurement (avoids setpoint derivative kick)
        alpha_d = tf / (tf + ts)
        dy_meas = (y - y_prev) / ts if k > 0 else 0.0
        d_filt = alpha_d * d_filt - (1.0 - alpha_d) * kd * dy_meas

        p_term = kp * err
        u_unsat = p_term + i_state + d_filt
        u_sat = float(np.clip(u_unsat, -u_limit, u_limit))

        if mode == "naive":
            i_state += ki * ts * err
        elif mode == "separation":
            if abs(err) <= 0.35 * setpoint:
                i_state += ki * ts * err
        elif mode == "clamping":
            saturated = abs(u_unsat - u_sat) > 1e-9
            same_sign = (err * u_unsat) > 0.0
            if not (saturated and same_sign):
                i_state += ki * ts * err
        elif mode == "back_calc":
            i_state += ki * ts * err + (ts / tt) * (u_sat - u_unsat)
        else:
            raise ValueError(f"Unknown anti-windup mode: {mode}")

        u_hist[k] = u_sat
        x = Ad @ x + Bd * u_sat
        y_prev = y

    overshoot_pct = max(0.0, (float(np.max(y_hist)) - setpoint) / setpoint * 100.0)
    band = 0.02 * setpoint
    outside = np.where(np.abs(y_hist - setpoint) > band)[0]
    settling_time = float(t[outside[-1]]) if len(outside) > 0 else 0.0
    trapz_fn = getattr(np, "trapezoid", np.trapz)
    iae = float(trapz_fn(np.abs(setpoint - y_hist), t))
    return {
        "mode": mode,
        "t": t,
        "y": y_hist,
        "u": u_hist,
        "overshoot_pct": overshoot_pct,
        "settling_time": settling_time,
        "iae": iae,
    }


def compute_bode_delay_margins(
    kp: float = 1.6,
    ki: float = 2.6,
    kd: float = 0.14,
    tf: float = 0.03,
) -> dict:
    """Compute gain crossover frequency omega_c, nominal PM_0, and critical delay tau_crit."""
    # L(s) = ((kd + kp*tf)s^2 + (kp + ki*tf)s + ki) / (s*(tf*s + 1)) * 2 / (0.09s^2 + 0.75s + 1)
    c_num = [kd + kp * tf, kp + ki * tf, ki]
    c_den = [tf, 1.0, 0.0]
    g_num = [2.0]
    g_den = [0.09, 0.75, 1.0]
    l_num = np.polymul(c_num, g_num)
    l_den = np.polymul(c_den, g_den)

    w = np.logspace(-1, 2, 4000)
    _, h = signal.freqs(l_num, l_den, worN=w)
    mag = np.abs(h)
    phase_deg = np.unwrap(np.angle(h)) * 180.0 / np.pi

    idx_wc = int(np.argmin(np.abs(mag - 1.0)))
    wc = float(w[idx_wc])
    pm0 = float(180.0 + phase_deg[idx_wc])
    tau_crit = float((pm0 * np.pi / 180.0) / wc)

    return {
        "w": w,
        "mag_db": 20.0 * np.log10(np.maximum(mag, 1e-12)),
        "phase_deg": phase_deg,
        "omega_c": wc,
        "pm0_deg": pm0,
        "tau_crit_s": tau_crit,
    }


def simulate_delayed_loop(
    tau_delay: float,
    ts: float = 0.01,
    t_end: float = 5.0,
    kp: float = 1.6,
    ki: float = 2.6,
    kd: float = 0.14,
    tf: float = 0.03,
) -> dict:
    """Simulate closed-loop step response with pure feedback/processing delay tau_delay."""
    Ad, Bd, Cd, _ = discretize_plant(ts)
    steps = int(round(t_end / ts))
    delay_steps = max(0, int(round(tau_delay / ts)))
    t = np.arange(steps) * ts

    x = np.zeros((2, 1))
    y_true = np.zeros(steps)
    y_buf = np.zeros(steps + delay_steps + 1)
    i_state = 0.0
    d_filt = 0.0
    y_meas_prev = 0.0
    setpoint = 1.0

    for k in range(steps):
        y = float((Cd @ x)[0, 0])
        y_true[k] = y
        y_buf[k + delay_steps] = y
        y_meas = y_buf[k]

        err = setpoint - y_meas
        alpha_d = tf / (tf + ts)
        dy_meas = (y_meas - y_meas_prev) / ts if k > 0 else 0.0
        d_filt = alpha_d * d_filt - (1.0 - alpha_d) * kd * dy_meas

        u_raw = kp * err + i_state + d_filt
        u_sat = float(np.clip(u_raw, -3.0, 3.0))
        if abs(u_raw - u_sat) <= 1e-9 or (err * u_raw) <= 0:
            i_state += ki * ts * err

        x = Ad @ x + Bd * u_sat
        y_meas_prev = y_meas

    return {"tau": tau_delay, "t": t, "y": y_true}


def run_all_and_plot(save_path: Path | None = None) -> dict:
    aw_modes = ["naive", "separation", "clamping", "back_calc"]
    aw_results = {m: simulate_antiwindup_pid(m) for m in aw_modes}
    bode = compute_bode_delay_margins()

    taus = [0.0, 0.05, 0.12, min(0.24, bode["tau_crit_s"] * 1.15)]
    delay_runs = [simulate_delayed_loop(tau) for tau in taus]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), dpi=160)
    colors = {
        "naive": "#d95f02",
        "separation": "#7570b3",
        "clamping": "#386cb0",
        "back_calc": "#1b9e77",
    }

    for m in aw_modes:
        r = aw_results[m]
        axes[0, 0].plot(r["t"], r["y"], color=colors[m], linewidth=1.8, label=f"{m} (OS={r['overshoot_pct']:.1f}%)")
        axes[0, 1].plot(r["t"], r["u"], color=colors[m], linewidth=1.5, label=m)

    axes[0, 0].axhline(1.5, color="k", linestyle="--", linewidth=1.0, alpha=0.6)
    axes[0, 0].set_title("Anti-Windup Step Response under Actuator Saturation (u in [-1.2, 1.2])")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Output y(t)")
    axes[0, 0].grid(True, alpha=0.25)
    axes[0, 0].legend(fontsize=8.5)

    axes[0, 1].set_title("Control Effort u(t) Recovery from Saturation")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Control u(t)")
    axes[0, 1].grid(True, alpha=0.25)
    axes[0, 1].legend(fontsize=8.5)

    tau_grid = np.linspace(0.0, bode["tau_crit_s"] * 1.35, 100)
    pm_curve = bode["pm0_deg"] - bode["omega_c"] * tau_grid * 180.0 / np.pi
    axes[1, 0].plot(tau_grid * 1000.0, pm_curve, color="#d95f02", linewidth=2.0)
    axes[1, 0].axhline(0.0, color="k", linestyle="--", linewidth=1.0)
    axes[1, 0].axvline(bode["tau_crit_s"] * 1000.0, color="#386cb0", linestyle=":", linewidth=1.4,
                       label=f"tau_crit = {bode['tau_crit_s']*1000:.1f} ms")
    axes[1, 0].set_title(f"Phase Margin Erosion vs Delay (wc={bode['omega_c']:.2f} rad/s, PM0={bode['pm0_deg']:.1f} deg)")
    axes[1, 0].set_xlabel("Processing / Sampling Delay tau (ms)")
    axes[1, 0].set_ylabel("Phase Margin PM(tau) [deg]")
    axes[1, 0].grid(True, alpha=0.25)
    axes[1, 0].legend()

    for dr in delay_runs:
        pm_eff = bode["pm0_deg"] - bode["omega_c"] * dr["tau"] * 180.0 / np.pi
        axes[1, 1].plot(dr["t"], dr["y"], linewidth=1.7, label=f"tau={dr['tau']*1000:.0f}ms (PM={pm_eff:.1f} deg)")
    axes[1, 1].axhline(1.0, color="k", linestyle="--", linewidth=1.0, alpha=0.6)
    axes[1, 1].set_title("Closed-Loop Destabilization as Feedback Latency Grows")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_ylabel("Output y(t)")
    axes[1, 1].grid(True, alpha=0.25)
    axes[1, 1].legend(fontsize=8)

    plt.tight_layout()
    out = save_path or (ROOT_DIR / "assets" / "01_pid_antiwindup_delay.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out)
    plt.close(fig)
    return {"antiwindup": aw_results, "bode": bode, "plot": out}


def main() -> None:
    res = run_all_and_plot()
    print("Module 01 - Anti-Windup PID Summary (setpoint=1.5, u_limit=1.2):")
    print("| Mode | Overshoot (%) | Settling Time (s) | IAE |")
    print("| :--- | :---: | :---: | :---: |")
    for m, r in res["antiwindup"].items():
        print(f"| `{m}` | {r['overshoot_pct']:.2f}% | {r['settling_time']:.2f} | {r['iae']:.4f} |")
    b = res["bode"]
    print(f"Bode Margin: omega_c={b['omega_c']:.3f} rad/s, PM_0={b['pm0_deg']:.2f} deg, tau_crit={b['tau_crit_s']*1000:.1f} ms")
    print(f"Saved plot: {res['plot']}")


if __name__ == "__main__":
    main()
