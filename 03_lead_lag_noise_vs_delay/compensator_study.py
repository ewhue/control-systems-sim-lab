"""
Module 03: Lead vs Lag High-Frequency Noise Amplification & Smith Predictor Dead-Time Compensation.

Covers two high-frequency 845 interview topics:
1. Why Lead compensation amplifies high-frequency sensor noise by +20*log10(a) dB
   compared to Lag compensation (high-frequency attenuation) on G(s) = 4 / (s(s+2)).
2. How a Smith Predictor removes pure dead-time e^{-tau s} from the inner loop
   characteristic equation for a delayed process G_p(s) = 1.5 / ((0.8s+1)(0.3s+1)) e^{-0.6s}.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

ROOT_DIR = Path(__file__).resolve().parents[1]


def simulate_lead_vs_lag_noise(
    ts: float = 0.005,
    t_end: float = 6.0,
    noise_std: float = 0.025,
    seed: int = 101,
) -> dict:
    """
    Plant G(s) = 4 / (s(s+2)).
    Compare:
    - Lead compensator C_lead(s) = 2.5 * (0.25s + 1) / (0.04s + 1)  (a = 6.25 -> +15.9 dB HF gain)
    - Lag compensator  C_lag(s)  = 1.2 * (1.2s + 1) / (6.0s + 1)    (b = 5.0  -> -14.0 dB HF attenuation)
    """
    # Continuous Bode comparison
    g_num, g_den = [4.0], [1.0, 2.0, 0.0]
    lead_num, lead_den = [2.5 * 0.25, 2.5], [0.04, 1.0]
    lag_num, lag_den = [1.2 * 1.2, 1.2], [6.0, 1.0]

    w = np.logspace(-1, 3, 600)
    _, h_lead_c = signal.freqs(lead_num, lead_den, worN=w)
    _, h_lag_c = signal.freqs(lag_num, lag_den, worN=w)

    # Discretize plant & compensators for closed-loop noisy simulation via state-space
    Ap, Bp, Cp, Dp, _ = signal.cont2discrete(signal.tf2ss(g_num, g_den), ts, method="zoh")
    Ac_lead, Bc_lead, Cc_lead, Dc_lead, _ = signal.cont2discrete(signal.tf2ss(lead_num, lead_den), ts, method="tustin")
    Ac_lag, Bc_lag, Cc_lag, Dc_lag, _ = signal.cont2discrete(signal.tf2ss(lag_num, lag_den), ts, method="tustin")

    steps = int(round(t_end / ts))
    t = np.arange(steps) * ts
    noise = np.random.default_rng(seed).normal(0.0, noise_std, size=steps)

    def _run_comp(Ac, Bc, Cc, Dc):
        xp = np.zeros((2, 1))
        xc = np.zeros((1, 1))
        y_out = np.zeros(steps)
        u_out = np.zeros(steps)
        for k in range(steps):
            y = float((Cp @ xp)[0, 0])
            y_out[k] = y
            err = 1.0 - (y + noise[k])
            u = float((Cc @ xc + Dc * err)[0, 0])
            u_out[k] = u
            xc = Ac @ xc + Bc * err
            xp = Ap @ xp + Bp * u
        steady_u_std = float(np.std(u_out[int(0.5 * steps) :]))
        y_rms_err = float(np.sqrt(np.mean((1.0 - y_out[int(0.6 * steps) :]) ** 2)))
        return {"y": y_out, "u": u_out, "u_noise_std": steady_u_std, "steady_rmse": y_rms_err}

    r_lead = _run_comp(Ac_lead, Bc_lead, Cc_lead, Dc_lead)
    r_lag = _run_comp(Ac_lag, Bc_lag, Cc_lag, Dc_lag)
    return {
        "w": w,
        "lead_mag_db": 20.0 * np.log10(np.abs(h_lead_c)),
        "lag_mag_db": 20.0 * np.log10(np.abs(h_lag_c)),
        "t": t,
        "lead": r_lead,
        "lag": r_lag,
    }


def simulate_smith_predictor(
    tau_delay: float = 0.6,
    ts: float = 0.02,
    t_end: float = 10.0,
) -> dict:
    """
    Delayed plant G(s) = 1.5 / ((0.8s+1)(0.3s+1)) * e^{-0.6s}.
    Compare standard PI controller vs PI + Smith Predictor.
    """
    num, den = [1.5], [0.24, 1.1, 1.0]
    Ap, Bp, Cp, _, _ = signal.cont2discrete(signal.tf2ss(num, den), ts, method="zoh")
    delay_steps = int(round(tau_delay / ts))
    steps = int(round(t_end / ts))
    t = np.arange(steps) * ts

    kp, ki = 1.8, 1.6

    def _run(use_smith: bool):
        xp = np.zeros((2, 1))
        xm = np.zeros((2, 1))
        u_hist = np.zeros(steps + delay_steps + 1)
        y_hist = np.zeros(steps)
        ym_hist = np.zeros(steps + delay_steps + 1)
        i_state = 0.0
        for k in range(steps):
            y_real = float((Cp @ xp)[0, 0])
            y_hist[k] = y_real

            if use_smith:
                ym_nodelay = float((Cp @ xm)[0, 0])
                ym_hist[k + delay_steps] = ym_nodelay
                ym_delayed = ym_hist[k]
                y_fb = ym_nodelay + (y_real - ym_delayed)
            else:
                y_fb = y_real

            err = 1.0 - y_fb
            u = float(np.clip(kp * err + i_state, -4.0, 4.0))
            i_state += ki * ts * err
            u_hist[k + delay_steps] = u
            u_delayed = u_hist[k]

            xp = Ap @ xp + Bp * u_delayed
            if use_smith:
                xm = Ap @ xm + Bp * u

        overshoot = max(0.0, (float(np.max(y_hist)) - 1.0) * 100.0)
        trapz_fn = getattr(np, "trapezoid", np.trapz)
        iae = float(trapz_fn(np.abs(1.0 - y_hist), t))
        return {"y": y_hist, "overshoot_pct": overshoot, "iae": iae}

    return {
        "t": t,
        "tau_delay": tau_delay,
        "pi_only": _run(False),
        "smith": _run(True),
    }


def run_all_and_plot(save_path: Path | None = None) -> dict:
    ll = simulate_lead_vs_lag_noise()
    sm = simulate_smith_predictor()

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.0), dpi=160)

    axes[0, 0].semilogx(ll["w"], ll["lead_mag_db"], color="#d95f02", linewidth=1.8, label="Lead C(s): +15.9 dB HF gain")
    axes[0, 0].semilogx(ll["w"], ll["lag_mag_db"], color="#1b9e77", linewidth=1.8, label="Lag C(s): -14.0 dB HF attenuation")
    axes[0, 0].axhline(0.0, color="k", linestyle="--", alpha=0.5)
    axes[0, 0].set_title("Compensator Bode Magnitude: High-Frequency Gain vs Attenuation")
    axes[0, 0].set_xlabel("Frequency omega (rad/s)")
    axes[0, 0].set_ylabel("Magnitude (dB)")
    axes[0, 0].grid(True, which="both", alpha=0.25)
    axes[0, 0].legend(fontsize=8.5)

    axes[0, 1].plot(ll["t"], ll["lead"]["u"], color="#d95f02", alpha=0.75, label=f"Lead u_std={ll['lead']['u_noise_std']:.3f}")
    axes[0, 1].plot(ll["t"], ll["lag"]["u"], color="#1b9e77", linewidth=1.6, label=f"Lag u_std={ll['lag']['u_noise_std']:.3f}")
    axes[0, 1].set_title("Control Effort u(t) Under Sensor Noise (sigma=0.025)")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Control u(t)")
    axes[0, 1].grid(True, alpha=0.25)
    axes[0, 1].legend(fontsize=8.5)

    axes[1, 0].plot(ll["t"], ll["lead"]["y"], color="#d95f02", label="Lead Step Response")
    axes[1, 0].plot(ll["t"], ll["lag"]["y"], color="#1b9e77", label="Lag Step Response")
    axes[1, 0].axhline(1.0, color="k", linestyle="--", alpha=0.5)
    axes[1, 0].set_title("Output y(t): Lead Fast Rise vs Lag Smooth Steady-State")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("Output y(t)")
    axes[1, 0].grid(True, alpha=0.25)
    axes[1, 0].legend(fontsize=8.5)

    axes[1, 1].plot(sm["t"], sm["pi_only"]["y"], color="#d95f02", label=f"PI Only (OS={sm['pi_only']['overshoot_pct']:.1f}%, IAE={sm['pi_only']['iae']:.2f})")
    axes[1, 1].plot(sm["t"], sm["smith"]["y"], color="#386cb0", linewidth=2.0, label=f"Smith Predictor (OS={sm['smith']['overshoot_pct']:.1f}%, IAE={sm['smith']['iae']:.2f})")
    axes[1, 1].axhline(1.0, color="k", linestyle="--", alpha=0.5)
    axes[1, 1].set_title(f"Pure Dead-Time Compensation (tau = {sm['tau_delay']} s)")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_ylabel("Output y(t)")
    axes[1, 1].grid(True, alpha=0.25)
    axes[1, 1].legend(fontsize=8.5)

    plt.tight_layout()
    out = save_path or (ROOT_DIR / "assets" / "03_lead_lag_noise_smith.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out)
    plt.close(fig)
    return {"lead_lag": ll, "smith": sm, "plot": out}


def main() -> None:
    res = run_all_and_plot()
    ll = res["lead_lag"]
    sm = res["smith"]
    print(f"Lead vs Lag Sensor Noise: Lead u_noise_std={ll['lead']['u_noise_std']:.4f}, Lag u_noise_std={ll['lag']['u_noise_std']:.4f}")
    print(f"Smith Predictor (tau={sm['tau_delay']}s): PI-only OS={sm['pi_only']['overshoot_pct']:.2f}% (IAE={sm['pi_only']['iae']:.3f}) vs Smith OS={sm['smith']['overshoot_pct']:.2f}% (IAE={sm['smith']['iae']:.3f})")
    print(f"Saved plot: {res['plot']}")


if __name__ == "__main__":
    main()
