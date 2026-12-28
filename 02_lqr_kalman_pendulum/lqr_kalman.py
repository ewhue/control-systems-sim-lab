"""
Module 02: Cart-Inverted-Pendulum Linearization, Rank/PBH Tests & LQR + Kalman Filter.

Features:
- Nonlinear cart-pole dynamics integrated with RK4
- Analytic upright equilibrium linearization (A, B, C, D) where only (x, theta) are measured
- Automated Kalman controllability/observability matrix rank + condition number check
  and PBH eigenvalue rank verification
- Discrete LQR via DARE + hand-coded discrete Kalman Filter vs noisy finite-difference feedback
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.linalg import solve_discrete_are

ROOT_DIR = Path(__file__).resolve().parents[1]


def cart_pole_params() -> dict:
    return {"M": 1.0, "m": 0.2, "l": 0.5, "g": 9.81, "b": 0.1}


def cart_pole_rhs(state: np.ndarray, u: float, p: dict) -> np.ndarray:
    """Nonlinear cart-inverted-pendulum ODE (theta=0 is upright)."""
    _, x_dot, th, th_dot = state
    M, m, l, g, b = p["M"], p["m"], p["l"], p["g"], p["b"]
    s, c = np.sin(th), np.cos(th)
    denom = M + m * (s ** 2)
    x_ddot = (u - b * x_dot + m * s * (l * th_dot ** 2 - g * c)) / denom
    th_ddot = (-u * c + b * x_dot * c - m * l * (th_dot ** 2) * c * s + (M + m) * g * s) / (l * denom)
    return np.array([x_dot, x_ddot, th_dot, th_ddot], dtype=np.float64)


def rk4_step(state: np.ndarray, u: float, dt: float, p: dict) -> np.ndarray:
    k1 = cart_pole_rhs(state, u, p)
    k2 = cart_pole_rhs(state + 0.5 * dt * k1, u, p)
    k3 = cart_pole_rhs(state + 0.5 * dt * k2, u, p)
    k4 = cart_pole_rhs(state + dt * k3, u, p)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def linearize_cart_pole(p: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Upright equilibrium linearization; measures position x and angle theta only."""
    p = p or cart_pole_params()
    M, m, l, g, b = p["M"], p["m"], p["l"], p["g"], p["b"]
    A = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, -b / M, -m * g / M, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, b / (M * l), (M + m) * g / (M * l), 0.0],
    ], dtype=np.float64)
    B = np.array([[0.0], [1.0 / M], [0.0], [-1.0 / (M * l)]], dtype=np.float64)
    C = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ], dtype=np.float64)
    D = np.zeros((2, 1), dtype=np.float64)
    return A, B, C, D


def check_kalman_and_pbh(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> dict:
    """Verify controllability & observability using both Kalman rank and PBH rank criteria."""
    n = A.shape[0]
    ctrb = np.hstack([np.linalg.matrix_power(A, k) @ B for k in range(n)])
    obsv = np.vstack([C @ np.linalg.matrix_power(A, k) for k in range(n)])

    eigvals = np.linalg.eigvals(A)
    pbh_ctrb_ranks = [
        int(np.linalg.matrix_rank(np.hstack([lam * np.eye(n) - A, B])))
        for lam in eigvals
    ]
    pbh_obsv_ranks = [
        int(np.linalg.matrix_rank(np.vstack([lam * np.eye(n) - A, C])))
        for lam in eigvals
    ]

    return {
        "n": n,
        "kalman_ctrb_rank": int(np.linalg.matrix_rank(ctrb)),
        "kalman_obsv_rank": int(np.linalg.matrix_rank(obsv)),
        "ctrb_cond": float(np.linalg.cond(ctrb)),
        "obsv_cond": float(np.linalg.cond(obsv)),
        "pbh_ctrb_full": all(r == n for r in pbh_ctrb_ranks),
        "pbh_obsv_full": all(r == n for r in pbh_obsv_ranks),
        "unstable_poles": [float(ev.real) for ev in eigvals if ev.real > 1e-8],
    }


def design_discrete_lqr(
    Ad: np.ndarray,
    Bd: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
) -> np.ndarray:
    P = solve_discrete_are(Ad, Bd, Q, R)
    return np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)


def simulate_pendulum_closed_loop(
    use_kalman: bool,
    q_diag: tuple[float, float, float, float] = (10.0, 1.0, 60.0, 2.0),
    r_val: float = 0.2,
    ts: float = 0.02,
    t_end: float = 5.0,
    seed: int = 42,
) -> dict:
    """Compare LQR + discrete Kalman Filter vs noisy finite-difference feedback on nonlinear plant."""
    p = cart_pole_params()
    A, B, C, D = linearize_cart_pole(p)
    Ad, Bd, Cd, _, _ = signal.cont2discrete((A, B, C, D), ts, method="zoh")

    Q_lqr = np.diag(q_diag)
    R_lqr = np.array([[r_val]])
    K = design_discrete_lqr(Ad, Bd, Q_lqr, R_lqr)

    # Noise covariance
    sigma_x, sigma_th = 0.012, 0.010
    R_kf = np.diag([sigma_x ** 2, sigma_th ** 2])
    Q_kf = np.diag([1e-5, 5e-3, 1e-5, 1e-2])

    rng = np.random.default_rng(seed)
    steps = int(round(t_end / ts))
    t = np.arange(steps) * ts

    x_true = np.array([0.0, 0.0, 0.14, 0.0], dtype=np.float64)
    x_hat = np.array([0.0, 0.0, 0.12, 0.0], dtype=np.float64)
    P_kf = np.eye(4) * 0.05
    y_prev = C @ x_true

    x_hist = np.zeros((steps, 4))
    x_hat_hist = np.zeros((steps, 4))
    u_hist = np.zeros(steps)

    for k in range(steps):
        y_meas = C @ x_true + np.array([rng.normal(0.0, sigma_x), rng.normal(0.0, sigma_th)])

        if use_kalman:
            # Measurement update
            S = Cd @ P_kf @ Cd.T + R_kf
            L_kf = P_kf @ Cd.T @ np.linalg.inv(S)
            x_est = x_hat + L_kf @ (y_meas - Cd @ x_hat)
            P_upd = (np.eye(4) - L_kf @ Cd) @ P_kf
        else:
            dx_fd = (y_meas[0] - y_prev[0]) / ts if k > 0 else 0.0
            dth_fd = (y_meas[1] - y_prev[1]) / ts if k > 0 else 0.0
            x_est = np.array([y_meas[0], dx_fd, y_meas[1], dth_fd], dtype=np.float64)
            y_prev = y_meas

        u = float(np.clip(-(K @ x_est)[0], -20.0, 20.0))
        x_hist[k] = x_true
        x_hat_hist[k] = x_est
        u_hist[k] = u

        x_true = rk4_step(x_true, u, ts, p)
        if use_kalman:
            x_hat = Ad @ x_est + (Bd.ravel() * u)
            P_kf = Ad @ P_upd @ Ad.T + Q_kf

    est_rmse = float(np.sqrt(np.mean((x_hist - x_hat_hist) ** 2)))
    angle_rmse = float(np.sqrt(np.mean(x_hist[:, 2] ** 2)))
    du_std = float(np.std(np.diff(u_hist)))
    return {
        "t": t,
        "x_true": x_hist,
        "x_est": x_hat_hist,
        "u": u_hist,
        "est_rmse": est_rmse,
        "angle_rmse": angle_rmse,
        "du_std": du_std,
    }


def run_all_and_plot(save_path: Path | None = None) -> dict:
    A, B, C, _ = linearize_cart_pole()
    rank_report = check_kalman_and_pbh(A, B, C)

    res_fd = simulate_pendulum_closed_loop(use_kalman=False)
    res_kf = simulate_pendulum_closed_loop(use_kalman=True)
    res_kf_smooth = simulate_pendulum_closed_loop(use_kalman=True, q_diag=(5.0, 1.0, 20.0, 1.0), r_val=1.5)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.0), dpi=160)
    axes[0, 0].plot(res_fd["t"], np.rad2deg(res_fd["x_true"][:, 2]), color="#d95f02", label=f"Noisy FD (RMSE={np.rad2deg(res_fd['angle_rmse']):.2f} deg)")
    axes[0, 0].plot(res_kf["t"], np.rad2deg(res_kf["x_true"][:, 2]), color="#1b9e77", linewidth=1.8, label=f"LQR + Kalman (RMSE={np.rad2deg(res_kf['angle_rmse']):.2f} deg)")
    axes[0, 0].plot(res_kf_smooth["t"], np.rad2deg(res_kf_smooth["x_true"][:, 2]), color="#386cb0", linestyle="--", label="LQR+KF (high R smooth)")
    axes[0, 0].set_title("Inverted Pendulum Angle Stabilization (Nonlinear RK4 Plant)")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Angle theta (deg)")
    axes[0, 0].grid(True, alpha=0.25)
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(res_fd["t"], res_fd["u"], color="#d95f02", alpha=0.75, label=f"FD du_std={res_fd['du_std']:.2f}N")
    axes[0, 1].plot(res_kf["t"], res_kf["u"], color="#1b9e77", linewidth=1.6, label=f"LQR+KF du_std={res_kf['du_std']:.2f}N")
    axes[0, 1].set_title("Control Force u(t): Actuator Jitter Suppression via Kalman Filtering")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Force u (N)")
    axes[0, 1].grid(True, alpha=0.25)
    axes[0, 1].legend(fontsize=8.5)

    axes[1, 0].plot(res_fd["t"], res_fd["x_est"][:, 3], color="#d95f02", alpha=0.55, label="Finite-Diff theta_dot")
    axes[1, 0].plot(res_kf["t"], res_kf["x_est"][:, 3], color="#1b9e77", linewidth=1.8, label="Kalman Est theta_dot")
    axes[1, 0].plot(res_kf["t"], res_kf["x_true"][:, 3], color="k", linestyle=":", linewidth=1.3, label="True theta_dot")
    axes[1, 0].set_title("Unmeasured Velocity Reconstruction (theta_dot)")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("Angular Velocity (rad/s)")
    axes[1, 0].grid(True, alpha=0.25)
    axes[1, 0].legend(fontsize=8)

    axes[1, 1].plot(res_kf["t"], res_kf["x_true"][:, 0], color="#1b9e77", linewidth=1.8, label="Cart Position x (LQR+KF)")
    axes[1, 1].plot(res_fd["t"], res_fd["x_true"][:, 0], color="#d95f02", linestyle="--", label="Cart Position x (FD)")
    axes[1, 1].set_title("Cart Position Stabilization x(t)")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_ylabel("Position x (m)")
    axes[1, 1].grid(True, alpha=0.25)
    axes[1, 1].legend(fontsize=8.5)

    plt.tight_layout()
    out = save_path or (ROOT_DIR / "assets" / "02_lqr_kalman_pendulum.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out)
    plt.close(fig)
    return {"rank": rank_report, "fd": res_fd, "kf": res_kf, "kf_smooth": res_kf_smooth, "plot": out}


def main() -> None:
    res = run_all_and_plot()
    rk = res["rank"]
    print(
        f"Rank Check: ctrb={rk['kalman_ctrb_rank']}/{rk['n']} (cond={rk['ctrb_cond']:.1f}, PBH={rk['pbh_ctrb_full']}), "
        f"obsv={rk['kalman_obsv_rank']}/{rk['n']} (cond={rk['obsv_cond']:.1f}, PBH={rk['pbh_obsv_full']})"
    )
    print("| Controller | Full-State Est RMSE | Angle RMSE (rad) | Control Jitter std(du) |")
    print("| :--- | :---: | :---: | :---: |")
    for name, r in (("Noisy Finite-Diff LQR", res["fd"]), ("LQR + Discrete Kalman", res["kf"]), ("LQR + KF (High-R Smooth)", res["kf_smooth"])):
        print(f"| `{name}` | {r['est_rmse']:.4f} | {r['angle_rmse']:.4f} | {r['du_std']:.4f} |")
    print(f"Saved plot: {res['plot']}")


if __name__ == "__main__":
    main()
