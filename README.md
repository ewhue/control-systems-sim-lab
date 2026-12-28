# control-systems-sim-lab

**Pure-Python Classical & Modern Control Simulation Lab (`NumPy` · `SciPy` · `Matplotlib`)**

> Bridging data-science / numerical optimization foundations with closed-loop control theory: discrete anti-windup PID, pure delay phase-margin collapse, nonlinear inverted-pendulum linearization with Kalman/PBH rank verification, discrete `LQR + Kalman Filter`, high-frequency lead/lag noise amplification, and Smith dead-time compensation.

---

## 📂 Repository Structure

```text
control-systems-sim-lab/
├── 01_pid_antiwindup_delay/
│   ├── pid_sim.py               # Discrete PID anti-windup + delay Bode margin erosion
│   └── notes_845_classical.md   # Classical control exam & engineering notes
├── 02_lqr_kalman_pendulum/
│   ├── lqr_kalman.py            # Nonlinear cart-pole RK4, Kalman/PBH rank, DARE LQR + KF
│   └── notes_845_modern.md      # Modern control theory notes
├── 03_lead_lag_noise_vs_delay/
│   ├── compensator_study.py     # Lead vs Lag HF noise amplification + Smith predictor
│   └── notes_compensator.md     # Frequency-domain compensator notes
├── assets/                      # Generated simulation plots (embedded below)
├── tests/
│   └── test_control_laws.py     # 5 numerical verification assertions (pytest)
└── pyproject.toml
```

---

## 🔬 Modules & Measured Simulation Benchmarks

### Module 01: Anti-Windup Discrete PID & Sampling/Processing Delay Phase Margin

Simulates a ZOH-discretized 2nd-order plant $G(s) = \frac{2.0}{(0.6s+1)(0.15s+1)}$ ($T_s = 0.02\text{ s}$) with incomplete derivative-on-measurement and actuator saturation $u \in [-1.2, 1.2]$ (step setpoint $1.5$):

| Controller Mode | Overshoot (%) | Settling Time (s) | IAE |
| :--- | :---: | :---: | :---: |
| `naive` (no anti-windup) | 23.84% | 2.74 | 0.9321 |
| `separation` (integral separation) | 0.00% | 1.88 | 0.7396 |
| `clamping` (conditional integration) | **0.00%** | **1.54** | **0.6753** |
| `back_calc` (back-calculation) | 0.00% | 1.78 | 0.7221 |

- **Bode Delay Stability Boundary**: At crossover $\omega_c = 4.372\text{ rad/s}$, nominal phase margin is $PM_0 = 77.85^\circ$. Pure feedback/processing delay $\tau$ reduces phase margin linearly via $\Delta PM = -\omega_c \tau \cdot \frac{180^\circ}{\pi}$, yielding critical instability delay **$\tau_{\text{crit}} = 310.8\text{ ms}$** (demonstrating quantitatively why multi-second offline iterative algorithms cannot sit inside a fast closed-loop feedback path without bandwidth reduction or prediction).

![Module 01 Anti-Windup PID and Delay Margin](assets/01_pid_antiwindup_delay.png)

---

### Module 02: Inverted Pendulum Linearization, Rank/PBH Checks & LQR + Discrete Kalman Filter

Simulates the **nonlinear** cart-inverted-pendulum dynamics ($M=1.0\text{ kg}, m=0.2\text{ kg}, l=0.5\text{ m}, b=0.1$) via RK4 ($T_s=0.02\text{ s}$), measuring only cart position $x$ and pendulum angle $\theta$ under Gaussian sensor noise ($\sigma_x=0.012\text{ m}, \sigma_\theta=0.010\text{ rad}$):

- **Controllability & Observability Verification**:
  - Kalman Controllability Rank: **4/4** ($\kappa(\mathcal{C}) = 63.0$, PBH full-rank = `True`)
  - Kalman Observability Rank: **4/4** ($\kappa(\mathcal{O}) = 23.9$, PBH full-rank = `True`)

| Controller | Full-State Est RMSE | Angle RMSE (rad) | Control Jitter $\text{std}(\Delta u)$ |
| :--- | :---: | :---: | :---: |
| `Noisy Finite-Diff LQR` | 0.5292 | 0.0280 | 16.8092 |
| `LQR + Discrete Kalman` | **0.0518** | 0.0283 | **1.6332** |
| `LQR + KF (High-R Smooth)` | **0.0518** | 0.0314 | **0.9430** |

> Discretized Kalman state reconstruction reduces full-state estimation RMSE by **90.2%** and cuts actuator chattering $\text{std}(\Delta u)$ by **90.3%** relative to naive finite-difference velocity estimation.

![Module 02 LQR and Kalman Filter](assets/02_lqr_kalman_pendulum.png)

---

### Module 03: Lead vs. Lag High-Frequency Noise Amplification & Smith Dead-Time Compensation

1. **Lead vs. Lag Under Sensor Noise** on $G(s) = \frac{4}{s(s+2)}$ ($\sigma_n = 0.025$):
   - Lead compensator $C_{\text{lead}}(s) = 2.5\frac{0.25s+1}{0.04s+1}$ ($a=6.25 \implies +15.9\text{ dB}$ HF gain): `u_noise_std = 0.3986`
   - Lag compensator $C_{\text{lag}}(s) = 1.2\frac{1.2s+1}{6.0s+1}$ ($b=5.0 \implies -14.0\text{ dB}$ HF attenuation): **`u_noise_std = 0.0528`** (**86.8% lower control jitter**)
2. **Smith Predictor Dead-Time Compensation** on $G_p(s) = \frac{1.5}{(0.8s+1)(0.3s+1)} e^{-0.6s}$:
   - Standard PI-only: Overshoot **308.49%**, IAE **16.081**
   - PI + Smith Predictor: Overshoot **8.49%**, IAE **1.090**

![Module 03 Lead Lag Noise and Smith Predictor](assets/03_lead_lag_noise_smith.png)

---

## 🚀 Quick Start & Verification

```bash
pip install -e ".[dev]"

# Run all 5 numerical verification assertions
python -m pytest -v

# Regenerate individual simulation figures & tables
python 01_pid_antiwindup_delay/pid_sim.py
python 02_lqr_kalman_pendulum/lqr_kalman.py
python 03_lead_lag_noise_vs_delay/compensator_study.py
```

## 📄 License

MIT License
