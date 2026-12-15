"""Classical least-squares inverse baselines for reaction and convection.

The forward models are numerical rather than the closed-form solutions used by
the PINN data generator:
  * reaction: method-of-lines RK45 in time;
  * convection: Fourier pseudo-spectral evolution.
The unknown parameter is estimated from the same 20 noisy observations used by
the inverse PINN runs.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
X_RANGE = (0.0, 2.0 * np.pi)
T_RANGE = (0.0, 1.0)
TRUE = 5.0


def observations(pde: str, seed: int, noise: float, n_obs: int = 20):
    rng = np.random.default_rng(seed)
    x = rng.uniform(*X_RANGE, n_obs)
    t = rng.uniform(0.15, 1.0, n_obs)
    if pde == "reaction":
        u = np.exp(-(x - np.pi) ** 2 / (2 * (np.pi / 4) ** 2))
        u = u * np.exp(TRUE * t) / (1 + u * (np.exp(TRUE * t) - 1))
    else:
        u = np.sin(x - TRUE * t)
    if noise > 0:
        u = u + noise * np.maximum(np.abs(u), 1e-3) * rng.standard_normal(n_obs)
    return x, t, u


def reaction_profile(kappa: float, x: np.ndarray, t_eval: np.ndarray):
    x = np.asarray(x)
    u0 = np.exp(-(x - np.pi) ** 2 / (2 * (np.pi / 4) ** 2))
    t_eval = np.asarray(t_eval)
    sol = solve_ivp(
        lambda _t, y: kappa * y * (1.0 - y), (0.0, 1.0), u0,
        t_eval=np.unique(t_eval), method="RK45", rtol=1e-7, atol=1e-9,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    # map requested times to the unique t_eval order
    uniq = np.unique(t_eval)
    pos = np.searchsorted(uniq, t_eval)
    return sol.y[:, pos].T  # (nt, nx)


def reaction_obs(kappa: float, x_obs, t_obs):
    u = reaction_profile(kappa, np.linspace(*X_RANGE, 161), t_obs)
    x_grid = np.linspace(*X_RANGE, 161)
    pred = np.empty_like(x_obs)
    uniq = np.unique(t_obs)
    for tt in uniq:
        mask = t_obs == tt
        pred[mask] = np.interp(x_obs[mask], x_grid, u[mask][0])
    return pred


def reaction_fit(x_obs, t_obs, u_obs):
    def fun(k):
        return reaction_obs(float(k[0]), x_obs, t_obs) - u_obs
    res = least_squares(fun, [1.0], bounds=(0.1, 12.0),
                        xtol=1e-8, ftol=1e-8, max_nfev=200)
    return float(res.x[0])


def reaction_field(kappa: float):
    x = np.linspace(*X_RANGE, 101)
    t = np.linspace(*T_RANGE, 101)
    u = reaction_profile(kappa, x, t)
    u0 = np.exp(-(x - np.pi) ** 2 / (2 * (np.pi / 4) ** 2))
    exact = u0[None, :] * np.exp(TRUE * t)[:, None]
    exact = exact / (1 + u0[None, :] * (np.exp(TRUE * t)[:, None] - 1))
    rl1 = np.sum(np.abs(exact - u)) / np.sum(np.abs(exact))
    rl2 = np.sqrt(np.sum((exact - u) ** 2) / np.sum(exact ** 2))
    return float(rl1), float(rl2)


def convection_field(beta: float, x: np.ndarray, t: np.ndarray):
    x = np.asarray(x)
    t = np.asarray(t)
    dx = x[1] - x[0]
    freq = 2 * np.pi * np.fft.fftfreq(len(x), d=dx)
    uhat0 = np.fft.fft(np.sin(x))
    out = np.empty((len(t), len(x)))
    for i, tt in enumerate(t):
        out[i] = np.fft.ifft(uhat0 * np.exp(-1j * freq * beta * tt)).real
    return out


def convection_obs(beta: float, x_obs, t_obs):
    # evaluate on the observation coordinates directly through a fine grid
    x_grid = np.linspace(*X_RANGE, 161, endpoint=False)
    u = convection_field(beta, x_grid, t_obs)
    pred = np.empty_like(x_obs)
    for i in range(len(x_obs)):
        pred[i] = np.interp(x_obs[i], x_grid, u[i])
    return pred


def convection_fit(x_obs, t_obs, u_obs):
    # coarse scan handles the periodic phase ambiguity; least-squares refines it
    betas = np.linspace(0.1, 10.0, 199)
    sse = []
    for b in betas:
        r = convection_obs(float(b), x_obs, t_obs) - u_obs
        sse.append(float(np.dot(r, r)))
    b0 = float(betas[int(np.argmin(sse))])

    def fun(b):
        return convection_obs(float(b[0]), x_obs, t_obs) - u_obs
    res = least_squares(fun, [b0], bounds=(0.1, 10.0),
                        xtol=1e-8, ftol=1e-8, max_nfev=200)
    return float(res.x[0])


def convection_field_error(beta: float):
    x = np.linspace(*X_RANGE, 101, endpoint=False)
    t = np.linspace(*T_RANGE, 101)
    u = convection_field(beta, x, t)
    exact = np.sin(x[None, :] - TRUE * t[:, None])
    rl1 = np.sum(np.abs(exact - u)) / np.sum(np.abs(exact))
    rl2 = np.sqrt(np.sum((exact - u) ** 2) / np.sum(exact ** 2))
    return float(rl1), float(rl2)


def run_one(pde: str, noise: float, seed: int):
    x, t, u = observations(pde, seed, noise)
    t0 = time.perf_counter()
    if pde == "reaction":
        phat = reaction_fit(x, t, u)
        rl1, rl2 = reaction_field(phat)
    else:
        phat = convection_fit(x, t, u)
        rl1, rl2 = convection_field_error(phat)
    row = {
        "pde": pde,
        "method": "classical_least_squares",
        "seed": seed,
        "noise": noise,
        "n_obs": 20,
        "true_parameter": TRUE,
        "parameter_hat": phat,
        "relative_parameter_error": abs(phat - TRUE) / TRUE,
        "relative_L1": rl1,
        "relative_L2": rl2,
        "failure": bool(abs(phat - TRUE) / TRUE > 0.20),
        "wall_s": time.perf_counter() - t0,
    }
    tag = "reaction" if pde == "reaction" else "convection"
    name = "classical_%s_noise%d_s%d" % (tag, round(noise * 100), seed)
    (RUNS / (name + ".json")).write_text(json.dumps(row, indent=2),
                                        encoding="utf-8")
    print(name, json.dumps(row), flush=True)


def main():
    for pde in ("reaction", "convection"):
        for noise in (0.0, 0.01, 0.05):
            for seed in range(5):
                run_one(pde, noise, seed)


if __name__ == "__main__":
    main()
