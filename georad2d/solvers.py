"""Solvers for the conformal factor in dimension two (Ferri, Section 13).

For n = 2, Ric'(g) u = f with u = u0 g + u1, f = f0 g + f1 (u1, f1 trace free)
and R(g) != 0 is equivalent to

    u1 = 2 f1 / R(g),                                   (algebraic)
    -Delta_g u0 = 2 f0 - R'(g)(2 f1 / R(g)) =: F,      (13.2)

where Delta_g = g^{mu nu} nabla_mu nabla_nu (the wave operator Box_g when g is
Lorentzian) and, for a trace-free h, R'(g) h = div div h  (by (3.3)).

* Lorentzian g: (13.2) is a wave equation, solved here as a Cauchy problem
  forward in t (u0 = 0 before the source acts), x periodic.
* Riemannian g: (13.2) is elliptic, solved as a boundary value problem on
  [t_min, t_max] x S^1 with u0 = 0 at t = t_min, t_max.

In divergence form,  Delta_g u = (1/s) d_mu ( s g^{mu nu} d_nu u ),  s = sqrt|g|.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from .metrics import Metric2D


# ----------------------------------------------------------------- grids
@dataclass
class Grid:
    t_min: float
    t_max: float
    nx: int
    x_period: float = 2 * np.pi

    def __post_init__(self):
        self.hx = self.x_period / self.nx
        self.x = -self.x_period / 2 + self.hx * np.arange(self.nx)


def dx4(u, h):
    """4th-order centred first derivative, periodic, along the last axis."""
    return (8 * (np.roll(u, -1, -1) - np.roll(u, 1, -1))
            - (np.roll(u, -2, -1) - np.roll(u, 2, -1))) / (12 * h)


# ------------------------------------------------------- Lorentzian solver
@dataclass
class WaveResult:
    t: np.ndarray          # stored times
    x: np.ndarray
    u: np.ndarray          # u0(t, x), shape (nt, nx)
    ut: np.ndarray         # d_t u0
    dt: float
    metric: str


def solve_wave(metric: Metric2D, grid: Grid, F, *, cfl: float = 0.4,
               n_store: int = 600, u_init=None, ut_init=None) -> WaveResult:
    """Box_g u = -F  (i.e. -Delta_g u = F), forward in t from grid.t_min.

    First-order form with the momentum density
        pi = s (g^{tt} u_t + g^{tx} u_x):
        u_t  = (pi/s - g^{tx} u_x) / g^{tt},
        pi_t = -s F - d_x[ s (g^{xt} u_t + g^{xx} u_x) ],
    4th-order finite differences in x, classical RK4 in t."""
    assert metric.lorentzian
    f = metric.numeric()
    x, h = grid.x, grid.hx
    # time step from the largest coordinate light speed over the slab
    T, X = np.meshgrid(np.linspace(grid.t_min, grid.t_max, 200), x, indexing="ij")
    v1, v2 = metric.light_speeds(T, X)
    vmax = float(np.max(np.abs(np.concatenate([v1.ravel(), v2.ravel()]))))
    dt = cfl * h / vmax
    nsteps = int(np.ceil((grid.t_max - grid.t_min) / dt))
    dt = (grid.t_max - grid.t_min) / nsteps

    def coeffs(tc):
        return (f["gi_tt"](tc, x), f["gi_tx"](tc, x), f["gi_xx"](tc, x), f["sqrtg"](tc, x))

    def ut_from(u, p, c):
        git, gix, gixx, s = c
        return (p / s - gix * dx4(u, h)) / git

    def rhs(tc, u, p):
        c = coeffs(tc)
        git, gix, gixx, s = c
        ux = dx4(u, h)
        ut = (p / s - gix * ux) / git
        flux = s * (gix * ut + gixx * ux)
        return ut, -s * F(tc, x) - dx4(flux, h)

    u = np.zeros(grid.nx) if u_init is None else u_init.copy()
    ut0 = np.zeros(grid.nx) if ut_init is None else ut_init.copy()
    c0 = coeffs(grid.t_min)
    p = c0[3] * (c0[0] * ut0 + c0[1] * dx4(u, h))

    every = max(1, nsteps // n_store)
    ts, us, uts = [grid.t_min], [u.copy()], [ut0.copy()]
    tc = grid.t_min
    for n in range(1, nsteps + 1):
        k1u, k1p = rhs(tc, u, p)
        k2u, k2p = rhs(tc + dt / 2, u + dt / 2 * k1u, p + dt / 2 * k1p)
        k3u, k3p = rhs(tc + dt / 2, u + dt / 2 * k2u, p + dt / 2 * k2p)
        k4u, k4p = rhs(tc + dt, u + dt * k3u, p + dt * k3p)
        u = u + dt / 6 * (k1u + 2 * k2u + 2 * k3u + k4u)
        p = p + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
        tc = grid.t_min + n * dt
        if n % every == 0 or n == nsteps:
            ts.append(tc)
            us.append(u.copy())
            uts.append(ut_from(u, p, coeffs(tc)))
    return WaveResult(np.array(ts), x.copy(), np.array(us), np.array(uts), dt, metric.name)


# ------------------------------------------------------- Riemannian solver
def solve_elliptic(metric: Metric2D, grid: Grid, F, nt: int):
    """-Delta_g u = F on [t_min, t_max] x S^1, u = 0 at t = t_min, t_max, for a
    Riemannian metric with g_tx = 0. Second-order conservative finite
    differences; returns (t, x, u) with u of shape (nt, nx)."""
    assert not metric.lorentzian
    f = metric.numeric()
    x, hx, nx = grid.x, grid.hx, grid.nx
    t = np.linspace(grid.t_min, grid.t_max, nt)
    ht = t[1] - t[0]
    ti = t[1:-1]
    m = len(ti)
    T, X = np.meshgrid(ti, x, indexing="ij")
    if np.abs(f["gi_tx"](T, X)).max() > 0:
        raise NotImplementedError("solve_elliptic assumes g_tx = 0")
    A = lambda tt, xx, key: f["sqrtg"](tt, xx) * f[key](tt, xx)
    s_c = f["sqrtg"](T, X)
    ctp = A(T + ht / 2, X, "gi_tt") / ht ** 2 / s_c
    ctm = A(T - ht / 2, X, "gi_tt") / ht ** 2 / s_c
    cxp = A(T, X + hx / 2, "gi_xx") / hx ** 2 / s_c
    cxm = A(T, X - hx / 2, "gi_xx") / hx ** 2 / s_c
    I, J = np.meshgrid(np.arange(m), np.arange(nx), indexing="ij")
    k = (I * nx + J).ravel()
    kxp = (I * nx + (J + 1) % nx).ravel()
    kxm = (I * nx + (J - 1) % nx).ravel()
    rows = [k, k, k]
    cols = [k, kxp, kxm]
    vals = [(ctp + ctm + cxp + cxm).ravel(), -cxp.ravel(), -cxm.ravel()]
    up, dn = I < m - 1, I > 0
    rows += [k[up.ravel()], k[dn.ravel()]]
    cols += [(k + nx)[up.ravel()], (k - nx)[dn.ravel()]]
    vals += [-ctp.ravel()[up.ravel()], -ctm.ravel()[dn.ravel()]]
    M = sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(m * nx, m * nx))
    sol = spla.spsolve(M.tocsc(), F(T, X).ravel())
    u = np.zeros((nt, nx))
    u[1:-1] = sol.reshape(m, nx)
    return t, x, u
