"""Null bicharacteristics and sources.

Null bicharacteristics: the Hamiltonian flow of H = 1/2 g^{mu nu}(x) xi_mu xi_nu
on {H = 0}; their projections are the null geodesics, the curves along which
Theorem 13.1(ii) of the paper says the singularities of u0 propagate.
"""
from __future__ import annotations

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from .metrics import Metric2D, t as T_SYM, x as X_SYM, COORDS


# ----------------------------------------------------------- geodesics
def null_covectors(metric: Metric2D, t0: float, x0: float):
    """The two future-directed null covectors (xi_t, xi_x) at (t0, x0),
    normalized by xi_x = +-1 (future: dt/ds > 0)."""
    f = metric.numeric()
    a, b, c = (float(f[k](t0, x0)) for k in ("gi_tt", "gi_tx", "gi_xx"))
    out = []
    for xi_x in (1.0, -1.0):
        # a xi_t^2 + 2 b xi_t xi_x + c xi_x^2 = 0
        disc = np.sqrt(b * b * xi_x ** 2 - a * c * xi_x ** 2)
        for xi_t in ((-b * xi_x + disc) / a, (-b * xi_x - disc) / a):
            tdot = a * xi_t + b * xi_x
            if tdot > 0:
                out.append((xi_t, xi_x))
    return out


def null_geodesic(metric: Metric2D, t0, x0, xi, t_end, n=400):
    """Integrate the Hamiltonian flow from (t0, x0; xi) until t = t_end.
    Returns arrays (t, x) with x unwrapped (not reduced mod 2 pi)."""
    f = metric.numeric()
    gi = [["gi_tt", "gi_tx"], ["gi_tx", "gi_xx"]]

    def rhs(s, y):
        tt, xx, p0, p1 = y
        p = (p0, p1)
        dq = [sum(f[gi[m][k]](tt, xx) * p[k] for k in range(2)) for m in range(2)]
        dp = [-0.5 * sum(f["dginv"][a][b][c](tt, xx) * p[a] * p[b]
                         for a in range(2) for b in range(2)) for c in range(2)]
        return [float(dq[0]), float(dq[1]), float(dp[0]), float(dp[1])]

    hit = lambda s, y: y[0] - t_end
    hit.terminal = True
    sol = solve_ivp(rhs, (0, 1e3), [t0, x0, xi[0], xi[1]], events=hit,
                    rtol=1e-10, atol=1e-12, max_step=0.05, dense_output=True)
    s_end = sol.t[-1]
    ss = np.linspace(0, s_end, n)
    y = sol.sol(ss)
    return y[0], y[1]


def light_cone(metric: Metric2D, t0, x0, t_end, n=400):
    """Both future null geodesics from (t0, x0)."""
    return [null_geodesic(metric, t0, x0, xi, t_end, n) for xi in null_covectors(metric, t0, x0)]


def tangent_null_rays(metric: Metric2D, centre, radius, t_end, n=400):
    """Future null geodesics tangent to the circle of the given radius around
    centre = (t_c, x_c) (coordinate circle). These carry the singularities of
    u0 produced by a source with a jump across the circle: the conormal of the
    circle is null exactly at the tangency points, and the bicharacteristic
    through a null covector is tangent to the circle there."""
    from scipy.optimize import brentq
    f = metric.numeric()
    tc, xc = centre

    def pt(th):
        return tc + radius * np.cos(th), xc + radius * np.sin(th)

    def q(th):                       # g(T, T), T = tangent of the circle
        tt, xx = pt(th)
        Tt, Tx = -np.sin(th), np.cos(th)
        return (f["g_tt"](tt, xx) * Tt ** 2 + 2 * f["g_tx"](tt, xx) * Tt * Tx
                + f["g_xx"](tt, xx) * Tx ** 2)

    ths = np.linspace(0, 2 * np.pi, 721)
    vals = np.array([float(q(th)) for th in ths])
    rays = []
    for i in np.nonzero(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]:
        th = brentq(lambda s: float(q(s)), ths[i], ths[i + 1])
        tt, xx = (float(v) for v in pt(th))
        T = np.array([-np.sin(th), np.cos(th)])
        if T[0] < 0:
            T = -T                   # future directed
        G = np.array([[float(f["g_tt"](tt, xx)), float(f["g_tx"](tt, xx))],
                      [float(f["g_tx"](tt, xx)), float(f["g_xx"](tt, xx))]])
        xi = G @ T                   # null covector dual to the tangent
        tdot = float(f["gi_tt"](tt, xx)) * xi[0] + float(f["gi_tx"](tt, xx)) * xi[1]
        if tdot < 0:
            xi = -xi
        rays.append(null_geodesic(metric, tt, xx, xi, t_end, n))
    return rays


# -------------------------------------------------------------- sources
def periodic_dist2(tt, xx, t0, x0):
    """(t - t0)^2 + 2(1 - cos(x - x0)): smooth, periodic, ~ |dt|^2 + |dx|^2."""
    return (tt - t0) ** 2 + 2 * (1 - np.cos(xx - x0))


def point_source(metric: Metric2D, points, eps):
    """f0 = sum_k delta_g(p_k), mollified at scale eps:
    f0 = phi_eps(t - t_k, x - x_k) / sqrt|g|, so that int f0 dvol_g = 1.
    Returns F(t, x) = 2 f0 (the right-hand side of (13.2) with f1 = 0)."""
    s = metric.numeric()["sqrtg"]

    def F(tt, xx):
        out = 0.0
        for (t0, x0) in points:
            out = out + np.exp(-periodic_dist2(tt, xx, t0, x0) / (2 * eps ** 2)) \
                / (2 * np.pi * eps ** 2)
        return 2 * out / s(tt, xx)
    return F


def tracefree_source(metric: Metric2D, t1, x1, radius, sharpness, amp=1.0):
    """A localized trace-free f1 (no f0):

        f1 = S - (1/2) tr_g(S) g,   S = amp * phi(t, x) dt (x) dt,
        phi = (1 - tanh((r^2 - radius^2) / (2 radius sharpness))) / 2,
        r^2 = periodic_dist2  (a smoothed indicator of a disc of the given
        radius, edge width ~ sharpness; written in r^2 so that it is smooth
        at the centre).

    Returns (F, u1_components, R) where F = -R'(g)(2 f1/R) = -div div(2 f1/R)
    is the right-hand side of (13.2), and u1 = 2 f1 / R is the trace-free part
    of the solution (dict of numpy callables for the components tt, tx, xx).
    Everything is computed symbolically with sympy, then lambdified."""
    S = metric.symbolic()
    g, ginv, s, Gam, R = S["g"], S["ginv"], S["sqrtg"], S["Gam"], S["R"]
    r2 = (T_SYM - t1) ** 2 + 2 * (1 - sp.cos(X_SYM - x1))
    phi = amp * (1 - sp.tanh((r2 - radius ** 2) / (2 * radius * sharpness))) / 2
    Smat = sp.Matrix([[phi, 0], [0, 0]])
    trS = sum(ginv[a, b] * Smat[a, b] for a in range(2) for b in range(2))
    f1 = Smat - trS * g / 2
    u1 = 2 * f1 / R
    # raise indices: h^{mn} = g^{ma} g^{nb} u1_ab
    hup = ginv * u1 * ginv
    # V^m = nabla_n h^{mn} = (1/s) d_n (s h^{mn}) + Gam^m_{na} h^{na}
    V = [sum(sp.diff(s * hup[m, n], COORDS[n]) for n in range(2)) / s
         + sum(Gam[m][n][a] * hup[n, a] for n in range(2) for a in range(2))
         for m in range(2)]
    divdiv = sum(sp.diff(s * V[m], COORDS[m]) for m in range(2)) / s
    lam = lambda e: _vec(sp.lambdify(COORDS, e, "numpy"))
    F_fun = lam(-divdiv)
    comps = {"tt": lam(u1[0, 0]), "tx": lam(u1[0, 1]), "xx": lam(u1[1, 1])}
    return F_fun, comps, lam(R)


def _vec(fn):
    def w(tt, xx):
        tt, xx = np.broadcast_arrays(np.asarray(tt, float), np.asarray(xx, float))
        return np.broadcast_to(np.asarray(fn(tt, xx), float), tt.shape).copy()
    return w
