"""Two-dimensional background metrics, in coordinates (t, x), built with sympy.

A metric is given by its three components g_tt, g_tx, g_xx as sympy
expressions in the symbols t, x. From them we derive (symbolically, then
lambdify to numpy): the inverse metric, sqrt|det g|, the Christoffel symbols,
the scalar curvature R, and the Hamiltonian H = 1/2 g^{mu nu} xi_mu xi_nu of
the null bicharacteristics.

Conventions follow Ferri, "Geometric radiation", Section 2: R(X,Y)Z =
nabla_X nabla_Y Z - ..., Ric_{mu nu} = Riem^lambda_{lambda mu nu}... and in
dimension two Ric = R g / 2. With these conventions the round sphere has R > 0
and two-dimensional de Sitter space -dt^2 + cosh^2 t dx^2 has R = +2.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import sympy as sp

t, x = sp.symbols("t x", real=True)
COORDS = (t, x)


@dataclass
class Metric2D:
    name: str
    g_tt: sp.Expr
    g_tx: sp.Expr
    g_xx: sp.Expr
    lorentzian: bool
    description: str = ""
    _num: dict = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------ symbolic
    @property
    def matrix(self) -> sp.Matrix:
        return sp.Matrix([[self.g_tt, self.g_tx], [self.g_tx, self.g_xx]])

    def symbolic(self, simplify: bool | None = None) -> dict:
        """Symbolic geometry. ``simplify`` defaults to True only for metrics
        with few operations (sympy's simplify is slow on large expressions)."""
        if "sym" in self._num:
            return self._num["sym"]
        g = self.matrix
        if simplify is None:
            simplify = sum(sp.count_ops(e) for e in (self.g_tt, self.g_tx, self.g_xx)) < 20
        smp = sp.simplify if simplify else (lambda e: e)
        det = smp(g.det())
        ginv = g.inv().applyfunc(smp)
        sqrtg = sp.sqrt(det) if not self.lorentzian else sp.sqrt(-det)
        # Christoffel symbols Gamma^l_{mn}
        Gam = [[[smp(sum(ginv[l, k] * (sp.diff(g[k, m], COORDS[n])
                                               + sp.diff(g[k, n], COORDS[m])
                                               - sp.diff(g[m, n], COORDS[k])) / 2
                                 for k in range(2)))
                 for n in range(2)] for m in range(2)] for l in range(2)]
        # Riemann R^r_{s m n} = d_m Gam^r_{n s} - d_n Gam^r_{m s}
        #                        + Gam^r_{m l} Gam^l_{n s} - Gam^r_{n l} Gam^l_{m s}
        def riem(r, s_, m, n):
            e = sp.diff(Gam[r][n][s_], COORDS[m]) - sp.diff(Gam[r][m][s_], COORDS[n])
            e += sum(Gam[r][m][l] * Gam[l][n][s_] - Gam[r][n][l] * Gam[l][m][s_]
                     for l in range(2))
            return e
        # Ric_{s n} = R^r_{s r n}  (standard; equals the paper's convention)
        Ric = sp.Matrix(2, 2, lambda s_, n: smp(sum(riem(r, s_, r, n) for r in range(2))))
        R = smp(sum(ginv[a, b] * Ric[a, b] for a in range(2) for b in range(2)))
        out = dict(g=g, det=det, ginv=ginv, sqrtg=smp(sqrtg), Gam=Gam, Ric=Ric, R=R)
        self._num["sym"] = out
        return out

    # ------------------------------------------------------------- numeric
    def numeric(self) -> dict:
        """numpy callables f(t, x) (broadcasting).

        Only the three components and their first and second partial
        derivatives are differentiated symbolically (small expressions); the
        inverse metric, Christoffel symbols, curvature and the derivatives of
        g^{-1} are then assembled numerically, which stays fast for any metric."""
        if "fun" in self._num:
            return self._num["fun"]
        lam = lambda e: _broadcast(sp.lambdify(COORDS, e, "numpy"))
        comp = [[self.g_tt, self.g_tx], [self.g_tx, self.g_xx]]
        g0 = [[lam(comp[a][b]) for b in range(2)] for a in range(2)]
        g1 = [[[lam(sp.diff(comp[a][b], COORDS[c])) for c in range(2)] for b in range(2)]
              for a in range(2)]
        g2 = [[[[lam(sp.diff(comp[a][b], COORDS[c], COORDS[d])) for d in range(2)]
                for c in range(2)] for b in range(2)] for a in range(2)]

        def parts(tt, xx, first=True, second=True):
            G = np.array([[g0[a][b](tt, xx) for b in range(2)] for a in range(2)])
            dG = np.array([[[g1[a][b][c](tt, xx) for c in range(2)] for b in range(2)]
                           for a in range(2)]) if first else None
            ddG = np.array([[[[g2[a][b][c][d](tt, xx) for d in range(2)] for c in range(2)]
                             for b in range(2)] for a in range(2)]) if second else None
            det = G[0, 0] * G[1, 1] - G[0, 1] ** 2
            Gi = np.array([[G[1, 1], -G[0, 1]], [-G[0, 1], G[0, 0]]]) / det
            return G, dG, ddG, det, Gi

        def christoffel(Gi, dG):
            # Gam^l_{mn} = 1/2 g^{lk} (d_n g_km + d_m g_kn - d_k g_mn)
            low = 0.5 * (dG + np.einsum("knm...->kmn...", dG)
                         - np.einsum("mnk...->kmn...", dG))
            return np.einsum("lk...,kmn...->lmn...", Gi, low)

        def scalar_curvature(tt, xx):
            tt, xx = np.broadcast_arrays(np.asarray(tt, float), np.asarray(xx, float))
            G, dG, ddG, det, Gi = parts(tt, xx)
            Gam = christoffel(Gi, dG)
            # d_c Gam^l_{mn}: differentiate g^{-1} and d g
            dGi = -np.einsum("ab...,bcd...,ce...->aed...", Gi, dG, Gi)  # d_d g^{ae}
            low = 0.5 * (ddG + np.einsum("knmc...->kmnc...", ddG)
                         - np.einsum("mnkc...->kmnc...", ddG))
            low0 = 0.5 * (dG + np.einsum("knm...->kmn...", dG) - np.einsum("mnk...->kmn...", dG))
            dGam = (np.einsum("lkc...,kmn...->lmnc...", dGi, low0)
                    + np.einsum("lk...,kmnc...->lmnc...", Gi, low))
            # Ric_{sn} = d_r Gam^r_{ns} - d_n Gam^r_{rs} + Gam^r_{rl} Gam^l_{ns} - Gam^r_{nl} Gam^l_{rs}
            Ric = (np.einsum("rnsr...->sn...", dGam) - np.einsum("rrsn...->sn...", dGam)
                   + np.einsum("rrl...,lns...->sn...", Gam, Gam)
                   - np.einsum("rnl...,lrs...->sn...", Gam, Gam))
            return np.einsum("sn...,sn...->...", Gi, Ric)

        def gi(a, b):
            return lambda tt, xx: parts(*np.broadcast_arrays(
                np.asarray(tt, float), np.asarray(xx, float)), first=False, second=False)[4][a, b]

        def sqrtg(tt, xx):
            tt, xx = np.broadcast_arrays(np.asarray(tt, float), np.asarray(xx, float))
            det = g0[0][0](tt, xx) * g0[1][1](tt, xx) - g0[0][1](tt, xx) ** 2
            return np.sqrt(np.abs(det))

        def dginv(a, b, c):
            def f(tt, xx):
                tt, xx = np.broadcast_arrays(np.asarray(tt, float), np.asarray(xx, float))
                G, dG, ddG, det, Gi = parts(tt, xx, second=False)
                return -np.einsum("ab...,bd...,de...->ae...", Gi, dG[:, :, c], Gi)[a, b]
            return f

        def gam(l, m, n):
            def f(tt, xx):
                tt, xx = np.broadcast_arrays(np.asarray(tt, float), np.asarray(xx, float))
                G, dG, ddG, det, Gi = parts(tt, xx, second=False)
                return christoffel(Gi, dG)[l, m, n]
            return f

        fun = dict(g_tt=g0[0][0], g_tx=g0[0][1], g_xx=g0[1][1],
                   gi_tt=gi(0, 0), gi_tx=gi(0, 1), gi_xx=gi(1, 1),
                   sqrtg=sqrtg, R=scalar_curvature,
                   Gam=[[[gam(l, m, n) for n in range(2)] for m in range(2)] for l in range(2)],
                   dginv=[[[dginv(a, b, c) for c in range(2)] for b in range(2)]
                          for a in range(2)])
        self._num["fun"] = fun
        return fun

    def light_speeds(self, tt, xx):
        """Coordinate speeds dx/dt of the two null directions (Lorentzian)."""
        f = self.numeric()
        a, b, c = f["g_xx"](tt, xx), f["g_tx"](tt, xx), f["g_tt"](tt, xx)
        disc = np.sqrt(b ** 2 - a * c)
        return (-b - disc) / a, (-b + disc) / a


def _broadcast(fn):
    def wrapped(tt, xx):
        tt, xx = np.broadcast_arrays(np.asarray(tt, float), np.asarray(xx, float))
        out = fn(tt, xx)
        return np.broadcast_to(np.asarray(out, float), tt.shape).copy()
    return wrapped


# ------------------------------------------------------------------ catalog
def de_sitter() -> Metric2D:
    """Two-dimensional de Sitter space, g = -dt^2 + cosh^2(t) dx^2,
    x periodic of period 2 pi (global dS_2); R = 2."""
    return Metric2D("de Sitter", -sp.Integer(1), sp.Integer(0), sp.cosh(t) ** 2, True,
                    "g = -dt^2 + cosh^2 t dx^2  (R = 2)")


def euclidean_de_sitter() -> Metric2D:
    """Riemannian counterpart g = dt^2 + cosh^2(t) dx^2 (curvature -1, R = -2)."""
    return Metric2D("Riemannian", sp.Integer(1), sp.Integer(0), sp.cosh(t) ** 2, False,
                    "g = dt^2 + cosh^2 t dx^2  (R = -2)")


def perturbed_de_sitter(eps_N=0.2, eps_beta=0.3, eps_a=0.1) -> Metric2D:
    """g = -N^2 dt^2 + a^2 (dx + beta dt)^2: de Sitter with a localized lapse
    bump N, a shift beta and a warped scale factor a. Not conformally trivial
    in these coordinates, curvature not constant (0.34 < R < 3.4 on 0 <= t <= 3),
    off-diagonal g_tx != 0."""
    bump = lambda t0, x0, w: sp.exp(-((t - t0) ** 2 + 2 * (1 - sp.cos(x - x0))) / w)
    N = 1 + eps_N * bump(1.2, 0.6, 0.35)
    beta = eps_beta * bump(1.6, -0.7, 0.5)
    a = sp.cosh(t) * (1 + eps_a * bump(0.9, -0.2, 0.4))
    g_tt = -N ** 2 + a ** 2 * beta ** 2
    g_tx = a ** 2 * beta
    g_xx = a ** 2
    return Metric2D("perturbed de Sitter", g_tt, g_tx, g_xx, True,
                    "g = -N^2 dt^2 + a^2 (dx + beta dt)^2, localized N, beta, a")
