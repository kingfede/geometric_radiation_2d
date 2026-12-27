"""Consistency tests: run with `pytest -q` from the repository root."""
import os
import sys

import numpy as np
import pytest
import sympy as sp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from georad2d import metrics as M  # noqa: E402
from georad2d.solvers import Grid, solve_wave, solve_elliptic  # noqa: E402
from georad2d.geometry import point_source, light_cone, null_covectors  # noqa: E402

t, x = M.t, M.x


def test_curvature_conventions():
    T, X = np.meshgrid(np.linspace(0.1, 2, 7), np.linspace(-3, 3, 9), indexing="ij")
    assert np.allclose(M.de_sitter().numeric()["R"](T, X), 2.0)
    assert np.allclose(M.euclidean_de_sitter().numeric()["R"](T, X), -2.0)
    sphere = M.Metric2D("sphere", sp.Integer(1), sp.Integer(0), sp.sin(t) ** 2, False)
    assert np.allclose(sphere.numeric()["R"](T + 0.3, X), 2.0)


def test_numeric_curvature_matches_symbolic():
    g = M.Metric2D("test", -(1 + 0.3 * sp.sin(x) * sp.exp(-t ** 2)), 0.2 * sp.cos(x + t),
                   sp.cosh(t) ** 2 * (1 + 0.1 * sp.sin(2 * x)), True)
    Rs = sp.lambdify((t, x), g.symbolic(simplify=False)["R"], "numpy")
    pts = (np.array([0.1, 0.7, 1.3]), np.array([0.3, -1.0, 2.0]))
    assert np.allclose(g.numeric()["R"](*pts), Rs(*pts), rtol=1e-10)


def test_perturbed_metric_has_nonzero_curvature():
    T, X = np.meshgrid(np.linspace(0, 3, 121), np.linspace(-np.pi, np.pi, 160), indexing="ij")
    R = M.perturbed_de_sitter().numeric()["R"](T, X)
    assert R.min() > 0.3


def test_identity_13_1_in_dimension_two():
    """Ric'(g) u = 1/2 (R'(g) u g + R(g) u) for n = 2 (eq. (13.1)), checked
    symbolically by differentiating Ric(g + s u) at s = 0."""
    s = sp.symbols("s")
    g = sp.Matrix([[-1 - sp.Rational(1, 5) * sp.sin(x), sp.Rational(1, 10) * t],
                   [sp.Rational(1, 10) * t, 1 + t ** 2]])
    u = sp.Matrix([[sp.cos(x) * t, x * t], [x * t, sp.sin(t + x)]])

    def ric_and_R(gm):
        m = M.Metric2D("tmp", gm[0, 0], gm[0, 1], gm[1, 1], True)
        S = m.symbolic(simplify=False)
        return S["Ric"], S["R"]

    Ric_s, R_s = ric_and_R(g + s * u)
    dRic = Ric_s.diff(s).subs(s, 0)
    dR = sp.diff(R_s, s).subs(s, 0)
    _, R0 = ric_and_R(g)
    rhs = (dR * g + R0 * u) / 2
    for (tt, xx) in ((0.3, 0.2), (0.9, -1.1)):
        diff = (dRic - rhs).subs({t: tt, x: xx}).evalf()
        assert max(abs(float(v)) for v in diff) < 1e-9


def test_wave_solver_exact_de_sitter():
    """With f0 = delta_g(p), u0 is the indicator of the causal future of p
    (2D conformal invariance); away from the light cone the error is tiny."""
    ds = M.de_sitter()
    p, eps = (0.5, 0.0), 0.04
    res = solve_wave(ds, Grid(0.0, 2.0, 512), point_source(ds, [p], eps), n_store=100)
    eta = lambda tt: 2 * np.arctan(np.tanh(tt / 2))
    T, X = np.meshgrid(res.t, res.x, indexing="ij")
    d = eta(T) - eta(p[0]) - np.abs(X - p[1])
    far = (np.abs(d) > 6 * eps) & (T > p[0] + 6 * eps)
    assert np.abs(res.u - (d > 0))[far].max() < 1e-3


def test_elliptic_solver_manufactured_second_order():
    eu = M.euclidean_de_sitter()
    Tm = 2.0
    uex = sp.sin(sp.pi * t / Tm) * (sp.cos(x) + sp.sin(2 * x) / 2)
    S = eu.symbolic()
    gi, sg = S["ginv"], S["sqrtg"]
    lap = (sp.diff(sg * gi[0, 0] * sp.diff(uex, t), t) + sp.diff(sg * gi[1, 1] * sp.diff(uex, x), x)) / sg
    F = sp.lambdify((t, x), -lap, "numpy")
    U = sp.lambdify((t, x), uex, "numpy")
    errs = []
    for n in (64, 128):
        tt, xx, u = solve_elliptic(eu, Grid(0.0, Tm, n), F, n + 1)
        T, X = np.meshgrid(tt, xx, indexing="ij")
        errs.append(np.abs(u - U(T, X)).max())
    assert errs[1] < errs[0] / 3.5


def test_null_geodesics_are_null_and_match_de_sitter():
    ds = M.de_sitter()
    for xi in null_covectors(ds, 0.5, 0.0):
        f = ds.numeric()
        H = (f["gi_tt"](0.5, 0) * xi[0] ** 2 + 2 * f["gi_tx"](0.5, 0) * xi[0] * xi[1]
             + f["gi_xx"](0.5, 0) * xi[1] ** 2)
        assert abs(H) < 1e-12
    eta = lambda tt: 2 * np.arctan(np.tanh(tt / 2))
    for tg, xg in light_cone(ds, 0.5, 0.0, 2.0):
        assert np.allclose(np.abs(xg), eta(tg) - eta(0.5), atol=1e-7)


# ---- the hyperboloid animation (scripts/de_sitter.py)
def _de_sitter():
    import importlib.util, pathlib
    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "de_sitter.py"
    spec = importlib.util.spec_from_file_location("de_sitter", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_de_sitter_symbolic():
    import sympy as sp
    out = _de_sitter().symbolic_checks()
    assert out["R"] == 2
    for key, val in out.items():
        if key != "R":
            assert sp.simplify(val) == 0 or val == sp.zeros(2, 2), key


def test_de_sitter_fronts_on_light_rays():
    import numpy as np
    DS = _de_sitter()
    phi = np.linspace(0, 2 * np.pi, 512, endpoint=False) - np.pi
    etas = np.linspace(-1.3, 1.3, 131)
    w0 = DS.initial_profile(phi)
    for mass in (False, True):
        w = DS.solve(w0, etas, mass, eta_start=-1.1)
        fr = DS.track_fronts(phi, etas, w, eta_start=-1.1, cutoff=20)
        ok = fr[:, 0] < np.pi - 0.3
        err = np.maximum(np.abs(fr[ok, 1] - fr[ok, 0]), np.abs(fr[ok, 2] + fr[ok, 0]))
        assert err.max() < 1.5 * (phi[1] - phi[0])
