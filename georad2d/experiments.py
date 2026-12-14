"""The experiments of the README (driven by scripts/run_all.py)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import metrics as M
from .solvers import Grid, solve_wave, solve_elliptic, dx4
from .geometry import light_cone, point_source, tracefree_source, tangent_null_rays


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


# ----------------------------------------------------------- experiment 1
def exp_dichotomy(nx=1024, nt_ell=401, eps=0.03, p=(0.6, 0.0), t_max=2.5):
    """Same point source f0 = delta_g(p), Lorentzian dS_2 vs its Riemannian
    counterpart (Remark 13.2)."""
    ds, eu = M.de_sitter(), M.euclidean_de_sitter()
    grid = Grid(0.0, t_max, nx)
    lor = solve_wave(ds, grid, point_source(ds, [p], eps))
    te, xe, ue = solve_elliptic(eu, Grid(0.0, t_max, nx // 2), point_source(eu, [p], eps), nt_ell)
    cone = light_cone(ds, *p, t_max)
    # exact Lorentzian solution: indicator of the causal future J+(p),
    # eta = 2 arctan(tanh(t/2)) the conformal time of dS_2
    eta = lambda tt: 2 * np.arctan(np.tanh(tt / 2))
    TT, XX = np.meshgrid(lor.t, lor.x, indexing="ij")
    exact = (eta(TT) - eta(p[0]) - np.abs(wrap(XX - p[1])) > 0).astype(float)
    far = np.abs(eta(TT) - eta(p[0]) - np.abs(wrap(XX - p[1]))) > 6 * eps
    err_far = float(np.abs(lor.u - exact)[far & (TT > p[0] + 6 * eps)].max())
    return dict(t=lor.t, x=lor.x, u_lor=lor.u, t_ell=te, x_ell=xe, u_ell=ue,
                cone=[np.array(c) for c in cone], p=np.array(p), eps=eps,
                err_far=err_far, dt=lor.dt)


# ----------------------------------------------------------- experiment 2
def track_fronts(res, cones, points, window=0.15, delta=0.1):
    """For each null geodesic: deviation of the numerical front (maximum of
    |d_x u0|) from the geodesic, and the jump of u0 across it."""
    ux = dx4(res.u, res.x[1] - res.x[0])
    out = []
    all_geo = [(i, gg) for i, cone in enumerate(cones) for gg in cone]
    for i0, ((tp, xp), cone) in enumerate(zip(points, cones)):
        for (tg, xg) in cone:
            devs, jumps, times = [], [], []
            for k, tk in enumerate(res.t):
                if tk < tp + 0.15 or tk > tg[-1]:
                    continue
                xk = np.interp(tk, tg, xg)
                # skip times where a front of another source is nearby
                # (there the jumps of the two fronts overlap)
                near = any(ot is not tg and tk >= ot[0]
                           and abs(wrap(np.interp(tk, ot, ox) - xk)) < 2 * max(window, delta)
                           for i, (ot, ox) in all_geo)
                if near:
                    continue
                d = wrap(res.x - xk)
                sel = np.abs(d) < window
                j = np.argmax(np.abs(ux[k][sel]))
                devs.append(d[sel][j])
                side = np.sign(xk - np.interp(tk - 1e-3, tg, xg))  # front moves to `side`
                inner = np.interp(xk - side * delta, res.x, res.u[k], period=2 * np.pi)
                outer = np.interp(xk + side * delta, res.x, res.u[k], period=2 * np.pi)
                jumps.append(inner - outer)
                times.append(tk)
            out.append(dict(t=np.array(times), dev=np.array(devs), jump=np.array(jumps)))
    return out


def exp_curved(nx=1024, eps=0.03, t_max=3.0,
               points=((0.4, -1.6), (0.6, 0.4), (1.0, 2.2))):
    """Perturbed de Sitter metric (lapse, shift, warp): three point sources,
    fronts compared with the computed null geodesics."""
    g = M.perturbed_de_sitter()
    res = solve_wave(g, Grid(0.0, t_max, nx), point_source(g, list(points), eps))
    cones = [light_cone(g, tp, xp, t_max) for (tp, xp) in points]
    fronts = track_fronts(res, cones, points)
    T, X = np.meshgrid(np.linspace(0, t_max, 241), res.x[::4], indexing="ij")
    Rmap = g.numeric()["R"](T, X)
    return dict(t=res.t, x=res.x, u=res.u, ut=res.ut, cones=cones, points=np.array(points),
                fronts=fronts, eps=eps, R_t=T[:, 0], R_x=X[0], R=Rmap)


def exp_convergence(levels=((512, 0.06), (1024, 0.03), (2048, 0.015), (4096, 0.0075)),
                    t_max=3.0, points=((0.6, 0.4),)):
    """Refine h and eps together: front deviation and width -> 0, jump -> 1."""
    g = M.perturbed_de_sitter()
    cones = [light_cone(g, tp, xp, t_max) for (tp, xp) in points]
    rows = []
    for nx, eps in levels:
        res = solve_wave(g, Grid(0.0, t_max, nx), point_source(g, list(points), eps),
                         n_store=300)
        fr = track_fronts(res, cones, points, delta=max(0.05, 4 * eps))
        dev = max(float(np.abs(f["dev"]).max()) for f in fr)
        jump_err = max(float(np.abs(f["jump"] - 1).max()) for f in fr)
        # front width: distance over which u0 goes from 0.1 to 0.9, at t = t_max
        k = -1
        u = res.u[k]
        hx = res.x[1] - res.x[0]
        width = float(np.sum((u > 0.1) & (u < 0.9)) * hx / len(fr))
        rows.append(dict(nx=nx, h=float(hx), eps=eps, dev=dev, jump_err=jump_err, width=width))
    return rows


# ----------------------------------------------------------- experiment 3
def exp_tracefree(nx=1024, nt_ell=401, t_max=2.5, centre=(0.7, 0.0), radius=0.25,
                  sharpness=0.02):
    """f0 = 0, f1 trace free and localized in a disc. The trace-free part of
    the solution, u1 = 2 f1/R, stays in the disc; the conformal factor u0,
    driven by -div div(2 f1/R), radiates along null geodesics (Lorentzian) or
    stays smooth and localized (Riemannian)."""
    ds, eu = M.de_sitter(), M.euclidean_de_sitter()
    F, comps, R = tracefree_source(ds, *centre, radius, sharpness)
    lor = solve_wave(ds, Grid(0.0, t_max, nx), F)
    TT, XX = np.meshgrid(lor.t, lor.x, indexing="ij")
    u1 = {k: c(TT, XX) for k, c in comps.items()}
    Fe, comps_e, _ = tracefree_source(eu, *centre, radius, sharpness)
    te, xe, ue = solve_elliptic(eu, Grid(0.0, t_max, nx // 2), Fe, nt_ell)
    cones = [tangent_null_rays(ds, centre, radius, t_max)]
    return dict(t=lor.t, x=lor.x, u0=lor.u, u1_tt=u1["tt"], u1_tx=u1["tx"], u1_xx=u1["xx"],
                t_ell=te, x_ell=xe, u0_ell=ue, cones=cones,
                centre=np.array(centre), radius=radius)


# --------------------------------------------------------------------- I/O
def save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = {}
    meta = {}
    for k, v in obj.items():
        if k in ("cone", "cones"):
            cones = v if k == "cones" else [v]
            n = 0
            for i, cone in enumerate(cones):
                for j, (tg, xg) in enumerate(cone):
                    flat[f"geo_{i}_{j}_t"] = np.asarray(tg)
                    flat[f"geo_{i}_{j}_x"] = np.asarray(xg)
                    n += 1
            meta["n_cones"] = len(cones)
        elif k == "fronts":
            for i, f in enumerate(v):
                for kk, vv in f.items():
                    flat[f"front_{i}_{kk}"] = vv
            meta["n_fronts"] = len(v)
        elif isinstance(v, (int, float)):
            meta[k] = v
        else:
            flat[k] = np.asarray(v)
    flat["meta"] = np.asarray(json.dumps(meta))
    np.savez_compressed(path, **flat)


def load(path) -> dict:
    z = np.load(path)
    out = {k: z[k] for k in z.files if k != "meta"}
    out.update(json.loads(str(z["meta"])))
    cones = {}
    for k in list(out):
        if k.startswith("geo_") and k.endswith("_t"):
            _, i, j, _ = k.split("_")
            cones.setdefault(int(i), {})[int(j)] = (out.pop(k), out.pop(k[:-1] + "x"))
    out["cones"] = [[c[j] for j in sorted(c)] for i, c in sorted(cones.items())]
    fronts = {}
    for k in list(out):
        if k.startswith("front_"):
            _, i, kk = k.split("_", 2)
            fronts.setdefault(int(i), {})[kk] = out.pop(k)
    if fronts:
        out["fronts"] = [fronts[i] for i in sorted(fronts)]
    return out
