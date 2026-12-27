"""Waves on two-dimensional de Sitter space, for Ric'(g) and R'(g).

de Sitter space dS_2 is the hyperboloid x^2 + y^2 - z^2 = 1 in Minkowski space R^{2,1}:

    (x, y, z) = (cosh t cos phi, cosh t sin phi, sinh t),   g = -dt^2 + cosh^2 t dphi^2,

with scalar curvature R = 2 and Ric = g. In conformal time eta = arctan(sinh t) in (-pi/2, pi/2),

    g = sec^2(eta) (-d eta^2 + d phi^2),     Delta_g w = cos^2(eta) (-w_etaeta + w_phiphi).

In dimension two Ric(g) = R(g) g / 2 for every metric, hence

    Ric'(g) u = (R'(g) u / 2) g + (R / 2) u.

* Ric'(g) u = 0 with R != 0 forces u = w g, and then Delta_g w = 0: the massless wave
  equation w_etaeta = w_phiphi, conformally invariant, with no wake behind the front.
* R'(g)(w g) = -Delta_g w - R w = 0 (Example 10.1 of the paper): w_etaeta = w_phiphi + 2 sec^2(eta) w.

In both cases u is polarized along g, and the singularities of w travel along the light rays,
which on the hyperboloid are its straight rulings phi = a +- eta.

Usage:  python scripts/de_sitter.py      (writes de_sitter_waves.gif and de_sitter_waves.png)
"""
import os

import numpy as np


# ---------------------------------------------------------------- symbolic checks
def symbolic_checks():
    """Check R = 2, Ric = g, the conformal form of Delta_g and Ric'(g)u = (R'u/2) g + (R/2) u."""
    import sympy as sp

    t, p, e = sp.symbols("t phi epsilon", real=True)
    X = [t, p]

    def curvature(G):
        Gi = G.inv()
        Gam = [[[sum(Gi[k, l] * (sp.diff(G[l, i], X[j]) + sp.diff(G[l, j], X[i]) - sp.diff(G[i, j], X[l]))
                     for l in range(2)) / 2 for j in range(2)] for i in range(2)] for k in range(2)]
        Ric = sp.zeros(2, 2)
        for i in range(2):
            for j in range(2):
                Ric[i, j] = sum(sp.diff(Gam[k][i][j], X[k]) - sp.diff(Gam[k][i][k], X[j])
                                + sum(Gam[k][k][l] * Gam[l][i][j] - Gam[k][j][l] * Gam[l][i][k] for l in range(2))
                                for k in range(2))
        R = sum(Gi[i, j] * Ric[i, j] for i in range(2) for j in range(2))
        return Ric, R

    g = sp.Matrix([[-1, 0], [0, sp.cosh(t) ** 2]])
    Ric, R = curvature(g)
    out = {"R": sp.simplify(R), "Ric - g": sp.simplify(Ric - g)}

    # Delta_g in conformal time: w(t, phi) = f(eta(t), phi)
    f = sp.Function("f")
    eta = sp.atan(sp.sinh(t))
    w = f(eta, p)
    sq = sp.sqrt(-g.det())
    gi = g.inv()
    lap = sum(sp.diff(sq * gi[i, j] * sp.diff(w, X[j]), X[i]) for i in range(2) for j in range(2)) / sq
    E = sp.Symbol("E")
    fE = f(E, p)
    target = sp.cos(E) ** 2 * (-sp.diff(fE, E, 2) + sp.diff(fE, p, 2))
    diff = sp.simplify((lap - target.subs(E, eta)).doit())
    out["Delta_g - cos^2(eta)(-d_eta^2 + d_phi^2)"] = diff

    # linearization identity, for an arbitrary symmetric u
    u11, u12, u22 = (sp.Function(n)(t, p) for n in ("u11", "u12", "u22"))
    U = sp.Matrix([[u11, u12], [u12, u22]])
    Ric_e, R_e = curvature(g + e * U)
    dRic = sp.diff(Ric_e, e).subs(e, 0)
    dR = sp.diff(R_e, e).subs(e, 0)
    out["Ric'u - (R'u/2) g - (R/2) u"] = sp.simplify(dRic - dR / 2 * g - R / 2 * U)
    return out


# ---------------------------------------------------------------- solutions
def initial_profile(phi, a=0.0, width=0.35, alpha=0.6, depth=0.8):
    """A localized spike with a cusp |phi - a|^alpha at its tip (singular only at phi = a)."""
    s = 2 * np.sin((phi - a) / 2)
    return np.exp(-s ** 2 / (2 * width ** 2)) * (1 - depth * np.abs(s) ** alpha)


def solve(w0, etas, mass, eta_start=0.0, n_sub=8):
    """Solve w_etaeta = w_phiphi + mass * 2 sec^2(eta) w with w = w0, w_eta = 0 at eta_start.

    Exact in phi (each Fourier mode is an ODE in eta), RK4 in eta, forwards and backwards from
    eta_start.  etas: increasing grid with constant spacing that contains eta_start.
    """
    N = len(w0)
    m2 = np.fft.fftfreq(N, 1 / N) ** 2
    W0 = np.fft.fft(w0)
    if not mass:                                   # exact: W(eta) = W0 cos(m eta)
        return np.real(np.fft.ifft(W0[None] * np.cos(np.sqrt(m2)[None] * np.abs(etas - eta_start)[:, None]), axis=1))

    def acc(eta, W):
        return (-m2 + 2 / np.cos(eta) ** 2) * W

    out = np.empty((len(etas), N))
    j0 = int(np.argmin(np.abs(etas - eta_start)))
    out[j0] = w0
    d = etas[1] - etas[0]
    for direction in (1, -1):
        W, V, eta = W0.copy(), np.zeros_like(W0), etas[j0]
        h = direction * d / n_sub
        j = j0
        while 0 <= j + direction < len(etas):
            for _ in range(n_sub):
                k1w, k1v = V, acc(eta, W)
                k2w, k2v = V + h / 2 * k1v, acc(eta + h / 2, W + h / 2 * k1w)
                k3w, k3v = V + h / 2 * k2v, acc(eta + h / 2, W + h / 2 * k2w)
                k4w, k4v = V + h * k3v, acc(eta + h, W + h * k3w)
                W = W + h / 6 * (k1w + 2 * k2w + 2 * k3w + k4w)
                V = V + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
                eta += h
            j += direction
            out[j] = np.real(np.fft.ifft(W))
    return out


def track_fronts(phi, etas, w, a=0.0, eta_start=0.0, cutoff=40):
    """Position of the singular point on each side (largest high-frequency content), with the
    elapsed conformal time eta - eta_start, from 0.1 on (the light rays are phi = a +- elapsed)."""
    N = len(phi)
    m = np.abs(np.fft.fftfreq(N, 1 / N))
    hp = np.real(np.fft.ifft(np.fft.fft(w, axis=1) * (m > cutoff), axis=1))
    rows = []
    for j, eta in enumerate(etas - eta_start):
        if eta < 0.1:
            continue
        ang = np.angle(np.exp(1j * (phi - a)))
        right, left = ang > 0, ang < 0
        pr = ang[right][np.argmax(np.abs(hp[j, right]))]
        pl = ang[left][np.argmax(np.abs(hp[j, left]))]
        rows.append((eta, pr, pl))
    return np.array(rows)


# ---------------------------------------------------------------- picture
def hyperboloid(t, phi):
    T, P = np.meshgrid(t, phi, indexing="ij")
    return np.cosh(T) * np.cos(P), np.cosh(T) * np.sin(P), np.sinh(T)


def render(etas, phi, sols, titles, path_gif, path_png, a=0.0, eta_start=0.0, n_frames=72, every=2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    # display mesh (coarser than the solution grid)
    jt = np.arange(0, len(etas), every)
    kp = np.arange(0, len(phi), max(1, len(phi) // 160))
    kp = np.append(kp, kp[0])                       # close the circle
    tt = np.arcsinh(np.tan(etas[jt]))
    X, Y, Z = hyperboloid(tt, phi[kp])
    cmap = matplotlib.colormaps["RdBu_r"]
    # each circle t = const is coloured by w divided by its own maximum, so that the front stays
    # visible while the R' solution grows (its amplitude grows like cosh t)
    scaled = [sol[np.ix_(jt, kp)] / np.abs(sol[jt]).max(axis=1, keepdims=True) for sol in sols]

    # the two light rays from the singular point P at t0 = time(eta_start): the lines P + s v,
    # v = (-sin a, cos a, 0) +- d/dt, which lie on the hyperboloid (both straight lines through P)
    t0 = np.arcsinh(np.tan(eta_start))
    P = np.array([np.cosh(t0) * np.cos(a), np.cosh(t0) * np.sin(a), np.sinh(t0)])
    dt = np.array([np.sinh(t0) * np.cos(a), np.sinh(t0) * np.sin(a), np.cosh(t0)])
    s = np.linspace(0, (np.sinh(tt.max()) - np.sinh(t0)) / np.cosh(t0), 2)
    rulings = [P[:, None] + s[None] * (np.array([-np.sin(a), np.cos(a), 0]) * sgn + dt)[:, None] for sgn in (1, -1)]

    frame_etas = np.linspace(eta_start, etas[jt][-1], n_frames)
    frames = []
    for k, eta_now in enumerate(list(frame_etas) + [frame_etas[-1]] * 10):
        fig = plt.figure(figsize=(10, 5.2), dpi=100)
        t_now = np.arcsinh(np.tan(eta_now))
        for i, (vals, title) in enumerate(zip(scaled, titles)):
            ax = fig.add_subplot(1, 2, i + 1, projection="3d", computed_zorder=False)
            fc = cmap((vals + 1) / 2)
            fc[(etas[jt] > eta_now + 1e-9) | (etas[jt] < eta_start - 1e-9)] = (0.88, 0.88, 0.88, 0.35)
            ax.plot_surface(X, Y, Z, facecolors=fc, rstride=1, cstride=1,
                            linewidth=0, antialiased=False, shade=False)
            for rx, ry, rz in rulings:
                ax.plot(rx, ry, rz, color="k", lw=0.9, ls=(0, (4, 3)), zorder=10)
            ring = np.linspace(0, 2 * np.pi, 200)
            ax.plot(np.cosh(t_now) * np.cos(ring), np.cosh(t_now) * np.sin(ring), np.sinh(t_now) + 0 * ring,
                    color="k", lw=1.4, zorder=11)
            ax.view_init(elev=14, azim=np.degrees(a) - 20 + 40 * k / (n_frames + 10))
            lim = np.cosh(tt.max()) * 0.75
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-np.sinh(tt.max()), np.sinh(tt.max()))
            ax.set_box_aspect((1, 1, 1.25))
            ax.set_axis_off()
            ax.set_title(title, fontsize=12, pad=0)
        fig.text(0.5, 0.075, f"de Sitter space x² + y² − z² = 1,   time t = {t_now:+.2f}", ha="center", fontsize=11)
        fig.text(0.5, 0.025, "dashed: light rays from the singular point (the straight lines of the hyperboloid);  "
                             "colour: w on each circle t = const, scaled by its maximum", ha="center", fontsize=9.5)
        fig.subplots_adjust(left=0, right=1, top=0.93, bottom=0.1, wspace=0)
        fig.canvas.draw()
        im = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
        if k == int(0.8 * n_frames):
            fig.savefig(path_png, dpi=200)
        plt.close(fig)
        frames.append(im.convert("P", palette=Image.ADAPTIVE, colors=200))
    frames[0].save(path_gif, save_all=True, append_images=frames[1:], duration=90, loop=0, optimize=True)


def main(out_dir=".", N=1024, eta_max=1.3, n_eta=261, eta_start=-1.1):
    phi = np.linspace(0, 2 * np.pi, N, endpoint=False) - np.pi
    etas = np.linspace(-eta_max, eta_max, n_eta)
    w0 = initial_profile(phi)
    w_ric = solve(w0, etas, mass=False, eta_start=eta_start)
    w_r = solve(w0, etas, mass=True, eta_start=eta_start)
    titles = ["Ric'(g)u = 0:   u = w g,   □w = 0\n(the only solutions in dimension 2)",
              "R'(g)u = 0:   u = w g,   □w + 2w = 0\n(Example 10.1)"]
    render(etas, phi, [w_ric, w_r], titles,
           os.path.join(out_dir, "de_sitter_waves.gif"), os.path.join(out_dir, "de_sitter_waves.png"),
           eta_start=eta_start)
    return phi, etas, w_ric, w_r


if __name__ == "__main__":
    main()
