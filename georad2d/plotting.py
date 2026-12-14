"""Figures (plain matplotlib)."""
from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAGE_W = 7.2
LOR = "#2166ac"      # Lorentzian
RIE = "#b35806"      # Riemannian
GREY = "#555555"
GEO = "white"


def setup_style():
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "legend.frameon": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "savefig.dpi": 200, "savefig.bbox": "tight", "mathtext.fontset": "dejavusans",
    })


def letter(ax, s, dx=-0.2, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="bottom", ha="left")


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def draw_geodesics(ax, cones, color=GEO, lw=0.9, ls=(0, (4, 3)), **kw):
    """Plot unwrapped geodesics, split where they cross x = +-pi."""
    for cone in cones:
        for tg, xg in cone:
            xw = wrap(np.asarray(xg))
            jumps = np.nonzero(np.abs(np.diff(xw)) > np.pi)[0]
            for seg in np.split(np.arange(len(xw)), jumps + 1):
                ax.plot(xw[seg], np.asarray(tg)[seg], color=color, lw=lw, ls=ls, **kw)


def spacetime(ax, x, t, u, **kw):
    ext = (x[0], x[-1] + (x[1] - x[0]), t[0], t[-1])
    return ax.imshow(u, origin="lower", aspect="auto", extent=ext,
                     interpolation="bilinear", **kw)


def _xticks(ax):
    ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], ["−π", "−π/2", "0", "π/2", "π"])
    ax.set_xlabel("x")


# ------------------------------------------------------------------ figure 1
def fig_dichotomy(e1):
    setup_style()
    fig, axs = plt.subplots(1, 3, figsize=(PAGE_W, 2.6),
                            gridspec_kw=dict(width_ratios=[1, 1, 1.05], wspace=0.45))
    kw = dict(cmap="viridis", vmin=0, vmax=1.1)
    im = spacetime(axs[0], e1["x"], e1["t"], e1["u_lor"], **kw)
    draw_geodesics(axs[0], e1["cones"])
    spacetime(axs[1], e1["x_ell"], e1["t_ell"], e1["u_ell"], **kw)
    draw_geodesics(axs[1], e1["cones"], color="white", lw=0.6, ls=":", alpha=0.6)
    p = e1["p"]
    for ax in axs[:2]:
        ax.plot([p[1]], [p[0]], "o", ms=3.5, mfc="white", mec="k", mew=0.6)
        _xticks(ax)
        ax.set_ylabel("t")
    axs[0].set_title("Lorentzian (wave)")
    axs[1].set_title("Riemannian (elliptic)")
    cb = fig.colorbar(im, ax=axs[:2], shrink=0.9, pad=0.02, aspect=25)
    cb.set_label("conformal factor u₀")
    # profiles at a fixed time
    t_star = 2.0
    k = np.argmin(np.abs(e1["t"] - t_star))
    ke = np.argmin(np.abs(e1["t_ell"] - t_star))
    axs[2].plot(e1["x"], e1["u_lor"][k], color=LOR, lw=1.5, label="Lorentzian")
    axs[2].plot(e1["x_ell"], e1["u_ell"][ke], color=RIE, lw=1.5, label="Riemannian")
    axs[2].set_ylim(-0.05, 1.25)
    _xticks(axs[2])
    axs[2].set_ylabel(f"u₀(t = {t_star:g}, x)")
    axs[2].set_title("Jumps vs smooth tail")
    axs[2].legend(loc="upper left", fontsize=7)
    for ax, l in zip(axs, "abc"):
        letter(ax, l, dx=-0.3)
    return fig


# ------------------------------------------------------------------ figure 2
def fig_curved(e2):
    setup_style()
    fig, axs = plt.subplots(1, 3, figsize=(PAGE_W, 2.7),
                            gridspec_kw=dict(width_ratios=[1, 1, 1.05], wspace=0.85))
    imR = axs[0].imshow(e2["R"], origin="lower", aspect="auto", cmap="magma",
                        extent=(e2["R_x"][0], e2["R_x"][-1], e2["R_t"][0], e2["R_t"][-1]))
    draw_geodesics(axs[0], e2["cones"], color="white", lw=0.8)
    cb = fig.colorbar(imR, ax=axs[0], pad=0.03, aspect=20)
    cb.set_label("scalar curvature R(g)")
    axs[0].set_title("Curvature, null geodesics")
    im = spacetime(axs[1], e2["x"], e2["t"], e2["u"], cmap="viridis", vmin=0, vmax=1.1)
    draw_geodesics(axs[1], e2["cones"])
    cb = fig.colorbar(im, ax=axs[1], pad=0.03, aspect=20)
    cb.set_label("u₀")
    axs[1].set_title("u₀, three sources")
    for ax in axs[:2]:
        for (tp, xp) in e2["points"]:
            ax.plot([xp], [tp], "o", ms=3, mfc="white", mec="k", mew=0.5)
        _xticks(ax)
        ax.set_ylabel("t")
    h = e2["x"][1] - e2["x"][0]
    for f in e2["fronts"]:
        axs[2].plot(f["t"], np.abs(f["dev"]) / h, ".", ms=1.5, color=LOR, alpha=0.6)
    axs[2].axhline(1.0, color=GREY, lw=0.8, ls="--")
    axs[2].text(1.0, 1.04, "one grid cell", color=GREY,
                fontsize=7, va="bottom")
    axs[2].set_ylim(0, 1.3)
    axs[2].set_xlabel("t")
    axs[2].set_ylabel("|front − geodesic| / h")
    axs[2].set_title("Fronts sit on the geodesics")
    for ax, l in zip(axs, "abc"):
        letter(ax, l, dx=-0.38)
    return fig


# ------------------------------------------------------------------ figure 3
def fig_tracefree(e3):
    setup_style()
    fig, axs = plt.subplots(1, 3, figsize=(PAGE_W, 2.6), gridspec_kw=dict(wspace=0.15))
    th = np.linspace(0, 2 * np.pi, 200)
    c, rad = e3["centre"], e3["radius"]
    u1n = np.abs(e3["u1_tt"])
    vm = 1.5
    im1 = spacetime(axs[0], e3["x"], e3["t"], u1n, cmap="viridis", vmin=0, vmax=u1n.max())
    im2 = spacetime(axs[1], e3["x"], e3["t"], e3["u0"], cmap="RdBu_r", vmin=-vm, vmax=vm)
    spacetime(axs[2], e3["x_ell"], e3["t_ell"], e3["u0_ell"], cmap="RdBu_r", vmin=-vm, vmax=vm)
    draw_geodesics(axs[1], e3["cones"], color="k", lw=0.6)
    for ax in axs:
        ax.plot(c[1] + rad * np.cos(th), c[0] + rad * np.sin(th), color="k", lw=0.5, ls=":")
        _xticks(ax)
        ax.set_xlim(-np.pi / 2 - 0.3, np.pi / 2 + 0.3)
    axs[0].set_ylabel("t")
    axs[1].set_yticklabels([])
    axs[2].set_yticklabels([])
    axs[0].set_title("trace-free part |(u₁)_tt|")
    axs[1].set_title("u₀, Lorentzian")
    axs[2].set_title("u₀, Riemannian")
    cb = fig.colorbar(im1, ax=axs[0], orientation="horizontal", pad=0.3, aspect=15, shrink=0.9)
    cb.set_label("|(u₁)_tt| = |2 f₁/R|_tt")
    cb = fig.colorbar(im2, ax=axs[1:], orientation="horizontal", pad=0.3, aspect=30, shrink=0.6)
    cb.set_label("conformal factor u₀")
    for ax, l in zip(axs, "abc"):
        letter(ax, l, dx=-0.2)
    return fig


# ------------------------------------------------------------------ figure 4
def fig_convergence(rows):
    setup_style()
    fig, axs = plt.subplots(1, 2, figsize=(PAGE_W, 2.4), gridspec_kw=dict(wspace=0.4))
    h = np.array([r["h"] for r in rows])
    eps = np.array([r["eps"] for r in rows])
    dev = np.array([r["dev"] for r in rows])
    width = np.array([r["width"] for r in rows])
    axs[0].loglog(h, dev, "o", color=LOR, ms=5)
    axs[0].loglog(h, dev[-1] * h / h[-1], "--", color=GREY, lw=0.8)
    axs[0].text(h[1], dev[-1] * h[1] / h[-1] * 0.6, "∝ h", color=GREY, fontsize=8)
    axs[0].set_xlabel("mesh size h  (ε = 4.9 h)")
    axs[0].set_ylabel("max |front − geodesic|")
    axs[0].set_title("Front position converges")
    axs[1].loglog(eps, width, "o", color=LOR, ms=5)
    axs[1].loglog(eps, width[-1] * eps / eps[-1], "--", color=GREY, lw=0.8)
    axs[1].text(eps[1], width[-1] * eps[1] / eps[-1] * 0.6, "∝ ε", color=GREY, fontsize=8)
    axs[1].set_xlabel("source width ε")
    axs[1].set_ylabel("front width (10–90 %)")
    axs[1].set_title("Front sharpens to a jump")
    from matplotlib.ticker import NullFormatter
    for ax in axs:
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
    letter(axs[0], "a", dx=-0.25)
    letter(axs[1], "b", dx=-0.25)
    return fig


# ---------------------------------------------------------------- animation
def make_gif(t, x, u, cones, path, *, points=None, disc=None, cmap="viridis",
             vmin=0.0, vmax=1.1, xlim=None, title="", n_frames=60, fps=12, dpi=110):
    """Left: spacetime picture of u0 revealed up to the current time, with the
    null geodesics; right: the profile u0(t, .) at that time."""
    from PIL import Image
    setup_style()
    ks = np.linspace(1, len(t) - 1, n_frames).astype(int)
    frames = []
    th = np.linspace(0, 2 * np.pi, 100)
    for k in ks:
        fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.2), dpi=dpi,
                                gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.3))
        fig.subplots_adjust(left=0.08, right=0.98, bottom=0.17, top=0.84)
        um = np.where(np.arange(len(t))[:, None] <= k, u, np.nan)
        spacetime(axs[0], x, t, um, cmap=cmap, vmin=vmin, vmax=vmax)
        draw_geodesics(axs[0], cones, color="k" if cmap != "viridis" else GEO, lw=0.6)
        axs[0].axhline(t[k], color=GREY, lw=0.6)
        if points is not None:
            for (tp, xp) in points:
                axs[0].plot([xp], [tp], "o", ms=3, mfc="white", mec="k", mew=0.5)
        if disc is not None:
            (tc, xc), rad = disc
            axs[0].plot(xc + rad * np.cos(th), tc + rad * np.sin(th), color="k", lw=0.5, ls=":")
        axs[0].set_xlim(*(xlim or (x[0], x[-1])))
        axs[0].set_ylim(t[0], t[-1])
        _xticks(axs[0])
        if xlim:
            axs[0].set_xlim(*xlim)
        axs[0].set_ylabel("t")
        axs[0].set_title("spacetime (x, t)")
        axs[1].axhline(0, color=GREY, lw=0.5)
        axs[1].plot(x, u[k], color=LOR, lw=1.5)
        axs[1].set_ylim(vmin - 0.1 * (vmax - vmin), vmax + 0.1 * (vmax - vmin))
        _xticks(axs[1])
        if xlim:
            axs[1].set_xlim(*xlim)
        axs[1].set_ylabel("u₀(t, x)")
        axs[1].set_title(f"t = {t[k]:.2f}")
        fig.suptitle(title, x=0.08, ha="left", fontsize=9)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        plt.close(fig)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps),
                   loop=0, optimize=True)
    return path
