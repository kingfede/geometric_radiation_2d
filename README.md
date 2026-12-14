# Geometric radiation in dimension two — numerical experiments

Simulations illustrating the two-dimensional part (Section 13, Theorem D) of

> F. Ferri, *Geometric radiation: polarization of singularities for the linearized Ricci and scalar curvature equations* (preprint).

The paper studies where, and in which tensorial directions, a solution of the linearized Ricci equation $\mathrm{Ric}'(g)u = f$ can be singular. In dimension two the answer is especially clean, and depends sharply on the signature of $g$:

* the **trace-free part** of $u$ is determined *algebraically* by $f$ and does not move;
* the **conformal factor** $u_0$ obeys an *elliptic* equation if $g$ is Riemannian and a *wave* equation if $g$ is Lorentzian, in which case its singularities, polarized along $g$, travel along the null geodesics (Theorem 13.1, Remark 13.2).

There are no gravitational waves in dimension two: the space of physical polarizations $Q(\rho) = \operatorname{Ker} b(\rho)/\operatorname{Im} l(\rho)$ has dimension $n(n-3)/2$ and vanishes for $n = 2$ (Remark 13.3), so what propagates is pure gauge. The animations below show this *conformal radiation*, which exists only because $R(g)\ne0$.

![radiation](figures/radiation.gif)

*A localized trace-free source $f_1$ in two-dimensional de Sitter space. Left: $u_0$ in the $(x,t)$ plane, revealed as time goes on; dashed: the null geodesics tangent to the source disc, computed independently. Right: the profile $u_0(t,\cdot)$.*

## The equations

For $n=2$, $\mathrm{Ric}(g) = \tfrac12 R(g)\,g$ and (13.1) $\mathrm{Ric}'(g)u = \tfrac12\big((R'(g)u)\,g + R(g)\,u\big)$. Writing $u = u_0 g + u_1$, $f = f_0 g + f_1$ with $u_1, f_1$ trace free, $\mathrm{Ric}'(g)u = f$ with $R(g)\neq 0$ is equivalent to

$$
u_1 = \frac{2f_1}{R(g)}, \qquad -\Delta_g u_0 = 2f_0 - R'(g)\Big(\frac{2f_1}{R(g)}\Big) \quad (13.2),
$$

where $\Delta_g = g^{\mu\nu}\nabla_\mu\nabla_\nu$ is the Laplacian (the wave operator $\Box_g$ if $g$ is Lorentzian) and, by (3.3), $R'(g)h = \operatorname{div}\operatorname{div}h$ for trace-free $h$.

Everything below solves (13.2) and the algebraic relation for $u_1$ numerically, on three backgrounds in coordinates $(t,x)$, $x\in S^1$:

| background | metric | $R(g)$ |
|---|---|---|
| de Sitter $dS_2$ | $-dt^2 + \cosh^2 t\,dx^2$ | $2$ |
| its Riemannian counterpart | $dt^2 + \cosh^2 t\,dx^2$ | $-2$ |
| perturbed de Sitter | $-N^2dt^2 + a^2(dx+\beta\,dt)^2$, localized lapse $N$, shift $\beta$, warp $a$ | between 0.34 and 3.4 |

## What the experiments show

### Wave versus elliptic: the dichotomy of Remark 13.2

![dichotomy](figures/dichotomy.png)

*The same point source $f_0 = \delta_g(p)$, $f_1 = 0$, on $dS_2$ (a) and on its Riemannian counterpart (b). (a) In the Lorentzian case $u_0$ is the indicator function of the causal future of $p$: it jumps by 1 across both null geodesics from $p$ (dashed) at every point of them, exactly the alternative of Theorem 13.1(ii). The numerical solution agrees with this exact solution to $1.1\cdot10^{-4}$ away from the fronts. The light cone of $dS_2$ closes up: each null ray from $t_p$ travels only $\operatorname{gd}(\infty)-\operatorname{gd}(t_p)$ in $x$, with $\operatorname{gd}(t) = 2\arctan\tanh(t/2)$ the Gudermannian function (cosmological horizon). (b) In the Riemannian case the singularity stays at $p$ (a logarithmic one) and $u_0$ is smooth elsewhere; the dotted lines show where the Lorentzian fronts would be. (c) Profiles at $t=2$.*

### Fronts follow the null geodesics of a curved metric

![curved](figures/curved.png)

*(a) Scalar curvature of the perturbed metric (nonvanishing, as Theorem 13.1 requires) and its null geodesics from three points, obtained by integrating the Hamiltonian flow of $|\xi|_g^2$. (b) $u_0$ for three point sources. (c) Distance between the numerical fronts (maximum of $|\partial_x u_0|$) and the geodesics: below 0.62 grid cells for all six fronts and all times. Across every front $u_0$ jumps by 0.97–1.00 (the deficit is the width of the mollified source).*

![fronts](figures/fronts.gif)

### The trace-free part stays, the conformal factor radiates

![tracefree](figures/tracefree.png)

*Source $f_0=0$, $f_1$ trace free and supported in a small disc (dotted). (a) $u_1 = 2f_1/R$ vanishes outside the disc (to $5\cdot10^{-9}$): no propagation. (b) Lorentzian: $u_0$, driven by $-\operatorname{div}\operatorname{div}(2f_1/R)$, radiates; its sharp edges lie on the null geodesics tangent to the disc (dashed), i.e. the bicharacteristics through the points where the conormal of the disc is null. (c) Riemannian: $u_0$ stays localized and smooth ($|u_0| < 0.05$ at distance 0.8 from the disc, against 1.4 in the Lorentzian case).*

### Convergence

![convergence](figures/convergence.png)

*One point source in the perturbed metric, $h$ and the source width $\varepsilon$ halved together ($\varepsilon \approx 4.9h$). (a) The front position converges to the geodesic at first order, from $7.8\cdot10^{-3}$ to $1.0\cdot10^{-3}$. (b) The width of the front is proportional to $\varepsilon$: in the limit it is a jump. At the finest level the jump differs from 1 by $2\cdot10^{-5}$.*

## Numerical method

* **Geometry:** the three metric components are written in `sympy`; their first and second derivatives are differentiated symbolically and the inverse metric, Christoffel symbols and scalar curvature are assembled numerically. The curvature conventions of the paper are checked on the round sphere ($R=2$), $dS_2$ ($R=2$) and its Riemannian counterpart ($R=-2$).
* **Lorentzian case:** (13.2) in divergence form, $\partial_\mu(\sqrt{|g|}\,g^{\mu\nu}\partial_\nu u_0) = -\sqrt{|g|}\,F$, written as a first-order system in $u_0$ and the momentum density $\sqrt{|g|}(g^{tt}\partial_tu_0 + g^{tx}\partial_xu_0)$, fourth-order finite differences in $x$ (periodic), classical RK4 in $t$; $u_0 = 0$ before the source acts.
* **Riemannian case:** the same operator is elliptic; second-order finite differences, $u_0=0$ on $t=0$ and $t=t_{\max}$, sparse direct solver.
* **Sources:** $\delta_g(p)$ mollified by a Gaussian of width $\varepsilon$ (normalized so that $\int f_0\,d\mathrm{vol}_g = 1$); for the trace-free source, $-\operatorname{div}\operatorname{div}(2f_1/R)$ is computed symbolically.
* **Null geodesics:** Hamiltonian flow of $\tfrac12 g^{\mu\nu}\xi_\mu\xi_\nu$ on $\{|\xi|_g^2 = 0\}$ (`scipy` `solve_ivp`, tolerance $10^{-10}$).

The tests (`pytest -q`) check, among other things, the identity (13.1) itself, symbolically, for a non-trivial metric; the exact solution on $dS_2$ (2D conformal invariance: $\Box_g = \Omega^{-2}\Box_{\text{flat}}$ in null coordinates, so $u_0 = \mathbf 1_{J^+(p)}$); second-order convergence of the elliptic solver on a manufactured solution; and that the computed geodesics of $dS_2$ are $|x| = \operatorname{gd}(t) - \operatorname{gd}(t_p)$.

## Reproduce

```bash
pip install -r requirements.txt
pytest -q                          # ~15 s
python scripts/run_all.py          # ~2 min, results in data/
python scripts/make_figures.py     # figures/ from data/
```

## Layout

```
georad2d/
  metrics.py       2D metrics in sympy; curvature, Christoffel symbols, light speeds
  geometry.py      null geodesics, sources (point, trace-free disc)
  solvers.py       wave solver (Lorentzian) and elliptic solver (Riemannian) for (13.2)
  experiments.py   the experiments, save/load
  plotting.py      figures and animations
scripts/           run_all.py, make_figures.py
tests/             conventions, identity (13.1), exact solutions, convergence
figures/           the figures shown here
```

## Limitations

* The singularities are mollified at the grid scale (width $\varepsilon$); the convergence study shows the fronts sharpening to jumps as $\varepsilon\to0$, but the computation never contains a genuine distribution.
* Dimension two only. The genuinely gravitational part of the paper (Theorem C, $n\ge3$, the $+$ and $\times$ polarizations for $n=4$) is not covered here.

## License

MIT (code). The paper is the author's.
