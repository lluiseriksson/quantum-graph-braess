#!/usr/bin/env python3
"""Generate publication-quality vector figures for the Quantum-Graph Braess paper."""

import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from verify_quantum_braess import (
    MetricGraph,
    exact_krein_ell_star,
    variational_ell_var,
)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

OUT_DIR = Path(__file__).resolve().parent.parent / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def interval_ell_star(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Exact Krein critical length ell_*(u, v) on [0, 1] (Theorem 4)."""
    pu = np.sqrt(2.0) * np.cos(np.pi * u)
    pv = np.sqrt(2.0) * np.cos(np.pi * v)
    D = pu - pv
    S = pu + pv
    kQm = 2.0 * np.sin(np.pi * (v - u)) * np.cos(np.pi * u) * np.cos(np.pi * v)
    out = np.zeros_like(u, dtype=float)
    mask_S = np.abs(S) > 1e-12
    disc = kQm[mask_S] ** 2 + (S[mask_S] * D[mask_S]) ** 2
    t = (-kQm[mask_S] + np.sqrt(disc)) / (S[mask_S] ** 2)
    out[mask_S] = (2.0 / np.pi) * np.arctan(t)
    out[~mask_S] = 1.0  # midpoint reflection u + v = 1 has Q_M < 0 => ell_* = 1
    return out


def interval_ell_var(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    pu = np.sqrt(2.0) * np.cos(np.pi * u)
    pv = np.sqrt(2.0) * np.cos(np.pi * v)
    D = np.abs(pu - pv)
    S = np.abs(pu + pv)
    out = np.zeros_like(u, dtype=float)
    mask = S > 1e-12
    t = (D[mask] * (D[mask] + np.sqrt(D[mask] ** 2 + (np.pi * S[mask]) ** 2))) / (np.pi * S[mask] ** 2)
    out[mask] = (2.0 / np.pi) * np.arctan(t)
    out[~mask] = 1.0
    return out


def make_fig1() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=200)

    # Panel (a): Endpoint chord (0, a) on [0, 1]: exact tan^3 law vs variational bound vs geodesic a
    a = np.linspace(0.002, 0.998, 400)
    ell_exact = (2.0 / np.pi) * np.arctan(np.tan(0.5 * np.pi * a) ** 3)
    ell_var = interval_ell_var(np.zeros_like(a), a)

    ax = axes[0]
    ax.fill_between(a, 0, ell_exact, color="#dceaf7", alpha=0.75, label=r"No Braess ($\lambda_1(\Gamma_\ell) > \lambda_1(\Gamma)$)")
    ax.fill_between(a, ell_exact, 1.0, color="#fde4e1", alpha=0.65, label=r"Braess paradox ($\lambda_1(\Gamma_\ell) < \lambda_1(\Gamma)$)")
    ax.plot(a, ell_exact, color="#0b4f8c", lw=2.3, label=r"Exact $\ell_*(0,a) = \frac{2}{\pi}\arctan(\tan^3(\frac{\pi a}{2}))$")
    ax.plot(a, ell_var, color="#c0392b", lw=1.7, ls="--", label=r"Variational bound $\ell_{\mathrm{var}}(0,a)$")
    ax.plot(a, a, color="#555555", lw=1.2, ls=":", label=r"Geodesic distance $\ell = a$")
    ax.scatter([0.5], [0.5], color="#0b4f8c", zorder=5, s=36)
    ax.annotate(r"Nodal duality $(0.5, 0.5)$", xy=(0.5, 0.5), xytext=(0.55, 0.34),
                arrowprops=dict(arrowstyle="->", color="#333333", lw=0.9), fontsize=8.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"Attachment coordinate $a/L$")
    ax.set_ylabel(r"Critical chord length $\ell_*/L$")
    ax.set_title("(a) Exact Cubic Tangent Law on $[0, L]$ ($u = 0$)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0)
    ax.grid(alpha=0.25)

    # Panel (b): Short-chord slope ell_*(u, u+h)/h vs u/L & magic tetrahedral detour angle
    ax = axes[1]
    u = np.linspace(0.005, 0.495, 500)
    slope = 0.5 * (np.sqrt(1.0 + 4.0 * np.tan(np.pi * u) ** 2) - 1.0)
    u_crit = math.atan(math.sqrt(2.0)) / math.pi  # 0.3040867...
    # Finite-h curves for comparison
    for h_val, col, ls in [(0.05, "#2b8cbe", "--"), (0.10, "#e67e22", "-.")]:
        u_h = np.linspace(0.005, 0.5 - h_val - 0.005, 300)
        ratio_h = interval_ell_star(u_h, u_h + h_val) / h_val
        ax.plot(u_h + 0.5 * h_val, ratio_h, color=col, lw=1.5, ls=ls, label=rf"Finite chord $h/L = {h_val:.2f}$ (midpoint)")

    ax.plot(u, slope, color="#0b4f8c", lw=2.3, label=r"Exact limit $\frac{\sqrt{1+4\tan^2(\pi u/L)}-1}{2}$")
    ax.axhline(1.0, color="#555555", lw=1.2, ls=":")
    ax.axvline(u_crit, color="#8e44ad", lw=1.4, ls="--")
    ax.fill_between(u, 1.0, np.maximum(slope, 1.0), where=(u >= u_crit), color="#e8daef", alpha=0.55,
                    label=r"Detour-improving regime ($\ell_* > h$)")
    ax.scatter([u_crit], [1.0], color="#8e44ad", zorder=5, s=42)
    ax.annotate(rf"$u_{{\mathrm{{crit}}}}/L = \frac{{1}}{{\pi}}\arctan\sqrt{{2}} \approx {u_crit:.4f}$",
                xy=(u_crit, 1.0), xytext=(0.06, 2.35),
                arrowprops=dict(arrowstyle="->", color="#8e44ad", lw=1.0), fontsize=8.5, color="#5b2c6f")
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0, 3.6)
    ax.set_xlabel(r"Chord location $u/L$")
    ax.set_ylabel(r"Critical ratio $\ell_*(u, u+h) / h$")
    ax.set_title("(b) Short-Chord Slope & Magic Tetrahedral Angle")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    pdf_path = OUT_DIR / "fig1_interval_laws.pdf"
    png_path = OUT_DIR / "fig1_interval_laws.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


def make_fig2() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=200)

    # Panel (a): Asymmetric 3-star (1.0, 0.7, 0.35) S=0, Q_M > 0 sign transition!
    # Plot lambda_1(Gamma_ell) / lambda_1(Gamma) vs ell/(pi/k1) for:
    #   1) Interval (0.2, 0.8) [S=0, Q_M < 0]: stays > 1 until exact ell = pi/k1!
    #   2) Asym 3-star anti-equipotential [S=0, Q_M > 0]: crosses 1 strictly BEFORE pi/k1 (at 0.98192 pi/k1)!
    #   3) Asym 3-star leaves (1, 2): crosses 1 at 0.7918 pi/k1
    #   4) Interval self-loop at u=0 [D=0, S != 0]: drops immediately at ell=0+!
    ax = axes[0]

    # 1) Interval (0.2, 0.8)
    iv = MetricGraph(2, [(0, 1, 1.0)])
    iv_p, u1 = iv.insert_point_on_edge(0, 0.2)
    iv_p, v1 = iv_p.insert_point_on_edge(1, 0.6)
    k1_iv = math.pi
    fracs = np.linspace(0.05, 1.15, 36)
    rat_iv = [(iv_p.add_edge(u1, v1, f * math.pi / k1_iv).first_nonzero_k(k_max=6.5, n_scan=300) / k1_iv) ** 2 for f in fracs]

    # 2) Asym 3-star anti-equipotential (S=0, Q_M > 0)
    star = MetricGraph(4, [(0, 1, 1.0), (0, 2, 0.7), (0, 3, 0.35)])
    k1_s = star.first_nonzero_k()
    psi_s, _ = star.eigen_data_at_k(k1_s)
    x_anti = 1.0 - math.acos(-psi_s[2] / psi_s[1]) / k1_s
    star_a, ua = star.insert_point_on_edge(0, x_anti)
    rat_star_anti = [(star_a.add_edge(ua, 2, f * math.pi / k1_s).first_nonzero_k(k_max=4.0, n_scan=260) / k1_s) ** 2 for f in fracs]

    # 3) Asym 3-star leaves (1, 2)
    rat_star_12 = [(star.add_edge(1, 2, f * math.pi / k1_s).first_nonzero_k(k_max=4.0, n_scan=260) / k1_s) ** 2 for f in fracs]

    # 4) Interval self-loop at u=0 (D=0, S != 0)
    rat_loop = [(iv.add_edge(0, 0, f * math.pi / k1_iv).first_nonzero_k(k_max=4.5, n_scan=260) / k1_iv) ** 2 for f in fracs]

    ax.axhline(1.0, color="#444444", lw=1.1, ls=":")
    ax.axvline(1.0, color="#444444", lw=1.1, ls=":")
    ax.plot(fracs, rat_iv, color="#0b4f8c", lw=2.1, label=r"Interval $(0.2, 0.8)$ [$S=0, Q_M < 0$]")
    ax.plot(fracs, rat_star_anti, color="#c0392b", lw=2.1, label=r"Asym. 3-star [$S=0, Q_M > 0$]")
    ax.plot(fracs, rat_star_12, color="#27ae60", lw=1.8, ls="--", label=r"Asym. 3-star leaves $(1, 2)$")
    ax.plot(fracs, rat_loop, color="#8e44ad", lw=1.8, ls="-.", label=r"Equipotential self-loop [$D=0$]")

    # Inset zooming near (1.0, 1.0) to highlight the S=0, Q_M > 0 early crossing at 0.98192!
    axins = ax.inset_axes([0.13, 0.14, 0.44, 0.40])
    f_zoom = np.linspace(0.90, 1.03, 28)
    rz_iv = [(iv_p.add_edge(u1, v1, f * math.pi / k1_iv).first_nonzero_k(k_max=5.0, n_scan=250) / k1_iv) ** 2 for f in f_zoom]
    rz_sa = [(star_a.add_edge(ua, 2, f * math.pi / k1_s).first_nonzero_k(k_max=3.5, n_scan=250) / k1_s) ** 2 for f in f_zoom]
    axins.axhline(1.0, color="#444444", lw=0.9, ls=":")
    axins.axvline(1.0, color="#444444", lw=0.9, ls=":")
    axins.plot(f_zoom, rz_iv, color="#0b4f8c", lw=1.8)
    axins.plot(f_zoom, rz_sa, color="#c0392b", lw=1.8)
    f_star_exact = 1.6979093286965576 / (math.pi / k1_s)
    axins.scatter([f_star_exact, 1.0], [1.0, 1.0], color=["#c0392b", "#0b4f8c"], s=24, zorder=5)
    axins.set_xlim(0.92, 1.02)
    axins.set_ylim(0.975, 1.025)
    axins.tick_params(labelsize=7.5)
    axins.set_title(r"Zoom: $S=0$ sign split", fontsize=8.0)

    ax.set_xlim(0.05, 1.15)
    ax.set_ylim(0.32, 1.72)
    ax.set_xlabel(r"Normalized added edge length $\ell / (\pi / k_1)$")
    ax.set_ylabel(r"Spectral gap ratio $\lambda_1(\Gamma_\ell) / \lambda_1(\Gamma)$")
    ax.set_title("(a) Krein Transitions & $S=0$ Sign Split")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.8)
    ax.grid(alpha=0.25)

    # Panel (b): Theorem 3 — Universal multiplicity >= 2 collapse vs simple-eigenvalue contrast
    ax = axes[1]
    ells_m2 = np.linspace(0.04, 1.40, 36)
    # 1) Circle C_1 non-antipodal (0.3, 0.7), k1 = 2*pi, pi/k1 = 0.5
    c_na = MetricGraph(2, [(0, 1, 0.3), (0, 1, 0.7)])
    k_c = 2 * math.pi
    r_c_na = [(c_na.add_edge(0, 1, e * (math.pi / k_c)).first_nonzero_k(k_max=7.5, n_scan=260) / k_c) ** 2 for e in ells_m2]
    # 2) Circle C_1 antipodal (0.5, 0.5) [nodal plateau until pi/k1!]
    c_ap = MetricGraph(2, [(0, 1, 0.5), (0, 1, 0.5)])
    r_c_ap = [(c_ap.add_edge(0, 1, e * (math.pi / k_c)).first_nonzero_k(k_max=7.5, n_scan=260) / k_c) ** 2 for e in ells_m2]
    # 3) Equilateral 3-star S_3 leaves (k1 = pi/2, pi/k1 = 2.0)
    s3 = MetricGraph(4, [(0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0)])
    k_s3 = 0.5 * math.pi
    r_s3 = [(s3.add_edge(1, 2, e * (math.pi / k_s3)).first_nonzero_k(k_max=2.5, n_scan=260) / k_s3) ** 2 for e in ells_m2]
    # 4) 3-edge Pumpkin P_3 midpoints (k1 = pi, pi/k1 = 1.0)
    p3 = MetricGraph(4, [(0, 2, 0.5), (2, 1, 0.5), (0, 3, 0.3), (3, 1, 0.7), (0, 1, 1.0)])
    k_p3 = math.pi
    r_p3 = [(p3.add_edge(2, 3, e * (math.pi / k_p3)).first_nonzero_k(k_max=4.2, n_scan=260) / k_p3) ** 2 for e in ells_m2]

    ax.axhline(1.0, color="#444444", lw=1.1, ls=":")
    ax.fill_between([0, 1.45], 1.0, 1.15, color="#f2f2f2", alpha=0.8)
    ax.text(0.42, 1.06, r"Forbidden by Theorem 4.1 ($\dim E_{\lambda_1} \geq 2$)", fontsize=8.5, color="#555555", style="italic")
    ax.plot(ells_m2, r_c_na, color="#0b4f8c", lw=2.1, label=r"Circle $C_1$, non-antipodal ($\Delta s=0.3$)")
    ax.plot(ells_m2, r_c_ap, color="#16a085", lw=2.0, ls="--", label=r"Circle $C_1$, antipodal (nodal plateau)")
    ax.plot(ells_m2, r_s3, color="#c0392b", lw=2.1, label=r"Equilateral 3-star $S_3$ (leaves)")
    ax.plot(ells_m2, r_p3, color="#d35400", lw=1.9, ls="-.", label=r"3-edge pumpkin $P_3$ (interior points)")
    ax.set_xlim(0.0, 1.40)
    ax.set_ylim(0.32, 1.15)
    ax.set_xlabel(r"Normalized added edge length $\ell / (\pi / k_1)$")
    ax.set_ylabel(r"Spectral gap ratio $\lambda_1(\Gamma_\ell) / \lambda_1(\Gamma)$")
    ax.set_title(r"(b) Universal Multiplicity-$\geq 2$ Collapse (Theorem 4.1)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.8)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    pdf_path = OUT_DIR / "fig2_multigraph_and_mult2.pdf"
    png_path = OUT_DIR / "fig2_multigraph_and_mult2.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
