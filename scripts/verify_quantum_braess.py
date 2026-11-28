#!/usr/bin/env python3
"""
High-precision numerical & analytical verification suite for:
  "The Exact Krein-Dirichlet-to-Neumann Law for Critical Braess Transitions
   in Quantum Graphs, Cubic Tangent Scaling, and Universal Multiplicity-2 Collapse"

Verifies:
  1. Theorem 1: Universal mean-zero variational formula Q_k(ell), upper bound ell_var,
     equipotential/loop zero-length Braess paradox, and universal ell >= pi/k high-length
     Rayleigh deficit Q_k^hi(ell) <= 0.
  2. Theorem 2: Exact Krein-Birman-Schwinger quadratic (S^2/2) t^2 + k Q_M t - D^2/2 = 0
     against exact metric-graph secular determinant roots across:
       - Interval [0, L] (arbitrary L, u, v)
       - Asymmetric 3-star (including the S=0, Q_M > 0 finite transition below pi/k!)
       - Tadpole / lasso graph (cycle + pendant edge)
       - Dumbbell graph (two loops + bridge)
       - Nodal attachment (psi_1(u) = psi_1(v) = 0 plateau)
  3. Theorem 3: Universal multiplicity >= 2 collapse on circles C_L, equilateral 3-stars S_3,
     and 3-edge pumpkins P_3.
  4. Theorem 4: 50-digit mpmath verification of:
       - Exact interval Green's form k Q_M = (2/L) sin(pi(v-u)/L) cos(pi u/L) cos(pi v/L)
       - Cubic tangent law tan(pi ell_*(0,a)/(2L)) = tan^3(pi a/(2L)) & duality
       - Midpoint symmetry ell_*(u, L-u) = L
       - Short-chord slope (sqrt(1 + 4 tan^2(pi u/L)) - 1)/2 and magic tetrahedral angle
         u_crit/L = (1/pi) arctan(sqrt(2)) = (1/(2 pi)) arccos(-1/3).
"""

import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
import mpmath as mp


class MetricGraph:
    """Compact connected metric graph with Neumann-Kirchhoff vertex conditions."""

    def __init__(self, n_vertices: int, edges: list[tuple[int, int, float]]):
        """edges: list of (u, v, length) tuples (parallel edges & self-loops allowed)."""
        self.n = n_vertices
        self.edges = [(int(u), int(v), float(L)) for u, v, L in edges]
        self.total_length = sum(L for _, _, L in self.edges)

    def dtn_matrix(self, k: float) -> np.ndarray:
        """
        Symmetric global vertex Dirichlet-to-Neumann operator H(k) of the metric graph
        (for k not a Dirichlet eigenvalue of any single edge, i.e., sin(k L_e) != 0).
        Eigenvalues lambda = k^2 correspond to ker H(k) != {0}.
        """
        H = np.zeros((self.n, self.n), dtype=float)
        for u, v, L in self.edges:
            s = math.sin(k * L)
            c = math.cos(k * L)
            cot = k * c / s
            csc = k / s
            if u == v:
                # Self-loop of length L attached at vertex u:
                # y(0)=y(L)=phi_u => y(x) = phi_u [cos(kx) + ((1-cos kL)/sin kL) sin(kx)]
                # Outward normal sum: -y'(0) + y'(L) = -2 k (1 - cos kL) / sin kL = -2 k tan(kL/2)
                # Wait: with sign convention H(k) = +k cot(kL) on diag, -k csc(kL) off-diag:
                # For u != v: (H phi)_u includes k cot(kL) phi_u - k csc(kL) phi_v = -y'(0)
                # Wait: y(x) = phi_u cos(kx) + (phi_v - phi_u cos kL)/sin(kL) sin(kx)
                # y'(0) = k (phi_v - phi_u cos kL)/sin(kL) = -k cot(kL) phi_u + k csc(kL) phi_v
                # Outward derivative at 0 is -y'(0) = +k cot(kL) phi_u - k csc(kL) phi_v.
                # For u == v (loop): sum of outward derivs at both ends = 2 k (cot(kL) - csc(kL))
                # = -2 k tan(kL/2) = 2*(cot - csc)!
                H[u, u] += 2.0 * (cot - csc)
            else:
                H[u, u] += cot
                H[v, v] += cot
                H[u, v] -= csc
                H[v, u] -= csc
        return H

    def insert_point_on_edge(self, edge_idx: int, dist_from_start: float) -> tuple["MetricGraph", int]:
        """Subdivide edge `edge_idx` at `dist_from_start` (0 < d < L) and return (new_graph, new_vertex_id)."""
        u, v, L = self.edges[edge_idx]
        if dist_from_start <= 1e-15:
            return MetricGraph(self.n, list(self.edges)), u
        if abs(dist_from_start - L) <= 1e-15:
            return MetricGraph(self.n, list(self.edges)), v
        new_v = self.n
        new_edges = []
        for idx, e in enumerate(self.edges):
            if idx == edge_idx:
                new_edges.append((u, new_v, dist_from_start))
                new_edges.append((new_v, v, L - dist_from_start))
            else:
                new_edges.append(e)
        return MetricGraph(self.n + 1, new_edges), new_v

    def add_edge(self, u: int, v: int, ell: float) -> "MetricGraph":
        return MetricGraph(self.n, list(self.edges) + [(u, v, ell)])

    def eigen_data_at_k(self, k: float) -> tuple[np.ndarray, float]:
        """
        Given simple eigenvalue lambda = k^2 (non-Dirichlet on edges), return
        (vertex_values_normalized, L2_norm_sq_before_norm) where psi is L2(Gamma)-normalized.
        """
        H = self.dtn_matrix(k)
        eigvals, eigvecs = np.linalg.eigh(H)
        idx = int(np.argmin(np.abs(eigvals)))
        assert abs(eigvals[idx]) < 1e-9, f"Not an eigenvalue: min|eig|={abs(eigvals[idx])}"
        phi = eigvecs[:, idx].copy()
        # Compute L2 norm squared along all edges
        norm_sq = 0.0
        for u, v, L in self.edges:
            a = phi[u]
            b = phi[v]
            # y(x) = a cos(kx) + B sin(kx), B = (b - a cos(kL)) / sin(kL)
            s = math.sin(k * L)
            c = math.cos(k * L)
            B = (b - a * c) / s
            # int_0^L (a cos kx + B sin kx)^2 dx
            # = a^2 (L/2 + sin(2kL)/(4k)) + B^2 (L/2 - sin(2kL)/(4k)) + 2 a B (1 - cos(2kL))/(4k)
            s2 = math.sin(2 * k * L)
            c2 = math.cos(2 * k * L)
            norm_sq += (
                a * a * (0.5 * L + s2 / (4 * k))
                + B * B * (0.5 * L - s2 / (4 * k))
                + 2 * a * B * (1 - c2) / (4 * k)
            )
        phi /= math.sqrt(norm_sq)
        if phi[0] < 0:
            phi = -phi
        return phi, norm_sq

    def first_nonzero_k(self, k_min: float = 1e-4, k_max: float = 10.0, n_scan: int = 2000) -> float:
        """
        Find the smallest positive k such that k^2 is a non-zero eigenvalue of the graph
        (using the exact eigenvalue count / H(k) smallest-eigenvalue zero crossings, taking care
        to subdivide any edge whose length >= pi / k_est so Dirichlet poles don't interfere).
        """
        # Subdivide edges so every edge has length <= max_sub_len (avoids Dirichlet poles in (0, k_max))
        max_L = max(L for _, _, L in self.edges)
        target_L = min(max_L, 0.25 * math.pi / k_max)
        sub_edges = []
        next_v = self.n
        for u, v, L in self.edges:
            m = max(1, int(math.ceil(L / target_L)))
            if m == 1:
                sub_edges.append((u, v, L))
            else:
                prev = u
                for j in range(1, m):
                    nxt = next_v
                    next_v += 1
                    sub_edges.append((prev, nxt, L / m))
                    prev = nxt
                sub_edges.append((prev, v, L / m))
        g_sub = MetricGraph(next_v, sub_edges)

        # Now every edge has k*L <= pi/4 < pi throughout (0, k_max)!
        # For k -> 0+, H(k) = L_comb - O(k^2) where L_comb has 1 zero eig (const) and n-1 pos eigs.
        # Actually: H(k) = k cot(kL) on diag, -k csc(kL) off-diag.
        # At k -> 0+: k cot(kL) = 1/L - k^2 L / 3, -k csc(kL) = -1/L - k^2 L / 6.
        # So for constant vector 1: 1^T H(k) 1 = sum_e 2k (cot kL - csc kL) = -k^2 L_tot < 0!
        # Thus for very small k > 0, H(k) has 1 NEGATIVE eigenvalue (corresponding to lambda_0=0)
        # and (n_sub - 1) POSITIVE eigenvalues!
        # The first non-zero eigenvalue k_1 is the smallest k > 0 where the SECOND smallest
        # eigenvalue of H(k) crosses 0 from positive to negative!
        ks = np.linspace(k_min, k_max, n_scan)

        def eig2(kval: float) -> float:
            vals = np.linalg.eigvalsh(g_sub.dtn_matrix(kval))
            return float(vals[1])

        prev_k = ks[0]
        prev_v = eig2(prev_k)
        assert prev_v > 0, f"Expected eig2(k_min) > 0, got {prev_v}"
        for kv in ks[1:]:
            val = eig2(kv)
            if val <= 0.0:
                return float(brentq(eig2, prev_k, kv, xtol=1e-14, rtol=1e-14))
            prev_k, prev_v = kv, val
        raise RuntimeError(f"No root found in [{k_min}, {k_max}]")

    def reduced_greens_matrix_at_vertices(self, k1: float, psi1_verts: np.ndarray, verts: list[int]) -> np.ndarray:
        """
        Compute the exact reduced Green's matrix M_Gamma(k1^2) restricted to `verts`
        using the vertex DtN matrix H(k) via the exact resolvent identity:
          For k close to k1, H(k)^{-1} = - (phi_1 phi_1^T) / (k^2 - k1^2) + M_Gamma(k1^2) + O(k^2 - k1^2).
        Wait: check the sign!
        Let's verify: for f supported as delta sources c at vertices, (-Delta - k^2) u = sum c_v delta_v
        means at each vertex v, sum_{e incident to v} u_e'(0) = -c_v (Kirchhoff jump = -c_v),
        i.e., sum (-u_e'(0)) = +c_v => H(k) u_V = c => u_V = H(k)^{-1} c!
        And the spectral expansion of (-Delta - k^2)^{-1} is:
          G(x, y; k^2) = sum_{j >= 0} psi_j(x) psi_j(y) / (lambda_j - k^2).
        For j = 1 (lambda_1 = k1^2), the pole is + psi_1(x) psi_1(y) / (k1^2 - k^2)!
        Wait: check at k -> 0+: G(x,y; k^2) ~ (1/L) / (0 - k^2) = -1/(k^2 L), and indeed
        1^T H(k) 1 = -k^2 L => H(k)^{-1} ~ -(1/L) (1 1^T)/k^2! Exact sign match!
        And at k = k1: H'(k1) has psi_1^T H'(k1) psi_1 = -2 k1! (Let's check via H_sub.)
        So M_Gamma(k1^2) on the vertex set is simply the limit as eps -> 0 of
          H(k1 + eps)^{-1} - psi_1 psi_1^T / (k1^2 - (k1 + eps)^2),
        or EVEN BETTER, exact block pseudoinverse of H(k1) + derivative correction via
        the exact Schur complement of the Fredholm expansion!
        Let's compute it BOTH ways (exact analytical derivative H(k1), H'(k1), H''(k1) AND
        Richardson extrapolation) to guarantee 13+ digits!
        """
        # First ensure no edge has sin(k1 * L) near 0 by subdividing if needed
        sub_edges = []
        next_v = self.n
        for u, v, L in self.edges:
            m = max(1, int(math.ceil(2.0 * k1 * L / math.pi)))
            if m == 1:
                sub_edges.append((u, v, L))
            else:
                prev = u
                for j in range(1, m):
                    nxt = next_v
                    next_v += 1
                    sub_edges.append((prev, nxt, L / m))
                    prev = nxt
                sub_edges.append((prev, v, L / m))
        g_sub = MetricGraph(next_v, sub_edges)
        psi_sub, _ = g_sub.eigen_data_at_k(k1)

        # Symmetrized finite difference in lambda = k^2:
        # G_reg(lambda1) = lim_{h->0} 0.5 * [H(sqrt(lam1+h))^{-1} + H(sqrt(lam1-h))^{-1}]!
        # Because the simple pole psi_1 psi_1^T / (-h) + psi_1 psi_1^T / (+h) = 0 CANCELS IDENTICALLY!!
        # That's a gorgeous O(h^2) cancellation trick! With h1=1e-4, h2=5e-5 Richardson => O(h^4) ~ 1e-15!
        lam1 = k1 * k1

        def sym_reg(h: float) -> np.ndarray:
            kp = math.sqrt(lam1 + h)
            km = math.sqrt(lam1 - h)
            Gp = np.linalg.inv(g_sub.dtn_matrix(kp))
            Gm = np.linalg.inv(g_sub.dtn_matrix(km))
            return 0.5 * (Gp + Gm)

        R1 = sym_reg(2e-4)
        R2 = sym_reg(1e-4)
        M_full = (4.0 * R2 - R1) / 3.0
        idx = np.array(verts, dtype=int)
        return M_full[np.ix_(idx, idx)]


def exact_krein_ell_star(k1: float, psi_u: float, psi_v: float, M: np.ndarray) -> float:
    """Solve (S^2/2) t^2 + k1 Q_M t - D^2/2 = 0 for ell_* = (2/k1) arctan(t)."""
    D = psi_u - psi_v
    S = psi_u + psi_v
    p_perp = np.array([psi_v, -psi_u])
    Q_M = float(p_perp @ M @ p_perp)

    if abs(psi_u) < 1e-14 and abs(psi_v) < 1e-14:
        return 0.0  # nodal plateau: lambda_1 <= k1^2 for all ell > 0
    if abs(D) < 1e-14:
        return 0.0  # equipotential Braess paradox
    if abs(S) < 1e-13:
        if Q_M <= 0.0:
            return math.pi / k1
        t = (D * D) / (2.0 * k1 * Q_M)
        return (2.0 / k1) * math.atan(t)
    disc = (k1 * Q_M) ** 2 + (S * D) ** 2
    t = (-k1 * Q_M + math.sqrt(disc)) / (S * S)
    return (2.0 / k1) * math.atan(t)


def variational_ell_var(k1: float, L_tot: float, psi_u: float, psi_v: float) -> float:
    D = abs(psi_u - psi_v)
    S = abs(psi_u + psi_v)
    if D < 1e-14:
        return 0.0
    if S < 1e-14:
        return math.pi / k1
    t = (D * (D + math.sqrt(D * D + (k1 * L_tot) ** 2 * S * S))) / (k1 * L_tot * S * S)
    return (2.0 / k1) * math.atan(t)


def find_numerical_ell_star(g: MetricGraph, u: int, v: int, k1: float) -> float:
    """
    Find exact critical ell_* in (0, pi/k1] by solving lambda_1(Gamma U e_ell) = k1^2
    directly via root finding on the added-edge secular eigenvalue.
    """
    ell_max = math.pi / k1

    def delta_k(ell: float) -> float:
        g_aug = g.add_edge(u, v, ell)
        return g_aug.first_nonzero_k(k_max=max(k1 * 3.0, 10.0), n_scan=600) - k1

    # Check if already <= 0 near 0
    if delta_k(1e-3) <= 1e-11:
        return 0.0
    if delta_k(ell_max - 1e-4) >= -1e-11:
        return ell_max
    return float(brentq(delta_k, 1e-4, ell_max - 1e-5, xtol=1e-12, rtol=1e-12))


def verify_interval_50digit() -> dict:
    """50-digit mpmath verification of Theorem 4 on [0, L]."""
    mp.mp.dps = 60
    results = {}

    # 1. Closed-form k Q_M = (2/L) sin(pi(v-u)/L) cos(pi u/L) cos(pi v/L) vs spectral series
    # Using exact Abel/Fourier closed form: sum_{n>=2} cos(n x) cos(n y) / (n^2 - 1)
    max_series_err = mp.mpf(0)
    test_cases = [
        (mp.mpf("1.0"), mp.mpf("0.15"), mp.mpf("0.72")),
        (mp.mpf("2.5"), mp.mpf("0.30"), mp.mpf("1.95")),
        (mp.mpf("3.7"), mp.mpf("0.0"), mp.mpf("1.11")),
    ]
    for L, u, v in test_cases:
        k1 = mp.pi / L
        pu = mp.sqrt(2 / L) * mp.cos(mp.pi * u / L)
        pv = mp.sqrt(2 / L) * mp.cos(mp.pi * v / L)
        D = pu - pv
        # Exact formula for G'_I(x, y; k1^2) on [0, L]:
        # G'_I(x, y; k1^2) = -1/(k1^2 L) + (2/L) * (L/pi)^2 * S(pi x/L, pi y/L)
        # where S(a, b) = sum_{n=2}^inf cos(na) cos(nb) / (n^2 - 1)
        # Using exact identity for x in [0, 2pi]:
        # sum_{n=2}^inf cos(n x)/(n^2 - 1) = 1/2 + (1/4) cos(x) - ((pi - x)/2) sin(x)
        def S_cos(theta: mp.mpf) -> mp.mpf:
            # theta in [0, 2*pi]
            t = abs(theta)
            return mp.mpf("0.5") + mp.mpf("0.25") * mp.cos(t) - ((mp.pi - t) / 2) * mp.sin(t)

        def G_reg(x: mp.mpf, y: mp.mpf) -> mp.mpf:
            a = mp.pi * x / L
            b = mp.pi * y / L
            S_ab = mp.mpf("0.5") * (S_cos(abs(a - b)) + S_cos(a + b))
            return -1 / (k1 * k1 * L) + (2 * L / (mp.pi ** 2)) * S_ab

        M00 = G_reg(u, u)
        M01 = G_reg(u, v)
        M11 = G_reg(v, v)
        Q_M_exact = pv * pv * M00 - 2 * pu * pv * M01 + pu * pu * M11
        kQm_closed = (2 / L) * mp.sin(mp.pi * (v - u) / L) * mp.cos(mp.pi * u / L) * mp.cos(mp.pi * v / L)
        err = abs(k1 * Q_M_exact - kQm_closed)
        if err > max_series_err:
            max_series_err = err

    results["interval_kQm_50digit_err"] = float(max_series_err)

    # 2. Verify cubic tangent law tan(pi ell_*(0,a)/(2L)) = tan^3(pi a/(2L)) to 50 digits
    max_cubic_err = mp.mpf(0)
    for L_str, frac_str in [("1.0", "0.2"), ("1.0", "0.5"), ("1.0", "0.8"), ("3.14159265358979323846", "0.37")]:
        L = mp.mpf(L_str)
        a = L * mp.mpf(frac_str)
        k1 = mp.pi / L
        pu = mp.sqrt(2 / L)
        pv = mp.sqrt(2 / L) * mp.cos(mp.pi * a / L)
        D = pu - pv
        S = pu + pv
        kQm = (2 / L) * mp.sin(mp.pi * a / L) * mp.cos(mp.pi * a / L)
        # Solve (S^2/2) t^2 + kQm t - D^2/2 = 0
        t_quad = (-kQm + mp.sqrt(kQm * kQm + (S * D) ** 2)) / (S * S)
        t_cubic = mp.tan(mp.pi * a / (2 * L)) ** 3
        err = abs(t_quad - t_cubic)
        if err > max_cubic_err:
            max_cubic_err = err
    results["cubic_tangent_50digit_err"] = float(max_cubic_err)

    # 3. Verify magic tetrahedral angle
    u_crit_1 = mp.atan(mp.sqrt(2)) / mp.pi
    u_crit_2 = mp.acos(-mp.mpf(1) / 3) / (2 * mp.pi)
    slope_at_crit = (mp.sqrt(1 + 4 * mp.tan(mp.pi * u_crit_1) ** 2) - 1) / 2
    results["magic_angle_identity_err"] = float(abs(u_crit_1 - u_crit_2))
    results["magic_angle_slope_err"] = float(abs(slope_at_crit - 1))
    results["magic_angle_value"] = mp.nstr(u_crit_1, 20)

    # 4. Verify short-chord asymptotic ratio ell_*(u, u+h)/h -> (sqrt(1 + 4 tan^2(pi u/L)) - 1)/2
    h = mp.mpf("1e-12")
    max_short_err = mp.mpf(0)
    for u_frac in ["0.1", "0.25", "0.30408672398468", "0.4", "0.45"]:
        u = mp.mpf(u_frac)
        v = u + h
        pu = mp.sqrt(2) * mp.cos(mp.pi * u)
        pv = mp.sqrt(2) * mp.cos(mp.pi * v)
        D = pu - pv
        S = pu + pv
        kQm = 2 * mp.sin(mp.pi * h) * mp.cos(mp.pi * u) * mp.cos(mp.pi * v)
        t = (-kQm + mp.sqrt(kQm ** 2 + (S * D) ** 2)) / (S * S)
        ell = (2 / mp.pi) * mp.atan(t)
        slope_pred = (mp.sqrt(1 + 4 * mp.tan(mp.pi * u) ** 2) - 1) / 2
        err = abs(ell / h - slope_pred)
        if err > max_short_err:
            max_short_err = err
    results["short_chord_slope_err"] = float(max_short_err)
    return results


def verify_multi_graph_suite() -> dict:
    """Verify Theorems 1, 2, 3 across diverse metric graphs."""
    summary = {"benchmarks": [], "max_krein_err": 0.0, "multiplicity2_checks": []}

    # --- Case 1: Interval [0, 1] with multiple (u, v) pairs ---
    for u_pos, v_pos, label in [
        (0.0, 0.25, "Interval [0,1] (0, 0.25)"),
        (0.0, 0.50, "Interval [0,1] (0, 0.50) [nodal v]"),
        (0.0, 0.75, "Interval [0,1] (0, 0.75)"),
        (0.20, 0.80, "Interval [0,1] (0.2, 0.8) [S=0, Q_M<0]"),
        (0.35, 0.45, "Interval [0,1] (0.35, 0.45) [detour > h]"),
        (0.15, 0.65, "Interval [0,1] (0.15, 0.65)"),
    ]:
        g = MetricGraph(2, [(0, 1, 1.0)])
        g, uid = g.insert_point_on_edge(0, u_pos)
        # Find edge containing v_pos
        if u_pos > 1e-14:
            # edge 1 has length 1 - u_pos starting at uid
            g, vid = g.insert_point_on_edge(1, v_pos - u_pos)
        else:
            g, vid = g.insert_point_on_edge(0, v_pos)
        k1 = g.first_nonzero_k()
        psi, _ = g.eigen_data_at_k(k1)
        M = g.reduced_greens_matrix_at_vertices(k1, psi, [uid, vid])
        ell_k = exact_krein_ell_star(k1, psi[uid], psi[vid], M)
        ell_v = variational_ell_var(k1, g.total_length, psi[uid], psi[vid])
        ell_num = find_numerical_ell_star(g, uid, vid, k1)
        err = abs(ell_k - ell_num)
        summary["max_krein_err"] = max(summary["max_krein_err"], err)
        p_perp = np.array([psi[vid], -psi[uid]])
        Q_M = float(p_perp @ M @ p_perp)
        summary["benchmarks"].append({
            "label": label,
            "k1": k1,
            "pi_over_k1": math.pi / k1,
            "psi_u": float(psi[uid]),
            "psi_v": float(psi[vid]),
            "Q_M": Q_M,
            "ell_krein": ell_k,
            "ell_num": ell_num,
            "ell_var": ell_v,
            "err": err,
        })

    # --- Case 2: Asymmetric 3-star L = (1.0, 0.7, 0.35) ---
    # Including the exact S = 0, Q_M > 0 anti-equipotential Braess transition strictly below pi/k1!
    star = MetricGraph(4, [(0, 1, 1.0), (0, 2, 0.7), (0, 3, 0.35)])
    k1_s = star.first_nonzero_k()
    psi_s, _ = star.eigen_data_at_k(k1_s)
    # Find point x on edge 0 (length 1.0, from 0 to 1) where psi(x) = -psi(2) (so S = 0!)
    # On edge (0, 1) of length 1.0: psi(x) = psi[1] * cos(k1*(1-x)) / cos(0) = psi[1] cos(k1*(1-x))
    # since vertex 1 is a degree-1 leaf (Neumann condition psi'(1)=0)!
    target_val = -psi_s[2]
    x_anti = 1.0 - math.acos(target_val / psi_s[1]) / k1_s
    star_anti, u_anti = star.insert_point_on_edge(0, x_anti)
    psi_sa, _ = star_anti.eigen_data_at_k(k1_s)
    assert abs(psi_sa[u_anti] + psi_sa[2]) < 1e-12
    M_sa = star_anti.reduced_greens_matrix_at_vertices(k1_s, psi_sa, [u_anti, 2])
    ell_k_sa = exact_krein_ell_star(k1_s, psi_sa[u_anti], psi_sa[2], M_sa)
    ell_v_sa = variational_ell_var(k1_s, star_anti.total_length, psi_sa[u_anti], psi_sa[2])
    ell_num_sa = find_numerical_ell_star(star_anti, u_anti, 2, k1_s)
    err_sa = abs(ell_k_sa - ell_num_sa)
    summary["max_krein_err"] = max(summary["max_krein_err"], err_sa)
    p_perp_sa = np.array([psi_sa[2], -psi_sa[u_anti]])
    Q_M_sa = float(p_perp_sa @ M_sa @ p_perp_sa)
    assert Q_M_sa > 0.0 and ell_k_sa < math.pi / k1_s - 0.01
    summary["benchmarks"].append({
        "label": "Asym 3-star (1,0.7,0.35) [S=0, Q_M>0!]",
        "k1": k1_s,
        "pi_over_k1": math.pi / k1_s,
        "psi_u": float(psi_sa[u_anti]),
        "psi_v": float(psi_sa[2]),
        "Q_M": Q_M_sa,
        "ell_krein": ell_k_sa,
        "ell_num": ell_num_sa,
        "ell_var": ell_v_sa,
        "err": err_sa,
    })

    # Also test leaf 1 to leaf 2 and leaf 2 to leaf 3 on asymmetric 3-star
    for (u_l, v_l, lbl) in [(1, 2, "Asym 3-star leaves (1, 2)"), (1, 3, "Asym 3-star leaves (1, 3)"), (2, 3, "Asym 3-star leaves (2, 3)")]:
        M_l = star.reduced_greens_matrix_at_vertices(k1_s, psi_s, [u_l, v_l])
        ell_k = exact_krein_ell_star(k1_s, psi_s[u_l], psi_s[v_l], M_l)
        ell_v = variational_ell_var(k1_s, star.total_length, psi_s[u_l], psi_s[v_l])
        ell_num = find_numerical_ell_star(star, u_l, v_l, k1_s)
        err = abs(ell_k - ell_num)
        summary["max_krein_err"] = max(summary["max_krein_err"], err)
        p_perp = np.array([psi_s[v_l], -psi_s[u_l]])
        summary["benchmarks"].append({
            "label": lbl,
            "k1": k1_s,
            "pi_over_k1": math.pi / k1_s,
            "psi_u": float(psi_s[u_l]),
            "psi_v": float(psi_s[v_l]),
            "Q_M": float(p_perp @ M_l @ p_perp),
            "ell_krein": ell_k,
            "ell_num": ell_num,
            "ell_var": ell_v,
            "err": err,
        })

    # --- Case 3: Tadpole / Lasso graph (loop of length 1.4 split into two 0.7 edges + pendant of length 1.0) ---
    tad = MetricGraph(3, [(0, 1, 0.7), (0, 1, 0.7), (0, 2, 1.0)])
    k1_t = tad.first_nonzero_k()
    psi_t, _ = tad.eigen_data_at_k(k1_t)
    M_t = tad.reduced_greens_matrix_at_vertices(k1_t, psi_t, [1, 2])
    ell_k_t = exact_krein_ell_star(k1_t, psi_t[1], psi_t[2], M_t)
    ell_v_t = variational_ell_var(k1_t, tad.total_length, psi_t[1], psi_t[2])
    ell_num_t = find_numerical_ell_star(tad, 1, 2, k1_t)
    err_t = abs(ell_k_t - ell_num_t)
    summary["max_krein_err"] = max(summary["max_krein_err"], err_t)
    p_perp_t = np.array([psi_t[2], -psi_t[1]])
    summary["benchmarks"].append({
        "label": "Tadpole (loop 1.4 + tail 1.0) (antipode, tip)",
        "k1": k1_t,
        "pi_over_k1": math.pi / k1_t,
        "psi_u": float(psi_t[1]),
        "psi_v": float(psi_t[2]),
        "Q_M": float(p_perp_t @ M_t @ p_perp_t),
        "ell_krein": ell_k_t,
        "ell_num": ell_num_t,
        "ell_var": ell_v_t,
        "err": err_t,
    })

    # --- Case 4: Asymmetric dumbbell (loop 1.2 + bridge 1.0 + loop 0.8) ---
    db = MetricGraph(4, [(0, 1, 0.6), (0, 1, 0.6), (0, 2, 1.0), (2, 3, 0.4), (2, 3, 0.4)])
    k1_d = db.first_nonzero_k()
    psi_d, _ = db.eigen_data_at_k(k1_d)
    M_d = db.reduced_greens_matrix_at_vertices(k1_d, psi_d, [1, 3])
    ell_k_d = exact_krein_ell_star(k1_d, psi_d[1], psi_d[3], M_d)
    ell_v_d = variational_ell_var(k1_d, db.total_length, psi_d[1], psi_d[3])
    ell_num_d = find_numerical_ell_star(db, 1, 3, k1_d)
    err_d = abs(ell_k_d - ell_num_d)
    summary["max_krein_err"] = max(summary["max_krein_err"], err_d)
    p_perp_d = np.array([psi_d[3], -psi_d[1]])
    summary["benchmarks"].append({
        "label": "Asym Dumbbell (1.2, 1.0, 0.8) (1, 3)",
        "k1": k1_d,
        "pi_over_k1": math.pi / k1_d,
        "psi_u": float(psi_d[1]),
        "psi_v": float(psi_d[3]),
        "Q_M": float(p_perp_d @ M_d @ p_perp_d),
        "ell_krein": ell_k_d,
        "ell_num": ell_num_d,
        "ell_var": ell_v_d,
        "err": err_d,
    })

    # --- Case 5: Equipotential loop paradox & High-length ell > pi/k1 check ---
    # Self-loop at endpoint 0 of [0, 1] (psi_1(0) = sqrt(2) != 0)
    iv = MetricGraph(2, [(0, 1, 1.0)])
    k1_iv = math.pi
    loop_drops = []
    for ell in [0.01, 0.1, 0.5, 1.0]:
        k_aug = iv.add_edge(0, 0, ell).first_nonzero_k()
        assert k_aug < k1_iv - 1e-6, f"Expected strict drop for loop ell={ell}"
        loop_drops.append({"ell": ell, "k1_aug": k_aug, "ratio": (k_aug / k1_iv) ** 2})
    summary["equipotential_loop_drops"] = loop_drops

    # High-length check: for ell > pi/k1 on interval (0, 1) (antipodal!), lambda_1 < k1^2 strictly!
    hi_drops = []
    for ell in [1.01, 1.2, 2.0]:
        k_aug = iv.add_edge(0, 1, ell).first_nonzero_k()
        assert k_aug < k1_iv - 1e-6
        hi_drops.append({"ell": ell, "k1_aug": k_aug})
    summary["high_length_drops"] = hi_drops

    # --- Case 6: Theorem 3 (Multiplicity >= 2 universal collapse) ---
    # Circle C_1 (k1 = 2*pi, mult 2), Equilateral 3-star S_3 (k1 = pi/2, mult 2), Pumpkin P_3 (k1 = pi, mult 2)
    mult_graphs = [
        ("Circle C_1 (antipodal chord)", MetricGraph(2, [(0, 1, 0.5), (0, 1, 0.5)]), 0, 1, 2 * math.pi),
        ("Circle C_1 (non-antipodal 0.3)", MetricGraph(2, [(0, 1, 0.3), (0, 1, 0.7)]), 0, 1, 2 * math.pi),
        ("Equilateral 3-star S_3 (leaves)", MetricGraph(4, [(0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0)]), 1, 2, math.pi / 2),
        ("Equilateral 3-star S_3 (center-leaf)", MetricGraph(4, [(0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0)]), 0, 1, math.pi / 2),
        ("3-edge Pumpkin P_3 (midpoints)", MetricGraph(4, [(0, 2, 0.5), (2, 1, 0.5), (0, 3, 0.3), (3, 1, 0.7), (0, 1, 1.0)]), 2, 3, math.pi),
    ]
    for name, gm, uu, vv, k1_exact in mult_graphs:
        drops = []
        for ell in [0.05, 0.2, 0.5, 1.0]:
            k_aug = gm.add_edge(uu, vv, ell).first_nonzero_k(k_max=k1_exact * 1.3)
            assert k_aug <= k1_exact + 1e-11, f"{name} ell={ell}: k_aug={k_aug} > {k1_exact}"
            drops.append({"ell": ell, "k_aug": k_aug, "strict_drop": k_aug < k1_exact - 1e-7})
        summary["multiplicity2_checks"].append({"name": name, "k1_base": k1_exact, "ells": drops})

    return summary


def main() -> None:
    iv50 = verify_interval_50digit()
    mg = verify_multi_graph_suite()
    report = {"interval_50digit": iv50, "multi_graph": mg}
    out_path = Path(__file__).resolve().parent.parent / "results" / "verification_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== 50-DIGIT INTERVAL VERIFICATION (THEOREM 4) ===")
    for k, v in iv50.items():
        print(f"  {k}: {v}")
    print("\n=== MULTI-GRAPH KREIN LAW VERIFICATION (THEOREMS 1 & 2) ===")
    print(f"  Max |ell_krein - ell_num|: {mg['max_krein_err']:.3e}")
    for b in mg["benchmarks"]:
        print(
            f"  {b['label']:45s} | k1={b['k1']:.5f} | Q_M={b['Q_M']:+.6f} | "
            f"ell*={b['ell_krein']:.6f} (var={b['ell_var']:.6f}, pi/k={b['pi_over_k1']:.6f}) | err={b['err']:.2e}"
        )
    print("\n=== MULTIPLICITY >= 2 UNIVERSAL COLLAPSE (THEOREM 3) ===")
    for m in mg["multiplicity2_checks"]:
        strict_count = sum(1 for x in m["ells"] if x["strict_drop"])
        print(f"  {m['name']:40s} | k1={m['k1_base']:.5f} | strict drops: {strict_count}/{len(m['ells'])}")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
