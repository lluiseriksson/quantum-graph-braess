import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from verify_quantum_braess import (
    MetricGraph,
    exact_krein_ell_star,
    variational_ell_var,
    find_numerical_ell_star,
    verify_interval_50digit,
    verify_multi_graph_suite,
)


def test_interval_50digit_identities():
    res = verify_interval_50digit()
    assert res["interval_kQm_50digit_err"] < 1e-50
    assert res["cubic_tangent_50digit_err"] < 1e-50
    assert res["magic_angle_identity_err"] < 1e-50
    assert res["magic_angle_slope_err"] < 1e-50
    assert res["short_chord_slope_err"] < 1e-10


def test_multi_graph_krein_and_variational_bounds():
    mg = verify_multi_graph_suite()
    assert mg["max_krein_err"] < 1e-9
    for b in mg["benchmarks"]:
        assert b["ell_krein"] <= b["ell_var"] + 1e-10
        assert b["ell_krein"] <= b["pi_over_k1"] + 1e-10


def test_anti_equipotential_asymmetric_star_sign_transition():
    star = MetricGraph(4, [(0, 1, 1.0), (0, 2, 0.7), (0, 3, 0.35)])
    k1 = star.first_nonzero_k()
    psi, _ = star.eigen_data_at_k(k1)
    x_anti = 1.0 - math.acos(-psi[2] / psi[1]) / k1
    g, uid = star.insert_point_on_edge(0, x_anti)
    psi_g, _ = g.eigen_data_at_k(k1)
    assert abs(psi_g[uid] + psi_g[2]) < 1e-12
    M = g.reduced_greens_matrix_at_vertices(k1, psi_g, [uid, 2])
    p_perp = np.array([psi_g[2], -psi_g[uid]])
    Q_M = float(p_perp @ M @ p_perp)
    assert Q_M > 0.02
    ell_k = exact_krein_ell_star(k1, psi_g[uid], psi_g[2], M)
    ell_num = find_numerical_ell_star(g, uid, 2, k1)
    assert ell_k < math.pi / k1 - 0.02
    assert abs(ell_k - ell_num) < 1e-10


def test_high_length_universal_braess_and_multiplicity_collapse():
    # High-length regime ell > pi/k1: even antipodal interval endpoints drop strictly
    iv = MetricGraph(2, [(0, 1, 1.0)])
    assert iv.add_edge(0, 1, 1.05).first_nonzero_k() < math.pi - 1e-4
    # Multiplicity-2 circle: never rises above 2*pi for any chord
    circ = MetricGraph(2, [(0, 1, 0.37), (0, 1, 0.63)])
    for ell in [0.05, 0.3, 0.8]:
        assert circ.add_edge(0, 1, ell).first_nonzero_k(k_max=8.0) < 2 * math.pi - 1e-5
