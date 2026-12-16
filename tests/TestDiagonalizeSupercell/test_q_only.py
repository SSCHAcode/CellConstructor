"""
DiagonalizeSupercell(q_only=True) must reproduce the standard path without
allocating the (3N, 3N) supercell polarization matrix: same frequencies, same
q-space modes, and a (iq, band) map that points every sorted supercell mode
at the q-space mode it comes from. The routine must also leave the dynamical
matrices of the caller untouched.
"""
import os
import numpy as np
import pytest

import cellconstructor as CC
import cellconstructor.Phonons


DATA = os.path.dirname(os.path.abspath(__file__))


@pytest.mark.parametrize("root, nqirr", [("prova", 4), ("CsSnI3_dyn_", 10),
                                         ("sscha_converged_tetra_dyn_", 3)])
def test_q_only_matches_return_qmodes(root, nqirr):
    dyn = CC.Phonons.Phonons(os.path.join(DATA, root), nqirr)
    before = [np.array(d, copy=True) for d in dyn.dynmats]

    w, pols, w_q, pols_q = dyn.DiagonalizeSupercell(return_qmodes=True)
    w2, mode_iq, mode_band, w_q2, pols_q2 = dyn.DiagonalizeSupercell(q_only=True)

    assert np.array_equal(w, w2)
    assert np.array_equal(w_q, w_q2)
    assert np.array_equal(pols_q, pols_q2)
    assert np.all(mode_iq >= 0) and np.all(mode_band >= 0)
    assert np.array_equal(w_q2[mode_band, mode_iq], w2)
    # A q point with q != -q + G gives two real supercell modes (cos and sin)
    # per band, a q = -q + G point gives one: each (iq, band) is used once or
    # twice, and the total is the number of supercell modes.
    pairs, counts = np.unique(np.stack([mode_iq, mode_band]), axis=1,
                              return_counts=True)
    assert set(counts.tolist()) <= {1, 2}
    assert counts.sum() == len(w2)

    for d0, d in zip(before, dyn.dynmats):
        assert np.array_equal(d0, d), "DiagonalizeSupercell mutated dynmats"


def test_adjust_qstar_moves_the_gamma_block():
    """Gamma neither first nor last: AdjustQStar must bring the Gamma block
    (not the last q visited by its search loop) to the front."""
    dyn = CC.Phonons.Phonons(os.path.join(DATA, "prova"), 4)
    nq = len(dyn.q_tot)
    g0 = [i for i, q in enumerate(dyn.q_tot) if np.max(np.abs(q)) < 1e-8][0]
    mid = nq // 2 if nq // 2 != g0 else nq // 2 + 1
    for lst in (dyn.q_tot, dyn.dynmats):
        lst[g0], lst[mid] = lst[mid], lst[g0]
    assert 0 < mid < nq - 1
    gamma_dyn = np.array(dyn.dynmats[mid], copy=True)

    dyn.AdjustQStar()

    assert np.max(np.abs(dyn.q_tot[0])) < 1e-8
    assert np.allclose(dyn.dynmats[0], gamma_dyn)
