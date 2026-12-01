import numpy as np
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from benchid.calibration import far, tau_at_far
from benchid.identity import match_rate
from benchid.stats import cluster_bootstrap_mean, paired_difference_t, per_identity_means

rounded = st.floats(-1, 1, allow_nan=False).map(lambda x: round(x, 2))
scores = arrays(np.float64, st.integers(1, 200), elements=rounded)
alphas = st.floats(1e-4, 0.5)


@given(scores, alphas)
def test_the_calibrated_threshold_never_exceeds_the_target_far(s, alpha):
    assert far(s, tau_at_far(s, alpha)) <= alpha


@given(scores, alphas)
def test_the_calibrated_threshold_is_the_lowest_that_meets_the_far(s, alpha):
    tau = tau_at_far(s, alpha)
    below = s[s < tau]
    if below.size:
        assert far(s, below.max()) > alpha


@given(scores, st.floats(-1, 1), st.floats(-1, 1))
def test_raising_tau_never_raises_the_match_rate(s, t1, t2):
    low, high = sorted((t1, t2))
    assert match_rate(s, high) <= match_rate(s, low)


@st.composite
def clustered(draw):
    k = draw(st.integers(2, 12))
    identity = np.repeat(np.arange(k), draw(st.integers(1, 6)))
    a = draw(arrays(np.float64, identity.size, elements=rounded))
    b = draw(arrays(np.float64, identity.size, elements=rounded))
    return a, b, identity


@given(clustered(), st.randoms(use_true_random=False))
def test_identity_means_do_not_depend_on_row_order(data, random):
    a, _, identity = data
    order = np.array(random.sample(range(identity.size), identity.size))
    assert np.allclose(per_identity_means(a, identity), per_identity_means(a[order], identity[order]))


@given(clustered())
def test_swapping_arms_flips_the_sign_of_the_paired_difference(data):
    a, b, identity = data
    ab, ba = paired_difference_t(a, b, identity, identity), paired_difference_t(b, a, identity, identity)
    assert np.isclose(ab.point, -ba.point)


@given(clustered())
def test_the_cluster_bootstrap_point_is_the_mean_of_identity_means(data):
    a, _, identity = data
    e = cluster_bootstrap_mean(a, identity, n_boot=200, rng=np.random.default_rng(0))
    assert np.isclose(e.point, per_identity_means(a, identity).mean())
    assert e.low <= e.high
    assert e.n_identities == np.unique(identity).size
