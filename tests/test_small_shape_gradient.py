# -*- coding: utf-8 -*-
"""
Regression tests for the shape (first argument) gradient of the regularized
incomplete gamma functions when the shape parameter is extremely small.

For ``a`` down to 1e-8 the CDF ``gammainc(a, x)`` is still well defined, but
the previous fixed-step central difference (step floor 1e-7) stepped across
the ``a > 0`` boundary and produced NaN shape gradients.  These tests pin the
required behaviour:

* finite, representable shape gradients for ``a`` in [1e-8, 1e-3] with
  relative accuracy better than 1e-5 against an independent reference;
* ``d gammainc/da + d gammaincc/da == 0`` (the complement identity);
* correct reduction when scalar and array parameters are mixed;
* the log variants stay finite at the boundary.
"""
import warnings

import numpy as np
import numpy.testing as npt
import pytest
from autograd import grad, elementwise_grad
from scipy.special import gammaincc as _scipy_gammaincc

import autograd_gamma as ag


def _reference_dq_da(a, x, rel_step=1e-5):
    """Independent float64 reference: two-point relative-step central diff of Q."""
    A = np.asarray(a, dtype=float)
    X = np.asarray(x, dtype=float)
    A, X = np.broadcast_arrays(A, X)
    h = A * rel_step
    h = (A + h) - A
    return (_scipy_gammaincc(A + h, X) - _scipy_gammaincc(A - h, X)) / (2.0 * h)


SHAPE_GRID = np.logspace(-8, -3, 9)
X_GRID = np.array([1e-3, 1e-2, 1e-1, 1.0, 5.0, 10.0, 20.0])


@pytest.mark.parametrize("a", SHAPE_GRID)
@pytest.mark.parametrize("x", X_GRID)
def test_small_shape_gradients_finite_and_accurate(a, x):
    d_p = grad(ag.gammainc, argnum=0)(a, x)
    d_q = grad(ag.gammaincc, argnum=0)(a, x)

    assert np.isfinite(d_p), (a, x, d_p)
    assert np.isfinite(d_q), (a, x, d_q)

    ref_q = _reference_dq_da(a, x)
    # P = 1 - Q, so dP/da = -dQ/da.
    npt.assert_allclose(d_q, ref_q, rtol=1e-5, atol=1e-12)
    npt.assert_allclose(d_p, -ref_q, rtol=1e-5, atol=1e-12)


@pytest.mark.parametrize("a", SHAPE_GRID)
@pytest.mark.parametrize("x", X_GRID)
def test_complementary_shape_gradients_cancel_exactly(a, x):
    d_p = grad(ag.gammainc, argnum=0)(a, x)
    d_q = grad(ag.gammaincc, argnum=0)(a, x)
    # The two VJPs share one derivative estimate with opposite signs, so the
    # complement sum is zero to floating-point exactness.
    assert d_p + d_q == 0.0

    # And through a single combined expression.
    combined = grad(lambda aa, xx: ag.gammainc(aa, xx) + ag.gammaincc(aa, xx), argnum=0)
    npt.assert_allclose(combined(a, x), 0.0, atol=1e-12)


def test_zero_observation_gives_zero_shape_gradient():
    for a in [1e-8, 1e-6, 1e-3]:
        d_p = grad(ag.gammainc, argnum=0)(a, 0.0)
        d_q = grad(ag.gammaincc, argnum=0)(a, 0.0)
        assert d_p == 0.0
        assert d_q == 0.0


def test_mixed_array_shape_and_scalar_observation_reduces_correctly():
    a = np.logspace(-8, -3, 6)
    x = 1.0
    # Scalar-output loss over an array-valued shape parameter: the gradient is
    # the per-shape elementwise derivative (no summation over `a`).
    g_a = grad(lambda A: ag.gammainc(A, x).sum())(a)
    ref = -_reference_dq_da(a, x)
    assert g_a.shape == a.shape
    npt.assert_allclose(g_a, ref, rtol=1e-5, atol=1e-12)
    assert np.isfinite(g_a).all()


def test_mixed_scalar_shape_and_array_observation_sums_backprop():
    a = 1e-8
    x = np.logspace(-3, 2, 8)
    # Gradient wrt the scalar shape must aggregate (sum) over all observations.
    g_a = grad(lambda aa: ag.gammainc(aa, x).sum())(a)
    ref = -_reference_dq_da(a, x).sum()
    assert np.isscalar(g_a) or np.shape(g_a) == ()
    npt.assert_allclose(g_a, ref, rtol=1e-5, atol=1e-10)
    assert np.isfinite(g_a)


def test_elementwise_grad_matching_arrays():
    a = np.logspace(-8, -3, 4)
    x = np.logspace(-2, 2, 4)
    g = elementwise_grad(ag.gammainc, argnum=0)(a, x)
    assert g.shape == a.shape
    assert np.isfinite(g).all()
    ref = -_reference_dq_da(a, x)
    npt.assert_allclose(g, ref, rtol=1e-5, atol=1e-12)


def test_broadcast_parameters_are_aggregated_to_parameter_shape():
    # a has a broadcast axis (4, 1), x has (1, 5); a scalar loss over the
    # broadcast output must reduce the cotangent back to each parameter shape.
    a = np.logspace(-8, -3, 4)[:, None]
    x = np.logspace(-2, 2, 5)[None, :]
    g_a = grad(lambda A: ag.gammainc(A, x).sum())(a)
    g_x = grad(lambda X: ag.gammainc(a, X).sum())(x)

    assert g_a.shape == a.shape
    assert g_x.shape == x.shape
    assert np.isfinite(g_a).all() and np.isfinite(g_x).all()

    ref_dp = -_reference_dq_da(np.broadcast_to(a, (4, 5)), np.broadcast_to(x, (4, 5)))
    npt.assert_allclose(g_a, ref_dp.sum(axis=1, keepdims=True), rtol=1e-5, atol=1e-12)
    # x-direction gradient is the analytic gamma PDF (preserved behaviour).
    from autograd.scipy.special import gammaln as _gammaln

    pdf = np.exp(-np.broadcast_to(x, (4, 5))
                 + np.log(np.broadcast_to(x, (4, 5))) * (np.broadcast_to(a, (4, 5)) - 1)
                 - _gammaln(np.broadcast_to(a, (4, 5))))
    npt.assert_allclose(g_x, pdf.sum(axis=0, keepdims=True), rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("fn", [ag.gammaincln, ag.gammainccln])
def test_small_shape_log_gradients_finite(fn):
    for a in [1e-8, 1e-6, 1e-3]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g_a = grad(fn, argnum=0)(a, 1.0)
            g_x = grad(fn, argnum=1)(a, 1.0)
        assert np.isfinite(g_a), (fn.__name__, a, g_a)
        assert np.isfinite(g_x), (fn.__name__, a, g_x)


def test_fit_from_near_parameter_boundary_converges():
    # Fit a small shape (1e-4) from a start at 1e-8 through the gammainc shape
    # VJP with L-BFGS-B; before the fix the shape gradient was NaN at 1e-8 and
    # the fit aborted at the parameter-domain edge.
    from scipy.optimize import minimize

    a_true = 1e-4
    x = np.array([0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0])
    target = ag.gammainc(a_true, x)

    def loss(theta):
        a = theta[0]
        return ((ag.gammainc(a, x) - target) ** 2).sum()

    result = minimize(
        loss,
        x0=np.array([1e-8]),
        jac=grad(loss),
        method="L-BFGS-B",
        bounds=[(1e-10, 1.0)],
        options={"maxiter": 200},
    )
    assert result.success, result.message
    assert np.isfinite(result.x).all()
    assert np.isfinite(result.jac).all()
    npt.assert_allclose(result.x[0], a_true, rtol=1e-4, atol=0.0)

