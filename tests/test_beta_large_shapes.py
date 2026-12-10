# -*- coding: utf-8 -*-
"""Regression tests for stable Beta CDF / quantile gradients at large shapes.

When both Beta shape parameters are large the density expression used by the
x-/p-VJPs, ``x**(a-1) * (1-x)**(b-1) / beta(a, b)``, evaluates its numerator
and ``beta(a, b)`` separately and both underflow to zero (e.g.
Beta(1000, 1000) at x = 0.5 has density ~= 35.7 while every raw factor is
0.0 in float64).  The resulting 0/0 made ``grad(betainc, argnum=2)`` and
``grad(betaincinv, argnum=2)`` NaN, poisoning any optimizer that differentiated
through the CDF/quantile mapping.

These tests pin the required behavior:
  * representable derivatives stay finite for large (incl. asymmetric) shapes;
  * the CDF<->quantile round-trip chain derivative is 1 within 1e-7;
  * asymmetric densities keep matching scipy;
  * shape-parameter broadcasting / batch unbroadcast semantics are unchanged;
  * regular parameter ranges keep their original precision.
"""
import numpy as np
import numpy.testing as npt
import pytest
from autograd import grad, elementwise_grad
from scipy.stats import beta as scipy_beta_pdf

from autograd_gamma import betainc, betaincinv, betaincln


LARGE_SYMMETRIC = [(1000.0, 1000.0), (10000.0, 10000.0), (100000.0, 100000.0)]
LARGE_ASYMMETRIC = [(1000.0, 100.0), (100.0, 1000.0), (5000.0, 2000.0), (10000.0, 3000.0)]
INTERIOR_P = np.linspace(0.02, 0.98, 13)


@pytest.mark.parametrize("a,b", LARGE_SYMMETRIC + LARGE_ASYMMETRIC)
def test_large_shape_cdf_x_gradient_is_finite_and_accurate(a, b):
    for p in INTERIOR_P:
        q = float(betaincinv(a, b, p))
        g = float(grad(betainc, argnum=2)(a, b, q))
        assert np.isfinite(g), (a, b, p, q, g)
        ref = float(scipy_beta_pdf.pdf(q, a, b))
        npt.assert_allclose(g, ref, rtol=1e-8, atol=1e-10,
                           err_msg=f"dI/dx mismatch at a={a}, b={b}, p={p}")


@pytest.mark.parametrize("a,b", LARGE_SYMMETRIC + LARGE_ASYMMETRIC)
def test_large_shape_quantile_p_gradient_is_finite(a, b):
    for p in INTERIOR_P:
        g = float(grad(betaincinv, argnum=2)(a, b, p))
        assert np.isfinite(g), (a, b, p, g)
        q = float(betaincinv(a, b, p))
        # inverse-function theorem: dQ/dp = 1 / pdf(Q(p))
        npt.assert_allclose(g, 1.0 / scipy_beta_pdf.pdf(q, a, b),
                            rtol=1e-8, atol=1e-10)


def test_original_nan_regression_center_case():
    # The exact case from the report: Beta(1000, 1000) at the center.
    gx = grad(betainc, argnum=2)(1000.0, 1000.0, 0.5)
    gp = grad(betaincinv, argnum=2)(1000.0, 1000.0, 0.5)
    assert np.isfinite(gx) and np.isfinite(gp)
    npt.assert_allclose(gx, 35.6780222917, rtol=1e-10)
    npt.assert_allclose(gp, 1.0 / 35.6780222917, rtol=1e-10)


@pytest.mark.parametrize("a,b", LARGE_SYMMETRIC + LARGE_ASYMMETRIC)
def test_cdf_quantile_roundtrip_chain_is_one(a, b):
    max_err = 0.0
    for p in INTERIOR_P:
        q = betaincinv(a, b, p)
        d_q_dp = grad(betaincinv, argnum=2)(a, b, p)
        d_i_dx = grad(betainc, argnum=2)(a, b, q)
        chain = d_q_dp * d_i_dx
        max_err = max(max_err, abs(chain - 1.0))
    assert max_err <= 1e-7, (a, b, max_err)
    # The bound is met with ~machine precision by the shared log-density.
    assert max_err < 1e-12


@pytest.mark.parametrize("a,b", [(1000.0, 1000.0), (1000.0, 100.0), (5000.0, 2000.0)])
def test_composed_roundtrip_autograd_gradient(a, b):
    p = 0.37
    # I(a, b, Q(a, b, p)) == p  ->  derivative wrt p is 1
    g_forward = grad(lambda pp: betainc(a, b, betaincinv(a, b, pp)))(p)
    npt.assert_allclose(g_forward, 1.0, atol=1e-7)
    # Q(a, b, I(a, b, x)) == x  ->  derivative wrt x is 1
    x = float(betaincinv(a, b, p))
    g_backward = grad(lambda xx: betaincinv(a, b, betainc(a, b, xx)))(x)
    npt.assert_allclose(g_backward, 1.0, atol=1e-7)


@pytest.mark.parametrize("a,b", [(1000.0, 100.0), (100.0, 1000.0),
                                 (10000.0, 100.0), (100.0, 10000.0),
                                 (5000.0, 2000.0), (100000.0, 1000.0)])
def test_asymmetric_density_accuracy_against_scipy(a, b):
    ps = np.linspace(0.01, 0.99, 21)
    xs = np.array([betaincinv(a, b, p) for p in ps])
    g = np.array([grad(betainc, argnum=2)(a, b, x) for x in xs])
    ref = scipy_beta_pdf.pdf(xs, a, b)
    npt.assert_allclose(g, ref, rtol=1e-6, atol=1e-10)


def test_betaincln_large_shapes_gradient_finite():
    for a, b in [(1000.0, 1000.0), (1000.0, 100.0), (5000.0, 2000.0)]:
        x = float(betaincinv(a, b, 0.5))
        g = grad(betaincln, argnum=2)(a, b, x)
        assert np.isfinite(g), (a, b, g)


def test_broadcast_batch_x_gradient_matches_per_element():
    a = np.array([[1000.0], [2000.0]])
    b = np.array([1000.0, 2000.0, 3000.0])
    x = np.full((2, 3), 0.5)

    gx_batch = elementwise_grad(betainc, argnum=2)(a, b, x)
    assert gx_batch.shape == (2, 3)
    for i in range(2):
        for j in range(3):
            gx_scalar = grad(betainc, argnum=2)(float(a[i, 0]), float(b[j]), 0.5)
            npt.assert_allclose(gx_batch[i, j], gx_scalar, rtol=1e-12, atol=1e-14)
    assert np.all(np.isfinite(gx_batch))

    p = np.linspace(0.1, 0.9, 6).reshape(2, 3)
    gp_batch = elementwise_grad(betaincinv, argnum=2)(a, b, p)
    assert gp_batch.shape == (2, 3)
    for i in range(2):
        for j in range(3):
            gp_scalar = grad(betaincinv, argnum=2)(float(a[i, 0]), float(b[j]), float(p[i, j]))
            npt.assert_allclose(gp_batch[i, j], gp_scalar, rtol=1e-12, atol=1e-14)
    assert np.all(np.isfinite(gp_batch))


def test_broadcast_reduced_loss_unbroadcasts_shape_grads():
    a = np.array([[1000.0], [2000.0]])
    b = np.array([1000.0, 2000.0, 3000.0])
    x = np.array([[0.42, 0.5, 0.58], [0.46, 0.5, 0.54]])

    loss = lambda a, b, x: np.sum(betainc(a, b, x))
    ga = grad(loss, argnum=0)(a, b, x)
    gb = grad(loss, argnum=1)(a, b, x)
    gx = grad(loss, argnum=2)(a, b, x)

    assert ga.shape == (2, 1)
    assert gb.shape == (3,)
    assert gx.shape == (2, 3)
    assert all(np.all(np.isfinite(v)) for v in (ga, gb, gx))

    ref_ga = np.zeros((2, 1))
    ref_gb = np.zeros((3,))
    for i in range(2):
        for j in range(3):
            ai, bj, xij = float(a[i, 0]), float(b[j]), float(x[i, j])
            ref_ga[i, 0] += grad(betainc, argnum=0)(ai, bj, xij)
            ref_gb[j] += grad(betainc, argnum=1)(ai, bj, xij)
    npt.assert_allclose(ga, ref_ga, rtol=1e-9, atol=1e-12)
    npt.assert_allclose(gb, ref_gb, rtol=1e-9, atol=1e-12)


def test_broadcast_composed_roundtrip_batch_gradients_finite():
    a = np.array([[1000.0], [2000.0]])
    b = np.array([1000.0, 2000.0, 3000.0])
    p = np.linspace(0.1, 0.9, 6).reshape(2, 3)
    loss = lambda a, b, p: np.mean(betainc(a, b, betaincinv(a, b, p)))
    for argnum, shape in [(0, (2, 1)), (1, (3,)), (2, (2, 3))]:
        g = grad(loss, argnum=argnum)(a, b, p)
        assert np.shape(g) == shape
        assert np.all(np.isfinite(g)), (argnum, g)


@pytest.mark.parametrize("a,b,x", [
    (0.3, 1.0, 0.05), (1.0, 1.0, 0.5), (2.0, 3.0, 0.4),
    (10.0, 2.0, 0.8), (50.0, 50.0, 0.5), (100.0, 100.0, 0.5),
    (1.0, 2.0, 0.0), (1.0, 2.0, 1.0), (2.0, 1.0, 0.0),
])
def test_regular_range_density_precision_unchanged(a, b, x):
    g = float(grad(betainc, argnum=2)(a, b, x))
    ref = float(scipy_beta_pdf.pdf(x, a, b))
    # Includes endpoint limits: density is finite/zero for these shape choices.
    assert np.isfinite(g)
    npt.assert_allclose(g, ref, rtol=1e-10, atol=1e-12)


def test_regular_range_quantile_gradient_check_grad_style():
    from scipy.optimize import check_grad
    for a, b in [(0.5, 1.0), (1.0, 2.0), (2.0, 2.0), (10.0, 10.0)]:
        for p0 in [0.1, 0.5, 0.9]:
            err = check_grad(
                lambda p: betaincinv(a, b, p),
                lambda p: grad(betaincinv, argnum=2)(a, b, p),
                p0,
            )
            assert err < 1e-4, (a, b, p0, err)
