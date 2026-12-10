# -*- coding: utf-8 -*-
"""Regression tests for numerically stable Gamma log-survival (gammainccln).

The deep tail used to be evaluated as ``log(clip(gammaincc(a, x), 1e-35, ...))``:
once ``gammaincc`` underflowed (e.g. Q(1, 900) = exp(-900) ~ 1e-391), every
large observation collapsed to the same constant ``log(1e-35)`` and the
observation gradient vanished.  These tests pin the required behavior:
finite accurate log values and gradients in the deep tail, and correct
differentiation when ordinary and rare observations share a batch.
"""

import numpy as np
import numpy.testing as npt
from autograd import grad, elementwise_grad
from scipy.special import exp1, gammaincc, gammaln

from autograd_gamma import gammainccln

_EULER_GAMMA = 0.5772156649015328606


def _shape_grad_exponential_reference(x):
    """d/da log Q(a, x) at a == 1.

    d/da log Q(1, x) = log(x) + psi? no: = log(x) + gamma + e^x E1(x),
    since d/da log Q|_{a=1} = (d Gamma(a,x)/da)|_{a=1} / Gamma(1,x) - psi(1)
    and psi(1) = -gamma.  For x large, ``exp(x) * exp1(x)`` is evaluated via
    the asymptotic expansion e^x E1(x) = 1/x - 1/x^2 + 2!/x^3 - ...
    """
    if x <= 200.0:
        return np.log(x) + _EULER_GAMMA + np.exp(x) * exp1(x)
    z = 1.0 / x
    series = z
    term = z
    for k in range(2, 16):
        term *= -(k - 1) * z
        series += term
    return np.log(x) + _EULER_GAMMA + series


def test_exponential_deep_tail_log_value_within_one_billionth():
    # The task's acceptance range: observations 100..900, exponential shape a=1,
    # where log Q(1, x) = log exp(-x) = -x exactly.
    x_int = np.arange(100.0, 901.0, dtype=np.float64)
    npt.assert_allclose(gammainccln(1.0, x_int), -x_int, atol=1e-9, rtol=0.0)

    x_dense = np.linspace(100.0, 900.0, 801)
    npt.assert_allclose(gammainccln(1.0, x_dense), -x_dense, atol=1e-9, rtol=0.0)

    for x in (100.0, 500.0, 709.0, 800.0, 900.0):
        value = float(gammainccln(1.0, x))
        assert np.isfinite(value)
        assert abs(value + x) <= 1e-9


def test_exponential_deep_tail_observation_gradient_within_one_billionth():
    x = np.arange(100.0, 901.0, 1.0)
    gx = elementwise_grad(gammainccln, argnum=1)(1.0, x)
    npt.assert_allclose(gx, -1.0, atol=1e-9, rtol=0.0)
    assert np.all(np.isfinite(gx))

    # scalar grad path (as used by grad(gammainccln, argnum=1)(1, x))
    for x0 in (100.0, 250.0, 500.0, 700.0, 900.0):
        g = float(grad(gammainccln, argnum=1)(1.0, x0))
        assert abs(g + 1.0) <= 1e-9, (x0, g)


def test_deep_tail_log_value_is_not_a_constant_plateau():
    # Observations keep growing: log survival must keep decreasing linearly
    # rather than saturating at log(1e-35) ~ -80.59.
    v_899 = float(gammainccln(1.0, 899.0))
    v_900 = float(gammainccln(1.0, 900.0))
    assert v_900 < v_899 - 0.99
    assert v_900 < -899.0


def test_mixed_ordinary_and_rare_events_in_one_batch_are_differentiable():
    x_batch = np.array([0.1, 0.5, 1.0, 2.0, 10.0, 50.0, 100.0, 300.0, 700.0, 900.0])

    values = gammainccln(1.0, x_batch)
    assert values.shape == x_batch.shape
    assert np.all(np.isfinite(values))
    npt.assert_allclose(values, -x_batch, atol=1e-12, rtol=0.0)

    gx = elementwise_grad(gammainccln, argnum=1)(1.0, x_batch)
    assert gx.shape == x_batch.shape
    assert np.all(np.isfinite(gx))
    npt.assert_allclose(gx, -1.0, atol=1e-12, rtol=0.0)

    # shape gradient is finite across the whole mixed batch
    ga = elementwise_grad(gammainccln, argnum=0)(1.0, x_batch)
    assert np.isfinite(float(ga))  # scalar shape -> unbroadcasted sum semantics
    ref_sum = sum(_shape_grad_exponential_reference(float(x)) for x in x_batch)
    npt.assert_allclose(float(ga), ref_sum, rtol=1e-8, atol=1e-8)


def test_scalar_shape_parameter_in_batched_loss_keeps_gradient_semantics():
    x = np.array([1.0, 10.0, 100.0, 900.0])
    expected = sum(_shape_grad_exponential_reference(float(v)) for v in x)

    # sum of log-survivals (the log-likelihood style objective)
    ga_sum = grad(lambda a: gammainccln(a, x).sum(), argnum=0)(1.0)
    npt.assert_allclose(float(ga_sum), expected, rtol=1e-8, atol=1e-8)

    # negative log-likelihood flips the sign
    ga_nll = grad(lambda a: -gammainccln(a, x).sum(), argnum=0)(1.0)
    npt.assert_allclose(float(ga_nll), -expected, rtol=1e-8, atol=1e-8)

    # mean reduction averages the per-observation shape gradients
    ga_mean = grad(lambda a: gammainccln(a, x).mean(), argnum=0)(1.0)
    npt.assert_allclose(float(ga_mean), expected / len(x), rtol=1e-8, atol=1e-8)

    # gradient wrt the batched observations of a scalar reduction is per-element
    gx_nll = grad(lambda a, xx: -gammainccln(a, xx).sum(), argnum=1)(1.0, x)
    npt.assert_allclose(gx_nll, np.ones_like(x), atol=1e-10, rtol=0.0)


def test_shape_gradient_deep_tail_matches_high_precision_identity():
    for x in (100.0, 200.0, 400.0, 700.0, 900.0):
        g = float(grad(gammainccln, argnum=0)(1.0, x))
        ref = _shape_grad_exponential_reference(x)
        npt.assert_allclose(g, ref, rtol=1e-10, atol=1e-9, err_msg=f"a=1, x={x}")


def test_shape_gradient_matches_central_finite_differences():
    for a, x in ((1.0, 100.0), (1.0, 900.0), (0.7, 300.0), (2.0, 50.0)):
        g = float(grad(gammainccln, argnum=0)(a, x))
        h = 1e-4 * max(1.0, abs(a))
        fd = (
            float(gammainccln(a + h, x)) - float(gammainccln(a - h, x))
        ) / (2.0 * h)
        npt.assert_allclose(g, fd, atol=1e-6, rtol=1e-6, err_msg=f"a={a}, x={x}")


def test_observation_gradient_matches_distribution_identity_in_range():
    # In the representable-tail regime the x-gradient is exactly
    # -pdf(a, x) / Q(a, x); compare against scipy's Q.
    for a in (0.5, 1.0, 2.0, 5.0):
        for x in (0.5, 1.0, 5.0, 50.0, 200.0):
            q = float(gammaincc(a, x))
            if not np.isfinite(q) or q <= 0.0:
                continue
            g = float(grad(gammainccln, argnum=1)(a, x))
            ref = -np.exp(-x + (a - 1.0) * np.log(x) - gammaln(a) - np.log(q))
            npt.assert_allclose(g, ref, rtol=1e-10, atol=1e-10, err_msg=f"a={a}, x={x}")


def test_broadcast_batch_shapes_and_unbroadcast():
    a = np.array([[0.5], [1.0], [2.0]])
    x = np.array([[1.0, 10.0, 100.0, 900.0]])

    values = gammainccln(a, x)
    assert values.shape == (3, 4)
    assert np.all(np.isfinite(values))

    ga = grad(lambda aa, xx: gammainccln(aa, xx).sum(), argnum=0)(a, x)
    assert ga.shape == a.shape

    gx = grad(lambda aa, xx: gammainccln(aa, xx).sum(), argnum=1)(a, x)
    assert gx.shape == x.shape

    # x is broadcast across the 3 shape rows; its gradient is summed over them
    ref = np.array(
        [
            sum(float(grad(gammainccln, argnum=1)(float(ai), float(xj))) for ai in a[:, 0])
            for xj in x[0]
        ]
    )
    npt.assert_allclose(gx[0], ref, rtol=1e-8, atol=1e-8)
