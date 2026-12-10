# -*- coding: utf-8 -*-
import numpy as _numpy
from autograd.extend import primitive, defvjp
from autograd import numpy as np
from autograd.scipy.special import gammaln, beta
from autograd.numpy.numpy_vjps import unbroadcast_f
from scipy.special import (
    gammainc as _scipy_gammainc,
    gammaincc as _scipy_gammaincc,
    gamma,
    betainc as _scipy_betainc,
    gammainccinv as _scipy_gammainccinv,
    gammaincinv as _scipy_gammaincinv,
    betaincinv as _scipy_betaincinv,
    gammaln as _scipy_gammaln,
    digamma as _scipy_digamma,
)

__all__ = [
    "gamma",  # gamma function
    "gammainc",  # regularized lower incomplete gamma function
    "gammaincln",  # log of regularized lower incomplete gamma function
    "gammaincc",  # regularized upper incomplete gamma function
    "gammainccln",  # log of regularized upper incomplete gamma function
    "beta",  # beta function
    "betainc",  # incomplete beta function
    "betaincln",  # log of incomplete beta function
    'gammaincinv', # inverse of the gammainc w.r.t. the second argument, solves y = P(a, x)
    'gammainccinv', # inverse of the gammaincc w.r.t. the second argument, solves y = Q(a, x)
    'betaincinv', # inverse of the betainc, solves y = B(a, b, x)
]


LOG_EPISILON = 1e-35
MACHINE_EPISLON_POWER = np.finfo(float).eps ** (1 / 3)


# ---------------------------------------------------------------------------
# Numerically stable log of the Gamma survival function
#
# gammainccln(a, x) = log Q(a, x), where Q(a, x) = gammaincc(a, x) =
# Gamma(a, x) / Gamma(a) is the regularized upper incomplete gamma.
#
# A direct ``log(clip(gammaincc(a, x)))`` loses the deep tail: for example
# Q(1, 900) = exp(-900) ~ 1e-391 underflows to 0.0 in float64, so clipping
# to LOG_EPISILON makes every observation past ~700 collapse to the same
# constant log(LOG_EPISILON) and the observation gradient collapses to 0.
#
# The routines below evaluate log Q in log space with vectorized, branch-free
# selection between the two standard representations:
#   * upper tail (x >= a + 1): the modified Lentz continued fraction for
#     Q(a, x), keeping the large prefactor ``exp(-x) * x**a / Gamma(a)``
#     in log space (its continued-fraction factor stays O(1/x));
#   * body (x < a + 1): the convergent power series for P(a, x) and
#     log Q = log1p(-P).
# The derivative with respect to the shape ``a`` is propagated through the
# same recurrences (each recurrence carries its a-derivative), giving an
# analytic shape gradient that remains finite and accurate in the deep tail.
# All routines are plain numpy (they run inside a primitive's raw function
# and inside VJP closures, where arguments are concrete float64 values).
# ---------------------------------------------------------------------------

_GAMMA_LOG_FPMIN = 1e-300
_GAMMA_TAIL_CF_ITERS = 100
_GAMMA_BODY_SERIES_ITERS = 500


def _log_gammaincc_tail(a, x):
    """log Q(a, x) in the upper-tail regime via the Lentz continued fraction."""
    log_pref = -x + a * _numpy.log(x) - _scipy_gammaln(a)

    # Modified Lentz evaluation of the continued-fraction factor C in
    # Q(a, x) = exp(log_pref) * C.  For a == 1 the first iteration already
    # gives C == 1/x, hence log Q(1, x) == -x to machine precision.
    b = x + 1.0 - a
    c = _numpy.full_like(b, 1.0 / _GAMMA_LOG_FPMIN)
    d = 1.0 / b
    h = d
    for i in range(1, _GAMMA_TAIL_CF_ITERS + 1):
        an = -i * (i - a)
        b = b + 2.0
        d = an * d + b
        d = _numpy.where(_numpy.abs(d) < _GAMMA_LOG_FPMIN, _GAMMA_LOG_FPMIN, d)
        c = b + an / c
        c = _numpy.where(_numpy.abs(c) < _GAMMA_LOG_FPMIN, _GAMMA_LOG_FPMIN, c)
        d = 1.0 / d
        h = h * (d * c)
    return log_pref + _numpy.log(h)


def _log_gammaincc_body(a, x):
    """log Q(a, x) in the body regime via the power series for P(a, x)."""
    log_pref = -x + a * _numpy.log(x) - _scipy_gammaln(a)

    # P(a, x) = exp(log_pref) * S, with
    # S = 1/a + x/(a(a+1)) + x^2/(a(a+1)(a+2)) + ...
    term = 1.0 / a
    series = term
    for n in range(_GAMMA_BODY_SERIES_ITERS):
        term = term * x / (a + n + 1.0)
        series = series + term
    p = _numpy.exp(log_pref) * series
    return _numpy.log1p(-_numpy.clip(p, 0.0, 1.0))


def _log_gammaincc(a, x):
    """Stable ``log(gammaincc(a, x))`` for broadcastable float64 arrays."""
    a = _numpy.asarray(a, dtype=_numpy.float64)
    x = _numpy.asarray(x, dtype=_numpy.float64)
    with _numpy.errstate(all="ignore"):
        tail = _log_gammaincc_tail(a, x)
        body = _log_gammaincc_body(a, x)
        on_tail = x >= a + 1.0
        result = _numpy.where(on_tail, tail, body)
        # Safety net for extreme corners where the body series rounds
        # P to 1: the tail continued fraction remains well defined.
        result = _numpy.where(_numpy.isfinite(result), result, tail)
    return result


def _log_gammaincc_tail_da(a, x):
    """d/da log Q(a, x) in the tail regime, differentiating the CF recurrence."""
    log_pref_a = _numpy.log(x) - _scipy_digamma(a)

    b = x + 1.0 - a
    c = _numpy.full_like(b, 1.0 / _GAMMA_LOG_FPMIN)
    d = 1.0 / b          # carried inverse denominator state
    h = d
    # derivatives with respect to a (x held fixed)
    b_d = _numpy.full_like(b, -1.0)   # b = x + 1 - a + 2i
    c_d = _numpy.zeros_like(c)
    d_d = 1.0 / b ** 2                # d = 1/b, db/da = -1
    h_d = d_d

    for i in range(1, _GAMMA_TAIL_CF_ITERS + 1):
        an = -i * (i - a)            # = i * (a - i)
        an_d = float(i)
        b = b + 2.0

        d_raw = an * d + b
        d_raw_d = an_d * d + an * d_d + b_d
        guard_d = _numpy.abs(d_raw) < _GAMMA_LOG_FPMIN
        d_guard = _numpy.where(guard_d, _GAMMA_LOG_FPMIN, d_raw)
        d_guard_d = _numpy.where(guard_d, 0.0, d_raw_d)

        c_raw = b + an / c
        c_raw_d = b_d + an_d / c - an * c_d / c ** 2
        guard_c = _numpy.abs(c_raw) < _GAMMA_LOG_FPMIN
        c = _numpy.where(guard_c, _GAMMA_LOG_FPMIN, c_raw)
        c_d = _numpy.where(guard_c, 0.0, c_raw_d)

        d = 1.0 / d_guard
        d_d = -d_guard_d / d_guard ** 2
        delta = d * c
        delta_d = d_d * c + d * c_d

        h_new = h * delta
        h_d_new = h_d * delta + h * delta_d
        h, h_d = h_new, h_d_new

    # d/da [log_pref + log h] = (log x - psi(a)) + h_d / h
    return log_pref_a + h_d / h


def _log_gammaincc_body_da(a, x):
    """d/da log Q(a, x) in the body regime, differentiating the P series."""
    log_pref_a = _numpy.log(x) - _scipy_digamma(a)

    term = 1.0 / a
    term_d = -1.0 / a ** 2
    series = term
    series_d = term_d
    for n in range(_GAMMA_BODY_SERIES_ITERS):
        denom = a + n + 1.0
        ratio = x / denom
        ratio_d = -x / denom ** 2
        term_new = term * ratio
        term_d_new = term_d * ratio + term * ratio_d
        term, term_d = term_new, term_d_new
        series = series + term
        series_d = series_d + term_d

    log_pref = -x + a * _numpy.log(x) - _scipy_gammaln(a)
    p = _numpy.exp(log_pref) * series
    p_d = p * (log_pref_a + series_d / series)
    q = 1.0 - p
    # log Q = log(1 - P)  =>  d/da log Q = -P_a / (1 - P)
    return -p_d / q


def _log_gammaincc_shape_grad(a, x):
    """Analytic d/da log Q(a, x), same broadcast shape as ``_log_gammaincc``."""
    a = _numpy.asarray(a, dtype=_numpy.float64)
    x = _numpy.asarray(x, dtype=_numpy.float64)
    with _numpy.errstate(all="ignore"):
        tail_da = _log_gammaincc_tail_da(a, x)
        body_da = _log_gammaincc_body_da(a, x)
        on_tail = x >= a + 1.0
        result = _numpy.where(on_tail, tail_da, body_da)
        result = _numpy.where(_numpy.isfinite(result), result, tail_da)
    return result


gammainc = primitive(_scipy_gammainc)
gammaincc = primitive(_scipy_gammaincc)
betainc = primitive(_scipy_betainc)
gammainccinv = primitive(_scipy_gammainccinv)
gammaincinv = primitive(_scipy_gammaincinv)
betaincinv = primitive(_scipy_betaincinv)


@primitive
def gammainccln(a, x):
    # Log of the regularized upper incomplete gamma (Gamma survival).
    # Computed in log space so deep-tail values stay finite and accurate
    # instead of saturating at log(LOG_EPISILON) after gammaincc underflows.
    return _log_gammaincc(a, x)


@primitive
def gammaincln(a, x):
    return np.log(np.clip(gammainc(a, x), LOG_EPISILON, 1 - LOG_EPISILON))


@primitive
def betaincln(a, b, x):
    return np.log(np.clip(betainc(a, b, x), LOG_EPISILON, 1 - LOG_EPISILON))


def central_difference_of_(f, argnum=0):
    """
    5th order approximation.
    """
    new_f = lambda x, *args: f(*args[:argnum], x, *args[argnum:])

    def _central_difference(_, *args):
        x = args[argnum]
        args = args[:argnum] + args[argnum + 1 :]

        # Why do we calculate a * MACHINE_EPSILON_POWER?
        # consider if x is massive, like, 2**100. Then even for a simple
        # function like the identity function, (2**100 + h) - 2**100 = 0  due
        # to floating points. (the correct answer should be 1.0)
        delta = np.maximum(x * MACHINE_EPISLON_POWER, 1e-7)

        # another thing to consider is that x is machine representable, but x + h is
        # rarely, and will be rounded to be machine representable. This (x + h) - x != h.
        temp = x + delta
        delta = temp - x
        return unbroadcast_f(
            x,
            lambda g: g
            * (
                -1 * new_f(x + 2 * delta, *args)
                + 8 * new_f(x + delta, *args)
                - 8 * new_f(x - delta, *args)
                + 1 * new_f(x - 2 * delta, *args)
            )
            / (12 * delta),
        )

    return _central_difference


def central_difference_of_log(f, argnum=0):
    """
    5th order approximation of derivative of log(f). We take advantage of the fact:

    d(log(f))/dx = 1/f df/dx

    So we approximate the second term only.
    """
    new_f = lambda x, *args: f(*args[:argnum], x, *args[argnum:])

    def _central_difference(_, *args):
        x = args[argnum]
        args = args[:argnum] + args[argnum + 1 :]

        # Why do we calculate a * MACHINE_EPSILON_POWER?
        # consider if x is massive, like, 2**100. Then even for a simple
        # function like the identity function, ((2**100 + h) - 2**100)/h = 0  due
        # to floating points. (the correct answer should be 1.0)
        delta = np.maximum(x * MACHINE_EPISLON_POWER, 1e-7)

        # another thing to consider is that x is machine representable, but x + h is
        # rarely, and will be rounded to be machine representable. This (x + h) - x != h.
        temp = x + delta
        delta = temp - x
        return unbroadcast_f(
            x,
            lambda g: g
            * (
                -1 * new_f(x + 2 * delta, *args)
                + 8 * new_f(x + 1 * delta, *args)
                - 8 * new_f(x - 1 * delta, *args)
                + 1 * new_f(x - 2 * delta, *args)
            )
            / (12 * delta)
            / new_f(x, *args),
        )

    return _central_difference


defvjp(
    gammainc,
    central_difference_of_(gammainc),
    lambda ans, a, x: unbroadcast_f(
        x, lambda g: g * np.exp(-x + np.log(x) * (a - 1) - gammaln(a))
    ),
)

defvjp(
    gammaincc,
    central_difference_of_(gammaincc),
    lambda ans, a, x: unbroadcast_f(
        x, lambda g: -g * np.exp(-x + np.log(x) * (a - 1) - gammaln(a))
    ),
)


defvjp(
    gammaincinv,
    central_difference_of_(gammaincinv),
    lambda ans, a, y: unbroadcast_f(
        y, lambda g: g * np.exp(gammaincinv(a, y) - np.log(gammaincinv(a, y)) * (a - 1) + gammaln(a))
    ),
)

defvjp(
    gammainccinv,
    central_difference_of_(gammainccinv),
    lambda ans, a, y: unbroadcast_f(
        y, lambda g: -g * np.exp(gammainccinv(a, y) - np.log(gammainccinv(a, y)) * (a - 1) + gammaln(a))
    ),
)

def _gammainccln_vjp_a(ans, a, x):
    # d/da log Q(a, x): analytic derivative of the stable log-space kernel,
    # propagated through the same continued-fraction / series recurrences.
    d_log_q_da = _log_gammaincc_shape_grad(a, x)
    return unbroadcast_f(a, lambda g: g * d_log_q_da)


def _gammainccln_vjp_x(ans, a, x):
    # d/dx log Q(a, x) = -x**(a-1) * exp(-x) / Gamma(a) / Q(a, x)
    #                 = -exp(log pdf(a, x) - log Q(a, x)).
    # Using the stable log Q keeps this equal to -1 for the exponential
    # special case a == 1 even when Q underflows (e.g. x in 100..900).
    log_q = _log_gammaincc(a, x)
    log_hazard = -x + (a - 1.0) * _numpy.log(x) - _scipy_gammaln(a) - log_q
    # Only reachable in corners where the true hazard exceeds float64 range;
    # cap the exponent so backpropagation stays finite instead of producing
    # inf / NaN through an overflow.
    hazard = _numpy.exp(_numpy.minimum(log_hazard, 709.0))
    return unbroadcast_f(x, lambda g: -g * hazard)


defvjp(
    gammainccln,
    _gammainccln_vjp_a,
    _gammainccln_vjp_x,
)

defvjp(
    gammaincln,
    central_difference_of_log(gammainc),
    lambda ans, a, x: unbroadcast_f(
        x,
        lambda g: g * np.exp(-x + np.log(x) * (a - 1) - gammaln(a) - gammaincln(a, x)),
    ),
)


defvjp(
    betainc,
    central_difference_of_(betainc, argnum=0),
    central_difference_of_(betainc, argnum=1),
    lambda ans, a, b, x: unbroadcast_f(
        x, lambda g: g * np.power(x, a - 1) * np.power(1 - x, b - 1) / beta(a, b)
    ),
)

defvjp(
    betaincinv,
    central_difference_of_(betaincinv, argnum=0),
    central_difference_of_(betaincinv, argnum=1),
    lambda ans, a, b, y: unbroadcast_f(
        y, lambda g: g * 1/(np.power(betaincinv(a,b,y), a - 1) * np.power(1 - betaincinv(a,b,y), b - 1) / beta(a, b))
    ),
)


defvjp(
    betaincln,
    central_difference_of_log(betainc, argnum=0),
    central_difference_of_log(betainc, argnum=1),
    lambda ans, a, b, x: unbroadcast_f(
        x,
        lambda g: g
        * np.power(x, a - 1)
        * np.power(1 - x, b - 1)
        / beta(a, b)
        / betainc(a, b, x),
    ),
)
