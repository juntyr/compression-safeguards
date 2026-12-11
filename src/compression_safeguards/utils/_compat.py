"""
Private compatibility functions, mostly wrappers around numpy, that ensure
equivalent behaviour for all supported dtypes and provide good type hints.
"""

__all__ = [
    "_abs",
    "_nextafter",
    "_place",
    "_round_ties_even",
    "_floor_modulo",
    "_ceil_modulo",
    "_trunc_modulo",
    "_round_ties_even_modulo",
    "_euclidean_modulo",
    "_minimum_zero_sign_sensitive",
    "_maximum_zero_sign_sensitive",
    "_where",
    "_and_where",
    "_reshape",
    "_broadcast_to",
    "_stack",
    "_ensure_array",
    "_ones",
    "_zeros",
    "_logical_and",
    "_logical_or",
    "_bitwise_and",
    "_isfinite",
    "_sliding_window_view",
    "_frexp",
    "_right_shift",
    "_is_sign_negative_number",
    "_is_negative_zero",
    "_is_sign_positive_number",
    "_is_positive_zero",
    "_is_of_dtype",
    "_is_of_shape",
    "_floating_pi",
    "_floating_e",
]

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, TypeGuard, TypeVar, overload

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from packaging.version import Version

from ._float128 import (
    _float128_dtype,
    _float128_e,
    _float128_pi,
    _float128_type,
)
from .typing import TB, F, Fi, S, Si, T, Ti, U, Ui

N = TypeVar("N", bound=int, covariant=True)
""" Any [`int`][int] (covariant). """


@overload
def _abs(a: Ti) -> Ti: ...


@overload
def _abs(a: np.ndarray[S, np.dtype[T]]) -> np.ndarray[S, np.dtype[T]]: ...


# wrapper around np.abs that also works for NaN
if (Version(np.__version__) >= Version("2.5.0")) or TYPE_CHECKING:

    def _abs(a):
        return np.abs(a)
else:
    # https://github.com/numpy/numpy/issues/31421
    def _abs(a):
        if isinstance(a, np.floating) or (
            isinstance(a, np.ndarray) and np.issubdtype(a.dtype, np.floating)
        ):
            return np.copysign(a, +1)
        return np.abs(a)


@overload
def _nextafter(a: Fi, b: Fi) -> Fi: ...


@overload
def _nextafter(
    a: np.ndarray[S, np.dtype[Fi]],
    b: Fi,
    /,
    out: None | np.ndarray[S, np.dtype[Fi]] = None,
    *,
    where: bool | np.ndarray[S, np.dtype[np.bool]] = True,
) -> np.ndarray[S, np.dtype[Fi]]: ...


@overload
def _nextafter(
    a: np.ndarray[S, np.dtype[F]],
    b: np.ndarray[S, np.dtype[F]],
    /,
    out: None | np.ndarray[S, np.dtype[F]] = None,
    *,
    where: bool | np.ndarray[S, np.dtype[np.bool]] = True,
) -> np.ndarray[S, np.dtype[F]]: ...


# wrapper around np.nextafter that also works for signed zero float16
if (Version(np.__version__) >= Version("2.5.0")) or TYPE_CHECKING:

    def _nextafter(a, b, /, out=None, *, where=True):
        return np.nextafter(a, b, out=out, where=where)
else:
    # https://github.com/numpy/numpy/issues/31472
    def _nextafter(a, b, /, out=None, *, where=True):
        result = np.nextafter(a, b, out=out, where=where)
        if (type(result) is np.float16) and (a == b):
            result = b
        if isinstance(result, np.ndarray) and result.dtype.type == np.float16:
            np.copyto(result, b, where=(a == b), casting="no")
        return result


# wrapper around np.place that also works for numpy_quaddtype
# FIXME: https://github.com/numpy/numpy-user-dtypes/issues/236
def _place(
    a: np.ndarray[S, np.dtype[TB]],
    mask: np.ndarray[S, np.dtype[np.bool]],
    vals: np.ndarray[tuple[int], np.dtype[TB]],
) -> None:
    if (type(a) is not _float128_type) and (
        not isinstance(a, np.ndarray) or a.dtype != _float128_dtype
    ):
        return np.place(a, mask, vals)

    return np.put(a, np.flatnonzero(mask), vals)


# round to the nearest integer, with ties to the nearest even integer
_round_ties_even = np.rint


# modulo based on floor division, p - q*floor(p/q),
#  which guarantees that the result is in (-q, -0] for q<0 and [+0, +q) for q>0
@overload
def _floor_modulo(
    p: np.ndarray[S, np.dtype[F]], q: np.ndarray[S, np.dtype[F]]
) -> np.ndarray[S, np.dtype[F]]: ...


@overload
def _floor_modulo(p: Fi, q: Fi) -> Fi: ...


def _floor_modulo(p, q):
    if (
        (type(p) is not _float128_type)
        and (not isinstance(p, np.ndarray) or p.dtype != _float128_dtype)
        and (type(q) is not _float128_type)
        and (not isinstance(q, np.ndarray) or q.dtype != _float128_dtype)
    ):
        out = _ensure_array(np.mod(p, q))
        np.copysign(out, q, out=out, where=(np.isnan(out) | (out == 0)))
        return out

    # FIXME: https://github.com/numpy/numpy-quaddtype/issues/94

    out = _ensure_array(np.fmod(p, q))
    # correct the quadrant of the remainder
    np.add(out, q, out=out, where=((p < 0) & (q > 0)))
    np.add(out, q, out=out, where=((p > 0) & (q < 0)))
    # ensure that |out| < |q|
    np.fmod(out, q, out=out)
    # ensure correct handling for finite p and infinite q
    np.copyto(out, p, where=(np.isfinite(p) & np.isinf(q) & (np.sign(p) == np.sign(q))))
    np.copyto(
        out,
        q,
        where=(np.isfinite(p) & np.isinf(q) & (np.sign(p) != np.sign(q)) & (p != 0)),
    )
    # ensure correct sign for NaNs and zeros
    np.copysign(out, q, out=out, where=(np.isnan(out) | (out == 0)))
    return out


# modulo based on ceil division, p - q*ceil(p/q),
#  which guarantees that the result is in [+0, +q) for q<0 and (-q, -0] for q>0
@overload
def _ceil_modulo(
    p: np.ndarray[S, np.dtype[F]], q: np.ndarray[S, np.dtype[F]]
) -> np.ndarray[S, np.dtype[F]]: ...


@overload
def _ceil_modulo(p: Fi, q: Fi) -> Fi: ...


def _ceil_modulo(p, q):
    out = _ensure_array(np.fmod(p, q))
    # correct the quadrant of the remainder
    np.subtract(out, q, out=out, where=((p < 0) & (q < 0)))
    np.subtract(out, q, out=out, where=((p > 0) & (q > 0)))
    # ensure that |out| < |q|
    np.fmod(out, q, out=out)
    # ensure correct handling for finite p and infinite q
    np.copyto(out, p, where=(np.isfinite(p) & np.isinf(q) & (np.sign(p) != np.sign(q))))
    np.copyto(
        out, -q, where=(np.isfinite(p) & np.isinf(q) & (np.sign(p) == np.sign(q)))
    )
    # ensure correct sign for NaNs and zeros
    np.copysign(out, -q, out=out, where=(np.isnan(out) | (out == 0)))
    return out


# modulo based on trunc division, p - q*trunc(p/q),
#  which guarantees that the result is in [-q, -0] for p<0 and [+0, +q] for p>0
@overload
def _trunc_modulo(
    p: np.ndarray[S, np.dtype[F]], q: np.ndarray[S, np.dtype[F]]
) -> np.ndarray[S, np.dtype[F]]: ...


@overload
def _trunc_modulo(p: Fi, q: Fi) -> Fi: ...


def _trunc_modulo(p, q):
    out = _ensure_array(np.fmod(p, q))
    # ensure correct sign for NaNs and zeros
    np.copysign(out, p, out=out, where=(np.isnan(out) | (out == 0)))
    return out


# modulo based on rounded division, p - q*round(p/q),
#  which guarantees that the result is in [-q/2, q/2]
@overload
def _round_ties_even_modulo(
    p: np.ndarray[S, np.dtype[F]], q: np.ndarray[S, np.dtype[F]]
) -> np.ndarray[S, np.dtype[F]]: ...


@overload
def _round_ties_even_modulo(p: Fi, q: Fi) -> Fi: ...


def _round_ties_even_modulo(p, q):
    q2 = np.divide(q, 2)
    out = _ensure_array(np.add(p, q2))
    # FIXME: replace with np.mod(out, q, out=out) after
    # https://github.com/numpy/numpy-quaddtype/issues/94
    out = _floor_modulo(out, q)
    np.subtract(out, q2, out=out)
    # ensure correct handling for finite p and infinite q
    np.copyto(out, p, where=(np.isfinite(p) & np.isinf(q)))
    # ensure correct handling for near-zero p and non-NaN remainder
    np.copyto(out, p, where=((_abs(p) < _abs(q2)) & ~np.isnan(q) & (q != 0)))
    return out


# modulo based on Euclidean division, p - |q|*floor(p/|q|),
#  which guarantees that the result is in [+0, +q)
@overload
def _euclidean_modulo(
    p: np.ndarray[S, np.dtype[F]], q: np.ndarray[S, np.dtype[F]]
) -> np.ndarray[S, np.dtype[F]]: ...


@overload
def _euclidean_modulo(p: Fi, q: Fi) -> Fi: ...


def _euclidean_modulo(p, q):
    return _floor_modulo(p, _abs(q))


# wrapper around np.minimum that also works for +0.0 and -0.0
@overload
def _minimum_zero_sign_sensitive(
    a: Ti,
    b: np.ndarray[S, np.dtype[Ti]],
    out: None | np.ndarray[S, np.dtype[Ti]] = None,
    where: Literal[True] | np.ndarray[S, np.dtype[np.bool]] = True,
) -> np.ndarray[S, np.dtype[Ti]]: ...


@overload
def _minimum_zero_sign_sensitive(
    a: np.ndarray[S, np.dtype[Ti]],
    b: Ti,
    out: None | np.ndarray[S, np.dtype[Ti]] = None,
    where: Literal[True] | np.ndarray[S, np.dtype[np.bool]] = True,
) -> np.ndarray[S, np.dtype[Ti]]: ...


@overload
def _minimum_zero_sign_sensitive(
    a: np.ndarray[S, np.dtype[T]],
    b: np.ndarray[S, np.dtype[T]],
    out: None | np.ndarray[S, np.dtype[T]] = None,
    where: Literal[True] | np.ndarray[S, np.dtype[np.bool]] = True,
) -> np.ndarray[S, np.dtype[T]]: ...


def _minimum_zero_sign_sensitive(a, b, out=None, where=True):
    # forward to np.minimum for integer output
    if out is None:
        if np.issubdtype(_ensure_array(a).dtype, np.integer) and np.issubdtype(
            _ensure_array(b).dtype, np.integer
        ):
            return np.minimum(a, b, out=out, where=where)
    elif np.issubdtype(out.dtype, np.integer):
        return np.minimum(a, b, out=out, where=where)

    # compute the sign of the output
    # warning: this must happen before computing the minimum,
    #          which could override one of the inputs
    minimum_sign = np.minimum(
        np.copysign(1, a), np.copysign(1, b), out=None, where=where
    )

    # compute the minimum and apply the sign
    # ensure that min(-1, +NaN) = +NaN and min(+NaN, -NaN) = -NaN
    one_nan = np.logical_xor(np.isnan(a), np.isnan(b))
    minimum = _ensure_array(np.minimum(a, b, out=out, where=where))
    np.copysign(
        minimum, minimum_sign, out=minimum, where=_and_where(~one_nan, where=where)
    )

    return minimum


# wrapper around np.maximum that also works for +0.0 and -0.0
@overload
def _maximum_zero_sign_sensitive(
    a: Ti,
    b: np.ndarray[S, np.dtype[Ti]],
    out: None | np.ndarray[S, np.dtype[Ti]] = None,
    where: Literal[True] | np.ndarray[S, np.dtype[np.bool]] = True,
) -> np.ndarray[S, np.dtype[Ti]]: ...


@overload
def _maximum_zero_sign_sensitive(
    a: np.ndarray[S, np.dtype[Ti]],
    b: Ti,
    out: None | np.ndarray[S, np.dtype[Ti]] = None,
    where: Literal[True] | np.ndarray[S, np.dtype[np.bool]] = True,
) -> np.ndarray[S, np.dtype[Ti]]: ...


@overload
def _maximum_zero_sign_sensitive(
    a: np.ndarray[S, np.dtype[T]],
    b: np.ndarray[S, np.dtype[T]],
    out: None | np.ndarray[S, np.dtype[T]] = None,
    where: Literal[True] | np.ndarray[S, np.dtype[np.bool]] = True,
) -> np.ndarray[S, np.dtype[T]]: ...


def _maximum_zero_sign_sensitive(a, b, out=None, where=True):
    # forward to np.maximum for integer output
    if out is None:
        if np.issubdtype(_ensure_array(a).dtype, np.integer) and np.issubdtype(
            _ensure_array(b).dtype, np.integer
        ):
            return np.maximum(a, b, out=out, where=where)
    elif np.issubdtype(out.dtype, np.integer):
        return np.maximum(a, b, out=out, where=where)

    # compute the sign of the output
    # warning: this must happen before computing the maximum,
    #          which could override one of the inputs
    maximum_sign = np.maximum(
        np.copysign(1, a), np.copysign(1, b), out=None, where=where
    )

    # compute the maximum and apply the sign
    # ensure that max(+1, -NaN) = -NaN and max(-NaN, +NaN) = +NaN
    one_nan = np.logical_xor(np.isnan(a), np.isnan(b))
    maximum = _ensure_array(np.maximum(a, b, out=out, where=where))
    np.copysign(
        maximum, maximum_sign, out=maximum, where=_and_where(~one_nan, where=where)
    )

    return maximum


# wrapper around np.where but with better type hints
@overload
def _where(
    cond: np.ndarray[S, np.dtype[np.bool]],
    a: np.ndarray[S, np.dtype[TB]],
    b: np.ndarray[S, np.dtype[TB]],
) -> np.ndarray[S, np.dtype[TB]]: ...


@overload
def _where(cond: bool, a: Ti, b: Ti) -> Ti: ...


def _where(cond, a, b):
    return np.where(cond, a, b)


def _and_where(
    x: np.ndarray[S, np.dtype[np.bool]],
    *,
    where: Literal[True] | np.ndarray[S, np.dtype[np.bool]],
) -> np.ndarray[S, np.dtype[np.bool]]:
    if where is True:
        return x

    return _logical_and(x, where)


# wrapper around np.reshape but with better type hints
def _reshape(
    a: np.ndarray[tuple[int, ...], np.dtype[TB]], shape: Si
) -> np.ndarray[Si, np.dtype[TB]]:
    return np.reshape(a, shape)


# wrapper around np.broadcast_to but with better type hints
@overload
def _broadcast_to(
    a: np.ndarray[tuple[int, ...], np.dtype[TB]], shape: Si
) -> np.ndarray[Si, np.dtype[TB]]: ...


@overload
def _broadcast_to(a: Ti, shape: Si) -> np.ndarray[Si, np.dtype[Ti]]: ...


def _broadcast_to(a, shape):
    return np.broadcast_to(a, shape)


# wrapper around np.stack but with better type hints
@overload
def _stack(
    arrays: tuple[np.ndarray[tuple[N], np.dtype[T]]],
) -> np.ndarray[tuple[Literal[2], N], np.dtype[T]]: ...


@overload
def _stack(
    arrays: Sequence[np.ndarray[tuple[N], np.dtype[T]]],
) -> np.ndarray[tuple[int, N], np.dtype[T]]: ...


def _stack(arrays):
    return np.stack(arrays)


# wrapper around np.array(a, copy=(copy=None)) but with better type hints
def _ensure_array(
    a: np.ndarray[S, np.dtype[TB]], copy: None | bool = None
) -> np.ndarray[S, np.dtype[TB]]:
    return np.array(a, copy=copy)


# wrapper around np.ones but with better type hints
def _ones(shape: Si, dtype: np.dtype[TB]) -> np.ndarray[Si, np.dtype[TB]]:
    return np.ones(shape, dtype=dtype)


# wrapper around np.zeros but with better type hints
def _zeros(shape: Si, dtype: np.dtype[TB]) -> np.ndarray[Si, np.dtype[TB]]:
    return np.zeros(shape, dtype=dtype)


# wrapper around np.logical_and with better type hints
def _logical_and(
    a: np.ndarray[S, np.dtype[np.bool]],
    b: Literal[True] | np.ndarray[S, np.dtype[np.bool]],
) -> np.ndarray[S, np.dtype[np.bool]]:
    return np.logical_and(a, b)  # type: ignore


# wrapper around np.logical_or with better type hints
def _logical_or(
    a: np.ndarray[S, np.dtype[np.bool]],
    b: Literal[True] | np.ndarray[S, np.dtype[np.bool]],
) -> np.ndarray[S, np.dtype[np.bool]]:
    return np.logical_or(a, b)  # type: ignore


# wrapper around np.bitwise_and with better type hints
def _bitwise_and(a: np.ndarray[S, np.dtype[Ui]], b: Ui) -> np.ndarray[S, np.dtype[Ui]]:
    return np.bitwise_and(a, b)


# wrapper around np.isfinite with better type hints
def _isfinite(a: np.ndarray[S, np.dtype[F]]) -> np.ndarray[S, np.dtype[np.bool]]:
    return np.isfinite(a)  # type: ignore


# wrapper around np.lib.stride_tricks.sliding_window_view with better type hints
def _sliding_window_view(
    a: np.ndarray[tuple[int, ...], np.dtype[TB]],
    window_shape: int | tuple[int, ...],
    *,
    axis: int | tuple[int, ...],
    writeable: Literal[False],
) -> np.ndarray[tuple[int, ...], np.dtype[TB]]:
    return sliding_window_view(
        a,
        window_shape,
        # the docs say that tuple[int, ...] is allowed here
        axis=axis,  # type: ignore
        writeable=writeable,
    )


# wrapper around np.frexp with better type hints
def _frexp(
    a: np.ndarray[S, np.dtype[F]],
) -> tuple[np.ndarray[S, np.dtype[F]], np.ndarray[S, np.dtype[np.int32]]]:
    return np.frexp(a)  # type: ignore


# wrapper around np.right_shift with better type hints
def _right_shift(a: np.ndarray[S, np.dtype[U]], s: int) -> np.ndarray[S, np.dtype[U]]:
    return np.right_shift(a, s)  # type: ignore


# wrapper around a < 0 that also works for -0.0 (is negative) but excludes NaNs
def _is_sign_negative_number(
    a: np.ndarray[S, np.dtype[F]],
) -> np.ndarray[S, np.dtype[np.bool]]:
    # check not just for a < 0 but also for a == -0.0
    return np.less_equal(a, 0) & (np.copysign(1, a) == -1)


# check for x == -0.0
def _is_negative_zero(
    a: np.ndarray[S, np.dtype[F]],
) -> np.ndarray[S, np.dtype[np.bool]]:
    return (a == 0) & (np.copysign(1, a) == -1)


# wrapper around a > 0 that also works for -0.0 (is not positive) but excludes
#  NaNs
def _is_sign_positive_number(
    a: np.ndarray[S, np.dtype[F]],
) -> np.ndarray[S, np.dtype[np.bool]]:
    # check not just for a > 0 but also for a == +0.0
    return np.greater_equal(a, 0) & (np.copysign(1, a) == +1)


# check for x == +0.0
def _is_positive_zero(
    a: np.ndarray[S, np.dtype[F]],
) -> np.ndarray[S, np.dtype[np.bool]]:
    return (a == 0) & (np.copysign(1, a) == +1)


# type guard for x.dtype == dtype
def _is_of_dtype(
    x: np.ndarray[S, np.dtype[np.number]], dtype: np.dtype[T]
) -> TypeGuard[np.ndarray[S, np.dtype[T]]]:
    return x.dtype == dtype


# type guard for x.shape == shape
def _is_of_shape(
    x: np.ndarray[tuple[int, ...], np.dtype[T]], shape: Si
) -> TypeGuard[np.ndarray[Si, np.dtype[T]]]:
    return x.shape == shape


# wrapper around np.pi, of the dtype, that also works for numpy_quaddtype
def _floating_pi(dtype: np.dtype[F]) -> F:
    if isinstance(_float128_pi, dtype.type):
        return _float128_pi
    return dtype.type(np.pi)


# wrapper around np.e, of the dtype, that also works for numpy_quaddtype
def _floating_e(dtype: np.dtype[F]) -> F:
    if isinstance(_float128_e, dtype.type):
        return _float128_e
    return dtype.type(np.e)
