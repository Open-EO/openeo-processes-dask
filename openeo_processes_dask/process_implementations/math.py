import logging
from functools import partial

import dask
import dask.array as da
import numpy as np
from dask.delayed import delayed

from openeo_processes_dask.process_implementations.cubes.utils import (
    _has_dask,
    _is_dask_array,
)
from openeo_processes_dask.process_implementations.exceptions import (
    MinMaxSwapped,
    OpenEOException,
    QuantilesParameterConflict,
    QuantilesParameterMissing,
)

__all__ = [
    "e",
    "pi",
    "nan",
    "constant",
    "divide",
    "subtract",
    "multiply",
    "add",
    "_sum",
    "_min",
    "cumsum",
    "cumproduct",
    "cummin",
    "cummax",
    "_max",
    "median",
    "mean",
    "sd",
    "variance",
    "floor",
    "ceil",
    "_int",
    "_round",
    "exp",
    "log",
    "ln",
    "cos",
    "arccos",
    "cosh",
    "arcosh",
    "sin",
    "arcsin",
    "sinh",
    "arsinh",
    "tan",
    "arctan",
    "tanh",
    "artanh",
    "arctan2",
    "linear_scale_range",
    "mod",
    "absolute",
    "sgn",
    "sqrt",
    "power",
    "extrema",
    "clip",
    "quantiles",
    "product",
    "normalized_difference",
]

logger = logging.getLogger(__name__)


def e():
    return np.e


def pi():
    return np.pi


def nan(data=None):
    if data is None or isinstance(data, np.ndarray):
        return np.nan
    elif data is not None and _has_dask() and _is_dask_array(data):
        return delayed(np.nan)
    else:
        raise OpenEOException(
            f"Don't know which nan-value to use for provided datatype: {type(data)}."
        )


def constant(x):
    return x


def divide(x, y):
    result = x / y
    return result


def subtract(x, y):
    result = x - y
    return result


def multiply(x, y):
    result = x * y
    return result


def add(x, y):
    result = x + y
    return result


def _min(data, ignore_nodata=True, axis=None, keepdims=False):
    if ignore_nodata:
        return np.nanmin(data, axis=axis, keepdims=keepdims)
    else:
        return np.min(data, axis=axis, keepdims=keepdims)


def cumsum(data, ignore_nodata=True, axis=None):
    nan_mask = np.isnan(data)

    if ignore_nodata:
        result = np.nancumsum(data, axis=axis)
    else:
        result = np.cumsum(data, axis=axis)

    result[nan_mask] = np.nan
    return result


def cumproduct(data, ignore_nodata=True, axis=None):
    nan_mask = np.isnan(data)

    if ignore_nodata:
        result = np.nancumprod(data, axis=axis)
    else:
        result = np.cumprod(data, axis=axis)

    result[nan_mask] = np.nan
    return result


def cummin(data, ignore_nodata=True, axis=None):
    data = np.array(data)
    nan_mask = np.isnan(data)

    if ignore_nodata:
        data_filled = np.where(nan_mask, np.inf, data)
        result = np.minimum.accumulate(data_filled, axis=axis)
    else:
        result = np.minimum.accumulate(data, axis=axis)

    result[nan_mask] = np.nan
    return result


def cummax(data, ignore_nodata=True, axis=None):
    data = np.array(data)
    nan_mask = np.isnan(data)

    if ignore_nodata:
        data_filled = np.where(nan_mask, -np.inf, data)
        result = np.maximum.accumulate(data_filled, axis=axis)
    else:
        result = np.maximum.accumulate(data, axis=axis)

    result[nan_mask] = np.nan
    return result


def _max(data, ignore_nodata=True, axis=None, keepdims=False):
    if ignore_nodata:
        return np.nanmax(data, axis=axis, keepdims=keepdims)
    else:
        return np.max(data, axis=axis, keepdims=keepdims)


def median(data, ignore_nodata=True, axis=None, keepdims=False):
    if ignore_nodata:
        return np.nanmedian(data, axis=axis, keepdims=keepdims)
    else:
        return np.median(data, axis=axis, keepdims=keepdims)


def mean(data, ignore_nodata=True, axis=None, keepdims=False):
    if ignore_nodata:
        return np.nanmean(data, axis=axis, keepdims=keepdims)
    else:
        return np.mean(data, axis=axis, keepdims=keepdims)


def sd(data, ignore_nodata=True, axis=None, keepdims=False):
    if ignore_nodata:
        return np.nanstd(data, axis=axis, ddof=1, keepdims=keepdims)
    else:
        return np.std(data, axis=axis, ddof=1, keepdims=keepdims)


def variance(data, ignore_nodata=True, axis=None, keepdims=False):
    if ignore_nodata:
        return np.nanvar(data, axis=axis, ddof=1, keepdims=keepdims)
    else:
        return np.var(data, axis=axis, ddof=1, keepdims=keepdims)


def floor(x):
    return np.floor(x)


def ceil(x):
    return np.ceil(x)


def _int(x):
    return np.trunc(x)


def _round(x, p=0):
    return np.around(x, decimals=p)


def exp(p):
    return np.exp(p)


def log(x, base):
    return np.log(x) / np.log(base)


def ln(x):
    return np.log(x)


def cos(x):
    return np.cos(x)


def arccos(x):
    return np.arccos(x)


def cosh(x):
    return np.cosh(x)


def arcosh(x):
    return np.arccosh(x)


def sin(x):
    return np.sin(x)


def arcsin(x):
    return np.arcsin(x)


def sinh(x):
    return np.sinh(x)


def arsinh(x):
    return np.arcsinh(x)


def tan(x):
    return np.tan(x)


def arctan(x):
    return np.arctan(x)


def tanh(x):
    return np.tanh(x)


def artanh(x):
    return np.arctanh(x)


def arctan2(y, x):
    return np.arctan2(y, x)


def linear_scale_range(x, inputMin, inputMax, outputMin=0.0, outputMax=1.0):
    if inputMax < inputMin:
        x = clip(x, inputMax, inputMin)
    else:
        x = clip(x, inputMin, inputMax)
    lsr = ((x - inputMin) / (inputMax - inputMin)) * (outputMax - outputMin) + outputMin
    return lsr


def mod(x, y):
    return np.mod(x, y)


def absolute(x):
    return np.abs(x)


def sgn(x):
    return np.sign(x)


def sqrt(x):
    return np.sqrt(x)


def power(base, p):
    e = base**p
    return e


def extrema(data, ignore_nodata=True, axis=None, keepdims=False):
    if isinstance(data, list):
        data = np.array(data)
    # TODO: Could be sped up by only iterating over array once
    minimum = _min(data, ignore_nodata=ignore_nodata, axis=axis, keepdims=keepdims)
    maximum = _max(data, ignore_nodata=ignore_nodata, axis=axis, keepdims=keepdims)
    array = delayed(np.array)([minimum, maximum])
    return da.from_delayed(array, (2,), dtype=data.dtype)


def clip(x, min, max):
    if min > max:
        raise MinMaxSwapped(
            "The minimum value should be lower than or equal to the maximum value."
        )
    # Cannot use positional arguments to pass min and max into np.clip, this will not work with dask.
    return np.clip(x, min, max)


def quantiles(
    data, probabilities=None, q=None, ignore_nodata=True, axis=None, keepdims=False
):
    if probabilities is not None and q is not None:
        raise QuantilesParameterConflict(
            "The process `quantiles` requires either the `probabilities` or `q` parameter to be set."
        )

    if probabilities is None and q is None:
        raise QuantilesParameterMissing(
            "The process `quantiles` only allows that either the `probabilities` or the `q` parameter is set."
        )

    if isinstance(probabilities, int):
        probabilities = np.arange(1.0 / probabilities, 1, 1.0 / probabilities)

    elif (
        isinstance(probabilities, list)
        and len(probabilities) == 1
        and isinstance(probabilities[0], int)
    ):
        probabilities = np.arange(1.0 / probabilities[0], 1, 1.0 / probabilities[0])

    elif isinstance(probabilities, list):
        probabilities = np.array(probabilities)

    if q is not None:
        logger.warning(
            "The 'q' parameter has been **deprecated**. Please use the parameter `probabilities` instead."
        )
        probabilities = np.arange(1.0 / q, 1, 1.0 / q)

    if data.size == 0:
        return np.array([np.nan] * len(probabilities))

    if ignore_nodata:
        result = np.nanquantile(
            data, q=probabilities, method="linear", axis=axis, keepdims=keepdims
        )
    else:
        result = np.quantile(
            data, q=probabilities, method="linear", axis=axis, keepdims=keepdims
        )
    if axis:
        result = np.moveaxis(result, 0, axis)

    return result


def _nan_reduce_block(data, op, identity, axis=None, keepdims=False, **kwargs):
    """NaN-ignoring reduction of an in-memory block; all-NaN slices give NaN.

    The NaN mask is computed once and reused for both the fill and the
    "all no-data" check. Because all-NaN slices come out as NaN, the function can be applied again
    to partial results, which is what the dask tree reduction below relies on.
    """
    mask = np.isnan(data)
    result = op(np.where(mask, identity, data), axis=axis, keepdims=keepdims)
    return np.where(mask.all(axis=axis, keepdims=keepdims), np.nan, result)


def _nan_reduce(data, op, nan_op, identity, axis=None, keepdims=False):
    """Reduce with `op`, ignoring NaN, but return NaN where all inputs are NaN.

    `np.nansum`/`np.nanprod` return the identity (0/1) when every value along
    the reduced axis is no-data. Following the openEO spec, ignoring all
    no-data values leaves an empty array, whose sum/product is `null` (#437).
    """
    if isinstance(data, (list, tuple)):
        data = np.asarray(data)
    # Only float arrays are changed by this fix. Any other input (integer,
    # boolean, object) is reduced exactly as before, with `nan_op`
    # (`np.nansum`/`np.nanprod`).
    if not np.issubdtype(data.dtype, np.inexact):
        return nan_op(data, axis=axis, keepdims=keepdims)

    func = partial(_nan_reduce_block, op=op, identity=identity)
    if _is_dask_array(data):
        # A single dask reduction (same graph shape as `da.nansum`), instead of
        # chaining isnan/where/all, keeps the task count low on small chunks.
        return da.reduction(
            data,
            chunk=func,
            combine=func,
            aggregate=func,
            axis=axis,
            keepdims=keepdims,
            dtype=data.dtype,
        )

    result = func(data, axis=axis, keepdims=keepdims)
    if isinstance(result, np.ndarray) and result.ndim == 0:
        result = result[()]
    return result


def _sum(data, ignore_nodata=True, axis=None, keepdims=False):
    if len(data) == 0:
        return nan(data=data)

    if ignore_nodata:
        result = _nan_reduce(data, np.sum, np.nansum, 0, axis=axis, keepdims=keepdims)
    else:
        result = np.sum(data, axis=axis, keepdims=keepdims)
    return result


def product(data, ignore_nodata=True, axis=None, keepdims=False):
    if len(data) == 0:
        return nan(data=data)

    if ignore_nodata:
        result = _nan_reduce(data, np.prod, np.nanprod, 1, axis=axis, keepdims=keepdims)
    else:
        result = np.prod(data, axis=axis, keepdims=keepdims)
    return result


def normalized_difference(x, y):
    nd = (x - y) / (x + y)
    return nd
