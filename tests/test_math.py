import dask.array as da
import numpy as np
import pytest

from openeo_processes_dask.process_implementations.exceptions import MinMaxSwapped
from openeo_processes_dask.process_implementations.math import *


def test_quantiles():
    quantiles_1 = quantiles(
        data=np.array([2, 4, 4, 4, 5, 5, 7, 9]),
        probabilities=[0.005, 0.01, 0.02, 0.05, 0.1, 0.5],
    )
    quantiles_1 = [_round(quantile, p=2) for quantile in quantiles_1]
    assert quantiles_1 == [2.07, 2.14, 2.28, 2.7, 3.4, 4.5]
    quantiles_2 = quantiles(data=np.array([2, 4, 4, 4, 5, 5, 7, 9]), probabilities=4)
    quantiles_2 = [_round(quantile, p=2) for quantile in quantiles_2]
    assert quantiles_2 == [4, 4.5, 5.5]
    quantiles_3 = quantiles(data=np.array([-1, -0.5, np.nan, 1]), probabilities=[2])
    quantiles_3 = [_round(quantile, p=2) for quantile in quantiles_3]
    assert quantiles_3 == [-0.5]
    quantiles_4 = quantiles(
        data=np.array([-1, -0.5, np.nan, 1]), q=4, ignore_nodata=False
    )
    assert (
        np.all([np.isnan(quantile) for quantile in quantiles_4])
        and len(quantiles_4) == 3
    )
    quantiles_5 = quantiles(data=np.array([]), probabilities=[0.1, 0.5])
    assert (
        np.all([np.isnan(quantile) for quantile in quantiles_5])
        and len(quantiles_5) == 2
    )


def test_sum():
    assert _sum([5, 1]) == 6
    assert _sum([-2, 4, 2.5]) == 4.5
    assert np.isnan(_sum([1, np.nan], ignore_nodata=False))


@pytest.mark.parametrize("reducer,identity", [(_sum, 0), (product, 1)])
@pytest.mark.parametrize(
    "array,expected,axis",
    [
        # Only no-data values: ignoring them leaves an empty array -> null (#437)
        (np.array([np.nan]), np.nan, None),
        (np.array([np.nan, np.nan, np.nan]), np.nan, None),
        # Cells that are all no-data along the reduced axis become NaN,
        # all other cells are reduced as usual.
        (
            np.array([[np.nan, 2.0, np.nan], [np.nan, 3.0, 4.0]]),
            {_sum: np.array([np.nan, 5.0, 4.0]), product: np.array([np.nan, 6.0, 4.0])},
            0,
        ),
        (
            np.array([[np.nan, np.nan], [1.0, np.nan]]),
            {_sum: np.array([np.nan, 1.0]), product: np.array([np.nan, 1.0])},
            1,
        ),
    ],
)
def test_sum_product_all_nodata(reducer, identity, array, expected, axis):
    if isinstance(expected, dict):
        expected = expected[reducer]

    result_np = reducer(array, ignore_nodata=True, axis=axis)
    np.testing.assert_array_equal(result_np, expected)

    result_dask = reducer(da.from_array(array, chunks=1), ignore_nodata=True, axis=axis)
    assert isinstance(result_dask, da.Array)
    np.testing.assert_array_equal(result_dask.compute(), expected)


@pytest.mark.parametrize("reducer", [_sum, product])
def test_sum_product_nodata_keepdims_and_dtype(reducer):
    array = np.array([[np.nan, 2.0], [np.nan, 3.0]], dtype=np.float32)
    result = reducer(array, axis=0, keepdims=True)
    assert result.shape == (1, 2)
    assert result.dtype == np.float32
    assert np.isnan(result[0, 0]) and not np.isnan(result[0, 1])

    # Integer input cannot contain no-data and must not be upcast to float.
    int_result = reducer(np.array([[1, 2], [3, 4]], dtype=np.int16), axis=0)
    assert int_result.dtype.kind == "i"

    # Scalar reduction still returns a scalar, also for plain lists.
    assert np.isscalar(reducer([np.nan, 2.0]))
    assert np.isnan(reducer([np.nan, np.nan]))
    # Infinity is a valid value, not no-data.
    assert reducer([np.inf, np.nan]) == np.inf


@pytest.mark.parametrize("reducer,np_op", [(_sum, np.nansum), (product, np.nanprod)])
@pytest.mark.parametrize(
    "array",
    [
        np.array([[1, 2], [3, 4]], dtype=np.int32),
        np.array([[True, True], [False, True]]),
        np.array([[1.0, np.nan], [np.nan, np.nan]], dtype=object),
    ],
)
@pytest.mark.parametrize("axis", [None, 0])
@pytest.mark.parametrize("use_dask", [False, True])
def test_sum_product_non_float_unchanged(reducer, np_op, array, axis, use_dask):
    """Non-float input is reduced exactly as before #437 (np.nansum/np.nanprod)."""
    expected = np_op(array, axis=axis)
    data = da.from_array(array, chunks=1) if use_dask else array
    result = reducer(data, axis=axis)
    if use_dask:
        result = result.compute()
    np.testing.assert_array_equal(result, expected)
    assert np.asarray(result).dtype == np.asarray(expected).dtype


@pytest.mark.parametrize("reducer,np_op", [(_sum, np.nansum), (product, np.nanprod)])
@pytest.mark.parametrize("chunks", [(1, 1, 1), (2, 4, 3), (7, 9, 5)])
@pytest.mark.parametrize("axis", [0, 1, 2, (0, 1), None])
@pytest.mark.parametrize("keepdims", [False, True])
def test_sum_product_nodata_dask_chunks(reducer, np_op, chunks, axis, keepdims):
    """Dask results match numpy, also when the reduced axis spans many chunks."""
    rng = np.random.default_rng(42)
    array = rng.random((7, 9, 5)).astype(np.float32)
    array[rng.random(array.shape) < 0.5] = np.nan
    array[:, 0, 0] = np.nan
    array[0, :, :] = np.nan

    expected = np.where(
        np.isnan(array).all(axis=axis, keepdims=keepdims),
        np.nan,
        np_op(array, axis=axis, keepdims=keepdims),
    )
    result = reducer(
        da.from_array(array, chunks=chunks), axis=axis, keepdims=keepdims
    ).compute()
    assert result.dtype == np.float32
    assert np.shape(result) == np.shape(expected)
    np.testing.assert_allclose(result, expected, rtol=1e-5)


def test_e():
    assert e() == pytest.approx(2.71828182846)


def test_pi():
    assert pi() == pytest.approx(3.14159265359)


@pytest.mark.parametrize(
    "array,expected,ignore_nodata,axis",
    [
        (np.array([5, 0]), 0, True, None),
        (np.array([-2, 4, 2.5]), -20, True, None),
        (np.array([1, np.nan]), "nan", False, None),
        (np.array([-1]), -1, True, None),
        (np.array([np.nan]), "nan", False, None),
        (np.array([]), "nan", True, None),
        (np.array([[0, 2, 4], [5, 4, 3]]), np.array([0, 8, 12]), True, 0),
        (np.array([[0, 2, 4], [5, 4, 3]]), np.array([0, 60]), True, 1),
    ],
)
def test_product(array, expected, ignore_nodata, axis):
    array = np.array(array)
    result_np = product(array, ignore_nodata=ignore_nodata, axis=axis)
    if isinstance(expected, str) and "nan" == expected:
        assert np.isnan(result_np)
    else:
        assert np.array_equal(result_np, expected, equal_nan=True)

    result_dask = product(
        da.from_array(array), ignore_nodata=ignore_nodata, axis=axis
    ).compute()

    assert np.array_equal(result_dask, result_np, equal_nan=True)


@pytest.mark.parametrize(
    "x,y,expected",
    [(5, 3, 0.25), (1, 1, 0), (np.array([1, 1]), np.array([0, 1]), np.array([1, 0]))],
)
def test_normalized_difference(x, y, expected):
    result_np = normalized_difference(x, y)
    assert np.array_equal(result_np, expected, equal_nan=True)

    result_dask = normalized_difference(da.from_array(x), da.from_array(y))
    assert np.array_equal(result_np, result_dask.compute(), equal_nan=True)


def test_linear_scale_range():
    array = np.array([5, 0])

    dask_array = da.from_array(array)
    result_dask = linear_scale_range(dask_array, inputMin=0, inputMax=5)
    assert np.array_equal(np.array([1, 0]), result_dask.compute(), equal_nan=True)
    result_dask = linear_scale_range(dask_array, inputMin=5, inputMax=0)
    assert np.array_equal(np.array([0, 1]), result_dask.compute(), equal_nan=True)


def test_clip():
    array = np.array([5, 0])
    result_np = clip(array, min=0, max=2)

    dask_array = da.from_array(array)
    result_dask = clip(dask_array, min=0, max=2)
    assert np.array_equal(result_np, result_dask.compute(), equal_nan=True)
    assert np.array_equal(result_np, np.array([2, 0]))
    with pytest.raises(MinMaxSwapped):
        clip(dask_array, 10, 0)


def test_extrema():
    array_list = [0, 5, 10]
    result_np = np.array([0, 10])

    result = extrema(array_list)
    assert np.array_equal(result_np, result.compute())
    dask_array = da.from_array(np.array(array_list))
    result = extrema(dask_array, ignore_nodata=True, axis=0, keepdims=False)
    assert np.array_equal(result_np, result.compute())


def test_cumproduct():
    array_list = [1, 2, 3, np.nan, 3, 1]
    result_np = [1, 2, 6, np.nan, 18, 18]

    result = cumproduct(array_list)
    assert np.array_equal(result_np, result, equal_nan=True)

    array_list = [1, 2, 3, np.nan, 3, 1]
    result_np = [1, 2, 6, np.nan, np.nan, np.nan]

    result = cumproduct(array_list, ignore_nodata=False)
    assert np.array_equal(result_np, result, equal_nan=True)


def test_cumsum():
    array_list = [1, 3, np.nan, 3, 1]
    result_np = [1, 4, np.nan, 7, 8]

    result = cumsum(array_list)
    assert np.array_equal(result_np, result, equal_nan=True)

    array_list = [1, 3, np.nan, 3, 1]
    result_np = [1, 4, np.nan, np.nan, np.nan]

    result = cumsum(array_list, ignore_nodata=False)
    assert np.array_equal(result_np, result, equal_nan=True)


def test_cummin():
    array_list = [5, 3, np.nan, 1, 5]
    result_np = [5, 3, np.nan, 1, 1]

    result = cummin(array_list)
    assert np.array_equal(result_np, result, equal_nan=True)

    array_list = [1, 3, np.nan, 3, 1]
    result_np = [1, 1, np.nan, np.nan, np.nan]

    result = cummin(array_list, ignore_nodata=False)
    assert np.array_equal(result_np, result, equal_nan=True)


def test_cummax():
    array_list = [1, 3, np.nan, 5, 1]
    result_np = [1, 3, np.nan, 5, 5]

    result = cummax(array_list)
    assert np.array_equal(result_np, result, equal_nan=True)

    array_list = [1, 3, np.nan, 3, 1]
    result_np = [1, 3, np.nan, np.nan, np.nan]

    result = cummax(array_list, ignore_nodata=False)
    assert np.array_equal(result_np, result, equal_nan=True)
