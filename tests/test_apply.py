from functools import partial

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from openeo_pg_parser_networkx.pg_schema import ParameterReference

from openeo_processes_dask.process_implementations.cubes.apply import (
    apply,
    apply_dimension,
    apply_kernel,
    apply_polygon,
)
from openeo_processes_dask.process_implementations.cubes.mask_polygon import (
    mask_polygon,
)
from tests.general_checks import general_output_checks
from tests.mockdata import create_fake_rastercube


@pytest.mark.parametrize("size", [(6, 5, 4, 4)])
@pytest.mark.parametrize("dtype", [np.float32])
def test_apply(temporal_interval, bounding_box, random_raster_data, process_registry):
    input_cube = create_fake_rastercube(
        data=random_raster_data,
        spatial_extent=bounding_box,
        temporal_extent=temporal_interval,
        bands=["B02", "B03", "B04", "B08"],
        backend="dask",
    )

    _process = partial(
        process_registry["add"].implementation,
        y=1,
        x=ParameterReference(from_parameter="x"),
    )

    output_cube = apply(data=input_cube, process=_process)

    general_output_checks(
        input_cube=input_cube,
        output_cube=output_cube,
        verify_attrs=True,
        verify_crs=True,
        expected_results=(input_cube + 1),
    )

    xr.testing.assert_equal(output_cube, input_cube + 1)


@pytest.mark.parametrize("size", [(6, 5, 4, 4)])
@pytest.mark.parametrize("dtype", [np.float32])
def test_apply_dimension_add(
    temporal_interval, bounding_box, random_raster_data, process_registry
):
    input_cube = create_fake_rastercube(
        data=random_raster_data,
        spatial_extent=bounding_box,
        temporal_extent=temporal_interval,
        bands=["B02", "B03", "B04", "B08"],
        backend="dask",
    )

    _process = partial(
        process_registry["add"].implementation,
        y=1,
        x=ParameterReference(from_parameter="data"),
    )

    # Target dimension is null and therefore defaults to the source dimension
    output_cube_same_pixels = apply_dimension(
        data=input_cube, process=_process, dimension="x"
    )

    general_output_checks(
        input_cube=input_cube,
        output_cube=output_cube_same_pixels,
        verify_attrs=True,
        verify_crs=True,
        expected_results=(input_cube + 1),
    )


@pytest.mark.parametrize("size", [(6, 5, 4, 4)])
@pytest.mark.parametrize("dtype", [np.float32])
def test_apply_dimension_ordering_processes(
    temporal_interval, bounding_box, random_raster_data, process_registry
):
    input_cube = create_fake_rastercube(
        data=random_raster_data,
        spatial_extent=bounding_box,
        temporal_extent=temporal_interval,
        bands=["B02", "B03", "B04", "B08"],
        backend="dask",
    )

    _process_order = partial(
        process_registry["order"].implementation,
        data=ParameterReference(from_parameter="data"),
        nodata=True,
    )

    output_cube_order = apply_dimension(
        data=input_cube,
        process=_process_order,
        dimension="x",
        target_dimension="target",
    )

    expected_output_order = np.argsort(input_cube.data, kind="mergesort", axis=0)

    np.testing.assert_array_equal(output_cube_order.data, expected_output_order)
    # This is to remind us that currently dask arrays don't support sorting and notify us should that change in a future version.
    assert isinstance(output_cube_order.data, np.ndarray)

    _process_rearrange = partial(
        process_registry["rearrange"].implementation,
        data=ParameterReference(from_parameter="data"),
        order=da.from_array(np.array([0, 1, 2, 3])),
    )

    output_cube_rearrange = apply_dimension(
        data=input_cube, process=_process_rearrange, dimension="x", target_dimension="x"
    )

    np.testing.assert_array_equal(output_cube_rearrange.dims, input_cube.dims)
    # This is to remind us that currently dask arrays don't support sorting and notify us should that change in a future version.
    assert isinstance(output_cube_rearrange.data, da.Array)

    _process_sort = partial(
        process_registry["sort"].implementation,
        data=ParameterReference(from_parameter="data"),
        nodata=True,
    )

    output_cube_sort = apply_dimension(
        data=input_cube, process=_process_sort, dimension="x", target_dimension="target"
    )

    expected_output_sort = np.sort(input_cube.data, axis=0)

    np.testing.assert_array_equal(output_cube_sort.data, expected_output_sort)
    # This is to remind us that currently dask arrays don't support sorting and notify us should that change in a future version.
    assert isinstance(output_cube_sort.data, np.ndarray)

    rearrange_by_expected_order = np.take_along_axis(
        input_cube.data, indices=expected_output_order, axis=0
    )

    np.testing.assert_array_equal(
        output_cube_sort.data, rearrange_by_expected_order.data
    )


@pytest.mark.parametrize("size", [(6, 5, 30, 4)])
@pytest.mark.parametrize("dtype", [np.float32])
def test_apply_dimension_quantile_processes(
    temporal_interval, bounding_box, random_raster_data, process_registry
):
    input_cube = create_fake_rastercube(
        data=random_raster_data,
        spatial_extent=bounding_box,
        temporal_extent=temporal_interval,
        bands=["B02", "B03", "B04", "B08"],
        backend="dask",
    )
    probability = 4

    _process_quantile = partial(
        process_registry["quantiles"].implementation,
        data=ParameterReference(from_parameter="data"),
        probabilities=probability,
    )

    output_cube_quantile = apply_dimension(
        data=input_cube,
        process=_process_quantile,
        dimension="t",
    )
    assert output_cube_quantile.shape == (6, 5, probability - 1, 4)


@pytest.mark.parametrize("size", [(6, 5, 10, 4)])
@pytest.mark.parametrize("dtype", [np.float32])
def test_apply_dimension_interpolate_processes(
    temporal_interval, bounding_box, random_raster_data, process_registry
):
    input_cube = create_fake_rastercube(
        data=random_raster_data,
        spatial_extent=bounding_box,
        temporal_extent=temporal_interval,
        bands=["B02", "B03", "B04", "B08"],
        backend="dask",
    )
    input_cube[3, 2, 5, 0] = np.nan

    _process_interpolate = partial(
        process_registry["array_interpolate_linear"].implementation,
        data=ParameterReference(from_parameter="data"),
    )

    output_cube = apply_dimension(
        data=input_cube,
        process=_process_interpolate,
        dimension="t",
    )
    assert not np.isfinite(input_cube[3, 2, 5, 0])
    assert np.isfinite(output_cube[3, 2, 5, 0])


@pytest.mark.parametrize("size", [(6, 5, 10, 4)])
@pytest.mark.parametrize("dtype", [np.float32])
def test_apply_dimension_modify_processes(
    temporal_interval, bounding_box, random_raster_data, process_registry
):
    input_cube = create_fake_rastercube(
        data=random_raster_data,
        spatial_extent=bounding_box,
        temporal_extent=temporal_interval,
        bands=["B02", "B03", "B04", "B08"],
        backend="dask",
    )

    _process_modify = partial(
        process_registry["array_modify"].implementation,
        data=ParameterReference(from_parameter="data"),
        values=[2, 3],
        index=3,
    )

    output_cube = apply_dimension(
        data=input_cube,
        process=_process_modify,
        dimension="bands",
    )
    assert output_cube.shape == (6, 5, 10, 5)


@pytest.mark.parametrize("size", [(6, 5, 10, 4)])
@pytest.mark.parametrize("dtype", [np.float32])
def test_apply_dimension_filter_processes(
    temporal_interval, bounding_box, random_raster_data, process_registry
):
    input_cube = create_fake_rastercube(
        data=random_raster_data,
        spatial_extent=bounding_box,
        temporal_extent=temporal_interval,
        bands=["B02", "B03", "B04", "B08"],
        backend="dask",
    )

    _condition = partial(
        process_registry["gt"].implementation,
        x=ParameterReference(from_parameter="x"),
        y=10,
    )

    _process_filter = partial(
        process_registry["array_filter"].implementation,
        data=ParameterReference(from_parameter="data"),
        condition=_condition,
    )

    output_cube = apply_dimension(
        data=input_cube,
        process=_process_filter,
        dimension="bands",
    )
    print(output_cube)
    assert output_cube.shape <= input_cube.shape


@pytest.mark.parametrize("size", [(6, 5, 4, 3)])
@pytest.mark.parametrize("dtype", [np.float32])
@pytest.mark.parametrize("selection", [{"index": 1}, {"label": "B03"}])
def test_apply_dimension_array_element(
    temporal_interval, bounding_box, random_raster_data, process_registry, selection
):
    input_cube = create_fake_rastercube(
        data=random_raster_data,
        spatial_extent=bounding_box,
        temporal_extent=temporal_interval,
        bands=["B02", "B03", "B04"],
        backend="dask",
    )

    def _process(data, **kwargs):
        element = process_registry["array_element"].implementation(
            data, data=ParameterReference(from_parameter="data"), **selection, **kwargs
        )
        return process_registry["array_append"].implementation(
            data,
            data=ParameterReference(from_parameter="data"),
            value=element,
            **kwargs,
        )

    output_cube = apply_dimension(data=input_cube, process=_process, dimension="bands")

    assert output_cube.shape == (6, 5, 4, 4)
    np.testing.assert_array_equal(output_cube[..., :3], input_cube)
    np.testing.assert_array_equal(output_cube[..., 3], input_cube.sel(bands="B03"))


@pytest.mark.parametrize(
    "labels, expected",
    [
        (np.array(["2024-01-01", "2024-01-02", "2024-01-05"], "datetime64[ns]"), 1),
        (np.array([5.0, 4.0, 1.0]), 1),
        (np.array(["B02", "B03", "B04"]), 2),
        (np.array(["B02", "B03", "B04"], dtype=object), 2),
        (np.array([1, 3, 2]), 2),
    ],
)
def test_apply_dimension_interpolate_uses_labels(labels, expected, process_registry):
    input_cube = xr.DataArray(
        np.array([[0, np.nan, 4], [0, np.nan, 4]]),
        dims=("x", "dim"),
        coords={"dim": labels},
    )
    _process = partial(
        process_registry["array_interpolate_linear"].implementation,
        data=ParameterReference(from_parameter="data"),
    )

    output_cube = apply_dimension(data=input_cube, process=_process, dimension="dim")

    np.testing.assert_allclose(output_cube, [[0, expected, 4]] * 2)


def test_apply_dimension_labels_1d(process_registry):
    input_cube = xr.DataArray(
        np.array([1, 2, 3]), dims=("bands",), coords={"bands": ["B02", "B03", "B04"]}
    )
    data = ParameterReference(from_parameter="data")

    labels = apply_dimension(
        data=input_cube,
        process=partial(process_registry["array_labels"].implementation, data=data),
        dimension="bands",
    )
    np.testing.assert_array_equal(labels, ["B02", "B03", "B04"])

    appended = apply_dimension(
        data=input_cube,
        process=partial(
            process_registry["array_append"].implementation,
            data=data,
            value=4,
            label="B08",
        ),
        dimension="bands",
    )
    np.testing.assert_array_equal(appended, [1, 2, 3, 4])


def test_apply_dimension_append_1d_temporal(process_registry):
    input_cube = xr.DataArray(
        np.array([1, 2]),
        dims=("t",),
        coords={"t": np.array(["2024-01-01", "2024-01-02"], "datetime64[ns]")},
    )

    output_cube = apply_dimension(
        data=input_cube,
        process=partial(
            process_registry["array_append"].implementation,
            data=ParameterReference(from_parameter="data"),
            value=3,
        ),
        dimension="t",
    )
    np.testing.assert_array_equal(output_cube, [1, 2, 3])


@pytest.mark.parametrize("size", [(6, 5, 4, 4)])
@pytest.mark.parametrize("dtype", [np.float32])
def test_apply_kernel(temporal_interval, bounding_box, random_raster_data):
    input_cube = create_fake_rastercube(
        data=random_raster_data,
        spatial_extent=bounding_box,
        temporal_extent=temporal_interval,
        bands=["B02", "B03", "B04", "B08"],
        backend="dask",
    )

    # Following kernel should leave cube unchanged
    kernel = np.asarray([[0, 0, 0], [0, 1, 0], [0, 0, 0]])

    output_cube = apply_kernel(data=input_cube, kernel=kernel)

    general_output_checks(
        input_cube=input_cube,
        output_cube=output_cube,
        verify_attrs=True,
        verify_crs=True,
        expected_results=input_cube,
    )

    xr.testing.assert_equal(output_cube, input_cube)


@pytest.mark.parametrize("size", [(6, 5, 30, 4)])
@pytest.mark.parametrize("dtype", [np.float32])
def test_apply_dimension_cumsum_process(
    temporal_interval, bounding_box, random_raster_data, process_registry
):
    input_cube = create_fake_rastercube(
        data=random_raster_data,
        spatial_extent=bounding_box,
        temporal_extent=temporal_interval,
        bands=["B02", "B03", "B04", "B08"],
        backend="dask",
    )

    _process_cumsum = partial(
        process_registry["cumsum"].implementation,
        data=ParameterReference(from_parameter="data"),
    )

    output_cube_cumsum = apply_dimension(
        data=input_cube,
        process=_process_cumsum,
        dimension="t",
    ).compute()

    original_abs_sum = np.sum(np.abs(input_cube.data))

    cumsum_total = np.sum(np.abs(output_cube_cumsum.data))

    assert cumsum_total >= original_abs_sum

    input_cube.data[:, :, 15, :] = np.nan

    _process_cumsum_with_nan = partial(
        process_registry["cumsum"].implementation,
        data=ParameterReference(from_parameter="data"),
        ignore_nodata=False,
    )

    output_cube_cumsum_with_nan = apply_dimension(
        data=input_cube,
        process=_process_cumsum_with_nan,
        dimension="t",
    ).compute()

    assert np.isnan(output_cube_cumsum_with_nan[0, 0, 20, 0].values)


@pytest.mark.parametrize("size", [(6, 5, 30, 4)])
@pytest.mark.parametrize("dtype", [np.float32])
def test_apply_dimension_cumproduct_process(
    temporal_interval, bounding_box, random_raster_data, process_registry
):
    input_cube = create_fake_rastercube(
        data=random_raster_data,
        spatial_extent=bounding_box,
        temporal_extent=temporal_interval,
        bands=["B02", "B03", "B04", "B08"],
        backend="dask",
    )

    _process_cumsum = partial(
        process_registry["cumproduct"].implementation,
        data=ParameterReference(from_parameter="data"),
    )

    output_cube_cumprod = apply_dimension(
        data=input_cube,
        process=_process_cumsum,
        dimension="t",
    ).compute()

    original_data = np.abs(input_cube.data)
    original_data[np.isnan(original_data)] = 0
    original_abs_prod = np.sum(original_data)

    cumprod_data = np.abs(output_cube_cumprod.data)
    cumprod_data[np.isnan(cumprod_data)] = 0
    cumprod_total = np.sum(cumprod_data)

    assert cumprod_total >= original_abs_prod

    input_cube.data[:, :, 15, :] = np.nan

    _process_cumprod_with_nan = partial(
        process_registry["cumproduct"].implementation,
        data=ParameterReference(from_parameter="data"),
        ignore_nodata=False,
    )

    output_cube_cumprod_with_nan = apply_dimension(
        data=input_cube,
        process=_process_cumprod_with_nan,
        dimension="t",
    ).compute()

    assert np.isnan(output_cube_cumprod_with_nan[0, 0, 20, 0].values)


@pytest.mark.parametrize("size", [(6, 5, 30, 4)])
@pytest.mark.parametrize("dtype", [np.float32])
def test_apply_dimension_cummax_process(
    temporal_interval, bounding_box, random_raster_data, process_registry
):
    input_cube = create_fake_rastercube(
        data=random_raster_data,
        spatial_extent=bounding_box,
        temporal_extent=temporal_interval,
        bands=["B02", "B03", "B04", "B08"],
        backend="dask",
    )

    _process_cummax = partial(
        process_registry["cummax"].implementation,
        data=ParameterReference(from_parameter="data"),
    )

    output_cube_cummax = apply_dimension(
        data=input_cube,
        process=_process_cummax,
        dimension="t",
    ).compute()

    original_abs_max = np.max(input_cube.data, axis=0)
    cummax_total = np.max(output_cube_cummax.data, axis=0)

    assert np.all(cummax_total >= original_abs_max)

    input_cube.data[:, :, 15, :] = np.nan

    _process_cummax_with_nan = partial(
        process_registry["cummax"].implementation,
        data=ParameterReference(from_parameter="data"),
        ignore_nodata=False,
    )

    output_cube_cummax_with_nan = apply_dimension(
        data=input_cube,
        process=_process_cummax_with_nan,
        dimension="t",
    ).compute()

    assert np.isnan(output_cube_cummax_with_nan[0, 0, 16, 0].values)


@pytest.mark.parametrize("size", [(6, 5, 30, 4)])
@pytest.mark.parametrize("dtype", [np.float32])
def test_apply_dimension_cummin_process(
    temporal_interval, bounding_box, random_raster_data, process_registry
):
    input_cube = create_fake_rastercube(
        data=random_raster_data,
        spatial_extent=bounding_box,
        temporal_extent=temporal_interval,
        bands=["B02", "B03", "B04", "B08"],
        backend="dask",
    )

    _process_cummin = partial(
        process_registry["cummin"].implementation,
        data=ParameterReference(from_parameter="data"),
    )

    output_cube_cummin = apply_dimension(
        data=input_cube,
        process=_process_cummin,
        dimension="t",
    ).compute()

    original_abs_min = np.min(input_cube.data, axis=0)
    cummin_total = np.min(output_cube_cummin.data, axis=0)

    assert np.all(cummin_total <= original_abs_min)

    input_cube.data[:, :, 15, :] = np.nan

    _process_cummin_with_nan = partial(
        process_registry["cummin"].implementation,
        data=ParameterReference(from_parameter="data"),
        ignore_nodata=False,
    )

    output_cube_cummin_with_nan = apply_dimension(
        data=input_cube,
        process=_process_cummin_with_nan,
        dimension="t",
    ).compute()

    assert np.isnan(output_cube_cummin_with_nan[0, 0, 16, 0].values)


@pytest.mark.parametrize("size", [(6, 5, 4, 4)])
@pytest.mark.parametrize("dtype", [np.float32])
def test_apply_polygon(
    temporal_interval,
    bounding_box,
    random_raster_data,
    polygon_geometry_small,
    process_registry,
):
    input_cube = create_fake_rastercube(
        data=random_raster_data,
        spatial_extent=bounding_box,
        temporal_extent=temporal_interval,
        bands=["B02", "B03", "B04", "B08"],
        backend="dask",
    )

    _process = partial(
        process_registry["add"].implementation,
        y=1,
        x=ParameterReference(from_parameter="x"),
    )

    output_cube = apply_polygon(
        data=input_cube,
        polygons=polygon_geometry_small,
        process=_process,
        mask_value=np.nan,
    )

    assert len(output_cube.dims) == len(input_cube.dims)

    expected_result_mask = mask_polygon(data=input_cube, mask=polygon_geometry_small)

    expected_results = expected_result_mask + 1

    assert len(output_cube.dims) == len(expected_results.dims)

    assert output_cube.all() == expected_results.all()
