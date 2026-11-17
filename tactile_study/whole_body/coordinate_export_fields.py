"""Lossless flat contact columns for the published whole-body coordinate export.

One output row is one recorded robot/environment contact point, not a touch
episode. World coordinates are evaluator-only; link and geometry coordinates
refer to their named articulated frames. Taxel coordinates remain explicitly
separate because the source transducer quantizes them to a 10 mm grid.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc


_METADATA_TYPES = (
    ('study_revision', pa.string()), ('profile', pa.string()),
    ('family_id', pa.string()), ('campaign', pa.string()),
    ('run_id', pa.string()), ('variant', pa.int64()), ('seed', pa.int64()),
    ('strategy', pa.string()), ('success', pa.bool_()),
    ('termination_reason', pa.string()),
)
_RAW_TYPES = (
    ('time_s', 'time_s', pa.float64()),
    ('step', 'physics_step', pa.int64()),
    ('contact_index', 'contact_index', pa.int64()),
    ('geom_id', 'geom_id', pa.int64()),
    ('body_part', 'body_part', pa.string()),
    ('side', 'side', pa.string()),
    ('body_name', 'body_name', pa.string()),
    ('geom_name', 'geom_name', pa.string()),
    ('counterpart_geom_name', 'counterpart_geom_name', pa.string()),
    ('counterpart_role', 'counterpart_role', pa.string()),
    ('is_support', 'raw_is_support', pa.bool_()),
    ('normal_force_n', 'normal_force_n', pa.float64()),
    ('distance_m', 'distance_m', pa.float64()),
)
_VECTORS = (
    ('point_world_m', ('world_x_m', 'world_y_m', 'world_z_m')),
    ('point_body_local_m', ('link_x_m', 'link_y_m', 'link_z_m')),
    ('point_geom_local_m', ('geom_x_m', 'geom_y_m', 'geom_z_m')),
    ('reaction_normal_world', ('reaction_world_x', 'reaction_world_y', 'reaction_world_z')),
    ('normal_body_local', ('normal_link_x', 'normal_link_y', 'normal_link_z')),
    ('taxel_body_local_m', ('quantized_taxel_link_x_m', 'quantized_taxel_link_y_m', 'quantized_taxel_link_z_m')),
)
_CONTACT_FIELDS = (
    ('source_row', pa.int64()), ('time_s', pa.float64()),
    ('physics_step', pa.int64()), ('contact_index', pa.int64()),
    ('geom_id', pa.int64()), ('body_part', pa.string()),
    ('anatomical_region', pa.string()), ('side', pa.string()),
    ('body_name', pa.string()), ('geom_name', pa.string()),
    ('counterpart_geom_name', pa.string()), ('counterpart_role', pa.string()),
    ('raw_is_support', pa.bool_()), ('analysis_contact_role', pa.string()),
    ('meets_1n_threshold', pa.bool_()),
    *[(name, pa.float64()) for _, names in _VECTORS[:3] for name in names],
    ('normal_force_n', pa.float64()), ('distance_m', pa.float64()),
    *[(name, pa.float64()) for _, names in _VECTORS[3:] for name in names],
)
CONTACT_SCHEMA = pa.schema(
    [pa.field(name, dtype, nullable=False) for name, dtype in (*_METADATA_TYPES, *_CONTACT_FIELDS)],
    metadata={
        b'row_meaning': b'One recorded positive-force robot/environment contact point at one sample',
        b'coordinate_units': b'metres',
        b'force_units': b'newtons; positive scalar normal load, not resultant or pressure',
        b'world_frame': b'Simulator world; evaluator-only',
        b'link_frame': b'Articulated body_name link frame, not common robot base frame',
        b'geometry_frame': b'geom_name collision geometry frame',
        b'quantized_taxel_link_frame': b'10 mm quantized link position, distinct from recorded contact',
        b'normals': b'Reaction unit directions on robot; opposite outward robot surface direction',
    },
)
_STANCE = pa.array(['hand', 'wrist', 'forearm', 'ankle', 'foot'])


def _nonnull(column: pa.ChunkedArray, name: str) -> None:
    if column.null_count:
        raise ValueError(f'Null values in required contact column {name}')


def _finite(column: pa.ChunkedArray, name: str) -> None:
    _nonnull(column, name)
    if len(column) and not pc.all(pc.is_finite(column)).as_py():
        raise ValueError(f'Nonfinite values in contact column {name}')


def contact_table(raw: pa.Table, metadata: dict) -> pa.Table:
    """Flatten a source table without rounding or reordering its numeric values.

    ``metadata`` must contain every field in ``_METADATA_TYPES``. Optional
    ``source_row_offset`` makes source row numbers continuous when a JSONL file
    is parsed in batches: the first result row is offset + 1.

    The analysis role matches ``analysis.role``; anatomical labels match
    ``common.anatomical_region``. Every positive-force source row is retained,
    including rows below the published 1 N threshold, which receive a flag.
    """
    if not isinstance(raw, pa.Table):
        raise TypeError('raw must be a pyarrow.Table')
    if not isinstance(metadata, Mapping):
        raise TypeError('metadata must be a mapping')
    missing = [name for name, _ in _METADATA_TYPES if name not in metadata]
    if missing:
        raise ValueError(f'Missing trial metadata: {missing}')
    count = raw.num_rows
    offset = metadata.get('source_row_offset', 0)
    if isinstance(offset, bool) or not isinstance(offset, (int, np.integer)) or offset < 0:
        raise ValueError('source_row_offset must be a nonnegative integer')
    if not count:
        return pa.Table.from_arrays([pa.array([], type=field.type) for field in CONTACT_SCHEMA], schema=CONTACT_SCHEMA)
    needed = [name for name, _, _ in _RAW_TYPES] + [name for name, _ in _VECTORS]
    missing = [name for name in needed if name not in raw.column_names]
    if missing:
        raise ValueError(f'Missing raw contact columns: {missing}')
    columns = {}
    for name, dtype in _METADATA_TYPES:
        if metadata[name] is None:
            raise ValueError(f'Null trial metadata: {name}')
        columns[name] = pa.repeat(pa.scalar(metadata[name], type=dtype), count)
    columns['source_row'] = pa.array(np.arange(offset + 1, offset + count + 1, dtype=np.int64))
    for source, target, dtype in _RAW_TYPES:
        column = pc.cast(raw[source], dtype, safe=True)
        _nonnull(column, source)
        if pa.types.is_floating(dtype):
            _finite(column, source)
        columns[target] = column
    for source, names in _VECTORS:
        values = raw[source]
        _nonnull(values, source)
        if not pc.all(pc.equal(pc.list_value_length(values), 3)).as_py():
            raise ValueError(f'Expected exactly three coordinates per row: {source}')
        for axis, name in enumerate(names):
            column = pc.cast(pc.list_element(values, axis), pa.float64(), safe=True)
            _finite(column, source + f'[{axis}]')
            columns[name] = column
    if not pc.all(pc.greater(columns['normal_force_n'], 0.)).as_py():
        raise ValueError('Surface source contains nonpositive normal force')
    if not pc.all(pc.less_equal(columns['distance_m'], 0.)).as_py():
        raise ValueError('Surface source contains positive contact separation')
    if not pc.all(pc.greater_equal(columns['time_s'], 0.)).as_py():
        raise ValueError('Surface source contains negative simulation time')
    for name in ('physics_step', 'contact_index', 'geom_id'):
        if not pc.all(pc.greater_equal(columns[name], 0)).as_py():
            raise ValueError(f'Surface source contains negative {name}')

    floor_stance = pc.and_(
        pc.and_(pc.equal(columns['counterpart_role'], 'flat_ground'),
                pc.greater_equal(columns['reaction_world_z'], .7)),
        pc.is_in(columns['body_part'], value_set=_STANCE))
    columns['analysis_contact_role'] = pc.if_else(floor_stance, 'support', 'environment')
    columns['meets_1n_threshold'] = pc.greater_equal(columns['normal_force_n'], 1.)

    # Non-torso labels retain their original taxonomy. Torso labels depend on
    # its local outward normal, so they remain anatomical during crawling.
    regions = columns['body_part'].to_numpy(zero_copy_only=False).copy()
    torso_rows = np.flatnonzero(regions == 'torso')
    if len(torso_rows):
        normals = -np.column_stack([
            columns[name].to_numpy(zero_copy_only=False)[torso_rows]
            for name in ('normal_link_x', 'normal_link_y', 'normal_link_z')])
        norms = np.linalg.norm(normals, axis=1)
        valid = norms > 1e-9
        normalized = np.zeros_like(normals)
        normalized[valid] = normals[valid] / norms[valid, None]
        axes = np.argmax(np.abs(normalized), axis=1)
        leading = normalized[np.arange(len(normals)), axes]
        decided = valid & (np.abs(leading) >= .65)
        labels = np.full(len(normals), 'torso_edge', dtype=object)
        for axis, positive, negative in (
            (0, 'chest', 'back'), (1, 'torso_left', 'torso_right'),
            (2, 'torso_upper', 'torso_lower')):
            use = decided & (axes == axis)
            labels[use & (leading > 0)] = positive
            labels[use & (leading <= 0)] = negative
        regions[torso_rows] = labels
    columns['anatomical_region'] = pa.array(regions, type=pa.string())
    return pa.Table.from_arrays([columns[field.name] for field in CONTACT_SCHEMA], schema=CONTACT_SCHEMA)
