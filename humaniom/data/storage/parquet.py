"""Bounded Parquet reads and lossless scalar/vector column conversion."""

from collections import OrderedDict
import os
import threading

import numpy as np


_TABLE_CACHE = OrderedDict()
_TABLE_CACHE_PID = os.getpid()
_TABLE_CACHE_BYTES = 256 << 20
_TABLE_CACHE_LOCK = threading.Lock()
_LAYOUT_CACHE = OrderedDict()


def _ensure_process_cache():
    """Drop inherited buffers and locks before a forked worker uses the cache."""
    global _TABLE_CACHE_PID, _TABLE_CACHE_LOCK
    if _TABLE_CACHE_PID != os.getpid():
        _TABLE_CACHE.clear()
        _LAYOUT_CACHE.clear()
        _TABLE_CACHE_LOCK = threading.Lock()
        _TABLE_CACHE_PID = os.getpid()


def clear_parquet_cache():
    """Release numeric buffers when the owning worker reader is closed."""
    _ensure_process_cache()
    with _TABLE_CACHE_LOCK:
        _TABLE_CACHE.clear()
        _LAYOUT_CACHE.clear()


def _remember(key, table):
    if table.nbytes <= _TABLE_CACHE_BYTES:
        with _TABLE_CACHE_LOCK:
            _TABLE_CACHE[key] = table
            _TABLE_CACHE.move_to_end(key)
            while len(_TABLE_CACHE) > 8 or sum(t.nbytes for t in _TABLE_CACHE.values()) > _TABLE_CACHE_BYTES:
                _TABLE_CACHE.popitem(last=False)


def _lookup(key):
    with _TABLE_CACHE_LOCK:
        value = _TABLE_CACHE.get(key)
        if value is not None:
            _TABLE_CACHE.move_to_end(key)
        return value


def _range_table(path, columns, stamp, begin, end):
    """Prune shared v3 row groups without retaining a file handle or whole shard."""
    import pyarrow as pa
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    key = str(path.resolve()), stamp
    with _TABLE_CACHE_LOCK:
        layout = _LAYOUT_CACHE.get(key)
        if layout is not None:
            _LAYOUT_CACHE.move_to_end(key)
    if layout is None:
        with pq.ParquetFile(path) as source:
            metadata = source.metadata
            index_column = next((i for i in range(metadata.num_columns)
                if metadata.schema.column(i).path == 'index'), None)
            if index_column is None or 'index' not in columns:
                raise ValueError('Shared Parquet row ranges require the original index column')
            bounds = []
            for group in range(metadata.num_row_groups):
                stats = metadata.row_group(group).column(index_column).statistics
                bounds.append((stats.min, stats.max) if stats is not None and stats.has_min_max else None)
            layout = source.schema_arrow, bounds
            if metadata.serialized_size <= 1 << 20:
                with _TABLE_CACHE_LOCK:
                    _LAYOUT_CACHE[key] = layout
                    while len(_LAYOUT_CACHE) > 16:
                        _LAYOUT_CACHE.popitem(last=False)
    schema, bounds = layout
    groups = [i for i, bound in enumerate(bounds) if bound is None or bound[1] >= begin and bound[0] < end]
    pieces = []
    source = None
    try:
        for group in groups:
            cache_key = (*key, tuple(columns), group)
            table = _lookup(cache_key)
            if table is None:
                if source is None:
                    source = pq.ParquetFile(path)
                table = source.read_row_group(group, columns=columns, use_threads=False)
                _remember(cache_key, table)
            # Missing statistics may select every group; retain only matching
            # rows while scanning, rather than concatenating the whole shard.
            pieces.append(table.filter((ds.field('index') >= begin) & (ds.field('index') < end)))
    finally:
        if source is not None:
            source.close()
    return pa.concat_tables(pieces) if pieces else schema.empty_table().select(columns)


def numeric_table(path, columns, stamp, *, row_range=None):
    """Cache numeric columns per worker; preserve original order in range queries."""
    import pyarrow.dataset as ds

    _ensure_process_cache()
    key = (str(path.resolve()), tuple(columns), stamp)
    cached = _lookup(key)
    if cached is not None:
        table = cached
    else:
        if row_range is not None:
            table = _range_table(path, columns, stamp, *row_range)
        else:
            table = ds.dataset(path, format="parquet").to_table(columns=columns, use_threads=False)
            _remember(key, table)
    if row_range is None:
        return table
    begin, end = row_range
    return table.filter((ds.field('index') >= begin) & (ds.field('index') < end))


def table_arrays(table, *, scalar_columns=False):
    """Keep integer precision and rectangular tensors; scalar shape is source-owned."""
    import pyarrow as pa

    result = {}
    for name in table.column_names:
        column = table[name].combine_chunks()
        if column.null_count:
            raise ValueError(f"Null values in required Parquet column: {name}")
        if pa.types.is_list(column.type) or pa.types.is_fixed_size_list(column.type):
            rows = column.to_pylist()
            if pa.types.is_struct(column.type.value_type):
                result[name] = np.array(rows, dtype=object)
                continue
            values = np.asarray(rows)
            if values.dtype == object or values.ndim < 2:
                raise ValueError(f"Nonrectangular Parquet vector column: {name}")
            nested = column
            while pa.types.is_list(nested.type) or pa.types.is_fixed_size_list(nested.type):
                nested = nested.flatten()
                if nested.null_count:
                    raise ValueError(f"Null values in required Parquet column: {name}")
            result[name] = values
        else:
            values = column.to_numpy(zero_copy_only=False)
            result[name] = values.reshape(-1, 1) if scalar_columns else values
    return result


def read_table_span(paths, *, length, read_table, require_each_file=False):
    """Read an exact episode span, leaving predicates and file validation to sources."""
    import pyarrow as pa

    if length < 1:
        raise ValueError("Parquet span length must be positive")
    pieces, consumed, count = [], [], 0
    for path in paths:
        table = read_table(path)
        if not len(table):
            if require_each_file:
                raise ValueError("Episode has missing rows across storage boundary")
            continue
        pieces.append(table)
        consumed.append(path)
        count += len(table)
        if count >= length:
            break
    if count != length:
        raise ValueError(f"Episode row count mismatch: expected={length}, actual={count}")
    return pa.concat_tables(pieces), consumed
