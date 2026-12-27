from __future__ import annotations

import json
import mmap
import os
import shutil
import sqlite3
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch


def normalize_text_key(text: str) -> str:
    return " ".join(str(text or "").strip().split()).casefold()


def normalize_text_embedding(value: Any) -> torch.Tensor:
    tensor = value if torch.is_tensor(value) else torch.as_tensor(value)
    if not tensor.is_floating_point():
        tensor = tensor.to(torch.float32)
    while tensor.ndim > 2 and int(tensor.shape[0]) == 1:
        tensor = tensor.squeeze(0)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 2:
        raise ValueError(
            f"text embedding must be 1D/2D or leading-singleton batched, got {tuple(tensor.shape)}"
        )
    return tensor.contiguous()


def text_embedding_dtype_name(dtype: torch.dtype) -> str:
    if dtype == torch.float32:
        return "float32"
    if dtype == torch.float16:
        return "float16"
    if dtype == torch.bfloat16:
        return "bfloat16"
    raise ValueError(f"unsupported text embedding dtype: {dtype!r}")


def detect_text_embedding_store_format(
    cache_path: str | None, cache_format: str = "auto"
) -> str:
    fmt = str(cache_format or "auto").strip().lower()
    if fmt not in {"auto", "indexed"}:
        raise ValueError(f"Unsupported text embedding cache format: {cache_format!r}")
    if not cache_path:
        return "none"
    path = Path(str(cache_path)).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    if not path.is_dir() or not all((path / name).is_file() for name in ("meta.json", "index.jsonl", "data.bin")):
        raise ValueError(f"Expected an indexed text embedding directory: {path}")
    return "indexed"


@dataclass(frozen=True)
class IndexedTextEmbeddingEntry:
    key: str
    offset: int
    nbytes: int
    rows: int
    cols: int
    dtype: str


class IndexedTextEmbeddingStore:
    def __init__(self, cache_path: str | None, *, lru_size: int = 1024):
        self.root = Path(str(cache_path)).expanduser().resolve() if cache_path else None
        self.lru_size = max(0, int(lru_size))
        self._exact_index: dict[str, IndexedTextEmbeddingEntry] = {}
        self._normalized_index: dict[str, str] = {}
        self._tensor_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._file_obj = None
        self._mmap = None
        if self.root is not None:
            self._load_index()

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_file_obj"] = None
        state["_mmap"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._file_obj = None
        self._mmap = None

    def close(self) -> None:
        """Release the optional mmap/file handles used for indexed lookups."""

        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        if self._file_obj is not None:
            self._file_obj.close()
            self._file_obj = None

    def _load_index(self) -> None:
        if self.root is None:
            return
        meta_path = self.root / "meta.json"
        index_path = self.root / "index.jsonl"
        data_path = self.root / "data.bin"
        if not meta_path.exists() or not index_path.exists() or not data_path.exists():
            raise FileNotFoundError(
                f"indexed text embedding store is incomplete: {self.root}"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        version = int(meta.get("version", 0) or 0)
        if version != 1:
            raise ValueError(
                f"unsupported indexed text embedding store version={version}: {self.root}"
            )
        with index_path.open("r", encoding="utf-8") as file_obj:
            for line in file_obj:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                entry = IndexedTextEmbeddingEntry(
                    key=str(obj["key"]),
                    offset=int(obj["offset"]),
                    nbytes=int(obj["nbytes"]),
                    rows=int(obj["rows"]),
                    cols=int(obj["cols"]),
                    dtype=str(obj["dtype"]),
                )
                self._exact_index[entry.key] = entry
                normalized = str(obj.get("normalized_key", "") or "").strip()
                if normalized:
                    self._normalized_index.setdefault(normalized, entry.key)

    @staticmethod
    def _numpy_dtype(dtype: str) -> np.dtype:
        normalized = str(dtype).strip().lower()
        if normalized in {"float32", "fp32"}:
            return np.dtype(np.float32)
        if normalized in {"float16", "fp16"}:
            return np.dtype(np.float16)
        if normalized in {"bfloat16", "bf16"}:
            return np.dtype(np.uint16)
        raise ValueError(f"unsupported indexed text embedding dtype: {dtype!r}")

    @staticmethod
    def _torch_dtype(dtype: str) -> torch.dtype:
        normalized = str(dtype).strip().lower()
        if normalized in {"float32", "fp32"}:
            return torch.float32
        if normalized in {"float16", "fp16"}:
            return torch.float16
        if normalized in {"bfloat16", "bf16"}:
            return torch.bfloat16
        raise ValueError(f"unsupported indexed text embedding dtype: {dtype!r}")

    def _ensure_open(self) -> None:
        if self.root is None:
            raise FileNotFoundError("indexed text embedding store path is empty")
        if self._mmap is not None and self._file_obj is not None:
            return
        data_path = self.root / "data.bin"
        self._file_obj = data_path.open("rb")
        self._mmap = mmap.mmap(
            self._file_obj.fileno(), length=0, access=mmap.ACCESS_READ
        )

    def _decode_entry(self, entry: IndexedTextEmbeddingEntry) -> torch.Tensor:
        cached = self._tensor_cache.get(entry.key, None)
        if cached is not None:
            self._tensor_cache.move_to_end(entry.key)
            return cached

        self._ensure_open()
        byte_view = memoryview(self._mmap)[
            int(entry.offset) : int(entry.offset + entry.nbytes)
        ]
        np_dtype = self._numpy_dtype(entry.dtype)
        torch_dtype = self._torch_dtype(entry.dtype)
        array = np.frombuffer(byte_view, dtype=np_dtype).reshape(
            int(entry.rows), int(entry.cols)
        )
        tensor = torch.from_numpy(array.copy())
        if tensor.dtype != torch_dtype:
            tensor = tensor.view(torch_dtype)
        tensor = tensor.contiguous()

        if self.lru_size > 0:
            self._tensor_cache[entry.key] = tensor
            self._tensor_cache.move_to_end(entry.key)
            while len(self._tensor_cache) > self.lru_size:
                self._tensor_cache.popitem(last=False)
        return tensor

    def get(self, key: str) -> torch.Tensor | None:
        entry = self._exact_index.get(str(key), None)
        if entry is None:
            return None
        return self._decode_entry(entry)

    def lookup_candidates(self, candidates: list[str]) -> torch.Tensor | None:
        for candidate in candidates:
            if not candidate:
                continue
            tensor = self.get(candidate)
            if tensor is not None:
                return tensor
        for candidate in candidates:
            if not candidate:
                continue
            resolved = self._normalized_index.get(normalize_text_key(candidate), None)
            if resolved is None:
                continue
            tensor = self.get(resolved)
            if tensor is not None:
                return tensor
        return None

    def keys(self):
        return self._exact_index.keys()

    def __len__(self) -> int:
        return len(self._exact_index)


class SQLiteIndexedTextEmbeddingStore:
    def __init__(self, cache_path: str | None, *, lru_size: int = 1024):
        self.root = Path(str(cache_path)).expanduser().resolve() if cache_path else None
        self.lru_size = max(0, int(lru_size))
        self._tensor_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._file_obj = None
        self._mmap = None
        self._conn: sqlite3.Connection | None = None
        self._entry_count = 0
        if self.root is not None:
            self._load_meta()

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_file_obj"] = None
        state["_mmap"] = None
        state["_conn"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._file_obj = None
        self._mmap = None
        self._conn = None

    @property
    def sqlite_path(self) -> Path:
        if self.root is None:
            raise FileNotFoundError("indexed text embedding store path is empty")
        return self.root / "index.sqlite"

    def _load_meta(self) -> None:
        if self.root is None:
            return
        meta_path = self.root / "meta.json"
        data_path = self.root / "data.bin"
        sqlite_path = self.sqlite_path
        if not meta_path.exists() or not sqlite_path.exists() or not data_path.exists():
            raise FileNotFoundError(
                f"sqlite indexed text embedding store is incomplete: {self.root}"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        version = int(meta.get("version", 0) or 0)
        if version != 1:
            raise ValueError(
                f"unsupported indexed text embedding store version={version}: {self.root}"
            )
        self._entry_count = int(meta.get("entry_count", 0) or 0)

    def _ensure_open(self) -> None:
        if self.root is None:
            raise FileNotFoundError("indexed text embedding store path is empty")
        if self._mmap is None or self._file_obj is None:
            data_path = self.root / "data.bin"
            self._file_obj = data_path.open("rb")
            self._mmap = mmap.mmap(
                self._file_obj.fileno(), length=0, access=mmap.ACCESS_READ
            )
        if self._conn is None:
            uri = f"file:{self.sqlite_path}?mode=ro&immutable=1"
            self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)

    @staticmethod
    def _entry_from_row(row) -> IndexedTextEmbeddingEntry | None:
        if row is None:
            return None
        return IndexedTextEmbeddingEntry(
            key=str(row[0]),
            offset=int(row[1]),
            nbytes=int(row[2]),
            rows=int(row[3]),
            cols=int(row[4]),
            dtype=str(row[5]),
        )

    def _lookup_entry(
        self, key: str, *, normalized: bool = False
    ) -> IndexedTextEmbeddingEntry | None:
        self._ensure_open()
        assert self._conn is not None
        if normalized:
            row = self._conn.execute(
                "SELECT key, offset, nbytes, rows, cols, dtype FROM entries WHERE normalized_key = ? LIMIT 1",
                (normalize_text_key(key),),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT key, offset, nbytes, rows, cols, dtype FROM entries WHERE key = ?",
                (str(key),),
            ).fetchone()
        return self._entry_from_row(row)

    def _decode_entry(self, entry: IndexedTextEmbeddingEntry) -> torch.Tensor:
        cached = self._tensor_cache.get(entry.key, None)
        if cached is not None:
            self._tensor_cache.move_to_end(entry.key)
            return cached

        self._ensure_open()
        assert self._mmap is not None
        byte_view = memoryview(self._mmap)[
            int(entry.offset) : int(entry.offset + entry.nbytes)
        ]
        np_dtype = IndexedTextEmbeddingStore._numpy_dtype(entry.dtype)
        torch_dtype = IndexedTextEmbeddingStore._torch_dtype(entry.dtype)
        array = np.frombuffer(byte_view, dtype=np_dtype).reshape(
            int(entry.rows), int(entry.cols)
        )
        tensor = torch.from_numpy(array.copy())
        if tensor.dtype != torch_dtype:
            tensor = tensor.view(torch_dtype)
        tensor = tensor.contiguous()

        if self.lru_size > 0:
            self._tensor_cache[entry.key] = tensor
            self._tensor_cache.move_to_end(entry.key)
            while len(self._tensor_cache) > self.lru_size:
                self._tensor_cache.popitem(last=False)
        return tensor

    def get(self, key: str) -> torch.Tensor | None:
        entry = self._lookup_entry(str(key), normalized=False)
        if entry is None:
            return None
        return self._decode_entry(entry)

    def lookup_candidates(self, candidates: list[str]) -> torch.Tensor | None:
        for candidate in candidates:
            if not candidate:
                continue
            tensor = self.get(candidate)
            if tensor is not None:
                return tensor
        for candidate in candidates:
            if not candidate:
                continue
            entry = self._lookup_entry(candidate, normalized=True)
            if entry is not None:
                return self._decode_entry(entry)
        return None

    def keys(self):
        self._ensure_open()
        assert self._conn is not None
        for (key,) in self._conn.execute("SELECT key FROM entries"):
            yield str(key)

    def __len__(self) -> int:
        return int(self._entry_count)


class CompositeTextEmbeddingStore:
    """Search multiple embedding stores in configured priority order."""

    def __init__(self, stores: Sequence[Any]):
        self.stores = tuple(store for store in stores if store is not None)
        if not self.stores:
            raise ValueError("CompositeTextEmbeddingStore requires at least one store")

    def get(self, key: str) -> torch.Tensor | None:
        for store in self.stores:
            tensor = store.get(key)
            if tensor is not None:
                return tensor
        return None

    def lookup_candidates(self, candidates: list[str]) -> torch.Tensor | None:
        for store in self.stores:
            tensor = store.lookup_candidates(candidates)
            if tensor is not None:
                return tensor
        return None

    def keys(self):
        seen: set[str] = set()
        for store in self.stores:
            for key in store.keys():
                key = str(key)
                if key in seen:
                    continue
                seen.add(key)
                yield key

    def __len__(self) -> int:
        return sum(int(len(store)) for store in self.stores)


def build_text_embedding_store(
    cache_path: str | Sequence[str] | None,
    *,
    cache_format: str = "auto",
    indexed_lru_size: int = 1024,
):
    if isinstance(cache_path, Sequence) and not isinstance(cache_path, (str, bytes)):
        paths = [str(path).strip() for path in cache_path if str(path).strip()]
        stores = [
            build_text_embedding_store(
                path,
                cache_format=cache_format,
                indexed_lru_size=indexed_lru_size,
            )
            for path in paths
        ]
        stores = [store for store in stores if store is not None]
        if not stores:
            return None
        if len(stores) == 1:
            return stores[0]
        return CompositeTextEmbeddingStore(stores)

    resolved = detect_text_embedding_store_format(cache_path, cache_format=cache_format)
    if resolved == "none":
        return None
    root = Path(str(cache_path)).expanduser().resolve()
    if (root / "index.sqlite").exists():
        return SQLiteIndexedTextEmbeddingStore(cache_path, lru_size=indexed_lru_size)
    return IndexedTextEmbeddingStore(cache_path, lru_size=indexed_lru_size)


def build_indexed_text_embedding_sqlite_index(
    cache_path: str | Path,
    *,
    overwrite: bool = False,
    batch_size: int = 10000,
) -> int:
    root = Path(cache_path).expanduser().resolve()
    meta_path = root / "meta.json"
    index_path = root / "index.jsonl"
    data_path = root / "data.bin"
    sqlite_path = root / "index.sqlite"
    tmp_sqlite_path = root / ".index.sqlite.tmp"
    if not meta_path.exists() or not index_path.exists() or not data_path.exists():
        raise FileNotFoundError(f"indexed text embedding store is incomplete: {root}")
    if sqlite_path.exists() and not overwrite:
        raise FileExistsError(
            f"sqlite text embedding index already exists: {sqlite_path}"
        )
    tmp_sqlite_path.unlink(missing_ok=True)

    conn = sqlite3.connect(str(tmp_sqlite_path))
    count = 0
    try:
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("PRAGMA temp_store=FILE")
        conn.execute(
            "CREATE TABLE entries ("
            "key TEXT PRIMARY KEY, "
            "normalized_key TEXT NOT NULL, "
            "offset INTEGER NOT NULL, "
            "nbytes INTEGER NOT NULL, "
            "rows INTEGER NOT NULL, "
            "cols INTEGER NOT NULL, "
            "dtype TEXT NOT NULL)"
        )
        rows: list[tuple[str, str, int, int, int, int, str]] = []
        with index_path.open("r", encoding="utf-8") as file_obj:
            for line in file_obj:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                key = str(obj["key"])
                rows.append(
                    (
                        key,
                        str(obj.get("normalized_key", "") or normalize_text_key(key)),
                        int(obj["offset"]),
                        int(obj["nbytes"]),
                        int(obj["rows"]),
                        int(obj["cols"]),
                        str(obj["dtype"]),
                    )
                )
                if len(rows) >= int(batch_size):
                    conn.executemany(
                        "INSERT OR REPLACE INTO entries(key, normalized_key, offset, nbytes, rows, cols, dtype) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        rows,
                    )
                    count += len(rows)
                    rows.clear()
        if rows:
            conn.executemany(
                "INSERT OR REPLACE INTO entries(key, normalized_key, offset, nbytes, rows, cols, dtype) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            count += len(rows)
        conn.execute(
            "CREATE INDEX idx_entries_normalized_key ON entries(normalized_key)"
        )
        conn.commit()
    finally:
        conn.close()
    if sqlite_path.exists():
        sqlite_path.unlink()
    os.replace(tmp_sqlite_path, sqlite_path)
    return int(count)


def write_indexed_text_embedding_store(
    output_path: str | Path,
    items,
    *,
    overwrite: bool = False,
    build_sqlite_index: bool = True,
) -> int:
    """Write a streaming tensor iterator to an indexed embedding store.

    Temporary stores may defer the SQLite sidecar because composite merging
    consumes ``index.jsonl`` directly. Final runtime stores should keep the
    default and build the sidecar.
    """

    root = Path(output_path).expanduser().resolve()
    if root.exists() and root.is_file():
        raise FileExistsError(
            f"indexed text embedding output path is an existing file: {root}"
        )
    if root.exists() and not overwrite:
        raise FileExistsError(
            f"output already exists: {root}. Use overwrite to replace it."
        )
    root.mkdir(parents=True, exist_ok=True)
    meta_path = root / "meta.json"
    index_path = root / "index.jsonl"
    data_path = root / "data.bin"
    sqlite_path = root / "index.sqlite"
    sqlite_path.unlink(missing_ok=True)

    count = 0
    seen: set[str] = set()
    offset = 0
    with (
        data_path.open("wb") as data_file,
        index_path.open("w", encoding="utf-8") as index_file,
    ):
        for key, value in items:
            key_str = str(key)
            if key_str in seen or value is None:
                continue
            tensor = normalize_text_embedding(value)
            dtype_name = text_embedding_dtype_name(tensor.dtype)
            if tensor.dtype == torch.bfloat16:
                payload = tensor.view(torch.uint16).numpy().tobytes(order="C")
            else:
                payload = tensor.numpy().tobytes(order="C")
            data_file.write(payload)
            index_file.write(
                json.dumps(
                    {
                        "key": key_str,
                        "normalized_key": normalize_text_key(key_str),
                        "offset": int(offset),
                        "nbytes": int(len(payload)),
                        "rows": int(tensor.shape[0]),
                        "cols": int(tensor.shape[1]),
                        "dtype": dtype_name,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            offset += len(payload)
            seen.add(key_str)
            count += 1
            del payload
            del tensor
            del value

    meta_path.write_text(
        json.dumps(
            {
                "version": 1,
                "entry_count": int(count),
                "data_file": "data.bin",
                "index_file": "index.jsonl",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if build_sqlite_index:
        build_indexed_text_embedding_sqlite_index(root)
    return count


def write_composite_indexed_text_embedding_store(
    output_path: str | Path,
    source_paths: Sequence[str | Path],
    *,
    overwrite: bool = False,
) -> int:
    """Write one priority-preserving indexed store from multiple caches.

    Exact duplicate keys keep the value from the first configured source,
    matching :class:`CompositeTextEmbeddingStore`. Indexed inputs are merged
    by streaming their byte ranges instead of decoding every tensor.
    """

    sources = [Path(path).expanduser().resolve() for path in source_paths]
    if not sources:
        raise ValueError("source_paths must contain at least one text embedding cache")

    for source in sources:
        detect_text_embedding_store_format(str(source))
    root = Path(output_path).expanduser().resolve()
    if root.exists():
        if not overwrite:
            raise FileExistsError(
                f"output already exists: {root}. Use overwrite to replace it."
            )
        if root.is_dir():
            shutil.rmtree(root)
        else:
            root.unlink()

    root.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    count = 0
    offset = 0
    with (
        (root / "data.bin").open("wb") as output_data,
        (root / "index.jsonl").open("w", encoding="utf-8") as output_index,
    ):
        for source in sources:
            with (
                (source / "data.bin").open("rb") as source_data,
                (source / "index.jsonl").open("r", encoding="utf-8") as source_index,
            ):
                for line in source_index:
                    line = line.strip()
                    if not line:
                        continue
                    entry = json.loads(line)
                    key = str(entry["key"])
                    if key in seen:
                        continue
                    nbytes = int(entry["nbytes"])
                    source_data.seek(int(entry["offset"]))
                    payload = source_data.read(nbytes)
                    if len(payload) != nbytes:
                        raise ValueError(
                            "indexed text embedding payload is truncated: "
                            f"source={source} key={key!r}"
                        )
                    output_data.write(payload)
                    merged_entry = dict(entry)
                    merged_entry["key"] = key
                    merged_entry["normalized_key"] = str(
                        entry.get("normalized_key") or normalize_text_key(key)
                    )
                    merged_entry["offset"] = int(offset)
                    merged_entry["nbytes"] = nbytes
                    output_index.write(
                        json.dumps(merged_entry, ensure_ascii=False) + "\n"
                    )
                    seen.add(key)
                    offset += nbytes
                    count += 1

    (root / "meta.json").write_text(
        json.dumps(
            {
                "version": 1,
                "entry_count": int(count),
                "data_file": "data.bin",
                "index_file": "index.jsonl",
                "source_count": len(sources),
                "duplicate_policy": "first_source_wins",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    build_indexed_text_embedding_sqlite_index(root)
    return count
