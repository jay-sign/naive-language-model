"""Storage and PyTorch views for immutable streams of token IDs.

``TokenCorpus`` owns the physical representation of a token stream. A corpus
can live in one ``.npy`` file or in a manifest-backed directory of shards.
``CausalLMDataset`` is the separate training view that turns that stream into
fixed-length next-token-prediction examples.
"""

import json
import os
import shutil
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


_FORMAT_VERSION = 1
_MANIFEST_NAME = "manifest.json"


def _require_token_array(array: np.ndarray, *, source: str) -> None:
    """Validate the structural properties shared by every token array."""
    if array.ndim != 1:
        raise ValueError(f"{source} must be a 1D array of token IDs, got shape {array.shape}.")
    if array.dtype.kind not in "iu":
        raise ValueError(f"{source} must use an integer dtype, got {array.dtype}.")


def _single_metadata_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}.meta.json")


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    """Write one array without exposing a partially-written output file."""
    temporary_path = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp.npy")
    try:
        np.save(temporary_path, array, allow_pickle=False)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as file:
            json.dump(payload, file, indent=2, sort_keys=True)
            file.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _json_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a detached, JSON-safe copy of optional user metadata."""
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping with JSON-serializable values.")

    try:
        return json.loads(json.dumps(dict(metadata)))
    except (TypeError, ValueError) as error:
        raise TypeError("metadata must contain only JSON-serializable values.") from error


class TokenCorpus:
    """An immutable, memory-mapped logical stream of token IDs.

    Use :meth:`save` to create either a single-file corpus or a sharded corpus,
    and :meth:`open` to load either representation. Shards are only physical
    storage details: :meth:`read` always uses global token offsets and can span
    shard boundaries.
    """

    def __init__(
        self,
        *,
        root: Path,
        shard_paths: tuple[Path, ...],
        shard_lengths: tuple[int, ...],
        dtype: np.dtype,
        metadata: Mapping[str, Any],
        layout: str,
    ):
        self.root = root
        self.metadata = dict(metadata)
        self.layout = layout
        self.dtype = np.dtype(dtype)

        self._shard_paths = shard_paths
        self._shard_lengths = np.asarray(shard_lengths, dtype=np.int64)
        self._offsets = np.cumsum(self._shard_lengths, dtype=np.int64)
        self._num_tokens = int(self._offsets[-1]) if len(self._offsets) else 0

        self._mapped_pid: int | None = None
        self._shards: tuple[np.ndarray, ...] | None = None

    @classmethod
    def save(
        cls,
        tokens: np.ndarray | list[int],
        path: str | Path,
        *,
        shard_size_tokens: int | None = None,
        dtype: np.dtype | str | None = None,
        metadata: Mapping[str, Any] | None = None,
        overwrite: bool = False,
    ) -> "TokenCorpus":
        """Save a token stream as one file or a manifest-backed shard directory.

        ``path`` must end with ``.npy`` for single-file storage. Passing a
        ``shard_size_tokens`` instead creates a directory at ``path``.
        Storage never depends on a model context window.
        """
        array = np.asarray(tokens)
        _require_token_array(array, source="tokens")
        if array.size == 0:
            raise ValueError("tokens must contain at least one token.")
        if array.dtype.kind == "i" and np.any(array < 0):
            raise ValueError("tokens must not contain negative token IDs.")

        if dtype is not None:
            output_dtype = np.dtype(dtype)
            if output_dtype.kind not in "iu":
                raise ValueError("dtype must be an integer dtype.")

            minimum = int(array.min())
            maximum = int(array.max())
            dtype_info = np.iinfo(output_dtype)
            if minimum < dtype_info.min or maximum > dtype_info.max:
                raise ValueError(
                    f"Token IDs [{minimum}, {maximum}] do not fit in {output_dtype}."
                )
            array = array.astype(output_dtype, copy=False)

        user_metadata = _json_metadata(metadata)
        target = Path(path)

        if shard_size_tokens is None:
            if target.suffix != ".npy":
                raise ValueError("Single-file corpora must use a path ending in '.npy'.")
            cls._save_single(array, target, user_metadata, overwrite)
        else:
            if not isinstance(shard_size_tokens, (int, np.integer)) or shard_size_tokens <= 0:
                raise ValueError("shard_size_tokens must be > 0.")
            if target.suffix:
                raise ValueError("Sharded corpora must use a directory path without a suffix.")
            cls._save_sharded(array, target, int(shard_size_tokens), user_metadata, overwrite)

        return cls.open(target)

    @classmethod
    def open(cls, path: str | Path) -> "TokenCorpus":
        """Open one ``.npy`` corpus or a manifest-backed corpus directory."""
        target = Path(path)
        if target.is_file():
            if target.suffix != ".npy":
                raise ValueError(f"Token corpus files must end in '.npy': {target}")
            return cls._open_single(target)

        if target.is_dir():
            return cls._open_sharded(target)

        raise FileNotFoundError(f"Token corpus does not exist: {target}")

    @classmethod
    def _save_single(
        cls,
        array: np.ndarray,
        path: Path,
        metadata: dict[str, Any],
        overwrite: bool,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path = _single_metadata_path(path)
        existing_paths = (path, metadata_path)
        if not overwrite and any(existing_path.exists() for existing_path in existing_paths):
            raise FileExistsError(f"Token corpus already exists: {path}")

        _atomic_save_npy(path, array)
        if metadata:
            _atomic_write_json(
                metadata_path,
                {
                    "format_version": _FORMAT_VERSION,
                    "layout": "single",
                    "dtype": array.dtype.name,
                    "num_tokens": int(array.size),
                    "metadata": metadata,
                },
            )
        elif metadata_path.exists():
            metadata_path.unlink()

    @classmethod
    def _save_sharded(
        cls,
        array: np.ndarray,
        path: Path,
        shard_size_tokens: int,
        metadata: dict[str, Any],
        overwrite: bool,
    ) -> None:
        if path.exists() and not path.is_dir():
            raise ValueError(f"Sharded corpus path must be a directory: {path}")
        if path.exists() and not overwrite:
            raise FileExistsError(f"Token corpus already exists: {path}")

        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_directory = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        backup_directory = path.with_name(f".{path.name}.{uuid.uuid4().hex}.backup")

        try:
            temporary_directory.mkdir()
            shards: list[dict[str, Any]] = []
            for shard_index, start in enumerate(range(0, array.size, shard_size_tokens)):
                shard = array[start : start + shard_size_tokens]
                filename = f"shard_{shard_index:05d}.npy"
                np.save(temporary_directory / filename, shard, allow_pickle=False)
                shards.append({"file": filename, "num_tokens": int(shard.size)})

            with (temporary_directory / _MANIFEST_NAME).open("w", encoding="utf-8", newline="\n") as file:
                json.dump(
                    {
                        "format_version": _FORMAT_VERSION,
                        "layout": "sharded",
                        "dtype": array.dtype.name,
                        "num_tokens": int(array.size),
                        "shards": shards,
                        "metadata": metadata,
                    },
                    file,
                    indent=2,
                    sort_keys=True,
                )
                file.write("\n")

            if path.exists():
                path.rename(backup_directory)
            temporary_directory.rename(path)
            if backup_directory.exists():
                shutil.rmtree(backup_directory)
        except Exception:
            if not path.exists() and backup_directory.exists():
                backup_directory.rename(path)
            raise
        finally:
            if temporary_directory.exists():
                shutil.rmtree(temporary_directory)
            if backup_directory.exists() and path.exists():
                shutil.rmtree(backup_directory)

    @classmethod
    def _open_single(cls, path: Path) -> "TokenCorpus":
        dtype, num_tokens = cls._inspect_shard(path)
        metadata_path = _single_metadata_path(path)
        metadata: dict[str, Any] = {}

        if metadata_path.exists():
            payload = cls._load_json(metadata_path)
            cls._validate_manifest_header(payload, expected_layout="single", source=metadata_path)
            if payload.get("dtype") != dtype.name or payload.get("num_tokens") != num_tokens:
                raise ValueError(f"Single-file metadata does not match corpus file: {path}")
            metadata = cls._manifest_metadata(payload, metadata_path)

        corpus = cls(
            root=path,
            shard_paths=(path,),
            shard_lengths=(num_tokens,),
            dtype=dtype,
            metadata=metadata,
            layout="single",
        )
        return corpus

    @classmethod
    def _open_sharded(cls, path: Path) -> "TokenCorpus":
        manifest_path = path / _MANIFEST_NAME
        if not manifest_path.is_file():
            raise ValueError(
                f"Missing {manifest_path}. Sharded corpora must be created with TokenCorpus.save()."
            )
        manifest = cls._load_json(manifest_path)
        cls._validate_manifest_header(manifest, expected_layout="sharded", source=manifest_path)
        metadata = cls._manifest_metadata(manifest, manifest_path)
        expected_dtype = np.dtype(manifest.get("dtype"))
        entries = manifest.get("shards")
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"{manifest_path} must contain a non-empty 'shards' list.")

        shard_paths: list[Path] = []
        shard_lengths: list[int] = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid shard entry in {manifest_path}.")
            filename = entry.get("file")
            num_tokens = entry.get("num_tokens")
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise ValueError(f"Shard filenames in {manifest_path} must be plain filenames.")
            if not isinstance(num_tokens, int) or num_tokens <= 0:
                raise ValueError(f"Shard lengths in {manifest_path} must be positive integers.")

            shard_path = path / filename
            shard_dtype, shard_length = cls._inspect_shard(shard_path)
            if shard_dtype != expected_dtype or shard_length != num_tokens:
                raise ValueError(f"Shard metadata does not match file: {shard_path}")

            shard_paths.append(shard_path)
            shard_lengths.append(num_tokens)

        if sum(shard_lengths) != manifest.get("num_tokens"):
            raise ValueError(f"Shard lengths do not add up to num_tokens in {manifest_path}.")

        corpus = cls(
            root=path,
            shard_paths=tuple(shard_paths),
            shard_lengths=tuple(shard_lengths),
            dtype=expected_dtype,
            metadata=metadata,
            layout="sharded",
        )
        return corpus

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any]:
        try:
            with path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON: {path}") from error

        if not isinstance(payload, dict):
            raise ValueError(f"JSON object expected in {path}.")
        return payload

    @staticmethod
    def _validate_manifest_header(payload: dict[str, Any], *, expected_layout: str, source: Path) -> None:
        if payload.get("format_version") != _FORMAT_VERSION:
            raise ValueError(f"Unsupported corpus format in {source}.")
        if payload.get("layout") != expected_layout:
            raise ValueError(f"Expected a {expected_layout} corpus manifest: {source}")
        if not isinstance(payload.get("num_tokens"), int) or payload["num_tokens"] <= 0:
            raise ValueError(f"num_tokens must be a positive integer in {source}.")
        try:
            dtype = np.dtype(payload.get("dtype"))
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid dtype in {source}.") from error
        if dtype.kind not in "iu":
            raise ValueError(f"Corpus dtype must be an integer dtype in {source}.")

    @staticmethod
    def _manifest_metadata(payload: dict[str, Any], source: Path) -> dict[str, Any]:
        metadata = payload.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError(f"metadata must be an object in {source}.")
        return metadata

    @staticmethod
    def _load_shard(path: Path) -> np.ndarray:
        if not path.is_file():
            raise FileNotFoundError(f"Missing corpus shard: {path}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        _require_token_array(array, source=str(path))
        return array

    @classmethod
    def _inspect_shard(cls, path: Path) -> tuple[np.dtype, int]:
        """Validate one shard without retaining an mmap in the opening process."""
        array = cls._load_shard(path)
        try:
            return array.dtype, int(array.size)
        finally:
            memory_map = getattr(array, "_mmap", None)
            if memory_map is not None:
                memory_map.close()

    @property
    def num_tokens(self) -> int:
        return self._num_tokens

    @property
    def num_shards(self) -> int:
        return len(self._shard_paths)

    def read(self, start: int, length: int) -> np.ndarray:
        """Read a contiguous global range, transparently crossing shards."""
        if not isinstance(start, (int, np.integer)) or not isinstance(length, (int, np.integer)):
            raise TypeError("start and length must be integers.")
        if start < 0 or length < 0 or start + length > self.num_tokens:
            raise IndexError(
                f"Token range [{start}, {start + length}) is outside corpus length {self.num_tokens}."
            )
        if length == 0:
            return np.empty(0, dtype=self.dtype)

        shards = self._ensure_mapped()
        shard_index = int(np.searchsorted(self._offsets, start, side="right"))
        previous_end = int(self._offsets[shard_index - 1]) if shard_index else 0
        local_start = start - previous_end

        if local_start + length <= self._shard_lengths[shard_index]:
            return shards[shard_index][local_start : local_start + length]

        output = np.empty(length, dtype=self.dtype)
        output_offset = 0
        remaining = length
        while remaining:
            shard = shards[shard_index]
            available = len(shard) - local_start
            take = min(available, remaining)
            output[output_offset : output_offset + take] = shard[local_start : local_start + take]
            output_offset += take
            remaining -= take
            shard_index += 1
            local_start = 0

        return output

    def _ensure_mapped(self) -> tuple[np.ndarray, ...]:
        # DataLoader workers on spawn-based platforms receive a pickled corpus.
        # Reopen memory maps in their own process rather than sharing handles.
        if self._shards is None or self._mapped_pid != os.getpid():
            self._shards = tuple(self._load_shard(path) for path in self._shard_paths)
            self._mapped_pid = os.getpid()
        return self._shards

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_shards"] = None
        state["_mapped_pid"] = None
        return state

    def __repr__(self) -> str:
        return (
            f"TokenCorpus(layout={self.layout!r}, num_tokens={self.num_tokens:,}, "
            f"dtype={self.dtype.name!r}, num_shards={self.num_shards})"
        )


class CausalLMDataset(Dataset):
    """A fixed-length next-token-prediction view over a :class:`TokenCorpus`.

    The public API deliberately remains simple: pass the corpus path and the
    model's context window. The corpus can be a single ``.npy`` file or a
    manifest-backed shard directory.
    """

    def __init__(self, path: str | Path, context_window: int):
        super().__init__()
        if not isinstance(context_window, (int, np.integer)) or context_window <= 0:
            raise ValueError("context_window must be a positive integer.")

        self.path = Path(path)
        self.context_window = int(context_window)
        self.corpus = TokenCorpus.open(self.path)
        self.num_samples = (self.corpus.num_tokens - 1) // self.context_window

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(index, (int, np.integer)) or index < 0 or index >= self.num_samples:
            raise IndexError(f"Index {index} out of range for dataset with {self.num_samples} samples.")

        start = int(index) * self.context_window
        sequence = self.corpus.read(start, self.context_window + 1)

        # A corpus is read-only, while torch.from_numpy must not expose a
        # writable tensor backed by read-only NumPy memory. One explicit int64
        # copy also gives x and y a shared, inexpensive base tensor.
        sequence = torch.from_numpy(np.array(sequence, dtype=np.int64, copy=True))
        return sequence[:-1], sequence[1:]
