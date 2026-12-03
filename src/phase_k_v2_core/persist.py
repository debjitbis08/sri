"""PI05: resumable learner checkpoint as raw typed numeric buffers behind a compact binary header.

Layout (little endian):
  header  int64[4]  = (MAGIC, VERSION, n_arrays, total_payload_bytes)
  per array: int64[2 + ndim] = (dtype_code, ndim, *shape) followed by the raw C-order bytes.
No JSON, no pickled objects, no serialized host-language structures.
"""

from __future__ import annotations

import hashlib

import numpy as np

MAGIC = 0x50_4B_30_35  # "PK05"
VERSION = 1
DTYPES = (np.float32, np.float64, np.int64, np.int32, np.int16, np.uint8, np.uint64)


def _code(a: np.ndarray) -> int:
    for i, d in enumerate(DTYPES):
        if a.dtype == np.dtype(d):
            return i
    raise ValueError("unsupported dtype")


def pack(arrays: list[np.ndarray]) -> bytes:
    parts = []
    total = 0
    for a in arrays:
        a = np.ascontiguousarray(a)
        head = np.asarray([_code(a), a.ndim] + list(a.shape), dtype="<i8").tobytes()
        body = a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes()
        parts.append(head)
        parts.append(body)
        total += len(head) + len(body)
    header = np.asarray([MAGIC, VERSION, len(arrays), total], dtype="<i8").tobytes()
    return header + b"".join(parts)


def unpack(blob: bytes) -> list[np.ndarray]:
    h = np.frombuffer(blob[:32], dtype="<i8")
    if int(h[0]) != MAGIC or int(h[1]) != VERSION:
        raise ValueError("not a PI05 checkpoint")
    n = int(h[2])
    off = 32
    out = []
    for _ in range(n):
        code, ndim = (int(x) for x in np.frombuffer(blob[off : off + 16], dtype="<i8"))
        off += 16
        shape = tuple(int(x) for x in np.frombuffer(blob[off : off + 8 * ndim], dtype="<i8"))
        off += 8 * ndim
        dt = np.dtype(DTYPES[code]).newbyteorder("<")
        nbytes = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
        a = np.frombuffer(blob[off : off + nbytes], dtype=dt).reshape(shape).astype(DTYPES[code])
        off += nbytes
        out.append(a.copy())
    return out


def sha256(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()
