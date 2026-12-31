"""Zero-copy Python frontend for Flint's formally verified Safetensors & GGUF v2/v3 loaders.

Build the native module first:
    flint build --emit py packages/verified_weights/py_api.fl -o verified_weights_native.py

Then open files with zero-copy `mmap` + `memoryview`:
    with open_safetensors("model.safetensors") as f:
        view = f.get_view("weight")
    with open_gguf("model.gguf") as g:
        view = g.get_view("blk.0.attn_q.weight")
"""

from __future__ import annotations

import mmap
from pathlib import Path
from typing import Any

ST_DTYPE_NAMES = {
    1: "BOOL",
    2: "U8",
    3: "I8",
    4: "F8_E5M2",
    5: "F8_E4M3",
    6: "I16",
    7: "U16",
    8: "F16",
    9: "BF16",
    10: "I32",
    11: "U32",
    12: "F32",
    13: "I64",
    14: "U64",
    15: "F64",
    16: "F8_E8M0",
    17: "F8_E4M3FNUZ",
    18: "F6_E2M3",
    19: "F6_E3M2",
    20: "F4",
    21: "C64",
}

GGML_TYPE_NAMES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
    40: "NVFP4",
    41: "Q1_0",
    42: "Q2_0",
    43: "F8_E4M3",
    143: "PTQ1_0",
}


class VerifiedSafeTensorsFile:
    """Zero-copy mmap-backed verified Safetensors reader."""

    def __init__(self, native_mod: Any, buf: memoryview, require_align: bool = False, _mm: Any = None, _fp: Any = None):
        self._mod = native_mod
        self._buf = buf
        self._mm = _mm
        self._fp = _fp
        self._handle = native_mod.vw_st_open(buf, 1 if require_align else 0)
        if not native_mod.vw_st_is_valid(self._handle):
            self.close()
            raise ValueError("safetensors verification failed (malformed header, holes, overlap, overflow, or alignment)")

    def __enter__(self) -> "VerifiedSafeTensorsFile":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_handle", None) is not None:
            self._mod.vw_st_free(self._handle)
            self._handle = None
        if getattr(self, "_buf", None) is not None:
            try:
                self._buf.release()
            except Exception:
                pass
            self._buf = None
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fp", None) is not None:
            self._fp.close()
            self._fp = None

    @property
    def count(self) -> int:
        return int(self._mod.vw_st_count(self._handle))

    @property
    def data_base(self) -> int:
        return int(self._mod.vw_st_data_base(self._handle))

    def get_info(self, name: str | bytes) -> dict[str, Any]:
        key = name.encode("utf-8") if isinstance(name, str) else name
        t = self._mod.vw_st_find(self._handle, key)
        if not t.ok:
            raise KeyError(name)
        dims = [int(x) for x in (t.dim0, t.dim1, t.dim2, t.dim3)[: int(t.ndim)]]
        return {
            "dtype": ST_DTYPE_NAMES.get(int(t.dtype), f"UNKNOWN({t.dtype})"),
            "shape": tuple(dims),
            "abs_start": int(t.abs_start),
            "abs_end": int(t.abs_end),
            "nbytes": int(t.byte_size),
        }

    def get_view(self, name: str | bytes) -> memoryview:
        info = self.get_info(name)
        return self._buf[info["abs_start"] : info["abs_end"]]


class VerifiedGgufFile:
    """Zero-copy mmap-backed verified GGUF v2/v3 reader."""

    def __init__(self, native_mod: Any, buf: memoryview, _mm: Any = None, _fp: Any = None):
        self._mod = native_mod
        self._buf = buf
        self._mm = _mm
        self._fp = _fp
        self._handle = native_mod.vw_gguf_open(buf)
        if not native_mod.vw_gguf_is_valid(self._handle):
            self.close()
            raise ValueError("GGUF verification failed (magic, version, row divisibility, alignment, overlap, or bounds)")

    def __enter__(self) -> "VerifiedGgufFile":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_handle", None) is not None:
            self._mod.vw_gguf_free(self._handle)
            self._handle = None
        if getattr(self, "_buf", None) is not None:
            try:
                self._buf.release()
            except Exception:
                pass
            self._buf = None
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fp", None) is not None:
            self._fp.close()
            self._fp = None

    @property
    def version(self) -> int:
        return int(self._mod.vw_gguf_version(self._handle))

    @property
    def count(self) -> int:
        return int(self._mod.vw_gguf_count(self._handle))

    @property
    def kv_count(self) -> int:
        return int(self._mod.vw_gguf_kv_count(self._handle))

    @property
    def alignment(self) -> int:
        return int(self._mod.vw_gguf_alignment(self._handle))

    @property
    def data_base(self) -> int:
        return int(self._mod.vw_gguf_data_base(self._handle))

    def get_info(self, name: str | bytes) -> dict[str, Any]:
        key = name.encode("utf-8") if isinstance(name, str) else name
        t = self._mod.vw_gguf_find(self._handle, key)
        if not t.ok:
            raise KeyError(name)
        dims = [int(x) for x in (t.dim0, t.dim1, t.dim2, t.dim3)[: int(t.n_dims)]]
        return {
            "ggml_type": GGML_TYPE_NAMES.get(int(t.ggml_type), f"UNKNOWN({t.ggml_type})"),
            "shape": tuple(dims),
            "offset": int(t.offset),
            "abs_start": int(t.abs_start),
            "abs_end": int(t.abs_end),
            "nbytes": int(t.byte_size),
        }

    def get_view(self, name: str | bytes) -> memoryview:
        info = self.get_info(name)
        return self._buf[info["abs_start"] : info["abs_end"]]


def open_safetensors(native_mod: Any, path: str | Path, require_align: bool = False) -> VerifiedSafeTensorsFile:
    fp = open(path, "rb")
    mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    return VerifiedSafeTensorsFile(native_mod, memoryview(mm), require_align=require_align, _mm=mm, _fp=fp)


def open_gguf(native_mod: Any, path: str | Path) -> VerifiedGgufFile:
    fp = open(path, "rb")
    mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    return VerifiedGgufFile(native_mod, memoryview(mm), _mm=mm, _fp=fp)
