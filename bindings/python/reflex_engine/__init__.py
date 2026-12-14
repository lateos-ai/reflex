"""Zero-dependency ctypes bindings for the Reflex C FFI.

Point ``REFLEX_LIBRARY`` at the built ``libreflex_engine.so`` /
``reflex_engine.dll`` (``cargo build --release`` produces both it and the
``reflex`` binary), or let the loader search the usual names.

    from reflex_engine import Model

    with Model.load("Qwen3-0.6B-Q4_K_M.gguf") as model:
        token_ids, text = model.generate("Once upon a time", max_new_tokens=8)
        scores = model.system1("The answer is", [" yes", " no"])

These are synchronous ctypes calls: a model handle must not be used from two\nthreads at once (the C contract says the same). The engine itself is\nsingle-request, ``batch_size`` 1, by design.
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

__all__ = [
    "Model",
    "ReflexError",
    "ERROR_CODES",
    "GenerateResult",
    "System1Candidate",
    "System1Result",
    "EmbedResult",
    "load_library",
]

# Mirrors `ReflexErrorCode` in include/reflex_engine.h. Values are stable.
ERROR_CODES = {
    0: "ok",
    1: "gguf",
    2: "unsupported_architecture",
    3: "cuda",
    4: "cublas",
    5: "out_of_memory",
    6: "tokenizer",
    7: "context_overflow",
    8: "kv_cache",
    9: "lora",
    10: "io",
    11: "invalid_input",
    12: "other",
    13: "panic",
    14: "grammar_dead_end",
}


class ReflexError(RuntimeError):
    """A failing ``reflex_*`` call, carrying the stable error category."""

    def __init__(self, message: str, code: int = 0):
        super().__init__(message)
        self.code = code
        self.kind = ERROR_CODES.get(code, f"unknown({code})")


class _GenerateResult(ctypes.Structure):
    _fields_ = [
        ("token_ids", ctypes.POINTER(ctypes.c_uint32)),
        ("num_tokens", ctypes.c_size_t),
        ("text", ctypes.c_char_p),
    ]


class _System1Candidate(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char_p),
        ("token_ids", ctypes.POINTER(ctypes.c_uint32)),
        ("num_token_ids", ctypes.c_size_t),
        ("score", ctypes.c_float),
        ("probability", ctypes.c_float),
    ]


class _System1Result(ctypes.Structure):
    _fields_ = [
        ("candidates", ctypes.POINTER(_System1Candidate)),
        ("num_candidates", ctypes.c_size_t),
        ("entropy", ctypes.c_float),
    ]


class _EmbedResult(ctypes.Structure):
    _fields_ = [
        ("values", ctypes.POINTER(ctypes.c_float)),
        ("dims", ctypes.c_size_t),
        ("prompt_tokens", ctypes.c_size_t),
    ]


def load_library(path: Optional[str] = None) -> ctypes.CDLL:
    """Loads the shared library and binds every entry point's signature."""
    candidates = []
    if path:
        candidates.append(path)
    env = os.environ.get("REFLEX_LIBRARY")
    if env:
        candidates.append(env)
    names = (
        ["reflex_engine.dll", "libreflex_engine.dylib", "libreflex_engine.so"]
        if os.name == "nt"
        else ["libreflex_engine.so", "libreflex_engine.dylib", "reflex_engine.dll"]
    )
    candidates.extend(names)
    last: Optional[OSError] = None
    lib = None
    for candidate in candidates:
        try:
            lib = ctypes.CDLL(candidate)
            break
        except OSError as e:
            last = e
    if lib is None:
        raise ReflexError(
            "could not load the Reflex shared library; set REFLEX_LIBRARY to "
            f"libreflex_engine: {last}"
        )

    lib.reflex_last_error.restype = ctypes.c_char_p
    lib.reflex_last_error.argtypes = []
    lib.reflex_last_error_code.restype = ctypes.c_int
    lib.reflex_last_error_code.argtypes = []
    lib.reflex_load.restype = ctypes.c_void_p
    lib.reflex_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.reflex_free.restype = None
    lib.reflex_free.argtypes = [ctypes.c_void_p]
    lib.reflex_generate.restype = ctypes.c_int
    lib.reflex_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_GenerateResult),
    ]
    lib.reflex_free_generate_result.restype = None
    lib.reflex_free_generate_result.argtypes = [ctypes.POINTER(_GenerateResult)]
    lib.reflex_system1_evaluate.restype = ctypes.c_int
    lib.reflex_system1_evaluate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.POINTER(_System1Result),
    ]
    lib.reflex_free_system1_result.restype = None
    lib.reflex_free_system1_result.argtypes = [ctypes.POINTER(_System1Result)]
    lib.reflex_embed.restype = ctypes.c_int
    lib.reflex_embed.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(_EmbedResult),
    ]
    lib.reflex_free_embed_result.restype = None
    lib.reflex_free_embed_result.argtypes = [ctypes.POINTER(_EmbedResult)]
    lib.reflex_save_state.restype = ctypes.c_int
    lib.reflex_save_state.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.reflex_load_state.restype = ctypes.c_int
    lib.reflex_load_state.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    return lib


def _raise_last(lib: ctypes.CDLL, fallback: str) -> None:
    raw = lib.reflex_last_error()
    message = raw.decode("utf-8", "replace") if raw else fallback
    raise ReflexError(message, int(lib.reflex_last_error_code()))


@dataclass(frozen=True)
class GenerateResult:
    token_ids: list
    text: str


@dataclass(frozen=True)
class System1Candidate:
    text: str
    token_ids: list
    score: float
    probability: float


@dataclass(frozen=True)
class System1Result:
    candidates: list
    entropy: float


@dataclass(frozen=True)
class EmbedResult:
    values: list
    prompt_tokens: int


class Model:
    """One loaded model. Free with :meth:`close` or the context manager."""

    def __init__(self, handle: int, lib: ctypes.CDLL):
        self._handle = handle
        self._lib = lib

    @classmethod
    def load(cls, gguf_path: str, lora_path: Optional[str] = None, library: Optional[str] = None) -> "Model":
        lib = load_library(library)
        handle = lib.reflex_load(
            gguf_path.encode("utf-8"),
            lora_path.encode("utf-8") if lora_path else None,
        )
        if not handle:
            _raise_last(lib, "reflex_load failed")
        return cls(handle, lib)

    def __enter__(self) -> "Model":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._handle:
            self._lib.reflex_free(self._handle)
            self._handle = 0

    def _check(self, rc: int, fallback: str) -> None:
        if rc != 0:
            _raise_last(self._lib, fallback)

    def generate(self, prompt: str, max_new_tokens: int = 16) -> GenerateResult:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        out = _GenerateResult()
        self._check(
            self._lib.reflex_generate(
                self._handle, prompt.encode("utf-8"), max_new_tokens, ctypes.byref(out)
            ),
            "reflex_generate failed",
        )
        try:
            ids = [out.token_ids[i] for i in range(out.num_tokens)]
            text = out.text.decode("utf-8", "replace") if out.text else ""
            return GenerateResult(ids, text)
        finally:
            self._lib.reflex_free_generate_result(ctypes.byref(out))

    def system1(
        self,
        prompt: str,
        candidates: Iterable[str],
        temperature: float = 1.0,
    ) -> System1Result:
        texts = [c.encode("utf-8") for c in candidates]
        if not texts:
            raise ValueError("at least one candidate is required")
        array = (ctypes.c_char_p * len(texts))(*texts)
        out = _System1Result()
        self._check(
            self._lib.reflex_system1_evaluate(
                self._handle,
                prompt.encode("utf-8"),
                array,
                len(texts),
                ctypes.c_float(temperature),
                ctypes.byref(out),
            ),
            "reflex_system1_evaluate failed",
        )
        try:
            results = []
            for i in range(out.num_candidates):
                c = out.candidates[i]
                ids = [c.token_ids[j] for j in range(c.num_token_ids)]
                results.append(
                    System1Candidate(
                        c.text.decode("utf-8", "replace") if c.text else "",
                        ids,
                        float(c.score),
                        float(c.probability),
                    )
                )
            return System1Result(results, float(out.entropy))
        finally:
            self._lib.reflex_free_system1_result(ctypes.byref(out))

    def embed(self, text: str) -> EmbedResult:
        out = _EmbedResult()
        self._check(
            self._lib.reflex_embed(self._handle, text.encode("utf-8"), ctypes.byref(out)),
            "reflex_embed failed",
        )
        try:
            return EmbedResult(
                [out.values[i] for i in range(out.dims)], int(out.prompt_tokens)
            )
        finally:
            self._lib.reflex_free_embed_result(ctypes.byref(out))

    def save_state(self, prompt: str, state_path: str) -> None:
        self._check(
            self._lib.reflex_save_state(
                self._handle,
                prompt.encode("utf-8"),
                os.fspath(state_path).encode("utf-8"),
            ),
            "reflex_save_state failed",
        )

    def load_state(self, state_path: str) -> None:
        self._check(
            self._lib.reflex_load_state(
                self._handle, os.fspath(state_path).encode("utf-8")
            ),
            "reflex_load_state failed",
        )

