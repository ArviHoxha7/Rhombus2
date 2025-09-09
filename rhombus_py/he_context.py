"""
OpenFHE-backed HEContext for CKKS (drop-in replacement for the toy simulator).

Public API:
  - HEContext(..., preset="balanced"|"fast"|"precise", nslots: int|None = None, op_counter=None)
  - encode(values) -> Plaintext
  - encrypt(Plaintext) -> Ciphertext
  - decrypt(Ciphertext, length: int | None = None) -> list[float]
  - rotate(ct, shift), rotate_left, rotate_right
  - mul_pt(ct, pt), mul_ct(ct1, ct2), add(ct1, ct2), add_plain(ct, pt)
  - zero_ciphertext() -> Ciphertext

Rotation: positive shift rotates LEFT; right by p == left by (N - p) % N.
"""
from __future__ import annotations

from typing import Iterable, Optional, Any, Sequence
import numpy as np

try:
    from openfhe import CCParamsCKKSRNS, GenCryptoContext, PKESchemeFeature
except Exception as e:  # pragma: no cover
    raise ImportError(
        "OpenFHE Python bindings are required. Install `openfhe` and ensure it imports."
    ) from e


class Plaintext:
    def __init__(self, inner: Any):
        self.inner = inner


class Ciphertext:
    """
    OpenFHE ciphertext wrapper with a back-ref to its context so tests
    can read a 'toy-style' debug view via `.data`.
    """
    def __init__(self, inner: Any, length: Optional[int] = None, ctx_ref: "HEContext" | None = None):
        self.inner = inner
        self.length = length
        self._ctx_ref = ctx_ref  # back-reference for debug `.data`

    # ---- Toy compatibility: allow tests to read packed slots as a list ----
    @property
    def data(self) -> list[float]:
        """
        Debug/decrypted view of the slots, to preserve toy API used by tests.
        Uses the attached context to decrypt. If no context is bound and
        inner is a plain list/array (legacy toy path), return it directly.
        """
        if self._ctx_ref is None:
            # --- NEW: legacy support when inner is just a Python sequence ---
            from numpy import ndarray  # local import to avoid hard dep
            if isinstance(self.inner, (list, tuple, ndarray)):
                return list(self.inner)
            # otherwise we can't decrypt without a context:
            raise AttributeError("No context bound; cannot provide debug `.data`")

        length = self.length if self.length is not None else self._ctx_ref.nslots
        return self._ctx_ref.decrypt(self, length=length)


class HEContext:
    def __init__(
        self,
        *,
        preset: str = "balanced",
        op_counter: Optional[Any] = None,
        multiplicative_depth: int | None = None,
        scaling_mod_size: int | None = None,
        batch_size: int | None = None,
        nslots: int | None = None,  # tests pass this; map to OpenFHE batch size
    ):
        preset_cfg = {
            "fast":     dict(depth=3, scale=40, slots=1024),
            "balanced": dict(depth=6, scale=50, slots=2048),
            "precise":  dict(depth=8, scale=59, slots=4096),
        }
        if preset not in preset_cfg:
            raise ValueError("Unknown preset. Use: fast | balanced | precise")
        cfg = preset_cfg[preset]
        depth = multiplicative_depth or cfg["depth"]
        scale = scaling_mod_size or cfg["scale"]
        slots = nslots or batch_size or cfg["slots"]
        if slots <= 0 or (slots & (slots - 1)) != 0:
            raise ValueError(f"Batch size / nslots must be a positive power of two (got {slots})")

        params = CCParamsCKKSRNS()
        params.SetMultiplicativeDepth(depth)
        params.SetScalingModSize(scale)
        params.SetBatchSize(slots)

        cc = GenCryptoContext(params)
        cc.Enable(PKESchemeFeature.PKE)
        cc.Enable(PKESchemeFeature.KEYSWITCH)
        cc.Enable(PKESchemeFeature.LEVELEDSHE)

        self.cc = cc
        self.nslots = slots
        self.op_counter = op_counter
        self.ops = op_counter  # alias some callers use

        # Generate public/secret key pair
        self._keys = cc.KeyGen()
        # For ciphertext-ciphertext multiplication (mul_ct) we need
        # relinearization keys. Without these EvalMult will throw if
        # EvalMultKeyGen has not been called. Generate once here using the
        # secret key.  This ensures mul_ct works out-of-the-box for naive
        # homomorphic pipelines.
        cc.EvalMultKeyGen(self._keys.secretKey)

        # Track which rotation keys have been generated. Rotation
        # keys are generated lazily on demand for a given shift.
        self._rotations_generated: set[int] = set()

    # -------------------- Op counting helper --------------------
    def _bump(self, what: str):
        oc = self.op_counter
        if oc is None:
            return
        if hasattr(oc, what):
            setattr(oc, what, getattr(oc, what) + 1)

    # -------------------- Helpers for toy-compat --------------------
    def _is_seq(self, x: Any) -> bool:
        return isinstance(x, (list, tuple, np.ndarray))

    def _ensure_len(self, data: list[float]) -> list[float]:
        # pad/truncate to nslots
        if len(data) < self.nslots:
            return data + [0.0] * (self.nslots - len(data))
        elif len(data) > self.nslots:
            return data[: self.nslots]
        return data

    def _as_ct(self, x: Any) -> Ciphertext:
        """
        Accept either a Ciphertext (preferably created by this context) or a raw
        sequence of floats (toy-style). If it's a sequence, encode+encrypt it.
        Also handle the legacy case where Ciphertext.inner is a Python list.
        """
        # Case 1: already a Ciphertext wrapper
        if isinstance(x, Ciphertext):
            # Legacy toy shim: if inner is a plain sequence, wrap now.
            if isinstance(x.inner, (list, tuple, np.ndarray)):
                data = self._ensure_len([float(y) for y in x.inner])
                pt = self.cc.MakeCKKSPackedPlaintext(data)
                ct = self.cc.Encrypt(self._keys.publicKey, pt)
                return Ciphertext(ct, length=x.length or self.nslots, ctx_ref=self)
            # Otherwise assume it's a real OpenFHE ciphertext handle
            if x._ctx_ref is None:
                x._ctx_ref = self
            return x

        # Case 2: raw sequence (list/tuple/ndarray) passed directly
        if isinstance(x, (list, tuple, np.ndarray)):
            data = self._ensure_len([float(y) for y in x])
            pt = self.cc.MakeCKKSPackedPlaintext(data)
            ct = self.cc.Encrypt(self._keys.publicKey, pt)
            return Ciphertext(ct, length=self.nslots, ctx_ref=self)

        raise TypeError(f"Expected Ciphertext or sequence of floats, got {type(x)}")

    # -------------------- Encoding/Decoding/Encrypt/Decrypt --------------------
    def encode(self, values: Iterable[float]) -> Plaintext:
        data_list = self._ensure_len([float(x) for x in values])
        pt = self.cc.MakeCKKSPackedPlaintext(data_list)
        return Plaintext(pt)

    def encrypt(self, pt: Plaintext) -> Ciphertext:
        ct = self.cc.Encrypt(self._keys.publicKey, pt.inner)
        return Ciphertext(ct, length=self.nslots, ctx_ref=self)

    def decrypt(self, ct: Ciphertext, length: int | None = None) -> list[float]:
        dec = self.cc.Decrypt(self._keys.secretKey, self._as_ct(ct).inner)
        vec = dec.GetRealPackedValue()
        if length is None:
            length = min(len(vec), self.nslots if ct.length is None else ct.length)
        out = list(vec[:length])
        if len(out) < length:
            out += [0.0] * (length - len(out))
        return out

    def zero_ciphertext(self) -> Ciphertext:
        """Convenience: an encrypted all-zero vector of length nslots."""
        zeros = [0.0] * self.nslots
        return self.encrypt(self.encode(zeros))

    # -------------------- Homomorphic primitives --------------------
    def _ensure_rotkey(self, shift: int):
        s = shift % self.nslots
        if s == 0 or s in self._rotations_generated:
            return
        self.cc.EvalRotateKeyGen(self._keys.secretKey, [s])
        self._rotations_generated.add(s)

    def rotate(self, ct: Ciphertext | Sequence[float], shift: int) -> Ciphertext:
        base = self._as_ct(ct)
        s = shift % self.nslots
        if s == 0:
            return Ciphertext(base.inner, length=base.length, ctx_ref=self)
        self._ensure_rotkey(s)
        out = self.cc.EvalRotate(base.inner, s)
        self._bump("rotations")
        return Ciphertext(out, length=base.length, ctx_ref=self)

    def rotate_left(self, ct: Ciphertext | Sequence[float], shift: int) -> Ciphertext:
        return self.rotate(ct, shift)

    def rotate_right(self, ct: Ciphertext | Sequence[float], shift: int) -> Ciphertext:
        s = (self.nslots - (shift % self.nslots)) % self.nslots
        return self.rotate(ct, s)

    def mul_pt(self, ct: Ciphertext | Sequence[float], pt: Plaintext) -> Ciphertext:
        base = self._as_ct(ct)
        out = self.cc.EvalMult(base.inner, pt.inner)  # ct * pt
        self._bump("mul_pt")
        return Ciphertext(out, length=base.length, ctx_ref=self)

    def mul_ct(self, ct1: Ciphertext | Sequence[float], ct2: Ciphertext | Sequence[float]) -> Ciphertext:
        a = self._as_ct(ct1)
        b = self._as_ct(ct2)
        out = self.cc.EvalMult(a.inner, b.inner)
        self._bump("mul_ct")
        # conservative length
        return Ciphertext(out, length=min(a.length, b.length), ctx_ref=self)

    def add(self, ct1: Ciphertext | Sequence[float], ct2: Ciphertext | Sequence[float]) -> Ciphertext:
        a = self._as_ct(ct1)
        b = self._as_ct(ct2)
        out = self.cc.EvalAdd(a.inner, b.inner)
        self._bump("adds")
        return Ciphertext(out, length=max(a.length, b.length), ctx_ref=self)

    def add_plain(self, ct: Ciphertext | Sequence[float], pt: Plaintext) -> Ciphertext:
        base = self._as_ct(ct)
        out = self.cc.EvalAdd(base.inner, pt.inner)
        self._bump("adds")
        return Ciphertext(out, length=base.length, ctx_ref=self)

