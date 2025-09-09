"""
OpenFHE-backed HEContext for CKKS (drop-in replacement for the toy simulator).

Public API (unchanged):
  - HEContext(…, op_counter=None, preset="balanced" | "fast" | "precise")
  - encode(values) -> Plaintext
  - encrypt(Plaintext) -> Ciphertext
  - decrypt(Ciphertext, length: int | None = None) -> list[float]
  - rotate(ct, shift), rotate_left, rotate_right
  - mul_pt(ct, pt), mul_ct(ct1, ct2), add(ct1, ct2), add_plain(ct, pt)

Rotation convention: positive `shift` rotates LEFT; right by p == left by (N - p) % N.
"""
from __future__ import annotations

from typing import Iterable, Optional, Any
import numpy as np

try:
    from openfhe import CCParamsCKKSRNS, GenCryptoContext, PKESchemeFeature
    print("OpenFHE Python bindings successfully imported.")
except Exception as e:  # pragma: no cover
    raise ImportError(
        "OpenFHE Python bindings are required. Install `openfhe` and ensure it imports."
    ) from e

class Plaintext:
    def __init__(self, inner: Any):
        self.inner = inner

class Ciphertext:
    def __init__(self, inner: Any, length: Optional[int] = None):
        self.inner = inner
        self.length = length

class HEContext:
    def __init__(
        self,
        *,
        preset: str = "balanced",
        op_counter: Optional[Any] = None,
        multiplicative_depth: int | None = None,
        scaling_mod_size: int | None = None,
        batch_size: int | None = None,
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
        slots = batch_size or cfg["slots"]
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
        self.ops = op_counter
        self._keys = cc.KeyGen()
        self._rotations_generated: set[int] = set()
    def _bump(self, what: str):
        oc = self.op_counter
        if oc is None:
            return
        if hasattr(oc, what):
            setattr(oc, what, getattr(oc, what) + 1)
    # Encoding/Decoding
    def encode(self, values: Iterable[float]) -> Plaintext:
        data_list = [float(x) for x in values]
        if len(data_list) < self.nslots:
            data_list = data_list + [0.0] * (self.nslots - len(data_list))
        elif len(data_list) > self.nslots:
            data_list = data_list[: self.nslots]
        pt = self.cc.MakeCKKSPackedPlaintext(data_list)
        return Plaintext(pt)
    def encrypt(self, pt: Plaintext) -> Ciphertext:
        ct = self.cc.Encrypt(self._keys.publicKey, pt.inner)
        return Ciphertext(ct, length=self.nslots)
    def decrypt(self, ct: Ciphertext, length: int | None = None) -> list[float]:
        dec = self.cc.Decrypt(self._keys.secretKey, ct.inner)
        vec = dec.GetRealPackedValue()
        if length is None:
            length = min(len(vec), self.nslots if ct.length is None else ct.length)
        out = list(vec[:length])
        if len(out) < length:
            out += [0.0] * (length - len(out))
        return out
    def _ensure_rotkey(self, shift: int):
        s = shift % self.nslots
        if s == 0 or s in self._rotations_generated:
            return
        self.cc.EvalRotateKeyGen(self._keys.secretKey, [s])
        self._rotations_generated.add(s)
    def rotate(self, ct: Ciphertext, shift: int) -> Ciphertext:
        s = shift % self.nslots
        if s == 0:
            return Ciphertext(ct.inner, length=ct.length)
        self._ensure_rotkey(s)
        out = self.cc.EvalRotate(ct.inner, s)
        self._bump("rotations")
        return Ciphertext(out, length=ct.length)
    def rotate_left(self, ct: Ciphertext, shift: int) -> Ciphertext:
        return self.rotate(ct, shift)
    def rotate_right(self, ct: Ciphertext, shift: int) -> Ciphertext:
        s = (self.nslots - (shift % self.nslots)) % self.nslots
        return self.rotate(ct, s)
    def mul_pt(self, ct: Ciphertext, pt: Plaintext) -> Ciphertext:
        out = self.cc.EvalMult(ct.inner, pt.inner)
        self._bump("mul_pt")
        return Ciphertext(out, length=ct.length)
    def mul_ct(self, ct1: Ciphertext, ct2: Ciphertext) -> Ciphertext:
        out = self.cc.EvalMult(ct1.inner, ct2.inner)
        self._bump("mul_ct")
        return Ciphertext(out, length=min(ct1.length, ct2.length))
    def add(self, ct1: Ciphertext, ct2: Ciphertext) -> Ciphertext:
        out = self.cc.EvalAdd(ct1.inner, ct2.inner)
        self._bump("adds")
        return Ciphertext(out, length=max(ct1.length, ct2.length))
    def add_plain(self, ct: Ciphertext, pt: Plaintext) -> Ciphertext:
        out = self.cc.EvalAdd(ct.inner, pt.inner)
        self._bump("adds")
        return Ciphertext(out, length=ct.length)
