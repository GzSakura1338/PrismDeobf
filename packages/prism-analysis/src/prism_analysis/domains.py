from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


def _mask(width: int) -> int:
    return (1 << width) - 1 if width > 0 else 0


def _to_signed(val: int, width: int) -> int:
    if width <= 0:
        return 0
    v = val & _mask(width)
    half = 1 << (width - 1)
    return v - (1 << width) if v & half else v


class ConstDomain:
    domain_id = "const"

    def top(self, _width: int) -> Optional[int]:
        return None

    def bottom(self, _width: int) -> Optional[int]:
        return None

    def constant(self, value: int, width: int) -> Optional[int]:
        return value & _mask(width)

    def join(self, a: Optional[int], b: Optional[int]) -> Optional[int]:
        return a if a == b else None

    def unary(self, op: str, a: Optional[int], width: int = 64) -> Optional[int]:
        if a is None:
            return None
        m = _mask(width)
        if op == "neg":
            return (-a) & m
        if op == "not":
            return (~a) & m
        return None

    def binary(self, op: str, a: Optional[int], b: Optional[int], width: int = 64) -> Optional[int]:
        if a is None or b is None:
            return None
        m = _mask(width)
        if op == "add":
            return (a + b) & m
        if op == "sub":
            return (a - b) & m
        if op == "mul":
            return (a * b) & m
        if op == "and":
            return (a & b) & m
        if op == "or":
            return (a | b) & m
        if op == "xor":
            return (a ^ b) & m
        if op == "shl":
            return (a << (b & (width - 1))) & m
        if op == "lshr":
            return ((a & m) >> (b & (width - 1))) & m
        if op == "ashr":
            return (_to_signed(a, width) >> (b & (width - 1))) & m
        return None

    def as_constant(self, value: Optional[int]) -> Optional[int]:
        return value

    def compare(self, cc: str, a: Optional[int], b: Optional[int], width: int = 64) -> Optional[bool]:
        if a is None or b is None:
            return None
        m = _mask(width)
        ua, ub = a & m, b & m
        sa, sb = _to_signed(ua, width), _to_signed(ub, width)
        return {
            "e": ua == ub, "ne": ua != ub,
            "b": ua < ub, "be": ua <= ub, "a": ua > ub, "ae": ua >= ub,
            "l": sa < sb, "le": sa <= sb, "g": sa > sb, "ge": sa >= sb,
        }.get(cc)


@dataclass(frozen=True, slots=True)
class KnownBitsValue:
    width: int
    zeros: int
    ones: int

    def is_constant(self) -> bool:
        return ((self.zeros | self.ones) & _mask(self.width)) == _mask(self.width)

    def as_constant(self) -> Optional[int]:
        if self.is_constant():
            return self.ones & _mask(self.width)
        return None

    def min_unsigned(self) -> int:
        return self.ones & _mask(self.width)

    def max_unsigned(self) -> int:
        return (~self.zeros) & _mask(self.width)

    def has_conflict(self) -> bool:
        return bool(self.zeros & self.ones & _mask(self.width))


class KnownBitsDomain:
    domain_id = "known_bits"

    def top(self, width: int) -> KnownBitsValue:
        return KnownBitsValue(width, 0, 0)

    def bottom(self, width: int) -> KnownBitsValue:
        m = _mask(width)
        return KnownBitsValue(width, m, m)

    def constant(self, value: int, width: int) -> KnownBitsValue:
        m = _mask(width)
        v = value & m
        return KnownBitsValue(width, (~v) & m, v)

    def join(self, a: KnownBitsValue, b: KnownBitsValue) -> KnownBitsValue:
        w = max(a.width, b.width)
        m = _mask(w)
        return KnownBitsValue(w, (a.zeros & b.zeros) & m, (a.ones & b.ones) & m)

    def trunc(self, a: KnownBitsValue, target_width: int) -> KnownBitsValue:
        m = _mask(target_width)
        return KnownBitsValue(target_width, a.zeros & m, a.ones & m)

    def zext(self, a: KnownBitsValue, target_width: int) -> KnownBitsValue:
        if target_width <= a.width:
            return self.trunc(a, target_width)
        hi = _mask(target_width) ^ _mask(a.width)
        return KnownBitsValue(target_width, (a.zeros & _mask(a.width)) | hi, a.ones & _mask(a.width))

    def sext(self, a: KnownBitsValue, target_width: int) -> KnownBitsValue:
        if target_width <= a.width:
            return self.trunc(a, target_width)
        hi = _mask(target_width) ^ _mask(a.width)
        sign = 1 << (a.width - 1)
        if a.ones & sign:
            return KnownBitsValue(target_width, a.zeros & _mask(a.width), (a.ones & _mask(a.width)) | hi)
        if a.zeros & sign:
            return KnownBitsValue(target_width, (a.zeros & _mask(a.width)) | hi, a.ones & _mask(a.width))
        return KnownBitsValue(target_width, a.zeros & _mask(a.width), a.ones & _mask(a.width))

    def unary(self, op: str, a: KnownBitsValue) -> KnownBitsValue:
        m = _mask(a.width)
        if op == "not":
            return KnownBitsValue(a.width, a.ones & m, a.zeros & m)
        if op == "neg":
            c = a.as_constant()
            if c is not None:
                return self.constant((-c) & m, a.width)
            return self.top(a.width)
        return self.top(a.width)

    def _add(self, a: KnownBitsValue, b: KnownBitsValue) -> KnownBitsValue:
        w = a.width
        m = _mask(w)
        possible_sum = ((a.max_unsigned() + b.max_unsigned()) & m)
        carry_z = ((a.zeros ^ b.zeros) & 0)
        _ = (possible_sum, carry_z)
        z = 0
        o = 0
        c_min = 0
        c_max = 0
        for bit in range(w):
            bm = 1 << bit
            a0 = 1 if (a.ones & bm) else 0
            a1 = 0 if (a.zeros & bm) else 1
            b0 = 1 if (b.ones & bm) else 0
            b1 = 0 if (b.zeros & bm) else 1
            s_min = a0 + b0 + c_min
            s_max = a1 + b1 + c_max
            if s_min == s_max:
                if s_min & 1:
                    o |= bm
                else:
                    z |= bm
            c_min = s_min >> 1
            c_max = s_max >> 1
        return KnownBitsValue(w, z & m, o & m)

    def binary(self, op: str, a: KnownBitsValue, b: KnownBitsValue) -> KnownBitsValue:
        w = a.width
        m = _mask(w)
        ca, cb = a.as_constant(), b.as_constant()
        if ca is not None and cb is not None:
            res = ConstDomain().binary(op, ca, cb, w)
            if res is not None:
                return self.constant(res, w)
        if op == "and":
            return KnownBitsValue(w, (a.zeros | b.zeros) & m, (a.ones & b.ones) & m)
        if op == "or":
            return KnownBitsValue(w, (a.zeros & b.zeros) & m, (a.ones | b.ones) & m)
        if op == "xor":
            z = ((a.zeros & b.zeros) | (a.ones & b.ones)) & m
            o = ((a.zeros & b.ones) | (a.ones & b.zeros)) & m
            return KnownBitsValue(w, z, o)
        if op == "add":
            return self._add(a, b)
        if op == "sub":
            nb = self._add(self.unary("not", b), self.constant(1, w))
            return self._add(a, nb)
        if op == "shl" and cb is not None:
            sh = cb & (w - 1) if w > 0 else 0
            low_zeros = _mask(sh)
            return KnownBitsValue(w, ((a.zeros << sh) | low_zeros) & m, (a.ones << sh) & m)
        if op == "lshr" and cb is not None:
            sh = cb & (w - 1) if w > 0 else 0
            hi_zeros = m ^ _mask(w - sh)
            return KnownBitsValue(w, ((a.zeros >> sh) | hi_zeros) & m, (a.ones >> sh) & m)
        if op == "ashr" and cb is not None:
            sh = cb & (w - 1) if w > 0 else 0
            hi_mask = m ^ _mask(w - sh)
            sign = 1 << (w - 1)
            z = (a.zeros >> sh) | (hi_mask if (a.zeros & sign) else 0)
            o = (a.ones >> sh) | (hi_mask if (a.ones & sign) else 0)
            return KnownBitsValue(w, z & m, o & m)
        return self.top(w)

    def as_constant(self, value: KnownBitsValue) -> Optional[int]:
        return value.as_constant()

    def compare(self, cc: str, a: KnownBitsValue, b: KnownBitsValue) -> Optional[bool]:
        if cc == "e":
            if ((a.ones & b.zeros) | (a.zeros & b.ones)) & _mask(a.width):
                return False
            if a.is_constant() and b.is_constant():
                return a.as_constant() == b.as_constant()
            return None
        if cc == "ne":
            eq = self.compare("e", a, b)
            return None if eq is None else (not eq)
        if cc == "b":
            if a.max_unsigned() < b.min_unsigned():
                return True
            if a.min_unsigned() >= b.max_unsigned():
                return False
            return None
        if cc == "be":
            if a.max_unsigned() <= b.min_unsigned():
                return True
            if a.min_unsigned() > b.max_unsigned():
                return False
            return None
        if cc == "a":
            return self.compare("b", b, a)
        if cc == "ae":
            return self.compare("be", b, a)
        ca, cb = a.as_constant(), b.as_constant()
        if ca is not None and cb is not None:
            return ConstDomain().compare(cc, ca, cb, a.width)
        return None
