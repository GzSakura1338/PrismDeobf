from __future__ import annotations

import struct

from .helpers import MASK64

_CRC32_POLY = 0xEDB88320
_SPLITMIX_MUL = 0xBF58476D1CE4E5B9
_FEISTEL_MUL = 0x45D9F3B
_FEISTEL_GAMMA = 0x9E3779B97F4A7C15


_FNV_OFFSET_BASIS = 0xCBF29CE484222325
_FNV_PRIME = 0x00000100000001B3



def _rotl32(x: int, r: int) -> int:
    x &= 0xFFFFFFFF
    r &= 31
    return ((x << r) | (x >> (32 - r))) & 0xFFFFFFFF if r else x


def _rotl64(x: int, r: int) -> int:
    x &= MASK64
    r &= 63
    return ((x << r) | (x >> (64 - r))) & MASK64 if r else x


def build_crc32_slicing4_tables() -> tuple[int, ...]:
    t = [0] * 1024
    for i in range(256):
        crc = i
        for _ in range(8):
            crc = ((crc >> 1) ^ _CRC32_POLY) if (crc & 1) else (crc >> 1)
        t[i] = crc & 0xFFFFFFFF
    for i in range(256):
        c = t[i]
        for s in range(1, 4):
            c = (t[c & 0xFF] ^ (c >> 8)) & 0xFFFFFFFF
            t[s * 256 + i] = c
    return tuple(t)


def crc32_slicing4(data: bytes | bytearray, offset: int, length: int, tables: tuple[int, ...]) -> int:
    crc = 0xFFFFFFFF
    pos = offset
    end = offset + length
    while pos + 4 <= end:
        word = struct.unpack_from("<I", data, pos)[0] ^ crc
        crc = (
            tables[768 + (word & 0xFF)]
            ^ tables[512 + ((word >> 8) & 0xFF)]
            ^ tables[256 + ((word >> 16) & 0xFF)]
            ^ tables[(word >> 24) & 0xFF]
        )
        pos += 4
    while pos < end:
        crc = ((crc >> 8) ^ tables[(crc ^ data[pos]) & 0xFF]) & 0xFFFFFFFF
        pos += 1
    return (~crc) & 0xFFFFFFFF


def feistel_derive_state(k0: int, k1: int, nonce: int) -> int:
    l = (k0 ^ nonce) & 0xFFFFFFFF
    r = ((k0 >> 32) ^ (k1 >> 32)) & 0xFFFFFFFF
    rk_acc = k1 & MASK64
    for _ in range(16):
        rk = rk_acc & 0xFFFFFFFF
        f = (((r ^ rk) * _FEISTEL_MUL) & 0xFFFFFFFF) ^ _rotl32((r + rk) & 0xFFFFFFFF, 13)
        l, r = r, (l ^ f) & 0xFFFFFFFF
        rk_acc = _rotl64((rk_acc + _FEISTEL_GAMMA) & MASK64, 7)
    return ((l | (r << 32)) ^ k1) & MASK64


def feistel_crypt_inplace(buf: bytearray, offset: int, length: int, k0: int, k1: int, nonce: int) -> None:
    if length <= 0 or offset < 0 or offset + length > len(buf):
        return
    s = feistel_derive_state(k0, k1, nonce)
    gamma = (k0 | 1) & MASK64
    pos = offset
    end = offset + length
    while pos + 8 <= end:
        s = (s + gamma) & MASK64
        z = s
        z ^= z >> 30
        z = (z * _SPLITMIX_MUL) & MASK64
        z ^= z >> 27
        cur = struct.unpack_from("<Q", buf, pos)[0]
        struct.pack_into("<Q", buf, pos, cur ^ z)
        pos += 8
    if pos < end:
        s = (s + gamma) & MASK64
        z = s
        z ^= z >> 30
        z = (z * _SPLITMIX_MUL) & MASK64
        z ^= z >> 27
        sh = 0
        while pos < end:
            buf[pos] ^= (z >> sh) & 0xFF
            pos += 1
            sh += 8


def dec_viat_ascii(buf: bytes | bytearray, offset: int, key32: int, max_len: int = 256) -> str:
    st = key32 & 0xFFFFFFFF
    out = bytearray()
    for i in range(max_len):
        if offset + i >= len(buf):
            break
        ks = (st ^ (st >> 13)) & 0xFF
        ch = buf[offset + i] ^ ks
        st = (((_rotl32(st, 7) * _FEISTEL_MUL) & 0xFFFFFFFF) + 0x9E3779B9) & 0xFFFFFFFF
        if ch == 0:
            break
        out.append(ch)
    return out.decode("ascii", errors="replace")


def fnv1a64(data: bytes | bytearray, offset: int, length: int) -> int:
    h = _FNV_OFFSET_BASIS
    end = min(len(data), offset + length)
    for b in data[offset:end]:
        h ^= b
        h = (h * _FNV_PRIME) & MASK64
    return h


def _chacha20_block(state16: list[int] | tuple[int, ...]) -> bytes:
    x = list(state16)
    for _ in range(10):
        for a, b, c, d in (
            (0, 4, 8, 12),
            (1, 5, 9, 13),
            (2, 6, 10, 14),
            (3, 7, 11, 15),
            (0, 5, 10, 15),
            (1, 6, 11, 12),
            (2, 7, 8, 13),
            (3, 4, 9, 14),
        ):
            x[a] = (x[a] + x[b]) & 0xFFFFFFFF
            x[d] = _rotl32(x[d] ^ x[a], 16)
            x[c] = (x[c] + x[d]) & 0xFFFFFFFF
            x[b] = _rotl32(x[b] ^ x[c], 12)
            x[a] = (x[a] + x[b]) & 0xFFFFFFFF
            x[d] = _rotl32(x[d] ^ x[a], 8)
            x[c] = (x[c] + x[d]) & 0xFFFFFFFF
            x[b] = _rotl32(x[b] ^ x[c], 7)
    return struct.pack("<16I", *(((x[i] + state16[i]) & 0xFFFFFFFF) for i in range(16)))


def _chacha20_stream(
    sigma4: list[int] | tuple[int, ...],
    key8: list[int] | tuple[int, ...],
    nonce3: list[int] | tuple[int, ...],
    counter: int,
    n_bytes: int,
) -> bytes:
    out = bytearray()
    st = list(sigma4) + list(key8) + [counter & 0xFFFFFFFF] + list(nonce3)
    while len(out) < n_bytes:
        out.extend(_chacha20_block(st))
        st[12] = (st[12] + 1) & 0xFFFFFFFF
        if st[12] == 0:
            st[13] = (st[13] + 1) & 0xFFFFFFFF
    return bytes(out[:n_bytes])

