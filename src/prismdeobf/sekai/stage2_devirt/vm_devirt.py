from __future__ import annotations

from dataclasses import dataclass, field
import re
import struct
from typing import Optional

import capstone

from ..config import DEFAULT_SEKAI_LAYOUT, SekaiImageLayout

IMAGE_BASE = DEFAULT_SEKAI_LAYOUT.image_base
MASK64 = (1 << 64) - 1
VM_BASES = list(DEFAULT_SEKAI_LAYOUT.vm_bases)
CC_NAMES = ("o", "no", "b", "ae", "e", "ne", "be", "a", "s", "ns", "p", "np", "l", "ge", "le", "g")
_RIP_RE = re.compile(r"\[rip ([+-]) (0x[0-9a-fA-F]+|[0-9]+)\]")
_XOR_KEY_RE = re.compile(r"^xor al, (0x[0-9a-fA-F]+|[0-9]+)$")


def rol64(x: int, r: int) -> int:
    r &= 63
    return ((x << r) | (x >> (64 - r))) & MASK64 if r else (x & MASK64)


def ror64(x: int, r: int) -> int:
    r &= 63
    return ((x >> r) | (x << (64 - r))) & MASK64 if r else (x & MASK64)


def parse_rip_target(ins) -> Optional[int]:
    m = _RIP_RE.search(ins.op_str)
    if not m:
        return None
    disp = int(m.group(2), 0)
    return ins.address + ins.size + (disp if m.group(1) == "+" else -disp)


@dataclass(slots=True)
class HandlerSpec:
    op: int
    va: int
    body_va: int
    kind: str
    meta: dict[str, object] = field(default_factory=dict)
    raw_insns: tuple[str, ...] = ()


@dataclass(slots=True)
class VmSpec:
    vm_index: int
    base_va: int
    u8_mul: int
    u8_add: int
    disp_va: int
    disp_hi: int
    tbl_va: int
    key_va: int
    key_val: int
    rol_c: int
    sub_c: int
    ror_c: int
    mul_c: int
    xor_c: int
    gpr_map: dict[int, str]
    xmm_map: dict[int, str]
    rsp_off: int
    flags_off: int
    image_base: int = IMAGE_BASE
    runtime_locked: bool = True
    u16_va: int = 0
    u32_va: int = 0
    u64_va: int = 0
    handlers: dict[int, HandlerSpec] = field(default_factory=dict)

    def decode_handler_va(self, op: int, dump: bytes) -> int:
        q = struct.unpack_from("<Q", dump, self.tbl_va - self.image_base + op * 8)[0]
        if self.runtime_locked:
            a = q ^ rol64(self.key_val, self.rol_c)
        else:
            a = q
        a = (a - self.sub_c) & MASK64
        a = ror64(a, self.ror_c)
        a = (a * self.mul_c) & MASK64
        a ^= a >> 32
        if self.runtime_locked:
            a ^= self.key_val
        a ^= self.xor_c
        a ^= (op * 0x9E3779B97F4A7C15) & MASK64
        return (a + self.image_base) & MASK64

    def reg_name(self, off: int) -> str:
        if off in self.gpr_map:
            return self.gpr_map[off]
        if off in self.xmm_map:
            return self.xmm_map[off]
        return f"slot_{off:#x}"


class DisasmCache:
    """按地址缓存单条 Capstone 反汇编结果，避免热循环重复切片与创建生成器。"""

    def __init__(self, cs: capstone.Cs, dump: bytes, image_base: int) -> None:
        self._cs = cs
        self._dump = dump
        self._image_base = image_base
        self._cache: dict[int, object] = {}

    def one(self, va: int, window: int = 15):
        if va in self._cache:
            return self._cache[va]
        off = va - self._image_base
        if not (0 <= off < len(self._dump)):
            self._cache[va] = None
            return None
        ins = next(self._cs.disasm(self._dump[off : off + window], va), None)
        self._cache[va] = ins
        return ins


def _disasm_one_cached(cs: capstone.Cs, dump: bytes, va: int, image_base: int, window: int = 15, cache: object = None):
    if cache is not None:
        return cache.one(va, window)  # type: ignore[attr-defined]
    off = va - image_base
    if not (0 <= off < len(dump)):
        return None
    return next(cs.disasm(dump[off : off + window], va), None)


def _follow_stub_insns(
    cs: capstone.Cs,
    dump: bytes,
    stub_va: int,
    image_base: int = IMAGE_BASE,
    limit: int = 450,
    cache: object = None,
) -> list:
    out = []
    cur = stub_va
    prev_mn = ""
    for _ in range(limit):
        off = cur - image_base
        if not (0 <= off < len(dump) - 15):
            break
        ins = _disasm_one_cached(cs, dump, cur, image_base, 15, cache)
        if ins is None or ins.mnemonic == "int3":
            break
        out.append(ins)
        if ins.mnemonic == "jmp" and ins.op_str.startswith("0x"):
            tgt = int(ins.op_str, 0)
            if abs(tgt - ins.address) > 0x1000:
                break
            if tgt > ins.address:
                cur = tgt
                prev_mn = ins.mnemonic
                continue
        if prev_mn == "xor" and ins.mnemonic in ("je", "jz") and ins.op_str.startswith("0x"):
            if len(out) >= 2:
                xp = [p.strip() for p in out[-2].op_str.split(",")]
                if len(xp) == 2 and xp[0] == xp[1]:
                    cur = int(ins.op_str, 0)
                    prev_mn = ins.mnemonic
                    continue
        prev_mn = ins.mnemonic
        cur += ins.size
    return out


def _extract_reg_maps_from_stub(
    cs: capstone.Cs,
    dump: bytes,
    stub_va: int,
    image_base: int = IMAGE_BASE,
    cache: object = None,
) -> tuple[dict[int, str], dict[int, str], int]:
    insns = _follow_stub_insns(cs, dump, stub_va, image_base=image_base, cache=cache)
    gpr: dict[int, str] = {}
    xmm: dict[int, str] = {}
    popped = ["rdx", "rcx", "rax", "rflags"]
    pop_idx = 0
    rsp_off = -1
    after_xadd = False
    for idx, ins in enumerate(insns):
        if ins.mnemonic == "lock xadd" or (ins.mnemonic == "shl" and ins.op_str == "rcx, 0xb"):
            after_xadd = True
            continue
        if not after_xadd:
            continue
        if ins.mnemonic == "mov" and ins.op_str == "r12, rdx":
            break
        if ins.mnemonic == "mov" and ins.op_str.startswith("qword ptr [rdx"):
            m = re.match(r"qword ptr \[rdx(?: \+ (0x[0-9a-f]+|[0-9]+))?\], (\w+)", ins.op_str)
            if m:
                off = int(m.group(1), 0) if m.group(1) else 0
                src = m.group(2)
                if off < 0x80:
                    if src == "rcx" and idx > 0 and insns[idx - 1].mnemonic == "pop":
                        name = popped[pop_idx]
                        pop_idx += 1
                        gpr[off] = name
                    elif src == "rsp":
                        gpr[off] = "rsp"
                        rsp_off = off
                    else:
                        gpr[off] = src
        elif ins.mnemonic == "movups" and ins.op_str.startswith("xmmword ptr [rdx"):
            m = re.match(r"xmmword ptr \[rdx(?: \+ (0x[0-9a-f]+|[0-9]+))?\], (xmm\d+)", ins.op_str)
            if m:
                off = int(m.group(1), 0) if m.group(1) else 0
                xmm[off] = m.group(2)
    assert len(gpr) == 16 and len(xmm) == 16 and rsp_off >= 0, (
        f"stub {stub_va:#x} 寄存器映射不完整: gpr={len(gpr)} xmm={len(xmm)} rsp={rsp_off}"
    )
    return gpr, xmm, rsp_off


def _skip_junk_and_collect(
    cs: capstone.Cs,
    dump: bytes,
    start_va: int,
    disp_lo: int,
    disp_hi: int,
    read_u8_va: int,
    image_base: int = IMAGE_BASE,
    cache: object = None,
) -> tuple[int, list]:
    cur = start_va
    for _ in range(300):
        off = cur - image_base
        if not (0 <= off < len(dump) - 15):
            return cur, []
        ins = _disasm_one_cached(cs, dump, cur, image_base, 15, cache)
        if ins is None:
            return cur, []
        if ins.mnemonic == "jmp" and ins.op_str.startswith("0x"):
            tgt = int(ins.op_str, 0)
            if disp_lo <= tgt <= disp_hi:
                return cur, []
            cur = tgt
            continue
        if ins.mnemonic == "pushfq":
            depth = 1
            cur += ins.size
            zf_one = False
            for _j in range(250):
                ins2 = _disasm_one_cached(cs, dump, cur, image_base, 15, cache)
                if ins2 is None:
                    break
                if ins2.mnemonic == "pushfq":
                    depth += 1
                    cur += ins2.size
                    continue
                if ins2.mnemonic == "popfq":
                    depth -= 1
                    cur += ins2.size
                    if depth == 0:
                        break
                    continue
                if ins2.mnemonic == "jmp" and ins2.op_str.startswith("0x"):
                    cur = int(ins2.op_str, 0)
                    continue
                if zf_one and ins2.mnemonic in ("je", "jz") and ins2.op_str.startswith("0x"):
                    cur = int(ins2.op_str, 0)
                    continue
                if ins2.mnemonic in ("xor", "sub"):
                    parts = [p.strip() for p in ins2.op_str.split(",")]
                    zf_one = len(parts) == 2 and parts[0] == parts[1]
                elif ins2.mnemonic in ("push", "pop", "lea", "mov", "movabs", "bswap", "not"):
                    pass
                else:
                    zf_one = False
                cur += ins2.size
            continue
        if ins.mnemonic == "push" and ins.op_str in ("r8", "r9", "r10", "r11", "rax", "rcx", "rdx", "rsi", "rdi"):
            reg = ins.op_str
            probe = cur + ins.size
            found_ud2_after = None
            for _p in range(48):
                pi = _disasm_one_cached(cs, dump, probe, image_base, 15, cache)
                if pi is None:
                    break
                if pi.mnemonic == "pop" and pi.op_str == reg:
                    ni = _disasm_one_cached(cs, dump, probe + pi.size, image_base, 8, cache)
                    if ni is not None and ni.mnemonic == "ud2":
                        found_ud2_after = probe + pi.size + ni.size
                    break
                if pi.mnemonic in ("ret", "jmp", "call", "ud2"):
                    break
                probe += pi.size
            if found_ud2_after is not None:
                cur = found_ud2_after
                continue
        break

    body_va = cur
    out = []
    for _ in range(120):
        off = cur - image_base
        if not (0 <= off < len(dump) - 15):
            break
        ins = _disasm_one_cached(cs, dump, cur, image_base, 15, cache)
        if ins is None:
            break
        if ins.mnemonic == "jmp" and ins.op_str.startswith("0x"):
            tgt = int(ins.op_str, 0)
            if disp_lo <= tgt <= disp_hi:
                break
            cur = tgt
            continue
        if ins.mnemonic == "call" and ins.op_str == hex(read_u8_va):
            nxt = list(cs.disasm(dump[off : off + 24], cur))[:3]
            if len(nxt) >= 3 and nxt[1].op_str == "rcx, rax" and nxt[2].mnemonic == "lea":
                break
        if ins.mnemonic == "pushfq":
            break
        out.append(ins)
        if ins.mnemonic == "ret" or (ins.mnemonic == "jmp" and not ins.op_str.startswith("0x")):
            break
        if ins.mnemonic == "pause":
            break
        cur += ins.size
    return body_va, out


def _read_bsr_table(
    cs: capstone.Cs,
    dump: bytes,
    lea_ins,
    n_slots: int,
    stride: int = 16,
    image_base: int = IMAGE_BASE,
    cache: object = None,
) -> list[str]:
    base = parse_rip_target(lea_ins)
    if base is None:
        return []
    out = []
    for idx in range(n_slots):
        va = base + idx * stride
        ins = _disasm_one_cached(cs, dump, va, image_base, stride, cache)
        if ins is None:
            out.append("?")
            continue
        if ins.mnemonic == "movzx" and ins.size < stride:
            ins2 = _disasm_one_cached(cs, dump, va + ins.size, image_base, stride - ins.size, cache)
            if ins2 is not None and ins2.mnemonic == "popcnt":
                out.append(f"{ins2.mnemonic} {ins2.op_str}")
                continue
        out.append(f"{ins.mnemonic} {ins.op_str}")
    return out


def _read_cmp_chain_ops(
    cs: capstone.Cs,
    dump: bytes,
    insns: list,
    image_base: int = IMAGE_BASE,
    cache: object = None,
) -> dict[int, str]:
    ops: dict[int, str] = {}
    start = next(
        (i for i, ins in enumerate(insns) if ins.mnemonic == "cmp" and ins.op_str.startswith(("r9d, ", "ecx, "))),
        -1,
    )
    if start < 0:
        return ops
    cur = insns[start].address
    for _ in range(16):
        pi = _disasm_one_cached(cs, dump, cur, image_base, 15, cache)
        if pi is None or (pi.mnemonic == "mov" and pi.op_str.startswith("qword ptr [r12")):
            break
        if pi.mnemonic == "cmp" and pi.op_str.startswith(("r9d, ", "ecx, ")):
            val = int(pi.op_str.split(", ")[1], 0)
            p_jne = _disasm_one_cached(cs, dump, cur + pi.size, image_base, 15, cache)
            if p_jne is None or p_jne.mnemonic != "jne":
                break
            body_cur = cur + pi.size + p_jne.size
            parts: list[str] = []
            for _b in range(4):
                bi = _disasm_one_cached(cs, dump, body_cur, image_base, 15, cache)
                if bi is None or bi.mnemonic in ("pushfq", "jmp") or bi.op_str.startswith("qword ptr [r12"):
                    break
                parts.append(f"{bi.mnemonic} {bi.op_str}")
                body_cur += bi.size
            if parts:
                ops[val] = "; ".join(parts)
            cur = int(p_jne.op_str, 0)
            continue
        parts = []
        body_cur = cur
        for _b in range(4):
            bi = _disasm_one_cached(cs, dump, body_cur, image_base, 15, cache)
            if bi is None or bi.mnemonic in ("pushfq", "jmp") or bi.op_str.startswith("qword ptr [r12"):
                break
            parts.append(f"{bi.mnemonic} {bi.op_str}")
            body_cur += bi.size
        if parts:
            ops[-1] = "; ".join(parts)
        break
    return ops


def _classify_handler(
    cs: capstone.Cs,
    dump: bytes,
    vm: VmSpec,
    op: int,
    hva: int,
    cache: object = None,
) -> HandlerSpec:
    ib = vm.image_base
    body_va, insns = _skip_junk_and_collect(cs, dump, hva, vm.disp_va, vm.disp_hi, vm.base_va, image_base=ib, cache=cache)
    raw = tuple(f"{i.mnemonic} {i.op_str}" for i in insns)
    joined = " ; ".join(raw)
    u8_hex = hex(vm.base_va)
    u16_hex = hex(vm.u16_va if vm.u16_va else vm.base_va + 0x40)
    u32_hex = hex(vm.u32_va if vm.u32_va else vm.base_va + 0x57)
    u64_hex = hex(vm.u64_va if vm.u64_va else vm.base_va + 0x6E)

    if not insns:
        return HandlerSpec(op, hva, body_va, "NOP", {}, raw)

    if raw[-1] == "ud2 " or raw[-1].startswith("ud2") or (len(raw) <= 6 and any(r.startswith("ud2") for r in raw)):
        return HandlerSpec(op, hva, body_va, "TRAP_DECOY", {}, raw)

    if raw[0] == "mov rax, qword ptr [r13]" and "imul r14, r10" in joined:
        mul_c = int(next(i.op_str.split(", ")[1] for i in insns if i.mnemonic == "movabs" and i.op_str.startswith("r10, ")), 0)
        rol_c = int(next(i.op_str.split(", ")[1] for i in insns if i.mnemonic == "rol" and i.op_str.startswith("r14, ")), 0)
        return HandlerSpec(op, hva, body_va, "RESEED_R14", {"mul_c": mul_c, "rol_c": rol_c}, raw)

    if raw[0] == "mov eax, dword ptr [r13]" and "add r13, rsi" in joined:
        mul_c = int(next(i.op_str.split(", ")[1] for i in insns if i.mnemonic == "movabs" and i.op_str.startswith("r10, ")), 0)
        rol_c = int(next(i.op_str.split(", ")[1] for i in insns if i.mnemonic == "rol" and i.op_str.startswith("r14, ")), 0)
        return HandlerSpec(op, hva, body_va, "JMP", {"mul_c": mul_c, "rol_c": rol_c}, raw)

    if len(insns) > 8 and raw[0] == f"call {u8_hex}" and raw[1] == "and eax, 0xf" and "mov eax, dword ptr [r13]" in joined:
        mul_c = 0
        rol_c = 0
        probe_va = insns[-1].address + insns[-1].size
        for _step in range(120):
            pi = _disasm_one_cached(cs, dump, probe_va, ib, 15, cache)
            if pi is None:
                break
            if pi.mnemonic == "movabs" and pi.op_str.startswith("r10, "):
                mul_c = int(pi.op_str.split(", ")[1], 0)
            elif pi.mnemonic == "rol" and pi.op_str.startswith("r14, "):
                rol_c = int(pi.op_str.split(", ")[1], 0)
                if mul_c:
                    break
            elif pi.mnemonic == "jmp" and pi.op_str.startswith("0x"):
                tgt = int(pi.op_str, 0)
                if vm.disp_va <= tgt <= vm.disp_hi:
                    break
                probe_va = tgt
                continue
            elif pi.mnemonic == "pushfq":
                depth = 1
                probe_va += pi.size
                zf_one = False
                for _j in range(120):
                    p2 = _disasm_one_cached(cs, dump, probe_va, ib, 15, cache)
                    if p2 is None:
                        break
                    if p2.mnemonic == "pushfq":
                        depth += 1
                    elif p2.mnemonic == "popfq":
                        depth -= 1
                        if depth == 0:
                            probe_va += p2.size
                            break
                    elif p2.mnemonic == "jmp" and p2.op_str.startswith("0x"):
                        probe_va = int(p2.op_str, 0)
                        continue
                    elif zf_one and p2.mnemonic in ("je", "jz") and p2.op_str.startswith("0x"):
                        probe_va = int(p2.op_str, 0)
                        continue
                    elif p2.mnemonic in ("xor", "sub"):
                        ps = [p.strip() for p in p2.op_str.split(",")]
                        zf_one = len(ps) == 2 and ps[0] == ps[1]
                    probe_va += p2.size
                continue
            probe_va += pi.size
        return HandlerSpec(op, hva, body_va, "JCC", {"mul_c": mul_c, "rol_c": rol_c}, raw)

    if "movups xmm0, xmmword ptr [r12 +" in joined:
        if raw[0] == f"call {u16_hex}":
            return HandlerSpec(op, hva, body_va, "VM_RET_IMM16", {}, raw)
        return HandlerSpec(op, hva, body_va, "VM_TAIL_JMP", {}, raw)

    if "mov qword ptr [r12 + 0x188], r13" in joined:
        if raw[0] == f"call {u32_hex}":
            if "xchg byte ptr [rip" in joined or "pause" in joined or "jmp qword ptr [rip" in joined:
                return HandlerSpec(op, hva, body_va, "VM_EXEC_THUNK", {}, raw)
            return HandlerSpec(op, hva, body_va, "VM_CALL_VA", {}, raw)
        return HandlerSpec(op, hva, body_va, "VM_CALL_STACK", {}, raw)

    if raw[0] == f"call {u8_hex}" and raw[1] == "and eax, 0xf" and "shl rax, 3" in joined:
        return HandlerSpec(op, hva, body_va, "SETCC", {}, raw)

    if raw[0] == f"call {u8_hex}" and raw[1] == "and eax, 0x1f" and "movq xmm1, rcx" in joined:
        lea_ins = next((i for i in insns if i.mnemonic == "lea" and i.op_str.startswith("r11, [rip")), None)
        tbl = _read_bsr_table(cs, dump, lea_ins, 32, 32, image_base=ib, cache=cache) if lea_ins else []
        return HandlerSpec(op, hva, body_va, "SSE_OP", {"table": tbl}, raw)

    if raw[0] == f"call {u8_hex}" and "and eax, 0xf0" in joined and "add eax, 0x80" in joined:
        km = _XOR_KEY_RE.match(raw[3])
        xk = int(km.group(1), 0) if km else 0
        return HandlerSpec(op, hva, body_va, "XMM_RW", {"xor_key": xk}, raw)

    if len(raw) >= 4 and raw[0] == f"call {u8_hex}" and _XOR_KEY_RE.match(raw[1]) and raw[2] == "and eax, 0x7f":
        km2 = _XOR_KEY_RE.match(raw[1])
        assert km2 is not None
        xk = int(km2.group(1), 0)
        if "mov rax, qword ptr [r12 + rcx]" in joined:
            return HandlerSpec(op, hva, body_va, "PUSH_REG64", {"xor_key": xk}, raw)
        if "mov eax, dword ptr [r12 + rcx]" in joined:
            return HandlerSpec(op, hva, body_va, "PUSH_REG32", {"xor_key": xk}, raw)
        if "movzx eax, word ptr [r12 + rcx]" in joined:
            return HandlerSpec(op, hva, body_va, "PUSH_REG16", {"xor_key": xk}, raw)
        if "movzx eax, byte ptr [r12 + rcx + 1]" in joined:
            return HandlerSpec(op, hva, body_va, "PUSH_REG8_HI", {"xor_key": xk}, raw)
        if "movzx eax, byte ptr [r12 + rcx]" in joined:
            return HandlerSpec(op, hva, body_va, "PUSH_REG8", {"xor_key": xk}, raw)
        if "mov word ptr [r12 + rcx], ax" in joined:
            return HandlerSpec(op, hva, body_va, "POP_REG16", {"xor_key": xk}, raw)
        if "mov byte ptr [r12 + rcx + 1], al" in joined:
            return HandlerSpec(op, hva, body_va, "POP_REG8_HI", {"xor_key": xk}, raw)
        if "mov byte ptr [r12 + rcx], al" in joined:
            return HandlerSpec(op, hva, body_va, "POP_REG8", {"xor_key": xk}, raw)
        if "mov eax, eax" in joined:
            return HandlerSpec(op, hva, body_va, "POP_REG32", {"xor_key": xk}, raw)
        if "mov qword ptr [r12 + rcx], rax" in joined:
            return HandlerSpec(op, hva, body_va, "POP_REG64", {"xor_key": xk}, raw)

    if raw[0] == f"call {u8_hex}" and "movsx rax, al" in joined:
        return HandlerSpec(op, hva, body_va, "PUSH_IMM8", {}, raw)
    if raw[0] == f"call {u16_hex}" and "movsx rax, ax" in joined:
        return HandlerSpec(op, hva, body_va, "PUSH_IMM16", {}, raw)
    if raw[0] == f"call {u32_hex}":
        if "add rax, rbp" in joined:
            return HandlerSpec(op, hva, body_va, "PUSH_VA", {}, raw)
        if "movsxd rax, eax" in joined:
            return HandlerSpec(op, hva, body_va, "PUSH_IMM32", {}, raw)
    if raw[0] == f"call {u64_hex}" and "mov qword ptr [r12 + rbx], rax" in joined:
        return HandlerSpec(op, hva, body_va, "PUSH_IMM64", {}, raw)

    if raw[0] == f"call {u8_hex}" and "shl rax, cl" in joined:
        return HandlerSpec(op, hva, body_va, "SHL_IMM", {}, raw)

    if raw[0] == f"call {u8_hex}" and "mov rcx, rax" in joined and "cmp ecx, 0" in joined:
        sub_ops = _read_cmp_chain_ops(cs, dump, insns, image_base=ib, cache=cache)
        return HandlerSpec(op, hva, body_va, "BSWAP_OP", {"sub_ops": sub_ops}, raw)

    if raw[0] == f"call {u8_hex}" and "mov r9, rax" in joined and "cmp r9d, 2" in joined:
        sub_ops = _read_cmp_chain_ops(cs, dump, insns, image_base=ib, cache=cache)
        return HandlerSpec(op, hva, body_va, "IMUL_OP", {"sub_ops": sub_ops}, raw)

    if "bsr r9d, r9d" in joined:
        lea_ins = next((i for i in insns if i.mnemonic == "lea" and i.op_str.startswith("r11, [rip")), None)
        if re.search(r"mov rdx, qword ptr \[r12(?: \+ (?:0x[0-9a-f]+|[0-9]+))?\]", joined) and "mov rcx, qword ptr [r12 + rbx]" in joined:
            tbl = _read_bsr_table(cs, dump, lea_ins, 16, 16, image_base=ib, cache=cache) if lea_ins else []
            return HandlerSpec(op, hva, body_va, "DIV_MOD", {"table": tbl}, raw)
        if "and r8d, 3" in joined and "dec r9d" in joined:
            if "mov rdx, qword ptr [r12 + rbx]" in joined:
                tbl = _read_bsr_table(cs, dump, lea_ins, 9, 16, image_base=ib, cache=cache) if lea_ins else []
                return HandlerSpec(op, hva, body_va, "ALU_SHIFT_2", {"table": tbl}, raw)
            tbl = _read_bsr_table(cs, dump, lea_ins, 12, 16, image_base=ib, cache=cache) if lea_ins else []
            return HandlerSpec(op, hva, body_va, "ALU_SHIFT_1", {"table": tbl}, raw)
        if "and r8d, 1" in joined and "mov rdx, qword ptr [r12 + rbx]" in joined and "mov rcx, qword ptr [r12 + rbx]" in joined:
            tbl = _read_bsr_table(cs, dump, lea_ins, 6, 16, image_base=ib, cache=cache) if lea_ins else []
            return HandlerSpec(op, hva, body_va, "ALU_3ARG", {"table": tbl}, raw)
        if "mov rdx, qword ptr [r12 + rbx]" in joined:
            tbl = _read_bsr_table(cs, dump, lea_ins, 36, 16, image_base=ib, cache=cache) if lea_ins else []
            return HandlerSpec(op, hva, body_va, "ALU_BIN", {"table": tbl}, raw)
        if "mov rcx, qword ptr [r12 + rbx]" in joined:
            tbl = _read_bsr_table(cs, dump, lea_ins, 20, 16, image_base=ib, cache=cache) if lea_ins else []
            return HandlerSpec(op, hva, body_va, "ALU_CMP", {"table": tbl}, raw)
        if "mov rax, qword ptr [r12 + rbx]" in joined:
            tbl = _read_bsr_table(cs, dump, lea_ins, 16, 16, image_base=ib, cache=cache) if lea_ins else []
            return HandlerSpec(op, hva, body_va, "ALU_UN", {"table": tbl}, raw)

    if raw == ("sub rbx, 8",):
        return HandlerSpec(op, hva, body_va, "DROP", {}, raw)
    if "mov qword ptr [r12 + rbx], rax" in joined and joined.count("add rbx, 8") == 2 and "mov rcx" not in joined:
        return HandlerSpec(op, hva, body_va, "DUP", {}, raw)
    if "mov qword ptr [r12 + rbx], rcx" in joined and "mov qword ptr [r12 + rbx], rax" in joined:
        return HandlerSpec(op, hva, body_va, "SWAP", {}, raw)
    if "add rax, rcx" in joined:
        return HandlerSpec(op, hva, body_va, "ADD64", {}, raw)
    if "and rax, rcx" in joined and "not rax" in joined:
        return HandlerSpec(op, hva, body_va, "NAND", {}, raw)
    if "or rax, rcx" in joined and "not rax" in joined:
        return HandlerSpec(op, hva, body_va, "NOR", {}, raw)
    if "cmovne rax, rdx" in joined:
        return HandlerSpec(op, hva, body_va, "CMOVNE", {}, raw)
    if "mov rax, qword ptr [rcx]" in joined:
        return HandlerSpec(op, hva, body_va, "LOAD64", {}, raw)
    if "movsxd rax, dword ptr [rcx]" in joined:
        return HandlerSpec(op, hva, body_va, "LOAD32S", {}, raw)
    if "mov eax, dword ptr [rcx]" in joined:
        return HandlerSpec(op, hva, body_va, "LOAD32Z", {}, raw)
    if "movsx rax, word ptr [rcx]" in joined:
        return HandlerSpec(op, hva, body_va, "LOAD16S", {}, raw)
    if "movzx eax, word ptr [rcx]" in joined:
        return HandlerSpec(op, hva, body_va, "LOAD16Z", {}, raw)
    if "movsx rax, byte ptr [rcx]" in joined:
        return HandlerSpec(op, hva, body_va, "LOAD8S", {}, raw)
    if "movzx eax, byte ptr [rcx]" in joined:
        return HandlerSpec(op, hva, body_va, "LOAD8Z", {}, raw)
    if "mov qword ptr [rcx], rax" in joined:
        return HandlerSpec(op, hva, body_va, "STORE64", {}, raw)
    if "mov dword ptr [rcx], eax" in joined:
        return HandlerSpec(op, hva, body_va, "STORE32", {}, raw)
    if "mov word ptr [rcx], ax" in joined:
        return HandlerSpec(op, hva, body_va, "STORE16", {}, raw)
    if "mov byte ptr [rcx], al" in joined:
        return HandlerSpec(op, hva, body_va, "STORE8", {}, raw)

    return HandlerSpec(op, hva, body_va, "UNKNOWN", {}, raw)


def extract_vm_specs(
    dump: bytes,
    bindings: list[dict[str, object]],
    *,
    layout: SekaiImageLayout = DEFAULT_SEKAI_LAYOUT,
    executors: Optional[list[object]] = None,
) -> dict[int, VmSpec]:
    cs = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
    ib = layout.image_base
    dcache = DisasmCache(cs, dump, ib)
    vm_bases = tuple(getattr(e, "base_va") for e in executors) if executors else layout.vm_bases
    scan_lo, scan_hi = layout.stub_scan_range

    # 兼容历史 LEGACY_BOOGERV2_LAYOUT（vm_index 从 2 开始）与通用动态布局（vm_index 从 0 开始）
    idx_start = 0
    if not executors and layout.vm_region_bases and len(layout.vm_region_bases) == len(vm_bases) + 2:
        idx_start = 2
    valid_indices = {idx_start + i for i in range(len(vm_bases))}

    vm_stub: dict[int, int] = {}
    bound_indices: set[int] = set()
    reg_map_cache: dict[int, tuple[dict[int, str], dict[int, str], int]] = {}
    for b in bindings:
        vi = int(b.get("vm_index", -1))
        if vi in valid_indices and vi not in vm_stub and b.get("stub_va"):
            vm_stub[vi] = int(str(b["stub_va"]), 16)
            bound_indices.add(vi)
    if len(vm_stub) < len(vm_bases):
        xadd_sig = bytes.fromhex("f00fc105")
        pos = scan_lo
        while pos < scan_hi and len(vm_stub) < len(vm_bases):
            idx = dump.find(xadd_sig, pos, scan_hi)
            if idx == -1:
                break
            va = ib + idx
            for ins in _follow_stub_insns(cs, dump, va, image_base=ib, cache=dcache):
                if ins.mnemonic == "jmp" and ins.op_str.startswith("0x"):
                    tgt = int(ins.op_str, 0)
                    matched_vm = False
                    for i, vb in enumerate(vm_bases, start=idx_start):
                        hi_bound = executors[i - idx_start].disp_hi if executors else (vb + 0x1000)  # type: ignore[attr-defined]
                        if vb <= tgt < hi_bound:
                            matched_vm = True
                            if i not in vm_stub:
                                try:
                                    reg_map_cache[i] = _extract_reg_maps_from_stub(cs, dump, va, image_base=ib, cache=dcache)
                                    vm_stub[i] = va
                                except AssertionError:
                                    pass
                            break
                    if matched_vm:
                        break
            pos = idx + 1

    specs: dict[int, VmSpec] = {}
    for pos_i, vb in enumerate(vm_bases):
        vi = idx_start + pos_i
        if vi not in vm_stub:
            continue
        if executors is not None:
            ex = executors[pos_i]
            u8_mul = int(getattr(ex, "u8_mul"))
            u8_add = int(getattr(ex, "u8_add"))
            u16_va = int(getattr(ex, "u16_va"))
            u32_va = int(getattr(ex, "u32_va"))
            u64_va = int(getattr(ex, "u64_va"))
            disp_va = int(getattr(ex, "disp_va"))
            disp_hi = int(getattr(ex, "disp_hi"))
            tbl_va = int(getattr(ex, "tbl_va"))
            key_va = int(getattr(ex, "key_va"))
            rol_c = int(getattr(ex, "rol_c"))
            sub_c = int(getattr(ex, "sub_c"))
            ror_c = int(getattr(ex, "ror_c"))
            mul_c = int(getattr(ex, "mul_c"))
            xor_c = int(getattr(ex, "xor_c"))
            runtime_locked = bool(getattr(ex, "runtime_locked"))
        else:
            off = vb - ib
            u8_ins = list(cs.disasm(dump[off : off + 0x40], vb))
            u8_mul = next(int(i.op_str.split(", ")[1], 0) for idx, i in enumerate(u8_ins) if i.mnemonic == "movabs" and u8_ins[idx + 1].mnemonic == "imul")
            u8_add = next(int(i.op_str.split(", ")[1], 0) for idx, i in enumerate(u8_ins) if i.mnemonic == "movabs" and u8_ins[idx + 1].mnemonic == "add")
            u16_va = vb + 0x40
            u32_va = vb + 0x57
            u64_va = vb + 0x6E
            disp_va = vb + 0x87
            disp_hi = vb + 0x380
            dins = list(cs.disasm(dump[disp_va - ib : disp_va - ib + 0x90], disp_va))
            tbl_va = key_va = rol_c = sub_c = ror_c = mul_c = xor_c = 0
            for idx, i in enumerate(dins):
                if i.mnemonic == "lea" and i.op_str.startswith("r10, [rip"):
                    tbl_va = parse_rip_target(i) or 0
                elif i.mnemonic == "mov" and i.op_str.startswith("rdx, qword ptr [rip"):
                    key_va = parse_rip_target(i) or 0
                elif i.mnemonic == "rol" and i.op_str.startswith("r10, "):
                    rol_c = int(i.op_str.split(", ")[1], 0)
                elif i.mnemonic == "movabs" and i.op_str.startswith("r10, "):
                    v = int(i.op_str.split(", ")[1], 0)
                    nxt = dins[idx + 1]
                    if nxt.mnemonic == "sub":
                        sub_c = v
                    elif nxt.mnemonic == "imul" and nxt.op_str.startswith("rax,"):
                        mul_c = v
                    elif nxt.mnemonic == "xor" and nxt.op_str.startswith("rax,"):
                        xor_c = v
                elif i.mnemonic == "ror" and i.op_str.startswith("rax, "):
                    ror_c = int(i.op_str.split(", ")[1], 0)
                elif i.mnemonic == "jmp" and i.op_str == "rax":
                    break
            runtime_locked = bool(key_va != 0)
        key_val = struct.unpack_from("<Q", dump, key_va - ib)[0] if (runtime_locked and key_va >= ib) else 0
        if vi in reg_map_cache:
            gpr, xmm, rsp_off = reg_map_cache[vi]
        else:
            try:
                gpr, xmm, rsp_off = _extract_reg_maps_from_stub(cs, dump, vm_stub[vi], image_base=ib, cache=dcache)
            except AssertionError:
                if vi in bound_indices:
                    raise
                continue
        vm = VmSpec(
            vm_index=vi,
            base_va=vb,
            u8_mul=u8_mul,
            u8_add=u8_add,
            disp_va=disp_va,
            disp_hi=disp_hi,
            tbl_va=tbl_va,
            key_va=key_va,
            key_val=key_val,
            rol_c=rol_c,
            sub_c=sub_c,
            ror_c=ror_c,
            mul_c=mul_c,
            xor_c=xor_c,
            gpr_map=gpr,
            xmm_map=xmm,
            rsp_off=rsp_off,
            flags_off=0x180,
            image_base=ib,
            runtime_locked=runtime_locked,
            u16_va=u16_va,
            u32_va=u32_va,
            u64_va=u64_va,
        )
        for op in range(256):
            hva = vm.decode_handler_va(op, dump)
            vm.handlers[op] = _classify_handler(cs, dump, vm, op, hva, cache=dcache)
        specs[vi] = vm
    return specs


class _BcReader:
    def __init__(self, dump: bytes, vm: VmSpec, pc: int, r14: int) -> None:
        self.dump = dump
        self.vm = vm
        self.pc = pc
        self.r14 = r14 & MASK64

    def u8(self) -> int:
        b = self.dump[self.pc - self.vm.image_base]
        self.pc += 1
        r = self.r14
        out = (r ^ (r >> 0x13) ^ b) & 0xFF
        r ^= b
        r = rol64(r, 0xD)
        r = ((r * self.vm.u8_mul) + self.vm.u8_add) & MASK64
        self.r14 = r
        return out

    def u16(self) -> int:
        a = self.u8()
        return a | (self.u8() << 8)

    def u32(self) -> int:
        a = self.u16()
        return a | (self.u16() << 16)

    def u64(self) -> int:
        a = self.u32()
        return a | (self.u32() << 32)

    def raw_u32(self) -> int:
        v = struct.unpack_from("<I", self.dump, self.pc - self.vm.image_base)[0]
        self.pc += 4
        return v

    def raw_u64(self) -> int:
        v = struct.unpack_from("<Q", self.dump, self.pc - self.vm.image_base)[0]
        self.pc += 8
        return v


@dataclass(slots=True)
class VmInsn:
    pc: int
    end_pc: int
    r14_in: int
    r14_out: int
    op: int
    kind: str
    args: tuple[object, ...] = ()
    text: str = ""
    targets: tuple[tuple[int, int], ...] = ()


def _bsr32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v.bit_length() - 1 if v else 0


def decode_one_insn(dump: bytes, vm: VmSpec, pc: int, r14: int) -> VmInsn:
    rd = _BcReader(dump, vm, pc, r14)
    op = rd.u8()
    hs = vm.handlers[op]
    k = hs.kind
    if k in (
        "NOP", "TRAP_DECOY", "DROP", "DUP", "SWAP", "ADD64", "NAND", "NOR", "CMOVNE",
        "LOAD64", "LOAD32S", "LOAD32Z", "LOAD16S", "LOAD16Z", "LOAD8S", "LOAD8Z",
        "STORE64", "STORE32", "STORE16", "STORE8", "VM_RET_STACK", "VM_TAIL_JMP", "VM_CALL_STACK",
    ):
        return VmInsn(pc, rd.pc, r14, rd.r14, op, k, (), k)
    if k == "VM_RET_IMM16":
        n = rd.u16()
        return VmInsn(pc, rd.pc, r14, rd.r14, op, k, (n,), f"VM_RET_IMM16 {n}")
    if k in (
        "PUSH_REG64", "PUSH_REG32", "PUSH_REG16", "PUSH_REG8", "PUSH_REG8_HI",
        "POP_REG64", "POP_REG32", "POP_REG16", "POP_REG8", "POP_REG8_HI",
    ):
        raw = rd.u8()
        off = (raw ^ int(hs.meta["xor_key"])) & 0x7F
        rn = vm.reg_name(off)
        return VmInsn(pc, rd.pc, r14, rd.r14, op, k, (rn,), f"{k} {rn}")
    if k == "XMM_RW":
        mode = rd.u8()
        raw = rd.u8()
        off = ((raw ^ int(hs.meta["xor_key"])) & 0xF0) + 0x80
        rn = vm.reg_name(off)
        sk = "PUSH_XMM" if mode in (0, 1) else "POP_XMM"
        return VmInsn(pc, rd.pc, r14, rd.r14, op, sk, (rn, mode, raw), f"{sk} {rn}[mode={mode},raw={raw:#x}]")
    if k == "PUSH_IMM8":
        v = rd.u8()
        sv = v - 256 if v & 0x80 else v
        return VmInsn(pc, rd.pc, r14, rd.r14, op, k, (sv,), f"PUSH_IMM8 {sv}")
    if k == "PUSH_IMM16":
        v = rd.u16()
        sv = v - 0x10000 if v & 0x8000 else v
        return VmInsn(pc, rd.pc, r14, rd.r14, op, k, (sv,), f"PUSH_IMM16 {sv}")
    if k == "PUSH_IMM32":
        v = rd.u32()
        sv = v - (1 << 32) if v & 0x80000000 else v
        return VmInsn(pc, rd.pc, r14, rd.r14, op, k, (sv,), f"PUSH_IMM32 {sv:#x}")
    if k == "PUSH_IMM64":
        v = rd.u64()
        return VmInsn(pc, rd.pc, r14, rd.r14, op, k, (v,), f"PUSH_IMM64 {v:#x}")
    if k in ("PUSH_VA", "VM_RET_VA", "VM_CALL_VA", "VM_EXEC_THUNK"):
        va = vm.image_base + rd.u32()
        return VmInsn(pc, rd.pc, r14, rd.r14, op, k, (va,), f"{k} {va:#x}")
    if k == "SHL_IMM":
        c = rd.u8()
        return VmInsn(pc, rd.pc, r14, rd.r14, op, k, (c,), f"SHL_IMM {c}")
    if k == "SETCC":
        cc = rd.u8() & 0xF
        return VmInsn(pc, rd.pc, r14, rd.r14, op, k, (CC_NAMES[cc],), f"SET{CC_NAMES[cc]}")
    if k == "SSE_OP":
        sub = rd.u8() & 0x1F
        tbl = hs.meta.get("table", [])  # type: ignore[assignment]
        desc = tbl[sub] if 0 <= sub < len(tbl) else f"sse{sub:#x}"
        return VmInsn(pc, rd.pc, r14, rd.r14, op, k, (sub, desc), f"SSE_OP({sub:#x}): {desc}")
    if k in ("BSWAP_OP", "IMUL_OP"):
        sub = rd.u8()
        sub_ops: dict[int, str] = hs.meta.get("sub_ops", {})  # type: ignore[assignment]
        desc = sub_ops.get(sub, sub_ops.get(-1, f"{k}({sub:#x})"))
        return VmInsn(pc, rd.pc, r14, rd.r14, op, k, (sub, desc), f"{k}({sub:#x}): {desc}")
    if k in ("ALU_BIN", "ALU_CMP", "ALU_UN", "DIV_MOD"):
        a0 = rd.u8()
        a1 = rd.u8()
        tbl = hs.meta.get("table", [])  # type: ignore[assignment]
        idx = (a0 << 2) + _bsr32(a1)
        desc = tbl[idx] if 0 <= idx < len(tbl) else f"idx={idx}"
        return VmInsn(pc, rd.pc, r14, rd.r14, op, k, (a0, a1, desc), f"{k}({a0},{a1}): {desc}")
    if k in ("ALU_SHIFT_1", "ALU_SHIFT_2"):
        a0 = rd.u8() & 3
        a1 = rd.u8()
        tbl = hs.meta.get("table", [])  # type: ignore[assignment]
        idx = max(_bsr32(a1) - 1, 0) + a0 * 3
        desc = tbl[idx] if 0 <= idx < len(tbl) else f"idx={idx}"
        return VmInsn(pc, rd.pc, r14, rd.r14, op, k, (a0, a1, desc), f"{k}({a0},{a1}): {desc}")
    if k == "ALU_3ARG":
        a0 = rd.u8() & 1
        a1 = rd.u8()
        tbl = hs.meta.get("table", [])  # type: ignore[assignment]
        idx = max(_bsr32(a1) - 1, 0) + a0 * 3
        desc = tbl[idx] if 0 <= idx < len(tbl) else f"idx={idx}"
        return VmInsn(pc, rd.pc, r14, rd.r14, op, k, (a0, a1, desc), f"{k}({a0},{a1}): {desc}")
    if k == "RESEED_R14":
        seed = rd.raw_u64()
        nr14 = rol64((rd.r14 * int(hs.meta["mul_c"])) & MASK64, int(hs.meta["rol_c"])) ^ seed
        return VmInsn(pc, rd.pc, r14, nr14, op, k, (seed,), f"RESEED_R14 -> {nr14:#x}")
    if k == "JMP":
        raw_rel = rd.raw_u32()
        rel = (raw_rel ^ (rd.r14 & 0xFFFFFFFF) ^ ((rd.r14 >> 0x1D) & 0xFFFFFFFF)) & 0xFFFFFFFF
        if rel & 0x80000000:
            rel -= 1 << 32
        seed = rd.raw_u64()
        tgt_pc = rd.pc + rel
        tgt_r14 = rol64((rd.r14 * int(hs.meta["mul_c"])) & MASK64, int(hs.meta["rol_c"])) ^ seed
        return VmInsn(pc, rd.pc, r14, tgt_r14, op, k, (tgt_pc, seed), f"JMP {tgt_pc:#x}", ((tgt_pc, tgt_r14),))
    if k == "JCC":
        cc = rd.u8() & 0xF
        raw_rel = rd.raw_u32()
        rel = (raw_rel ^ (rd.r14 & 0xFFFFFFFF) ^ ((rd.r14 >> 0x1D) & 0xFFFFFFFF)) & 0xFFFFFFFF
        if rel & 0x80000000:
            rel -= 1 << 32
        seed = rd.raw_u64()
        ft_pc, ft_r14 = rd.pc, rd.r14
        tk_pc = rd.pc + rel
        tk_r14 = rol64((rd.r14 * int(hs.meta["mul_c"])) & MASK64, int(hs.meta["rol_c"])) ^ seed
        return VmInsn(
            pc, rd.pc, r14, ft_r14, op, k, (CC_NAMES[cc], tk_pc, seed),
            f"J{CC_NAMES[cc]} {tk_pc:#x} (ft={ft_pc:#x})",
            ((ft_pc, ft_r14), (tk_pc, tk_r14)),
        )
    raise ValueError(f"未处理 handler 类别: vm={vm.vm_index} op={op:#x} kind={k}")


def devirtualize_cfg(dump: bytes, vm: VmSpec, r13_init: int, r14_init: int, max_blocks: int = 2000) -> dict[str, object]:
    import collections as _col

    ib = vm.image_base
    worklist: _col.deque[tuple[int, int]] = _col.deque([(r13_init, r14_init)])
    blocks: dict[tuple[int, int], list[VmInsn]] = {}
    edges: dict[tuple[int, int], list[tuple[int, int]]] = {}
    errors: list[str] = []
    indirect_rets = 0
    total_insns = 0

    while worklist and len(blocks) < max_blocks:
        start = worklist.popleft()
        if start in blocks:
            continue
        pc, r14 = start
        insns: list[VmInsn] = []
        succs: list[tuple[int, int]] = []
        for _ in range(4000):
            if not (ib <= pc < ib + len(dump) - 16):
                errors.append(f"pc_oob@{pc:#x}")
                break
            try:
                ins = decode_one_insn(dump, vm, pc, r14)
            except Exception as exc:
                errors.append(f"decode_err@{pc:#x}: {exc}")
                break
            insns.append(ins)
            total_insns += 1
            if ins.kind == "JMP":
                succs = list(ins.targets)
                break
            if ins.kind == "JCC":
                succs = list(ins.targets)
                break
            if ins.kind in ("VM_RET_STACK", "VM_RET_IMM16", "VM_TAIL_JMP", "TRAP_DECOY"):
                if ins.kind in ("VM_RET_STACK", "VM_TAIL_JMP"):
                    indirect_rets += 1
                break
            pc, r14 = ins.end_pc, ins.r14_out
        blocks[start] = insns
        edges[start] = succs
        for s in succs:
            if s not in blocks:
                worklist.append(s)

    return {
        "vm_index": vm.vm_index,
        "entry": (r13_init, r14_init),
        "blocks": blocks,
        "edges": edges,
        "total_insns": total_insns,
        "indirect_rets": indirect_rets,
        "errors": errors,
        "truncated": bool(worklist),
    }


def fold_block_pseudo(
    insns: list[VmInsn],
    jni_vtable: dict[int, str],
    sym_va_map: dict[int, str],
    *,
    layout: SekaiImageLayout = DEFAULT_SEKAI_LAYOUT,
) -> list[str]:
    stack: list[str] = []
    out: list[str] = []
    jt_base = layout.jni_table_base
    jt_prefix = hex(jt_base >> 12)

    def pop1() -> str:
        return stack.pop() if stack else "STK?"

    def _fmt_va(va: int) -> str:
        if va in sym_va_map:
            return f"{va:#x}<{sym_va_map[va]}>"
        return f"{va:#x}"

    for ins in insns:
        k = ins.kind
        if k == "RESEED_R14":
            continue
        if k.startswith("PUSH_REG"):
            tag = "" if k == "PUSH_REG64" else f":{k[8:]}"
            stack.append(f"{ins.args[0]}{tag}")
        elif k == "PUSH_XMM":
            stack.append(f"{ins.args[0]}[{ins.args[1]}]")
        elif k in ("PUSH_IMM8", "PUSH_IMM16", "PUSH_IMM32", "PUSH_IMM64"):
            v = int(ins.args[0])
            stack.append(f"{v:#x}" if abs(v) >= 16 else str(v))
        elif k == "PUSH_VA":
            stack.append(_fmt_va(int(ins.args[0])))
        elif k == "DUP":
            if stack:
                stack.append(stack[-1])
        elif k == "SWAP":
            a, b = pop1(), pop1()
            stack.extend([a, b])
        elif k == "DROP":
            pop1()
        elif k == "ADD64":
            b, a = pop1(), pop1()
            stack.append(f"({a} - {b[1:]})" if b.startswith("-") else f"({a} + {b})")
        elif k == "SHL_IMM":
            a = pop1()
            stack.append(f"({a} << {ins.args[0]})")
        elif k == "NAND":
            b, a = pop1(), pop1()
            stack.append(f"~({a})" if a == b else f"~({a} & {b})")
        elif k == "NOR":
            b, a = pop1(), pop1()
            stack.append(f"~({a})" if a == b else f"~({a} | {b})")
        elif k == "CMOVNE":
            c, d, a = pop1(), pop1(), pop1()
            stack.append(f"({c} ? {d} : {a})")
        elif k.startswith("LOAD"):
            addr = pop1()
            stack.append(f"mem{k[4:]}[{addr}]")
        elif k.startswith("STORE"):
            val, addr = pop1(), pop1()
            out.append(f"mem{k[5:]}[{addr}] = {val}")
        elif k.startswith("POP_REG"):
            val = pop1()
            tag = "" if k == "POP_REG64" else f":{k[7:]}"
            out.append(f"{ins.args[0]}{tag} = {val}")
        elif k == "POP_XMM":
            val = pop1()
            out.append(f"{ins.args[0]}[{ins.args[1]}] = {val}")
        elif k == "SETCC":
            stack.append(f"flag({ins.args[0]})")
        elif k == "BSWAP_OP":
            a = pop1()
            stack.append(f"{ins.args[1]}({a})")
        elif k == "IMUL_OP":
            b, a = pop1(), pop1()
            stack.append(f"imul({a}, {b}) [{ins.args[1]}]")
        elif k == "ALU_BIN":
            b, a = pop1(), pop1()
            mn = str(ins.args[2]).split()[0]
            out.append(f"flags <- {mn}({a}, {b}) [{ins.args[2]}]")
            if mn not in ("cmp", "test"):
                stack.append(f"{mn}({a}, {b})")
        elif k == "ALU_CMP":
            b, a = pop1(), pop1()
            mn = str(ins.args[2]).split()[0]
            out.append(f"flags <- {mn}({a}, {b}) [{ins.args[2]}]")
            stack.append(f"{mn}({a}, {b})")
        elif k == "ALU_UN":
            a = pop1()
            mn = str(ins.args[2]).split()[0]
            out.append(f"flags <- {mn}({a}) [{ins.args[2]}]")
            stack.append(f"{mn}({a})")
        elif k == "ALU_SHIFT_1":
            b, a = pop1(), pop1()
            mn = str(ins.args[2]).split()[0]
            out.append(f"flags <- {mn}({a}, {b}) [{ins.args[2]}]")
            if mn != "bt":
                stack.append(f"{mn}({a}, {b})")
        elif k == "ALU_SHIFT_2":
            b, a = pop1(), pop1()
            mn = str(ins.args[2]).split()[0]
            out.append(f"flags <- {mn}({a}, {b}) [{ins.args[2]}]")
            stack.append(f"{mn}({a}, {b})")
        elif k == "ALU_3ARG":
            c, b, a = pop1(), pop1(), pop1()
            mn = str(ins.args[2]).split()[0]
            stack.append(f"{mn}({a}, {b}, {c})")
        elif k == "DIV_MOD":
            d = pop1()
            out.append(f"div/mod({d}) [{ins.args[2]}]")
        elif k == "SSE_OP":
            sub = int(ins.args[0])
            mn = str(ins.args[1]).split()[0]
            if sub < 12:
                b, a = pop1(), pop1()
                stack.append(f"{mn}({a}, {b})")
            elif sub < 28:
                a = pop1()
                stack.append(f"{mn}({a})")
            else:
                b, a = pop1(), pop1()
                out.append(f"flags <- {mn}({a}, {b})")
        elif k == "VM_CALL_STACK":
            tgt = pop1()
            note = ""
            m = re.search(r"\+ (0x[0-9a-f]+|[0-9]+)\)\]", tgt)
            if m:
                off = int(m.group(1), 0)
                if off in jni_vtable:
                    note = f"  // JNI::{jni_vtable[off]}"
            if not note:
                ms = re.search(rf"mem64\[({re.escape(jt_prefix)}[0-9a-fA-F]{{3}})\]", tgt)
                if ms:
                    slot = int(ms.group(1), 16)
                    if slot >= jt_base and (slot - jt_base) % 8 == 0:
                        joff = slot - jt_base
                        if joff in jni_vtable:
                            note = f"  // JNI::{jni_vtable[joff]}"
            out.append(f"CALL {tgt}{note}")
        elif k == "VM_CALL_VA":
            out.append(f"CALL {_fmt_va(int(ins.args[0]))}")
        elif k == "VM_RET_IMM16":
            out.append(f"RET_IMM16 {ins.args[0]}")
        elif k == "VM_RET_STACK":
            out.append(f"RET {pop1()}")
        elif k == "JMP":
            out.append(f"JMP {int(ins.args[0]):#x}")
        elif k == "JCC":
            out.append(f"J{ins.args[0]} {int(ins.args[1]):#x}")
        else:
            out.append(ins.text)
    if stack:
        out.append(f"// 块末残留栈: {stack}")
    return out
