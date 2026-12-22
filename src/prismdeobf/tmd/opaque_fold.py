from __future__ import annotations

import collections
from dataclasses import dataclass, field
import re
from typing import Mapping, Optional

from capstone.x86 import X86_OP_IMM, X86_OP_MEM, X86_OP_REG, X86_REG_RIP

from .jvalue_sym import get_cs_x64

from prismdeobf.api import (
    ContextKey,
    MemProt,
    NativeSession,
    PassConfig,
    PassMetadata,
    PassResult,
    PipelinePhase,
)
from prismdeobf.api.emu import EmuContext

_REG_INDEX: dict[str, int] = {
    "al": 0, "ax": 0, "eax": 0, "rax": 0,
    "cl": 1, "cx": 1, "ecx": 1, "rcx": 1,
    "dl": 2, "dx": 2, "edx": 2, "rdx": 2,
    "bl": 3, "bx": 3, "ebx": 3, "rbx": 3,
    "spl": 4, "sp": 4, "esp": 4, "rsp": 4,
    "bpl": 5, "bp": 5, "ebp": 5, "rbp": 5,
    "sil": 6, "si": 6, "esi": 6, "rsi": 6,
    "dil": 7, "di": 7, "edi": 7, "rdi": 7,
}
_CANON_MAP: dict[str, str] = {
    "rax": "rax", "eax": "rax", "ax": "rax", "al": "rax", "ah": "rax",
    "rbx": "rbx", "ebx": "rbx", "bx": "rbx", "bl": "rbx", "bh": "rbx",
    "rcx": "rcx", "ecx": "rcx", "cx": "rcx", "cl": "rcx", "ch": "rcx",
    "rdx": "rdx", "edx": "rdx", "dx": "rdx", "dl": "rdx", "dh": "rdx",
    "rsi": "rsi", "esi": "rsi", "si": "rsi", "sil": "rsi",
    "rdi": "rdi", "edi": "rdi", "di": "rdi", "dil": "rdi",
    "rbp": "rbp", "ebp": "rbp", "bp": "rbp", "bpl": "rbp",
    "rsp": "rsp", "esp": "rsp", "sp": "rsp", "spl": "rsp",
}
for _i in range(8, 16):
    _REG_INDEX[f"r{_i}"] = _i
    _REG_INDEX[f"r{_i}d"] = _i
    _REG_INDEX[f"r{_i}w"] = _i
    _REG_INDEX[f"r{_i}b"] = _i
    _CANON_MAP[f"r{_i}"] = f"r{_i}"
    _CANON_MAP[f"r{_i}d"] = f"r{_i}"
    _CANON_MAP[f"r{_i}w"] = f"r{_i}"
    _CANON_MAP[f"r{_i}b"] = f"r{_i}"

_BYTE_REGS_LOW = frozenset({"al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil"})
_HIGH_BYTE_REGS: dict[str, int] = {"ah": 4, "ch": 5, "dh": 6, "bh": 7}
_RIP_MOV_RE = re.compile(rb"[\x48\x4c]\x8b[\x05\x0d\x15\x1d\x25\x2d\x35\x3d]")
_NO_WRITE_MN = frozenset({"cmp", "test", "push", "jmp", "call", "ret", "nop", "bt"})


def _canon_reg(name: str) -> str:
    return _CANON_MAP.get(name.lower(), name.lower())


def _is_64bit_reg(name: str) -> bool:
    low = name.lower()
    return low.startswith("r") and not low.endswith(("d", "w", "b"))


def encode_mov_imm_x64(dst_reg: str, value: int, *, signed: bool = False) -> bytes:
    """纯 Python 编码 x86-64 mov r8/r16/r32/r64, imm（无 keystone 依赖）。"""
    u8 = value & 0xFF
    imm = (u8 - 256 if u8 >= 128 else u8) if signed else u8
    low = dst_reg.lower()
    if low in _HIGH_BYTE_REGS:
        return bytes((0xB0 + _HIGH_BYTE_REGS[low], u8))
    if low not in _REG_INDEX:
        raise ValueError(f"不支持的目标寄存器: {dst_reg}")
    idx = _REG_INDEX[low]
    reg3 = idx & 7
    if _is_64bit_reg(low):
        # 64 位寄存器：无符号小常数用 mov r32, imm32 自动零扩展，有符号负值用 mov r64, imm32
        if signed and imm < 0:
            rex = 0x49 if idx >= 8 else 0x48
            return bytes((rex, 0xC7, 0xC0 + reg3)) + imm.to_bytes(4, "little", signed=True)
        if idx >= 8:
            return bytes((0x41, 0xB8 + reg3)) + (imm & 0xFFFFFFFF).to_bytes(4, "little", signed=False)
        return bytes((0xB8 + reg3,)) + (imm & 0xFFFFFFFF).to_bytes(4, "little", signed=False)
    if low in _BYTE_REGS_LOW or low.endswith("b"):
        if idx >= 8:
            return bytes((0x41, 0xB0 + reg3, u8))
        if idx >= 4:
            return bytes((0x40, 0xB0 + reg3, u8))
        return bytes((0xB0 + reg3, u8))
    if low.endswith("w") or low in ("ax", "cx", "dx", "bx", "sp", "bp", "si", "di"):
        prefix = b"\x66\x41" if idx >= 8 else b"\x66"
        return prefix + bytes((0xB8 + reg3,)) + (imm & 0xFFFF).to_bytes(2, "little", signed=False)
    prefix = b"\x41" if idx >= 8 else b""
    return prefix + bytes((0xB8 + reg3,)) + (imm & 0xFFFFFFFF).to_bytes(4, "little", signed=False)


@dataclass(frozen=True)
class OpaqueTableResult:
    table_ptr_va: int
    table: dict[int, int]
    evidence_count: int
    consistent_ratio: float
    source: str
    chain_depth: int = 2


@dataclass(frozen=True)
class OpaqueFoldReport:
    table_ptr_va: int
    recovered_entries: int
    patched_sites: int
    source: str
    patches: tuple[dict[str, object], ...] = field(default_factory=tuple)


TMD_OPAQUE_KEY = ContextKey("tmd.opaque.report", OpaqueFoldReport)


@dataclass(frozen=True, slots=True)
class _ChainMatch:
    start_va: int
    end_va: int
    cell_va: int
    depth: int
    index: int
    dst_reg: str
    mnemonic: str
    byte_len: int
    contiguous: bool
    follow_ops: tuple[tuple[str, str, int], ...]


def _scan_chains_fast(
    code: bytes,
    code_va: int,
    *,
    target_cell_va: Optional[int] = None,
) -> list[_ChainMatch]:
    """先用 C 层字节正则定位 RIP 相对加载，再对局部窗口反汇编以控制大镜像内存与耗时。"""
    cs = get_cs_x64()
    matches: list[_ChainMatch] = []
    seen_starts: set[int] = set()
    code_len = len(code)
    for m in _RIP_MOV_RE.finditer(code):
        off = m.start()
        if off + 7 > code_len:
            continue
        rel = int.from_bytes(code[off + 3:off + 7], "little", signed=True)
        cell_va = code_va + off + 7 + rel
        if target_cell_va is not None and cell_va != target_cell_va:
            continue
        start_va = code_va + off
        if start_va in seen_starts:
            continue
        win = code[off:min(code_len, off + 64)]
        insns = list(cs.disasm(win, start_va, count=12))
        if len(insns) < 2:
            continue
        ins0 = insns[0]
        if ins0.mnemonic != "mov" or len(ins0.operands) != 2:
            continue
        op0, op1 = ins0.operands[0], ins0.operands[1]
        if not (op0.type == X86_OP_REG and op1.type == X86_OP_MEM and op1.mem.base == X86_REG_RIP and op1.mem.index == 0):
            continue
        cur_reg = _canon_reg(ins0.reg_name(op0.reg))
        depth = 0
        contiguous = True
        prev_end = ins0.address + ins0.size
        for j in range(1, min(len(insns), 10)):
            insj = insns[j]
            if insj.mnemonic in ("movsx", "movzx", "mov") and len(insj.operands) == 2:
                d_op, s_op = insj.operands[0], insj.operands[1]
                if d_op.type == X86_OP_REG and s_op.type == X86_OP_MEM and s_op.mem.index == 0 and s_op.mem.base != 0:
                    base_reg = _canon_reg(insj.reg_name(s_op.mem.base))
                    if base_reg == cur_reg:
                        if s_op.size == 1 and depth >= 1:
                            if insj.address != prev_end:
                                contiguous = False
                            dst_reg = insj.reg_name(d_op.reg)
                            dst_canon = _canon_reg(dst_reg)
                            follow: list[tuple[str, str, int]] = []
                            for k in range(j + 1, min(len(insns), j + 6)):
                                insk = insns[k]
                                if insk.mnemonic in ("xor", "sub", "cmp") and len(insk.operands) == 2:
                                    fo0, fo1 = insk.operands[0], insk.operands[1]
                                    if fo0.type == X86_OP_REG and _canon_reg(insk.reg_name(fo0.reg)) == dst_canon and fo1.type == X86_OP_IMM:
                                        follow.append((insk.mnemonic, dst_canon, int(fo1.imm) & 0xFF))
                                        break
                            matches.append(_ChainMatch(
                                start_va=ins0.address,
                                end_va=insj.address + insj.size,
                                cell_va=cell_va,
                                depth=depth,
                                index=int(s_op.mem.disp) & 0xFF,
                                dst_reg=dst_reg,
                                mnemonic=insj.mnemonic,
                                byte_len=(insj.address + insj.size) - ins0.address,
                                contiguous=contiguous,
                                follow_ops=tuple(follow),
                            ))
                            seen_starts.add(start_va)
                            break
                        if s_op.size == 8 and insj.mnemonic == "mov" and s_op.mem.disp == 0 and depth < 3:
                            if insj.address != prev_end:
                                contiguous = False
                            cur_reg = _canon_reg(insj.reg_name(d_op.reg))
                            prev_end = insj.address + insj.size
                            depth += 1
                            continue
            if insj.mnemonic != "nop":
                contiguous = False
    return matches


def _try_read_table_from_memory(emu: EmuContext, cell_va: int, max_depth: int = 3) -> Optional[dict[int, int]]:
    if not emu.memory.is_mapped(cell_va, 8):
        return None
    ptr = emu.memory.read_u64(cell_va)
    for _ in range(max_depth):
        if ptr == 0 or not emu.memory.is_mapped(ptr, 256):
            return None
        if emu.memory.is_mapped(ptr, 8):
            nxt = emu.memory.read_u64(ptr)
            if nxt and emu.memory.is_mapped(nxt, 256):
                ptr = nxt
                continue
        raw = emu.memory.read(ptr, 256)
        return {idx: raw[idx] for idx in range(256)}
    return None


def _materialize_table_in_memory(emu: EmuContext, cell_va: int, table: Mapping[int, int], depth: int) -> None:
    if not emu.memory.is_mapped(cell_va, 8):
        return
    if emu.memory.read_u64(cell_va) != 0:
        return
    os_env = emu.os_env
    if os_env is not None and hasattr(os_env, "alloc_guest_memory"):
        buf_va = os_env.alloc_guest_memory(emu, 0x200)  # type: ignore[attr-defined]
    else:
        return
    tbl_bytes = bytes(table.get(i, 0) & 0xFF for i in range(256))
    emu.memory.write(buf_va, tbl_bytes)
    cur_ptr = buf_va
    for _ in range(max(depth - 1, 0)):
        holder = os_env.alloc_guest_memory(emu, 16)  # type: ignore[attr-defined]
        emu.memory.write_u64(holder, cur_ptr)
        cur_ptr = holder
    emu.memory.write_u64(cell_va, cur_ptr)


def infer_opaque_table(
    code: bytes,
    code_va: int,
    *,
    table_ptr_va: Optional[int] = None,
    emu: Optional[EmuContext] = None,
    expected_xor_result: int = 0,
) -> OpaqueTableResult:
    all_chains = _scan_chains_fast(code, code_va, target_cell_va=table_ptr_va)
    if not all_chains:
        return OpaqueTableResult(table_ptr_va or 0, {}, 0, 0.0, "none")

    if table_ptr_va is None:
        freq = collections.Counter(c.cell_va for c in all_chains)
        chosen_cell = freq.most_common(1)[0][0]
    else:
        chosen_cell = table_ptr_va
    chains = [c for c in all_chains if c.cell_va == chosen_cell]
    max_d = max(c.depth for c in chains)

    if emu is not None:
        ptr = emu.memory.read_u64(chosen_cell) if emu.memory.is_mapped(chosen_cell, 8) else 0
        ok = True
        for _ in range(max_d - 1):
            if not ptr or not emu.memory.is_mapped(ptr, 8):
                ok = False
                break
            ptr = emu.memory.read_u64(ptr)
        if ok and ptr and emu.memory.is_mapped(ptr, 256):
            raw = emu.memory.read(ptr, 256)
            return OpaqueTableResult(chosen_cell, {i: raw[i] for i in range(256)}, len(chains), 1.0, "memory", max_d)
        mem_tbl = _try_read_table_from_memory(emu, chosen_cell)
        if mem_tbl is not None:
            return OpaqueTableResult(chosen_cell, mem_tbl, len(chains), 1.0, "memory", max_d)

    votes: dict[int, collections.Counter[int]] = collections.defaultdict(collections.Counter)
    for ch in chains:
        for mn, _dst, imm in ch.follow_ops:
            val = (imm ^ (expected_xor_result & 0xFF)) if mn == "xor" else imm
            votes[ch.index][val] += 1
            break

    table: dict[int, int] = {}
    total_votes = 0
    top_votes = 0
    for idx, counter in votes.items():
        val, cnt = counter.most_common(1)[0]
        table[idx] = val
        top_votes += cnt
        total_votes += sum(counter.values())
    ratio = (top_votes / total_votes) if total_votes > 0 else 0.0
    return OpaqueTableResult(chosen_cell, table, total_votes, ratio, "statistical", max_d)


def fold_opaque_predicates(
    code: bytearray,
    code_va: int,
    table: Mapping[int, int] | bytes,
    table_ptr_va: int,
) -> tuple[int, list[dict[str, object]]]:
    tbl: Mapping[int, int] = {i: table[i] for i in range(len(table))} if isinstance(table, (bytes, bytearray)) else table
    chains = _scan_chains_fast(bytes(code), code_va, target_cell_va=table_ptr_va)
    patches: list[dict[str, object]] = []
    for ch in chains:
        if ch.index not in tbl or not ch.contiguous:
            continue
        raw_val = tbl[ch.index] & 0xFF
        is_signed = ch.mnemonic == "movsx"
        imm_bytes = encode_mov_imm_x64(ch.dst_reg, raw_val, signed=is_signed)
        if len(imm_bytes) > ch.byte_len:
            continue
        off = ch.start_va - code_va
        patched = imm_bytes + b"\x90" * (ch.byte_len - len(imm_bytes))
        code[off:off + ch.byte_len] = patched
        patches.append({
            "va": ch.start_va,
            "byte_len": ch.byte_len,
            "index": ch.index,
            "value": (raw_val - 256 if raw_val >= 128 else raw_val) if is_signed else raw_val,
            "dst_reg": ch.dst_reg,
            "mnemonic": ch.mnemonic,
        })
    return len(patches), patches


def _find_code_section(session: NativeSession, code_section: str, packer_sections: tuple[str, ...]):
    sec = session.image.section(code_section)
    if sec is not None:
        return sec
    packer_low = {s.lower() for s in packer_sections}
    for cand in session.image.sections():
        if cand.name.strip().lower() not in packer_low and cand.executable:
            return cand
    for cand in session.image.sections():
        if cand.name.strip().lower() not in packer_low:
            return cand
    return None


class TmdOpaqueFoldPass:
    def __init__(self, config: PassConfig) -> None:
        self._code_section = str(config.get("code_section", ".text"))
        self._packer_sections = tuple(str(s) for s in config.get("packer_sections", (".themida", ".boot", ".reloc", ".vmp0", ".vmp1")))
        cell = config.get("table_ptr_va")
        self._table_ptr_va: Optional[int] = int(str(cell), 0) if cell is not None else None
        self._expected_xor = int(config.get("expected_xor_result", 0))
        self._prefer_memory = bool(config.get("prefer_memory", True))
        self._materialize = bool(config.get("materialize_table_cells", True))
        self._extra_cells = tuple(int(str(x), 0) for x in config.get("materialize_table_cells_va", ()))

    def execute(self, session: NativeSession) -> PassResult:
        sec = _find_code_section(session, self._code_section, self._packer_sections)
        if sec is None:
            return PassResult.no_op(f"未找到代码节 {self._code_section}")
        size = max(sec.vsize, sec.raw_size)
        if size <= 0 or not session.emulator.memory.is_mapped(sec.va, size):
            return PassResult.no_op(f"代码节 {sec.name or self._code_section} 未映射或为空")

        buf = bytearray(session.emulator.memory.read(sec.va, size))
        inferred = infer_opaque_table(
            bytes(buf),
            sec.va,
            table_ptr_va=self._table_ptr_va,
            emu=session.emulator if self._prefer_memory else None,
            expected_xor_result=self._expected_xor,
        )
        if not inferred.table:
            return PassResult.no_op("未识别到 Themida 不透明谓词查表链")

        count, patches = fold_opaque_predicates(buf, sec.va, inferred.table, inferred.table_ptr_va)
        if count > 0:
            # 仅按补丁区间写回，避免 38MB 整节回写污染脏页表
            for p in patches:
                pva = int(p["va"])  # type: ignore[arg-type]
                plen = int(p["byte_len"])  # type: ignore[arg-type]
                off = pva - sec.va
                session.emulator.memory.write(pva, bytes(buf[off:off + plen]))
            session.audit.record("tmd_opaque", "tmd.opaque-fold", f"折叠 {count} 处不透明谓词查表链 (source={inferred.source})")

        if self._materialize:
            _materialize_table_in_memory(session.emulator, inferred.table_ptr_va, inferred.table, inferred.chain_depth)
            for extra_va in self._extra_cells:
                _materialize_table_in_memory(session.emulator, extra_va, inferred.table, inferred.chain_depth)

        report = OpaqueFoldReport(
            table_ptr_va=inferred.table_ptr_va,
            recovered_entries=len(inferred.table),
            patched_sites=count,
            source=inferred.source,
            patches=tuple(patches),
        )
        session.put_ext(TMD_OPAQUE_KEY, report)
        return PassResult.changed(
            count,
            f"不透明谓词表恢复 {len(inferred.table)} 项，原地折叠 {count} 处（source={inferred.source}）",
            table_ptr_va=inferred.table_ptr_va,
            patched_sites=count,
            source=inferred.source,
        )


class TmdOpaqueFoldPassFactory:
    def metadata(self) -> PassMetadata:
        return PassMetadata(
            pass_id="tmd.opaque-fold",
            phase=PipelinePhase.NATIVE_DEOBF,
            supports_fixed_point=False,
            description="推断 Themida 256 字节不透明谓词查表并将 3 级指针追逐链折叠为立即数",
        )

    def create(self, config: PassConfig) -> TmdOpaqueFoldPass:
        return TmdOpaqueFoldPass(config)
