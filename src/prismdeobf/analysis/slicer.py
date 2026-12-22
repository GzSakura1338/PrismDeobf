from __future__ import annotations

from typing import Optional, Sequence

from prismdeobf.api.spi import SliceNode
from prismdeobf.api.arch import InsnView, OperandKind


class ReverseSlicer:
    def slice_registers(
        self,
        trace: Sequence[tuple[InsnView, Optional[int], Optional[int]]],
        target_index: int,
        target_reg_parents: frozenset[int],
    ) -> list[SliceNode]:
        if not trace or target_index < 0 or target_index >= len(trace):
            return []
        needed_regs = set(target_reg_parents)
        needed_mem: set[int] = set()
        result: list[SliceNode] = []

        for idx in range(target_index, -1, -1):
            ins, mem_rd, mem_wr = trace[idx]
            wr_parents = {r.parent_id for r in ins.regs_write}
            rd_parents = {r.parent_id for r in ins.regs_read}

            hit_reg = needed_regs & wr_parents
            hit_mem = mem_wr is not None and mem_wr in needed_mem
            if idx == target_index or hit_reg or hit_mem:
                reason = "target" if idx == target_index else (
                    f"writes_reg:{sorted(hit_reg)}" if hit_reg else f"writes_mem:{mem_wr:#x}"
                )
                result.append(SliceNode(trace_index=idx, insn=ins, reason=reason))
                # 全宽写入 32/64 位寄存器覆盖掉旧依赖，部分写（8/16）保留原依赖
                for r in ins.regs_write:
                    if r.bit_width >= 32 and r.parent_id in needed_regs and idx != target_index:
                        if not (ins.mnemonic == "xor" and len(ins.operands) == 2 and ins.operands[0] == ins.operands[1]):
                            pass
                        needed_regs.discard(r.parent_id)
                if mem_wr is not None:
                    needed_mem.discard(mem_wr)
                if not (ins.mnemonic == "xor" and len(ins.operands) == 2 and ins.operands[0] == ins.operands[1]):
                    needed_regs.update(rd_parents)
                    if mem_rd is not None:
                        needed_mem.add(mem_rd)
                # mov reg, imm 无前驱依赖
                if ins.mnemonic == "mov" and len(ins.operands) == 2 and ins.operands[1][0] == OperandKind.IMM:
                    pass

        result.reverse()
        return result
