from __future__ import annotations

from typing import Callable, Mapping, Optional, Sequence

from prismdeobf.api.spi import BasicBlock, NativeCfg
from prismdeobf.api.arch import ArchSpec, InsnView


def compute_dominators(entry: int, blocks: Mapping[int, BasicBlock]) -> tuple[dict[int, frozenset[int]], dict[int, Optional[int]]]:
    all_nodes = frozenset(blocks.keys())
    if entry not in blocks:
        return {}, {}
    dom: dict[int, frozenset[int]] = {
        addr: (frozenset({entry}) if addr == entry else all_nodes)
        for addr in blocks
    }
    changed = True
    while changed:
        changed = False
        for addr in sorted(blocks):
            if addr == entry:
                continue
            preds = [p for p in blocks[addr].preds if p in dom]
            if not preds:
                new_dom = frozenset({addr})
            else:
                inter = set(dom[preds[0]])
                for p in preds[1:]:
                    inter.intersection_update(dom[p])
                inter.add(addr)
                new_dom = frozenset(inter)
            if new_dom != dom[addr]:
                dom[addr] = new_dom
                changed = True

    idom: dict[int, Optional[int]] = {entry: None}
    for addr in sorted(blocks):
        if addr == entry:
            continue
        strict = [d for d in dom[addr] if d != addr]
        best: Optional[int] = None
        for cand in strict:
            if all(other in dom[cand] for other in strict if other != cand):
                best = cand
                break
        idom[addr] = best
    return dom, idom


class NativeCfgBuilder:
    def build(
        self,
        arch: ArchSpec,
        read_bytes: Callable[[int, int], Optional[bytes]],
        entry_addr: int,
        *,
        max_insns: int = 4096,
        seh_edges: Optional[Mapping[int, Sequence[int]]] = None,
    ) -> NativeCfg:
        insns: dict[int, InsnView] = {}
        leaders: set[int] = {entry_addr}
        work: list[int] = [entry_addr]
        visited: set[int] = set()
        seh_map = seh_edges or {}

        while work and len(insns) < max_insns:
            addr = work.pop()
            if addr in visited:
                continue
            visited.add(addr)
            cur = addr
            while len(insns) < max_insns:
                if cur in insns:
                    leaders.add(cur)
                    break
                raw = read_bytes(cur, 15)
                if not raw:
                    break
                ins = arch.decode_one(raw, cur)
                if ins is None:
                    break
                insns[cur] = ins
                nxt = cur + ins.size

                if cur in seh_map:
                    for target in seh_map[cur]:
                        leaders.add(target)
                        work.append(target)
                    leaders.add(nxt)

                if ins.is_ret:
                    break
                if ins.is_branch:
                    if ins.branch_target is not None:
                        leaders.add(ins.branch_target)
                        work.append(ins.branch_target)
                    if ins.cond_code is not None or ins.mnemonic in ("cbz", "cbnz", "tbz", "tbnz"):
                        leaders.add(nxt)
                        work.append(nxt)
                    break
                cur = nxt

        sorted_leaders = sorted(a for a in leaders if a in insns)
        blocks: dict[int, BasicBlock] = {a: BasicBlock(addr=a) for a in sorted_leaders}
        for idx, start in enumerate(sorted_leaders):
            blk = blocks[start]
            cur = start
            while cur in insns:
                if cur != start and cur in blocks:
                    blk.succs.append(cur)
                    break
                ins = insns[cur]
                blk.insns.append(ins)
                nxt = cur + ins.size
                if cur in seh_map:
                    for t in seh_map[cur]:
                        if t in blocks and t not in blk.seh_succs:
                            blk.seh_succs.append(t)
                        if t in blocks and t not in blk.succs:
                            blk.succs.append(t)
                if ins.is_ret:
                    break
                if ins.is_branch:
                    if ins.branch_target is not None and ins.branch_target in blocks:
                        if ins.branch_target not in blk.succs:
                            blk.succs.append(ins.branch_target)
                    if (ins.cond_code is not None or ins.mnemonic in ("cbz", "cbnz", "tbz", "tbnz")) and nxt in blocks:
                        if nxt not in blk.succs:
                            blk.succs.append(nxt)
                    break
                cur = nxt

        for addr, blk in blocks.items():
            for s in blk.succs:
                if s in blocks and addr not in blocks[s].preds:
                    blocks[s].preds.append(addr)

        dom, idom = compute_dominators(entry_addr, blocks)
        return NativeCfg(entry_addr=entry_addr, blocks=blocks, dominators=dom, imm_dominator=idom)
