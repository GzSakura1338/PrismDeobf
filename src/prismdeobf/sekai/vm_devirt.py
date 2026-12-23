from __future__ import annotations

from .stage2_devirt.vm_devirt import *  # noqa: F401,F403
from .stage2_devirt.vm_devirt import (
    CC_NAMES,
    IMAGE_BASE,
    MASK64,
    VM_BASES,
    HandlerSpec,
    VmInsn,
    VmSpec,
    _classify_handler,
    _disasm_one_cached,
    _extract_reg_maps_from_stub,
    _follow_stub_insns,
    _read_bsr_table,
    _read_cmp_chain_ops,
    _skip_junk_and_collect,
    decode_one_insn,
    devirtualize_cfg,
    extract_vm_specs,
    fold_block_pseudo,
    parse_rip_target,
    rol64,
    ror64,
)
