from __future__ import annotations

from .lifter import MethodLifter, lift_ir_bundle, lift_method_ir
from .types import (
    INT_TYPES,
    MASK32,
    MASK64,
    NEWARRAY_CODES,
    PRIM_TO_BOX,
    _class_to_desc,
    _desc_to_internal,
    _is_ref,
    _is_wide,
    _merge_types,
    _norm_type,
    _parse_sig,
    _s32,
    _s64,
    load_jar_method_static_flags,
)

__all__ = [
    "MethodLifter",
    "lift_ir_bundle",
    "lift_method_ir",
    "load_jar_method_static_flags",
]
