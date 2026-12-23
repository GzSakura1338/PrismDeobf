from __future__ import annotations

from .stage2_devirt.vm_devirt import decode_one_insn
from .stage3_ir.model import *  # noqa: F401,F403
from .stage3_ir.model import (
    BOX_CLASS_TO_PRIM,
    BOX_METHODS,
    FIND_MH_TAGS,
    PRIM_JTYPES,
    PRIM_TO_BOX,
    UNBOX_METHODS,
    BoxVal,
    CallSiteHandle,
    ClassLit,
    ExprPoolEncoder,
    JState,
    MethodHandleVal,
    MethodTypeVal,
    MhHandle,
    NewArr,
    NewObj,
    StrLit,
    ValRef,
    _BOX_TYPE_TO_PRIM,
    compute_flags_j,
    expr_short,
    join_jstates,
    subst_expr_full,
    subst_flags_j,
    subst_jstate,
)
from .stage3_ir.sse_eval import *  # noqa: F401,F403
from .stage3_ir.sse_eval import (
    _cached_disasm_one,
    _decode_cmpxchg_store,
    _decode_thunk_sse_bin,
    _decode_uvt_sse_cmp,
    _eval_sse_bin_const,
    _eval_sse_cmp_pred,
    _eval_sse_ucomi_const,
    _eval_sse_un_const,
    _find_innermost_mem_bool_idx,
)
from .stage3_ir.native_x64_ir import extract_native_method_ir
from .stage3_ir.vm_ir import (
    _encode_bsm_any,
    _encode_bsm_arg,
    extract_all_methods_ir,
    extract_method_ir,
    format_method_report,
)
