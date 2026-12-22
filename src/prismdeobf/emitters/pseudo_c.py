from __future__ import annotations

from pathlib import Path
from typing import Sequence

from prismdeobf.api.spi import EmitArtifact
from prismdeobf.api.ir import CondBranch, ConstValue, IrFunction, Jump, ParamValue, PureOp, Return, Switch
from prismdeobf.api.model import FunctionUnit, NativeSession

_C_OPS = {
    "add": "+", "sub": "-", "mul": "*", "sdiv": "/", "srem": "%",
    "and": "&", "or": "|", "xor": "^", "shl": "<<", "lshr": ">>", "ashr": ">>",
    "cmp_e": "==", "cmp_ne": "!=", "cmp_l": "<", "cmp_le": "<=", "cmp_g": ">", "cmp_ge": ">=",
    "cmp_b": "<", "cmp_be": "<=", "cmp_a": ">", "cmp_ae": ">=",
}


def _c_type(kind: str) -> str:
    return {"i1": "bool", "i8": "int8_t", "i16": "int16_t", "i32": "int32_t", "i64": "int64_t", "void": "void"}.get(kind, "int64_t")


def _render_expr(fn_ir: IrFunction, vid: int, depth: int = 0) -> str:
    if depth > 64:
        return f"v{vid}"
    node = fn_ir.values[vid]
    if isinstance(node, ConstValue):
        return repr(node.value)
    if isinstance(node, ParamValue):
        return node.name or f"p{node.index}"
    if isinstance(node, PureOp):
        if len(node.args) == 2 and node.op in _C_OPS:
            return f"({_render_expr(fn_ir, node.args[0], depth + 1)} {_C_OPS[node.op]} {_render_expr(fn_ir, node.args[1], depth + 1)})"
        if len(node.args) == 1:
            if node.op == "neg":
                return f"(-{_render_expr(fn_ir, node.args[0], depth + 1)})"
            if node.op == "not":
                return f"(~{_render_expr(fn_ir, node.args[0], depth + 1)})"
            return f"({node.op}({_render_expr(fn_ir, node.args[0], depth + 1)}))"
        return f"{node.op}({', '.join(_render_expr(fn_ir, a, depth + 1) for a in node.args)})"
    return f"v{vid}"


class PseudoCEmitter:
    emitter_id = "emitter.pseudo-c"

    def emit(self, session: NativeSession, functions: Sequence[FunctionUnit], out_dir: Path) -> EmitArtifact:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "lifted.c"
        chunks = ["#include <stdint.h>", "#include <stdbool.h>", ""]
        count = 0
        for fn in sorted(functions, key=lambda f: f.entry_addr):
            if fn.ir_module is None:
                continue
            count += 1
            ir = fn.ir_module
            sig_params = ", ".join(f"{_c_type(p.ir_type.kind)} {p.name or f'p{p.index}'}" for p in ir.params)
            chunks.append(f"/* {fn.entry_addr:#x} strategy={fn.lifted_strategy} */")
            chunks.append(f"{_c_type(ir.return_type.kind)} {ir.name}({sig_params}) {{")
            ordered = [ir.entry_label] + sorted(l for l in ir.blocks if l != ir.entry_label)
            for lbl in ordered:
                blk = ir.blocks[lbl]
                chunks.append(f"{lbl}:")
                for eff in blk.effects:
                    args_s = ", ".join(_render_expr(ir, a) for a in eff.args)
                    chunks.append(f"    {eff.target}({args_s});")
                t = blk.terminator
                if isinstance(t, Jump):
                    chunks.append(f"    goto {t.target};")
                elif isinstance(t, CondBranch):
                    chunks.append(f"    if ({_render_expr(ir, t.cond_id)}) goto {t.true_target}; else goto {t.false_target};")
                elif isinstance(t, Switch):
                    chunks.append(f"    switch ({_render_expr(ir, t.value_id)}) {{")
                    for cv, cl in t.cases:
                        chunks.append(f"        case {cv}: goto {cl};")
                    chunks.append(f"        default: goto {t.default_target};")
                    chunks.append("    }")
                elif isinstance(t, Return):
                    if t.value_id is None:
                        chunks.append("    return;")
                    else:
                        chunks.append(f"    return {_render_expr(ir, t.value_id)};")
            chunks.append("}")
            chunks.append("")
        out_path.write_text("\n".join(chunks), encoding="utf-8")
        return EmitArtifact(self.emitter_id, out_dir, (out_path,), summary=f"导出 {count} 个伪 C 函数")
