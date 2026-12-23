from __future__ import annotations

from .stage1_unpack.crypto import (
    _chacha20_block,
    _chacha20_stream,
    _rotl32,
    _rotl64,
    build_crc32_slicing4_tables,
    crc32_slicing4,
    dec_viat_ascii,
    feistel_crypt_inplace,
    feistel_derive_state,
    fnv1a64,
)
from .stage1_unpack.loader import (
    SekaiLoaderArtifacts,
    _infer_strip_prefix,
    extract_sekai_loader_artifacts,
    scan_sekai_jar_metadata,
)
from .stage1_unpack.pe_unpack import (
    ExecutorInfo,
    SekaiUnpackResult,
    ViatEntry,
    _detect_sekai_vtbl_base,
    _find_boot_header_runtime,
    _parse_executor_at,
    discover_sekai_layout,
    static_unpack_sekai_pe64,
)
from .stage1_unpack.session import (
    SekaiWorkspace,
    _match_export_for_loader,
    _patch_fnv_caches,
    _read_pe_exports,
    _run_sekai_seed_with_fast_chacha20,
    _scan_cmpxchg64_data_slots,
    _wire_pe_imports_and_viat,
    bootstrap_sekai_session,
)

__all__ = [
    "ExecutorInfo",
    "SekaiLoaderArtifacts",
    "SekaiUnpackResult",
    "SekaiWorkspace",
    "ViatEntry",
    "bootstrap_sekai_session",
    "build_crc32_slicing4_tables",
    "crc32_slicing4",
    "dec_viat_ascii",
    "discover_sekai_layout",
    "extract_sekai_loader_artifacts",
    "feistel_crypt_inplace",
    "feistel_derive_state",
    "fnv1a64",
    "scan_sekai_jar_metadata",
    "static_unpack_sekai_pe64",
]
