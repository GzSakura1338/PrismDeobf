from __future__ import annotations

import struct
from typing import Callable, Mapping, Optional

from unicorn import UC_PROT_EXEC, UC_PROT_NONE, UC_PROT_READ, UC_PROT_WRITE, Uc

from prismdeobf.api.emu import MemProt, MemorySnapshot
from prismdeobf.api.sandbox import ResourceLimitExceededError

PAGE_SIZE = 0x1000
_PAGE_MASK = ~(PAGE_SIZE - 1)
_ZERO_PAGE = b"\x00" * PAGE_SIZE
_U16 = struct.Struct("<H")
_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")
_XGETBV_SIG = b"\x0f\x01\xd0"


def align_down(addr: int, align: int = PAGE_SIZE) -> int:
    return addr & ~(align - 1)


def align_up(value: int, align: int = PAGE_SIZE) -> int:
    return (value + align - 1) & ~(align - 1)


def prot_to_uc(prot: MemProt) -> int:
    val = 0
    if prot & MemProt.READ:
        val |= UC_PROT_READ
    if prot & MemProt.WRITE:
        val |= UC_PROT_WRITE
    if prot & MemProt.EXEC:
        val |= UC_PROT_EXEC
    return val if val else UC_PROT_NONE


class MemoryRegion:
    __slots__ = ("base", "size", "prot", "label")

    def __init__(self, base: int, size: int, prot: MemProt, label: str) -> None:
        self.base = base
        self.size = size
        self.prot = prot
        self.label = label


class VirtualMemoryImpl:
    def __init__(self, uc: Uc) -> None:
        self._uc = uc
        self._page_prot: dict[int, MemProt] = {}
        self._page_label: dict[int, str] = {}
        self._dirty_pages: set[int] = set()
        self._active_snapshot: Optional[MemorySnapshot] = None
        self._max_mapped_bytes: Optional[int] = None
        self._on_snapshot_saved: Optional[Callable[[], None]] = None
        self._on_snapshot_released: Optional[Callable[[], None]] = None
        self._on_exec_bytes: Optional[Callable[[int, bytes], None]] = None

    def set_memory_limit(self, max_bytes: Optional[int]) -> None:
        self._max_mapped_bytes = max_bytes

    def mapped_bytes(self) -> int:
        return len(self._page_prot) * PAGE_SIZE

    def mark_dirty_page(self, addr: int) -> None:
        p = addr & _PAGE_MASK
        dirty = self._dirty_pages
        if p not in dirty and p in self._page_prot:
            dirty.add(p)

    def mark_dirty_range(self, addr: int, size: int) -> None:
        if size <= 0:
            return
        p0 = addr & _PAGE_MASK
        p1 = (addr + size - 1) & _PAGE_MASK
        dirty = self._dirty_pages
        page_prot = self._page_prot
        if p0 == p1:
            if p0 not in dirty and p0 in page_prot:
                dirty.add(p0)
            return
        cur = p0
        while cur <= p1:
            if cur not in dirty and cur in page_prot:
                dirty.add(cur)
            cur += PAGE_SIZE

    def map(self, addr: int, size: int, prot: MemProt = MemProt.RWX, label: str = "") -> None:
        if size <= 0:
            return
        base = addr & _PAGE_MASK
        end = (addr + size + PAGE_SIZE - 1) & _PAGE_MASK
        page_prot = self._page_prot
        page_label = self._page_label
        dirty = self._dirty_pages
        if self._max_mapped_bytes is not None:
            new_pages = 0
            for p in range(base, end, PAGE_SIZE):
                if p not in page_prot:
                    new_pages += 1
            projected = (len(page_prot) + new_pages) * PAGE_SIZE
            if projected > self._max_mapped_bytes:
                raise ResourceLimitExceededError(
                    f"Guest 内存映射超限: {projected / 1048576:.1f} MB > {self._max_mapped_bytes / 1048576:.1f} MB"
                )
        uc_prot = prot_to_uc(prot)
        uc = self._uc
        cur = base
        while cur < end:
            if cur not in page_prot:
                run_start = cur
                while cur < end and cur not in page_prot:
                    cur += PAGE_SIZE
                uc.mem_map(run_start, cur - run_start, uc_prot)
                for p in range(run_start, cur, PAGE_SIZE):
                    page_prot[p] = prot
                    page_label[p] = label
                    dirty.add(p)
            else:
                run_start = cur
                while cur < end and cur in page_prot:
                    page_prot[cur] = prot
                    if label:
                        page_label[cur] = label
                    cur += PAGE_SIZE
                uc.mem_protect(run_start, cur - run_start, uc_prot)

    def unmap(self, addr: int, size: int) -> None:
        if size <= 0:
            return
        base = addr & _PAGE_MASK
        end = (addr + size + PAGE_SIZE - 1) & _PAGE_MASK
        page_prot = self._page_prot
        page_label = self._page_label
        dirty = self._dirty_pages
        uc = self._uc
        cur = base
        while cur < end:
            if cur in page_prot:
                run_start = cur
                while cur < end and cur in page_prot:
                    del page_prot[cur]
                    page_label.pop(cur, None)
                    dirty.discard(cur)
                    cur += PAGE_SIZE
                uc.mem_unmap(run_start, cur - run_start)
            else:
                cur += PAGE_SIZE

    def _batch_protect_pages(self, updates: list[tuple[int, MemProt]]) -> None:
        if not updates:
            return
        uc = self._uc
        run_start, run_prot = updates[0]
        run_end = run_start + PAGE_SIZE
        for p, nprot in updates[1:]:
            if p == run_end and nprot == run_prot:
                run_end += PAGE_SIZE
            else:
                uc.mem_protect(run_start, run_end - run_start, prot_to_uc(run_prot))
                run_start, run_prot, run_end = p, nprot, p + PAGE_SIZE
        uc.mem_protect(run_start, run_end - run_start, prot_to_uc(run_prot))

    def protect(
        self,
        addr: int,
        size: int,
        prot: Optional[MemProt] = None,
        *,
        read: Optional[bool] = None,
        write: Optional[bool] = None,
        execute: Optional[bool] = None,
    ) -> None:
        if size <= 0:
            return
        base = addr & _PAGE_MASK
        end = (addr + size + PAGE_SIZE - 1) & _PAGE_MASK
        page_prot = self._page_prot
        on_exec = self._on_exec_bytes
        updates: list[tuple[int, MemProt]] = []
        new_exec_pages: list[int] = []
        for p in range(base, end, PAGE_SIZE):
            old_prot = page_prot.get(p)
            if old_prot is None:
                continue
            new_prot = prot if prot is not None else old_prot
            if prot is None:
                if read is not None:
                    new_prot = (new_prot | MemProt.READ) if read else (new_prot & ~MemProt.READ)
                if write is not None:
                    new_prot = (new_prot | MemProt.WRITE) if write else (new_prot & ~MemProt.WRITE)
                if execute is not None:
                    new_prot = (new_prot | MemProt.EXEC) if execute else (new_prot & ~MemProt.EXEC)
            if new_prot != old_prot:
                page_prot[p] = new_prot
                updates.append((p, new_prot))
                if on_exec is not None and not (old_prot & MemProt.EXEC) and (new_prot & MemProt.EXEC):
                    new_exec_pages.append(p)
        self._batch_protect_pages(updates)
        if on_exec is not None and new_exec_pages:
            uc = self._uc
            chunk_cap = 0x10000
            idx = 0
            while idx < len(new_exec_pages):
                r_start = new_exec_pages[idx]
                r_end = r_start + PAGE_SIZE
                idx += 1
                while idx < len(new_exec_pages) and new_exec_pages[idx] == r_end and (r_end - r_start) < chunk_cap:
                    r_end += PAGE_SIZE
                    idx += 1
                raw = bytes(uc.mem_read(r_start, r_end - r_start))
                if _XGETBV_SIG in raw:
                    on_exec(r_start, raw)

    def is_mapped(self, addr: int, size: int = 1) -> bool:
        if size <= 0:
            return True
        p0 = addr & _PAGE_MASK
        p1 = (addr + size - 1) & _PAGE_MASK
        page_prot = self._page_prot
        if p0 == p1:
            return p0 in page_prot
        cur = p0
        while cur <= p1:
            if cur not in page_prot:
                return False
            cur += PAGE_SIZE
        return True

    def read_mapped_chunk(self, addr: int, max_size: int) -> bytes:
        if max_size <= 0:
            return b""
        page_prot = self._page_prot
        p = addr & _PAGE_MASK
        if p not in page_prot:
            return b""
        end = addr + max_size
        cur_p = p + PAGE_SIZE
        while cur_p < end and cur_p in page_prot:
            cur_p += PAGE_SIZE
        take = min(max_size, cur_p - addr)
        return bytes(self._uc.mem_read(addr, take))

    def prot_of(self, addr: int) -> Optional[MemProt]:
        return self._page_prot.get(addr & _PAGE_MASK)

    def label_of(self, addr: int) -> str:
        return self._page_label.get(addr & _PAGE_MASK, "")

    def read(self, addr: int, size: int) -> bytes:
        if size <= 0:
            return b""
        return bytes(self._uc.mem_read(addr, size))

    def write(self, addr: int, data: bytes) -> None:
        n = len(data)
        if n == 0:
            return
        self._uc.mem_write(addr, data)
        self.mark_dirty_range(addr, n)
        on_exec = self._on_exec_bytes
        if on_exec is not None and _XGETBV_SIG in data:
            prot = self._page_prot.get(addr & _PAGE_MASK)
            if prot is not None and (prot & MemProt.EXEC):
                on_exec(addr, data)

    def read_u8(self, addr: int) -> int:
        return self._uc.mem_read(addr, 1)[0]

    def read_u16(self, addr: int) -> int:
        return _U16.unpack_from(self._uc.mem_read(addr, 2))[0]

    def read_u32(self, addr: int) -> int:
        return _U32.unpack_from(self._uc.mem_read(addr, 4))[0]

    def read_u64(self, addr: int) -> int:
        return _U64.unpack_from(self._uc.mem_read(addr, 8))[0]

    def write_u8(self, addr: int, val: int) -> None:
        self._uc.mem_write(addr, bytes((val & 0xFF,)))
        self.mark_dirty_page(addr)

    def write_u16(self, addr: int, val: int) -> None:
        self._uc.mem_write(addr, _U16.pack(val & 0xFFFF))
        self.mark_dirty_range(addr, 2)

    def write_u32(self, addr: int, val: int) -> None:
        self._uc.mem_write(addr, _U32.pack(val & 0xFFFFFFFF))
        self.mark_dirty_range(addr, 4)

    def write_u64(self, addr: int, val: int) -> None:
        self._uc.mem_write(addr, _U64.pack(val & 0xFFFFFFFFFFFFFFFF))
        self.mark_dirty_range(addr, 8)

    def read_cstr(self, addr: int, max_len: int = 4096) -> str:
        if addr == 0:
            return ""
        chunks = bytearray()
        cur = addr
        uc = self._uc
        page_prot = self._page_prot
        while len(chunks) < max_len:
            if (cur & _PAGE_MASK) not in page_prot:
                break
            page_rem = PAGE_SIZE - (cur & (PAGE_SIZE - 1))
            take = min(128, max_len - len(chunks), page_rem)
            data = bytes(uc.mem_read(cur, take))
            nul = data.find(b"\x00")
            if nul != -1:
                chunks.extend(data[:nul])
                break
            chunks.extend(data)
            cur += take
        return chunks.decode("utf-8", errors="replace")

    def write_cstr(self, addr: int, text: str) -> None:
        self.write(addr, text.encode("utf-8") + b"\x00")

    def read_wstr(self, addr: int, max_chars: int = 2048) -> str:
        if addr == 0:
            return ""
        raw = bytearray()
        cur = addr
        max_bytes = max_chars * 2
        uc = self._uc
        page_prot = self._page_prot
        while len(raw) < max_bytes:
            if (cur & _PAGE_MASK) not in page_prot:
                break
            page_rem = PAGE_SIZE - (cur & (PAGE_SIZE - 1))
            take = min(128, max_bytes - len(raw), page_rem)
            if take < 2:
                if (cur + 1) & _PAGE_MASK not in page_prot:
                    break
                take = 2
            elif take & 1:
                take -= 1
            data = bytes(uc.mem_read(cur, take))
            # 按 2 字节对齐扫描 UTF-16LE 终结符
            found_end = -1
            for off in range(0, len(data) - 1, 2):
                if data[off] == 0 and data[off + 1] == 0:
                    found_end = off
                    break
            if found_end != -1:
                raw.extend(data[:found_end])
                break
            raw.extend(data)
            cur += take
        return raw.decode("utf-16le", errors="replace")

    def mapped_pages(self) -> tuple[int, ...]:
        return tuple(sorted(self._page_prot))

    def regions(self) -> tuple[MemoryRegion, ...]:
        pages = sorted(self._page_prot)
        if not pages:
            return ()
        out: list[MemoryRegion] = []
        r_base = pages[0]
        r_prot = self._page_prot[r_base]
        r_label = self._page_label.get(r_base, "")
        r_end = r_base + PAGE_SIZE
        for p in pages[1:]:
            prot = self._page_prot[p]
            label = self._page_label.get(p, "")
            if p == r_end and prot == r_prot and label == r_label:
                r_end += PAGE_SIZE
            else:
                out.append(MemoryRegion(r_base, r_end - r_base, r_prot, r_label))
                r_base, r_prot, r_label, r_end = p, prot, label, p + PAGE_SIZE
        out.append(MemoryRegion(r_base, r_end - r_base, r_prot, r_label))
        return tuple(out)

    def save_snapshot(
        self,
        name: str,
        regs: Mapping[str, int],
        metadata: Optional[Mapping[str, object]] = None,
    ) -> MemorySnapshot:
        uc = self._uc
        page_prot = dict(self._page_prot)
        prev = self._active_snapshot
        if prev is not None:
            # 增量 CoW 快照：共享未改脏页的不可变 bytes，仅重读脏页与新增页
            page_data = dict(prev.page_data)
            prev_pages = prev.page_prot
            if len(prev_pages) != len(page_prot) or prev_pages.keys() != page_prot.keys():
                for gone in prev_pages.keys() - page_prot.keys():
                    page_data.pop(gone, None)
                to_read = self._dirty_pages | (page_prot.keys() - prev_pages.keys())
            else:
                to_read = self._dirty_pages
            for p in to_read:
                if p not in page_prot:
                    continue
                raw = bytes(uc.mem_read(p, PAGE_SIZE))
                if raw != _ZERO_PAGE:
                    page_data[p] = raw
                else:
                    page_data.pop(p, None)
        else:
            # 首次全量快照按连续已映射区间以最大 256KB 大块读取，减少跨边界调用
            page_data = {}
            sorted_pages = sorted(page_prot)
            chunk_cap = 0x40000
            idx = 0
            n_pages = len(sorted_pages)
            while idx < n_pages:
                r_start = sorted_pages[idx]
                r_end = r_start + PAGE_SIZE
                idx += 1
                while idx < n_pages and sorted_pages[idx] == r_end and (r_end - r_start) < chunk_cap:
                    r_end += PAGE_SIZE
                    idx += 1
                blob = bytes(uc.mem_read(r_start, r_end - r_start))
                for off in range(0, len(blob), PAGE_SIZE):
                    raw = blob[off:off + PAGE_SIZE]
                    if raw != _ZERO_PAGE:
                        page_data[r_start + off] = raw

        snap = MemorySnapshot(
            name=name,
            regs=dict(regs),
            page_data=page_data,
            page_prot=page_prot,
            metadata=dict(metadata or {}),
        )
        self._active_snapshot = snap
        self._dirty_pages.clear()
        if self._on_snapshot_saved is not None:
            self._on_snapshot_saved()
        return snap

    def release_snapshot(self) -> None:
        self._active_snapshot = None
        self._dirty_pages.clear()
        if self._on_snapshot_released is not None:
            self._on_snapshot_released()

    def restore_snapshot(self, snapshot: MemorySnapshot) -> dict[str, int]:
        uc = self._uc
        snap_prot = snapshot.page_prot
        snap_data = snapshot.page_data
        cur_prot_map = self._page_prot
        same_base = self._active_snapshot is snapshot

        remapped_pages: set[int] = set()
        if cur_prot_map.keys() != snap_prot.keys():
            extra_pages = sorted(cur_prot_map.keys() - snap_prot.keys())
            idx = 0
            while idx < len(extra_pages):
                r_start = extra_pages[idx]
                r_end = r_start + PAGE_SIZE
                idx += 1
                while idx < len(extra_pages) and extra_pages[idx] == r_end:
                    r_end += PAGE_SIZE
                    idx += 1
                uc.mem_unmap(r_start, r_end - r_start)
                for p in range(r_start, r_end, PAGE_SIZE):
                    del cur_prot_map[p]
                    self._page_label.pop(p, None)
            missing_pages = sorted(snap_prot.keys() - cur_prot_map.keys())
            idx = 0
            while idx < len(missing_pages):
                r_start = missing_pages[idx]
                r_prot = snap_prot[r_start]
                r_end = r_start + PAGE_SIZE
                idx += 1
                while idx < len(missing_pages) and missing_pages[idx] == r_end and snap_prot[missing_pages[idx]] == r_prot:
                    r_end += PAGE_SIZE
                    idx += 1
                uc.mem_map(r_start, r_end - r_start, prot_to_uc(r_prot))
                for p in range(r_start, r_end, PAGE_SIZE):
                    cur_prot_map[p] = r_prot
                    remapped_pages.add(p)

        prot_updates: list[tuple[int, MemProt]] = []
        for p in sorted(snap_prot):
            desired_prot = snap_prot[p]
            if cur_prot_map[p] != desired_prot:
                cur_prot_map[p] = desired_prot
                prot_updates.append((p, desired_prot))
        self._batch_protect_pages(prot_updates)

        pages_to_restore = (self._dirty_pages | remapped_pages) if same_base else snap_prot.keys()
        for p in pages_to_restore:
            if p not in snap_prot:
                continue
            want = snap_data.get(p, _ZERO_PAGE)
            cur_p = cur_prot_map[p]
            if not (cur_p & MemProt.WRITE):
                uc.mem_protect(p, PAGE_SIZE, prot_to_uc(cur_p | MemProt.WRITE))
            uc.mem_write(p, want)
            if not (cur_p & MemProt.WRITE):
                uc.mem_protect(p, PAGE_SIZE, prot_to_uc(cur_p))

        self._active_snapshot = snapshot
        self._dirty_pages.clear()
        return dict(snapshot.regs)

    def dirty_pages(self) -> frozenset[int]:
        return frozenset(self._dirty_pages)

    def clear_dirty_tracking(self) -> None:
        self._dirty_pages.clear()
