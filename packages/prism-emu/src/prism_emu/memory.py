from __future__ import annotations

import struct
from typing import Mapping, Optional

from unicorn import UC_PROT_EXEC, UC_PROT_NONE, UC_PROT_READ, UC_PROT_WRITE, Uc

from prism_api.emu import MemProt, MemorySnapshot

PAGE_SIZE = 0x1000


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

    def mark_dirty_range(self, addr: int, size: int) -> None:
        if size <= 0:
            return
        start = align_down(addr)
        end = align_up(addr + size)
        for p in range(start, end, PAGE_SIZE):
            if p in self._page_prot:
                self._dirty_pages.add(p)

    def map(self, addr: int, size: int, prot: MemProt = MemProt.RWX, label: str = "") -> None:
        if size <= 0:
            return
        base = align_down(addr)
        end = align_up(addr + size)
        uc_prot = prot_to_uc(prot)
        cur = base
        while cur < end:
            if cur not in self._page_prot:
                run_start = cur
                while cur < end and cur not in self._page_prot:
                    cur += PAGE_SIZE
                self._uc.mem_map(run_start, cur - run_start, uc_prot)
                for p in range(run_start, cur, PAGE_SIZE):
                    self._page_prot[p] = prot
                    self._page_label[p] = label
                    self._dirty_pages.add(p)
            else:
                self._uc.mem_protect(cur, PAGE_SIZE, uc_prot)
                self._page_prot[cur] = prot
                if label:
                    self._page_label[cur] = label
                cur += PAGE_SIZE

    def unmap(self, addr: int, size: int) -> None:
        if size <= 0:
            return
        base = align_down(addr)
        end = align_up(addr + size)
        for p in range(base, end, PAGE_SIZE):
            if p in self._page_prot:
                self._uc.mem_unmap(p, PAGE_SIZE)
                del self._page_prot[p]
                self._page_label.pop(p, None)
                self._dirty_pages.discard(p)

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
        base = align_down(addr)
        end = align_up(addr + size)
        for p in range(base, end, PAGE_SIZE):
            if p not in self._page_prot:
                continue
            new_prot = prot if prot is not None else self._page_prot[p]
            if prot is None:
                if read is not None:
                    new_prot = (new_prot | MemProt.READ) if read else (new_prot & ~MemProt.READ)
                if write is not None:
                    new_prot = (new_prot | MemProt.WRITE) if write else (new_prot & ~MemProt.WRITE)
                if execute is not None:
                    new_prot = (new_prot | MemProt.EXEC) if execute else (new_prot & ~MemProt.EXEC)
            self._uc.mem_protect(p, PAGE_SIZE, prot_to_uc(new_prot))
            self._page_prot[p] = new_prot

    def is_mapped(self, addr: int, size: int = 1) -> bool:
        if size <= 0:
            return True
        start = align_down(addr)
        end = align_up(addr + size)
        return all(p in self._page_prot for p in range(start, end, PAGE_SIZE))

    def prot_of(self, addr: int) -> Optional[MemProt]:
        return self._page_prot.get(align_down(addr))

    def label_of(self, addr: int) -> str:
        return self._page_label.get(align_down(addr), "")

    def read(self, addr: int, size: int) -> bytes:
        if size <= 0:
            return b""
        return bytes(self._uc.mem_read(addr, size))

    def write(self, addr: int, data: bytes) -> None:
        if not data:
            return
        self._uc.mem_write(addr, data)
        self.mark_dirty_range(addr, len(data))

    def read_u8(self, addr: int) -> int:
        return self.read(addr, 1)[0]

    def read_u16(self, addr: int) -> int:
        return struct.unpack("<H", self.read(addr, 2))[0]

    def read_u32(self, addr: int) -> int:
        return struct.unpack("<I", self.read(addr, 4))[0]

    def read_u64(self, addr: int) -> int:
        return struct.unpack("<Q", self.read(addr, 8))[0]

    def write_u8(self, addr: int, val: int) -> None:
        self.write(addr, bytes((val & 0xFF,)))

    def write_u16(self, addr: int, val: int) -> None:
        self.write(addr, struct.pack("<H", val & 0xFFFF))

    def write_u32(self, addr: int, val: int) -> None:
        self.write(addr, struct.pack("<I", val & 0xFFFFFFFF))

    def write_u64(self, addr: int, val: int) -> None:
        self.write(addr, struct.pack("<Q", val & 0xFFFFFFFFFFFFFFFF))

    def read_cstr(self, addr: int, max_len: int = 4096) -> str:
        if addr == 0:
            return ""
        chunks = bytearray()
        cur = addr
        while len(chunks) < max_len:
            rem = min(64, max_len - len(chunks))
            if not self.is_mapped(cur, 1):
                break
            page_rem = PAGE_SIZE - (cur & (PAGE_SIZE - 1))
            take = min(rem, page_rem)
            data = self.read(cur, take)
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
        for _ in range(max_chars):
            data = self.read(cur, 2)
            if data == b"\x00\x00":
                break
            raw.extend(data)
            cur += 2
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
        page_data: dict[int, bytes] = {}
        page_prot: dict[int, MemProt] = {}
        for p in sorted(self._page_prot):
            page_prot[p] = self._page_prot[p]
            raw = bytes(self._uc.mem_read(p, PAGE_SIZE))
            if any(raw):
                page_data[p] = raw
        snap = MemorySnapshot(
            name=name,
            regs=dict(regs),
            page_data=page_data,
            page_prot=page_prot,
            metadata=dict(metadata or {}),
        )
        self._active_snapshot = snap
        self._dirty_pages.clear()
        return snap

    def restore_snapshot(self, snapshot: MemorySnapshot) -> dict[str, int]:
        zero_page = b"\x00" * PAGE_SIZE
        snap_pages = set(snapshot.page_prot)
        cur_pages = set(self._page_prot)

        for extra in sorted(cur_pages - snap_pages):
            self._uc.mem_unmap(extra, PAGE_SIZE)
            del self._page_prot[extra]
            self._page_label.pop(extra, None)

        for missing in sorted(snap_pages - cur_pages):
            self._uc.mem_map(missing, PAGE_SIZE, prot_to_uc(snapshot.page_prot[missing]))
            self._page_prot[missing] = snapshot.page_prot[missing]

        for p, desired_prot in snapshot.page_prot.items():
            if self._page_prot.get(p) != desired_prot:
                self._uc.mem_protect(p, PAGE_SIZE, prot_to_uc(desired_prot))
                self._page_prot[p] = desired_prot

        pages_to_restore = (
            set(self._dirty_pages) | set(snapshot.page_data)
            if self._active_snapshot is snapshot
            else snap_pages
        )
        for p in pages_to_restore:
            if p not in snap_pages:
                continue
            want = snapshot.page_data.get(p, zero_page)
            if p in self._dirty_pages or self._active_snapshot is not snapshot:
                cur_prot = self._page_prot[p]
                if not (cur_prot & MemProt.WRITE):
                    self._uc.mem_protect(p, PAGE_SIZE, prot_to_uc(cur_prot | MemProt.WRITE))
                self._uc.mem_write(p, want)
                if not (cur_prot & MemProt.WRITE):
                    self._uc.mem_protect(p, PAGE_SIZE, prot_to_uc(cur_prot))

        self._active_snapshot = snapshot
        self._dirty_pages.clear()
        return dict(snapshot.regs)

    def dirty_pages(self) -> frozenset[int]:
        return frozenset(self._dirty_pages)

    def clear_dirty_tracking(self) -> None:
        self._dirty_pages.clear()
