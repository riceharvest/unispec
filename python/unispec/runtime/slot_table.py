"""Zero-sync pinned `SlotTable` mapping engine `req_id` -> `slot_id` (`0..max_slots-1`) with `-1` overflow."""

from __future__ import annotations

from typing import Hashable, Sequence

import torch


class SlotTable:
    """CPU `req_id -> slot_id` allocator with pre-allocated pinned H2D staging buffer (zero CUDA sync)."""

    def __init__(self, max_slots: int, device: torch.device | str = "cuda") -> None:
        self.max_slots = max(1, int(max_slots))
        self.device = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
        self._req_to_slot: dict[Hashable, int] = {}
        self._free: list[int] = list(range(self.max_slots - 1, -1, -1))
        self._warmed: set[int] = set()

        pin = self.device.type == "cuda"
        self._host_buf = torch.empty(self.max_slots * 2, dtype=torch.int32, pin_memory=pin)
        self._dev_buf = torch.empty(self.max_slots * 2, dtype=torch.int32, device=self.device)

    def get_or_alloc(self, req_id: Hashable) -> tuple[int, bool]:
        """Return `(slot_id, is_new)`. Returns `(-1, False)` on graceful overflow."""
        sid = self._req_to_slot.get(req_id)
        if sid is not None:
            return sid, False
        if not self._free:
            return -1, False
        sid = self._free.pop()
        self._req_to_slot[req_id] = sid
        return sid, True

    def is_warmed(self, slot_id: int) -> bool:
        return slot_id >= 0 and slot_id in self._warmed

    def mark_warmed(self, slot_id: int) -> None:
        if slot_id >= 0:
            self._warmed.add(slot_id)

    def stage_slots(self, slot_ids: Sequence[int]) -> torch.Tensor:
        """Non-blocking pinned H2D transfer -> `int32[B]` on `self.device` (0 host-device syncs)."""
        B = len(slot_ids)
        if B == 0:
            return self._dev_buf[:0]
        if B > self._host_buf.numel():
            pin = self.device.type == "cuda"
            self._host_buf = torch.empty(B * 2, dtype=torch.int32, pin_memory=pin)
            self._dev_buf = torch.empty(B * 2, dtype=torch.int32, device=self.device)
        for i, sid in enumerate(slot_ids):
            self._host_buf[i] = int(sid)
        self._dev_buf[:B].copy_(self._host_buf[:B], non_blocking=True)
        return self._dev_buf[:B]

    def release(self, req_ids: Sequence[Hashable]) -> torch.Tensor:
        """Free slots for completed/preempted/retracted requests and return staged `int32` freed slot IDs."""
        freed: list[int] = []
        for rid in req_ids:
            sid = self._req_to_slot.pop(rid, None)
            if sid is not None:
                self._warmed.discard(sid)
                self._free.append(sid)
                freed.append(sid)
        return self.stage_slots(freed)

    def reset_all(self) -> None:
        """Reset all slot mappings after engine `profile_run` / warmup."""
        self._req_to_slot.clear()
        self._warmed.clear()
        self._free = list(range(self.max_slots - 1, -1, -1))
