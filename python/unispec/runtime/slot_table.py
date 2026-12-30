"""Zero-sync pinned `SlotTable` mapping engine `req_id` -> `slot_id` (`0..max_slots-1`) with `-1` overflow."""

from __future__ import annotations

from typing import Any, Hashable, Sequence

import torch


class SlotTable:
    """CPU `req_id -> slot_id` allocator with ring-buffered pinned H2D staging (zero DMA race, zero sync)."""

    def __init__(
        self,
        max_slots: int,
        device: torch.device | str = "cuda",
        *,
        ring_size: int = 4,
    ) -> None:
        self.max_slots = max(1, int(max_slots))
        self.device = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
        self._req_to_slot: dict[Hashable, int] = {}
        self._req_to_tenant: dict[Hashable, str] = {}
        self._free: list[int] = list(range(self.max_slots - 1, -1, -1))
        self._warmed: set[int] = set()

        self._ring_size = max(2, int(ring_size))
        self._ring_idx = 0
        pin = self.device.type == "cuda"
        init_cap = self.max_slots * 2
        self._host_ring: list[torch.Tensor] = [
            torch.empty(init_cap, dtype=torch.int32, pin_memory=pin) for _ in range(self._ring_size)
        ]
        self._dev_ring: list[torch.Tensor] = [
            torch.empty(init_cap, dtype=torch.int32, device=self.device) for _ in range(self._ring_size)
        ]
        self._ring_events: list[Any] = [
            torch.cuda.Event() if pin else None for _ in range(self._ring_size)
        ]
        self._ring_event_recorded: list[bool] = [False] * self._ring_size

    @property
    def _host_buf(self) -> torch.Tensor:
        return self._host_ring[self._ring_idx]

    @property
    def _dev_buf(self) -> torch.Tensor:
        return self._dev_ring[self._ring_idx]

    def get_or_alloc(self, req_id: Hashable, *, tenant_id: str | None = None) -> tuple[int, bool]:
        """Return `(slot_id, is_new)`. Returns `(-1, False)` on graceful overflow."""
        sid = self._req_to_slot.get(req_id)
        if sid is not None:
            if tenant_id is not None:
                self._req_to_tenant[req_id] = str(tenant_id)
            return sid, False
        if not self._free:
            return -1, False
        sid = self._free.pop()
        self._req_to_slot[req_id] = sid
        if tenant_id is not None:
            self._req_to_tenant[req_id] = str(tenant_id)
        return sid, True

    def get_tenant(self, req_id: Hashable) -> str | None:
        return self._req_to_tenant.get(req_id)

    def req_ids_for_tenant(self, tenant_id: str) -> list[Hashable]:
        tid = str(tenant_id)
        return [rid for rid, t in self._req_to_tenant.items() if t == tid]

    def is_warmed(self, slot_id: int) -> bool:
        return slot_id >= 0 and slot_id in self._warmed

    def mark_warmed(self, slot_id: int) -> None:
        if slot_id >= 0:
            self._warmed.add(slot_id)

    def stage_slots(self, slot_ids: Sequence[int]) -> torch.Tensor:
        """Non-blocking ring-buffered pinned H2D transfer -> `int32[B]` on `self.device` (DMA-race-free)."""
        B = len(slot_ids)
        idx = self._ring_idx
        self._ring_idx = (idx + 1) % self._ring_size
        dev_buf = self._dev_ring[idx]
        if B == 0:
            return dev_buf[:0]

        is_cuda = self.device.type == "cuda"
        is_capturing = is_cuda and torch.cuda.is_current_stream_capturing()
        ev = self._ring_events[idx]
        if is_cuda and not is_capturing and ev is not None and self._ring_event_recorded[idx]:
            # Non-blocking query first; only synchronize if all `ring_size` buffers are still in flight.
            if not ev.query():
                ev.synchronize()

        host_buf = self._host_ring[idx]
        if B > host_buf.numel():
            new_cap = max(B * 2, self.max_slots * 2)
            host_buf = torch.empty(new_cap, dtype=torch.int32, pin_memory=is_cuda)
            dev_buf = torch.empty(new_cap, dtype=torch.int32, device=self.device)
            self._host_ring[idx] = host_buf
            self._dev_ring[idx] = dev_buf
            self._ring_event_recorded[idx] = False

        for i, sid in enumerate(slot_ids):
            host_buf[i] = int(sid)
        out = dev_buf[:B]
        out.copy_(host_buf[:B], non_blocking=is_cuda)
        if is_cuda and not is_capturing and ev is not None:
            ev.record(torch.cuda.current_stream(self.device))
            self._ring_event_recorded[idx] = True
        return out

    def release(self, req_ids: Sequence[Hashable]) -> torch.Tensor:
        """Free slots for completed/preempted/retracted requests and return staged `int32` freed slot IDs."""
        freed: list[int] = []
        for rid in req_ids:
            self._req_to_tenant.pop(rid, None)
            sid = self._req_to_slot.pop(rid, None)
            if sid is not None:
                self._warmed.discard(sid)
                self._free.append(sid)
                freed.append(sid)
        return self.stage_slots(freed)

    def reset_all(self) -> None:
        """Reset all slot mappings after engine `profile_run` / warmup."""
        self._req_to_slot.clear()
        self._req_to_tenant.clear()
        self._warmed.clear()
        self._free = list(range(self.max_slots - 1, -1, -1))
