"""Lightweight timing of named training operations."""

from collections import Counter
from contextlib import contextmanager
from time import perf_counter

import torch


class Profile:
    def __init__(self, device: torch.device | str = "cpu", mode: str = "detailed") -> None:
        if mode not in {"normal", "detailed"}:
            raise ValueError(f"Unknown profiling mode: {mode}")
        self.device = torch.device(device)
        self.mode = mode
        self.seconds: Counter[str] = Counter()
        self.calls: Counter[str] = Counter()

    @contextmanager
    def measure(self, name: str, *, synchronize: bool = False):
        sync = synchronize and self.mode == "detailed" and self.device.type == "cuda"
        if sync:
            torch.cuda.synchronize(self.device)
        start = perf_counter()
        try:
            yield
        finally:
            if sync:
                torch.cuda.synchronize(self.device)
            self.seconds[name] += perf_counter() - start
            self.calls[name] += 1

    def as_dict(self) -> dict:
        return {name: {"seconds": seconds, "calls": self.calls[name]}
                for name, seconds in self.seconds.items()}
