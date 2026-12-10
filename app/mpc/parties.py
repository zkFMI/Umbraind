from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MessageBus:
    """In-process stand-in for three independent compute parties.

    Parties only exchange named blobs. A single process can host the bus
    for the demo; that is not three operators.
    """

    _box: dict[tuple[int, int, str], object] = field(default_factory=dict)
    messages: int = 0

    def send(self, src: int, dst: int, tag: str, payload: object) -> None:
        self._box[(src, dst, tag)] = payload
        self.messages += 1

    def recv(self, src: int, dst: int, tag: str) -> object:
        return self._box[(src, dst, tag)]

    def broadcast_open(self, shares) -> None:
        for src in range(shares.shape[0]):
            for dst in range(shares.shape[0]):
                if src == dst:
                    continue
                self.send(src, dst, "open", shares[src])
