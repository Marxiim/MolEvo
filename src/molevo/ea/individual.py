from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Individual:
    smiles: str
    rating: Optional[float] = None   # ocjena čovjeka = fitness
    sdf: Optional[str] = None        # keširana 3D struktura
    generation: int = 0
    parents: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_rated(self) -> bool:
        return self.rating is not None