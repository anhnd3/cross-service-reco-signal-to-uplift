"""Fixed vocabulary of (domain, subdomain, action) cells.

Feature columns are generated from the vocabulary, not from the data, so every origin and both
implementation paths produce exactly the same columns in the same order. Interim writing fails when
an unseen cell appears (hard failure, plan section 10).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

NO_SUB = "-"  # subdomain placeholder where the source has none (offers, marketplace `like`)


@dataclass(frozen=True)
class Vocab:
    cells: tuple[tuple[str, str, str], ...]  # (domain, subdomain, action)

    @property
    def domains(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(c[0] for c in self.cells))

    def cells_of(self, domain: str) -> tuple[tuple[str, str], ...]:
        return tuple((s, a) for d, s, a in self.cells if d == domain)

    def actions_of(self, domain: str) -> tuple[str, ...]:
        return tuple(dict.fromkeys(a for _, a in self.cells_of(domain)))

    def hash(self) -> str:
        return hashlib.sha256(repr(self.cells).encode()).hexdigest()[:12]


def _cells(domain: str, subs: tuple[str, ...], actions: tuple[str, ...]):
    return tuple((domain, s, a) for s in subs for a in actions)


# Observed on all 227 days of T-ECD Small (M1a action table): 13 + 16 + 4 = 33 cells
TECD = Vocab(
    (
        *(("retail", s, a) for s in ("catalog", "i2i", "main", "search") for a in ("view", "click", "added_to_cart")),
        ("retail", "other", "order"),
        *(("marketplace", s, a) for s in ("catalog", "i2i", "other", "search", "u2i") for a in ("view", "click", "clickout")),
        ("marketplace", NO_SUB, "like"),
        *(("offers", NO_SUB, a) for a in ("view", "click", "clickout", "like")),
    )
)
