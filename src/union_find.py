"""Union-Find storage for provisional CCL label equivalences.

The implementation uses Python lists because labels are created lazily during
the first pass. List append is simple, deterministic, and amortized O(1).
"""

from __future__ import annotations


class UnionFind:
    """Dynamic disjoint-set union with path compression and union by rank.

    The two-pass CCL algorithm creates provisional labels on demand. Each call
    to ``make_set`` returns the next zero-based provisional label. The lists are
    intentionally kept as Python lists rather than preallocated arrays because
    the actual number of provisional labels is not known until scanning.
    """

    def __init__(self) -> None:
        self.parent: list[int] = []
        self.rank: list[int] = []

    def make_set(self) -> int:
        """Create a new singleton label and return its provisional ID."""
        label = len(self.parent)
        self.parent.append(label)
        self.rank.append(0)
        return label

    def find(self, x: int) -> int:
        """Return the canonical root for ``x`` with path compression."""
        root = x
        while self.parent[root] != root:
            root = self.parent[root]

        # Compress the path after finding the root so later lookups are cheap.
        while self.parent[x] != x:
            parent = self.parent[x]
            self.parent[x] = root
            x = parent

        return root

    def union(self, a: int, b: int) -> int:
        """Merge the sets containing ``a`` and ``b`` and return the root."""
        root_a = self.find(a)
        root_b = self.find(b)

        if root_a == root_b:
            return root_a

        rank_a = self.rank[root_a]
        rank_b = self.rank[root_b]

        # Keep shallower trees under deeper trees; tie-break by label for stable
        # behavior across runs.
        if rank_a < rank_b:
            root_a, root_b = root_b, root_a
        elif rank_a == rank_b and root_b < root_a:
            root_a, root_b = root_b, root_a

        self.parent[root_b] = root_a
        if rank_a == rank_b:
            self.rank[root_a] += 1

        return root_a

    def __len__(self) -> int:
        return len(self.parent)
