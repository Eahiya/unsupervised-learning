"""Apriori: find items that often occur together, and rules between them.

An itemset is frequent if enough transactions contain it. Every subset of a
frequent itemset must also be frequent, so larger sets are built only from
smaller frequent ones. Rules such as {bread} -> {butter} are measured by:
  support    - share of transactions containing all the items
  confidence - share of transactions with the left side that have the right
  lift       - confidence compared with chance (above 1: positively linked)
"""

from itertools import combinations


class Apriori:
    def __init__(self, min_support=0.3, min_confidence=0.6):
        self.min_support = min_support
        self.min_confidence = min_confidence

    def _frequent(self, candidates, transactions):
        found = {}
        for itemset in candidates:
            support = sum(itemset <= t for t in transactions) / len(transactions)
            if support >= self.min_support:
                found[itemset] = support
        return found

    def fit(self, transactions):
        transactions = [frozenset(t) for t in transactions]
        level = self._frequent(
            {frozenset([item]) for t in transactions for item in t}, transactions
        )
        self.itemsets = {}
        while level:
            self.itemsets.update(level)
            size = len(next(iter(level))) + 1
            candidates = {
                a | b for a, b in combinations(level, 2) if len(a | b) == size
            }
            # Prune candidates that contain an infrequent subset.
            candidates = {
                c
                for c in candidates
                if all(frozenset(s) in level for s in combinations(c, size - 1))
            }
            level = self._frequent(candidates, transactions)
        return self

    def rules(self):
        """Rules as dictionaries, strongest lift first."""
        found = []
        for itemset, support in self.itemsets.items():
            for size in range(1, len(itemset)):
                for left in map(frozenset, combinations(sorted(itemset), size)):
                    right = itemset - left
                    confidence = support / self.itemsets[left]
                    if confidence >= self.min_confidence:
                        found.append(
                            {
                                "if": sorted(left),
                                "then": sorted(right),
                                "support": support,
                                "confidence": confidence,
                                "lift": confidence / self.itemsets[right],
                            }
                        )
        return sorted(found, key=lambda r: (-r["lift"], r["if"], r["then"]))
