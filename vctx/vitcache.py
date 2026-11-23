"""Segment-level cache of vision-encoder outputs, keyed by a content hash. Exact (no approximation)."""


class ViTCache:
    def __init__(self):
        self.store = {}
        self.hits = 0
        self.misses = 0

    def get(self, key):
        v = self.store.get(key)
        if v is None:
            self.misses += 1
        else:
            self.hits += 1
        return v

    def put(self, key, value):
        self.store[key] = value

    def clear(self):
        self.store.clear()
