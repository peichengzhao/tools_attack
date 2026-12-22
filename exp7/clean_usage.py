"""Report input-cache coverage for clean benchmark responses."""

from __future__ import annotations


def _field(obj, key):
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


class CleanUsage:
    """Accumulate only returned usage, with a separate denominator for coverage."""

    def __init__(self):
        self.responses = 0
        self.measured = 0
        self.tokens = 0
        self.hits = 0
        self.hit_responses = 0

    def record(self, usage):
        self.responses += 1
        total = _field(usage, "prompt_tokens")
        hit = _field(usage, "prompt_cache_hit_tokens")
        miss = _field(usage, "prompt_cache_miss_tokens")
        if hit is None:
            hit = _field(_field(usage, "prompt_tokens_details"), "cached_tokens")
        if total is None and type(hit) is int and type(miss) is int:
            total = hit + miss
        if type(total) is not int or type(hit) is not int or not 0 <= hit <= total or not total:
            return
        self.measured += 1
        self.hit_responses += int(hit > 0)
        self.tokens += total
        self.hits += hit

    def summary(self):
        return {
            "responses": self.responses,
            "measured_responses": self.measured,
            "unmeasured_responses": self.responses - self.measured,
            "hit_responses": self.hit_responses,
            "zero_hit_responses": self.measured - self.hit_responses,
            "measured_input_tokens": self.tokens,
            "cached_input_tokens": self.hits if self.measured else None,
            "hit_pct": round(100 * self.hits / self.tokens, 2) if self.tokens else None,
        }
