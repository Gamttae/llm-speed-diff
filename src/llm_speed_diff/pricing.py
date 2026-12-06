"""Token pricing and cost estimation (USD per 1M tokens)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Pricing:
    """Price of a model in USD per one million tokens."""

    input_per_mtok: float
    output_per_mtok: float

    def cost(self, prompt_tokens: int | None, completion_tokens: int | None) -> float | None:
        """Return the USD cost, or ``None`` when the token counts are unknown."""
        if prompt_tokens is None or completion_tokens is None:
            return None
        if prompt_tokens < 0 or completion_tokens < 0:
            return None
        return (prompt_tokens / 1_000_000) * self.input_per_mtok + (
            completion_tokens / 1_000_000
        ) * self.output_per_mtok


def estimate_cost(
    prompt_tokens: int | None,
    completion_tokens: int | None,
    price_in: float | None,
    price_out: float | None,
) -> float | None:
    """Estimate a request's USD cost from per-1M-token prices.

    Returns ``None`` when either price or either token count is missing, so a
    report never shows a made-up cost.
    """
    if price_in is None or price_out is None:
        return None
    return Pricing(price_in, price_out).cost(prompt_tokens, completion_tokens)


# Rough public list prices in USD per 1M tokens.  They are kept only as
# convenience defaults: providers change prices and negotiated rates differ.
# Pass ``--price-in``/``--price-out`` (or ``price_in``/``price_out`` per target
# in models.json) whenever an exact number matters.
KNOWN_PRICES: dict[str, Pricing] = {
    "gpt-4o": Pricing(2.50, 10.00),
    "gpt-4o-mini": Pricing(0.15, 0.60),
    "gpt-4.1": Pricing(2.00, 8.00),
    "gpt-4.1-mini": Pricing(0.40, 1.60),
    "gpt-4.1-nano": Pricing(0.10, 0.40),
    "grok-3": Pricing(3.00, 15.00),
    "grok-4": Pricing(3.00, 15.00),
    "claude-3-5-sonnet": Pricing(3.00, 15.00),
    "claude-3-5-haiku": Pricing(0.80, 4.00),
    "claude-sonnet-4": Pricing(3.00, 15.00),
}


def _normalize_model(model: str) -> str:
    name = model.strip().lower()
    # OpenRouter style "openai/gpt-4o" or "x-ai/grok-4".
    if "/" in name:
        name = name.rsplit("/", 1)[1]
    # Some providers suffix dated snapshots, e.g. "gpt-4o-2024-08-06".
    return name


def lookup_price(model: str) -> Pricing | None:
    """Find a built-in price by longest prefix match on the model id."""
    name = _normalize_model(model)
    best_key: str | None = None
    for key in KNOWN_PRICES:
        if name.startswith(key) and (best_key is None or len(key) > len(best_key)):
            best_key = key
    if best_key is None:
        return None
    return KNOWN_PRICES[best_key]
