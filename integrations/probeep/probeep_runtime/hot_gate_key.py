"""Profile keys for the hot-gate calibration surface.

A threshold measured on one model and one card type must not silently apply to
another: the break-even share depends on the expert geometry (world, experts,
hidden, ffn, topk) and on what the kernel costs on the card in use.  The shape
key alone answers "same parallelism and same model width", which is not the same
question.

The legacy shape-only key is retained because a surface measured before this
module existed is keyed that way; a strict key is additive, so a deployment can
adopt it without discarding a valid measurement, and the caller decides which one
to look up first.
"""

from __future__ import annotations

import hashlib
import re

_CARD_ALIASES = (
    ("s5000", "s5000"),
    ("s4000", "s4000"),
    ("s3000", "s3000"),
    ("s80", "s80"),
    ("mtt", "mtt"),
)


def shape_key(*, world, home, num_experts, intermediate, topk):
    """Shape and parallelism only: the historical key format."""
    return (f"w{int(world)}e{int(num_experts)}h{int(home)}"
            f"i{int(intermediate)}k{int(topk)}")


def model_hash(model_path):
    """Short, stable hash of the model identity (the path it loads from)."""
    if not model_path:
        return "nomodel"
    normalized = str(model_path).rstrip("/")
    return hashlib.sha1(normalized.encode()).hexdigest()[:8]


def card_slug(device_name):
    """Normalise a MUSA device name to a profile-safe card slug."""
    if not device_name:
        return "unknown"
    lowered = str(device_name).lower()
    for needle, slug in _CARD_ALIASES:
        if needle in lowered:
            return slug
    cleaned = re.sub(r"[^a-z0-9]+", "-", lowered).strip("-")
    return cleaned or "unknown"


def strict_key(*, world, home, num_experts, intermediate, topk, model_path=None, card=None):
    """Shape, model identity and card type: invalidates on any of them."""
    shape = shape_key(world=world, home=home, num_experts=num_experts, intermediate=intermediate, topk=topk)
    return f"{shape}@{model_hash(model_path)}@{card_slug(card)}"


def candidates(*, strict, legacy):
    """Lookup order for a profile table, most specific first."""
    order = []
    for key in (strict, legacy):
        if key and key not in order:
            order.append(key)
    return order
