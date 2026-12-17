"""Pick the admission surface that matches the bank shape a run actually uses.

A 2p1d prefill has two shapes: the intra-node path that ordinary routing selects
(`world 8`, `home 32`, `slots 33`) and the cross-node path that concentrated
routing selects (`world 16`, `home 16`, `slots 17`).  A single-shape profile can
only ever satisfy one of them, so serving the frozen world-8 file under
`skew=100` raised

    ValueError: normal admission requires matching measured MUSA FP8 calibration

inside the scheduler, which took the whole prefill down and, from the bench side,
looked like an unexplained stream reset.

The profile document may therefore carry several surfaces. Selection is by exact
shape match: a run gets the calibration measured for the banks it is using, or it
is refused with the diff that explains why. Legacy single-shape files keep
working unchanged.
"""

from __future__ import annotations

import json

WORLD8 = "world8"
WORLD16 = "world16"
SURFACES_KEY = "surfaces"


class SurfaceError(ValueError):
    """No surface in the document matches the runtime bank shape."""


SHAPE_INVARIANT_KEYS = ("world", "home", "hidden", "intermediate", "bytes_per_expert")
SHAPE_TUNABLE_KEYS = ("slots", "alignment")


def _shape_key(shape: dict, *, ignore: tuple[str, ...] = ()) -> tuple:
    """Order-insensitive identity of a bank shape."""
    ignored = set(ignore)
    return tuple(sorted((str(key), str(value)) for key, value in (shape or {}).items() if str(key) not in ignored))


def surfaces(document: dict) -> dict[str, dict]:
    """All usable surfaces in a profile document, keyed by name."""
    found = {}
    for name, surface in (document.get(SURFACES_KEY) or {}).items():
        if isinstance(surface, dict) and surface.get("shape"):
            found[name] = surface
    if not found and document.get("shape"):
        found["legacy"] = document
    return found


def seeded_costs(profile: dict, *, shape_diff: dict, pull_diff, expected_schema: int, accepted_scopes, allow_pull_mismatch: bool):
    """The profile's measured terms used as a prior when only the path differs.

    A profile whose invariant bank geometry, scope and evidence all match, but
    which was measured through a different pull path, schema, or tunable slot /
    alignment setting (`slots`, `alignment`), still names this machine's control,
    route and transfer prices.  The pull path and replica slot count do not
    change the per-expert byte payload or per-route GEMM slope, and the copy term
    is refined from runtime frames, so the terms are usable as a prior - provided
    the caller said so and the seed is reported.  Returns None when the profile
    cannot seed.

    Excusing a tunable key needs the profile to *state* the setting it was
    calibrated at: a surface that never recorded `slots` cannot be reconciled
    with a runtime that has one, because the absent value could have been any
    capacity.  An unknown is therefore blocking, exactly like an invariant
    difference - only a measured tunable difference is a prior.
    """
    costs = profile.get("costs")
    measured_shape = profile.get("shape") or {}
    blocking_shape_diff = {}
    tunable_shape_diff = {}
    for key, val in (shape_diff or {}).items():
        if key in SHAPE_TUNABLE_KEYS and measured_shape.get(key) is not None:
            tunable_shape_diff[key] = val
        else:
            blocking_shape_diff[key] = val
    if not (allow_pull_mismatch and not blocking_shape_diff and isinstance(costs, dict) and costs
            and profile.get("scope") in (accepted_scopes or ()) and profile.get("evidence") and profile.get("schema") in (1, 2)):
        return None
    seeded = {"schema": {"expected": int(expected_schema), "measured": profile.get("schema")}}
    if tunable_shape_diff:
        seeded["shape_tunable"] = dict(tunable_shape_diff)
    if pull_diff:
        seeded.update(pull_diff)
    return dict(costs, seeded=seeded)


def select(document: dict, expected: dict) -> dict:
    """Return the surface whose shape equals `expected`.

    Prefers an exact shape match; when a runtime varies only tunable capacity /
    block-M settings (`slots`, `alignment`) while matching every invariant model
    and expert-payload dimension (`world`, `home`, `hidden`, `intermediate`,
    `bytes_per_expert`), returns the unique matching surface so `seeded_costs`
    can record the tunable diff cleanly instead of crashing the scheduler.
    """
    candidates = surfaces(document)
    if not candidates:
        raise SurfaceError("profile carries no admission surface")
    target = _shape_key(expected)
    for _name, surface in candidates.items():
        if _shape_key(surface.get("shape")) == target:
            return surface
    invariant_target = _shape_key(expected, ignore=SHAPE_TUNABLE_KEYS)
    fallback_matches = [(name, surface) for name, surface in candidates.items()
                        if _shape_key(surface.get("shape"), ignore=SHAPE_TUNABLE_KEYS) == invariant_target]
    if len(fallback_matches) == 1:
        return fallback_matches[0][1]
    diff = {}
    for name, surface in candidates.items():
        measured = surface.get("shape") or {}
        diff[name] = {
            key: {
                "expected": expected.get(key),
                "measured": measured.get(key)
            }
            for key in set(expected) | set(measured) if expected.get(key) != measured.get(key)
        }
    tried = ", ".join(sorted(candidates))
    raise SurfaceError(f"no admission surface matches runtime shape (have: {tried}); {diff}")


def _agree(values: dict[str, object], label: str):
    """The one value a set of surfaces carries, or a refusal naming them."""
    if not values:
        raise SurfaceError(f"no surface carries {label!r}")
    distinct = {}
    for name, value in values.items():
        distinct.setdefault(json.dumps(value, sort_keys=True, default=str), []).append(name)
    if len(distinct) != 1:
        groups = ["/".join(sorted(names)) for names in distinct.values()]
        raise SurfaceError(f"{label!r} differs between surfaces ({'; '.join(groups)}); a field "
                           "that is not shape-specific must be identical or it is a bug")
    return values[sorted(values)[0]]


def shared_field(document: dict, key: str, *, required: bool = True):
    """A field every surface carries the same value for, or a refusal.

    The layer schedule and the prefetch prices are properties of the model, not
    of the bank shape, so they are needed before a shape can be selected at all.
    Copying them to the envelope is what the dedupe removed; taking the first
    surface and hoping the others agree is how two shapes silently diverge.

    `required=False` is for sections a surface may legitimately not carry.  The
    2p1d profile is built from the frozen world-16 costs and has no
    `prefetch_costs`, and treating that absence as a broken document killed the
    scheduler with an uncaught `SurfaceError` the first time a batch was actually
    admitted to the planner.  An optional section that no surface carries reads
    as absent; sections that disagree are still refused, because disagreement is
    a bug in any reading.
    """
    values = {name: surface[key] for name, surface in surfaces(document).items() if key in surface}
    if not values and not required:
        return None
    return _agree(values, key)


def shared_nested(document: dict, key: str, field: str):
    """One field of a per-surface dict, taken only when the surfaces agree.

    The cost tables differ between shapes by design; a term inside them that is
    a property of the model - the routing cost, say - has to be read this way
    rather than from the first table that happens to carry it.
    """
    values = {}
    for name, surface in surfaces(document).items():
        table = surface.get(key)
        if isinstance(table, dict) and field in table:
            values[name] = table[field]
    return _agree(values, f"{key}.{field}")


def surface_for_world(document: dict, world: int, home: int, slots: int | None = None) -> dict:
    """Select a surface by the two fields the campaign's shapes differ by.

    Full selection needs the bank payload, which only exists after the FP8 banks
    are built; a layer schedule or a route cost is needed before that.  These
    fields are what the surfaces in this campaign differ by, so they are the
    cheap identity - and two surfaces that agree on them are refused, because a
    document that cannot be told apart is worse than one that is missing.
    """
    candidates = surfaces(document)
    if not candidates:
        raise SurfaceError("profile carries no admission surface")
    matches = []
    for name, surface in candidates.items():
        shape = surface.get("shape") or {}
        if (int(shape.get("world", -1)) == int(world) and int(shape.get("home", -1)) == int(home)
                and (slots is None or int(shape.get("slots", -1)) == int(slots))):
            matches.append((name, surface))
    if not matches and slots is not None:
        # When `slots` differs only because runtime `PROBEEP_MUSA_REPLICA_SLOTS`
        # changed (e.g. 16 replica slots -> slots=32 vs calibrated slots=17),
        # fall back to matching `(world, home)` if it is unique.
        for name, surface in candidates.items():
            shape = surface.get("shape") or {}
            if (int(shape.get("world", -1)) == int(world) and int(shape.get("home", -1)) == int(home)):
                matches.append((name, surface))
    if len(matches) == 1:
        return matches[0][1]
    if not matches:
        tried = ", ".join(sorted(candidates))
        raise SurfaceError(f"no surface for world={world} home={home} slots={slots} "
                           f"(have: {tried})")
    names_here = ", ".join(name for name, _surface in matches)
    raise SurfaceError(f"surfaces {names_here} agree on world={world} home={home}; the shape "
                       "key cannot choose between them, so it is refused rather than guessed")


def names(document: dict) -> list[str]:
    return sorted(surfaces(document))
