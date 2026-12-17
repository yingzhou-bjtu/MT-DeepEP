"""Bounded expert residency with transactional weight updates."""
from dataclasses import dataclass, replace


def replica_transfer_rounds(transfers, home_experts):
    """Partition a global transfer schedule into disjoint rank pairs."""
    rounds, occupied = [], []
    for transfer in transfers:
        destination, _, expert = transfer
        endpoints = {destination, expert // home_experts}
        for batch, ranks in zip(rounds, occupied):
            if endpoints.isdisjoint(ranks):
                batch.append(transfer)
                ranks.update(endpoints)
                break
        else:
            rounds.append([transfer])
            occupied.append(endpoints)
    return rounds


@dataclass(frozen=True)
class ReplicaUpdate:
    generation: int
    weight_version: int
    residents: tuple[tuple[int, ...], ...]
    route_map: tuple[int, ...]
    transfers: tuple[tuple[int, int, int], ...]
    # Set only by the direct ``prepare`` path.  Admission/resident fallback
    # transactions deliberately leave this unset because their route map is a
    # filtered view of the requested layout.
    request_key: tuple[tuple[int, ...], ...] | None = None


class ReplicaCache:
    """Prepare mappings, transfer missing weights, then commit before dispatch.

    A caller must serialize updates with expert execution and advance
    weight_version whenever its home weight bank changes. A failed transfer
    requires invalidate() before retrying because destination writes may be partial.
    """

    def __init__(self, world_size: int, home_experts: int, replica_slots: int):
        if min(world_size, home_experts, replica_slots) <= 0:
            # Name the knob, not just the symptom.  Setting
            # PROBEEP_MUSA_REPLICA_SLOTS=0 to collapse the slot namespace kills
            # every DP/EP rank with this message deep inside cache construction,
            # which reads like a model problem rather than a configuration one.
            raise ValueError("cache dimensions must be positive "
                             f"(world_size={world_size}, home_experts={home_experts}, "
                             f"replica_slots={replica_slots}; a zero replica_slots is not a "
                             "supported configuration - PROBEEP_MUSA_REPLICA_SLOTS must be "
                             ">= 1, because the executor's global slot namespace always "
                             "reserves at least one replica slot)")
        self.world_size = world_size
        self.home_experts = home_experts
        self.replica_slots = replica_slots
        self.residents = tuple(tuple([-1] * replica_slots) for _ in range(world_size))
        self.weight_version = None
        self.generation = 0
        self._batch_freeze = None
        # The normal planner often emits the same placement for adjacent
        # layers.  Keep only the last committed direct request; a pending or
        # failed transaction must never be reused.
        self._committed_request = None
        self._committed_route_map = None

    def _validate_requested(self, requested):
        if len(requested) != self.world_size or any(len(row) != self.replica_slots for row in requested):
            raise ValueError("replica request shape mismatch")
        experts = self.world_size * self.home_experts
        if any(expert < -1 or expert >= experts for row in requested for expert in row):
            raise ValueError("replica expert outside the home weight bank")

    def prepare(self, requested: list[list[int]], weight_version: int, *, resident_fn=None) -> ReplicaUpdate:
        self._validate_requested(requested)
        request_key = tuple(tuple(row) for row in requested)
        if (resident_fn is None and self.weight_version == weight_version and self._committed_request == request_key
                and self._committed_route_map is not None):
            return ReplicaUpdate(self.generation, weight_version, self.residents, self._committed_route_map, (), request_key)
        slots = self.home_experts + self.replica_slots
        residents, route_map, transfers = [], [], []
        for destination, row in enumerate(requested):
            bank = list(self.residents[destination]) if weight_version == self.weight_version else [-1] * self.replica_slots
            wanted = set(expert for expert in row if expert >= 0 and expert // self.home_experts != destination)
            retained = {
                expert: slot
                for slot, expert in enumerate(bank)
                if expert in wanted and (resident_fn is None or resident_fn(int(destination), int(self.home_experts + slot), int(expert)))
            }
            available = iter(slot for slot in range(self.replica_slots) if slot not in retained.values())
            for expert in row:
                if expert not in wanted or expert in retained:
                    continue
                slot = next(available)
                bank[slot] = expert
                retained[expert] = slot
                transfers.append((destination, self.home_experts + slot, expert))
            mapping = list(range(slots))
            for logical_slot, expert in enumerate(row):
                if expert < 0:
                    continue
                if expert // self.home_experts == destination:
                    mapping[self.home_experts + logical_slot] = expert % self.home_experts
                else:
                    mapping[self.home_experts + logical_slot] = self.home_experts + retained[expert]
            route_map.extend(destination * slots + slot for slot in mapping)
            residents.append(tuple(bank))
        return ReplicaUpdate(self.generation, weight_version, tuple(residents), tuple(route_map), tuple(transfers), request_key)

    def acquire_batch_freeze(self, token):
        if token is None:
            raise ValueError("batch freeze token is required")
        if self._batch_freeze is not None:
            raise RuntimeError("replica placement already frozen")
        self._batch_freeze = token

    def release_batch_freeze(self, token):
        if token is None or token is not self._batch_freeze:
            raise RuntimeError("replica placement freeze token is stale")
        self._batch_freeze = None

    def commit(self, update: ReplicaUpdate) -> None:
        if self._batch_freeze is not None:
            raise RuntimeError("cannot commit replica placement while batch is frozen")
        if update.generation != self.generation:
            raise ValueError("stale replica update")
        self.residents = update.residents
        self.weight_version = update.weight_version
        self.generation += 1
        if update.request_key is None:
            self._committed_request = None
            self._committed_route_map = None
        else:
            self._committed_request = update.request_key
            self._committed_route_map = update.route_map

    def prepare_admitted(self, requested, admitted, weight_version, *, resident_fn=None) -> ReplicaUpdate:
        """Resolve rejected logical slots to home without evicting valid residents."""
        self._validate_requested(requested)
        admitted = set(admitted)
        candidates = {(dst, expert) for dst, row in enumerate(requested) for expert in row if expert >= 0}
        if not admitted <= candidates:
            raise ValueError("admitted expert was not requested")
        filtered = [[expert if (dst, expert) in admitted else -1 for expert in row] for dst, row in enumerate(requested)]
        update = self.prepare(filtered, weight_version, resident_fn=resident_fn)
        slots = self.home_experts + self.replica_slots
        mapping = list(update.route_map)
        for dst, row in enumerate(requested):
            for slot, expert in enumerate(row):
                if expert >= 0 and (dst, expert) not in admitted:
                    owner, local = divmod(expert, self.home_experts)
                    mapping[dst * slots + self.home_experts + slot] = owner * slots + local
        return replace(update, route_map=tuple(mapping), request_key=None)

    def prepare_resident(self, requested, weight_version) -> ReplicaUpdate:
        """Keep valid residents; send cache misses to their immutable home slots."""
        self._validate_requested(requested)
        residents = (self.residents if weight_version == self.weight_version else tuple(
            tuple([-1] * self.replica_slots) for _ in range(self.world_size)))
        slots = self.home_experts + self.replica_slots
        route_map = []
        for destination, row in enumerate(requested):
            mapping = list(range(destination * slots, (destination + 1) * slots))
            for logical_slot, expert in enumerate(row):
                if expert < 0:
                    continue
                owner, home_slot = divmod(expert, self.home_experts)
                if owner != destination and expert in residents[destination]:
                    physical = self.home_experts + residents[destination].index(expert)
                    mapping[self.home_experts + logical_slot] = destination * slots + physical
                else:
                    mapping[self.home_experts + logical_slot] = owner * slots + home_slot
            route_map.extend(mapping)
        return ReplicaUpdate(self.generation, weight_version, residents, tuple(route_map), ())

    def resolve_ready_routes(self, update, requested, ranks_per_server, ready_fn):
        """Keep cross-server routes on their owners until physical slots are ready."""
        self._validate_requested(requested)
        if ranks_per_server < 1:
            raise ValueError("ranks_per_server must be positive")
        slots = self.home_experts + self.replica_slots
        mapping = list(update.route_map)
        if len(mapping) != self.world_size * slots:
            raise ValueError("replica route map shape mismatch")
        rewrites = 0
        for destination, row in enumerate(requested):
            for logical_slot, expert in enumerate(row):
                if expert < 0:
                    continue
                owner, home_slot = divmod(expert, self.home_experts)
                if owner // ranks_per_server == destination // ranks_per_server:
                    continue
                index = destination * slots + self.home_experts + logical_slot
                home_route = owner * slots + home_slot
                if mapping[index] == home_route:
                    continue
                target, physical_slot = divmod(mapping[index], slots)
                if (target != destination or physical_slot < self.home_experts
                        or update.residents[target][physical_slot - self.home_experts] != expert):
                    raise ValueError("replica route does not match its physical resident")
                if not ready_fn(target, physical_slot):
                    mapping[index] = home_route
                    rewrites += 1
        return (replace(update, route_map=tuple(mapping), request_key=None) if rewrites else update, rewrites)

    def invalidate(self) -> None:
        if self._batch_freeze is not None:
            raise RuntimeError("cannot invalidate replica placement while batch is frozen")
        self.residents = tuple(tuple([-1] * self.replica_slots) for _ in range(self.world_size))
        self.weight_version = None
        self.generation += 1
        self._committed_request = None
        self._committed_route_map = None
