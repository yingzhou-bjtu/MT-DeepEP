"""Reuse stable placement only for identical per-source expert counts."""
import torch
from dataclasses import dataclass
from contextvars import ContextVar

_batch_execution = ContextVar("probeep_batch_placement_execution", default=None)


def current_batch_placement_execution():
    return _batch_execution.get()


class BatchPlacementExecution:
    """Own a voted certificate for one explicit eager root-forward call."""

    def __init__(self, certificate):
        self.certificate = certificate
        self.state = "new"

    def runtime_options(self, runtime, *, batch_id, layer_id):
        certificate = self.certificate
        if self.state != "running" or current_batch_placement_execution() is not self:
            raise RuntimeError("batch execution is not active")
        index = certificate.cursor
        if (certificate.state != "voted" or batch_id != certificate.batch_id or type(batch_id) is not int or type(layer_id) is not int
                or index >= len(certificate.layers) or certificate.layers[index] != layer_id
                or (certificate.runtimes[index] is not runtime
                    and not (certificate.runtimes[index] is None and certificate.flags[index] is False))):
            raise RuntimeError("adapter batch identity, layer order or runtime differs")
        return {"normal_reuse_certificate": certificate, "normal_reuse_batch_id": batch_id, "normal_reuse_layer_id": layer_id}

    def claim_official(self, layer_id, *, batch_id=None, globally_agreed=False, data_group=None):
        if self.state != "running" or current_batch_placement_execution() is not self:
            raise RuntimeError("batch execution is not active")
        if (type(batch_id) is not int or batch_id != self.certificate.batch_id or globally_agreed is not True
                or data_group is not self.certificate.manifest.data_group):
            raise RuntimeError("official early return requires the existing all-rank gate proof")
        self.certificate.consume_official(batch_id=batch_id, layer_id=layer_id)

    def official(self, layer_id, function, *args, batch_id=None, globally_agreed=False, data_group=None):
        self.claim_official(layer_id, batch_id=batch_id, globally_agreed=globally_agreed, data_group=data_group)
        return function(*args)

    def run(self, function, *args, **kwargs):
        if (self.state != "new" or self.certificate.state != "voted" or current_batch_placement_execution() is not None):
            raise RuntimeError("root batch execution requires a fresh voted, non-nested scope")
        self.state = "running"
        context = _batch_execution.set(self)
        try:
            result = function(*args, **kwargs)
            self.certificate.finish()
        except BaseException as original:
            try:
                if self.certificate.state in ("prepared", "voted", "failed"):
                    self.certificate.release()
            except BaseException as cleanup:
                self.state = "pinned"
                error = RuntimeError("root batch failed and its freezes could not be released")
                error.cleanup_error = cleanup
                raise error from original
            self.state = "aborted"
            raise
        finally:
            _batch_execution.reset(context)
        self.state = "finished"
        return result


def normal_root_shape_key(input_ids, positions, forward_batch):
    shapes = (tuple(input_ids.shape), tuple(positions.shape))
    if any(type(value) is not int or value < 0 for shape in shapes for value in shape):
        return None
    counts = getattr(forward_batch, "global_num_tokens_cpu", None)
    if counts is not None:
        if type(counts) not in (tuple, list) or any(type(v) is not int or v < 0 for v in counts):
            return None
        counts = tuple(counts)
    padding = getattr(forward_batch, "dp_padding_mode", None)
    name = None if padding is None else getattr(padding, "name", None)
    if padding is not None and type(name) is not str:
        return None
    return shapes, counts, name, str(input_ids.dtype), str(positions.dtype)


def install_model_runner_batch_registration(runner_type, register):
    """Patch verified initialize() completion; caller owns opt-in policy."""
    import functools
    if getattr(runner_type, "_probeep_batch_registration", None) is not None:
        raise RuntimeError("model runner batch registration already installed")
    original = runner_type.initialize

    @functools.wraps(original)
    def initialize(runner, *args, **kwargs):
        result = original(runner, *args, **kwargs)
        if getattr(runner, "model", None) is None:
            raise RuntimeError("model runner did not expose its loaded root model")
        runner._probeep_batch_registry = register(runner)
        return result

    runner_type.initialize = initialize
    runner_type._probeep_batch_registration = register


class BatchPlacementRegistry:
    """Full root module list plus a live lookup into the existing lazy states."""

    def __init__(self, model, layer_type, lookup, data_group, control_group, *, validator=None):
        self.model = model
        self.manifest = BatchPlacementManifest.from_model(model, layer_type, data_group, control_group, validator=validator)
        self.modules = tuple(module for _, module in model.named_modules(remove_duplicate=False) if isinstance(module, layer_type))
        if tuple(module.layer_id for module in self.modules) != self.manifest.layers:
            raise RuntimeError("model changed while registering its batch manifest")
        self.lookup = lookup
        self.last_execution = None
        self.last_flags = None
        self.last_shape_key = None
        self.last_runtimes = ()
        self.failed = False
        self.legacy_batches = 0
        self.certified_batches = 0

    def run(self, batch_id, function, *args, shape_key=None, **kwargs):
        if self.failed or (self.last_execution is not None and self.last_execution.state == "pinned"):
            raise RuntimeError("root registry retains a failed or pinned batch")
        runtimes = tuple(self.lookup(module) for module in self.modules)
        self.last_runtimes = runtimes
        stable_shape = shape_key is not None and shape_key == self.last_shape_key
        eligibility = tuple(stable_shape and runtime is not None and getattr(runtime, "_normal_cross_server_active", None) is True
                            and getattr(runtime, "weight_ipc", object()) is None and getattr(runtime, "gpu_replica_cache", object()) is None
                            and getattr(runtime, "metadata", None) is self.manifest.data_group
                            and getattr(runtime, "reuse_metadata", None) is self.manifest.control_group for runtime in runtimes)
        certificate = BatchPlacementCertificate(self.manifest, runtimes)
        try:
            certificate.prepare(batch_id, eligibility=eligibility)
            flags = certificate.vote(self.manifest.control_group)
        except BaseException:
            self.failed = True
            if certificate.state in ("prepared", "voted", "failed"):
                certificate.release()
            raise
        self.last_flags = flags
        if not any(flags):
            # Cold/warmup and all-veto cases execute the unchanged path with no
            # context. They must not claim a completed cached certificate.
            certificate.release()
            result = function(*args, **kwargs)
            self.legacy_batches += 1
            self.last_shape_key = shape_key
            return result
        execution = BatchPlacementExecution(certificate)
        self.last_execution = execution
        result = execution.run(function, *args, **kwargs)
        self.certified_batches += 1
        self.last_shape_key = shape_key
        return result


def collect_normal_moe_layer_ids(model, layer_type):
    """Traverse the actual root model, never the lazy runtime-state dictionary."""
    if not callable(getattr(model, "named_modules", None)):
        raise ValueError("batch manifest requires the root model")
    layers = []
    for _, module in model.named_modules(remove_duplicate=False):
        if isinstance(module, layer_type):
            layer = getattr(module, "layer_id", None)
            if type(layer) is not int or not 0 <= layer < 2**63:
                raise ValueError("MoE layer requires a nonnegative host int64 ID")
            layers.append(layer)
    if not layers or len(set(layers)) != len(layers):
        raise ValueError("model must expose unique ordered MoE layers")
    return tuple(layers)


@dataclass(frozen=True)
class BatchPlacementManifest:
    """Model/group initialization proof, reusable across batches in this group."""
    layers: tuple
    data_group: object
    control_group: object
    ranks: tuple

    @classmethod
    def from_model(cls, model, layer_type, data_group, control_group, *, validator=None):
        try:
            layers = collect_normal_moe_layer_ids(model, layer_type)
        except (AttributeError, TypeError, ValueError):
            # An invalid local model still enters the same header collective.
            layers = ()
        return cls.agree(layers, data_group, control_group, validator=validator)

    @classmethod
    def agree(cls, layers, data_group, control_group, *, validator=None):
        import torch.distributed as dist
        if validator is None:
            from .musa_experts import validate_reuse_metadata_group
            validator = validate_reuse_metadata_group
        if validator(data_group, control_group) is not control_group or control_group is None:
            raise ValueError("manifest requires the validated ordered EP CPU group")
        local = tuple(layers) if isinstance(layers, (tuple, list)) else ()
        valid = (bool(local) and len(local) <= 4096 and all(type(v) is int and 0 <= v < 2**63 for v in local))
        valid = valid and len(set(local)) == len(local)
        # Header shape is independent of local layer count. Never enter the
        # variable-length layer comparison until every peer proved the same N.
        header = torch.tensor([3, -3, int(valid), len(local), -len(local)], dtype=torch.int64)
        dist.all_reduce(header, op=dist.ReduceOp.MIN, group=control_group)
        values = header.tolist()
        if values[:2] != [3, -3] or values[2] != 1 or values[3] != -values[4]:
            raise ValueError("EP model manifests have invalid or different layer counts")
        ids = torch.tensor([(value, -value) for value in local], dtype=torch.int64)
        dist.all_reduce(ids, op=dist.ReduceOp.MIN, group=control_group)
        if not bool((ids[:, 0] == -ids[:, 1]).all()):
            raise ValueError("EP model manifests have different layer IDs or order")
        ranks = tuple(dist.get_process_group_ranks(control_group))
        return cls(local, data_group, control_group, ranks)


class BatchPlacementCertificate:
    """Explicit unit-stage coordinator; not selected by the serving adapter yet.

    Caller supplies the complete ordered layer manifest identically on all ranks.
    A fixed-shape control packet carries each layer's logical min/max metadata;
    Python tokens remain local. All banks must be locally frozen before voting.
    """

    def __init__(self, manifest, runtimes):
        if not isinstance(manifest, BatchPlacementManifest):
            raise ValueError("batch certificate requires an agreed model manifest")
        self.manifest = manifest
        self.layers = manifest.layers
        self.runtimes = tuple(runtimes)
        if (not self.layers or len(self.layers) != len(self.runtimes) or len(set(self.layers)) != len(self.layers)
                or any(type(layer) is not int or layer < 0 or layer >= 2**63 for layer in self.layers)):
            raise ValueError("certificate requires unique ordered model layers and runtimes")
        present = [runtime for runtime in self.runtimes if runtime is not None]
        if len({id(runtime) for runtime in present}) != len(present):
            raise ValueError("certificate cannot alias two layers to one runtime")
        self.held = []
        self.flags = None
        self.state = "new"
        self.packet = torch.zeros((len(self.layers), 24), dtype=torch.int64)

    def prepare(self, batch_id, *, eligibility=None):
        if eligibility is not None:
            eligibility = tuple(eligibility)
            if len(eligibility) != len(self.layers) or any(type(v) is not bool for v in eligibility):
                raise ValueError("batch eligibility mask must contain one host bool per model layer")
        if self.state != "new":
            raise RuntimeError("batch certificate already prepared")
        if type(batch_id) is not int or not 0 <= batch_id < 2**63:
            raise ValueError("batch identity must be a nonnegative int64")
        self.state = "prepared"
        self.batch_id = batch_id
        self.cursor = 0
        for index, (layer, runtime) in enumerate(zip(self.layers, self.runtimes)):
            self.packet[index, 0] = 0
            self.packet[index, 1] = 3  # protocol version
            if eligibility is not None and not eligibility[index]:
                continue
            try:
                binding = runtime.normal_bank_binding
                generation, version, shape = binding._batch_snapshot(runtime)
                metadata = (batch_id, layer, generation, version, *shape)
                if len(metadata) != 11 or any(type(v) is not int or not 0 <= v < 2**63 for v in metadata):
                    raise ValueError("invalid logical certificate metadata")
                token = binding.begin_batch_certificate(runtime, layers=self.layers, epoch=generation, version=version, shape=shape)
            except (AttributeError, ValueError, RuntimeError):
                # A local capability failure still participates with this same
                # fixed packet shape; it cannot skip the collective.
                continue
            self.held.append((index, runtime, binding, token))
            self.packet[index, 0] = 1
            self.packet[index, 2:13] = torch.tensor(metadata, dtype=torch.int64)
            self.packet[index, 13:24] = -self.packet[index, 2:13]
        return self.packet

    def vote(self, control_group):
        if self.state != "prepared":
            raise RuntimeError("batch certificate vote requires preparation")
        import torch.distributed as dist
        if control_group is not self.manifest.control_group:
            raise ValueError("batch certificate control group differs from agreed manifest")
        if str(dist.get_backend(control_group)).lower() != "gloo":
            raise ValueError("batch certificate requires the validated Gloo group")
        try:
            dist.all_reduce(self.packet, op=dist.ReduceOp.MIN, group=control_group)
            flags = ((self.packet[:, 0] == 1) & (self.packet[:, 1] == 3) & (self.packet[:, 2:13] == -self.packet[:, 13:24]).all(dim=1))
            self.flags = tuple(bool(v) for v in flags.tolist())
            rejected = [entry for entry in self.held if not self.flags[entry[0]]]
            for _, runtime, binding, token in rejected:
                binding.validate_batch_certificate(runtime, token)
            for _, runtime, binding, token in rejected:
                binding.end_batch_certificate(runtime, token)
            self.held = [entry for entry in self.held if self.flags[entry[0]]]
            self.state = "voted"
            return self.flags
        except BaseException:
            # Collective failure is not fallback permission. Preserve all
            # freezes until explicit abort; caller must not continue execution.
            self.state = "failed"
            raise

    def consume(self, runtime, *, batch_id, layer_id, weight_version, input_shape):
        if self.state != "voted" or self.flags is None:
            raise RuntimeError("batch reuse requires a completed qualification vote")
        if type(batch_id) is not int or batch_id != self.batch_id:
            raise RuntimeError("batch reuse certificate identity differs")
        index = self.cursor
        if (index >= len(self.layers) or type(layer_id) is not int or layer_id != self.layers[index]
                or (runtime is not self.runtimes[index] and not (self.runtimes[index] is None and self.flags[index] is False))):
            raise RuntimeError("batch reuse layer order or runtime differs")
        expected_shape = (runtime.tokens, runtime.hidden, runtime.topk)
        if tuple(input_shape) != expected_shape:
            raise RuntimeError("batch reuse input shape differs from runtime")
        allowed = self.flags[index]
        if allowed:
            entry = next((entry for entry in self.held if entry[0] == index), None)
            if entry is None or entry[1] is not runtime:
                raise RuntimeError("batch reuse lacks its bank freeze")
            _, _, binding, token = entry
            binding.validate_batch_certificate(runtime, token)
            if (type(weight_version) is not int or weight_version != runtime.cache.weight_version):
                raise RuntimeError("batch reuse weight version differs")
        self.cursor += 1
        return allowed

    def consume_official(self, *, batch_id, layer_id):
        if (self.state != "voted" or self.flags is None or type(batch_id) is not int or batch_id != self.batch_id):
            raise RuntimeError("official layer requires this voted batch certificate")
        index = self.cursor
        if index >= len(self.layers) or type(layer_id) is not int or self.layers[index] != layer_id:
            raise RuntimeError("official batch layer order differs")
        entry = next((entry for entry in self.held if entry[0] == index), None)
        if entry is not None:
            _, runtime, binding, token = entry
            binding.end_batch_certificate(runtime, token)
            self.held.remove(entry)
        elif self.flags[index]:
            raise RuntimeError("official layer lost its bank freeze")
        self.cursor += 1

    def finish(self):
        if self.state != "voted" or self.cursor != len(self.layers):
            raise RuntimeError("batch reuse did not consume the complete model manifest")
        self.release()

    def release(self):
        if self.state not in ("prepared", "voted", "failed"):
            raise RuntimeError("batch certificate has no active ownership")
        # Validate all first so an ordinary stale-state error cannot partially
        # thaw the layer set. Device completion leases remain independent.
        for _, runtime, binding, token in self.held:
            binding.validate_batch_certificate(runtime, token)
        for _, runtime, binding, token in self.held:
            binding.end_batch_certificate(runtime, token)
        self.held.clear()
        self.state = "released"


class PlacementReuse:
    """The caller owns the planner and serializes routing with weight updates.

    Costs and policy must remain fixed for this object's lifetime. Count equality
    includes every source rank, not just the global expert histogram.
    """

    def __init__(self, planner, *, histogram_ready=True):
        self.planner = planner
        self.histogram_ready = histogram_ready
        self.counts = None
        self.generation = None
        self.weight_version = None
        self.mapping = None
        self.logical_routes = None
        self.decisions = []
        self.admission = {}

    def try_route(self, selected, counts, rank, cache, weight_version):
        if (self.counts is None or cache.generation != self.generation or cache.weight_version != weight_version
                or self.weight_version != weight_version or not torch.equal(counts, self.counts)):
            return None
        self.planner.route_cached(selected, rank, self.logical_routes, histogram_ready=self.histogram_ready)
        return self.mapping[self.logical_routes]

    def remember(self, counts, mapping, selected, cache, transfers, decisions, admission):
        # Cold admission can change once its new copies become free cache hits.
        if transfers:
            self.counts = None
            return
        self.counts = counts.clone()
        self.generation = cache.generation
        self.weight_version = cache.weight_version
        self.mapping = mapping.clone()
        self.logical_routes = torch.empty_like(selected)
        self.decisions = list(decisions)
        self.admission = dict(admission)
