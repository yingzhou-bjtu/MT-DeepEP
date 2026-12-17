"""Price one cold two-way same-node owner group; this only requests normal planning."""
import ctypes
import math
import torch


def pool_quote_shape(surface):
    if not isinstance(surface, dict) or not surface.get('evidence') or surface.get('schema') != 2:
        return None
    shape = surface.get('shape') or {}
    gpu = surface.get('gpu_execution') or {}
    vals = tuple(shape.get(k) for k in ('world', 'home', 'hidden', 'intermediate', 'alignment', 'bytes_per_expert'))
    if (not all(type(v) is int and v > 0 for v in vals) or gpu.get('implementation') != 'gpu_replica_pull_v1'
            or gpu.get('ranks_per_server') != vals[0] or gpu.get('separate_pull_check') is not True or gpu.get('overlap') is not True):
        return None
    return vals


def bank_matches(layer, quote, *, world, home, hidden, intermediate, alignment, slots):
    if not quote or quote[:5] != (world, home, hidden, intermediate, alignment):
        return False
    banks = getattr(layer, '_probeep_normal_banks', None)
    if not isinstance(banks, dict) or set(banks) != {'w13_weight', 'w2_weight', 'w13_scale', 'w2_scale'}:
        return False
    if any(t.ndim < 2 or t.shape[0] != slots for t in banks.values()):
        return False
    return sum((t.numel() // slots) * t.element_size() for t in banks.values()) == quote[5]


def local_pool_vote(ids, counts, *, world, home, slots, alignment, costs):
    # An executable group needs all live rows to select the same expert set.
    # Count marginals ALONE never prove that each token used distinct experts.
    n, k = ids.shape
    E = world * home
    if (n == 0 or k == 0 or k > home or k > slots - home or world < 2 or alignment < 1 or tuple(counts.shape) != (world, E)
            or world * n * k > 1 << 22):
        return None
    a = alignment
    horizon = costs.horizon
    row_ms = costs.ms_per_route
    route_ms = costs.route_ms
    copy_ms = max(costs.link_transfer_ms, costs.copy_price)
    ctrl = costs.control_ms
    floor = costs.min_gain_ms
    if not all(math.isfinite(x) and x > 0 for x in (horizon, row_ms, route_ms, copy_ms, ctrl, floor)):
        return None
    # Only equal physical row counts can pass the existing all-rank MIN/MAX
    # gate. With <= world*n live rows, splitting over two destinations saves
    # at most ceil((world*n)/2/a) tiles per expert. Omit communication costs
    # here: this is an impossibility bound, never permission to migrate.
    max_tiles = (world * n + 2 * a - 1) // (2 * a)
    if max_tiles * a * k * row_ms * horizon < (ctrl * horizon + k * copy_ms + floor) * (1 - 1e-5):
        return counts.new_zeros((), dtype=torch.bool)

    # All -1 padding is the identity for this column-wise maximum. On a
    # valid pool every canonical live row equals that maximum. Mixed live
    # sets fail the equality check. No int64 TopK or device scalar read.
    global_counts = counts.sum(dim=0, dtype=torch.int64)
    active = global_counts > 0
    canonical = ids.sort(dim=1).values
    pool = canonical.amax(dim=0)
    local = ((pool >= 0).all() & (pool < E).all() & (pool[1:] != pool[:-1]).all()
             & ((canonical == pool).all(dim=1) | (ids == -1).all(dim=1)).all())
    local = local & (active.sum() == k) & (active.view(world, home).any(dim=1).sum() == 1)
    # Safe row ledger only under ALL local proofs above and global pool size K.
    # Each live source then has exactly K active experts, present once per valid
    # row. Never presume rows_i == local N or that padded rows are all active.
    rows = counts.amax(dim=1).to(torch.int64)
    total = rows.sum()
    per_side_upper = ((rows + 1) // 2).sum()
    before = ((total + a - 1) // a) * a * k
    after = ((per_side_upper + a - 1) // a) * a * k
    # Independently round every expert's rows on BOTH ranks. Two-way RR can
    # send at most ceil(rows_i/2) from each source to either target. Charge both
    # endpoints for every such moved expert-route, one control per invocation,
    # K FULL serialized cold copies; never amortize a copy twice. One replica
    # of each expert fits at an idle rank when k<=slots-home. No publication.
    saved = (before - after).float() * row_ms * horizon
    charge = (2 * k * per_side_upper.float() * route_ms + ctrl) * horizon + k * copy_ms + floor
    return local & (rows > 0).all() & (saved > charge + 1e-5 * (saved.abs() + charge.abs() + 1.0))


def _owned_bank_word(runtime):
    # Only the destination attests its own committed, immutable bank. A mixed
    # owner row supplies no discount. Bits name exact home experts, not counts.
    from .admission_policy import gate_has_ready_replicas
    if (runtime is None or getattr(runtime, 'world', None) != 8 or runtime.home != 32 or runtime.normal_cross_server_enabled
            or not gate_has_ready_replicas(runtime)):
        return 0
    row = runtime.cache.residents[runtime.rank]
    owner, mask = -1, 0
    for expert in row:
        if expert == -1:
            continue
        if type(expert) is not int or not 0 <= expert < 256:
            return 0
        src, local = divmod(expert, 32)
        if src == runtime.rank or (owner != -1 and owner != src):
            return 0
        owner, mask = src, mask | (1 << local)
    return (owner + 1) << 32 | mask


def _resident_prefix(words, counts):
    active = counts.nonzero()[0].tolist()
    if not active or active[0] // 32 != active[-1] // 32:
        return 0
    owner = active[0] // 32
    mask = sum(1 << (expert % 32) for expert in active)
    count = 0
    for dst, word in enumerate(words):
        if dst == owner:
            continue
        if word >> 32 != owner + 1 or word & mask != mask:
            break
        count += 1
    return count


def excludes_distinct_top8(share_min):
    # note (Codex): A custom cutoff just above 32 can round down in the float32 gate.
    return ctypes.c_float(share_min).value > 32.0


def ep8_source_flat(histogram, tile, *, cold_pool=False):
    # Each excess bounds this source's contribution even if every source peaks
    # on the very same expert/owner. A strict bound on all eight sources implies
    # the original global one-tile veto. Unknown is never permission to bypass.
    h = histogram.detach().cpu().numpy().reshape(8, 32)
    if cold_pool:
        # note (Codex): Summing these bounds caps global share at 32. An empty
        # source or more than eight active experts also rules out a full pool.
        total = int(h.sum(dtype='int64'))
        return total == 0 or (8 * int(h.max()) <= total and (h > 0).sum() > 8)
    owners = h.sum(axis=1, dtype='int64')
    total = int(owners.sum())
    return (0 <= total < (1 << 19) and int(h.min()) >= 0 and tile > 0 and 8 * int(owners.max()) - total < tile
            and 256 * int(h.max()) - total < 32 * tile)


def ep8_source_home(header):
    fields, work = header
    work.wait()
    b, nb, n, nn, t, nt, eligible, _, _, _, layer, nl = fields[:12].tolist()
    return (eligible and b >= 0 and b == -nb and n > 0 and n == -nn and t > 0 and t == -nt and layer >= 0 and layer == -nl)


def rejected_counts(runtime, layer_id, alignment, home, slots):
    """Local vote only: exact per-source demand for a previously rejected layout."""
    if (runtime is None or not getattr(runtime, "_normal_cached_host_home", False) or not runtime._normal_layout_cache_valid
            or runtime.diagnostic_layer != layer_id or runtime.normal_alignment != alignment or runtime.home != home
            or runtime.slots != slots or runtime.cache.generation != 0 or runtime.normal_host_writer_group is None
            or getattr(runtime, "_normal_host_writer_failed", False) or runtime.normal_weight_pending_update is not None
            or runtime.normal_weight_pending_requests or runtime.normal_prefetch_cache is not None or runtime.normal_cross_server_enabled):
        return None
    previous = runtime._normal_layout_cache_counts
    if isinstance(previous, torch.Tensor) and previous.device.type == "cpu" and previous.shape == (8, 256):
        return previous
    return None


def match_source(runtime, previous, histogram):
    if not torch.equal(histogram.detach().cpu(), previous[runtime.rank]):
        return None
    # Counts are a cloned host snapshot. Version and identity guard replacement
    # and in-place mutation. Hashing only on installation keeps hits cheap.
    cached = getattr(runtime, '_rejected_source_key', None)
    version = None if torch.is_inference(previous) else previous._version
    if version is None or cached is None or cached[0] is not previous or cached[1] != version:
        import hashlib
        import struct
        digest = hashlib.sha256(previous.numpy().tobytes()).digest()
        words = struct.unpack('<4q', digest)
        cached = runtime._rejected_source_key = (previous, version, tuple(v for word in words for v in (word, ~word)))
    return cached[2]


def rejected_source_home(header):
    fields, work = header
    work.wait()
    b, nb, n, nn, tile, nt, eligible, ready, _, _, tag, ntag, *words = fields.tolist()
    return (eligible and not ready and b >= 0 and b == -nb and n > 0 and n == -nn and tile > 0 and tile == -nt and tag <= -2
            and tag == -ntag and all(a == ~z for a, z in zip(words[::2], words[1::2])))


def start_ep8_header(group, *, batch, rows, tile, eligible, ready, previous, runtime=None, flat_layer=-1, rejected_key=None):
    """These fields are known before the GPU produces current-layer counts."""
    total = -1
    if isinstance(previous, torch.Tensor) and previous.device.type == 'cpu' and tuple(previous.shape) == (8, 256):
        total = int(previous.numpy().sum(dtype='int64'))
    if not -(1 << 63) < batch < (1 << 63):
        raise ValueError('non-negatable gate identity')
    words = [1 << 62] * 8
    rank = getattr(runtime, 'rank', -1)
    if 0 <= rank < 8:
        words[rank] = _owned_bank_word(runtime) if ready and eligible else 0
    # These eight words describe resident banks only on unanimous READY. A
    # negative rejection tag and a zero READY vote reserve them for the key.
    if rejected_key is not None:
        if ready or flat_layer > -2 or len(rejected_key) != 8:
            raise ValueError('invalid cold HOME header')
        words = rejected_key
    fields = torch.tensor(
        [batch, -batch, rows, -rows, tile, -tile,
         int(eligible), int(ready), total, -total, flat_layer, -flat_layer, *words],
        dtype=torch.int64,
        device='cpu')
    from . import host_min
    work = host_min.submit(fields, group)
    return fields, work


def ep8_header_verdict(header, mirror):
    fields, work = header
    work.wait()
    b, nb, n, nn, tile, nt, eligible, ready, low, nhigh, _layer, _nl, *words = fields.tolist()
    if not eligible or b < 0 or b != -nb or n <= 0 or n != -nn or tile <= 0 or tile != -nt:
        return None, False
    counts = mirror.numpy().sum(axis=0, dtype='int64')
    total = int(counts.sum())
    if total >= 1 << 22:
        return None, False
    peak = int(counts.max())
    owner = int(counts.reshape(8, 32).sum(axis=1).max())
    mean = max(256, total)
    if 256 * peak <= mean or (8 * owner - total < 8 * tile and 256 * peak - mean < 256 * tile):
        return True, False
    if ready:
        # MIN gathered one destination-owned word per rank. No extra collective.
        mirror._probeep_resident_prefix = _resident_prefix(words, counts)
        # Different totals certify a miss; an ambiguous interval does not.
        return False, bool(low >= 0 and (total < low or total > -nhigh))
    return None, False
