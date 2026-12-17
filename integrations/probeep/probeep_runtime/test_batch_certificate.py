"""Local tests for ordered batch placement certificate before serving wiring."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from probeep_runtime.placement_reuse import (BatchPlacementCertificate as Certificate, BatchPlacementManifest, collect_normal_moe_layer_ids)


def BatchPlacementCertificate(layers, values):
    manifest = BatchPlacementManifest(tuple(layers), "data", "control", (0, 1))
    return Certificate(manifest, values)


class Binding:

    def __init__(self, runtime, generation=7, version=3):
        self.runtime = runtime
        self.generation, self.version = generation, version
        self.access = {}

    def _batch_snapshot(self, runtime):
        return self.generation, self.version, (2, 2, 3, 128, 256, 8, 2)

    def begin_batch_certificate(self, runtime, **kwargs):
        if self.access.get("batch_certificate") is not None:
            raise RuntimeError("already active")
        self.access["token"] = object()
        self.access["batch_certificate"] = self.access["token"]
        return self.access["token"]

    def validate_batch_certificate(self, runtime, token):
        if token is not self.access.get("token"):
            raise RuntimeError("stale")

    def end_batch_certificate(self, runtime, token):
        self.validate_batch_certificate(runtime, token)
        self.access.clear()


def runtimes(n=3):
    values = []
    for _ in range(n):
        value = SimpleNamespace()
        binding = Binding(value)
        value.normal_bank_binding = binding
        values.append(value)
    return values


def test_root_model_manifest_uses_all_registered_moe_layers_in_order():

    class Moe(torch.nn.Module):

        def __init__(self, layer):
            super().__init__()
            self.layer_id = layer

    model = torch.nn.Sequential(Moe(9), torch.nn.Sequential(torch.nn.Linear(1, 1), Moe(2)))
    assert collect_normal_moe_layer_ids(model, Moe) == (9, 2)
    shared = Moe(7)
    with pytest.raises(ValueError, match="unique"):
        collect_normal_moe_layer_ids(torch.nn.Sequential(shared, shared), Moe)
    model[1][1].layer_id = 9
    with pytest.raises(ValueError, match="unique"):
        collect_normal_moe_layer_ids(model, Moe)


@pytest.mark.parametrize("damage,shapes", [(None, [(5, ), (3, 2)]), ("length", [(5, )]), ("invalid", [(5, )]), ("order", [(5, ), (3, 2)])])
def test_manifest_handshake_prevents_unequal_shape_collectives(damage, shapes):
    calls = []
    data, control = object(), object()

    def reduce(packet, *, op, group):
        assert group is control
        calls.append(tuple(packet.shape))
        if packet.ndim == 1:
            if damage == "length":
                packet[3] = 2
            elif damage == "invalid":
                packet[2] = 0
        elif damage == "order":
            packet[0, 0] = 0

    def ranks(group):
        assert group in (data, control)
        return [0, 1]
    with patch("torch.distributed.get_backend", lambda group: "gloo"), \
         patch("torch.distributed.get_process_group_ranks", ranks), \
         patch("torch.distributed.all_reduce", reduce):
        if damage:
            with pytest.raises(ValueError):
                BatchPlacementManifest.agree((1, 4, 9), data, control)
        else:
            manifest = BatchPlacementManifest.agree((1, 4, 9), data, control)
            assert manifest.layers == (1, 4, 9) and manifest.ranks == (0, 1)
    assert calls == shapes


def test_manifest_rejects_wrong_ordered_group_before_any_collective():
    data, control = object(), object()
    with patch('torch.distributed.get_backend', lambda group: 'gloo'), patch(
            'torch.distributed.get_process_group_ranks', lambda group: [0, 1] if group is data else [1, 0]), patch(
                'torch.distributed.all_reduce',
                lambda *a, **kw: pytest.fail('wrong group cannot submit')), pytest.raises(ValueError, match='membership'):
        BatchPlacementManifest.agree((1, 4, 9), data, control)


def test_unagreed_manifest_or_wrong_vote_group_cannot_submit():
    with pytest.raises(ValueError, match="agreed"):
        Certificate((1, 4, 9), runtimes())
    cert = BatchPlacementCertificate((1, 4, 9), runtimes())
    cert.prepare(4)
    with patch('torch.distributed.all_reduce', lambda *a, **kw: pytest.fail('wrong group submitted')), pytest.raises(ValueError,
                                                                                                                     match='differs'):
        cert.vote(object())
    cert.release()


def test_certificate_consumes_exact_order_and_finishes_all_layers():
    values = runtimes()
    for value in values:
        value.tokens, value.hidden, value.topk = 8, 128, 2
        value.cache = SimpleNamespace(weight_version=3)
    cert = BatchPlacementCertificate((1, 2, 3), values)
    cert.prepare(17)

    def reduce(packet, **kwargs):
        packet[1, 0] = 0
    with patch("torch.distributed.get_backend", lambda group: "gloo"), \
         patch("torch.distributed.all_reduce", reduce):
        assert cert.vote(cert.manifest.control_group) == (True, False, True)
    with pytest.raises(RuntimeError, match="complete"):
        cert.finish()
    assert cert.consume(values[0], batch_id=17, layer_id=1, weight_version=3, input_shape=(8, 128, 2)) is True
    assert cert.consume(values[1], batch_id=17, layer_id=2, weight_version=3, input_shape=(8, 128, 2)) is False
    assert cert.consume(values[2], batch_id=17, layer_id=3, weight_version=3, input_shape=(8, 128, 2)) is True
    cert.finish()
    assert cert.state == "released" and not cert.held


def test_certificate_rejects_order_identity_version_and_shape_changes():
    values = runtimes()
    for value in values:
        value.tokens, value.hidden, value.topk = 8, 128, 2
        value.cache = SimpleNamespace(weight_version=3)
    cert = BatchPlacementCertificate((1, 2, 3), values)
    cert.prepare(17)
    with patch("torch.distributed.get_backend", lambda group: "gloo"), \
         patch("torch.distributed.all_reduce", lambda *args, **kwargs: None):
        cert.vote(cert.manifest.control_group)
    with pytest.raises(RuntimeError):
        cert.consume(values[1], batch_id=17, layer_id=2, weight_version=3, input_shape=(8, 128, 2))
    with pytest.raises(RuntimeError):
        cert.consume(values[0], batch_id=18, layer_id=1, weight_version=3, input_shape=(8, 128, 2))
    with pytest.raises(RuntimeError):
        cert.consume(values[0], batch_id=17, layer_id=1, weight_version=4, input_shape=(8, 128, 2))
    with pytest.raises(RuntimeError):
        cert.consume(values[0], batch_id=17, layer_id=1, weight_version=3, input_shape=(9, 128, 2))


def test_prepare_uses_actual_ordered_layers_and_fixed_packet_shape():
    values = runtimes()
    cert = BatchPlacementCertificate((10, 20, 30), values)
    packet = cert.prepare(99)
    assert packet.shape == (3, 24)
    assert packet.dtype == torch.int64
    assert packet[:, 0].tolist() == [1, 1, 1]
    assert packet[:, 1].tolist() == [3, 3, 3]
    assert cert.state == "prepared" and len(cert.held) == 3


def test_prepare_rejects_duplicate_or_aliased_layers():
    values = runtimes(2)
    with pytest.raises(ValueError):
        BatchPlacementCertificate((1, 1), values)
    with pytest.raises(ValueError):
        BatchPlacementCertificate((1, 2), values[:1] * 2)


def test_vote_is_one_gloo_vector_and_peer_failure_uniformly_vetoes():
    values = runtimes(3)
    cert = BatchPlacementCertificate((1, 2, 3), values)
    cert.prepare(8)
    calls = []

    def reduce(packet, *, op, group):
        calls.append((packet.shape, op, group))
        packet[1, 0] = 0
        packet[1, 12] = 1  # break the min/max proof on one layer

    fake = SimpleNamespace(get_backend=lambda group: "gloo", all_reduce=reduce, ReduceOp=SimpleNamespace(MIN="min"))
    with patch("torch.distributed.get_backend", fake.get_backend), \
         patch("torch.distributed.all_reduce", fake.all_reduce), \
         patch("torch.distributed.ReduceOp", fake.ReduceOp):
        flags = cert.vote("control")
    assert calls == [((3, 24), "min", "control")]
    assert flags == (True, False, True)
    assert len(cert.held) == 2
    assert not values[1].normal_bank_binding.access


def test_collective_failure_keeps_every_freeze_and_requires_abort():
    values = runtimes()
    cert = BatchPlacementCertificate((1, 2, 3), values)
    cert.prepare(4)

    def fail(*args, **kwargs):
        raise RuntimeError("gloo failed")

    with patch('torch.distributed.get_backend', lambda group: 'gloo'), patch('torch.distributed.all_reduce',
                                                                             fail), pytest.raises(RuntimeError, match='gloo failed'):
        cert.vote("control")
    assert cert.state == "failed" and len(cert.held) == 3
    cert.release()
    assert all(not value.normal_bank_binding.access for value in values)


def test_stale_release_is_atomic_and_new_certificate_cannot_start():
    values = runtimes()
    cert = BatchPlacementCertificate((1, 2, 3), values)
    cert.prepare(4)
    values[1].normal_bank_binding.access["token"] = object()
    with pytest.raises(RuntimeError, match="stale"):
        cert.release()
    assert len(cert.held) == 3
    second = BatchPlacementCertificate((1, 2, 3), values)
    assert second.prepare(4)[:, 0].tolist() == [0, 0, 0]
    assert len(cert.held) == 3 and second.held == []


def test_missing_capability_vetoes_only_that_layer_without_skipping_packet():
    values = runtimes()
    del values[1].normal_bank_binding
    cert = BatchPlacementCertificate((1, 2, 3), values)
    packet = cert.prepare(4)
    assert packet[:, 0].tolist() == [1, 0, 1]
    assert packet.shape == (3, 24)
