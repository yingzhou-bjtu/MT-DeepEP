"""The official loader owns home parameters; the bank owns their backing storage."""

from types import SimpleNamespace

import pytest
import torch

from probeep_runtime import bank_prefix


def make_method():

    class FP8:
        block_quant = True
        is_fp4_expert = False
        use_mxfp8 = False
        quant_config = SimpleNamespace(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )

        def create_weights(
            self,
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            with_bias=False,
            fp4_scale_dtype=None,
            **attrs,
        ):
            shapes = [
                (hidden_size, intermediate_size_per_partition),
                (intermediate_size_per_partition, hidden_size),
                (1, 2),
                (2, 1),
            ]
            for field, shape in zip(bank_prefix.BANK_FIELDS.values(), shapes):
                v = torch.nn.Parameter(
                    torch.empty((num_experts, *shape), dtype=params_dtype),
                    requires_grad=False,
                )
                v.weight_loader = attrs["weight_loader"]
                setattr(layer, field, v)
            return layer

    return FP8


@pytest.mark.parametrize("home,width,intermediate", [(3, 128, 256), (5, 256, 128)])
def test_loader_writes_only_home_rows(monkeypatch, home, width, intermediate):
    cls = make_method()
    layer = torch.nn.Module()
    layer.num_local_experts = home
    tag = object()
    monkeypatch.setattr(bank_prefix, "_musa_default", lambda: True)
    bank_prefix.install_create(cls, torch.nn.Module, 16, lambda: True, False)
    assert (cls().create_weights(layer, home, width, intermediate, torch.float32, weight_loader=tag) is layer)
    for idx, field in enumerate(bank_prefix.BANK_FIELDS.values()):
        v = getattr(layer, field)
        assert v.weight_loader is tag and v.shape[0] == home
        for j in range(home):
            v[j].fill_(idx * home + j + 1)
    roots = bank_prefix.take_matching_roots(layer, 16)
    assert roots is not None
    assert bank_prefix.take_matching_roots(layer, 16) is None
    for idx, (name, field) in enumerate(bank_prefix.BANK_FIELDS.items()):
        root = roots[name]
        assert (root.shape[0] == home + 16 and getattr(layer, field).data_ptr() == root.data_ptr())
        assert not torch.count_nonzero(root[home:])
        root[home:].fill_(99)
        assert all(torch.all(getattr(layer, field)[j] == idx * home + j + 1) for j in range(home))


def test_replaced_postprocessed_field_declines_all_roots(monkeypatch):
    cls = make_method()
    layer = torch.nn.Module()
    layer.num_local_experts = 2
    monkeypatch.setattr(bank_prefix, "_musa_default", lambda: True)
    bank_prefix.install_create(cls, torch.nn.Module, 16, lambda: True, False)
    cls().create_weights(layer, 2, 128, 256, torch.float32, weight_loader=None)
    layer.w2_weight.data = torch.full_like(layer.w2_weight, 41)
    assert bank_prefix.take_matching_roots(layer, 16) is None
    assert torch.all(layer.w2_weight == 41) and not hasattr(layer, "_probeep_normal_bank_roots")


@pytest.mark.parametrize(
    "mode",
    [
        "cpu",
        "bias",
        "ue8m0",
        "other_runner",
        "unaligned",
        "subclass",
        "static",
        "mxfp8",
    ],
)
def test_unqualified_paths_use_original_home_storage(monkeypatch, mode):
    cls = make_method()
    layer = torch.nn.Module()
    layer.num_local_experts = 2
    monkeypatch.setattr(bank_prefix, "_musa_default", lambda: mode != "cpu")
    bank_prefix.install_create(cls, torch.nn.Module, 16, lambda: mode != "other_runner", mode == "ue8m0")
    method = type("Other", (cls, ), {})() if mode == "subclass" else cls()
    method.use_mxfp8 = mode == "mxfp8"
    method.quant_config.activation_scheme = "static" if mode == "static" else "dynamic"
    method.create_weights(
        layer,
        2,
        129 if mode == "unaligned" else 128,
        128,
        torch.float32,
        with_bias=mode == "bias",
        weight_loader=None,
    )
    assert (not hasattr(layer, "_probeep_normal_bank_roots") and layer.w2_weight.untyped_storage().nbytes() == layer.w2_weight.numel() * 4)


def test_unknown_signature_is_not_wrapped():

    class Older:

        def create_weights(self, layer, count):
            return count

    prev = Older.create_weights
    bank_prefix.install_create(Older, torch.nn.Module, 16, lambda: True, False)
    assert Older.create_weights is prev
