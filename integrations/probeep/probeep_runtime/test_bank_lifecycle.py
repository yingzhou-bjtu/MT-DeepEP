"""Exercise SGLang's four parameter bindings using the archived runtime on CPU."""

import pytest
import torch

from probeep_runtime import sglang_prefill as prefill


@pytest.fixture
def layer():
    module = torch.nn.Module()
    module.num_local_experts = 2
    for i, name in enumerate(("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv")):
        value = torch.full((2, 1, i + 1), float(i + 1))
        module.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))
    return module


def test_deferred_alias_restores_all_original_storage(layer):
    original = {name: param.detach() for name, param in layer.named_parameters()}
    banks = prefill.prepare_normal_weight_banks(layer, 1, alias_parameters=False)
    for _ in range(2):
        prefill.activate_normal_weight_banks(layer)
        for name, param in layer.named_parameters():
            key = name.replace("_weight_scale_inv", "_scale")
            assert (param.data_ptr() == banks[key].data_ptr() != original[name].data_ptr())
            torch.testing.assert_close(param, original[name])
        prefill.deactivate_normal_weight_banks(layer)
        for name, param in layer.named_parameters():
            assert param.data_ptr() == original[name].data_ptr()


def test_pinned_graph_rejects_scale_replacement(layer):
    banks = prefill.prepare_normal_weight_banks(layer, 1)
    assert prefill.validate_normal_graph_weight_banks(layer, pin=True) is banks
    assert prefill.deactivate_normal_weight_banks(layer) is banks
    layer.w2_weight_scale_inv.data = layer.w2_weight_scale_inv.data.clone()
    with pytest.raises(RuntimeError, match="w2_scale"):
        prefill.activate_normal_weight_banks(layer)
