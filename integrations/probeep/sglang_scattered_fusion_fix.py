"""Experiment-local guard for a token-sharded MoE output, shared by both arms."""

import functools


def install():
    from sglang.srt.layers.communicator import LayerCommunicator, ScatterMode

    original = LayerCommunicator.should_fuse_mlp_allreduce_with_next_layer

    @functools.wraps(original)
    def should_fuse(self, forward_batch):
        # Token shards are complete outputs, not partial sums of the same tokens.
        if self.layer_scatter_modes.mlp_mode == ScatterMode.SCATTERED:
            return False
        return original(self, forward_batch)

    LayerCommunicator.should_fuse_mlp_allreduce_with_next_layer = should_fuse
    print("SGLANG_SCATTERED_MLP_FUSION_GUARD=enabled", flush=True)
