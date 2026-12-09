"""Opt-in PyTorch activation checkpointing for the pinned YOLO11 segmentation trainer."""

from contextlib import contextmanager, nullcontext
from unittest.mock import patch

import torch
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.checkpoint import checkpoint
from ultralytics.nn.modules import C2PSA, C3k2, Conv, SPPF, Segment
from ultralytics.nn.tasks import BaseModel


_BLOCKS = (Conv, C3k2, SPPF, C2PSA, Segment)


@contextmanager
def _replay_batch_norm(block):
    # Training BatchNorm always normalizes using the current full minibatch. Its three
    # persistent buffers must update only during the original forward. Swap tensor
    # identities instead of copying values back into tensors referenced by autograd.
    replaced = []
    try:
        for layer in block.modules():
            if not (isinstance(layer, _BatchNorm) and layer.training and layer.track_running_stats):
                continue
            for key in ("running_mean", "running_var", "num_batches_tracked"):
                original = layer._buffers[key]
                if original is not None:
                    layer._buffers[key] = original.detach().clone()
                    replaced.append((layer, key, original))
        yield
    finally:
        for layer, key, original in reversed(replaced):
            layer._buffers[key] = original


def _checkpoint_block(block, inputs):
    def contexts():
        return nullcontext(), _replay_batch_norm(block)

    return checkpoint(block, inputs, use_reentrant=False, context_fn=contexts, preserve_rng_state=True)


@contextmanager
def checkpoint_activations(get_training_model):
    """Limit checkpointing to the current trainer's gradient-enabled, ordinary training forward.

    The trainer constructs its model inside _do_train, hence the live getter. The
    context changes no parameters, buffers, state-dict names or pickled model types.
    The native model object and its EMA can be copied or serialized normally.
    """
    native_predict_once = BaseModel._predict_once

    def predict_once(model, x, profile=False, visualize=False, embed=None):
        if (model is not get_training_model() or not model.training or not torch.is_grad_enabled()
                or profile or visualize or embed is not None):
            return native_predict_once(model, x, profile, visualize, embed)
        # Match Ultralytics 8.4.9 BaseModel._predict_once's ordinary feature routing.
        outputs = []
        for block in model.model:
            if block.f != -1:
                if isinstance(block.f, int):
                    x = outputs[block.f]
                else:
                    x = [x if src == -1 else outputs[src] for src in block.f]
            x = _checkpoint_block(block, x) if isinstance(block, _BLOCKS) else block(x)
            outputs.append(x if block.i in model.save else None)
        return x

    with patch.object(BaseModel, "_predict_once", predict_once):
        yield
