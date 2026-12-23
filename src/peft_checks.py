"""
Sanity checks that a LoRA policy is actually being trained.

`PeftModel.from_pretrained` loads adapters with `is_trainable=False` by
default, which freezes every LoRA weight. Wrapped in a value-head model and
handed to PPO, nothing fails: the optimiser simply trains the value head
alone and the saved adapter is a byte-for-byte copy of its starting point.
That is exactly what happened in the first PPO run of this repo, so these
checks turn the silent failure into a loud one.

Kept free of torch/peft imports so the unit tests run in the lightweight CI.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Protocol

LORA_MARKER = "lora_"


class _Param(Protocol):
    requires_grad: bool


def trainable_lora_param_names(named_parameters: Iterable[tuple[str, _Param]]) -> list[str]:
    """Names of LoRA parameters that will receive gradients."""
    return [
        name
        for name, param in named_parameters
        if LORA_MARKER in name and param.requires_grad
    ]


def assert_lora_trainable(named_parameters: Iterable[tuple[str, _Param]]) -> int:
    """
    Raise if no LoRA parameter requires grad; otherwise return how many do.

    Call this before an expensive training run, not after it.
    """
    params = list(named_parameters)
    if not any(LORA_MARKER in name for name, _ in params):
        raise ValueError("Model has no LoRA parameters; expected a PEFT/LoRA policy.")
    names = trainable_lora_param_names(params)
    if not names:
        raise ValueError(
            "All LoRA parameters are frozen (requires_grad=False). Load the adapter "
            "with PeftModel.from_pretrained(..., is_trainable=True), otherwise only "
            "the value head is trained and the saved adapter equals its starting point."
        )
    return len(names)


def changed_param_names(
    before: dict[str, Any],
    after: dict[str, Any],
    equal: Any,
) -> list[str]:
    """
    Names whose value differs between two snapshots.

    `equal` is the comparison to use (e.g. `torch.equal`), injected so this
    module stays importable without torch.
    """
    missing = before.keys() - after.keys()
    if missing:
        raise KeyError(f"Parameters missing after training: {sorted(missing)[:5]}")
    return [name for name, value in before.items() if not equal(value, after[name])]
