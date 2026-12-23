"""Unit tests for src.peft_checks (no torch needed)."""
from __future__ import annotations

from dataclasses import dataclass

import pytest

from src.peft_checks import (
    assert_lora_trainable,
    changed_param_names,
    trainable_lora_param_names,
)


@dataclass
class FakeParam:
    requires_grad: bool


def _policy(lora_trainable: bool) -> list[tuple[str, FakeParam]]:
    """Mimics named_parameters() of a value-head model wrapping a LoRA policy."""
    return [
        ("pretrained_model.base_model.model.layers.0.q_proj.weight", FakeParam(False)),
        ("pretrained_model.base_model.model.layers.0.q_proj.lora_A.default.weight",
         FakeParam(lora_trainable)),
        ("pretrained_model.base_model.model.layers.0.q_proj.lora_B.default.weight",
         FakeParam(lora_trainable)),
        ("v_head.summary.weight", FakeParam(True)),
    ]


class TestAssertLoraTrainable:
    def test_trainable_adapter_passes(self):
        assert assert_lora_trainable(_policy(lora_trainable=True)) == 2

    def test_frozen_adapter_raises(self):
        # The original bug: LoRA frozen, only the value head trainable.
        with pytest.raises(ValueError, match="is_trainable=True"):
            assert_lora_trainable(_policy(lora_trainable=False))

    def test_no_lora_raises(self):
        with pytest.raises(ValueError, match="no LoRA"):
            assert_lora_trainable([("v_head.summary.weight", FakeParam(True))])

    def test_accepts_generator(self):
        assert assert_lora_trainable(iter(_policy(lora_trainable=True))) == 2

    def test_value_head_is_not_counted(self):
        names = trainable_lora_param_names(_policy(lora_trainable=False))
        assert names == []


class TestChangedParamNames:
    def test_detects_change(self):
        before = {"a.lora_A": 1.0, "a.lora_B": 2.0}
        after = {"a.lora_A": 1.0, "a.lora_B": 2.5}
        assert changed_param_names(before, after, lambda x, y: x == y) == ["a.lora_B"]

    def test_unchanged_returns_empty(self):
        snap = {"a.lora_A": 1.0}
        assert changed_param_names(snap, dict(snap), lambda x, y: x == y) == []

    def test_missing_param_raises(self):
        with pytest.raises(KeyError):
            changed_param_names({"a.lora_A": 1.0}, {}, lambda x, y: x == y)
