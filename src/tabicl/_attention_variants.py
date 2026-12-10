"""Checkpoint-stable names for optional ICL attention experiments."""

from typing import Literal, get_args

AttentionVariant = Literal[
    "real", "dual", "dual_fa3", "dual_fa4", "dual_retrieval", "dual_int8_kv", "dual_int8_tangent"
]
ATTENTION_VARIANTS = get_args(AttentionVariant)
