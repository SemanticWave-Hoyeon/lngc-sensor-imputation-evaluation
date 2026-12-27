from .tokenizer import VariateTokenizer
from .temporal import TemporalProjector, TemporalEncoderT60
from .cross_var import CrossVariableEncoder, masked_pool
from .heads import (
    ProjectionHeads, ReconstructionHead, FuturePredictor,
    SummaryPreservationHead, ContextHead, AdversarialContextHead, ContrastiveHead,
)
from .grl import GradientReversalFn, grad_reverse
from .transformer_block import TransformerBlock
from .m0 import M0Config, M0Model
from .m1 import M1Config, M1Model

__all__ = [
    "VariateTokenizer",
    "TemporalProjector", "TemporalEncoderT60",
    "CrossVariableEncoder", "masked_pool",
    "ProjectionHeads", "ReconstructionHead", "FuturePredictor", "SummaryPreservationHead",
    "ContextHead", "AdversarialContextHead", "ContrastiveHead",
    "GradientReversalFn", "grad_reverse",
    "TransformerBlock",
    "M0Config", "M0Model",
    "M1Config", "M1Model",
]


def build_model(kind: str, cfg):
    kind = kind.lower()
    if kind == "m1":
        return M1Model(M1Config(**cfg))
    if kind == "m0":
        return M0Model(M0Config(**cfg))
    raise ValueError(f"unknown model kind for this M1-only package: {kind}")
