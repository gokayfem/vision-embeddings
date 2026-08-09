"""Abstract base class that every encoder must implement."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch

from ..config import EncoderConfig
from ..media import MediaInput


class BaseEncoder(ABC):
    """Public contract for all vision / video encoders.

    Subclasses must set ``model_id``, ``embed_dim``, ``num_tokens``
    and implement :meth:`encode_batch`.

    For CPU-GPU overlap, subclasses should also override :meth:`preprocess`
    (CPU-only, thread-safe) and :meth:`encode_preprocessed` (GPU).
    """

    model_id: str
    embed_dim: int
    num_tokens: int

    def __init__(self, config: EncoderConfig) -> None:
        self.config = config

    @abstractmethod
    def encode_batch(self, media: list[MediaInput]) -> torch.Tensor:
        """Encode a batch of still images or sampled video clips.

        Returns
        -------
        torch.Tensor
            Shape ``[batch, seq_len, hidden_dim]``, dtype ``float16``, on CPU.
        """
        ...

    def preprocess(self, media: list[MediaInput]) -> Any:
        """CPU-only preprocessing. Override for CPU-GPU overlap.

        Default returns media unchanged so :meth:`encode_preprocessed`
        falls back to :meth:`encode_batch`.
        """
        return media

    def encode_preprocessed(self, preprocessed: Any) -> torch.Tensor:
        """GPU encoding from preprocessed data. Override for CPU-GPU overlap.

        Default treats *preprocessed* as a list of media inputs.
        """
        return self.encode_batch(preprocessed)

    def _finalize_embeddings(
        self,
        embeddings: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        """Validate the public tensor contract and move embeddings to CPU FP16."""
        if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 3:
            shape = (
                tuple(embeddings.shape)
                if isinstance(embeddings, torch.Tensor)
                else type(embeddings).__name__
            )
            raise ValueError(f"Expected rank-3 embedding tensor, got {shape}")
        if embeddings.shape[0] != batch_size:
            raise ValueError(
                f"Expected embedding batch {batch_size}, got {embeddings.shape[0]}"
            )
        if hasattr(self, "num_tokens") and embeddings.shape[1] != self.num_tokens:
            raise ValueError(
                f"Expected {self.num_tokens} embedding tokens, "
                f"got {embeddings.shape[1]}"
            )
        if hasattr(self, "embed_dim") and embeddings.shape[2] != self.embed_dim:
            raise ValueError(
                f"Expected embedding dim {self.embed_dim}, got {embeddings.shape[2]}"
            )
        finalized = embeddings.to(device="cpu", dtype=torch.float16)
        if not bool(torch.isfinite(finalized).all().item()):
            raise ValueError("Encoder produced non-finite CPU float16 embeddings")
        return finalized
