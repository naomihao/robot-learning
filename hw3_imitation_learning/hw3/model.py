"""Model definitions for SO-100 imitation policies."""

from __future__ import annotations
import torch.nn.functional as F
import abc
from typing import Literal, TypeAlias

import torch
from torch import nn


class BasePolicy(nn.Module, metaclass=abc.ABCMeta):
    """Base class for action chunking policies."""

    def __init__(self, state_dim: int, action_dim: int, chunk_size: int) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size

    @abc.abstractmethod
    def compute_loss(self, state: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        """Compute training loss for a batch."""
        raise NotImplementedError

    @abc.abstractmethod
    def sample_actions(self, state: torch.Tensor) -> torch.Tensor:
        """Generate a chunk of actions with shape (batch, chunk_size, action_dim)."""
        raise NotImplementedError


# TODO: Students implement ObstaclePolicy here.
class ObstaclePolicy(BasePolicy):
    """Predicts action chunks with an MSE loss.

    A simple MLP that maps a state vector to a flat action chunk
    (chunk_size * action_dim) and reshapes to (B, chunk_size, action_dim).
    """

<<<<<<< HEAD
    def forward(self) -> torch.Tensor:
=======
    def __init__(
        self,state_dim:int, action_dim:int, chunk_size:int
    ) -> None:
        super().__init__(state_dim,action_dim,chunk_size)
        # self.net = nn.Sequential(
        #     nn.Linear(state_dim, 256),
        #     nn.ReLU(),
        #     nn.Linear(256, 256),
        #     nn.ReLU(),
        #     nn.Linear(256, chunk_size*action_dim)
        # )
        H=512
        self.net = nn.Sequential(
            nn.Linear(state_dim, H),
            nn.LayerNorm(H),
            nn.GELU(),

            nn.Linear(H, H),
            nn.LayerNorm(H),
            nn.GELU(),
            nn.Dropout(0.1),

            nn.Linear(H, H),
            nn.LayerNorm(H),
            nn.GELU(),
            nn.Dropout(0.1),

            nn.Linear(H, chunk_size * action_dim),
        )

    def forward(
        self,state: torch.Tensor
    ) -> torch.Tensor:
>>>>>>> 51100bfc (hw3-ex1)
        """Return predicted action chunk of shape (B, chunk_size, action_dim)."""
        flat_actions = self.net(state)
        batch_size=state.shape[0]
        action_chunks =flat_actions.view(batch_size, self.chunk_size, self.action_dim)
        return action_chunks

<<<<<<< HEAD
    def compute_loss(self, state: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def sample_actions(self, state: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
=======
    def compute_loss(
        self,state: torch.Tensor,action_chunk: torch.Tensor
    ) -> torch.Tensor:
        predicted_actions = self.forward(state)
        loss=F.mse_loss(predicted_actions, action_chunk)
        return loss

    def sample_actions(
        self,
        state: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward(state)
>>>>>>> 51100bfc (hw3-ex1)


# TODO: Students implement MultiTaskPolicy here.
class MultiTaskPolicy(BasePolicy):
    """Goal-conditioned policy for the multicube scene."""

    def compute_loss(self, state: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def sample_actions(self, state: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self) -> torch.Tensor:
        """Return predicted action chunk of shape (B, chunk_size, action_dim)."""
        raise NotImplementedError


PolicyType: TypeAlias = Literal["obstacle", "multitask"]


def build_policy(
    policy_type: PolicyType,
    *,
    state_dim: int,
    action_dim: int,
<<<<<<< HEAD
    # TODO,
=======
    chunk_size: int=16,
    **kwargs,
>>>>>>> 51100bfc (hw3-ex1)
) -> BasePolicy:
    if policy_type == "obstacle":
        return ObstaclePolicy(
            action_dim=action_dim,
            state_dim=state_dim,
            # TODO: Build with your chosen specifications
            chunk_size=chunk_size
        )
    if policy_type == "multitask":
        return MultiTaskPolicy(
            action_dim=action_dim,
            state_dim=state_dim,
            # TODO: Build with your chosen specifications
            chunk_size=chunk_size
        )
    raise ValueError(f"Unknown policy type: {policy_type}")
