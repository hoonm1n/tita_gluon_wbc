import math

import torch
import torch.nn as nn

from flash_rl.agents.flashSAC.layer import (
    EnsembleCategoricalValue,
    EnsembleFlashSACBlock,
    EnsembleFlashSACEmbedder,
    EnsembleUnitRMSNorm,
    FlashSACBlock,
    FlashSACEmbedder,
    NormalTanhPolicy,
    UnitRMSNorm,
)


class FlashSACActor(nn.Module):
    def __init__(
        self,
        num_blocks: int,
        input_dim: int,
        hidden_dim: int,
        action_dim: int,
    ):
        super().__init__()
        self.embedder = FlashSACEmbedder(input_dim=input_dim, hidden_dim=hidden_dim)
        self.encoder = nn.ModuleList([FlashSACBlock(hidden_dim) for _ in range(num_blocks)])
        self.post_norm = UnitRMSNorm(hidden_dim)
        self.predictor = NormalTanhPolicy(hidden_dim=hidden_dim, action_dim=action_dim)

    def inputs(self, observations: torch.Tensor) -> torch.Tensor:
        return observations

    def training_inputs(
        self, observations: torch.Tensor, training: bool,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self.inputs(observations), {}

    def get_mean_and_std(
        self,
        observations: torch.Tensor,
        training: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.inputs(observations)
        x = self.embedder(x, training)
        for block in self.encoder:
            x = block(x, training)
        x = self.post_norm(x)
        mean, std = self.predictor.get_mean_and_std(x, training)
        return mean, std

    def forward(
        self,
        observations: torch.Tensor,
        training: bool,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x, auxiliary = self.training_inputs(observations, training)
        x = self.embedder(x, training)
        for block in self.encoder:
            x = block(x, training)
        x = self.post_norm(x)
        actions, info = self.predictor(x, training)
        info.update(auxiliary)
        return actions, info


class FlashSACHistoryActor(FlashSACActor):
    feature_dim = 163
    observation_dim = 299

    def __init__(self, num_blocks, input_dim, hidden_dim, action_dim):
        if input_dim != self.observation_dim:
            raise ValueError(f"History actor requires {self.observation_dim} inputs")
        super().__init__(num_blocks, self.feature_dim, hidden_dim, action_dim)
        self.temporal_encoder = nn.Sequential(
            nn.Linear(297, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, 128),
        )

    def inputs(self, observations):
        latent = self.temporal_encoder(observations[..., :297])
        return torch.cat((latent, observations[..., 8 * 33:]), dim=-1)


class FlashSACVelocityProgressActor(FlashSACHistoryActor):
    observation_dim = 297
    feature_dim = 161


TITA_VELOCITY_PROGRESS_ARCH = "tita_history_velocity_progress_v1"
TITA_ESTIMATOR_ARCH = "tita_history_estimator_v1"
TITA_STATE_SCALES = (1.5, 1.5, 1.5, .085)


class FlashSACHistoryEstimatorActor(FlashSACHistoryActor):
    feature_dim = 167

    def __init__(self, num_blocks, input_dim, hidden_dim, action_dim):
        super().__init__(num_blocks, input_dim, hidden_dim, action_dim)
        self.proprioception = nn.Sequential(nn.Linear(252, 64), nn.LayerNorm(64), nn.SiLU())
        self.estimator = nn.Sequential(nn.Linear(192, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 4))

    def inputs(self, observations):
        return self.training_inputs(observations, False)[0]

    def training_inputs(self, observations, training):
        policy_features = super().inputs(observations)
        frames = observations[..., :297].unflatten(-1, (9, 33))
        proprioception = self.proprioception(frames[..., :28].flatten(-2))
        estimate = self.estimator(torch.cat((policy_features[..., :128], proprioception), dim=-1))
        inputs = torch.cat((policy_features, estimate.detach()), dim=-1)
        return inputs, {"state_estimate": estimate} if training else {}


def make_actor(architecture, num_blocks, input_dim, hidden_dim, action_dim):
    actor = {"flashsac": FlashSACActor, "tita_history_v1": FlashSACHistoryActor,
             TITA_VELOCITY_PROGRESS_ARCH: FlashSACVelocityProgressActor,
             TITA_ESTIMATOR_ARCH: FlashSACHistoryEstimatorActor}[architecture]
    return actor(num_blocks, input_dim, hidden_dim, action_dim)


class FlashSACDoubleCritic(nn.Module):
    """
    Double-Q for Clipped Double Q-learning.
    https://arxiv.org/pdf/1802.09477v3

    Fuses N parallel critic networks into single batched operations.
    All internal computation uses (N, batch, dim) tensor layout.
    """

    def __init__(
        self,
        num_blocks: int,
        input_dim: int,
        hidden_dim: int,
        num_bins: int,
        min_v: float,
        max_v: float,
        num_qs: int = 2,
    ):
        super().__init__()
        self.num_qs = num_qs

        self.embedder = EnsembleFlashSACEmbedder(num_qs, input_dim, hidden_dim)
        self.encoder = nn.ModuleList([EnsembleFlashSACBlock(num_qs, hidden_dim) for _ in range(num_blocks)])
        self.post_norm = EnsembleUnitRMSNorm(num_qs, hidden_dim)
        self.predictor = EnsembleCategoricalValue(
            num_ensemble=num_qs,
            hidden_dim=hidden_dim,
            num_bins=num_bins,
            min_v=min_v,
            max_v=max_v,
        )

    def forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        training: bool,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = torch.cat((observations, actions), dim=-1)  # [B, in_dim]
        x = x.unsqueeze(0).expand(self.num_qs, -1, -1)  # [num_qs, B, in_dim]
        x = self.embedder(x, training)
        for block in self.encoder:
            x = block(x, training)
        x = self.post_norm(x)
        qs, infos = self.predictor(x, training)
        return qs, infos


class FlashSACTemperature(nn.Module):
    def __init__(self, initial_value: float = 0.01):
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor([math.log(initial_value)], dtype=torch.float32))

    def forward(self) -> torch.Tensor:
        return torch.exp(self.log_temp)
