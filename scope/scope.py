import math
from collections.abc import Sequence

import torch
from torch import nn

RANK_SCHEDULE = {1: 1, 2: 2, 5: 8, 10: 16, 20: 24}


class SCOPE:

  def __init__(
      self,
      head_weight: torch.Tensor,
      forget_classes: Sequence[int],
      scheduled_rank: int,
      pool_size: int = 64,
      gate_scale: float = 4.0,
      stabilizer: float = 1e-6,
      degeneracy_threshold: float = 1e-4,
  ):
    _check_positive('gate_scale', gate_scale)
    _check_positive('stabilizer', stabilizer)
    _check_positive('degeneracy_threshold', degeneracy_threshold)
    if not 0 <= scheduled_rank <= pool_size:
      raise ValueError(
          f'scheduled_rank must be in [0, {pool_size}], got {scheduled_rank}.'
      )
    self.head_weight = head_weight.detach().double()
    self.forget_classes = sorted(set(forget_classes))
    self.retain_classes = sorted(
        set(range(len(head_weight))) - set(forget_classes)
    )
    if not self.forget_classes or not self.retain_classes:
      raise ValueError('The forget and the retain set need at least one class.')
    self.scheduled_rank = scheduled_rank
    self.pool_size = pool_size
    self.gate_scale = gate_scale
    self.stabilizer = stabilizer
    self.degeneracy_threshold = degeneracy_threshold

  def erase(
      self, forget_features: torch.Tensor, forget_labels: torch.Tensor
  ) -> 'ErasedFeatureMap':
    forget_features = forget_features.double()
    class_means = torch.stack(
        [
            forget_features[forget_labels == label].mean(dim=0)
            for label in self.forget_classes
        ]
    )
    forget_discriminant_basis = self._principal_directions(
        class_means - class_means.mean(dim=0)
    )
    forget_discriminant_rank = forget_discriminant_basis.shape[1]
    residual_features = forget_features - _projection(
        forget_features, forget_discriminant_basis
    )
    residual_directions = self._principal_directions(residual_features)
    residual_directions = residual_directions[:, : self.pool_size]
    order = torch.argsort(
        self._score(residual_directions), descending=True, stable=True
    )
    erased_rank = min(
        max(self.scheduled_rank, forget_discriminant_rank),
        int(torch.linalg.matrix_rank(forget_features)),
    )
    added_directions = residual_directions[
        :, order[: erased_rank - forget_discriminant_rank]
    ]
    erased_basis = torch.cat(
        [forget_discriminant_basis, added_directions], dim=1
    )
    return ErasedFeatureMap(
        erased_basis,
        self.head_weight,
        self.forget_classes,
        self.retain_classes,
        self.gate_scale,
    )

  def _principal_directions(self, features: torch.Tensor) -> torch.Tensor:
    _, singular_values, directions = torch.linalg.svd(
        features, full_matrices=False
    )
    threshold = self.degeneracy_threshold * singular_values.max()
    return directions[singular_values > threshold].T

  def _score(self, directions: torch.Tensor) -> torch.Tensor:
    readout = (self.head_weight @ directions).square()
    forget_readout = readout[self.forget_classes].sum(dim=0)
    retain_cost = readout[self.retain_classes].sum(dim=0)
    return forget_readout / (retain_cost + self.stabilizer)


class ErasedFeatureMap(nn.Module):

  def __init__(
      self,
      erased_basis: torch.Tensor,
      head_weight: torch.Tensor,
      forget_classes: Sequence[int],
      retain_classes: Sequence[int],
      gate_scale: float,
  ):
    super().__init__()
    self.register_buffer('erased_basis', erased_basis.float())
    self.register_buffer('head_weight', head_weight.float())
    self.forget_classes = list(forget_classes)
    self.retain_classes = list(retain_classes)
    self.gate_scale = gate_scale

  def forward(self, features: torch.Tensor) -> torch.Tensor:
    gate = self.gate(features)[:, None]
    return features - gate * _projection(features, self.erased_basis)

  def gate(self, features: torch.Tensor) -> torch.Tensor:
    scores = features @ self.head_weight.T
    forget_score = scores[:, self.forget_classes].amax(dim=1)
    retain_score = scores[:, self.retain_classes].amax(dim=1)
    margin = forget_score - retain_score
    if math.isinf(self.gate_scale):
      return (margin > 0).to(features.dtype)
    return torch.sigmoid(self.gate_scale * margin)


class ErasedModel(nn.Module):

  def __init__(self, model: nn.Module, feature_map: ErasedFeatureMap):
    super().__init__()
    self.model = model
    self.feature_map = feature_map
    self.fc = model.fc

  def features(self, inputs: torch.Tensor) -> torch.Tensor:
    return self.feature_map(self.model.features(inputs))

  def forward(self, inputs: torch.Tensor) -> torch.Tensor:
    return self.fc(self.features(inputs))


def _projection(features: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
  return features @ basis @ basis.T


def _check_positive(name: str, value: float) -> None:
  if math.isnan(value) or value <= 0:
    raise ValueError(f'{name} must be positive, got {value}.')
