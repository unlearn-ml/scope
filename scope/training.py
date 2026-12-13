import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional
from torch.utils import data

from scope import reproducibility

Augment = Callable[[torch.Tensor, torch.Generator], torch.Tensor]
Evaluate = Callable[[nn.Module], dict[str, float]]


def train_loader(
    dataset: data.Dataset,
    indices: np.ndarray,
    batch_size: int,
    seed: int = 0,
    num_workers: int = 0,
) -> data.DataLoader:
  return data.DataLoader(
      data.Subset(dataset, np.asarray(indices).tolist()),
      batch_size=batch_size,
      sampler=reproducibility.SeededShuffle(len(indices), seed, 'train'),
      num_workers=num_workers,
      generator=reproducibility.generator(seed, 'train', 'workers'),
  )


def train(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batches: data.DataLoader,
    epochs: int,
    milestones: Sequence[int] = (),
    augment: Augment | None = None,
    seed: int = 0,
    evaluate: Evaluate | None = None,
) -> list[dict[str, Any]]:
  if epochs < 1:
    raise ValueError(f'epochs must be positive, got {epochs}.')
  device = next(model.parameters()).device
  scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, list(milestones))
  history = []
  for epoch in range(1, epochs + 1):
    model.train()
    generator = reproducibility.generator(seed, 'augment', str(epoch))
    loss_sum = torch.zeros((), device=device)
    samples = 0
    started = time.perf_counter()
    for inputs, labels in batches:
      if augment is not None:
        inputs = augment(inputs, generator)
      inputs, labels = inputs.to(device), labels.to(device)
      optimizer.zero_grad()
      loss = functional.cross_entropy(model(inputs), labels)
      loss.backward()
      optimizer.step()
      loss_sum += loss.detach() * len(labels)
      samples += len(labels)
    scheduler.step()
    record = {
        'epoch': epoch,
        'loss': float(loss_sum) / samples,
        'training_seconds': time.perf_counter() - started,
    }
    if evaluate is not None:
      record['metrics'] = evaluate(model)
    history.append(record)
  model.eval()
  return history
