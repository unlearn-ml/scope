from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import torch
from sklearn import linear_model
from sklearn import model_selection
from sklearn import pipeline
from sklearn import preprocessing
from sklearn import svm
from torch import nn
from torch.nn import functional
from torch.utils import data

from scope import reproducibility
from scope import splits

RELEARNED_HEAD_SEEDS = (2022, 2023, 2024)


class Features(NamedTuple):
  features: torch.Tensor
  labels: torch.Tensor


def evaluate(
    model: nn.Module,
    train_set: data.Dataset,
    test_set: data.Dataset,
    split: splits.Split,
    num_workers: int = 0,
    seed: int = 0,
) -> dict[str, Any]:
  return audit(
      model.fc,
      forget=extract(model, train_set, split.forget, num_workers),
      retain=extract(model, train_set, split.retain, num_workers),
      test_forget=extract(model, test_set, split.test_forget, num_workers),
      test_retain=extract(model, test_set, split.test_retain, num_workers),
      seed=seed,
  )


def audit(
    head: nn.Linear,
    forget: Features,
    retain: Features,
    test_forget: Features,
    test_retain: Features,
    seed: int = 0,
) -> dict[str, Any]:
  parts = (forget, retain, test_forget, test_retain)
  relearned_heads = relearn_heads(forget, retain, head.out_features)
  return {
      'deployed_head': summary([accuracies(head, parts)]),
      're_extraction': summary(
          [accuracies(relearned, parts) for relearned in relearned_heads]
      ),
      'membership_inference': membership_inference(
          head, forget, retain, test_retain, seed
      ),
      'forget_separability': forget_separability(forget),
  }


@torch.no_grad()
def extract(
    model: nn.Module,
    dataset: data.Dataset,
    indices: np.ndarray,
    num_workers: int = 0,
    batch_size: int = 256,
) -> Features:
  loader = data.DataLoader(
      data.Subset(dataset, np.asarray(indices).tolist()),
      batch_size=batch_size,
      num_workers=num_workers,
      generator=torch.Generator(),
  )
  device = next(model.parameters()).device
  model.eval()
  features = []
  labels = []
  for inputs, targets in loader:
    features.append(model.features(inputs.to(device)))
    labels.append(targets.to(device))
  return Features(torch.cat(features), torch.cat(labels))


def relearn_heads(
    forget: Features,
    retain: Features,
    num_classes: int,
    seeds: Sequence[int] = RELEARNED_HEAD_SEEDS,
    learning_rate: float = 1e-3,
    epochs: int = 10,
    batch_size: int = 64,
) -> list[nn.Linear]:
  features = torch.cat([forget.features, retain.features])
  labels = torch.cat([forget.labels, retain.labels])
  heads = []
  for seed in seeds:
    torch.manual_seed(seed)
    head = nn.Linear(features.shape[1], num_classes).to(features.device)
    nn.init.xavier_normal_(head.weight)
    nn.init.zeros_(head.bias)
    optimizer = torch.optim.SGD(head.parameters(), lr=learning_rate)
    for _ in range(epochs):
      order = torch.randperm(len(labels), device=features.device)
      for batch in order.split(batch_size):
        optimizer.zero_grad()
        loss = functional.cross_entropy(head(features[batch]), labels[batch])
        loss.backward()
        optimizer.step()
    heads.append(head)
  return heads


@torch.no_grad()
def accuracies(head: nn.Module, parts: tuple[Features, ...]) -> list[float]:
  return [
      100 * float((head(features).argmax(dim=1) == labels).double().mean())
      for features, labels in parts
  ]


def summary(accuracies_of_heads: list[list[float]]) -> dict[str, float]:
  forget, retain, test_forget, test_retain = np.mean(
      accuracies_of_heads, axis=0
  ).tolist()
  return {
      'forget_accuracy': forget,
      'retain_accuracy': retain,
      'test_forget_accuracy': test_forget,
      'test_retain_accuracy': test_retain,
      'harmonic_mean': harmonic_mean(retain, 100 - forget),
      'test_harmonic_mean': harmonic_mean(test_retain, 100 - test_forget),
  }


def harmonic_mean(retain_accuracy: float, forget_error: float) -> float:
  if retain_accuracy + forget_error == 0:
    return 0.0
  return 2 * retain_accuracy * forget_error / (retain_accuracy + forget_error)


@torch.no_grad()
def membership_inference(
    head: nn.Module,
    forget: Features,
    retain: Features,
    test_retain: Features,
    seed: int = 0,
    limit: int = 2000,
) -> float:
  generator = reproducibility.generator(seed, 'membership inference')
  members = _subsample(_confidence(head, retain), limit, generator)
  nonmembers = _subsample(_confidence(head, test_retain), limit, generator)
  attack = svm.SVC(C=3, gamma='auto', kernel='rbf')
  attack.fit(
      np.concatenate([members, nonmembers]),
      np.repeat([1, 0], [len(members), len(nonmembers)]),
  )
  return 100 * float(attack.predict(_confidence(head, forget)).mean())


def forget_separability(forget: Features, count: int = 3) -> float:
  features = forget.features.cpu().numpy()
  labels = forget.labels.cpu().numpy()
  if len(np.unique(labels)) < 2:
    return float('nan')
  scores = []
  for number in range(count):
    fitted, scored, fitted_labels, scored_labels = (
        model_selection.train_test_split(
            features,
            labels,
            test_size=0.3,
            random_state=number,
            stratify=labels,
        )
    )
    probe = pipeline.make_pipeline(
        preprocessing.StandardScaler(),
        linear_model.LogisticRegression(C=1.0, max_iter=2000),
    )
    probe.fit(fitted, fitted_labels)
    scores.append(probe.score(scored, scored_labels))
  return 100 * float(np.mean(scores))


def _confidence(head: nn.Module, part: Features) -> np.ndarray:
  probabilities = torch.softmax(head(part.features), dim=1)
  return probabilities.gather(1, part.labels[:, None]).cpu().numpy()


def _subsample(
    values: np.ndarray, limit: int, generator: torch.Generator
) -> np.ndarray:
  order = torch.randperm(len(values), generator=generator)
  return values[order[:limit].numpy()]
