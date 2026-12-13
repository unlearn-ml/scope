from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

TRIALS = (1, 2, 3)
_BENCHMARK_ORDER = '25 58 38 23 96 54 51 49 98 66 16 52 40 71 63 79 53 12 46 55'
_PERMUTATION_SEEDS = {2: 2023, 3: 2024}
_TEST_HALF_SEED = 2027


class Split(NamedTuple):
  forget: np.ndarray
  retain: np.ndarray
  test_forget: np.ndarray
  test_retain: np.ndarray


def forget_classes(num_classes: int, num_forget: int, trial: int) -> list[int]:
  if trial not in TRIALS:
    raise ValueError(f'trial must be one of {TRIALS}, got {trial}.')
  if trial == 1:
    order = [int(label) for label in _BENCHMARK_ORDER.split()]
  else:
    random_state = np.random.RandomState(_PERMUTATION_SEEDS[trial])
    order = random_state.permutation(num_classes).tolist()
  if not 0 < num_forget <= len(order):
    raise ValueError(
        f'num_forget must be in [1, {len(order)}], got {num_forget}.'
    )
  return order[:num_forget]


def class_forgetting(
    train_labels: Sequence[int],
    test_labels: Sequence[int],
    classes: Sequence[int],
) -> Split:
  train_labels = np.asarray(train_labels)
  test_labels = np.asarray(test_labels)
  forgotten = np.isin(train_labels, classes)
  test_half = _test_half(test_labels)
  test_forgotten = np.isin(test_labels[test_half], classes)
  return Split(
      forget=np.flatnonzero(forgotten),
      retain=np.flatnonzero(~forgotten),
      test_forget=test_half[test_forgotten],
      test_retain=test_half[~test_forgotten],
  )


def _test_half(labels: np.ndarray) -> np.ndarray:
  chosen = []
  for label in np.unique(labels).tolist():
    candidates = np.flatnonzero(labels == label)
    random_state = np.random.RandomState(_TEST_HALF_SEED + label)
    order = random_state.permutation(len(candidates))
    chosen.append(candidates[order[(len(candidates) + 1) // 2 :]])
  return np.sort(np.concatenate(chosen))
