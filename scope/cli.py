import argparse
import itertools
import json
import pathlib
import sys
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils import data

from scope import cifar100
from scope import metrics
from scope import reproducibility
from scope import resnet18
from scope import scope
from scope import splits
from scope import training

_HUGGING_FACE = 'https://huggingface.co/ResearchBrother/scope'


def main(argv: list[str] | None = None) -> None:
  parser = argparse.ArgumentParser(prog='scope')
  commands = parser.add_subparsers(dest='command', required=True)
  _add_train_command(commands)
  _add_unlearn_command(commands)
  _add_evaluate_command(commands)
  args = parser.parse_args(argv)
  args.run(args)


def _add_train_command(commands: Any) -> None:
  parser = commands.add_parser('train')
  _add_data_flags(parser)
  parser.add_argument('--num-forget', type=int)
  parser.add_argument('--trial', type=int, choices=splits.TRIALS)
  parser.add_argument('--learning-rate', type=float, default=0.1)
  parser.add_argument('--momentum', type=float, default=0.9)
  parser.add_argument('--weight-decay', type=float, default=5e-4)
  parser.add_argument('--batch-size', type=int, default=128)
  parser.add_argument('--epochs', type=int, default=150)
  parser.add_argument(
      '--milestones', type=int, nargs='*', default=[40, 80, 120]
  )
  parser.add_argument('--run-seed', type=int, default=0)
  parser.add_argument('--save-model', type=pathlib.Path, required=True)
  parser.add_argument('--output', type=pathlib.Path, required=True)
  parser.set_defaults(run=_train, parser=parser)


def _add_unlearn_command(commands: Any) -> None:
  parser = commands.add_parser('unlearn')
  _add_data_flags(parser)
  _add_forget_flags(parser)
  parser.add_argument('--checkpoint', type=pathlib.Path)
  parser.add_argument('--scheduled-rank', type=int)
  parser.add_argument('--pool-size', type=int, default=64)
  parser.add_argument('--gate-scale', type=float, default=4.0)
  parser.add_argument('--output', type=pathlib.Path, required=True)
  parser.set_defaults(run=_unlearn, parser=parser)


def _add_evaluate_command(commands: Any) -> None:
  parser = commands.add_parser('evaluate')
  _add_data_flags(parser)
  _add_forget_flags(parser)
  parser.add_argument('--checkpoint', type=pathlib.Path)
  parser.add_argument('--output', type=pathlib.Path, required=True)
  parser.set_defaults(run=_evaluate, parser=parser)


def _add_data_flags(parser: argparse.ArgumentParser) -> None:
  parser.add_argument('--data-root', type=pathlib.Path, default='data')
  parser.add_argument('--num-workers', type=int, default=4)
  parser.add_argument(
      '--device', default='cuda' if torch.cuda.is_available() else 'cpu'
  )


def _add_forget_flags(parser: argparse.ArgumentParser) -> None:
  parser.add_argument('--num-forget', type=int, required=True)
  parser.add_argument('--trial', type=int, choices=splits.TRIALS, required=True)


def _train(args: argparse.Namespace) -> None:
  if (args.num_forget is None) != (args.trial is None):
    args.parser.error('Give --num-forget and --trial together.')
  _prepare_outputs(args.parser, args.save_model, args.output)
  environment = reproducibility.environment(args.device)
  reproducibility.make_deterministic()
  train_set = cifar100.load(args.data_root, train=True)
  test_set = cifar100.load(args.data_root, train=False)
  train_indices = np.arange(len(train_set))
  test_indices = np.arange(len(test_set))
  if args.num_forget is not None:
    classes = _forget_classes(args, train_set)
    train_indices = _split(train_set, test_set, classes).retain
    test_indices = np.flatnonzero(~np.isin(test_set.targets, classes))
  batches = training.train_loader(
      train_set, train_indices, args.batch_size, args.run_seed, args.num_workers
  )
  reproducibility.manual_seed(args.run_seed, 'model')
  model = resnet18.ResNet18(num_classes=len(train_set.classes))
  model.to(args.device)
  optimizer = torch.optim.SGD(
      model.parameters(),
      lr=args.learning_rate,
      momentum=args.momentum,
      weight_decay=args.weight_decay,
  )
  history = training.train(
      model,
      optimizer,
      batches,
      args.epochs,
      args.milestones,
      augment=cifar100.augment,
      seed=args.run_seed,
      evaluate=_with_progress(
          _test_accuracy(test_set, test_indices, args.num_workers)
      ),
  )
  _save_model(args.save_model, model)
  _write(
      args.output,
      {
          'command': 'train',
          'settings': {
              'learning_rate': args.learning_rate,
              'momentum': args.momentum,
              'weight_decay': args.weight_decay,
              'batch_size': args.batch_size,
              'epochs': args.epochs,
              'milestones': args.milestones,
          },
          'forget': _forget(args),
          'sizes': {'train': len(train_indices), 'test': len(test_indices)},
          'run_seed': args.run_seed,
          'epochs': history,
          'fingerprints': {
              'model': reproducibility.fingerprint(args.save_model),
              'train': reproducibility.fingerprint(train_indices),
              'test': reproducibility.fingerprint(test_indices),
          },
          'environment': environment,
      },
  )
  print(json.dumps(history[-1], indent=2, sort_keys=True))


def _unlearn(args: argparse.Namespace) -> None:
  if args.scheduled_rank is None:
    if args.num_forget not in scope.RANK_SCHEDULE:
      args.parser.error('Give --scheduled-rank for this --num-forget.')
    args.scheduled_rank = scope.RANK_SCHEDULE[args.num_forget]
  checkpoint = args.checkpoint or _hugging_face_model(
      args.parser, 'original.pt'
  )
  _check_inputs(args.parser, checkpoint)
  _prepare_outputs(args.parser, args.output)
  environment = reproducibility.environment(args.device)
  reproducibility.make_deterministic()
  train_set = cifar100.load(args.data_root, train=True)
  test_set = cifar100.load(args.data_root, train=False)
  classes = _forget_classes(args, train_set)
  split = _split(train_set, test_set, classes)
  model = _load_model(checkpoint, len(train_set.classes), args.device)
  method = scope.SCOPE(
      model.fc.weight,
      classes,
      scheduled_rank=args.scheduled_rank,
      pool_size=args.pool_size,
      gate_scale=args.gate_scale,
  )
  forget = metrics.extract(model, train_set, split.forget, args.num_workers)
  feature_map = method.erase(forget.features, forget.labels)
  result = metrics.evaluate(
      scope.ErasedModel(model, feature_map),
      train_set,
      test_set,
      split,
      num_workers=args.num_workers,
  )
  _write(
      args.output,
      {
          'command': 'unlearn',
          'settings': {
              'scheduled_rank': args.scheduled_rank,
              'pool_size': args.pool_size,
              'gate_scale': args.gate_scale,
          },
          'forget': _forget(args),
          'forget_classes': classes,
          'erased_rank': feature_map.erased_basis.shape[1],
          'sizes': _sizes(split),
          'metrics': result,
          'fingerprints': {
              'checkpoint': reproducibility.fingerprint(checkpoint),
              **_split_fingerprints(split),
          },
          'environment': environment,
      },
  )
  print(json.dumps(result, indent=2, sort_keys=True))


def _evaluate(args: argparse.Namespace) -> None:
  checkpoint = args.checkpoint or _hugging_face_model(
      args.parser,
      f'retrain_{args.num_forget}_classes_trial_{args.trial}.pt',
  )
  _check_inputs(args.parser, checkpoint)
  _prepare_outputs(args.parser, args.output)
  environment = reproducibility.environment(args.device)
  reproducibility.make_deterministic()
  train_set = cifar100.load(args.data_root, train=True)
  test_set = cifar100.load(args.data_root, train=False)
  classes = _forget_classes(args, train_set)
  split = _split(train_set, test_set, classes)
  model = _load_model(checkpoint, len(train_set.classes), args.device)
  result = metrics.evaluate(
      model, train_set, test_set, split, num_workers=args.num_workers
  )
  _write(
      args.output,
      {
          'command': 'evaluate',
          'forget': _forget(args),
          'forget_classes': classes,
          'sizes': _sizes(split),
          'metrics': result,
          'fingerprints': {
              'checkpoint': reproducibility.fingerprint(checkpoint),
              **_split_fingerprints(split),
          },
          'environment': environment,
      },
  )
  print(json.dumps(result, indent=2, sort_keys=True))


def _check_inputs(
    parser: argparse.ArgumentParser, *paths: pathlib.Path
) -> None:
  for path in paths:
    if not path.is_file():
      parser.error(f'{path} does not exist.')


def _prepare_outputs(
    parser: argparse.ArgumentParser, *paths: pathlib.Path
) -> None:
  for path in paths:
    if path.exists():
      parser.error(f'{path} already exists.')
    path.parent.mkdir(parents=True, exist_ok=True)


def _forget_classes(
    args: argparse.Namespace, train_set: data.Dataset
) -> list[int]:
  return splits.forget_classes(
      len(train_set.classes), args.num_forget, args.trial
  )


def _split(
    train_set: data.Dataset, test_set: data.Dataset, classes: list[int]
) -> splits.Split:
  return splits.class_forgetting(train_set.targets, test_set.targets, classes)


def _hugging_face_model(
    parser: argparse.ArgumentParser, name: str
) -> pathlib.Path:
  config = json.loads(_download('config.json').read_text(encoding='utf-8'))
  file = f'cifar100_resnet18/{name}'
  if file not in config['sha256']:
    parser.error(f'{_HUGGING_FACE} has no {name}; give --checkpoint.')
  return _download(file, config['sha256'][file])


def _download(file: str, checksum: str | None = None) -> pathlib.Path:
  path = pathlib.Path('models', file)
  if not path.exists():
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.hub.download_url_to_file(
        f'{_HUGGING_FACE}/resolve/main/{file}', str(path), hash_prefix=checksum
    )
  return path


def _load_model(
    checkpoint: pathlib.Path, num_classes: int, device: str
) -> resnet18.ResNet18:
  model = resnet18.ResNet18(num_classes=num_classes)
  model.load_state_dict(
      torch.load(checkpoint, map_location='cpu', weights_only=True)
  )
  return model.to(device)


def _test_accuracy(
    test_set: data.Dataset, indices: np.ndarray, num_workers: int
) -> training.Evaluate:

  def test_accuracy(model: nn.Module) -> dict[str, float]:
    test = metrics.extract(model, test_set, indices, num_workers)
    return {'test_accuracy': metrics.accuracies(model.fc, (test,))[0]}

  return test_accuracy


def _with_progress(evaluate: training.Evaluate) -> training.Evaluate:
  epochs = itertools.count(1)

  def evaluate_and_print(model: nn.Module) -> dict[str, float]:
    result = evaluate(model)
    line = {'epoch': next(epochs), **result}
    print(json.dumps(line, sort_keys=True), file=sys.stderr, flush=True)
    return result

  return evaluate_and_print


def _forget(args: argparse.Namespace) -> dict[str, int] | None:
  if args.num_forget is None:
    return None
  return {'num_forget': args.num_forget, 'trial': args.trial}


def _sizes(split: splits.Split) -> dict[str, int]:
  return {name: len(indices) for name, indices in split._asdict().items()}


def _split_fingerprints(split: splits.Split) -> dict[str, str]:
  return {
      name: reproducibility.fingerprint(indices)
      for name, indices in split._asdict().items()
  }


def _save_model(path: pathlib.Path, model: nn.Module) -> None:
  with path.open('xb') as f:
    torch.save(model.state_dict(), f)


def _write(path: pathlib.Path, record: dict[str, Any]) -> None:
  with path.open('x', encoding='utf-8') as f:
    json.dump(record, f, indent=2, sort_keys=True)
    f.write('\n')
