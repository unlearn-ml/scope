from scope import cifar100
from scope import metrics
from scope import reproducibility
from scope import resnet18
from scope import scope as method
from scope import splits
from scope import training

__version__ = '0.0.1'

SCOPE = method.SCOPE
ErasedFeatureMap = method.ErasedFeatureMap
ErasedModel = method.ErasedModel
ResNet18 = resnet18.ResNet18
Split = splits.Split
class_forgetting = splits.class_forgetting
forget_classes = splits.forget_classes
train = training.train
evaluate = metrics.evaluate
make_deterministic = reproducibility.make_deterministic
