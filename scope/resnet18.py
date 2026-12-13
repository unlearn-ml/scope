import torch
import torchvision
from torch.nn import functional


class ResNet18(torchvision.models.ResNet):

  def __init__(self, num_classes: int, input_size: int = 224):
    super().__init__(
        torchvision.models.resnet.BasicBlock,
        [2, 2, 2, 2],
        num_classes=num_classes,
    )
    self.input_size = input_size

  def features(self, inputs: torch.Tensor) -> torch.Tensor:
    outputs = functional.interpolate(
        inputs, size=self.input_size, mode='bilinear', align_corners=False
    )
    outputs = self.maxpool(self.relu(self.bn1(self.conv1(outputs))))
    outputs = self.layer4(self.layer3(self.layer2(self.layer1(outputs))))
    return torch.flatten(self.avgpool(outputs), 1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.fc(self.features(x))
