import open_clip
import torch
import torch.nn as nn
from mmengine.logging import print_log
from mmengine.model import BaseModule

from embodiedscan.registry import MODELS


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)

        self.conv2 = nn.Conv2d(planes,
                               planes,
                               kernel_size=3,
                               stride=stride,
                               padding=1,
                               bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out

@MODELS.register_module()
class CLIPResNet(BaseModule):
    def __init__(self,
                 layers=(3, 4, 6, 3),
                 weightpath=None,
                 clip_model_name='RN50',
                 freeze=True):
        super().__init__()
        if len(layers) != 4:
            raise ValueError(f'`layers` must have 4 stages, got {layers}.')
        self.inplanes = 64
        self.freeze = freeze
        self.clip_model_name = clip_model_name
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, layers[0])  # C1
        self.layer2 = self._make_layer(128, layers[1], stride=2)  # C2
        self.layer3 = self._make_layer(256, layers[2], stride=2)  # C3
        self.layer4 = self._make_layer(512, layers[3], stride=2)  # C4

        if weightpath is not None:
            self.load_clip_weights(weightpath, freeze=freeze)

    def _make_layer(self, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * Bottleneck.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * Bottleneck.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * Bottleneck.expansion),
            )

        layers = [Bottleneck(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * Bottleneck.expansion
        for _ in range(1, blocks):
            layers.append(Bottleneck(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):  # x: (B*T, 3, H, W)
        x = self.relu(self.bn1(self.conv1(x)))  # [B*T, 64, H/2, W/2]
        x = self.pool1(x)  # [B*T, 64, H/4, W/4]
        c1 = self.layer1(x)  # [B*T, 256, H/4, W/4]
        c2 = self.layer2(c1)  # [B*T, 512, H/8, W/8]
        c3 = self.layer3(c2)  # [B*T, 1024, H/16, W/16]
        c4 = self.layer4(c3)  # [B*T, 2048, H/32, W/32]
        return [c1, c2, c3, c4]

    @staticmethod
    def _extract_state_dict(ckpt):
        if not isinstance(ckpt, dict):
            raise TypeError(f'Checkpoint must be dict, got {type(ckpt)}.')

        if 'state_dict' in ckpt and isinstance(ckpt['state_dict'], dict):
            state_dict = ckpt['state_dict']
        elif 'model' in ckpt and isinstance(ckpt['model'], dict):
            state_dict = ckpt['model']
        elif 'model_state_dict' in ckpt and isinstance(ckpt['model_state_dict'], dict):
            state_dict = ckpt['model_state_dict']
        else:
            state_dict = ckpt

        normalized = {}
        for key, value in state_dict.items():
            if key.startswith('module.'):
                key = key[7:]
            normalized[key] = value
        return normalized

    def _freeze_backbone(self):
        for param in self.parameters():
            param.requires_grad = False

    def load_clip_weights(self, ckpt_path, freeze=True):
        print_log(f'Loading CLIP ResNet weights from {ckpt_path}', logger='current')
        clip_ckpt = torch.load(ckpt_path, map_location='cpu')
        state_dict = self._extract_state_dict(clip_ckpt)

        # Prefer direct visual.* keys from checkpoint when available.
        visual_state = {
            key[len('visual.'):]: value
            for key, value in state_dict.items() if key.startswith('visual.')
        }
        if not visual_state:
            clip_model, _, _ = open_clip.create_model_and_transforms(
                self.clip_model_name, pretrained=False)
            incompatible = clip_model.load_state_dict(state_dict, strict=False)
            print_log(
                f'OpenCLIP load strict=False, missing={len(incompatible.missing_keys)}, '
                f'unexpected={len(incompatible.unexpected_keys)}',
                logger='current')
            visual_state = clip_model.visual.state_dict()

        own_state = self.state_dict()
        matched_state = {
            key: value
            for key, value in visual_state.items()
            if key in own_state and own_state[key].shape == value.shape
        }
        incompatible = self.load_state_dict(matched_state, strict=False)
        print_log(
            f'Loaded {len(matched_state)} / {len(own_state)} CLIP visual params; '
            f'missing={len(incompatible.missing_keys)}, '
            f'unexpected={len(incompatible.unexpected_keys)}',
            logger='current')

        if freeze:
            self._freeze_backbone()
