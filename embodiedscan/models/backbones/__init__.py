from .mink_resnet import MinkResNet
from .bilp2_fpn import BLIP2Backbone
from .clip_fpn import CLIPViTBackbone
from .clip_resnet import CLIPResNet
from .dinov2_fpn import DINOv2Backbone

__all__ = [
    'MinkResNet', 'BLIP2Backbone', 'CLIPViTBackbone', 'CLIPResNet',
    'DINOv2Backbone'
]
