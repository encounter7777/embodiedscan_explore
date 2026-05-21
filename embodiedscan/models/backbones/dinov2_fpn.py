import inspect

import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule
from transformers import Dinov2Model

from embodiedscan.registry import MODELS


@MODELS.register_module()
class DINOv2Backbone(BaseModule):

    def __init__(self,
                 pretrained_model_name_or_path='facebook/dinov2-base',
                 out_channels=(256, 512, 1024, 2048),
                 freeze=True):
        super().__init__()
        self.model = Dinov2Model.from_pretrained(
            pretrained_model_name_or_path)
        self.support_interpolate_pos = 'interpolate_pos_encoding' in inspect.signature(
            self.model.forward).parameters
        self.hidden_size = self.model.config.hidden_size
        self.out_channels = out_channels

        self.proj_layers = nn.ModuleList([
            nn.Conv2d(self.hidden_size, c, kernel_size=1) for c in out_channels
        ])

        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False

    def forward(self, x):
        if self.support_interpolate_pos:
            outputs = self.model(
                pixel_values=x, interpolate_pos_encoding=True)
        else:
            outputs = self.model(pixel_values=x)
        hidden_states = outputs.last_hidden_state

        # DINOv2 uses a class token at index 0.
        patch_tokens = hidden_states[:, 1:, :]
        bsz, num_patches, _ = patch_tokens.shape
        feat_h = int(num_patches**0.5)
        feat_w = feat_h
        if feat_h * feat_w != num_patches:
            raise ValueError(
                f'Expected square patch grid, got {num_patches} patches.')

        feat_map = patch_tokens.permute(0, 2, 1).reshape(
            bsz, self.hidden_size, feat_h, feat_w)

        in_h, in_w = x.shape[-2:]
        target_sizes = [
            (max(in_h // 4, 1), max(in_w // 4, 1)),
            (max(in_h // 8, 1), max(in_w // 8, 1)),
            (max(in_h // 16, 1), max(in_w // 16, 1)),
            (max(in_h // 32, 1), max(in_w // 32, 1)),
        ]

        pyramid = []
        for proj, size in zip(self.proj_layers, target_sizes):
            feat = proj(feat_map)
            if feat.shape[-2:] != size:
                feat = F.interpolate(
                    feat, size=size, mode='bilinear', align_corners=False)
            pyramid.append(feat)

        return pyramid
