import math
from typing import Optional, Sequence, Union

import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.logging import print_log
from mmengine.model import BaseModule

from embodiedscan.registry import MODELS


@MODELS.register_module()
class CLIPViTBackbone(BaseModule):
    """CLIP ViT backbone with FPN-compatible multi-scale outputs.

    The OpenCLIP ViT visual trunk produces patch tokens at a single spatial
    stride. This wrapper extracts the last transformer intermediates, reshapes
    them into 2D feature maps, and projects them to the channel dimensions
    expected by the existing FPN.
    """

    def __init__(self,
                 clip_model_name: str = 'ViT-B-16',
                 pretrained: Optional[str] = None,
                 weightpath: Optional[str] = None,
                 out_channels: Sequence[int] = (256, 512, 1024, 2048),
                 out_indices: Union[int, Sequence[int]] = 4,
                 freeze: bool = True):
        super().__init__()
        self.clip_model_name = clip_model_name
        self.pretrained = pretrained
        self.weightpath = weightpath
        self.out_channels = tuple(out_channels)
        self.out_indices = out_indices

        clip_model = open_clip.create_model(
            clip_model_name, pretrained=pretrained)
        if weightpath is not None:
            self._load_clip_weights(clip_model, weightpath)
        self.visual = clip_model.visual

        if not hasattr(self.visual, 'transformer'):
            raise TypeError(
                f'{clip_model_name} does not expose a ViT transformer trunk.')
        if not hasattr(self.visual.transformer, 'forward_intermediates'):
            raise TypeError(
                'The installed OpenCLIP version does not support '
                '`forward_intermediates` for ViT feature extraction.')

        self.hidden_size = self.visual.conv1.out_channels
        self.proj_layers = nn.ModuleList([
            nn.Conv2d(self.hidden_size, c, kernel_size=1)
            for c in self.out_channels
        ])

        if freeze:
            for param in self.visual.parameters():
                param.requires_grad = False

    @staticmethod
    def _extract_state_dict(ckpt):
        if hasattr(ckpt, 'state_dict') and not isinstance(ckpt, dict):
            state_dict = ckpt.state_dict()
        elif not isinstance(ckpt, dict):
            raise TypeError(f'Checkpoint must be dict, got {type(ckpt)}.')
        elif 'state_dict' in ckpt and isinstance(ckpt['state_dict'], dict):
            state_dict = ckpt['state_dict']
        elif 'model' in ckpt and isinstance(ckpt['model'], dict):
            state_dict = ckpt['model']
        elif ('model_state_dict' in ckpt
              and isinstance(ckpt['model_state_dict'], dict)):
            state_dict = ckpt['model_state_dict']
        else:
            state_dict = ckpt

        normalized = {}
        for key, value in state_dict.items():
            if key.startswith('module.'):
                key = key[7:]
            normalized[key] = value
        return normalized

    def _load_clip_weights(self, clip_model: nn.Module, ckpt_path: str):
        print_log(
            f'Loading CLIP ViT weights from {ckpt_path}', logger='current')
        try:
            ckpt = torch.jit.load(ckpt_path, map_location='cpu').eval()
        except RuntimeError:
            ckpt = torch.load(ckpt_path, map_location='cpu')
        state_dict = self._extract_state_dict(ckpt)
        incompatible = clip_model.load_state_dict(state_dict, strict=False)
        print_log(
            f'CLIP ViT load strict=False, '
            f'missing={len(incompatible.missing_keys)}, '
            f'unexpected={len(incompatible.unexpected_keys)}',
            logger='current')

    def _resize_positional_embedding(self, feat_h: int, feat_w: int,
                                     dtype: torch.dtype,
                                     device: torch.device) -> torch.Tensor:
        pos_embed = self.visual.positional_embedding.to(
            device=device, dtype=dtype)
        cls_pos = pos_embed[:1]
        patch_pos = pos_embed[1:]

        old_grid = int(math.sqrt(patch_pos.shape[0]))
        if old_grid * old_grid != patch_pos.shape[0]:
            raise ValueError(
                'Expected square CLIP positional embedding grid, got '
                f'{patch_pos.shape[0]} patch tokens.')

        if old_grid == feat_h and old_grid == feat_w:
            return pos_embed

        patch_pos = patch_pos.reshape(1, old_grid, old_grid, -1).permute(
            0, 3, 1, 2)
        patch_pos = F.interpolate(
            patch_pos,
            size=(feat_h, feat_w),
            mode='bicubic',
            align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(
            feat_h * feat_w, -1)
        return torch.cat([cls_pos, patch_pos], dim=0)

    def _embed_tokens(self, x: torch.Tensor):
        x = self.visual.conv1(x)
        feat_h, feat_w = x.shape[-2:]
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)

        cls_token = self.visual.class_embedding.to(
            device=x.device, dtype=x.dtype)
        cls_token = cls_token.view(1, 1, -1).expand(x.shape[0], -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        x = x + self._resize_positional_embedding(feat_h, feat_w, x.dtype,
                                                  x.device)
        x = self.visual.patch_dropout(x)
        x = self.visual.ln_pre(x)
        return x, feat_h, feat_w

    def forward(self, x):
        tokens, feat_h, feat_w = self._embed_tokens(x)
        _, intermediates = self.visual.transformer.forward_intermediates(
            tokens, indices=self.out_indices, stop_early=False)

        if len(intermediates) != len(self.proj_layers):
            raise ValueError(
                f'Expected {len(self.proj_layers)} CLIP intermediates, got '
                f'{len(intermediates)}. Please adjust `out_indices`.')

        in_h, in_w = x.shape[-2:]
        target_sizes = [
            (max(in_h // 4, 1), max(in_w // 4, 1)),
            (max(in_h // 8, 1), max(in_w // 8, 1)),
            (max(in_h // 16, 1), max(in_w // 16, 1)),
            (max(in_h // 32, 1), max(in_w // 32, 1)),
        ]

        pyramid = []
        for feat, proj, size in zip(intermediates, self.proj_layers,
                                    target_sizes):
            patch_tokens = feat[:, 1:, :]
            feat_map = patch_tokens.reshape(
                patch_tokens.shape[0], feat_h, feat_w,
                self.hidden_size).permute(0, 3, 1, 2).contiguous()
            feat_map = proj(feat_map)
            if feat_map.shape[-2:] != size:
                feat_map = F.interpolate(
                    feat_map,
                    size=size,
                    mode='bilinear',
                    align_corners=False)
            pyramid.append(feat_map)

        return pyramid
