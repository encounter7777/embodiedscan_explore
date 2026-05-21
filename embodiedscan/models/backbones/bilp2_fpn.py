import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Blip2Model

from mmengine.model import BaseModule
from embodiedscan.registry import MODELS

@MODELS.register_module()
class BLIP2Backbone(nn.Module):
    def __init__(self, pretrained_path=None):
        super().__init__()
        self.model = Blip2Model.from_pretrained(pretrained_path, trust_remote_code=True).vision_model
        # 冻结所有权重
        for param in self.model.parameters():
            param.requires_grad = False
        # 输出维度固定为 1408，故从 1408 映射到各层维度
        self.proj_layers = nn.ModuleList([
            nn.Sequential(  # Output 0: [256, 120, 120]
                nn.Conv2d(1408, 256, kernel_size=1),
                nn.Upsample(size=(120, 120), mode='bilinear', align_corners=False),
            ),
            nn.Sequential(  # Output 1: [512, 60, 60]
                nn.Conv2d(1408, 512, kernel_size=1),
                nn.Upsample(size=(60, 60), mode='bilinear', align_corners=False),
            ),
            nn.Sequential(  # Output 2: [1024, 30, 30]
                nn.Conv2d(1408, 1024, kernel_size=1),
                nn.Upsample(size=(30, 30), mode='bilinear', align_corners=False),
            ),
            nn.Sequential(  # Output 3: [2048, 15, 15]
                nn.Conv2d(1408, 2048, kernel_size=1),
                nn.Upsample(size=(15, 15), mode='bilinear', align_corners=False),
            )
        ])

    def forward(self, x):  # x: [B, 3, H, W]
        B = x.shape[0]

        # 使用 BLIP2 ViT Backbone 提取特征，自动插值位置编码
        outputs = self.model(pixel_values=x, interpolate_pos_encoding=True)
        hidden_states = outputs.last_hidden_state  # [B, N+1, 1408]

        # 去掉 CLS token
        patch_tokens = hidden_states[:, 1:, :]  # [B, N, 1408]

        # 计算 patch 数量并 reshape 成 feature map 格式
        num_patches = patch_tokens.shape[1]
        feat_size = int(num_patches ** 0.5)
        feat_map = patch_tokens.permute(0, 2, 1).reshape(B, 1408, feat_size, feat_size)  # [B, 1408, H', W']

        # 生成 FPN 多尺度特征图
        pyramid = [proj(feat_map) for proj in self.proj_layers]
        return pyramid


#✅ 测试任意分辨率输入
if __name__ == "__main__":
    model = BLIP2Backbone(pretrained_path="./weights/blip2").eval()

    dummy_input = torch.randn(1, 3, 480, 480)  # 任意尺寸输入

    with torch.no_grad():
        features = model(dummy_input)

    for i, f in enumerate(features):
        print(f"Output {i}: shape = {f.shape}")
