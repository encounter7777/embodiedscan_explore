# profile_flops.py

import torch
from torch.utils.data import DataLoader
from mmengine.config import Config
from mmengine.dataset import default_collate
from fvcore.nn import FlopCountAnalysis, parameter_count_table
from rich import print
from rich.progress import track

# 导入注册表
from embodiedscan.registry import DATASETS, TRANSFORMS, MODELS

# 导入自定义模块触发注册
import embodiedscan.datasets
import embodiedscan.models
import embodiedscan.datasets.transforms
from thop import profile


import os
basepath = './configs/occupancy/'
cfg_paths =['mv-occ_8xb1_embodiedscan-occ-80class.py',
            'mv-occ_blip2.py','mv-occ_dinov2.py',
            'mv-occ_clip.py','mv-occ_clip_vit.py',
           ]
def para_count(cfg_path):
    print("[✅] 模块导入完成，开始加载配置文件...")
    # --- 配置文件 ---
    cfg = Config.fromfile(basepath+cfg_path)
    print("[✅] 配置文件加载完成")
    # ===================== 构建模型 ===================== #
    model_cfg = cfg.model
    # ⚠️ 添加 _scope_ 指定自定义 registry
    model_cfg['_scope_'] = 'embodiedscan'
    model = MODELS.build(model_cfg).cuda().eval()

    print(f"[✅] 成功构建模型: {type(model)}")
    # # ===================== 模型参数统计 ===================== #
    print(parameter_count_table(model))
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型总参数量(包含冻结) ：{total_params} 个")
    print(cfg_path)
    print(f"约 {total_params/1e6:.2f} M")  # 转换为百万级别
    print('#'*50)

# for cfg_path in cfg_paths:
#     para_count(cfg_path)
#     break
# import pdb; pdb.set_trace()

cfg = Config.fromfile(basepath+cfg_paths[0])
# ===================== 构建数据集 ===================== #
dataloader_cfg = cfg.test_dataloader.copy()
dataset_cfg = dataloader_cfg.pop('dataset')

# 处理 pipeline 中的 mmdet3d transform，添加 _scope_
mmdet3d_transforms = {
    'LoadAnnotations3D',
    'MultiViewPipeline',
    'LoadImageFromFile',
    'LoadDepthFromFile',
    'ConvertRGBDToPoints',
    'PointSample',
    'Resize',
    'AggregateMultiViewPoints',
    'PointsRangeFilter',
    'ConstructMultiViewMasks',
    'Pack3DDetInputs'
}

original_pipeline = dataset_cfg['pipeline']
modified_pipeline = []
for t_cfg in original_pipeline:
    if t_cfg['type'] in mmdet3d_transforms:
        try:
            new_cfg = t_cfg | {'_scope_': 'embodiedscan'}
        except TypeError:
            new_cfg = t_cfg.copy()
            new_cfg['_scope_'] = 'embodiedscan'
        modified_pipeline.append(new_cfg)
    else:
        modified_pipeline.append(t_cfg)

dataset_cfg['pipeline'] = modified_pipeline

# 构建数据集
dataset = DATASETS.build(dataset_cfg)
print(f"[✅] 成功构建数据集: {type(dataset)}")

# 构建 DataLoader
if 'sampler' in dataloader_cfg:
    dataloader_cfg.pop('sampler')
dataloader_cfg['collate_fn'] = default_collate
dataloader = DataLoader(dataset=dataset, **dataloader_cfg)
print(f"[✅] 成功构建 DataLoader: {type(dataloader)}")
print("-" * 50)


# ===================== 获取一个批次 ===================== #
data_batch = next(iter(dataloader))
data_batch['inputs']['imgs'] = data_batch['inputs']['img']
data_batch['inputs']['imgs'] = data_batch['inputs']['imgs'].float() / 255.


# ✅ 将所有输入移到 GPU（包括 list[Tensor]）
def to_cuda(batch):
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.cuda(non_blocking=True)
        elif isinstance(v, list):
            new_list = []
            for x in v:
                if isinstance(x, torch.Tensor):
                    new_list.append(x.cuda(non_blocking=True))
                else:
                    new_list.append(x)
            batch[k] = new_list
        elif isinstance(v, dict):
            batch[k] = to_cuda(v)
    return batch

data_batch = to_cuda(data_batch)

print("[✅] 输入已移动到 GPU")
for k, v in data_batch['inputs'].items():
    if torch.is_tensor(v):
        print(f"{k}: {v.shape} -> {v.device}")
    elif isinstance(v, list) and len(v) > 0:
        print(f"{k}: list[{len(v)}] -> {v[0].device}")

# ===================== 构建模型 ===================== #

import torch.nn as nn
class PredictWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, data_batch):
        return self.model.predict(data_batch['inputs'], data_batch['data_samples'])
class ExtractFeatWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, data_batch):
        return self.model.extract_feat(data_batch['inputs'],data_batch['data_samples'])

def flops_count(cfg_path):
    cfg = Config.fromfile(basepath + cfg_path)
    model_cfg = cfg.model
    # ⚠️ 添加 _scope_ 指定自定义 registry
    model_cfg['_scope_'] = 'embodiedscan'
    model = MODELS.build(model_cfg).cuda().eval()

    print(f"[✅] 成功构建模型: {type(model)}")
    wrapper = PredictWrapper(model)
    flops, params = profile(wrapper, inputs=(data_batch,))
    print(cfg_path)
    print(f"FLOPs: {flops / 1e9:.2f} G, Params: {params / 1e6:.2f} M")
    print('#'*50)

for cfg_path in cfg_paths:
    flops_count(cfg_path)


#
#
# class LossWrapper(nn.Module):
#     """Wrapper for profiling full model loss forward (including backbone, neck, head)."""
#
#     def __init__(self, model):
#         super().__init__()
#         self.model = model
#
#     def forward(self, data_batch):
#         # 模型的 loss() 本身会调用 extract_feat -> neck_3d -> bbox_head.loss
#         losses = self.model.loss(data_batch['inputs'], data_batch['data_samples'])
#
#         # 返回一个总和的标量，防止 profile() 报错（不能返回 dict）
#         # 注意：这里只是为了统计 FLOPs，不影响正常计算
#         if isinstance(losses, dict):
#             total_loss = sum(v for v in losses.values() if torch.is_tensor(v))
#         else:
#             total_loss = torch.tensor(0.0, device=next(self.model.parameters()).device)
#         return total_loss
#







