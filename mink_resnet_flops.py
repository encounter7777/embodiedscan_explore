# embodiedscan/models/backbones/mink_resnet_flops.py

import MinkowskiEngine as ME
from embodiedscan.models.backbones.mink_resnet import MinkResNet
import torch
import torch.nn as nn

class FLOPsCounter:
    def __init__(self):
        self.total_flops = 0
        self.hooks = []
    
    def _conv_hook(self, module, input, output):
        """计算Minkowski卷积的FLOPs"""
        if isinstance(module, ME.MinkowskiConvolution):
            # 输入和输出
            input_tensor, = input
            output_tensor = output
            
            # 卷积参数
            kernel_volume = module.kernel.size(0)  # 卷积核体积
            in_channels = module.in_channels
            out_channels = module.out_channels
            num_output_features = output_tensor.features.size(0)
            
            # FLOPs计算: 每个输出特征需要 in_channels * kernel_volume 次乘加操作
            # 然后乘以 out_channels，再乘以2（乘加各算一次）
            flops = num_output_features * in_channels * out_channels * kernel_volume * 2
            self.total_flops += flops
            
            # 打印层信息
            print(f"Conv: in={in_channels}, out={out_channels}, "
                  f"kernel_vol={kernel_volume}, out_features={num_output_features}, "
                  f"FLOPs={flops/1e6:.2f}M")
    
    def _linear_hook(self, module, input, output):
        """计算全连接层的FLOPs"""
        if isinstance(module, ME.MinkowskiLinear):
            input_tensor, = input
            # FLOPs = 输入特征数 * 输出特征数 * 2
            flops = input_tensor.features.size(1) * module.out_features * 2
            self.total_flops += flops
            print(f"Linear: in={input_tensor.features.size(1)}, out={module.out_features}, "
                  f"FLOPs={flops/1e6:.2f}M")
    
    def register_hooks(self, model):
        """为模型注册FLOPs计数钩子"""
        for name, module in model.named_modules():
            if isinstance(module, (ME.MinkowskiConvolution, ME.MinkowskiLinear)):
                hook = module.register_forward_hook(
                    self._conv_hook if isinstance(module, ME.MinkowskiConvolution) 
                    else self._linear_hook
                )
                self.hooks.append(hook)
    
    def remove_hooks(self):
        """移除所有钩子"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
    
    def reset(self):
        """重置FLOPs计数"""
        self.total_flops = 0

def measure_mink_resnet_flops():
    """测量MinkResNet的FLOPs"""
    # 创建模型
    model = MinkResNet(depth=34, in_channels=3)
    model.eval()
    
    print("=== MinkResNet-34 FLOPs测量 ===")
    print(f"输入通道: 3")
    
    # 创建模拟输入（使用您提供的数据形状）
    num_points = 62282
    coordinates = torch.cat([
        torch.zeros(num_points, 1, dtype=torch.int32),
        torch.randint(0, 200, (num_points, 3), dtype=torch.int32)
    ], dim=1)
    features = torch.randn(num_points, 3)
    
    print(f"输入点数: {num_points:,}")
    print(f"坐标形状: {coordinates.shape}")
    print(f"特征形状: {features.shape}")
    
    # 创建稀疏张量
    sparse_input = ME.SparseTensor(
        coordinates=coordinates,
        features=features
    )
    
    # 创建FLOPs计数器并注册钩子
    flops_counter = FLOPsCounter()
    flops_counter.register_hooks(model)
    
    # 前向传播
    with torch.no_grad():
        outputs = model(sparse_input)
    
    # 移除钩子
    flops_counter.remove_hooks()
    
    # 输出结果
    print(f"\n=== FLOPs测量结果 ===")
    print(f"总FLOPs: {flops_counter.total_flops:,}")
    print(f"总FLOPs: {flops_counter.total_flops / 1e9:.2f} G")
    print(f"平均每点FLOPs: {flops_counter.total_flops / num_points:,.0f}")
    
    # 输出特征信息
    print(f"\n=== 输出特征 ===")
    for i, out in enumerate(outputs):
        print(f"Stage {i+1}: {out.features.shape} 特征")
    
    return flops_counter.total_flops, outputs

if __name__ == "__main__":
    flops, outputs = measure_mink_resnet_flops()