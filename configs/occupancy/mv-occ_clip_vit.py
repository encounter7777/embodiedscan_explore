_base_ = ['./mv-occ_8xb1_embodiedscan-occ-80class.py']

model = dict(
    backbone=dict(_delete_=True,
                  type='CLIPViTBackbone',
                  clip_model_name='ViT-B-16',
                  pretrained=None,
                  weightpath='./weights/clip_vit_b16_openai.pt',
                  freeze=True),
    neck=dict(type='mmdet.FPN',
              in_channels=[256, 512, 1024, 2048],
              out_channels=256,
              num_outs=4))
