_base_ = ['./mv-occ_8xb1_embodiedscan-occ-80class.py']

model = dict(
    backbone=dict(_delete_=True,
                  type='DINOv2Backbone',
                  pretrained_model_name_or_path='./weights/dinov2-large',
                  freeze=True),
    neck=dict(type='mmdet.FPN',
              in_channels=[256, 512, 1024, 2048],
              out_channels=256,
              num_outs=4))
