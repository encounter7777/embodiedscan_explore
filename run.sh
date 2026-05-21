python -m torch.distributed.launch --nproc_per_node=4 --master_port=29500 ./tools/train.py ./configs/occupancy/mv-occ_clip_vit.py --work-dir=./work_dirs/occ_clip_vit --launcher="pytorch"

# python -m torch.distributed.launch --nproc_per_node=4 --master_port=29500 ./tools/train.py ./configs/occupancy/mv-occ_blip2.py --work-dir=./work_dirs/occ_blip2 --launcher="pytorch"
# python -m torch.distributed.launch --nproc_per_node=4 --master_port=29500 ./tools/train.py ./configs/occupancy/mv-occ_clip.py --work-dir=./work_dirs/occ_clip --launcher="pytorch"
# python -m torch.distributed.launch --nproc_per_node=4 --master_port=29500 ./tools/train.py ./configs/occupancy/mv-occ_dinov2.py --work-dir=./work_dirs/occ_dinov2 --launcher="pytorch"