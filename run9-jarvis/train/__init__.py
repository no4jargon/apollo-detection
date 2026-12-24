"""Run 9 training and evaluation package (Apollo Detection Project).

Modules:
- config.py      shared Run 9 configuration and paths
- hrnet_base.py  exact upstream AOT checkpoint graph (HRNet-W32/W48 via timm)
- w32_model.py   W32 full-frame proposal heatmap model (bird + non-bird)
- w48_model.py   W48 512x512 paired-crop detector with bird/non-bird head
- camflow_align.py  frozen CamFlow camera-motion alignment module
- targets.py     heatmap / detection targets and losses
- datasets.py    pair and crop samplers (epoch of config length, deterministic)
- trainers.py    resumable DDP trainer (SGD + cosine, FP16 AMP)
- eval.py        evaluation entry point (proposals, AP50, coverage, confusion)
- smoke.py       CPU self-test suite (checkpoints, losses, resume, targets, CamFlow)
"""
