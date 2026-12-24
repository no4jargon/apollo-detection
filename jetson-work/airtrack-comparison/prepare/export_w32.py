"""Prepare the two fixed W32 exports, checking the real paired sample in Torch and ONNX Runtime."""
import argparse
from pathlib import Path
import json
import sys
import numpy as np
import torch

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path, help='Existing airtrack-heatmap-native validation checkout')
    p.add_argument('output', type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    from export_pair_detectors import export_checked, load_sample
    from paired_heatmap import MaskHeadOnly, load_model
    torch.set_num_threads(2)
    args.output.mkdir(exist_ok=True, parents=True)
    pair, _ = load_sample(args.source / 'paired-1920x1216')
    class Direct(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
        def forward(self, pair):
            maps = self.model(pair)
            return maps['mask'].sigmoid(), maps['offset'], maps['size']

    for filename, make, x, names in [
        ('w32-pair-960x608', MaskHeadOnly, torch.nn.functional.avg_pool2d(pair, 2), ['probability']),
        ('w32-boxes-1920x1216', Direct, pair, ['probability','offset','size']),
    ]:
        print('Exporting and comparing', filename, flush=True)
        target = args.output / (filename + '.onnx')
        info = export_checked(make(load_model()), x, names, target)
        target.with_suffix('.json').write_text(json.dumps(info, indent=2)+'\n')
        print('OK', filename, info['outputs'], flush=True)
