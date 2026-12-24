"""Fixed benchmark contracts. All five consume the same two native images."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / 'airtrack-trt'
ASSETS = ROOT / 'assets'
ALIGN = 'camflow-backward-576x320'
W32 = 'w32-pair-1920x1216'
W48 = 'w48-three-pairs-512'
HALF = 'w32-pair-960x608'
DIRECT = 'w32-boxes-1920x1216'
GERNET = 'gernet-pair-1920x1216'
DLA = 'dla-three-pairs-512'
CASES = {
    'w32-alone': ('W32 full-frame boxes', DIRECT, None),
    'w32-w48': ('Full-frame W32 → W48 crops', W32, W48),
    'gernet-w48': ('Full-frame GeRNet-M / EfficientDet-D2 → W48 crops', GERNET, W48),
    'w32-dla': ('Full-frame W32 → DLA-60 crops', W32, DLA),
    'w32-half-w48': ('Half-resolution W32 → native W48 crops', HALF, W48),
}
SHAPES = {
    ALIGN:'1x2x320x576 -> 1x40x64x2',
    DIRECT:'1x2x1216x1920 -> 1x{1,2,2}x152x240',
    W32:'1x2x1216x1920 -> 1x1x152x240',
    HALF:'1x2x608x960 -> 1x1x76x120',
    GERNET:'1x2x1216x1920 -> 1x1x152x240 (internally padded to 1280 rows)',
    W48:'3x2x512x512 -> 3x{1,2,2}x64x64',
    DLA:'3x2x512x512 -> 3x{1,2,2}x64x64',
}
def specification(name):
    title, primary, crops = CASES[name]
    stages = []
    for graph in filter(None, (ALIGN, primary, crops)):
        # Repeat the engineer's O1 CamFlow/W32 and filtered O0 crop profile.
        # Apply the conservative O0 profile to previously untested backbone families.
        restricted = graph in {W48, DLA, GERNET}
        stages.append(dict(stem=graph,shape=SHAPES[graph],
                      config='FP16 O0 restricted' if restricted else 'FP16 O1 default tactics',
                      optimization_level=0 if restricted else 1, restricted_tactics=restricted))
    return dict(id=name,title=title,models=stages,full_frame_wh=[1920,1216],
                proposal_input_wh=([960,608] if primary==HALF else [1920,1216]),
                native_crop_wh=[512,512] if crops else None, crop_count=3 if crops else 0,
                confidence=0.35,nms_iou=0.5)
def graph_path(stem):
    return (BASE/'models' if stem in (W32,W48) else ASSETS)/(stem+'.onnx')
