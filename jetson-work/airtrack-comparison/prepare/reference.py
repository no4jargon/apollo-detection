"""Run the complete native-resolution pipeline with FP32 reference inference for both input orders."""
import argparse
import ctypes
import gc
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
from scenarios import ALIGN, ASSETS, BASE, CASES, HALF, graph_path
WIDTH, HEIGHT, CROP = 1920, 1216, 512

def load(stem):
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    opts.inter_op_num_threads=1
    opts.log_severity_level=3
    return ort.InferenceSession(str(graph_path(stem)),opts,providers=['CPUExecutionProvider'])

def infer(session, tensor):
    output=session.run(None,{session.get_inputs()[0].name:np.ascontiguousarray(tensor)})
    if not all(np.isfinite(y).all() for y in output):
        raise ValueError('Nonfinite output')
    return dict(zip([y.name for y in session.get_outputs()],output,strict=True))

def align_images(lib, prev, cur, motion):
    def call(name,*arrays):
        getattr(lib,name)(*[ctypes.c_void_p(a.ctypes.data) for a in arrays])
    patch=np.empty((1,2,320,576),np.float32)
    call('check_prep',prev,cur,patch)
    samples=next(iter(infer(motion,patch).values()))
    affine=np.empty((2,3),np.float32)
    call('check_fit',samples,affine)
    pair=np.empty((1,2,HEIGHT,WIDTH),np.float32)
    call('check_warp',prev,cur,affine,pair)
    return pair,affine

def maxima(heat,valid,threshold):
    masked=np.where(valid,heat,-1.)
    points=valid & (heat>=threshold) & (heat==cv2.dilate(masked,np.ones((3,3),np.uint8)))
    rows,cols=np.nonzero(points)
    result=[]
    for y,x in zip(rows,cols):
        earlier=masked[max(0,y-1):y,max(0,x-1):min(x+2,heat.shape[1])]
        if np.any(earlier==heat[y,x]) or (x and masked[y,x-1]==heat[y,x]):
            continue
        result.append((float(heat[y,x]),int(y),int(x)))
    return sorted(result,key=lambda c:(-c[0],c[1],c[2]))

def windows(heat,affine,stride):
    y,x=np.indices(heat.shape)*stride+stride//2
    sx=affine[0,0]*x+affine[0,1]*y+affine[0,2]
    sy=affine[1,0]*x+affine[1,1]*y+affine[1,2]
    valid=(sx>=0)&(sx<=WIDTH-1)&(sy>=0)&(sy<=HEIGHT-1)
    found=[]
    for score,gy,gx in maxima(heat,valid,np.nextafter(np.float32(0),np.float32(1))):
        px,py=gx*stride+stride//2,gy*stride+stride//2
        left=min(max(px-256,0),WIDTH-CROP)
        top=min(max(py-256,0),HEIGHT-CROP)
        rect=[left,top,left+CROP,top+CROP]
        if any((p['peak_xy'][0]-px)**2+(p['peak_xy'][1]-py)**2<128**2 or rect==p['crop_xyxy'] for p in found):
            continue
        found.append(dict(rank=len(found)+1,peak_xy=[px,py],score=score,crop_xyxy=rect))
        if len(found)==3: break
    return found

def iou(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0]))
    h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    return w*h/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h)

def boxes(maps,proposals,direct):
    candidates=[]
    areas=[[0,0,WIDTH,HEIGHT]] if direct else [p['crop_xyxy'] for p in proposals]
    for k,(left,top,right,bottom) in enumerate(areas):
        heat=maps['probability'][k,0]
        for score,y,x in maxima(heat,np.ones_like(heat,bool),.35):
            cx,cy=(np.array([x+.5,y+.5])+maps['offset'][k,:,y,x])*8
            if not (0<=cx<right-left and 0<=cy<bottom-top): continue
            cx+=left; cy+=top
            hw,hh=np.exp2(np.clip(maps['size'][k,:,y,x],3,9))*.5
            rect=[max(0.,cx-hw),max(0.,cy-hh),min(WIDTH,cx+hw),min(HEIGHT,cy+hh)]
            candidates.append(dict(score=score,bbox_xyxy=list(map(float,rect)),crop_rank=None if direct else k+1))
    result=[]
    for d in sorted(candidates,key=lambda v:-v['score']):
        if all(iou(d['bbox_xyxy'],p['bbox_xyxy'])<.5 for p in result):
            result.append(d)
            if len(result)==128: break
    return result

def evaluate_pair(pair,affine,primary,secondary,half):
    x=pair
    if half:
        x=pair.reshape(1,2,HEIGHT//2,2,WIDTH//2,2).mean(axis=(3,5),dtype=np.float32)
    maps=infer(primary,x)
    props=[]
    if secondary:
        props=windows(maps['probability'][0,0],affine,16 if half else 8)
        batch=np.zeros((3,2,512,512),np.float32)
        for k,p in enumerate(props):
            x0,y0,x1,y1=p['crop_xyxy']
            batch[k]=pair[0,:,y0:y1,x0:x1]
        maps=infer(secondary,batch)
    return {'proposals':props,'detections':boxes(maps,props,secondary is None),
                   'current_to_previous_affine':affine.tolist()}

def run(cases, alignment_lib):
    frames=[cv2.imread(str(BASE/'sample'/f'frame{i}.png'),0) for i in (0,1)]
    motion=load(ALIGN)
    lib=ctypes.CDLL(str(alignment_lib))
    orders={k:align_images(lib,a,b,motion) for k,(a,b) in zip(('forward','reverse'),(frames,frames[::-1]))}
    del motion
    for name in cases:
        _,proposal,crop=CASES[name]
        primary=load(proposal)
        secondary=load(crop) if crop else None
        result={'source':'ONNX Runtime FP32 with CPU translation of native fit, warp, grid selection and decoding',
                'scenario':name,'threshold':.35}
        for order,(pair,affine) in orders.items():
            result[order]=evaluate_pair(pair,affine,primary,secondary,proposal==HALF)
        (ASSETS/(name+'-reference.json')).write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
        print(name,[(key,len(result[key]['detections'])) for key in orders],flush=True)
        del primary,secondary
        gc.collect()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scenarios',nargs='*',default=list(CASES))
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as d:
        lib=Path(d)/'motion.so'
        subprocess.run(['c++','-std=c++17','-O2','-shared','-fPIC',str(Path(__file__).with_name('reference_motion.cpp')),'-o',str(lib)],check=True)
        run(args.scenarios,lib)
