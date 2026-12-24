"""Fold the two static OneHot shape values rejected by the Jetson TensorRT 10.3 parser."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    graph=onnx.load(args.source)
    nodes=[n for n in graph.graph.node if n.op_type=='OneHot']
    assert [n.name for n in nodes]==['/swin/OneHot','/swin/OneHot_1']
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    opts.inter_op_num_threads=1
    opts.log_severity_level=3
    def session(model):
        return ort.InferenceSession(model.SerializeToString(),opts,providers=['CPUExecutionProvider'])
    input_name=graph.graph.input[0].name
    inputs=np.random.default_rng(235).normal(0,1,(1,2,320,576)).astype('float32')
    names=[n.output[0] for n in nodes]
    for name in names:
        graph.graph.output.append(helper.make_tensor_value_info(name,onnx.TensorProto.INT64,[1,2]))
    original=session(graph).run(None,{input_name:inputs})
    del graph.graph.output[-2:]
    values={}
    for node,actual,expected in zip(nodes,original[-2:],[11520,46080]):
        np.testing.assert_array_equal(actual,[[1,expected]])
        graph.graph.initializer.append(numpy_helper.from_array(actual,node.output[0]))
        graph.graph.node.remove(node)
        values[node.name]=actual.tolist()
    onnx.checker.check_model(graph)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    onnx.save(graph,args.out)
    replay=session(graph).run(None,{input_name:inputs})
    for a,b in zip(original[:-2],replay,strict=True):
        np.testing.assert_array_equal(a,b)
    rec=dict(folded=values,check='Original and folded graphs bit-identical on seeded FP32 ONNX Runtime input',
             sha256=hashlib.sha256(args.out.read_bytes()).hexdigest())
    args.out.with_suffix('.json').write_text(json.dumps(rec,indent=2)+'\n')
    print(rec,flush=True)
if __name__=='__main__':
    main()
