"""장치 없는 변환 검사. 작은 ONNX 수치 그래프이며 YOLO 정확도/FPS를 측정하지 않는다."""
import argparse
import struct
from pathlib import Path
from contract import ROOT, CLASSES, dump, require, filehash

def vi(n):
    out=bytearray()
    while n>127:out.append((n&127)|128);n>>=7
    out.append(n);return bytes(out)

def num(field,n):return vi(field<<3)+vi(n)
def blob(field,b):
    if isinstance(b,str):b=b.encode()
    return vi((field<<3)|2)+vi(len(b))+b
def tensor(name,shape,kind,values,fmt):
    return b''.join(num(1,i) for i in shape)+num(2,kind)+blob(8,name)+blob(9,struct.pack('<'+str(len(values))+fmt,*values))
def value(name,shape):
    dims=b''.join(blob(1,num(1,v)) for v in shape)
    return blob(1,name)+blob(2,blob(1,num(1,1)+blob(2,dims)))
def node(op,inputs,out):
    return b''.join(blob(1,i) for i in inputs)+blob(2,out)+blob(3,out+'_node')+blob(4,op)

def graph():
    ns=[node('GlobalAveragePool',['images'],'avg'),node('Flatten',['avg'],'mean'),node('MatMul',['mean','weights'],'rgb12'),
        node('Reshape',['rgb12','shape'],'one'),node('Tile',['one','repeat'],'output0')]
    ts=[tensor('weights',[3,12],1,[1.0 if i==j%3 else 0.0 for i in range(3) for j in range(12)],'f'),
        tensor('shape',[3],7,[1,1,12],'q'),tensor('repeat',[3],7,[1,10647,1],'q')]
    g=b''.join(blob(1,n) for n in ns)+blob(2,'numeric_contract_probe')+b''.join(blob(5,t) for t in ts)
    g+=blob(11,value('images',[1,3,416,416]))+blob(12,value('output0',[1,10647,12]))
    return num(1,7)+blob(2,'DOFBOT numeric test')+blob(7,g)+blob(8,num(2,12))

def main():
    import cv2,numpy as np
    from vision import build,TensorRT,preprocess
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);onnx=p/'numeric.onnx';onnx.write_bytes(graph());meta=p/'meta.json'
        dump(meta,{'sha256':filehash(onnx),'classes':CLASSES,'size':416,'mode':'numeric_fixture'})
        eng=p/'probe.engine';build(onnx,meta,eng);runtime=TensorRT(eng)
        try:
            img=cv2.imread(str(ROOT/'fixtures/scene.jpg'));x,_=preprocess(img);pred=runtime(x).copy()
            ref=np.tile(x.mean((2,3),dtype=np.float64),(1,4));error=float(np.max(np.abs(pred-ref)))
            require(pred.shape==(1,10647,12) and error<.005,'TensorRT 수치 검사 실패 {}'.format(error))
            from contract import read
            r={'kind':'numerical_onnx_contract_not_trained_yolo','image_sha256':filehash(ROOT/'fixtures/scene.jpg'),'max_abs_error':error,
               'shape':list(pred.shape),'fp16':read(str(eng)+'.json')['fp16'],'model_map50':None,'detector_fps':None}
            dump(ROOT/'evidence/tensorrt_smoke.json',r);print(r)
        finally:runtime.close()
if __name__=='__main__':main()
