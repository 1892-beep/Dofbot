"""YOLOv5 고정 416 전처리, 추론, 저장 영상 및 카메라 표시. 7종(CLASSES) 또는 11종(CLASSES11) 모델을 설정 파일의 클래스표로 구분한다."""
import argparse
import ctypes as ct
import ctypes.util
from contextlib import contextmanager
import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
from contract import CLASSES, MODEL_CLASS_SETS, ROOT, require, filehash, read, dump
SIZE=416
CAM_APP=Path.home()/'dofbot_workspaces/codex_week12_20261116_aooc4w11/app'
COORD=Path.home()/'dofbot_coordination'

def preprocess(frame):
    import cv2, numpy as np
    h,w=frame.shape[:2]; scale=min(SIZE/w,SIZE/h)
    nw,nh=round(w*scale),round(h*scale)
    x,y=(SIZE-nw)//2,(SIZE-nh)//2
    image=np.full((SIZE,SIZE,3),114,np.uint8)
    image[y:y+nh,x:x+nw]=cv2.resize(frame,(nw,nh),interpolation=cv2.INTER_LINEAR)
    blob=np.ascontiguousarray(image[:,:,::-1].transpose(2,0,1)[None],dtype=np.float32)/255.0
    return blob,(x,y,scale,w,h)

def iou(a,b):
    area=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return area/max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area)

def decode(raw, transform, confidence=.25, overlap=.45, classes=CLASSES):
    import numpy as np
    arr=np.asarray(raw);width=5+len(classes)
    require(arr.ndim==3 and arr.shape[0]==1 and arr.shape[2]==width,'YOLO 출력은 [1,N,{}]여야 합니다.'.format(width))
    x,y,s,w,h=transform
    rows=arr[0]; rows=rows[np.isfinite(rows).all(axis=1)&(rows[:,4]>=confidence)]
    if not len(rows): return []
    ids=rows[:,5:].argmax(axis=1);scores=rows[:,4]*rows[np.arange(len(rows)),5+ids]
    found=[]
    for i in np.argsort(-scores,kind='mergesort'):
        if scores[i]<confidence:break
        cx,cy,bw,bh=rows[i,:4]
        box=[max(0.,min(w,(cx-bw/2-x)/s)),max(0.,min(h,(cy-bh/2-y)/s)),
             max(0.,min(w,(cx+bw/2-x)/s)),max(0.,min(h,(cy+bh/2-y)/s))]
        label=classes[int(ids[i])]
        if box[0]>=box[2] or box[1]>=box[3] or any(q['class']==label and iou(box,q['box'])>overlap for q in found):continue
        found.append({'class':label,'box':[round(float(v),3) for v in box],'score':round(float(scores[i]),6),'subtype':None})
        if len(found)>=300:break
    return found

class TensorRT:
    def __init__(self,path,width=5+len(CLASSES)):
        import numpy as np, tensorrt as trt
        self.log=trt.Logger(trt.Logger.WARNING);self.runtime=trt.Runtime(self.log)
        self.engine=self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        require(self.engine is not None and self.engine.num_bindings==2,'TensorRT 입출력 바인딩 오류')
        self.ctx=self.engine.create_execution_context()
        self.cuda=ct.CDLL(ctypes.util.find_library('cudart') or 'libcudart.so.10.2')
        self.cuda.cudaMalloc.argtypes=[ct.POINTER(ct.c_void_p),ct.c_size_t]
        self.cuda.cudaMemcpy.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_int]
        self.cuda.cudaFree.argtypes=[ct.c_void_p]
        self.ptr=[];self.arr=[]
        try:
            for i in range(2):
                shape=tuple(self.engine.get_binding_shape(i));require(min(shape)>0,'고정 배치 모델 필요')
                a=np.empty(shape,dtype=trt.nptype(self.engine.get_binding_dtype(i)))
                p=ct.c_void_p();self.check(self.cuda.cudaMalloc(ct.byref(p),a.nbytes))
                self.ptr.append(p.value);self.arr.append(a)
            self.inp=0 if self.engine.binding_is_input(0) else 1;self.out=1-self.inp
            require(self.arr[self.inp].shape==(1,3,416,416) and self.arr[self.out].shape==(1,10647,width),'YOLOv5n 416 출력 규격 불일치 (클래스 수 {})'.format(width-5))
        except BaseException:self.close();raise
    def check(self,rc):
        if rc:raise RuntimeError('CUDA runtime 오류 {}'.format(rc))
    def __call__(self,blob):
        import numpy as np
        a,b=self.arr[self.inp],self.arr[self.out];np.copyto(a,blob,casting='same_kind')
        self.check(self.cuda.cudaMemcpy(self.ptr[self.inp],a.ctypes.data,a.nbytes,1))
        require(self.ctx.execute_v2(self.ptr),'TensorRT 추론 실패')
        self.check(self.cuda.cudaMemcpy(b.ctypes.data,self.ptr[self.out],b.nbytes,2))
        return b
    def close(self):
        for p in self.ptr:self.cuda.cudaFree(p)
        self.ptr=[]

class Detector:
    def __init__(self,path,meta):
        self.info=read(meta);self.path=Path(path);self.classes=tuple(self.info['classes'])
        require(self.classes in MODEL_CLASS_SETS and self.info['size']==416 and self.info['sha256']==filehash(path),'모델 해시·클래스표 오류 (7종 또는 11종 클래스표, 416)')
        if self.path.suffix=='.engine':self.model=TensorRT(path,5+len(self.classes));self.backend='TensorRT'
        else:
            require(self.path.suffix=='.onnx','ONNX/engine 필요')
            try:
                import onnxruntime as ort
                sess=ort.InferenceSession(str(path),providers=['CPUExecutionProvider'])
                self.model=lambda b:sess.run(None,{sess.get_inputs()[0].name:b})[0]
            except ImportError:
                import cv2
                net=cv2.dnn.readNetFromONNX(str(path))
                def forward(blob):
                    net.setInput(blob);return net.forward()
                self.model=forward
            self.backend='ONNX'
    def infer(self,frame):
        t=time.monotonic();blob,transform=preprocess(frame);u=time.monotonic()
        out=self.model(blob);v=time.monotonic();objects=decode(out,transform,classes=self.classes);w=time.monotonic()
        for i,o in enumerate(objects):o['id']='o{}'.format(i+1)
        return {'scene_id':uuid.uuid4().hex,'size':[frame.shape[1],frame.shape[0]],'objects':objects,
                'model_sha256':self.info.get('onnx_sha256',self.info['sha256']),'mode':self.info['mode'],
                'timing_ms':dict(pre=(u-t)*1000,inference=(v-u)*1000,post=(w-v)*1000)}
    def close(self):
        if hasattr(self.model,'close'):self.model.close()

def build(path,meta,dest):
    import tensorrt as trt
    info=read(meta);classes=tuple(info['classes']);require(info['sha256']==filehash(path) and classes in MODEL_CLASS_SETS,'ONNX 설정 불일치 (해시 또는 클래스표)')
    logger=trt.Logger(trt.Logger.WARNING);builder=trt.Builder(logger)
    network=builder.create_network(1<<int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser=trt.OnnxParser(network,logger)
    require(parser.parse(Path(path).read_bytes()),'ONNX parse: '+str([str(parser.get_error(i)) for i in range(parser.num_errors)]))
    require(network.num_inputs==network.num_outputs==1 and tuple(network.get_input(0).shape)==(1,3,416,416)
            and tuple(network.get_output(0).shape)==(1,10647,5+len(classes)),'YOLO 입출력 오류 (출력은 1x10647x{} 이어야 함)'.format(5+len(classes)))
    config=builder.create_builder_config();config.max_workspace_size=384*1024**2
    if builder.platform_has_fast_fp16: config.set_flag(trt.BuilderFlag.FP16)
    engine=builder.build_serialized_network(network,config)
    require(engine is not None,'TensorRT 엔진 생성 실패');dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.partial');tmp.write_bytes(bytes(engine));tmp.replace(dest)
    dump(str(dest)+'.json',dict(info,onnx_sha256=info['sha256'],sha256=filehash(dest),fp16=builder.platform_has_fast_fp16,tensorrt=trt.__version__))

@contextmanager
def frames(source=None,camera=False,owned_lock=None):
    import cv2
    from contextlib import ExitStack
    with ExitStack() as stack:
        if camera:
            device='/dev/video0'
            permission=CAM_APP.parent/'config/device_clearance.json'
            require(os.access(device,os.R_OK|os.W_OK) and permission.is_file() and read(permission).get('allow_camera_open') is True,
                    '현재 카메라 장치 권한과 팀의 촬영 허가 필요')
            sys.path.insert(0,str(CAM_APP));from coordination import FileLock
            if owned_lock is None:
                stack.enter_context(FileLock(COORD/'hardware.lock'))
            else:
                require(owned_lock.held and owned_lock.path==COORD/'hardware.lock','단독 장치 잠금이 필요합니다.')
            probe=subprocess.run(['fuser',device],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            require(probe.returncode==1 and not probe.stdout.strip() and not probe.stderr.strip(),'카메라 점유 또는 확인 실패')
            cap=cv2.VideoCapture(0);cap.set(3,640);cap.set(4,480)
        else:
            require(source and Path(source).is_file(),'저장 파일이 필요합니다.')
            if Path(source).suffix.lower() in ('.jpg','.jpeg','.png'):
                image=cv2.imread(str(source));require(image is not None,'사진 디코딩 실패');yield iter([image]);return
            cap=cv2.VideoCapture(str(source))
        stack.callback(cap.release);require(cap.isOpened(),'영상 열기 실패')
        def stream():
            while True:
                ok,frame=cap.read()
                if not ok:break
                if camera:require(frame.shape[:2]==(480,640),'고정 해상도 불일치')
                yield frame
        yield stream()

def compare(left,right):
    a,b=read(left),read(right)
    require(a['frame_sha256']==b['frame_sha256'] and a['model_sha256']==b['model_sha256'],'같은 사진·ONNX 필요')
    rest=list(b['objects']);matches=[]
    for o in a['objects']:
        candidates=[q for q in rest if q['class']==o['class']]
        require(candidates,'클래스 불일치');q=max(candidates,key=lambda v:iou(o['box'],v['box']))
        score=iou(o['box'],q['box']);require(score>=.90 and abs(q['score']-o['score'])<=.05,'박스/신뢰도 허용오차 초과')
        rest.remove(q);matches.append(score)
    require(not rest,'추가 검출');return {'count':len(matches),'min_iou':min(matches) if matches else None}

def main():
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest='cmd')
    t=sp.add_parser('build');t.add_argument('onnx');t.add_argument('meta');t.add_argument('engine')
    t=sp.add_parser('compare');t.add_argument('pc');t.add_argument('jetson')
    t=sp.add_parser('detect');t.add_argument('model');t.add_argument('meta');g=t.add_mutually_exclusive_group(required=True)
    g.add_argument('--file');g.add_argument('--camera',action='store_true');t.add_argument('--display',action='store_true')
    t.add_argument('--limit',type=int,default=300);t.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.cmd=='build':return build(a.onnx,a.meta,a.engine)
    if a.cmd=='compare':print(json.dumps(compare(a.pc,a.jetson)));return
    import cv2
    require(a.cmd=='detect' and a.limit>0,'detect 옵션 오류');model=Detector(a.model,a.meta);timings=[];first=None;last=None;n=0
    try:
        with frames(a.file,a.camera) as stream:
            first=time.monotonic();previous_frame=first
            for frame in stream:
                now=time.monotonic()
                scene=model.infer(frame);n+=1;timings.append(scene['timing_ms'])
                if a.file:
                    scene['frame_sha256']=(filehash(a.file) if Path(a.file).suffix.lower() in ('.jpg','.jpeg','.png')
                                           else hashlib.sha256(frame.tobytes()).hexdigest())
                timings[-1]['capture_decode']=(now-previous_frame)*1000
                fps=n/max(time.monotonic()-first,1e-6)
                show_start=time.monotonic()
                if a.display:
                    for o in scene['objects']:
                        x,y,u,v=map(int,o['box']);cv2.rectangle(frame,(x,y),(u,v),(30,230,90),2)
                        cv2.putText(frame,'{} {:.2f}'.format(o['class'],o['score']),(x,max(16,y)),0,.45,(30,230,90),1)
                    cv2.putText(frame,'Detection {:.1f} FPS'.format(fps),(8,22),0,.6,(255,255,255),2)
                    cv2.imshow('DOFBOT YOLOv5n',frame)
                last=scene
                stop=a.display and cv2.waitKey(1)&255 in (27,ord('q'))
                previous_frame=time.monotonic();timings[-1]['display']=(previous_frame-show_start)*1000
                if stop or n>=a.limit:break
        require(last is not None,'디코딩된 프레임 없음')
        if a.file:last['input_sha256']=filehash(a.file)
        elapsed=time.monotonic()-first;means={k:sum(t[k] for t in timings)/n for k in timings[0]}
        last.update(frames=n,elapsed_s=elapsed,backend=model.backend,mean_ms=means,slowest_model_stage=max(means,key=means.get),source='camera' if a.camera else 'file',
                    detector_fps=n/elapsed,submission_fps=n/elapsed if a.camera and n>=30 and model.backend=='TensorRT' and model.info['mode']=='reviewed' else None)
        dump(a.out,last)
    finally:
        model.close()
        if a.display:cv2.destroyAllWindows()
if __name__=='__main__':main()
