"""Colab GPU에서 원본 v7.0 학습과 ONNX 내보내기. 패키지 설치는 수행하지 않는다."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import zipfile
from contract import CLASSES, require, filehash, dump, read
from vision import iou
UPSTREAM='https://github.com/ultralytics/yolov5.git'
REV='915bbf294bb74c859f0b41f1c23bc395014ea679'

def ap50(dataset,predictions,split):
    stats=[];failures={}
    def labels(p,pred):
        rows=[]
        for line in p.read_text().splitlines() if p.exists() else ():
            if not line.strip():continue
            v=list(map(float,line.split()));require(len(v)==(6 if pred else 5),'YOLO 라벨 길이 오류')
            c=int(v[0]);x,y,w,h=v[1:5];rows.append((c,[x-w/2,y-h/2,x+w/2,y+h/2],v[-1] if pred else 1))
        return rows
    ids=[p.stem for p in sorted((dataset/'images'/split).glob('*.jpg'))]
    for c,name in enumerate(CLASSES):
        gt={i:[b for k,b,_ in labels(dataset/'labels'/split/(i+'.txt'),False) if k==c] for i in ids}
        pred=sorted([(score,i,b) for i in ids for k,b,score in labels(predictions/(i+'.txt'),True) if k==c],key=lambda x:-x[0])
        total=sum(map(len,gt.values()));matched=set();tp=0;prec=[];rec=[]
        for n,(_,i,box) in enumerate(pred,1):
            candidates=[(iou(box,b),j) for j,b in enumerate(gt[i]) if (i,j) not in matched]
            best,j=max(candidates,default=(0,-1))
            if best>=.5:matched.add((i,j));tp+=1
            prec.append(tp/n);rec.append(tp/total if total else 0)
        # 보조 클래스 보고서는 precision envelope의 연속 면적을 사용한다.
        for n in range(len(prec)-2,-1,-1):prec[n]=max(prec[n],prec[n+1])
        ap=sum((x-(rec[j-1] if j else 0))*prec[j] for j,x in enumerate(rec))
        stats.append({'class':name,'gt':total,'matched':tp,'FP':len(pred)-tp,'FN':total-tp,'AP50_continuous':ap if total else None})
    return stats

def train(archive,epochs,output):
    import torch
    require(torch.cuda.is_available(),'Colab GPU 런타임 필요')
    import onnx
    data=Path('/content/dofbot_data');repo=Path('/content/yolov5-v7');output=Path(output)
    require(not output.exists() and not data.exists(),'새 런타임/출력 경로 필요')
    env=dict(os.environ,YOLOv5_AUTOINSTALL='false',WANDB_MODE='disabled',TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1')
    def run(args,cwd=None):
        subprocess.run(list(map(str,args)),cwd=str(cwd) if cwd else None,env=env,check=True)
    if not repo.exists():run(['git','clone','--depth','1','--branch','v7.0',UPSTREAM,repo])
    head=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD']).decode().strip()
    require(head==REV,'원본 v7.0 커밋 불일치')
    data.mkdir();output.mkdir(parents=True)
    with zipfile.ZipFile(str(archive)) as z:
        for n in z.namelist():require(data in (data/n).resolve().parents,'묶음 경로 오류')
        z.extractall(str(data))
    meta=read(data/'metadata.json');require(tuple(read(data/'classes.json'))==CLASSES,'클래스 순서 오류')
    smoke=meta['mode']=='smoke';require(meta['mode'] in ('smoke','reviewed'),'학습 모드 오류')
    require(smoke or all(r['approved'] for r in meta['records']),'미검수 자료')
    runtime=output/'runs';cfg=data/'data.yaml'
    run([sys.executable,'train.py','--weights','yolov5n.pt','--img','416','--batch','8','--epochs','1' if smoke else str(epochs),'--data',cfg,
         '--project',runtime,'--name','train','--workers','2','--seed','42','--device','0'],repo)
    best=runtime/'train/weights/best.pt';require(best.is_file(),'val 선택 모델 없음')
    shutil.copy2(str(best),str(output/'best.pt'))
    run([sys.executable,'export.py','--weights',output/'best.pt','--include','onnx','--imgsz','416','--batch-size','1','--opset','12','--device','cpu'],repo)
    graph=onnx.load(str(output/'best.onnx'));onnx.checker.check_model(graph)
    require([d.dim_value for d in graph.graph.output[0].type.tensor_type.shape.dim]==[1,10647,12],'고정 7종 출력 오류')
    split='val' if smoke else 'test'
    sys.path.insert(0,str(repo))
    for k in ('YOLOv5_AUTOINSTALL','TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'):os.environ[k]=env[k]
    import val
    metrics,_,speed=val.run(data=str(cfg),weights=str(best),imgsz=416,batch_size=1,task=split,device='0',workers=1,
                           save_txt=True,save_conf=True,project=str(runtime),name=split,verbose=True)
    perclass=ap50(data,runtime/split/'labels',split)
    dump(output/'evaluation.json',{'split':split,'mode':meta['mode'],'official_map50':None if smoke else float(metrics[2]),
         'evaluated_map50':float(metrics[2]),'map50_95':float(metrics[3]),'per_class':perclass,'speed_ms_colab':list(speed),'dataset_sha256':filehash(archive),'commit':head})
    dump(output/'best.onnx.json',{'size':416,'classes':list(CLASSES),'sha256':filehash(output/'best.onnx'),'mode':meta['mode'],'commit':head})
    dump(output/'classes.json',CLASSES)
    with zipfile.ZipFile(str(output/'results.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for n in ('best.pt','best.onnx','best.onnx.json','classes.json','evaluation.json'):z.write(str(output/n),n)
        z.write(str(runtime/'train/results.csv'),'training_results.csv')

def main():
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('--epochs',type=int,default=50);p.add_argument('--out',default='/content/dofbot_yolo_result');a=p.parse_args()
    train(a.dataset,a.epochs,a.out)
if __name__=='__main__':main()
