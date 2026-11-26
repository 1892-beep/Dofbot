"""Jetson 현장 실행기. 초기화·사전 검사·실행을 분리한다."""
import base64
from contextlib import ExitStack
import json
import math
from pathlib import Path
import time
from urllib import request
from contract import CLASSES, ROOT, BINS, require, read, dump, finite_vector, filehash, digest
from calibration import inside, unproject, validate_site
from executor import placement
from motion import equipment, load_kit, plan_object
from vision import Detector, frames

def direction(frame,box):
    import cv2, numpy as np
    x,y,u,v=map(int,box);roi=frame[max(0,y):v,max(0,x):u]
    if roi.size==0:return None
    edges=cv2.Canny(cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY),45,120)
    contours=cv2.findContours(edges,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not contours:return None
    c=max(contours,key=cv2.contourArea)
    if cv2.contourArea(c)<roi.shape[0]*roi.shape[1]*.12:return None
    (_, _),(w,h),angle=cv2.minAreaRect(c)
    if min(w,h)<2 or max(w,h)/min(w,h)<1.12:return None
    return float((angle+(90 if h>w else 0))%180)

def set_zones(site,scene):
    for o in scene['objects']:
        x,y,u,v=o['box'];uv=[(x+u)/2,v];zones=[]
        for b in BINS:
            spec=site['bins'][b];q=unproject(site['projection'],uv,spec['floor_z_mm'])
            if inside(q[:2],spec['corners_xy']):zones.append(b)
        require(len(zones)<=1,'함 경계에서 재관찰 필요')
        if zones:o['zone']=zones[0]
        else:
            q=unproject(site['projection'],uv,site['table_z_mm']);o['zone']='table' if inside(q[:2],site['work_xy']) else 'outside'
    scene['objects']=[o for o in scene['objects'] if o['zone']!='outside']

class Physical:
    def __init__(self,site,model,meta,evaluation=False):
        self.site=validate_site(site)
        require(site.get('calibration_id')==digest({k:v for k,v in site.items() if k not in ('projection','holdout_errors_mm','calibration_id','intrinsics_source')})
                and site.get('holdout_errors_mm') and max(site['holdout_errors_mm'])<=site['max_holdout_mm'],'외부 보정·독립점 검증 필요')
        self.model_path,self.meta=model,meta;self.evaluation=evaluation
        self.mode='physical_evaluation' if evaluation else 'physical_practice'
        self.stack=ExitStack();self.ctl=None
    def start(self):
        if self.ctl:return
        require(read(self.meta)['mode']=='reviewed','검수 데이터로 만든 YOLO 모델 필요')
        self.detector=Detector(self.model_path,self.meta);self.stack.callback(self.detector.close)
        self.ctl,self.lock=self.stack.enter_context(equipment(self.site,evaluation=self.evaluation))
        self.view_ok()
    def view_ok(self):
        require(all(abs(a-b)<=1 for a,b in zip(self.ctl.arm.angles()[:5],self.site['observation_pose'][:5])),'실측 관측 자세로 복귀해야 합니다.')
    def observe(self):
        import cv2
        self.start();self.view_ok()
        with frames(camera=True,owned_lock=self.lock) as it:
            frame=None
            for _,frame in zip(range(4),it):pass
        require(frame is not None,'새 카메라 프레임 없음');self.view_ok()
        scene=self.detector.infer(frame);scene.update(view_id=self.site['calibration_id'],source='camera',captured_unix=time.time())
        for o in scene['objects']:o['axis_deg']=direction(frame,o['box'])
        path=ROOT/'state/observations'/(scene['scene_id']+'.jpg');path.parent.mkdir(parents=True,exist_ok=True)
        require(cv2.imwrite(str(path),frame),'관측 사진 저장 실패');scene['frame_sha256']=filehash(path)
        if self.site.get('windows_vlm'):
            # Windows SSH 역방향 전달의 고정 루프백만 사용한다.
            req=request.Request('http://127.0.0.1:18765/enrich',data=json.dumps({'scene':scene,'jpeg':base64.b64encode(path.read_bytes()).decode()}).encode(),
                                headers={'Content-Type':'application/json'})
            with request.urlopen(req,timeout=35) as resp:extra=json.load(resp)
            require(extra['scene_id']==scene['scene_id'] and extra['frame_sha256']==scene['frame_sha256'],'VLM 장면 불일치')
            original={o['id']:o for o in scene['objects']}
            for o in extra['objects']:
                prev=original[o['id']];require(prev['class']==o['class'] and prev['box']==o['box'],'VLM 검출 변경')
                prev.update({k:o[k] for k in ('subtype','evidence','grip_uv','axis_deg') if o.get(k) is not None})
        set_zones(self.site,scene);dump(path.with_suffix('.json'),scene);dump(ROOT/'state/latest_scene.json',scene);return scene
    def preflight(self,tasks,initial,deadline):
        require(initial.get('source')=='camera' and initial['view_id']==self.site['calibration_id'] and
                0<=time.time()-initial.get('captured_unix',0)<=180,'기한 내에 같은 관측 자세에서 얻은 실기 장면 필요')
        plans=[plan_object(self.site,o,b) for o,b in tasks] # 장치 열기 전 IK
        self.start();self.ctl.arm.deadline=deadline
        if self.evaluation:require(callable(getattr(self.ctl.guard,'verify_lift',None)),'무개입 들기 판별기 필요')
        for p in plans:self.check_plan(p)
    def check_plan(self,p):
        prev=list(self.ctl.previous)
        for goal in [w['servo_deg'] for w in p['waypoints']]+[self.site['observation_pose']]:
            g=[int(round(x)) for x in goal];self.ctl.check(g,prev);prev=g
    def move(self,obj,bin_name,before,deadline):
        self.ctl.arm.deadline=deadline
        p=plan_object(self.site,obj,bin_name);self.check_plan(p);_,kit=load_kit()
        assisted=[False];returned=[False];recovery=[False]
        def send(stage,q):
            self.ctl.move(q);return True
        def lift():
            if self.evaluation:return self.ctl.guard.verify_lift(obj['id'],p) is True
            assisted[0]=True;return input('물체가 함께 들렸으면 YES > ').strip()=='YES'
        def drop():
            self.ctl.move(self.site['observation_pose']);returned[0]=True
            return placement(before,self.observe(),obj,bin_name)=='placed'
        result=kit.run_checked(p,send,lift,drop)
        if result.get('reason')=='lift unverified':
            approve=getattr(self.ctl.guard,'safe_empty_grip_recovery',None)
            if callable(approve) and approve(p) is True:
                # 빈 집게 확인 후 집기점으로 낮춰 열고 위로 빠진다.
                wp={w['stage']:list(w['servo_deg']) for w in p['waypoints']}
                retreat=wp['approach'];self.ctl.move(wp['close']);self.ctl.move(wp['descend'])
                self.ctl.move(retreat);self.ctl.move(self.site['observation_pose']);returned[0]=True;recovery[0]=True
        return dict(result,at_observation_pose=returned[0],retry_safe=recovery[0] or returned[0],human_intervention=assisted[0])
    def close(self):self.stack.close()
