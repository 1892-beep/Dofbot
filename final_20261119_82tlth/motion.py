"""학교 래퍼와 현장 측정값을 통과한 명령만 기존 단계 제어기로 전달한다."""
import argparse
from contextlib import contextmanager, ExitStack
import importlib.util
import math
from pathlib import Path
import sys
import time
from contract import ROOT, DEMO, KIT, CLOSE, dump, read, require, family, finite_vector, filehash
from calibration import inside, polygon, location, drop_site, wrist_for
LIMIT=(180,180,180,180,270,180)
DEFAULT_POSE=[93,50,45,2,90,4]
def load_kit():
    sys.path.insert(0,str(KIT))
    import pick_plan, jetson_pick
    return pick_plan,jetson_pick

def teaching(angles):
    require(len(angles)==6 and all(type(x) is int and 0<=x<=m for x,m in zip(angles,LIMIT)),'실제 6개 서보 각도 필요')
    require(angles[5]<139,'기록할 때 두 턱을 원목 양옆에 열어 두세요.')
    return {'source':'operator_servo','angles':list(angles),'close_deg':139,'requested_lift_mm':10}

def preview_taught(teach):
    require(teach['angles']==DEFAULT_POSE,'새 티칭점은 실측 TCP로 계획을 다시 계산하세요.')
    path=ROOT/'fixtures/wood_route.json';rows=read(path)['plan']['joint_samples_outward']
    best=min(rows[1:],key=lambda r:abs(r['delta_xyz_mm'][2]-10))
    return {'mode':'cad_preview','pick_equals_drop':True,'start':teach['angles'],'close_deg':139,
            'top_index':best['index'],'model_lift_mm':best['delta_xyz_mm'][2],'physical_success':None}

def measured_path(teach,site):
    import numpy as np
    from inverse_kinematics import Kinematics
    kin=Kinematics(tcp_offset=np.asarray(site['tcp_link5_mm'])/1000)
    q=tuple(teach['angles'][:5]);origin=kin.forward(q)[0]*1000;goals={q:(0,[q])};seen={q}
    # 작은 정수 서보 경유점만 탐색한다. 어느 중간점도 수평 3 mm를 넘을 수 없다.
    for depth in range(1,55):
        choices={}
        for _,path in goals.values():
            cur=path[-1]
            for j in (1,2,3):
                for step in (-1,1):
                    n=list(cur);n[j]+=step;n=tuple(n)
                    if n in seen or not 0<=n[j]<=180:continue
                    xyz=kin.forward(n)[0]*1000;delta=xyz-origin
                    lateral=math.hypot(*delta[:2]);z=delta[2]
                    if lateral>3 or not -.5<=z<=11 or not inside(xyz[:2],site['work_xy']) or not site['z_limits_mm'][0]<=xyz[2]<=site['z_limits_mm'][1]:continue
                    cost=abs(z-10)+1.4*lateral+.03*depth
                    if abs(z-10)<=.8 and lateral<=1.5:return path+[n],float(z)
                    if n not in choices or cost<choices[n][0]:choices[n]=(cost,path+[n])
        if not choices:break
        goals=dict(sorted(choices.items(),key=lambda p:p[1][0])[:26]);seen.update(goals)
    raise ValueError('실측 TCP에서 1cm 경로를 찾지 못했습니다.')

def plan_object(site,obj,bin_name):
    import numpy as np
    pp,_=load_kit();f=family(obj['class'],obj.get('subtype'))
    mode='rim180' if f=='paper_cup' else 'vendor'
    pick=location(site,obj);kin=pp.Kinematics(tcp_offset=np.asarray(site['tcp_link5_mm'])/1000)
    base=pp.resolve_object(obj['class'],obj.get('subtype'),mode)['wrist_deg']
    return trajectory(pp,kin,obj,pick,drop_site(site,bin_name,obj['class'],obj.get('subtype')),
                      mode,site['clearance_mm'],wrist_for(site,obj,pick,base))

def trajectory(pp,kin,obj,pick,drop,mode,clearance,roll):
    import numpy as np
    f=family(obj['class'],obj.get('subtype'))
    p=pp.build_plan(obj['class'],pick,drop,obj.get('subtype'),mode,clearance,kin)
    base=p['object']['wrist_deg']
    p['object']['wrist_deg']=roll;seed=None
    old=p['object']['close_deg'];p['object']['close_deg']=CLOSE[f]
    for wp in p['waypoints']:
        if wp['servo_deg'][5]==old:wp['servo_deg'][5]=CLOSE[f]
        if roll!=base and wp['stage']!='approach':
            pose=pp.approach_pose(kin,np.asarray(wp['target_mm']),roll,seed)
            wp.update(servo_deg=list(pose['servo_deg'])+[wp['servo_deg'][5]],ik_error_mm=pose['error_mm'],tilt_deg=pose['tilt_deg'])
        seed=wp['servo_deg'][:5]
    return p

def targets(q,goal):
    q=list(q)
    for j in range(6):
        if q[j]!=goal[j]:
            q[j]=goal[j];yield list(q)

def sampled(start,end,site,kin):
    import numpy as np
    require(finite_vector(start,6) and finite_vector(end,6),'6개 관절 필요')
    steps=max(1,int(math.ceil(max(abs(y-x) for x,y in zip(start,end)))))
    out=[]
    for n in range(steps+1):
        q=[x+(y-x)*n/steps for x,y in zip(start,end)]
        require(all(0<=x<=m for x,m in zip(q,LIMIT)),'관절 범위 이탈')
        xyz=(kin.forward(q[:5])[0]*1000).tolist()
        require(inside(xyz[:2],site['work_xy']) and site['z_limits_mm'][0]<=xyz[2]<=site['z_limits_mm'][1],'중간 TCP 경로가 작업 영역 밖')
        out.append({'servo_deg':q,'xyz_mm':xyz})
    return out

def school(site):
    spec=site.get('school_wrapper') or {}
    require(spec.get('school_source_confirmed') is True, '학교 안전 래퍼의 출처 확인 필요')
    found={}
    for name in (('original','adapter') if spec.get('adapter_path') else ('original',)):
        p=Path(spec.get(name+'_path') or '').expanduser()
        require(p.is_file() and spec.get(name+'_sha256')==filehash(p),'학교 안전 래퍼 원본·연결 파일/해시 필요')
        found[name]=p
    mod=importlib.util.spec_from_file_location('dofbot_school_adapter',str(found.get('adapter',found['original'])))
    adapter=importlib.util.module_from_spec(mod);mod.loader.exec_module(adapter)
    guard=adapter.load_school_wrapper(str(found['original']),site) if 'adapter' in found else adapter
    require(all(callable(getattr(guard,n,None)) for n in ('check_path','allow_write')),'학교 래퍼 API 미연결')
    return guard

class CheckedArm:
    def __init__(self,raw,site,guard,kin,deadline,servo_bus=None):
        self.raw=raw;self.site=site;self.guard=guard;self.kin=kin;self.deadline=deadline;self.addr=raw.addr
        self.bus=self;self.servo_bus=servo_bus
    def write_byte_data(self,addr,reg,data):
        require(addr==self.addr and 0x31<=reg<=0x36 and data==0,'피드백 외 버스 쓰기 차단')
        return self.raw.bus.write_byte_data(addr,reg,data)
    def read_word_data(self,addr,reg):
        require(addr==self.addr and 0x31<=reg<=0x36,'피드백 주소 오류')
        return self.raw.bus.read_word_data(addr,reg)
    def angles(self):
        from arm_motion import read_all
        r=read_all(self);require(all(r[i]['status']=='ok' and r[i]['angle'] is not None and 0<=r[i]['angle']<=LIMIT[i-1] for i in range(1,7)),'J6 포함 전체 피드백 필요')
        return [r[i]['angle'] for i in range(1,7)]
    def Arm_serial_servo_write(self,j,value,ms):
        from arm_demo import read_joint
        require(type(j) is int and 1<=j<=6 and type(value) is int and type(ms) is int and ms>0,'서보 명령 형식 오류')
        current=self.angles();end=list(current);end[j-1]=value
        path=sampled(current,end,self.site,self.kin);speed=abs(value-current[j-1])*1000/ms
        require(time.monotonic()+ms/1000<self.deadline and speed<=self.site['max_deg_s'],'시간 또는 속도 제한')
        require(self.guard.check_path(path,speed) is True and self.guard.allow_write(j,value,ms,current) is True,'학교 래퍼 거부')
        if j==6:require(read_joint(self,1)['status']=='ok','J6 전 J1 읽기 실패')
        require(self.servo_bus is not None,'servo_ui.ServoBus 쓰기 래퍼 필요')
        self.servo_bus.write(j,value,ms)
    def Arm_serial_servo_write6(self,*args):
        raise ValueError('전체 동시 쓰기는 통합 경로에서 허용하지 않습니다.')

class Controller:
    def __init__(self,arm,site,guard):
        self.arm=arm;self.site=site;self.guard=guard;self.previous=arm.angles()
    def check(self,goal,start=None):
        q=start or self.previous
        for end in targets(q,goal):
            path=sampled(q,end,self.site,self.arm.kin)
            require(self.guard.check_path(path,self.site['max_deg_s']) is True,'학교 경로 검사 거부');q=end
    def move(self,goal,grip=None):
        from arm_motion import move_pose
        goal=[int(round(x)) for x in goal];self.check(goal)
        for end in targets(self.previous,goal):
            delta=max(abs(a-b) for a,b in zip(self.previous,end));secs=max(1.5,delta/self.site['max_deg_s']+.35)
            result,code=move_pose(self.arm,dict(enumerate(end,1)),seconds=secs,
                                  previous_goal=dict(enumerate(self.previous,1)),grip_feedback=grip)
            require(code==0 and result['passed'],'단계 제어 피드백 실패 '+str(result.get('reason',result.get('refused',''))))
            self.previous=end
        return True

@contextmanager
def equipment(site,practice=False,evaluation=False):
    require(site.get('measured') is True and site.get('tcp_measured') is True and finite_vector(site.get('tcp_link5_mm'),3),'실측 TCP·작업대 설정 필요')
    polygon(site['work_xy']);require(finite_vector(site.get('z_limits_mm'),2) and site['z_limits_mm'][0]<site['z_limits_mm'][1],'작업 높이 필요')
    require(finite_vector([site.get('max_deg_s')],1) and 0<site['max_deg_s']<=30,'승인된 최대 속도 필요')
    require(sys.stdin.isatty(),'로봇 앞 대화형 단말 필요')
    guard=school(site)
    import numpy as np
    from servo_safety import bus_class
    servo_bus=bus_class()
    if evaluation:require(callable(getattr(guard,'allow_evaluation',None)) and guard.allow_evaluation(site['calibration_id']) is True,'학교 사전 확인 방식 미승인')
    load_kit();from inverse_kinematics import Kinematics
    from vision import CAM_APP,COORD
    sys.path.insert(0,str(CAM_APP));from coordination import FileLock
    with FileLock(COORD/'hardware.lock') as lock:
        require(input('팔 주변을 비우고 직접 시작하려면 MOVE > ').strip()=='MOVE','시작 취소')
        sys.path.insert(0,str(DEMO));from arm_motion import Arm_Device
        raw=Arm_Device()
        try:
            kin=Kinematics(tcp_offset=np.asarray(site['tcp_link5_mm'])/1000)
            arm=CheckedArm(raw,site,guard,kin,float('inf') if practice else time.monotonic()+180,servo_bus(raw))
            yield Controller(arm,site,guard),lock
        finally:raw.bus.close()

def practice(teach,site):
    load_kit();path,height=measured_path(teach,site);print('실측 TCP에서 계산한 상승량',height,'mm')
    with equipment(site,practice=True) as (ctl,_):
        angles=ctl.previous
        require(all(abs(a-b)<=1 for a,b in zip(angles[:5],teach['angles'][:5])) and abs(angles[5]-teach['angles'][5])<=3,'기록한 열린 시작 자세 필요')
        q=list(path[0])+[139];goals=[q]+[list(p)+[139] for p in path[1:]]+[list(p)+[139] for p in path[-2::-1]]+[list(path[0])+[teach['angles'][5]]]
        prev=angles
        for g in goals:ctl.check(g,prev);prev=g
        ctl.move(q,(131,139))
        for p in path[1:]:ctl.move(list(p)+[139],(131,139))
        require(input('원목이 함께 들렸으면 YES > ').strip()=='YES','파지 확인 중단')
        for p in path[-2::-1]:ctl.move(list(p)+[139],(131,139))
        require(input('원위치 상판에 닿았으면 YES > ').strip()=='YES','놓기 전 중단')
        ctl.move(goals[-1],(131,139))
        return {'status':'assisted','mode':'taught_practice','model_lift_mm':height,'official_credit':0}

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('teach','practice'));p.add_argument('--angles',nargs=6,type=int)
    p.add_argument('--pose',type=Path,default=ROOT/'state/taught.json');p.add_argument('--site',type=Path);p.add_argument('--execute',action='store_true');a=p.parse_args()
    if a.action=='teach':
        require(a.angles and not a.execute,'조정기의 현재각 6개를 입력하세요.');dump(a.pose,teaching(a.angles));return
    teach=read(a.pose) if a.pose.exists() else teaching(DEFAULT_POSE)
    if a.execute:
        require(a.site and a.site.is_file(),'실측 설정과 학교 안전 래퍼 필요');print(practice(teach,read(a.site)))
    elif a.site:
        load_kit();print('모델상 상승량(mm)',measured_path(teach,read(a.site))[1])
    else:print(preview_taught(teach))
if __name__=='__main__':main()
