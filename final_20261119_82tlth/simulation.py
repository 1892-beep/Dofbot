"""기존 MuJoCo 장면의 접촉점으로 통합 IK 경로를 검사한다. 실제 장치는 열지 않는다."""
import importlib.util
from pathlib import Path
import subprocess
import sys
from contract import ROOT, KIT, CLOSE, SUBTYPES, DEFAULT_BIN, dump, read, require, family
from motion import load_kit,trajectory
def main():
    import numpy as np
    pp,_=load_kit()
    from make_scene import make_scene,spec_for,BINS,PICK_XY
    rows=[]
    for item in list(CLOSE)+list(SUBTYPES):
        f=SUBTYPES.get(item,item);mode='rim180' if f=='paper_cup' else 'vendor'
        bin_name='center' if item in SUBTYPES else DEFAULT_BIN[f];dx,dy=BINS[bin_name]
        if bin_name=='center' and mode=='rim180':dy+=.016
        _,offset=make_scene(item,mode);x,y,z=offset
        pick=np.array([PICK_XY[0]+x,PICK_XY[1]+y,z+.0002])*1000;drop=np.array([dx+x,dy+y,z+.009])*1000
        spec=spec_for(item,mode);kin=pp.Kinematics();obj={'class':spec['label'],'subtype':spec['subtype']}
        plan=trajectory(pp,kin,obj,pick,drop,mode,42,180 if mode=='rim180' else 265)
        close=next(w for w in plan['waypoints'] if w['stage']=='close')
        require(close['servo_deg'][5]==CLOSE[f],'파지각 불일치')
        errors=[float(np.linalg.norm(kin.forward(w['servo_deg'][:5])[0]*1000-w['target_mm'])) for w in plan['waypoints']]
        require(max(errors)<2,'목표 FK 오차 초과')
        rows.append({'object':item,'bin':bin_name,'count':len(errors),'J5':close['servo_deg'][4],'J6':close['servo_deg'][5],'max_fk_error_mm':max(errors)})
    result={'kind':'current_urdf_fk_ik_on_mujoco_scene_geometry','cases':rows,'new_physics_run':False,'sim2real_policy':None}
    if importlib.util.find_spec('mujoco') is not None:
        out=ROOT/'evidence/current_mujoco.json'
        subprocess.run([sys.executable,'-B',str(KIT/'run_mujoco.py'),'--all','--headless','--report',str(out)],check=True)
        result['new_physics_run']=True
    dump(ROOT/'evidence/simulation.json',result);print(result)
if __name__=='__main__':main()
