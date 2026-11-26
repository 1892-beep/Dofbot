"""현장에 존재하는 servo_ui 원본을 최종 경로에서 재사용한다. 장치 생성은 호출자만 한다."""
import importlib.util
from pathlib import Path
import sys
from calibration import inside
from contract import filehash, require, finite_vector
ARM_IO=Path.home()/'src/servo_ui/arm_io.py'
KNOWN_ARM_IO='64a0b63fe3914b0cda7af3020a7b43ef366fe486048b5ac27802d449e3467397'
KNOWN_WORKER='25e8f0f6d226fefa95aa5d3156c0c92f96a57296766d4347b76db8ae31c2ada8'
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,str(path));module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module

def bus_class():
    require(ARM_IO.is_file() and filehash(ARM_IO)==KNOWN_ARM_IO,'현장 ServoBus 소스가 변경되었습니다. 해시와 쓰기 규칙을 대조하세요.')
    return load_module('dofbot_existing_servo_bus',ARM_IO).ServoBus

class ServoGuard:
    def __init__(self,original,site):
        self.site=site;self.io=load_module('dofbot_guard_io_original',original)
        worker=original.with_name('servo_worker.py')
        require(filehash(worker)==KNOWN_WORKER,'ServoWorker 소스가 변경되었습니다.')
        # 상수를 읽을 때 스레드·장치 생성은 하지 않는다.
        spec=importlib.util.spec_from_file_location('dofbot_existing_worker',str(worker));module=importlib.util.module_from_spec(spec)
        prior=sys.modules.get('arm_io');sys.modules['arm_io']=self.io
        try:spec.loader.exec_module(module)
        finally:
            if prior is None:sys.modules.pop('arm_io',None)
            else:sys.modules['arm_io']=prior
        self.max_speed=min(site['max_deg_s'],module.MAX_SPEED)
        self.evaluator=None
        approved=site.get('school_evaluation') or {}
        if approved.get('path'):
            path=Path(approved['path']).expanduser()
            require(filehash(path)==approved.get('sha256'),'학교 평가 확인 모듈 해시 불일치')
            self.evaluator=load_module('dofbot_evaluation_original',path)
    def check_path(self,points,speed):
        if not points or not 0<=speed<=self.max_speed:return False
        for p in points:
            q,x=p['servo_deg'],p['xyz_mm']
            if not finite_vector(q,6) or not finite_vector(x,3):return False
            if not all(self.io.LIMITS[j][0]<=q[j-1]<=self.io.LIMITS[j][1] for j in range(1,7)):return False
            if not inside(x[:2],self.site['work_xy']) or not self.site['z_limits_mm'][0]<=x[2]<=self.site['z_limits_mm'][1]:return False
        return True
    def allow_write(self,joint,target,ms,current):
        lo,hi=self.io.LIMITS[joint]
        return lo<=target<=hi and 0<ms<=30000 and abs(target-current[joint-1])*1000/ms<=self.max_speed
    def allow_evaluation(self,calibration_id):
        return self.evaluator is not None and self.evaluator.allow_evaluation(calibration_id) is True
    def verify_lift(self,object_id,plan):
        return self.evaluator is not None and self.evaluator.verify_lift(object_id,plan) is True
    def safe_empty_grip_recovery(self,plan):
        fn=getattr(self.evaluator,'safe_empty_grip_recovery',None)
        return callable(fn) and fn(plan) is True

def load_school_wrapper(original,site):
    original=Path(original).resolve()
    require(original==ARM_IO.resolve() and filehash(original)==KNOWN_ARM_IO,'확인한 DOFBOT ServoBus 원본 필요')
    return ServoGuard(original,site)
