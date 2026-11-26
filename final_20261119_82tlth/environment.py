"""프로세스·드라이버 파일을 읽고 장치 사용자는 바꾸지 않는다."""
from pathlib import Path
from importlib.util import find_spec
import os,platform,subprocess,sys
from contract import ROOT,CLASSES
def inspect():
    def cmd(args):
        try:
            r=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True,timeout=5)
            return {'code':r.returncode,'stdout':r.stdout.strip(),'stderr':r.stderr.strip()}
        except (OSError,subprocess.TimeoutExpired) as e:return {'error':str(e)}
    r={'host':platform.node(),'python':platform.python_version(),'platform':platform.machine(),'camera_opened':False,
       'module_available':{n:bool(find_spec(n)) for n in ('cv2','numpy','torch','tensorrt','mujoco','onnx','onnxruntime')},
       'llm_configured':bool(os.getenv('DOFBOT_LLM_URL') and os.getenv('DOFBOT_LLM_MODEL'))}
    if sys.platform.startswith('linux'):
        for n in ('cv2','tensorrt'):
            if r['module_available'][n]:r[n]=__import__(n).__version__
        dev='/dev/video0';lock=Path.home()/'dofbot_coordination/hardware.lock'
        sessions=[]
        for line in cmd(['loginctl','list-sessions','--no-legend']).get('stdout','').splitlines():
            sid=line.split()[0];detail=cmd(['loginctl','show-session',sid,'-p','Type','-p','Active','-p','Display','-p','Name','-p','Seat'])
            props=dict(v.split('=',1) for v in detail.get('stdout','').splitlines() if '=' in v)
            if props.get('Type') in ('x11','wayland'):sessions.append(dict(props,session=sid))
        r.update(video_rw=os.access(dev,os.R_OK|os.W_OK),video_owners=cmd(['fuser',dev]),desktop_sessions=sessions,
                 x11_sockets=[p.name for p in Path('/tmp/.X11-unix').glob('X*')],
                 packages=cmd(['dpkg-query','-W','nvidia-l4t-core','libnvinfer8','cuda-cudart-10-2']))
        if lock.exists():
            ino=str(lock.stat().st_ino);r['shared_hardware_lock_pids']=[line.split()[4] for line in Path('/proc/locks').read_text().splitlines()
               if len(line.split())>5 and line.split()[5].split(':')[-1]==ino]
    return r
