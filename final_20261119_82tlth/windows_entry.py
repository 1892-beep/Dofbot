import runpy
import sys
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
commands=('project','dataset','review','review_smoke','language','vision','calibration','motion','tests','training','evaluation','transport')
if len(sys.argv)<2 or sys.argv[1] not in commands:
    raise SystemExit('가능한 명령  '+', '.join(commands))
cmd=sys.argv.pop(1)
sys.argv[0]=str(root/(cmd+'.py'))
runpy.run_path(sys.argv[0],run_name='__main__')
