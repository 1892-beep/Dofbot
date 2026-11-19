"""SQLite, 저장 장면, 모의 장치 및 사용 가능한 수치 라이브러리로 검사한다."""
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from contract import ROOT, CLASSES, SUBTYPES, DEFAULT_BIN, CLOSE, dump, read, filehash
import calibration, evaluation, executor, language, motion, project, vision, dataset

class Cases(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.tmp=Path(self.temp.name)
        self.scene=read(ROOT/'fixtures/scene.json');self.plan=project.mock_request(self.scene)
        self.msg={'command_id':'exam1','scene_id':self.scene['scene_id'],'instruction':'복합 지시','language':'mock','plan':self.plan}
        self.db=executor.Ledger(self.tmp/'commands.db');self.addCleanup(self.db.close)
    def run_case(self,runner=None):
        return executor.execute(self.msg,self.scene,runner or project.Replay(self.scene),self.db)
    def test_real_photo_and_empty(self):
        for name in ('scene','second','empty'):
            s=read(ROOT/'fixtures'/(name+'.json'));self.assertEqual(s['frame_sha256'],filehash(ROOT/'fixtures'/s['image']))
            language.validate_scene(s)
        self.assertFalse(read(ROOT/'fixtures/empty.json')['objects'])
    def test_conditional_order_three_objects(self):
        self.assertEqual(language.make('연습',self.scene,self.plan),self.plan)
        r=self.run_case();self.assertEqual((r['status'],r['completed']),('passed',3))
        self.assertEqual([s['destination'] for s in r['steps']],['center','center','left'])
        self.assertTrue(all(s['attempts'][0]['before']!=s['attempts'][0]['after'] for s in r['steps']))
    def test_scarcity(self):
        self.plan['steps'][0]['count']=2
        with self.assertRaisesRegex(ValueError,'요청 2개, 사용 가능 1개, 부족 1개'):language.validate(self.plan,self.scene)
    def test_korean_quantity_even_if_model_silently_reduces(self):
        s=copy.deepcopy(self.scene);s['objects'][0]['class']='battery'
        with self.assertRaisesRegex(ValueError,'부족 1개'):language.make('밧데리 두 개를 오른쪽에 놓아줘',s,{'action':'clarify','message':'확인'})
    def test_reject_coordinates_angle_unknown_id_quantity(self):
        for key,val in [('servo_deg',139),('coordinates',[1,2,3]),('ids',['missing']),('count',True),('bin','door'),('skill','write')]:
            p=copy.deepcopy(self.plan);p['steps'][0][key]=val
            with self.subTest(key=key),self.assertRaises(ValueError):language.validate(p,self.scene)
    def test_repeated_id_and_unknown_defect(self):
        self.plan['steps'].append(self.plan['steps'][0])
        with self.assertRaises(ValueError):language.validate(self.plan,self.scene)
        o=next(v for v in self.scene['objects'] if v['class']=='defect');o['subtype']=None
        with self.assertRaisesRegex(ValueError,'재관찰'):language.validate(project.mock_request(read(ROOT/'fixtures/scene.json')),self.scene)
    def test_empty_and_refusal_no_motion(self):
        self.msg['plan']={'action':'clarify','message':'어느 함인가요?'};runner=project.Replay(self.scene)
        self.assertEqual(self.run_case(runner)['status'],'clarify');self.assertEqual(runner.moves,0)
        self.msg.update(command_id='unsafe',plan={'action':'refuse','message':'작업 영역 밖입니다.'})
        self.assertEqual(self.run_case(runner)['status'],'refuse');self.assertEqual(runner.moves,0)
    def test_retry_once_and_partial_credit(self):
        runner=project.Replay(self.scene,failures=1);r=self.run_case(runner)
        self.assertEqual((runner.moves,r['credit'],r['steps'][0]['credit']),(4,.7,.7))
    def test_second_failure_stops(self):
        runner=project.Replay(self.scene,failures=2);r=self.run_case(runner)
        self.assertEqual((runner.moves,r['status'],r['completed']),(2,'failed',0))
    def test_ambiguous_does_not_move_again(self):
        runner=project.Replay(self.scene,ambiguous=True);r=self.run_case(runner)
        self.assertEqual((runner.moves,r['status']),(1,'failed'))
    def test_persistent_retransmit_conflict_and_crash(self):
        runner=project.Replay(self.scene);a=self.run_case(runner);other=executor.Ledger(self.tmp/'commands.db')
        try:
            self.assertEqual(a,executor.execute(self.msg,self.scene,runner,other));self.assertEqual(runner.moves,3)
            self.msg['instruction']='변경'
            with self.assertRaises(ValueError):executor.execute(self.msg,self.scene,runner,other)
            other.reserve('interrupted','abc');self.assertEqual(self.db.reserve('interrupted','abc')['status'],'in_progress_or_uncertain')
        finally:other.close()
    def test_stale_scene(self):
        self.msg['scene_id']='old';runner=project.Replay(self.scene);self.assertEqual(self.run_case(runner)['status'],'failed');self.assertEqual(runner.moves,0)
    def test_deadline(self):
        runner=project.Replay(self.scene);ticks=iter([0.,181.,181.])
        r=executor.execute(self.msg,self.scene,runner,self.db,clock=lambda:next(ticks))
        self.assertEqual((r['status'],runner.moves),('failed',0));self.assertIn('180',r['reason'])
    def test_human_intervention(self):
        runner=project.Replay(self.scene);move=runner.move
        runner.move=lambda *a:dict(move(*a),human_intervention=True)
        r=self.run_case(runner);self.assertEqual((r['status'],r['credit']),('assisted',0))
        self.assertEqual(len(evaluation.evaluate([({'level':'L4'},r)])['excluded']),1)
    def test_official_six_bins(self):
        s=copy.deepcopy(self.scene);s['objects']=[{'id':'obj'+str(i),'class':c,'zone':'table','box':[0,0,10,10]} for i,c in enumerate(CLOSE)]
        p=project.official_sort(s,list(CLOSE))
        self.assertEqual([x['bin'] for x in p['steps']],[DEFAULT_BIN[c] for c in CLOSE]);self.assertEqual(len(p['steps']),6)
    def test_one_cm_taught_vs_official(self):
        p=motion.preview_taught(motion.teaching([93,50,45,2,90,4]));self.assertAlmostEqual(p['model_lift_mm'],10,delta=1)
        self.assertEqual((p['start'][4],p['close_deg']),(90,139))
    def test_safety_missing_before_device(self):
        with self.assertRaisesRegex(ValueError,'학교 안전 래퍼'):motion.school({})
        with self.assertRaisesRegex(ValueError,'실측'):
            with motion.equipment({}):pass
        candidate = self.tmp / 'example_wrapper.py'
        candidate.write_text(
            'def check_path(*args): return False\n'
            'def allow_write(*args): return False\n', encoding='utf-8')
        spec = {'original_path': str(candidate), 'original_sha256': filehash(candidate)}
        site = {'school_wrapper': spec}
        for confirmation in (None, False, 'true', 1):
            with self.subTest(confirmation=confirmation):
                spec['school_source_confirmed'] = confirmation
                with patch.object(motion.importlib.util, 'spec_from_file_location') as load:
                    with self.assertRaisesRegex(ValueError, '출처'):
                        motion.school(site)
                    load.assert_not_called()
        spec['school_source_confirmed'] = True
        self.assertFalse(motion.school(site).check_path([], 0))

        site.update(measured=True, tcp_measured=True, tcp_link5_mm=[0, 0, 0],
                    work_xy=[[0, 0], [5, 0], [0, 5]], z_limits_mm=[0, 10], max_deg_s=5)
        with patch.object(motion.sys, 'stdin') as terminal, patch.object(motion, 'school') as load:
            terminal.isatty.return_value = False
            with self.assertRaisesRegex(ValueError, '대화형 단말'):
                with motion.equipment(site):
                    self.fail('대화형 시작 전에 장치를 열었습니다.')
            load.assert_not_called()
    def test_conditions_and_single_box(self):
        from contract import validate_boxes
        o={'class':'defect','subtype':'ball_dented','box':[0,0,50,50]};validate_boxes([o],(100,100),True)
        for items in ([o,o],[dict(o,subtype='wood_stained')],[dict(o,box=[0,0,200,200])]):
            with self.assertRaises(ValueError):validate_boxes(items,(100,100),True)
    def test_grouped_splits(self):
        a={'source':'capture','group':'burst','session':'camera7','split':'unassigned','id':'x','dofbot':True}
        v=dataset.allocate([a,dict(a,id='y')]);self.assertEqual(v['x'],v['y'])
        with self.assertRaises(ValueError):dataset.allocate([dict(a,split='train'),dict(a,id='y',split='test')])
    def test_local_queue_duplicate_no_motion(self):
        with patch.object(project,'ROOT',self.tmp):
            self.assertEqual(project.queue(self.msg,self.scene)['status'],'queued')
            self.assertEqual(project.queue(self.msg,None)['status'],'already_queued')
            self.assertEqual(project.queued('exam1')[0],self.msg)
    def test_upstream_simulation_artifacts(self):
        v=read(ROOT/'evidence/prior_mujoco_simulation_results.json');k=read(ROOT/'evidence/prior_mujoco_model_checks.json')
        self.assertEqual(k['result'],'PASS');self.assertEqual(k['fk_poses'],64)
        for c in CLOSE:
            r=next(o for o in v['results'] if o['object']==c and o['cup_mode']==('rim180' if c=='paper_cup' else 'vendor'))
            self.assertTrue(r['passed'] and r['placed']);self.assertEqual(r['j6_deg'],CLOSE[c])
    def test_device_free_imports(self):
        import subprocess,sys
        src="import sys;sys.path.insert(0,sys.argv[1]);import project,motion,vision,calibration,robot,language;assert not any(x in sys.modules for x in ('Arm_Lib','smbus','tensorrt','cv2'))"
        subprocess.check_call([sys.executable,'-B','-S','-c',src,str(ROOT)])

try:
    import numpy as np,cv2
except ImportError:np=None

@unittest.skipIf(np is None,'Windows 표준 Python에는 cv2/numpy가 없음. Jetson에서 검사.')
class Numeric(unittest.TestCase):
    def test_letterbox_nms_empty(self):
        x,t=vision.preprocess(np.zeros((480,640,3),np.uint8));self.assertEqual(x.shape,(1,3,416,416));self.assertEqual(t[:2],(0,52))
        r=np.zeros((1,3,12),np.float32);self.assertEqual(vision.decode(r,t),[])
        r[0,:,0:5]=[208,208,65,65,.95];r[0,:2,6]=.9;r[0,2,5]=.8
        out=vision.decode(r,t);self.assertEqual([o['class'] for o in out],['wood_cube','battery']);self.assertEqual(out[0]['box'],[270.,190.,370.,290.])
    def test_same_saved_frame_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/'pc.json',Path(tmp)/'jetson.json'
            s={'frame_sha256':'frame','model_sha256':'onnx','objects':[{'class':'wood_cube','score':.91,'box':[10,20,30,40]}]}
            dump(a,s);dump(b,s);self.assertEqual(vision.compare(a,b)['min_iou'],1)
            s['objects'][0]['class']='battery';dump(b,s)
            with self.assertRaises(ValueError):vision.compare(a,b)
    def test_calibration_heldout_and_outside(self):
        k=np.array([[600.,0,320],[0,600,240],[0,0,1]]);t=np.array([0.,0.,500]);rot=np.array([np.pi,0,0])
        def record(x,y):
            pt=[x,y,0.];uv=cv2.projectPoints(np.asarray([pt],float),rot,t,k,np.zeros(5))[0].ravel()
            return {'xyz_mm':pt,'uv':uv.tolist()}
        site={'resolution':[640,480],'observation_pose':[90]*6,'work_xy':[[-210,-180],[210,-180],[210,180],[-210,180]],'z_limits_mm':[0,220],
              'tcp_link5_mm':[0,0,83],'tcp_measured':True,'table_z_mm':0,'max_holdout_mm':3,
              'fit':[record(x,y) for x,y in [(-100,-80),(0,-80),(100,-80),(-100,80),(0,80),(100,80)]],'held_out':[record(-40,10),record(40,10)],
              'bins':{b:{'corners_xy':[[x,50],[x+100,50],[x+100,150],[x,150]],'floor_z_mm':0} for b,x in zip(('left','center','right'),(-150,-50,50))},
              'grasp':{'pingpong_ball':{'measured':True,'height_mm':15,'anchor_uv_fraction':[.5,.5]}}}
        with tempfile.TemporaryDirectory() as tmp:
            p=str(Path(tmp)/'intrinsics.yml');fs=cv2.FileStorage(p,cv2.FILE_STORAGE_WRITE)
            for key,v in [('K',k),('dist',np.zeros((1,5))),('width',640),('height',480)]:fs.write(key,v)
            fs.release();cal=calibration.fit(site,p);self.assertLess(max(cal['holdout_errors_mm']),.01)
            q=calibration.location(cal,{'class':'pingpong_ball','box':[315,235,325,245]});self.assertAlmostEqual(q[2],15)
            with self.assertRaises(ValueError):calibration.location(cal,{'class':'pingpong_ball','box':[0,0,4,4]})
            site['held_out'][0]['uv'][0]+=50
            with self.assertRaisesRegex(ValueError,'독립점 오차'):calibration.fit(site,p)
    def test_intermediate_path_rejected(self):
        class K:
            def forward(self,q):return np.array([0,.1 if 0<q[0]<2 else 0,.03]),None
        site={'work_xy':[[-5,-5],[5,-5],[5,5],[-5,5]],'z_limits_mm':[0,100]}
        with self.assertRaisesRegex(ValueError,'중간 TCP'):motion.sampled([0]*6,[2,0,0,0,0,0],site,K())
    def test_guarded_bus_and_feedback(self):
        class Raw:
            addr=21
            def __init__(self):self.writes=[]
            def Arm_serial_servo_write(self,*args):self.writes.append(args)
        class Guard:
            def check_path(self,p,s):return True
            def allow_write(self,*args):return False
        import sys
        saved=sys.modules.get('arm_demo')
        from types import SimpleNamespace
        with patch.dict(sys.modules,{'arm_demo':SimpleNamespace(read_joint=lambda arm,i:{'status':'ok'})}):
            raw=Raw();kin=SimpleNamespace(forward=lambda q:(np.array([0.,0.,.03]),None))
            site={'work_xy':[[-5,-5],[5,-5],[5,5],[-5,5]],'z_limits_mm':[0,100],'max_deg_s':5}
            bus=motion.CheckedArm(raw,site,Guard(),kin,float('inf'));bus.angles=lambda:[0]*6
            with self.assertRaisesRegex(ValueError,'래퍼 거부'):bus.Arm_serial_servo_write(6,1,1000)
            with self.assertRaises(ValueError):bus.write_byte_data(21,1,0)
            self.assertFalse(raw.writes)
    def test_real_servo_ui_wrapper_receives_approved_mock_write(self):
        from types import SimpleNamespace
        import sys
        import servo_safety
        if not servo_safety.ARM_IO.exists():self.skipTest('Jetson의 실제 ServoBus 원본 필요')
        sent=[]
        raw=SimpleNamespace(addr=21,Arm_serial_servo_write=lambda *args:sent.append(args))
        site={'work_xy':[[-5,-5],[5,-5],[5,5],[-5,5]],'z_limits_mm':[0,100],'max_deg_s':5}
        guard=servo_safety.load_school_wrapper(servo_safety.ARM_IO,site)
        kin=SimpleNamespace(forward=lambda q:(np.array([0.,0.,.03]),None))
        bus=motion.CheckedArm(raw,site,guard,kin,float('inf'),servo_safety.bus_class()(raw));bus.angles=lambda:[0]*6
        with patch.dict(sys.modules,{'arm_demo':SimpleNamespace(read_joint=lambda a,j:{'status':'ok'})}):
            bus.Arm_serial_servo_write(6,2,1000)
            with self.assertRaisesRegex(ValueError,'래퍼 거부'):bus.Arm_serial_servo_write(6,1,31000)
        self.assertEqual(sent,[(6,2,1000)]);self.assertFalse(guard.allow_evaluation('test'))
    def test_rotated_grasp_changes_only_in_calibrated_range(self):
        from unittest.mock import patch as mock
        site={'projection':{},'grasp':{'battery':{'anchor_uv_fraction':[.5,.5],'axis_base_relative_deg':0,'tolerance_deg':3,
              'wrist_gain':1,'validated_wrist_range':[10,269]}}}
        o={'class':'battery','box':[0,0,20,20],'axis_deg':20}
        with mock.object(calibration,'unproject',return_value=[10.94,.342,5.]):
            roll=calibration.wrist_for(site,o,[10,0,5],265)
            self.assertAlmostEqual(roll,105,delta=1)
        site['grasp']['battery']['validated_wrist_range']=[245,269]
        with mock.object(calibration,'unproject',return_value=[10.94,.342,5.]),self.assertRaises(ValueError):
            calibration.wrist_for(site,o,[10,0,5],265)
    def test_pickkit_and_cad_closed_loop(self):
        import sys
        if not motion.KIT.exists():self.skipTest('Jetson PickKit 경로 필요')
        pp,_=motion.load_kit();p=pp.build_plan('wood_cube',[0,244,16.2],[-112,160,25])
        self.assertEqual(len(p['waypoints']),11);self.assertEqual(p['waypoints'][3]['stage'],'close')
        cad=read(ROOT/'fixtures/wood_route.json')
        site={'tcp_link5_mm':cad['tool_reference']['cad_inner_jaw_midpoint_xyz_mm'],'work_xy':[[-400,-400],[400,-400],[400,400],[-400,400]],'z_limits_mm':[-200,500]}
        path,h=motion.measured_path(motion.teaching(motion.DEFAULT_POSE),site)
        self.assertAlmostEqual(h,10,delta=.81);self.assertTrue(all(sum(abs(x-y) for x,y in zip(a,b))==1 for a,b in zip(path,path[1:])))
        # 두 좌표는 이 단위 검사 안에서만 쓰이는 기존 시뮬 예시다.

def main():
    import argparse,sys
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);a=p.parse_args()
    suite=unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]) if __name__!='__main__' else unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(c) for c in (Cases,Numeric)])
    log=io.StringIO();r=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    report={'tested':r.testsRun,'passed':r.testsRun-len(r.skipped)-len(r.failures)-len(r.errors),'skipped':len(r.skipped),'failures':len(r.failures),'errors':len(r.errors),'log':log.getvalue()}
    if a.out:dump(a.out,report)
    print(log.getvalue());return 0 if r.wasSuccessful() else 1
if __name__=='__main__':raise SystemExit(main())
