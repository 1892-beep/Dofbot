"""현재 프로젝트에 실제로 존재하는 증거에서만 제출 상태를 만든다."""
from pathlib import Path
from contract import ROOT, CLASSES, read, dump
def assess():
    e=ROOT/'evidence'
    def existing(p):
        q=Path(p)
        return read(q) if q.is_file() else {}
    model=existing(ROOT/'exchange/reviewed/evaluation.json') or existing(e/'yolo_evaluation.json')
    live=existing(e/'live_fps.json');data=existing(e/'data_audit.json');trt=existing(e/'tensorrt_smoke.json');sim=existing(e/'simulation.json')
    replay=existing(e/'replay.json');video=existing(e/'saved_video.json');official=existing(e/'evaluation.json').get('levels',{})
    wrapper = existing(ROOT/'config/site_template.json').get('school_wrapper') or {}
    record = existing(e/'safety_candidates.json').get('verified_school_wrapper') or {}
    confirmed = (wrapper.get('school_source_confirmed') is True and bool(record.get('sha256'))
                 and record.get('path') == wrapper.get('original_path')
                 and record['sha256'] == wrapper.get('original_sha256'))
    l2_pending = '작업대·TCP·함 실측, 정상 6종 실물 시험'
    if not confirmed:
        l2_pending = '학교 지정 원본 확인, ' + l2_pending
    physical=[read(q) for q in sorted((e/'physical').glob('*.json'))]
    scored=[r for r in physical if r.get('mode')=='physical_evaluation']
    map50=model.get('official_map50') if model.get('mode')=='reviewed' and model.get('split')=='test' else None
    fps=live.get('submission_fps') if live.get('mode')=='reviewed' and live.get('source')=='camera' and live.get('backend')=='TensorRT' else None
    def level(code,offline,real,pending,files):
        return {'코드 구현':code,'저장 영상·시뮬 검사':offline,'실물 확인':real,'대기':pending,'근거 파일':files}
    return {'team':['김건우','이혜성'],'school_wrapper_confirmed':confirmed,'official_metrics':{'yolo_test_map50':map50,'jetson_live_detection_fps':fps,
        'physical_commands':len(physical),'official_commands':len(scored),'physical_success':sum(r.get('status')=='passed' for r in scored),
        'physical_success_rate':None if not scored else sum(r.get('status')=='passed' for r in scored)/len(scored),
        'elapsed_per_physical_command_s':[r.get('elapsed_s') for r in physical]},
        'L1':level('검수·데이터 변환·Colab·ONNX·TensorRT·검출 UI',{'unique':data.get('total_unique'),'saved_frames':video.get('frames'),'numeric_fp16':trt.get('fp16')},
            {'map50':map50,'fps':fps},'사람 검수, 독립 카메라 test, GPU 실학습, PC/Jetson 정식 모델 비교 및 카메라 측정' if map50 is None or fps is None else None,
            ['evidence/data_audit.json','evidence/saved_video.json','evidence/tensorrt_smoke.json','colab/DOFBOT_YOLOv5n.ipynb']),
        'L2':level('제자리 실습·6종·컵 rim180·불량 유형별 IK·단계 제어',{'urdf_scene_cases':len(sim.get('cases',[])),'taught_cad_mm':9.6592},official.get('L2',[]),
            l2_pending,['evidence/simulation.json','evidence/servo_cache.json','evidence/safety_candidates.json','evidence/tests_jetson.json']),
        'L3':level('한국어 모델 API·수량·ID·목적지 검증·SSH 중복 방지','모의 JSON과 부족·거부·중복 사례 통과',official.get('L3',[]),
            '실제 모델 연결 및 미공개 단일 지시 2개',['language.py','evidence/tests_jetson.json']),
        'L4':level('조건·순서·수량·매 단계 새 장면과 ID 대조',{'completed_replay_subtasks':replay.get('completed')},official.get('L4',[]),
            '미공개 복합 지시 2개와 실물 하위 작업별 평가',['evidence/replay.json','evidence/saved_video.avi']),
        'L5':level('원위치/함 비교·재관찰·1회 재시도·시간 제한·부분 점수','놓기·유실·재시도·시간 초과·사람 개입 모의 검사',official.get('L5',[]),
            '실물 전후 관측 및 학교 승인 무개입 들기 판별',['executor.py','evaluation.py','evidence/tests_jetson.json']),
        'sim2real_bonus':{'learned_pick_policy':None,'physical_comparison':None}}
if __name__=='__main__':dump(ROOT/'evidence/status.json',assess())
