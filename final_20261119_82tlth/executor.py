"""장면 갱신, 원위치·목적함 검증, 명령 멱등성 및 평가 기록."""
import json
import math
import re
import sqlite3
import time
from pathlib import Path
from contract import BINS, digest, require
from language import validate, validate_scene
from vision import iou

def same_kind(a,b):
    return a['class']==b['class'] and (a['class']!='defect' or (a.get('subtype') and a.get('subtype')==b.get('subtype') and b.get('evidence')))

def at_source(anchor,scene):
    return [o for o in scene['objects'] if o['zone']=='table' and same_kind(anchor,o) and iou(anchor['box'],o['box'])>=.35]

def bin_objects(scene,target,bin_name):
    return [o for o in scene['objects'] if o['zone']==bin_name and same_kind(target,o)]

def placement(before,after,target,bin_name):
    validate_scene(after)
    require(before['scene_id']!=after['scene_id'],'이전 장면 재사용')
    require(before.get('view_id') and before['view_id']==after.get('view_id') and before.get('size')==after.get('size'),'관측 자세·해상도 불일치')
    a=bin_objects(before,target,bin_name);b=bin_objects(after,target,bin_name)
    # 이전부터 함에 있던 물체를 하나씩 대응시키고 새 물체 하나가 더 보이는지 확인한다.
    remaining=list(b)
    for old in a:
        candidates=[q for q in remaining if iou(old['box'],q['box'])>=.35]
        if len(candidates)!=1:return 'ambiguous'
        remaining.remove(candidates[0])
    source=at_source(target,after)
    if not source and len(remaining)==1:return 'placed'
    if len(source)==1 and not remaining:return 'still_at_source'
    return 'ambiguous'

class Ledger:
    def __init__(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(str(path),timeout=10,isolation_level=None)
        self.db.execute('PRAGMA journal_mode=WAL');self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE IF NOT EXISTS commands(id TEXT PRIMARY KEY, digest TEXT, status TEXT, result TEXT)')
    def reserve(self,key,payload):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            row=self.db.execute('SELECT digest,status,result FROM commands WHERE id=?',(key,)).fetchone()
            if row:
                require(row[0]==payload,'같은 명령 ID에 다른 내용이 있습니다.')
                result=json.loads(row[2]) if row[2] else {'status':'in_progress_or_uncertain','command_id':key}
            else:
                self.db.execute('INSERT INTO commands VALUES(?,?,?,NULL)',(key,payload,'running'));result=None
            self.db.commit();return result
        except BaseException:self.db.rollback();raise
    def finish(self,key,result):
        self.db.execute('UPDATE commands SET status=?,result=? WHERE id=?',(result['status'],json.dumps(result,ensure_ascii=False),key))
    def close(self):self.db.close()

def execute(msg,initial,runner,ledger,clock=time.monotonic):
    require(set(msg)=={'command_id','scene_id','instruction','language','plan'} and isinstance(msg['command_id'],str)
            and re.fullmatch(r'[A-Za-z0-9_-]{1,80}',msg['command_id']),'명령 봉투 형식 오류')
    key=msg['command_id'];cached=ledger.reserve(key,digest([runner.mode,msg]))
    if cached is not None:return cached
    start=clock();deadline=start+180;results=[];retried=False
    report={'command_id':key,'scene_id':msg['scene_id'],'mode':runner.mode,'language':msg['language'],'instruction':msg['instruction'],
            'started_unix':time.time(),'steps':results,'plan':msg['plan'],'status':'failed','credit':0,'human_intervention':False}
    def check_time():
        require(clock()<deadline,'명령당 180초 초과')
    try:
        require(initial['scene_id']==msg['scene_id'],'오래된 장면 ID')
        plan=validate(msg['plan'],initial)
        if plan['action']!='plan':report.update(status=plan['action'],reason=plan['message'])
        else:
            originals={o['id']:o for o in initial['objects']}
            tasks=[(originals[i],s['bin']) for s in plan['steps'] for i in s['ids']]
            runner.preflight(tasks,initial,deadline)
            for anchor,bin_name in tasks:
                item={'id':anchor['id'],'class':anchor['class'],'destination':bin_name,'attempts':[],'credit':0,'status':'pending'}
                results.append(item)
                while True:
                    check_time();before=runner.observe();validate_scene(before)
                    require(before.get('view_id')==initial.get('view_id') and before.get('size')==initial.get('size'),'관측 자세/해상도 변경')
                    matches=at_source(anchor,before);require(len(matches)==1,'대상이 사라졌거나 같은 물체를 구별할 수 없습니다.')
                    target=matches[0];attempt={'before':before['scene_id'],'started_s':round(clock()-start,3)}
                    item['attempts'].append(attempt)
                    check_time();motion=runner.move(target,bin_name,before,deadline)
                    require(isinstance(motion,dict),'제어기 결과 오류')
                    attempt['motion']=motion;report['human_intervention']|=bool(motion.get('human_intervention'))
                    if not motion.get('at_observation_pose'):raise ValueError('관측 자세 복귀 미확인. 제어기 상태 확인 필요')
                    check_time();after=runner.observe();outcome=placement(before,after,target,bin_name)
                    if outcome=='ambiguous':
                        check_time();after=runner.observe();outcome=placement(before,after,target,bin_name)
                    attempt.update(after=after['scene_id'],outcome=outcome,ended_s=round(clock()-start,3),
                                   source_remaining=len(at_source(target,after)),bin_before=len(bin_objects(before,target,bin_name)),bin_after=len(bin_objects(after,target,bin_name)))
                    check_time()
                    if outcome=='placed' and motion.get('ok') is True:
                        item.update(status='placed',credit=.7 if len(item['attempts'])==2 else 1);break
                    if outcome=='still_at_source' and not retried and motion.get('retry_safe') is True:
                        retried=True;continue
                    raise ValueError('놓기 검증 실패 '+outcome+' '+str(motion.get('reason','')))
            report['status']='passed'
            if report['human_intervention']:report.update(status='assisted',reason='중간 사람 개입')
            else:report['credit']=.7 if retried else 1
    except (ValueError,RuntimeError,OSError,TimeoutError,ImportError,EOFError,KeyboardInterrupt) as exc:
        report['reason']=str(exc) or type(exc).__name__
        if results and results[-1]['status']=='pending':results[-1]['status']='failed'
    report.update(elapsed_s=round(clock()-start,3),retried=retried,completed=sum(i['status']=='placed' for i in results))
    ledger.finish(key,report);return report
