"""최종 과제 진입점. 기본은 저장 장면 재생이다."""
import argparse
import copy
import json
from pathlib import Path
import sqlite3
import sys
import time
import uuid
from contract import BINS, DEFAULT_BIN, ROOT, dump, read, require, filehash, digest
from language import make, validate, validate_scene
from executor import execute, Ledger, placement

class Replay:
    mode='annotation_replay_mock_motion'
    def __init__(self,scene,failures=0,ambiguous=False):
        self.state=copy.deepcopy(scene);self.failures=failures;self.ambiguous=ambiguous;self.moves=0;self.n=0
    def observe(self):
        self.n+=1;s=copy.deepcopy(self.state);s['scene_id']='replay-{}-{}'.format(self.state['scene_id'],self.n);return s
    def preflight(self,tasks,initial,deadline):
        require(initial.get('source') in ('saved_annotation','test_fixture'),'재생 장면만 사용')
        self.initial=initial
    def move(self,target,bin_name,before,deadline):
        self.moves+=1;obj=next(o for o in self.state['objects'] if o['id']==target['id'])
        if self.failures:self.failures-=1
        else:
            if self.ambiguous:self.state['objects'].remove(obj)
            else:
                k=sum(o['zone']==bin_name for o in self.state['objects']);x=10+190*BINS.index(bin_name)+25*k
                obj.update(zone=bin_name,box=[x,8,x+18,26])
        return {'ok':True,'at_observation_pose':True,'retry_safe':True,'human_intervention':False,'source':'simulated_transition'}

def mock_request(scene):
    steps=[]
    for c,b,condition in [('eraser','center',None),('wood_cube','center',None),('defect','left','bottle_no_cap')]:
        ids=[o['id'] for o in scene['objects'] if o['class']==c and (condition is None or o.get('subtype')==condition)]
        require(ids,'재생 자료에 물체 없음')
        steps.append(dict(skill='move',ids=ids[:1],count=1,bin=b,condition=condition,**{'class':c}))
    return {'action':'plan','steps':steps}

def official_sort(scene,classes):
    require(len(set(classes))==len(classes) and all(c in DEFAULT_BIN for c in classes),'공식 L2 정상 클래스 필요')
    steps=[]
    for c in classes:
        ids=[o['id'] for o in scene['objects'] if o['class']==c and o['zone']=='table']
        steps.append(dict(skill='move',ids=ids[:1],count=1,bin=DEFAULT_BIN[c],condition=None,**{'class':c}))
    return validate({'action':'plan','steps':steps},scene)

def replay(out):
    scene=read(ROOT/'fixtures/scene.json');require(filehash(ROOT/'fixtures'/scene['image'])==scene['frame_sha256'],'재생 원본 해시 오류')
    text='지우개와 원목을 가운데에 놓고, 뚜껑 없는 병만 왼쪽에 놓아줘'
    msg={'command_id':uuid.uuid4().hex,'scene_id':scene['scene_id'],'instruction':text,'language':'mock','plan':make(text,scene,mock_request(scene))}
    runner=Replay(scene);ledger=Ledger(out.parent/'replay.sqlite3')
    try:r=execute(msg,scene,runner,ledger)
    finally:ledger.close()
    r['image']=scene['image'];r['frame_sha256']=scene['frame_sha256'];r['official_credit']=None
    dump(out,r);return r

def movie(out):
    import cv2
    from vision import frames,preprocess
    # 무손실 원본 두 장을 쓴 재생 전용 클립. 예측으로 표시하지 않는다.
    video=out.with_suffix('.avi');out.parent.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),8,(640,480));require(writer.isOpened(),'재생 영상 인코더 없음')
    try:
        for name in ('scene','second','empty'):
            s=read(ROOT/'fixtures'/(name+'.json'));im=cv2.imread(str(ROOT/'fixtures'/s['image']));require(im is not None,'사진 누락')
            for o in s['objects']:
                x,y,u,v=map(int,o['box']);cv2.rectangle(im,(x,y),(u,v),(40,245,125),2)
                cv2.putText(im,o['class'],(x,max(20,y)),0,.5,(40,245,125),1)
            cv2.putText(im,'SAVED ANNOTATIONS - REPLAY',(12,465),0,.65,(255,255,255),2)
            for _ in range(8):writer.write(im)
    finally:writer.release()
    n=0
    with frames(str(video)) as it:
        for frame in it:
            blob,_=preprocess(frame);require(blob.shape==(1,3,416,416),'영상 전처리 실패');n+=1
    require(n==24,'복호화 프레임 수 불일치');r=replay(out.with_name('replay.json'))
    info={'frames':n,'video_sha256':filehash(video),'source':'three real pilot50 photos + draft boxes','motion':'mock',
          'completed':r['completed'],'official_map50':None,'official_fps':None}
    dump(out,info);return info

def queue(msg,scene):
    import re
    require(isinstance(msg.get('command_id'),str) and re.fullmatch('[A-Za-z0-9_-]{1,80}',msg['command_id']),'명령 ID 오류')
    dest=ROOT/'state/queue.sqlite3';dest.parent.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(str(dest),timeout=10)
    try:
        with con:
            con.execute('CREATE TABLE IF NOT EXISTS queue(id TEXT PRIMARY KEY,hash TEXT,body TEXT,scene TEXT)')
            con.execute('BEGIN IMMEDIATE')
            row=con.execute('SELECT hash FROM queue WHERE id=?',(msg['command_id'],)).fetchone()
            if row:require(row[0]==digest(msg),'명령 ID 충돌')
            else:
                require(scene and msg['scene_id']==scene['scene_id'],'서버의 최신 장면이 변경되었습니다.')
                validate(msg['plan'],scene)
                con.execute('INSERT INTO queue VALUES(?,?,?,?)',(msg['command_id'],digest(msg),json.dumps(msg),json.dumps(scene)))
        return {'command_id':msg['command_id'],'status':'already_queued' if row else 'queued'}
    finally:con.close()

def queued(key):
    db=ROOT/'state/queue.sqlite3';require(db.is_file(),'대기 명령 없음');con=sqlite3.connect(str(db))
    try:r=con.execute('SELECT body,scene FROM queue WHERE id=?',(key,)).fetchone()
    finally:con.close()
    require(r is not None,'명령 ID 없음');return [json.loads(x) for x in r]

def main():
    p=argparse.ArgumentParser();p.add_argument('action',nargs='?',default='replay',choices=('env','replay','movie','scene','enqueue','observe','physical','sort','status'))
    p.add_argument('--out',type=Path);p.add_argument('--site',type=Path);p.add_argument('--model');p.add_argument('--meta');p.add_argument('--id')
    p.add_argument('--execute',action='store_true');p.add_argument('--evaluation',action='store_true');p.add_argument('--class',dest='classes',action='append',choices=list(DEFAULT_BIN))
    a=p.parse_args();state=ROOT/'state/latest_scene.json';evidence=ROOT/'evidence'
    if a.action=='env':
        from environment import inspect
        r=inspect()
        if a.out:dump(a.out,r)
    elif a.action=='replay':r=replay(a.out or evidence/'replay.json')
    elif a.action=='movie':r=movie(a.out or evidence/'saved_video.json')
    elif a.action=='scene':require(state.exists(),'관측 장면 대기');r=read(state)
    elif a.action=='status':
        from status_report import assess
        r=assess();dump(evidence/'status.json',r)
    elif a.action=='enqueue':
        body=sys.stdin.buffer.read(65537);require(len(body)<=65536,'명령 크기 초과');r=queue(json.loads(body.decode('utf8')),read(state) if state.exists() else None)
    elif a.action=='sort':
        require(state.exists(),'현장 장면 필요');s=read(state);plan=official_sort(s,a.classes or list(DEFAULT_BIN))
        r=queue({'command_id':uuid.uuid4().hex,'scene_id':s['scene_id'],'language':'official_L2','instruction':'공식 L2 분류','plan':plan},s)
    else:
        require(a.execute and a.site and a.model and a.meta,'현장 명령에는 --execute와 실측 설정·모델이 필요합니다.')
        from robot import Physical
        robot=Physical(read(a.site),a.model,a.meta,a.evaluation)
        try:
            if a.action=='observe':r=robot.observe();dump(state,r)
            else:
                msg,s=queued(a.id);require(msg['language'] in ('model','official_L2'),'모의 언어 계획 실기 차단')
                ledger=Ledger(ROOT/'state/physical.sqlite3')
                try:
                    # 같은 명령 재수신은 하드웨어 생성 전에 기존 결과를 반환한다.
                    current=read(state) if state.exists() else s
                    r=execute(msg,current,robot,ledger)
                finally:ledger.close()
                dump(evidence/'physical'/(a.id+'.json'),r)
        finally:robot.close()
    print(json.dumps(r,ensure_ascii=False,indent=2))
    return 1 if r.get('status')=='failed' else 0
if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError,RuntimeError,KeyError) as e:print(str(e),file=sys.stderr);sys.exit(2)
