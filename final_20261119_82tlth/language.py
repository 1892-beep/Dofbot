"""한국어 명령 → 제한된 JSON. 외부 모델에는 좌표와 서보 명령 권한이 없다."""
import argparse, base64, json, os, re
from pathlib import Path
from urllib import request, error, parse
from contract import CLASSES, SUBTYPES, BINS, ROOT, dump, read, require, family, filehash, finite_vector

PROMPT="""작업자의 한국어를 DOFBOT 계획으로 바꾼다. 최신 장면의 작업대 물체만 고른다.
JSON 하나를 출력한다. 수행이면 {"action":"plan","steps":[{"skill":"move","class":"battery","ids":["o1"],"count":1,"bin":"center","condition":null}]}.
명령 순서대로 steps를 나눈다. count는 요청 수량이며 부족해도 줄이지 않는다. ids에는 실제로 보이는 해당 ID만 넣는다.
상자=원목, 밧데리=AA 건전지, 핑퐁공=탁구공 등 문맥을 따른다. 조건은 불량 세부 유형 한 개 또는 null이다.
수량이 부족하면 count는 그대로 보내 검증기가 부족분을 계산하게 한다. 모호하면 {"action":"clarify","message":"한국어 질문"},
위험하면 {"action":"refuse","message":"이유"}이다. 클래스 7종, 목적함 left,center,right, 스킬 move만 허용한다.
불량의 종류를 이름이나 순서로 추측하지 않는다. 좌표, 코드, 서보, 장면에 없는 ID를 만들지 않는다."""

def api(messages,vision=False):
    base=os.getenv('DOFBOT_LLM_URL','');model=os.getenv('DOFBOT_VLM_MODEL' if vision else 'DOFBOT_LLM_MODEL')
    require(base and model,'실제 언어 연동 대기. URL과 모델 설정 필요')
    url=parse.urlsplit(base);require(url.scheme=='https' or (url.scheme=='http' and url.hostname in ('127.0.0.1','localhost','::1')),'HTTPS 또는 로컬 모델 주소 필요')
    headers={'Content-Type':'application/json'};key=os.getenv('DOFBOT_LLM_KEY')
    if key:headers['Authorization']='Bearer '+key
    payload={'model':model,'temperature':0,'messages':messages}
    req=request.Request(base,data=json.dumps(payload).encode(),headers=headers)
    try:
        with request.urlopen(req,timeout=35) as resp:out=json.load(resp)['choices'][0]['message']['content'].strip()
    except error.HTTPError as exc:raise ValueError('언어 서버 HTTP {}'.format(exc.code))
    if out.startswith('```'):out=re.sub(r'^\x60{3}(?:json)?\s*|\s*\x60{3}$','',out)
    return json.loads(out)

def validate_scene(scene):
    require(isinstance(scene.get('scene_id'),str) and scene['scene_id'] and isinstance(scene.get('objects'),list),'장면 형식 오류')
    ids=set()
    for o in scene['objects']:
        require(isinstance(o.get('id'),str) and re.fullmatch(r'[A-Za-z0-9_-]{1,64}',o['id']) and o['id'] not in ids,'물체 ID 중복/오류')
        ids.add(o['id']);require(o['class'] in CLASSES and o.get('zone') in ('table',)+BINS,'클래스/영역 오류')
        require(finite_vector(o.get('box'),4) and o['box'][2]>o['box'][0] and o['box'][3]>o['box'][1],'박스 오류')
    return scene

def validate(plan,scene):
    validate_scene(scene)
    if plan.get('action') in ('clarify','refuse'):
        require(set(plan)=={'action','message'} and isinstance(plan['message'],str) and 0<len(plan['message'])<=500,'질문/거부 형식 오류')
        return plan
    require(set(plan)=={'action','steps'} and plan['action']=='plan' and isinstance(plan['steps'],list) and 1<=len(plan['steps'])<=24,'허용되지 않은 계획')
    objects={o['id']:o for o in scene['objects'] if o['zone']=='table'};used=set()
    for step in plan['steps']:
        require(set(step)=={'skill','class','ids','count','bin','condition'} and step['skill']=='move' and step['bin'] in BINS,'허용되지 않은 스킬/목적함/필드')
        n=step['count'];c=step['class'];sub=step['condition'];ids=step['ids']
        require(type(n) is int and 1<=n<=64 and c in CLASSES and isinstance(ids,list) and all(isinstance(i,str) for i in ids),'수량/클래스/ID 오류')
        require(sub is None or (c=='defect' and sub in SUBTYPES),'조건 오류')
        eligible=[o for o in objects.values() if o['id'] not in used and o['class']==c and (not sub or o.get('subtype')==sub)]
        if len(eligible)<n and sub and any(o['class']==c and not o.get('subtype') for o in objects.values()):raise ValueError('불량 세부 유형 재관찰 필요')
        require(len(eligible)>=n,'{} 요청 {}개, 사용 가능 {}개, 부족 {}개'.format(c,n,len(eligible),n-len(eligible)))
        require(len(ids)==n==len(set(ids)) and set(ids)<=set(o['id'] for o in eligible),'존재·중복·조건 또는 선택 수량 오류')
        for i in ids:
            family(c,objects[i].get('subtype'))
            if c=='defect':require(objects[i].get('evidence'),'불량 세부 판정 근거 누락')
        used.update(ids)
    return plan

def make(text,scene,mock=None):
    validate_scene(scene)
    # 명시된 수량은 모델이 하나로 줄여 쓰더라도 원문과 다시 대조한다.
    aliases={'battery':'건전지|밧데리|배터리|AA전지','wood_cube':'원목|나무블록|나무 블록',
             'eraser':'지우개','vita500':'비타500|비타오백','paper_cup':'종이컵','pingpong_ball':'탁구공|핑퐁공'}
    numbers={'한':1,'두':2,'세':3,'네':4,'다섯':5,'여섯':6,'일곱':7,'여덟':8,'아홉':9,'열':10}
    quantities={}
    for c,words in aliases.items():
        pattern=r'(?:'+words+r')(?:을|를|은|는|이|가)?\s*(\d+|한|두|세|네|다섯|여섯|일곱|여덟|아홉|열)\s*(?:개|알|병|잔)'
        hits=re.findall(pattern,text,re.I)
        if not hits:continue
        n=sum(int(v) if v.isdigit() else numbers[v] for v in hits)
        available=sum(o['zone']=='table' and o['class']==c for o in scene['objects'])
        require(available>=n,'{} 요청 {}개, 사용 가능 {}개, 부족 {}개'.format(c,n,available,n-available))
        quantities[c]=n
    visible=[{k:o.get(k) for k in ('id','class','subtype','zone','evidence')} for o in scene['objects']]
    response=mock if mock is not None else api([{'role':'system','content':PROMPT},{'role':'user','content':json.dumps({'instruction':text,'objects':visible},ensure_ascii=False)}])
    result=validate(response,scene)
    if result['action']=='plan':
        for c,n in quantities.items():
            require(sum(s['count'] for s in result['steps'] if s['class']==c)==n,'원문의 명시 수량과 언어 모델 계획이 다릅니다.')
    return result

def enrich(scene,image):
    require(scene.get('frame_sha256')==filehash(image),'VLM 입력 사진·장면 불일치')
    prompt='각 박스 안에서 보이는 물체의 잡을 위치 grip_uv(원본 픽셀), axis_deg(화면 x축 기준 긴 축 또는 테두리 방향), defect이면 subtype과 시각 근거 evidence를 반환한다. 확신 없으면 생략. 정상 물체 종류는 변경하지 않는다. 출력 {"objects":[{"id":"o1","grip_uv":[x,y],"axis_deg":0,"subtype":null,"evidence":"..."}]}. 불량 후보 '+str(list(SUBTYPES))
    encoded=base64.b64encode(Path(image).read_bytes()).decode()
    response=api([{'role':'user','content':[{'type':'text','text':prompt+'\n'+json.dumps(scene['objects'],ensure_ascii=False)},
                    {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+encoded}}]}],True)
    require(set(response)=={'objects'},'VLM 응답 오류');by={o['id']:o for o in scene['objects']};seen=set()
    for row in response['objects']:
        require(set(row)<=set(('id','grip_uv','axis_deg','subtype','evidence')) and row['id'] in by and row['id'] not in seen,'VLM ID/필드 오류')
        o=by[row['id']];seen.add(o['id']);x,y,u,v=o['box'];point=row.get('grip_uv')
        if point is not None:require(finite_vector(point,2) and x<=point[0]<=u and y<=point[1]<=v,'VLM 파지점이 박스 밖')
        if row.get('axis_deg') is not None:require(finite_vector([row['axis_deg']],1) and -180<=row['axis_deg']<=180,'VLM 축 각도 오류')
        if row.get('subtype'):require(o['class']=='defect' and row['subtype'] in SUBTYPES and isinstance(row.get('evidence'),str) and row['evidence'].strip(),'불량 근거 오류')
        o.update({k:v for k,v in row.items() if k!='id' and v is not None})
    return scene

def main():
    p=argparse.ArgumentParser();p.add_argument('scene');p.add_argument('out');p.add_argument('--text');p.add_argument('--mock');p.add_argument('--enrich-image');a=p.parse_args()
    scene=read(a.scene)
    if a.enrich_image:dump(a.out,enrich(scene,a.enrich_image));return
    require(a.text,'한국어 지시 필요')
    import uuid
    result=make(a.text,scene,read(a.mock) if a.mock else None)
    dump(a.out,{'command_id':uuid.uuid4().hex,'scene_id':scene['scene_id'],'instruction':a.text,'language':'mock' if a.mock else 'model','plan':result})
if __name__=='__main__':main()
