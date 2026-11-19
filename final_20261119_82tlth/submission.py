"""측정 근거에서 한글 Word 초안을 재생성한다. 외부 패키지가 필요 없다."""
from pathlib import Path
from xml.etree import ElementTree as ET
import zipfile
from contract import ROOT,CLASSES,CLOSE,SUBTYPES,DEFAULT_BIN,read

W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
REL='http://schemas.openxmlformats.org/package/2006/relationships'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
CT='http://schemas.openxmlformats.org/package/2006/content-types'
ET.register_namespace('w',W);ET.register_namespace('r',R)
def w(node,name,**attrs):return ET.SubElement(node,'{'+W+'}'+name,{'{'+W+'}'+k:str(v) for k,v in attrs.items()})
def xml(root):return b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'+ET.tostring(root,encoding='utf-8')
def para(parent,text,size=22,bold=False,color='202B35',page=False):
    p=w(parent,'p');pr=w(p,'pPr')
    if page:w(pr,'pageBreakBefore')
    w(pr,'spacing',after=100,line=286,lineRule='auto')
    run=w(p,'r');rp=w(run,'rPr');w(rp,'rFonts',ascii='Malgun Gothic',eastAsia='맑은 고딕',hAnsi='Malgun Gothic')
    if bold:w(rp,'b')
    w(rp,'color',val=color);w(rp,'sz',val=size);w(run,'t').text=text
    return p
def table(body,rows):
    tab=w(body,'tbl');pr=w(tab,'tblPr');w(pr,'tblW',w=9000,type='dxa');borders=w(pr,'tblBorders')
    for n in ('top','bottom','left','right','insideH','insideV'):w(borders,n,val='single',sz=4,color='CBD7DD')
    grid=w(tab,'tblGrid');width=9000//len(rows[0])
    for _ in rows[0]:w(grid,'gridCol',w=width)
    for i,row in enumerate(rows):
        tr=w(tab,'tr')
        for s in row:
            cell=w(tr,'tc');cp=w(cell,'tcPr');w(cp,'tcW',w=width,type='dxa')
            if i==0:w(cp,'shd',fill='E0EBEE')
            para(cell,str(s),19,bold=i==0)
def doc(path,pages):
    document=ET.Element('{'+W+'}document');body=w(document,'body')
    for i,(title,sub,blocks) in enumerate(pages):
        para(body,title,36,True,'16485A',page=i>0);para(body,sub,22,True,'397785')
        for block in blocks:
            if isinstance(block,list):table(body,block)
            else:para(body,block)
    sec=w(body,'sectPr');ET.SubElement(sec,'{'+W+'}footerReference',{'{'+W+'}type':'default','{'+R+'}id':'rFoot'})
    w(sec,'pgSz',w=11906,h=16838);w(sec,'pgMar',top=1250,right=1300,bottom=1200,left=1300,header=500,footer=650)
    foot=ET.Element('{'+W+'}ftr');p=para(foot,'김건우 · 이혜성     DOFBOT 최종 과제     |     ',16);w(p,'fldSimple',instr='PAGE')
    types=ET.Element('Types',xmlns=CT)
    for e,t in [('rels','application/vnd.openxmlformats-package.relationships+xml'),('xml','application/xml')]:ET.SubElement(types,'Default',Extension=e,ContentType=t)
    for n,t in [('document','document.main'),('footer1','footer')]:
        ET.SubElement(types,'Override',PartName='/word/'+n+'.xml',ContentType='application/vnd.openxmlformats-officedocument.wordprocessingml.'+t+'+xml')
    rel=ET.Element('Relationships',xmlns=REL);ET.SubElement(rel,'Relationship',Id='rMain',Type=R+'/officeDocument',Target='word/document.xml')
    dr=ET.Element('Relationships',xmlns=REL);ET.SubElement(dr,'Relationship',Id='rFoot',Type=R+'/footer',Target='footer1.xml')
    with zipfile.ZipFile(str(path),'w',zipfile.ZIP_DEFLATED) as z:
        for name,node in [('[Content_Types].xml',types),('_rels/.rels',rel),('word/document.xml',document),('word/footer1.xml',foot),('word/_rels/document.xml.rels',dr)]:z.writestr(name,xml(node))
def main():
    e=ROOT/'evidence';d=ROOT/'docs';d.mkdir(exist_ok=True)
    audit=read(e/'data_audit.json');num=read(e/'tensorrt_smoke.json');sim=read(e/'simulation.json');test=read(e/'tests_jetson.json')
    saved=read(e/'saved_video.json');replay=read(e/'replay.json');status=read(e/'status.json')
    wrapper_note = '작업자가 학교 지정 파일 확인' if status.get('school_wrapper_confirmed') else '학교 지정 여부 확인 대기'
    p=[]
    def add(title,sub,*blocks):p.append((title,sub,list(blocks)))
    add('한국어 지시로 물체를 분류하는 DOFBOT','최종 보고서 초안   |   김건우 · 이혜성   |   기준일 2026.11.19',
        '임의로 놓인 물체를 검출해 한국어 지시대로 옮긴 뒤, 같은 관측 자세에서 원위치와 목적함을 다시 보는 시스템을 설계했다. 목표는 사람 없이 수행된 실물 로그로 결과를 검증하는 것이다.',
        [['평가 주제','현재 확보한 근거'],['인식','실제 사진과 라벨 목록, YOLOv5n 데이터 변환, Jetson FP16 수치 검사'],['집기','현장 티칭 자세, 10개 모형 경로의 FK/IK 검사'],['지시·재관찰','저장 장면 3개 하위 작업, 중복·실패·시간제한 시험'],['현장 실적','정식 mAP·카메라 FPS·실물 성공률은 대기']],
        '실물 성능 수치가 생기면 아래 각 장의 대기 칸에 사진, 시간과 결과 파일 경로를 함께 기입한다. 검수·훈련·모터 실행의 담당자는 실제 역할을 확인한 후 서명한다.')
    add('1. 작업 조건과 평가 기준','작업자 입력에서 놓기 확인까지',
        '정상 물체 여섯 종류와 불량 한 클래스를 구분한다. 공식 정상 분류는 병과 컵을 오른쪽, 나머지 네 종을 왼쪽에 놓는다. 가운데 함은 한국어 지시에 사용할 수 있다.',
        [['단계','판정 단위','목표 또는 시험 조건'],['L1','독립 DOFBOT test / 모니터','mAP@0.5 ≥ 0.80, 검출 ≥ 10 FPS'],['L2','정상 6종','각 물체 파지·운반·올바른 함 확인'],['L3','처음 듣는 단일 지시 2개','명령별 판정'],['L4','복합 지시 2개','3개 이상, 순서·조건, 하위 작업별 판정'],['L5','원위치와 목적함','전후 증거, 실패 시 제한된 복구']],
        '최종 평가 시간은 명령당 180초다. 최초 1회와 재시도 1회까지 허용하고 재시도 성공은 70%로 기록한다. 중간 사람 개입은 실패로 집계한다. 종별 10회·총 60회·80%는 팀 내부 목표다.')
    add('2. 시스템과 실험 환경','Windows 계획기 · Jetson 실행기 · Colab 학습',
        'Windows가 최신 장면의 ID와 한국어 지시를 제한된 작업으로 변환한다. Jetson은 픽셀→실측 mm→역기구학을 수행하고, 승인된 물리 제어 경로만 사용한다. SSH 재전송과 전원 중단은 SQLite 기록으로 다룬다.',
        [['구성','확인한 환경 또는 역할'],['Jetson','ubuntu-desktop · aarch64 · Ubuntu 18.04.6 · Python 3.6.9'],['영상','OpenCV 4.1.1 · 640×480 관측 · YOLO 416×416'],['배포','L4T R32.7.1 / JetPack 4.6.1 대응 · TensorRT 8.2.1.8'],['원격 코드','/home/ubuntu/src 및 기존 DOFBOT_PickKit'],['모델 학습','원본 YOLOv5 v7.0, YOLOv5n, 공식 학습은 대기']],
        '팀원이 사용하는 원격 원본은 시작과 반영 시점의 해시로 확인한다. 사진·SSD·티칭 자세는 원본으로 보존했다. 재부팅 뒤 SSH와 지속 저장소를 다시 확인하고 카메라와 로봇 없이 검사를 반복했다. 근거는 environment.json 및 current_environment.json이다.')
    add('3. 데이터와 검수','실제 사진·박스·출처의 계보',
        'pilot50 50장, add206 206장과 외부 후보 1,145장을 원본 SHA와 목록으로 대조했다. Jetson에서 받은 50장은 기존 pilot과 같은 파일이었다. add206 원본 복사본 206개는 고유 사진 장수에 더하지 않았다. 제외된 과거 90장도 새 학습에 넣지 않았다.',
        [['공식 클래스','라벨 후보 사진','후보 박스','최종 승인 사진']]+[[c,audit['candidate_counts'][c]['photos'],audit['candidate_counts'][c]['boxes'],audit['approved_counts'][c]['photos']] for c in CLASSES],
        '건전지·병 등 다중 사진은 여러 클래스에 등장한다. 지우개는 후보 기준으로도 16장이 부족하다. 외부 자료는 이용조건과 대상 외관을 함께 확인한다. 수업 예시의 얼룩 원목은 실물이 없어 불량 세부 시험에서 제외했다.')
    add('4. YOLO 학습과 배포','모델 선택과 최종 test를 따로 관리',
        '7개 이름의 순서를 VOC 이름, 숫자 ID, YOLO 라벨과 양방향으로 대조한다. 과거 SSD의 배경은 숫자 0이지만 YOLO는 배경 박스를 따로 만들지 않는다. 흠집, 뚜껑 유무 등 세부 유형은 불량 박스에 딸린 메타데이터로 보존한다.',
        [['순서','입력','출력과 통과 조건'],['1','Windows에서 검수한 박스','해시·경계·단일 불량 박스·촬영 그룹 확인'],['2','smoke 학습 38장 / val 10장','1 epoch와 ONNX 변환 호환성, 제출 점수 제외'],['3','승인 train/val, 독립 camera test','val로 best.pt 선택, test는 최종 평가'],['4','416 고정 ONNX · opset 12','Jetson 엔진, 같은 JPG로 PC/Jetson 비교']],
        '새 세션은 그룹 단위로 8:1:1 배정한다. 이미 정해진 유효 split은 유지한다. 공개 보조 자료는 train에만 쓴다. 평가 시 클래스별 FP, FN, AP를 저장해 오류가 편중된 대상을 찾는다.')
    add('5. 추론과 처리속도','실제 측정과 재생 검사의 의미',
        '비율을 보존하며 영상을 416 정사각형으로 채우고 RGB·채널 우선·0~1 입력을 만든다. 출력에서는 객체도와 클래스 확률을 곱하고 클래스별 NMS 후 원본 좌표로 되돌린다. PC·Jetson 비교는 원본과 모델 해시도 검사한다.',
        [['검사','실제 결과'],['저장 주석 영상',str(saved['frames'])+'프레임 복호화/전처리 · 640×480 원본'],['Jetson ONNX 수치 그래프','FP16 옵션, 출력 '+str(num['shape'])],['CPU 기준과 최대 오차','{:.3g}'.format(num['max_abs_error'])],['정식 YOLO mAP@0.5 / 실시간 FPS','대기 / 대기'],['실측 후 진단','입력·전처리·추론·후처리·표시 시간과 클래스별 오류']],
        '작은 수치 그래프는 실제 TensorRT 변환과 버퍼 전송 호환성을 확인한다. 분류 성능을 학습한 모델은 아니다. 기존 SSD 90.27%는 과거 개발 검증 기록에만 남긴다.')
    add('6. 좌표와 파지 제어','접촉 위치, 실제 보정, 관절 피드백',
        '카메라 내부 보정으로 왜곡을 풀고 실측한 3차원 기준점으로 외부 자세를 푼다. 독립 기준점의 mm 오차를 재서 기준을 통과한 보정만 사용한다. 광선과 실제 파지 높이의 교점이 목표점이다. 컵 테두리와 병목을 박스의 중심으로 대신하지 않는다.',
        [['항목','등록·확인 항목'],['관측','고정 J1–J5, 640×480, 복귀 후 새 프레임'],['좌표','fit ≥ 6, held_out ≥ 2, 독립 오차와 현장 허용값'],['함','4개 실측 꼭짓점·10×10cm·바닥 높이·중복 검사'],['구동','J1·2 → J3·4 → J5·6, 전체 피드백과 단독 잠금'],['서보 래퍼','servo_ui/arm_io.py ServoBus.write · ' + wrapper_note]],
        '이전에 가르친 제자리 자세는 93/50/45/2/90/4°다. 이번 과제는 J6 139°를 사용한다. 기존 135° 연습의 설정과 구분한다. 실제 TCP와 작업대 보정이 등록되기 전에는 CAD 위치로 팔을 움직이지 않는다.')
    add('7. L2 모형 검사와 실물 기록','이번에 다시 계산한 정상 6종 경로',
        [['물체','공식 함','단계 수','닫기 J5 / J6','최대 FK 오차 mm']]+[[q['object'],q['bin'],str(q['count']),'{:.0f} / {}'.format(q['J5'],q['J6']),'{:.3f}'.format(q['max_fk_error_mm'])] for q in sim['cases'][:6]],
        '불량은 뚜껑 없는 병·라벨 손상 병·찌그러진 공·찌그러진 컵의 네 경로도 검사했다. 컵은 rim180과 예비 좁힘을 사용한다. 원목 제자리 CAD 연습 높이는 9.66mm이며 실물 자국·원위치 확인 기록은 대기다.',
        '기존 MuJoCo 3.3.7의 접촉과 놓기 결과를 보존했다. 이번 새 계산은 같은 장면 기하와 URDF의 FK/IK 교차 검사다. 실물 성공 횟수는 0회 시도이며 성공률은 산출하지 않았다. 학습 정책 대체·실물 성공률 비교가 필요한 보너스 Sim2Real은 대기다.')
    add('8. L3·L4 계획과 명령 전달','한국어와 기구학 사이의 제한된 JSON',
        '언어 모델은 실행 가능한 스킬 move, 장면 속 ID, 클래스, 수량, 목적함, 순서, 세부 조건만 작성한다. 좌표와 관절각은 입력 필드에서 거부한다. 1개만 보이는데 2개를 요청한 경우에는 사용 가능 수와 부족분을 함께 반환한다.',
        [['검사 장면','판정 동작'],['대상 ID 없음 / 중복','실행 전 거부'],['뚜껑 없는 병을 지정했으나 근거 없음','재관찰 또는 질문'],['명령 ID를 같은 내용으로 재전송','저장된 결과 또는 진행 상태 반환'],['같은 ID에 다른 명령을 전송','충돌로 거부'],['처리 중 전원 중단','결과 불명 상태에서 자동 재실행 차단']],
        '저장 사진에서는 지우개, 원목, 뚜껑 없는 병 순서의 3개 하위 작업을 검증했다. 언어 응답은 명시한 모의 JSON이었다. 실제 미공개 지시 점수와 LLM/VLM 모델명은 실서비스 연결 후 입력한다.')
    add('9. L5 재관찰과 평가','성공·실패·재시도를 구별하는 증거',
        '같은 관측 자세에서 집기 전 원위치와 함의 상자를 읽는다. 놓은 뒤 동일 물체가 원위치에서 사라지고 목적함에서 한 개 늘어야 한다. 이미 함에 있던 물체는 위치로 대응시킨다. 가림과 여러 후보는 모호함으로 기록한다.',
        [['상태','후속 처리'],['원위치 유지 + 복귀 및 복구 가능','새 프레임의 접촉점을 다시 계산해 1회만 재시도'],['대상을 잃음·함만 변화','재관찰 후 모호하면 정지'],['시간 180초 초과','명령 실패로 기록'],['사람의 중간 확인','도움 받은 실습으로 기록'],['완료된 하위 작업','시도 수, 시간, 원위치·함 전후 장면 ID 보존']],
        '시험 자료의 처리 시간은 컴퓨터 모의 실행 시간이다. 실제 로봇의 명령 소요시간, 재시도 성공 수, 부분 성공 사례는 evidence/physical의 현장 기록이 생긴 뒤 집계한다.')
    add('10. 검증·오류 해결·남은 실험','재현 절차와 대기 근거',
        'Jetson의 현재 통합 검사 {}개 중 {}개 통과. Windows에서 OpenCV·NumPy가 필요한 검사는 Jetson에서 실행했다. 기존 제어기의 1° 경로와 실제 ServoBus 원본도 가상 장치로 검사한다.'.format(test['tested'],test['passed']),
        [['발견한 문제','원인과 수정'],['Windows 실행기','내장 Python이 스크립트 폴더를 누락해 표준 부트스트랩 추가'],['빈 화면 검사 실패','장면 번호 대신 객체 0개 실제 원본 17번으로 교체'],['설정 없는 실행 오류','NumPy보다 실측 설정·안전 원본을 먼저 검사'],['재부팅 뒤 임시 폴더 소실','SSH 재접속 후 홈의 고유 검사 폴더에서 같은 시험 재실행']],
        '재현은 README의 환경 조회 → 저장 영상 → 모형 궤적 → 실측 보정 순서로 진행한다. 다음 실물 평가 전에는 사람 검수·독립 test, 공식 ENG 및 FPS, 실측 함과 TCP, 학교가 승인한 평가 방식을 확보한다.')
    add('11. 제출과 개인 기여','발표 · 시연 · 영상 · 개인 포트폴리오',
        '12월 8일 16시에는 7분 발표 후 8분 시연을 진행한다. 정상 6종의 전 시험은 근거표로 보여주고 현장에는 대표 명령을 선택한다. 1분 55초 영상에는 입력, 파지, 원위치·함의 전후 장면과 최종 판정을 넣는다.',
        [['제출물','근거 또는 입력할 내용'],['팀 재현 문서','README.md · 모델 SHA · 설치 없이 실행한 검사'],['개인 포트폴리오','실제 수행한 문제·시도·검사·AI 활용과 본인 확인'],['성능표','test mAP, 검출 FPS, 종별 시도와 성공, L3/L4 시간'],['실물 영상','촬영 대기. 저장 주석 재생 영상과 구별'],['서명·기여','김건우 __________     이혜성 __________']],
        '실제 담당 구분이나 미실시 실험의 성공을 추정하지 않았다. 작업별 역할과 발표자를 팀이 리허설에서 확인하고, 출처 파일 및 원본 사진으로 설명 가능한 항목만 제출한다.')
    doc(d/'DOFBOT_최종보고서_초안.docx',p)
    for name in ('김건우','이혜성'):
        doc(d/(name+'_포트폴리오.docx'),[(name+' · 개인 포트폴리오','DOFBOT 최종 과제   |   개인 역할 확인용 1쪽 초안',[
            '본인이 실제로 맡은 작업과 증거 파일을 기입한다. 아래 실험은 팀의 공통 참고자료이며 개인별 기여는 본인이 확인한다.',
            [['기록 항목','본인 기록'],['담당한 문제·날짜','_______________________________'],['문제의 원인과 확인 근거','_______________________________'],['내가 비교·수정한 방법','_______________________________'],['AI에 입력한 프롬프트','_______________________________'],['효과적이거나 실패한 이유','_______________________________'],['검사 결과·사진 또는 로그','_______________________________']],
            '참고 가능한 근거는 검수 사진의 원본 SHA, 실측 좌표의 독립 오차, 모의 장치 검사 로그, 같은 명령 재전송 기록이다. 재현 명령 한 줄과 실패한 시도 한 가지를 함께 적는다.',
            '실물 성공에 본인이 개입했는지 기록한다. 측정 전 성능은 대기로 둔다.   확인 날짜 __________  서명 __________'])])
if __name__=='__main__':main()
