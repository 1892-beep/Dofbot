"""실제 사람의 검수 파일을 건드리지 않고 로컬 검수 화면의 HTTP 계약을 확인한다."""
import hashlib,json,socket,subprocess,sys,tempfile,time
from pathlib import Path
from urllib import request
from contract import CLASSES,ROOT,dump,require,read

def main():
    with tempfile.TemporaryDirectory() as tmp:
        output=Path(tmp)/'test_decision.json'
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        proc=subprocess.Popen([sys.executable,'-B',str(ROOT/'windows_entry.py'),'review','--port',str(port),'--review-out',str(output)],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        base='http://127.0.0.1:'+str(port)
        try:
            for _ in range(60):
                try:
                    with request.urlopen(base,timeout=1) as f:require(b'<canvas' in f.read(),'화면 누락')
                    break
                except OSError:
                    if proc.poll() is not None:raise ValueError(proc.stderr.read().decode(errors='replace'))
                    time.sleep(.1)
            else:raise ValueError('검수 서버가 응답하지 않습니다.')
            with request.urlopen(base+'/row?i=0') as f:d=json.load(f)
            with request.urlopen(base+'/classes') as f:require(tuple(json.load(f)[0])==CLASSES,'클래스 오류')
            with request.urlopen(base+'/photo?i=0') as f:require(hashlib.sha256(f.read()).hexdigest()==d['row']['sha256'],'사진 해시 오류')
            body={'i':0,'sha256':d['row']['sha256'],'objects':d['row']['objects'],'status':'excluded'}
            req=request.Request(base+'/save',data=json.dumps(body).encode(),headers={'Content-Type':'application/json','Origin':base})
            with request.urlopen(req) as f:require(f.read()==b'OK','검수 저장 실패')
            require(read(output)[body['sha256']]['status']=='excluded','검수 파일 누락')
            dump(ROOT/'evidence/windows_review_ui.json',{'records':d['count'],'http_served':True,'photo_hash_ok':True,'review_write':'isolated temporary file','classes':CLASSES})
            print('검수 HTTP·원본 사진 해시·격리된 결정 저장 통과')
        finally:proc.terminate();proc.wait(timeout=5)
if __name__=='__main__':main()
