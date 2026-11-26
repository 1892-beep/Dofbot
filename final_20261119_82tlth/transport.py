"""Windows 언어 계획과 Jetson 대기열. 명령을 제출해도 모터는 시작하지 않는다."""
import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler
from local_http import LoopbackServer
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid
from contract import ROOT, dump, read, require
from language import make, enrich
REMOTE='/home/ubuntu/src/final_20261119_82tlth/project.py'

def remote(action,msg=None):
    require(action in ('scene','enqueue'),'SSH 명령 오류')
    data=json.dumps(msg,ensure_ascii=True).encode() if msg else b''
    r=subprocess.run(['ssh','-o','BatchMode=yes','jetson','python3 -B '+REMOTE+' '+action],input=data,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=40)
    if r.returncode:raise ValueError(r.stderr.decode('utf8','replace')[-600:])
    return json.loads(r.stdout.decode('utf8'))

def serve():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                require(self.path=='/enrich','경로 오류');n=int(self.headers['Content-Length']);require(0<n<3000000,'사진 크기 오류')
                data=json.loads(self.rfile.read(n).decode())
                with tempfile.TemporaryDirectory() as tmp:
                    p=Path(tmp)/'capture.jpg';p.write_bytes(base64.b64decode(data['jpeg'],validate=True))
                    result=enrich(data['scene'],p)
                body=json.dumps(result).encode();self.send_response(200)
            except (KeyError,TypeError,ValueError,OSError):
                body=b'visual evidence unavailable';self.send_response(422)
            self.end_headers();self.wfile.write(body)
        def log_message(self,*_):pass
    LoopbackServer(('127.0.0.1',18765),Handler).serve_forever()

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('plan','resend','scene','vlm'));p.add_argument('--text');p.add_argument('--out',type=Path);p.add_argument('--mock');a=p.parse_args()
    if a.action=='vlm':return serve()
    if a.action=='resend':require(a.out and a.out.is_file(),'저장된 원본 명령 필요');print(remote('enqueue',read(a.out)));return
    s=remote('scene')
    if a.action=='scene':dump(a.out or ROOT/'exchange/live_scene.json',s);return
    require(a.text and a.out and not a.out.exists(),'한국어 지시와 새 명령 파일 필요')
    plan=make(a.text,s,read(a.mock) if a.mock else None)
    msg={'command_id':uuid.uuid4().hex,'scene_id':s['scene_id'],'instruction':a.text,'language':'mock' if a.mock else 'model','plan':plan}
    dump(a.out,msg)
    if plan['action']!='plan':print(plan['message']);return
    print(remote('enqueue',msg))
if __name__=='__main__':main()
