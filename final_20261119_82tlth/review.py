"""Windows 로컬 브라우저 사진/박스 검수. 입력 원본과 검수 결과를 따로 저장한다."""
from http.server import BaseHTTPRequestHandler
from local_http import LoopbackServer
from urllib.parse import urlsplit, parse_qs
import argparse, json
from contract import ROOT, CLASSES, SUBTYPES, dump, read, require, filehash, validate_boxes

PAGE="""<!doctype html><meta charset="utf-8"><title>DOFBOT 사진 검수</title>
<style>body{font:16px system-ui;margin:24px;max-width:960px}canvas{display:block;max-width:100%;touch-action:none;border:1px solid #999}button,select,input{font:inherit;margin:4px}output{display:block;margin:10px 0}</style>
<h1>사진과 라벨 검수</h1><p>그림에서 두 모서리를 드래그해 박스를 추가하세요. 박스를 클릭하면 선택됩니다. 정상 비타500은 뚜껑과 라벨을 모두 확인하세요. 불량은 물체당 박스 하나입니다.</p>
<button id="prev">이전</button><input id="idx" type="number" min="1" value="1"><button id="go">이동</button><button id="next">다음</button><output id="info"></output>
<canvas id="cv"></canvas><select id="cls"></select><select id="sub"></select><button id="change">선택 박스 수정</button><button id="del">선택 박스 삭제</button><br>
<button id="approve">검수 승인 및 저장</button><button id="exclude">사용 제외 및 저장</button><output id="msg"></output>
<script>
const el=id=>document.getElementById(id), c=el('cv'),ctx=c.getContext('2d'),img=new Image();
let r,i=0,selected=-1,start,items=[],size=0;
function opt(id,s){let o=document.createElement('option');o.value=s;o.textContent=s||'정상';el(id).append(o)}
function draw(){if(!r||!img.complete)return;ctx.drawImage(img,0,0,c.width,c.height);items.forEach((o,j)=>{let [x,y,u,v]=o.box;ctx.strokeStyle=j===selected?'#f80':'#4f8';ctx.lineWidth=2;ctx.strokeRect(x,y,u-x,v-y);ctx.fillStyle='#000';ctx.fillRect(x,y,150,17);ctx.fillStyle='white';ctx.font='13px sans-serif';ctx.fillText(o.class+' '+o.subtype,x+2,y+13)})}
async function load(n){let resp=await fetch('/row?i='+n);if(!resp.ok)return;let data=await resp.json();r=data.row;i=n;size=data.count;selected=-1;items=r.objects;el('idx').value=i+1;el('info').textContent=(i+1)+' / '+size+' · '+r.source+' · '+(data.status||'검수 대기');el('msg').textContent='';c.width=r.size[0];c.height=r.size[1];img.onload=draw;img.src='/photo?i='+i}
function xy(e){let b=c.getBoundingClientRect();return [Math.max(0,Math.min(c.width,Math.round((e.clientX-b.left)*c.width/b.width))),Math.max(0,Math.min(c.height,Math.round((e.clientY-b.top)*c.height/b.height)))]}
function tags(){return {class:el('cls').value,subtype:el('cls').value==='defect'?el('sub').value:''}}
c.onpointerdown=e=>{start=xy(e);c.setPointerCapture(e.pointerId)};
c.onpointerup=e=>{if(!start)return;let [x,y]=start,[u,v]=xy(e);start=null;if(Math.abs(u-x)>3&&Math.abs(v-y)>3){items.push(Object.assign(tags(),{box:[Math.min(x,u),Math.min(y,v),Math.max(x,u),Math.max(y,v)]}));selected=items.length-1}else{selected=items.findIndex(o=>x>=o.box[0]&&x<=o.box[2]&&y>=o.box[1]&&y<=o.box[3]);if(selected>=0){el('cls').value=items[selected].class;el('sub').value=items[selected].subtype||''}}draw()};
el('change').onclick=()=>{if(selected>=0){Object.assign(items[selected],tags());draw()}};el('del').onclick=()=>{if(selected>=0){items.splice(selected,1);selected=-1;draw()}};
async function save(status){let x=await fetch('/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({i,sha256:r.sha256,objects:items,status})});if(!x.ok){el('msg').textContent=await x.text();return}el('msg').textContent='저장했습니다.';if(i+1<size)await load(i+1)}
el('approve').onclick=()=>save('approved');el('exclude').onclick=()=>save('excluded');el('prev').onclick=()=>load(Math.max(0,i-1));el('next').onclick=()=>load(Math.min(size-1,i+1));el('go').onclick=()=>load(Number(el('idx').value)-1);
fetch('/classes').then(x=>x.json()).then(x=>{x[0].forEach(v=>opt('cls',v));['',...x[1]].forEach(v=>opt('sub',v));load(0)});
</script>"""

def main():
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8765)
    p.add_argument('--catalog',type=Path,default=ROOT/'inputs/catalog.json')
    p.add_argument('--review-out',type=Path,default=ROOT/'inputs/human_review.json');a=p.parse_args()
    rows=read(a.catalog);dest=a.review_out
    decisions=read(dest) if dest.exists() else {}
    class Handler(BaseHTTPRequestHandler):
        def reply(self,kind,data,code=200):
            self.send_response(code);self.send_header('Content-Type',kind);self.end_headers();self.wfile.write(data)
        def do_GET(self):
            url=urlsplit(self.path)
            if url.path=='/':return self.reply('text/html; charset=utf-8',PAGE.encode())
            if url.path=='/classes':return self.reply('application/json',json.dumps([CLASSES,list(SUBTYPES)]).encode())
            try:
                i=int(parse_qs(url.query)['i'][0]);require(0<=i<len(rows),'index')
                r=rows[i]
                if url.path=='/photo':return self.reply('image/jpeg',Path(r['path']).read_bytes())
                require(url.path=='/row','path');edit=decisions.get(r['sha256'],{})
                public={k:r[k] for k in ('source','sha256','size','objects')};public.update(objects=edit.get('objects',r['objects']))
                self.reply('application/json',json.dumps(dict(row=public,status=edit.get('status'),count=len(rows))).encode())
            except (ValueError,KeyError,IndexError,OSError) as e:self.reply('text/plain',str(e).encode(),404)
        def do_POST(self):
            try:
                require(self.path=='/save' and self.headers.get('Origin') in (None,'http://127.0.0.1:'+str(a.port)),'origin')
                length=int(self.headers['Content-Length']);require(0<length<200000,'length')
                d=json.loads(self.rfile.read(length));require(type(d['i']) is int and 0<=d['i']<len(rows),'index')
                r=rows[d['i']];require(d['sha256']==r['sha256']==filehash(r['path']),'원본 불일치')
                require(d['status'] in ('approved','excluded'),'검수 상태 오류')
                if d['status']=='approved':validate_boxes(d['objects'],r['size'],True)
                decisions[r['sha256']]={'status':d['status'],'objects':d['objects']};dump(dest,decisions)
                self.reply('text/plain',b'OK')
            except (ValueError,KeyError,TypeError,OSError) as e:self.reply('text/plain; charset=utf-8',str(e).encode(),400)
    print('http://127.0.0.1:'+str(a.port),flush=True)
    LoopbackServer(('127.0.0.1',a.port),Handler).serve_forever()
if __name__=='__main__':main()
