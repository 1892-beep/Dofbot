"""공식/내부 시험을 명령 ID 단위로 집계한다. 연습과 시뮬은 제출 점수에서 제외."""
import argparse
from collections import defaultdict
from pathlib import Path
from contract import CLOSE, DEFAULT_BIN, ROOT, dump, read, require

def evaluate(entries):
    seen=set(); levels={k:[] for k in ('L2','L3','L4','L5','team60')};excluded=[]
    for tag,r in entries:
        level=tag['level'];key=r['command_id']
        require(level in levels and (level,key) not in seen,'중복 평가 시도');seen.add((level,key))
        if r.get('mode')!='physical_evaluation':
            excluded.append({'id':key,'reason':'모의/현장 연습'});continue
        steps=r['steps'];eligible=(r['elapsed_s']<=180 and not r['human_intervention'] and sum(max(0,len(s['attempts'])-1) for s in steps)<=1)
        task=r.get('plan',{}).get('steps',[])
        if level=='L3':eligible=eligible and r.get('language')=='model' and tag.get('unseen') is True and sum(s['count'] for s in task)==1
        if level=='L4':eligible=eligible and r.get('language')=='model' and tag.get('unseen') is True and sum(s['count'] for s in task)>=3 and len(task)>=2 and any(s['condition'] for s in task)
        if level in ('L2','team60'):eligible=eligible and len(steps)==1 and steps[0]['class'] in CLOSE and steps[0]['destination']==DEFAULT_BIN[steps[0]['class']]
        score=r['credit'] if eligible and r.get('status')=='passed' else 0
        levels[level].append({'id':key,'seconds':r['elapsed_s'],'credit':score,'reason':r.get('reason'),'trials':sum(len(s['attempts']) for s in steps),
            'steps':[{'class':s['class'],'object':s['id'],'credit':s['credit'] if eligible else 0,'status':s['status'],
                      'evidence':s['attempts']} for s in steps]})
    internal={}
    for c in CLOSE:
        obj=[r for r in levels['team60'] if r['steps'] and r['steps'][0]['class']==c]
        internal[c]={'success':sum(r['credit']>0 for r in obj),'attempted':len(obj),'target':10}
    success=sum(v['success'] for v in internal.values());attempted=sum(v['attempted'] for v in internal.values())
    overall={'success':success,'attempted':attempted,'success_rate':success/attempted if attempted else None,'target_attempts':60,'target_success_rate':.8}
    return {'levels':levels,'excluded':excluded,'internal_target':internal,'team_overall':overall,'official_L2_coverage':sorted(set(s['class'] for r in levels['L2'] for s in r['steps'])),
            'L3_commands':len(levels['L3']),'L4_commands':len(levels['L4']),'correct_unseen_commands_target_each':2}

def main():
    p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('--out',default=str(ROOT/'evidence/evaluation.json'));a=p.parse_args()
    base=Path(a.manifest).parent;dump(a.out,evaluate([(e,read(base/e['file'])) for e in read(a.manifest)]))
if __name__=='__main__':main()
