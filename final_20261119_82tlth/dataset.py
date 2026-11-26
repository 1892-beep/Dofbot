"""원본을 읽어 검수 목록과 데이터 묶음을 만든다. Python 표준 라이브러리만 사용."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET
from contract import ROOT, CLASSES, SUBTYPES, require, read, dump, filehash, digest, validate_boxes

def objects(items):
    out=[]
    for o in items:
        c=o.get('class_name',o.get('name'))
        if 'class_id' in o:
            require(type(o['class_id']) is int and CLASSES.index(c)==o['class_id'],'라벨 이름/숫자 불일치')
        out.append({'class':c,'subtype':(o.get('subtype') or '') if c=='defect' else '',
                    'box':o.get('bbox',o.get('box'))})
    return out

def collect(week, incoming=()):
    pilot=week/'codex_week12_20261116_aooc4w11/experiments/pilot50/bundle/dataset'
    add=week/'add206_uniform_20261117/kit_original/DOFBOT_Add206_TrainingKit'
    public=week/'publicdata_20261117/DOFBOT_PublicData_Kit'
    sources=read(public/'SOURCES.json')
    partial=read(week/'add206_uniform_20261117/DOFBOT_Add206_review_assistant_partial.json')
    edits={v['id']:v for v in partial['images'] if v['status']=='approved'}
    rows=[]; rejected=[]; duplicates=[]; hashes={}; pixels={}
    def insert(key, source, image, xml, raw, bits, group, session, split, external=None):
        expected=raw.get('sha256',raw.get('image_sha256'))
        try:
            actual=filehash(image)
            require(actual==expected,'사진 SHA 불일치')
            if actual in hashes or (raw.get('pixel_sha256') and raw['pixel_sha256'] in pixels):
                duplicates.append(str(image)); return
            size=[raw['width'],raw['height']]
            if xml is not None:
                tree=ET.parse(str(xml)).getroot()
                require([int(tree.findtext('size/'+s)) for s in ('width','height')]==size,'XML 크기 불일치')
                source_names=[o.findtext('name') for o in tree.findall('object')]
                if key not in edits:
                    require(Counter(source_names)==Counter(o['class'] for o in bits),'XML 클래스 불일치')
            validate_boxes(bits,size)
            require(group and session,'촬영 그룹 누락')
            row={'id':key,'source':source,'path':str(image.resolve()),'sha256':actual,'size':size,
                 'group':group,'session':session,'split':split,'objects':bits,'external':external,
                 'approved':False,'has_annotation':xml is not None, 'dofbot':source in ('pilot','capture')}
            rows.append(row); hashes[actual]=key
            if raw.get('pixel_sha256'): pixels[raw['pixel_sha256']]=key
        except (ValueError,KeyError,OSError,ET.ParseError) as e:
            rejected.append({'id':key,'reason':str(e)})
    for p in (pilot,add,public):
        require(tuple((p/'labels.txt').read_text(encoding='utf-8-sig').split())==CLASSES,'잘못된 클래스 순서 '+str(p))
        if (p/'model_labels.txt').exists():
            require(tuple((p/'model_labels.txt').read_text(encoding='utf-8-sig').split())==('BACKGROUND',)+CLASSES,'SSD 숫자 ID와 클래스표 불일치')
    pm=read(pilot/'metadata.json')
    for key,r in pm['images'].items():
        insert(key,'pilot',pilot/'JPEGImages'/(key+'.jpg'),pilot/'Annotations'/(key+'.xml'),r,objects(r['objects']),
               r['scene_group'],r['source_record']['session_id'],r['split'])
    for src,p,xml_dir in [('add206',add,'draft_annotations'),('public',public,'Annotations')]:
        inv=read(p/'inventory.json')
        for r in inv['images']:
            key=r['id']; ext=sources[r['source']] if src=='public' else None
            if ext: require(ext['license'] in ('CC BY 4.0','Public Domain') and ext['url'],'출처 또는 이용조건 미확인')
            edit=edits.get(key)
            if edit: require(edit['source_sha256']==r['sha256'],'검수본 사진 불일치')
            obs=objects((edit or r)['objects'])
            insert(key,src,p/r['image'],p/xml_dir/(key+'.xml'),r,obs,r['group_id'],
                   r.get('batch_id','external:'+str(r.get('source'))),'train',ext)
    for p in incoming:
        session=read(p/'session.json') if (p/'session.json').exists() else {}
        assigned=session.get('evaluation_split','unassigned')
        require(assigned in ('unassigned','train','val','test'),'촬영 세션 split 오류')
        for line in (p/'records.jsonl').read_text(encoding='utf8').splitlines():
            r=json.loads(line); image=(p/r['file']).resolve()
            require(p.resolve() in image.parents,'원본 폴더 밖 사진')
            # capture UI의 물체 선택은 박스 라벨이 아니다.
            insert(r['image_id'],'capture',image,None,r,[],r['session_id']+':'+r['scene_group'],r['session_id'],assigned)
    return rows, {'invalid':rejected,'same_bytes_or_pixels':duplicates,
                  'source_copy_count_add206':read(add/'inventory.json')['excluded_exact_duplicate_copies'],
                  'historical_excluded':read(week/'codex_week12_20261116_aooc4w11/config/dataset_catalog.json')['excluded_photos'],
                  'review_inputs':{'assistant_partial':len(partial['images']),'human_export_found_in_inputs':False},
                  'sources':sources,'wood_stained':'실물 미준비',
                  'class_ids':{c:{'yolo':i,'legacy_ssd':i+1} for i,c in enumerate(CLASSES)}}

def reviewed(rows, decisions):
    result=[]; lookup={r['sha256'] for r in rows}
    require(set(decisions)<=lookup,'원본 사진과 맞지 않는 검수 기록')
    for row in rows:
        r=dict(row); edit=decisions.get(r['sha256'])
        if edit:
            require(edit.get('status') in ('approved','excluded'),'검수 상태 오류')
            if edit['status']=='excluded': continue
            r.update(objects=validate_boxes(edit['objects'],r['size'],True),approved=True)
        result.append(r)
    return result

def stats(rows):
    def counts(group):
        photos=Counter(); boxes=Counter()
        for r in group:
            labels=[o['class'] for o in r['objects']]
            photos.update(set(labels)); boxes.update(labels)
        return {c:{'photos':photos[c],'boxes':boxes[c],'short_to_50':max(0,50-photos[c])} for c in CLASSES}
    return {'total_unique':len(rows),'approved':sum(r['approved'] for r in rows),
            'missing_box_annotation':sum(not r['has_annotation'] and not r['approved'] for r in rows),
            'empty_annotated':sum(not r['objects'] and r['has_annotation'] for r in rows),
            'by_source':{s:counts([r for r in rows if r['source']==s]) for s in sorted(set(r['source'] for r in rows))},
            'approved_counts':counts([r for r in rows if r['approved']]),'candidate_counts':counts(rows)}

def allocate(rows):
    # 기존 장면 단위 개발 split을 보존하고, 새 카메라 세션 전체를 같은 split에 배정한다.
    pinned={}; assignments={}
    for r in rows:
        split=r['split']
        if split not in ('train','val','test'): continue
        key=(r['source'],r['group'])
        require(key not in pinned or pinned[key]==split,'동일 그룹 split 충돌')
        pinned[key]=split
    for r in rows:
        key=(r['source'],r['group']); split=pinned.get(key)
        if not split and r['split'] in ('background','diagnostic','background_diagnostic'): split='diagnostic'
        if not split:
            n=int(digest(r['session'])[:8],16)%10
            split='train' if n<8 else ('val' if n==8 else 'test')
        assignments[r['id']]=split
    train_sessions={r['session'] for r in rows if assignments[r['id']] in ('train','val')}
    for r in rows:
        if assignments[r['id']]=='test':
            require(r['dofbot'] and r['session'] not in train_sessions,'독립 DOFBOT test 세션이 아님')
    return assignments

def pack(rows, destination, smoke, sources):
    rows=[r for r in rows if (r['source']=='pilot' if smoke else r['approved'])]
    require(rows,'승인된 사진이 없습니다. Windows 검수에서 저장하세요.')
    sets=allocate(rows)
    rows=[r for r in rows if sets[r['id']]!='diagnostic']
    counts={s:sorted(set(o['class'] for r in rows if sets[r['id']]==s for o in r['objects'])) for s in ('train','val','test')}
    require(all(set(counts[s])==set(CLASSES) for s in ('train','val')),'train/val에 7종 승인 자료가 필요합니다')
    if not smoke: require(set(counts['test'])==set(CLASSES),'독립 실물 test의 7종 검수가 필요합니다')
    meta=[]; dest=Path(destination); dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.partial')
    with zipfile.ZipFile(str(tmp),'w',zipfile.ZIP_DEFLATED) as z:
        for r in rows:
            split=sets[r['id']]; stem=r['sha256']; w,h=r['size']; lines=[]
            for o in r['objects']:
                x,y,u,v=o['box']
                lines.append('{} {:.8f} {:.8f} {:.8f} {:.8f}'.format(CLASSES.index(o['class']),(u+x)/(2*w),(v+y)/(2*h),(u-x)/w,(v-y)/h))
            require(filehash(r['path'])==stem,'묶기 전 사진 변경')
            z.write(r['path'],'images/{}/{}.jpg'.format(split,stem))
            z.writestr('labels/{}/{}.txt'.format(split,stem),'\n'.join(lines)+'\n' if lines else '')
            meta.append(dict({k:v for k,v in r.items() if k!='path'},split=split))
        z.writestr('classes.json',json.dumps(CLASSES))
        z.writestr('metadata.json',json.dumps({'mode':'smoke' if smoke else 'reviewed','records':meta,'attribution':sources},ensure_ascii=False))
        z.writestr('data.yaml','path: /content/dofbot_data\ntrain: images/train\nval: images/val\n'+('' if smoke else 'test: images/test\n')+'nc: 7\nnames: '+json.dumps(CLASSES)+'\n')
    tmp.replace(dest)
    return {'file':dest.name,'sha256':filehash(dest),'counts':dict(Counter(sets[r['id']] for r in rows)),'mode':'smoke' if smoke else 'reviewed'}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--week',type=Path,default=ROOT.parent/'week12_results')
    p.add_argument('--incoming',type=Path,action='append',default=[]); p.add_argument('--pack',choices=('smoke','reviewed'))
    p.add_argument('--review',type=Path,default=ROOT/'inputs/human_review.json'); a=p.parse_args()
    rows,detail=collect(a.week,a.incoming)
    current=reviewed(rows,read(a.review) if a.review.exists() else {})
    dump(ROOT/'inputs/catalog.json',rows)
    detail.update(stats(current)); detail['unreviewed']=sum(not r['approved'] for r in current)
    dump(ROOT/'evidence/data_audit.json',detail)
    print(json.dumps({k:detail[k] for k in ('total_unique','unreviewed','missing_box_annotation','approved_counts')}))
    if a.pack: print(pack(current,ROOT/'exchange'/('dataset_'+a.pack+'.zip'),a.pack=='smoke',detail['sources']))
if __name__=='__main__': main()
