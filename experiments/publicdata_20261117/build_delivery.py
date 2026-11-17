"""Build one upload ZIP and a separate Colab notebook; originals are read only."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def cell(kind, text):
    result = {'cell_type': kind, 'metadata': {}, 'source': text.strip().splitlines(True)}
    if kind == 'code':
        result.update(execution_count=None, outputs=[])
    return result


def build():
    source = ROOT.parent / 'add206_uniform_20261117'
    files = {'DOFBOT_Add206_Uniform_Package.zip': source / 'DOFBOT_Add206_Uniform_Package.zip',
             'DOFBOT_PublicData_Kit.zip': ROOT.parent / 'DOFBOT_PublicData_Kit.zip',
             'tools/public_workflow.py': ROOT / 'tools/public_workflow.py',
             'tools/merge_public.py': ROOT / 'tools/merge_public.py'}
    manifest = {'schema': 'dofbot_public_colab_v1', 'human_review_completed': False,
                'files': {name: sha(p) for name, p in files.items()}}
    archive = ROOT / 'DOFBOT_PublicData_Colab_Package.zip'
    if archive.exists():
        history = ROOT / 'backups/delivery_versions'
        history.mkdir(parents=True, exist_ok=True)
        saved = history / (sha(archive) + '.zip')
        if not saved.exists():
            shutil.copy2(str(archive), str(saved))
    with zipfile.ZipFile(str(archive), 'w', zipfile.ZIP_STORED) as z:
        for name, p in files.items():
            z.write(str(p), name)
        z.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2))
    digest = sha(archive)
    # Preserve notebook provenance from the current Add206 DRAFT notebook.
    previous = json.loads((source / 'DOFBOT_Add206_Uniform_DRAFT.ipynb').read_text(encoding='utf-8'))
    cells = [cell('markdown', '''
# DOFBOT 공개 자료 추가 · DRAFT 시험 학습

기존 SSD-MobileNet v1 / 300×300 / BACKGROUND + 7클래스 / **uniform · seed 42 · 40 epochs**를 유지합니다.
직접 촬영 baseline과 공개 자료 추가 실험을 별도 폴더에서 실행해 **같은 개발 검증 10장**의 실제 AP·mAP를 비교합니다.
공개 원본은 2,162장, 이 키트의 선별본은 1,145장 / 1,613개 박스입니다. 실제 병합 수는 중복 제거 후 출력합니다.

**사용자 미검수 초안입니다. 독립 test는 0장이고 최종 8:1:1 구성이 아닙니다.**
기존 사진·라벨·검증/시험 목록을 보존합니다. 지우개·불량 병·불량 탁구공의 직접 촬영 자료도 유지합니다.
'''), cell('markdown', '''
## 1. GPU 런타임 선택 후 파일 하나 업로드

Colab에서 `런타임 → 런타임 유형 변경 → GPU`를 선택하세요. 아래 셀에서
**DOFBOT_PublicData_Colab_Package.zip 하나만** 올립니다. 기존 데이터 ZIP과 공개 키트가 안에 들어 있습니다.
검수 JSON은 필요하지 않으며 승인 상태를 만들어 내지 않습니다. 패키지를 자동 설치하거나 업그레이드하지 않습니다.
'''), cell('code', '''
from pathlib import Path
import hashlib, json, os, stat, subprocess, sys, tempfile, zipfile
from google.colab import files

SAMPLING_MODE, SEED, EPOCHS = 'uniform', 42, 40
SESSION = Path(tempfile.mkdtemp(prefix='dofbot_public_draft_', dir='/content'))
INCOMING = SESSION / 'incoming'
INCOMING.mkdir()
os.chdir(INCOMING)
print('DOFBOT_PublicData_Colab_Package.zip 하나를 선택하세요.')
uploaded = files.upload()
required = 'DOFBOT_PublicData_Colab_Package.zip'
if required not in uploaded:
    raise RuntimeError('필수 파일: ' + required)
archive = INCOMING / required
def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()
if file_sha(archive) != '__PACKAGE_SHA__':
    raise RuntimeError('꾸러미 버전/해시가 다릅니다. 함께 제공된 ZIP을 올리세요.')
PACKAGE = SESSION / 'package'
with zipfile.ZipFile(archive) as z:
    seen = set()
    if sum(i.file_size for i in z.infolist()) > 1024**3:
        raise RuntimeError('ZIP 크기 제한 초과')
    for i in z.infolist():
        name = i.filename.replace('\\\\', '/')
        target = (PACKAGE / name).resolve()
        if PACKAGE.resolve() not in target.parents or ':' in name or stat.S_ISLNK(i.external_attr >> 16):
            raise RuntimeError('안전하지 않은 ZIP 경로')
        if str(target).lower() in seen:
            raise RuntimeError('중복 ZIP 경로')
        seen.add(str(target).lower())
    if z.testzip() is not None:
        raise RuntimeError('ZIP CRC 오류')
    z.extractall(PACKAGE)
for relative, digest in json.loads((PACKAGE/'manifest.json').read_text())['files'].items():
    if file_sha(PACKAGE/relative) != digest:
        raise RuntimeError('파일 해시 불일치: ' + relative)
WORK = SESSION / 'experiment'
PUBLIC_TOOL = PACKAGE / 'tools/public_workflow.py'
print('업로드 확인 완료:', SESSION)
'''.replace('__PACKAGE_SHA__', digest)), cell('markdown', '''
## 2. 직접 촬영 자료 준비 → 공개 자료를 train에만 병합

기존 Add206 DRAFT 준비 절차를 그대로 실행한 뒤, 그 절차가 만든 `WORK/baseline/dataset`을 BASE_DATASET으로 사용합니다.
별도 `WORK/public/dataset`에만 공개 사진을 추가합니다. train/val/test를 다시 무작위 분할하지 않습니다.
원래 공개 출처의 valid/test는 이 실험의 보조 train 출처로만 기록됩니다.

바이트·디코딩 픽셀 중복, 클래스 순서, 박스와 이미지, 원본 파일 보존, 원본 COCO 대상 박스 누락,
학습과 검증·시험의 유사 장면 후보를 검사합니다. 제공자가 처음부터 빠뜨린 물체는 자동 검사만으로 확정할 수 없습니다.
'''), cell('code', '''
subprocess.run([sys.executable, '-B', str(PUBLIC_TOOL), 'prepare',
                '--package', str(PACKAGE), '--work', str(WORK)], check=True)
BASELINE_WORK = WORK / 'baseline'
PUBLIC_WORK = WORK / 'public'
BASE_DATASET = BASELINE_WORK / 'dataset'
PUBLIC_MERGED_DATASET = PUBLIC_WORK / 'dataset'
BASELINE_PACKAGE = WORK / 'baseline_package'
summary = json.loads((WORK/'preparation_summary.json').read_text())
print(json.dumps(summary, ensure_ascii=False, indent=2))
print('라벨 상태: 사용자 미검수 초안. GPU 학습은 아직 실행하지 않았습니다.')
'''), cell('markdown', '''
## 3. 출처·클래스 비중과 유사 장면 후보 확인

모든 학습 사진을 epoch당 한 번씩 사용합니다. 복사본 가중치나 공개 사진 수 조절을 적용하지 않습니다.
검증·시험과 비슷한 사진은 후보로 표시하며, filename family나 후보 0건이 촬영 세션 독립성을 증명하지는 않습니다.
`ANNOTATION_REVIEW.html`에는 공개 사진 전체의 박스를 표시합니다. `plasticcup`는 대상 밖 배경이며,
지우개 및 불량 병·공은 기존 직접 촬영 자료에서 계속 학습합니다.
'''), cell('code', '''
shares = json.loads((PUBLIC_WORK/'audit/training_shares.json').read_text())
print('출처별 학습 사진 / epoch 비중')
for name, count in shares['source_images'].items():
    print(name, count, '{:.2%}'.format(shares['source_fraction_per_epoch'][name]))
print('\\n클래스별 포함 사진 / 박스 / 추출당 등장 비율')
for name in ['battery','wood_cube','eraser','vita500','pingpong_ball','paper_cup','defect']:
    print(name, shares['class_image_counts']['train'][name], shares['class_object_counts']['train'][name],
          '{:.2%}'.format(shares['class_presence_per_draw'][name]))
near = json.loads((PUBLIC_WORK/'audit/near_duplicate_audit.json').read_text())
print('유사 장면 후보:', near['candidate_count'], '(독립성 확정 아님)')
print('라벨 확인 자료:', PUBLIC_WORK/'audit/ANNOTATION_REVIEW.html')
print('유사 장면 자료:', PUBLIC_WORK/'audit/NEAR_DUPLICATES.html')
print('아래 마지막 셀은 학습 전에도 실행하여 확인 자료를 내려받을 수 있습니다.')
'''), cell('markdown', '''
## 4. 기존 PyTorch 환경과 실제 GPU·로더 확인

두 데이터셋의 실제 DataLoader와 forward/loss를 검사합니다. optimizer 업데이트는 하지 않습니다.
원본 코드의 `is_test=True`는 **val.txt**를 읽고, 최고 epoch 선택에도 개발 검증만 사용합니다.
필요 모듈은 기존 노트북과 같은 torch, torchvision, numpy, Pillow, OpenCV, tensorboard, pandas입니다.
누락/호환성 오류가 나면 기록하고 중단합니다. 자동 설치나 버전 변경은 없습니다.
'''), cell('code', '''
for role in ['baseline', 'public']:
    subprocess.run([sys.executable, '-B', str(BASELINE_PACKAGE/'tools/check_runtime.py'),
                    '--work', str(WORK/role)], check=True)
    result = json.loads((WORK/role/'runtime_check.json').read_text())
    print(role, result)
'''), cell('markdown', '''
## 5. 공개 자료 추가 전 baseline 학습 · 40 epochs

직접 촬영 244장으로 학습합니다. 기존 NVIDIA SSD 사전학습 가중치에서 seed 42로 시작합니다.
기존 baseline 파일과 과거 결과를 덮어쓰지 않으며, 같은 Colab 환경에서 비교용 실행을 새로 만듭니다.
기존 동일 조건의 완료 결과를 재사용하려면 검증 이미지/라벨·소스·초기 가중치·환경의 일치 확인이 먼저 필요합니다.
'''), cell('code', '''
subprocess.run([sys.executable, '-B', str(BASELINE_PACKAGE/'tools/workflow.py'),
                'train', '--work', str(BASELINE_WORK)], check=True)
baseline_evaluation = json.loads((BASELINE_WORK/'uniform_run/selected_validation/evaluation.json').read_text())
print('실제 baseline 개발 검증:', baseline_evaluation)
'''), cell('markdown', '''
## 6. 공개 자료 추가 학습 · 40 epochs

동일한 사전학습 가중치, seed, optimizer와 학습률로 별도 학습합니다. baseline 학습 종료 가중치에서 이어 학습하지 않습니다.
양쪽 모두 uniform/40 epochs이므로 사진이 많은 공개 실험은 총 optimizer 업데이트가 더 많습니다.
같은 연산량 비교는 별도의 후속 실험입니다. 공개 자료량·가중치 조절은 실제 검증 오류를 본 뒤 분리합니다.
'''), cell('code', '''
subprocess.run([sys.executable, '-B', str(BASELINE_PACKAGE/'tools/workflow.py'),
                'train', '--work', str(PUBLIC_WORK)], check=True)
public_evaluation = json.loads((PUBLIC_WORK/'uniform_run/selected_validation/evaluation.json').read_text())
print('실제 공개 추가 개발 검증:', public_evaluation)
'''), cell('markdown', '''
## 7. 같은 개발 검증셋의 실제 AP·mAP 비교

두 실험이 모두 완료된 경우에만 비교합니다. 검증 이미지·라벨 바이트, 클래스 순서, seed/설정,
초기 가중치, 환경, 실제 선택 checkpoint와 평가 근거를 대조합니다. 추정 mAP는 생성하지 않습니다.
VOC2007 11점 AP, IoU > 0.5, 7개 전경 클래스 평균을 유지합니다. 독립 시험 성능이 아닙니다.
'''), cell('code', '''
subprocess.run([sys.executable, '-B', str(PUBLIC_TOOL), 'compare', '--work', str(WORK)], check=True)
comparison = json.loads((WORK/'public_comparison.json').read_text())
print('클래스          baseline AP   공개 추가 AP   차이')
for row in comparison['per_class']:
    print('{:<14} {:.4f}        {:.4f}        {:+.4f}'.format(row['class'],row['baseline_AP'],row['public_AP'],row['delta']))
print('mAP50          {:.4f}        {:.4f}        {:+.4f}'.format(comparison['baseline_mAP50'],comparison['public_mAP50'],comparison['mAP50_delta']))
print('사용자 미검수 라벨의 개발 검증 결과입니다. 독립 시험 / 최종 8:1:1은 별도입니다.')
'''), cell('markdown', '''
## 8. 결과·진단·라벨 확인 자료 내려받기

데이터 준비 후에는 학습 전이나 실패한 상태에서도 이 셀을 실행할 수 있습니다.
학습 후 다시 저장하려면 기존 ZIP 이름을 바꿔 보관하거나 새 세션에서 실행하세요. 기존 출력 덮어쓰기는 거부합니다.
ZIP을 PC에서 풀고 `public/audit/ANNOTATION_REVIEW.html`, `public/audit/NEAR_DUPLICATES.html`을 여세요.
선택·마지막 모델, 실제 AP 근거, 오류 HTML, 데이터·출처·라벨 상태·실행 로그를 보관합니다.
'''), cell('code', '''
subprocess.run([sys.executable, '-B', str(PUBLIC_TOOL), 'export', '--work', str(WORK)], check=True)
files.download(str(WORK/'DOFBOT_PublicData_results.zip'))
''')]
    notebook = {'cells': cells, 'metadata': previous['metadata'], 'nbformat': 4, 'nbformat_minor': 4}
    notebook['metadata']['public_data_provenance'] = {'source_notebook': 'DOFBOT_Add206_Uniform_DRAFT.ipynb',
        'source_sha256': sha(source/'DOFBOT_Add206_Uniform_DRAFT.ipynb'), 'package_sha256': digest}
    path = ROOT / 'DOFBOT_PublicData_DRAFT.ipynb'
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (ROOT / 'DELIVERY_HASHES.json').write_text(json.dumps({p.name: sha(p) for p in (archive, path)}, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'notebook': path.name, 'upload': archive.name, 'zip_bytes': archive.stat().st_size,
                      'zip_sha256': digest}, indent=2))


if __name__ == '__main__':
    build()
