# dofbot_ai (Jetson 실행 폴더)

Jetson Nano에 연결된 Dofbot의 비전/제어 코드. 이 폴더가 Jetson의 실제 실행 위치다.
GitHub `1892-beep/Dofbot` 저장소의 **`jetson-dofbot_ai` 브랜치**로 추적한다 (`main`은 별도 구조의 과제 제출 코드).

## 폴더
- `week12_vision/` 데이터셋 점검·촬영·학습 내보내기·TensorRT 평가·카메라 실행 (README.txt, L1_PROGRESS.txt 참고)
- `yolo_v5n_*/` YOLOv5n 학습 결과. 메타(json/csv/classes.txt)만 추적하고 가중치(.pt/.onnx/.engine)는 추적하지 않음
- `bin/hwlock` 하드웨어 배타 락 래퍼 (아래)
- `tools/jetson-inference/` 외부 저장소 (중첩 git, 추적 제외)
- `joint_test.py`, `led_test.py` 단순 점검 스크립트

## 두 명 동시 개발 규칙
1. **코드는 git 브랜치로 나눈다.** 폴더 복사로 버전을 만들지 않는다.
   - 각자 `feature/<이름>-<주제>` 브랜치에서 작업하고 PR 또는 merge로 `jetson-dofbot_ai`에 합친다.
   - Jetson에서 직접 고친 것도 commit → push 한다. 원격 개발자는 PC에서 clone/pull 한다.
2. **실기기(팔·카메라)는 한 번에 한 명.** 하드웨어를 쓰는 명령은 반드시 `hwlock`으로 감싼다.
   ```bash
   hwlock status                                   # 누가 쓰고 있나
   hwlock run -- python3 -B week12_vision/run_camera.py --headless --seconds 30
   hwlock run --wait 300 --note "pose teach" -- python3 week12_vision/pose_teach.py
   hwlock shell --note "수동 점검"                  # 락 잡은 채 셸, exit 하면 해제
   ```
   - 락 파일 `/home/ubuntu/dofbot_coordination/hardware.lock`은 기존 `coordination.py`의 flock과 같은 파일이라 서로 호환된다.
   - 락이 잡혀 있으면 `hwlock status`에 보유자(user, pid, ssh 출발지, 명령)가 나온다. **강제 해제·락 파일 삭제 금지.**
   - 프로세스가 끝나거나 죽으면 OS가 자동 해제한다 (flock).
3. **Remote-SSH는 한 명만.** Jetson 메모리(4GB)가 빠듯하다. 다른 사람은 PC에서 편집 후 `git push` → Jetson에서 `git pull`, 또는 `rsync`/`ssh` 실행.
4. **데이터·모델은 git에 올리지 않는다.** `.gitignore`가 막는다. 필요하면 공유 드라이브로 전달한다.

## 안전
로봇팔 이동 규칙·주의사항은 `main` 브랜치의 `CLAUDE.md`를 따른다 (읽은 직후 같은 서보에 쓰지 않기, `--execute` 없이는 움직이지 않기 등).
