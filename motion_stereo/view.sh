#!/bin/bash
# 모션 스테레오 결과 폴더의 3D 뷰어를 Jetson Chromium 으로 연다.
# Jetson 의 Chromium 97 은 GPU 가속 경로에서 "Trace/breakpoint trap" 으로 죽으므로(2026-12-03) --disable-gpu 로 연다.
#   ./view.sh                 # out_pair (마지막 촬영)
#   ./view.sh runs/폴더이름    # 보관한 결과
DIR="${1:-$(dirname "$0")/out_pair}"
PAGE="$DIR/web/index.html"
if [ ! -f "$PAGE" ]; then
  echo "뷰어 파일이 없습니다: $PAGE  (python3 stereo_capture.py --pair-only \"$DIR\" 로 만들 수 있습니다)" >&2
  exit 1
fi
exec chromium-browser --disable-gpu --new-window "file://$(cd "$DIR/web" && pwd)/index.html" >/dev/null 2>&1
