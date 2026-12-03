#!/bin/bash
# 모션 스테레오 결과 폴더의 3D 뷰어를 Jetson 모니터의 Chromium 으로 연다.
#   ./view.sh                 # out_pair (마지막 촬영)
#   ./view.sh runs/폴더이름    # 보관한 결과
# 2026-12-03 확인한 것:
#  - Jetson 의 Chromium 97 은 GPU 가속 경로에서 "Trace/breakpoint trap" 으로 죽는다 → --disable-gpu
#  - SSH 나 VS Code 원격 터미널에서는 DISPLAY 가 비어 있거나 X 포워딩(localhost:10.0)이라 같은 trap 이 난다
#    → 사용자 세션의 로컬 화면(:1, GDM Xauthority)으로 창을 띄운다. 창은 Jetson 모니터에 뜬다.
DIR="${1:-$(dirname "$0")/out_pair}"
PAGE="$DIR/web/index.html"
if [ ! -f "$PAGE" ]; then
  echo "뷰어 파일이 없습니다: $PAGE  (python3 stereo_capture.py --pair-only \"$DIR\" 로 만들 수 있습니다)" >&2
  exit 1
fi
URL="file://$(cd "$DIR/web" && pwd)/index.html"
case "$DISPLAY" in
  :[0-9]*) ;;                                   # 로컬 화면이면 그대로
  *)                                            # 비어 있거나 포워딩이면 로컬 세션 화면을 찾는다
    AUTH="/run/user/$(id -u)/gdm/Xauthority"
    [ -r "$AUTH" ] && export XAUTHORITY="$AUTH"
    for d in :1 :0; do
      if [ -S "/tmp/.X11-unix/X${d#:}" ] && DISPLAY=$d xdpyinfo >/dev/null 2>&1; then export DISPLAY=$d; break; fi
    done
    if [ -z "$DISPLAY" ]; then
      echo "Jetson 화면(X)을 찾지 못했습니다. 모니터가 연결된 세션에서 실행하거나 $PAGE 를 다른 PC 의 브라우저로 여세요." >&2
      exit 1
    fi
    echo "Jetson 모니터($DISPLAY)에 창을 띄웁니다." ;;
esac
exec chromium-browser --disable-gpu --new-window "$URL" >/dev/null 2>&1
