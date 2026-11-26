#!/bin/bash
# stop running arm_motion.py, then hold current position
pkill -INT -f "arm_motion.py home"
for i in $(seq 1 20); do pgrep -f "arm_motion.py home" >/dev/null || break; sleep 0.05; done
pkill -KILL -f "arm_motion.py home"
python3 /home/ubuntu/src/demo/hold_now.py
tail -n 5 /tmp/arm_home.log
