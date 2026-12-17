#!/bin/bash
# run_batch.sh — mseed26 全批：4 认证点 × seed{1..4}（noise=0.05 协议，新增种子），
# 5 并发一波（16 核机，numpy pocketfft 单线程/进程）。行文件幂等（已存在即 SKIP），
# 重跑安全。日志 batch.log；逐 run 行文件 rows/。
cd "$(dirname "$0")"
PY=/c/Users/email/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/python/python.exe
PAIRS="c0:1 c0:2 c0:3 c0:4 c0p5:1 c0p5:2 c0p5:3 c0p5:4 c1:1 c1:2 c1:3 c1:4 c2:1 c2:2 c2:3 c2:4"
# 注：c0:1＝管线自校验位（与 num/spiralsea/results_c0sense.csv seed1 同 rng 定义，
# 期望 H0=0.166789 / t_cross≈284.5 / tail_slope≈-7.78e-3，交账如实报偏差）
i=0
for pair in $PAIRS; do
  p=${pair%:*}; s=${pair#*:}
  "$PY" -X utf8 mseed26_driver.py --point "$p" --seed "$s" >> batch.log 2>&1 &
  i=$((i+1))
  if (( i % 5 == 0 )); then wait; fi
done
wait
echo "BATCH ALL DONE $(date +%H:%M:%S)" >> batch.log
