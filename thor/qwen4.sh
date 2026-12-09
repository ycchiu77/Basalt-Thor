#!/bin/bash
# Qwen4-35B-A3B (NVFP4) on basalt, Jetson Thor (sm_110) build.
#
#   thor/qwen4.sh start [extra basalt flags]   start in the background, wait until the model is loaded
#   thor/qwen4.sh run   [extra basalt flags]   run in the foreground (Ctrl-C stops it)
#   thor/qwen4.sh stop                         stop the server
#   thor/qwen4.sh status                       running? loaded? which URL?
#   thor/qwen4.sh log                          follow the server log
#
# Settings (override with environment variables, e.g. PORT=8081 SPEC=8 thor/qwen4.sh start):
#   PORT=8080  HOST=0.0.0.0 (reachable by IP, no API key)  CTX=226144  SPEC=4 (DFlash 2 drafter)
#   PLE_IO=ram (n-gram table in RAM, ~10.7 GiB; 'direct' reads it from the SSD, much slower prompts)
#   VISION=dynamic (image input; encoder runs in the engine per image, no standing VRAM; 'off' disables)
#   VRAM_RESERVE_MIB=4096  RAM_RESERVE_MIB=8192
#   MODEL=models/Qwen4-35B-A3B-NVFP4.basalt  LOG=qwen4-serve.log
# Loading time is set by disk speed: ~15 min for the 34 GB pack at ~40 MB/s (USB 2.0).
set -u
BASALT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODEL=${MODEL:-$BASALT/models/Qwen4-35B-A3B-NVFP4.basalt}
LOG=${LOG:-$BASALT/qwen4-serve.log}
PORT=${PORT:-8080}
HOST=${HOST:-0.0.0.0}
CTX=${CTX:-226144}
SPEC=${SPEC:-4}
PLE_IO=${PLE_IO:-ram}
VISION=${VISION:-dynamic}
VRAM_RESERVE_MIB=${VRAM_RESERVE_MIB:-4096}
RAM_RESERVE_MIB=${RAM_RESERVE_MIB:-8192}

server_pid() { pgrep -f "^$BASALT/.venv/bin/python -m serve.server" | head -1; }
engine_pid() { pgrep -f "^$BASALT/bin/basalt --serve" | head -1; }
health() { curl -s -m 5 "http://127.0.0.1:$PORT/health"; }
ip_addr() { ip -4 -o route get 1.1.1.1 2>/dev/null | sed -n 's/.* src \([0-9.]*\).*/\1/p'; }

cmd_line() {
    echo "$BASALT/bin/basalt" serve "$MODEL" --port "$PORT" --host "$HOST" --max-context "$CTX" --spec "$SPEC" \
        --ple-io "$PLE_IO" --vision "$VISION" --vram-reserve-mib "$VRAM_RESERVE_MIB" --ram-reserve-mib "$RAM_RESERVE_MIB"
}

preflight() {
    [ -x "$BASALT/bin/basalt" ] || { echo "basalt is not built: $BASALT/bin/basalt missing" >&2; exit 1; }
    [ -f "$MODEL" ] || { echo "model file missing: $MODEL" >&2; exit 1; }
    if [ -n "$(server_pid)" ]; then echo "already running (pid $(server_pid)); use: $0 stop" >&2; exit 1; fi
    if ss -ltn "( sport = :$PORT )" | grep -q LISTEN; then echo "port $PORT is in use by another program" >&2; exit 1; fi
    grep -q 'ENGINE_READY_S = 3600' "$BASALT/serve/engine/process.py" ||
        echo "warning: basalt's 900 s start-up limit is back; a slow USB load may be stopped before it finishes" >&2
    mkdir -p "$(dirname "$LOG")"
    cd "$BASALT" || exit 1
    export PATH="$BASALT/.venv/bin:$PATH"
}

case "${1:-status}" in
start)
    shift; preflight
    echo "starting: $(cmd_line) $*" | tee "$LOG"
    nohup $(cmd_line) "$@" >> "$LOG" 2>&1 < /dev/null &
    echo "pid $!, log $LOG; loading ..."
    last=""
    while :; do
        sleep 10
        if [ -z "$(server_pid)" ]; then echo "server exited; last lines:"; tail -n 15 "$LOG"; exit 1; fi
        h=$(health)
        case "$h" in *'"loaded": true'*) break ;; esac
        p=$(sed -n 's/.*"percent": \([0-9]*\).*/\1/p' <<< "$h")
        [ -n "$p" ] && [ "$p" != "$last" ] && { echo "  loaded $p%"; last=$p; }
    done
    echo "ready: http://$(ip_addr):$PORT/v1  (and http://127.0.0.1:$PORT/v1)"
    ;;
run)
    shift; preflight
    exec $(cmd_line) "$@"
    ;;
stop)
    p=$(server_pid); e=$(engine_pid)
    [ -z "$p$e" ] && { echo "not running"; exit 0; }
    [ -n "$p" ] && kill "$p"
    for _ in $(seq 60); do [ -z "$(server_pid)$(engine_pid)" ] && break; sleep 1; done
    if [ -n "$(engine_pid)" ]; then echo "engine still up, killing it"; kill "$(engine_pid)"; fi
    echo "stopped"
    ;;
status)
    p=$(server_pid)
    if [ -z "$p" ]; then echo "not running"; exit 1; fi
    h=$(health)
    case "$h" in
        *'"loaded": true'*) echo "running (pid $p), loaded: http://$(ip_addr):$PORT/v1" ;;
        *'"loading": true'*) pct=$(sed -n 's/.*"percent": \([0-9]*\).*/\1/p' <<< "$h"); echo "running (pid $p), loading${pct:+ $pct%}" ;;
        *) echo "running (pid $p), starting" ;;
    esac
    ;;
log)
    exec tail -f "$LOG"
    ;;
*)
    sed -n '2,16p' "$0"; exit 2
    ;;
esac
