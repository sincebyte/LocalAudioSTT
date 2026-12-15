#!/usr/bin/env bash
# One-click start of the Qwen3-ASR-1.7B transcription service.
#
# Runs in the BACKGROUND:
#   1. llama-server (Metal) hosting Qwen3-ASR-1.7B Q8_0 + mmproj  -> :ENGINE_PORT
#   2. the Python OpenAI-compatible wrapper with cleanup pipeline  -> :SERVICE_PORT
#
#   ./start-server.sh
#   QASR_PORT=8021 ./start-server.sh          # override service port
#   QASR_ENGINE_PORT=8093 ./start-server.sh   # override engine port
#   QASR_ORGANIZER=none ./start-server.sh     # raw transcript only
#   QASR_STRIP_TRAILING_PUNCT=0 ./start-server.sh  # keep ASR end-of-segment mark
#   QASR_REPEAT_PENALTY=1.1 ./start-server.sh      # 抑制停顿处复读(默认)
#   QASR_LOG_RAW=0 ./start-server.sh               # 关掉 raw/clean 诊断日志
#   QASR_NGL=0 ./start-server.sh              # CPU-only (if not built with Metal)
#
# Endpoints:
#   POST http://127.0.0.1:8011/v1/audio/transcriptions   (OpenAI-compatible)
#   GET  http://127.0.0.1:8011/health
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

HOST="${QASR_HOST:-127.0.0.1}"
SERVICE_PORT="${QASR_PORT:-8011}"
ENGINE_PORT="${QASR_ENGINE_PORT:-8083}"
ENGINE="${QASR_ENGINE_BIN:-$SCRIPT_DIR/bin/llama-server}"
MODEL="${QASR_MODEL:-$SCRIPT_DIR/gguf/Qwen3-ASR-1.7B-Q8_0.gguf}"
MMPROJ="${QASR_MMPROJ:-$SCRIPT_DIR/gguf/mmproj-Qwen3-ASR-1.7B-Q8_0.gguf}"
ORGANIZER="${QASR_ORGANIZER:-rule}"
NGL="${QASR_NGL:-99}"
# 注意: -c 是"总上下文", 会被并行槽平分(parallel=2 时每槽 = CTX/2)。
# 短句/本机 4096 总量、每槽 2048 已足够(60s 音频约 ~1k token);
# 若要每槽都 4096, 用 CTX=8192。
CTX="${QASR_CTX:-4096}"
# 并发槽: 默认 2 —— 单个麦克风但允许"上一段未转完就开始第二段"时,
# 新请求不必排队等上一段完成(两槽并行; 总上下文不变)。
# 纯串行且想省内存可 QASR_PARALLEL=1。
PARALLEL="${QASR_PARALLEL:-2}"
# 本场景(短句/单用户/Metal)可调项: 留空=用引擎默认
THREADS="${QASR_THREADS:-}"      # e.g. 8: 显式限制 CPU 生成/批处理线程
FLASH="${QASR_FLASH:-auto}"      # auto/on/off: Flash Attention (Metal 长 ctx 更省更稳)
MLOCK="${QASR_MLOCK:-0}"         # 1 = --load-mode mlock: 模型页常驻防换出(略增常驻内存)
# Prompt cache: 服务端在每次任务结束时把 slot 的 KV 状态序列化进 RAM, 供下次复用。
# 上游默认 8192 MiB —— 但语音识别每次音频内容都不同, 命中率≈0, 等于白白常驻 8G。
# 0=关闭(本场景推荐), 正数=上限 MiB, -1=无上限。
CACHE_RAM="${QASR_CACHE_RAM:-0}"
# 1=每次新任务额外把空闲 slot 也存进 prompt cache(上游默认开启); 本场景无复用价值, 默认关。
CACHE_IDLE_SLOTS="${QASR_CACHE_IDLE_SLOTS:-0}"
TEMP="${QASR_TEMP:-0}"           # 采样温度: 0=贪心确定性 (llama.cpp 默认0.8会导致每次结果抖动)
TIMEOUT="${QASR_TIMEOUT:-120}"
# 段尾去标点: 1(默认)=删掉每段 ASR 因停顿在末尾补的句末标点, 由下游大模型决定
# 最终标点; 0=保留引擎原样末尾标点(旧行为)。只动整段最后一个标点, 段内标点/
# 换行/逗号一律保留。
STRIP_TRAILING_PUNCT="${QASR_STRIP_TRAILING_PUNCT:-1}"
# 重复惩罚: llama.cpp 默认 1.0(关闭), 贪心(temp=0)下音频模型在停顿/静音边界
# 容易复读同一短语(如"再来看一再来看一下")。1.1 轻度惩罚可打断复读, 又不至于
# 误伤正常重复; 想彻底关闭设 1.0。
REPEAT_PENALTY="${QASR_REPEAT_PENALTY:-1.1}"
# 诊断日志: 1(默认)=每次请求把引擎 raw 原文和整理后文本打到 server.log, 用于判断
# 重复到底来自引擎还是调用方拼接; 0=关闭。
LOG_RAW="${QASR_LOG_RAW:-1}"
# 转写提示词(精简优化版): 已去掉"删口头语/加标点/数字转阿拉伯"话术(标点由模型
# 自然输出、口头语与数字规范化已在 rule 档/ITN 确定性完成), 保留语言约束/纠错/
# 专名准确, 并含指令词逻辑: 听到 发送 / clear 指令词时单独成句并触发断句。
# 置空 QASR_PROMPT='' 则用引擎内置默认 ASR 提示。
PROMPT="${QASR_PROMPT:-语音转写：说话人只说中文和英文，中英混说是常态，英文必须保留英文字母原样，不许翻译或音译成中文。结合上下文纠正同音错别字，人名、地名、术语务必准确。下列术语按原样输出：Qwen、Qwen3-ASR、llama.cpp、GGUF、MLX、MacBERT、pycorrector、llmfit、DeepSeek、Instruct、JSON、API、token。例如在讨论模型时，听到“千万”应为 Qwen。若听到指令词“发送”或“clear”，把它作为独立的指令单独成句，并在指令词处触发断句。}"
LOG_FILE="${QASR_LOG_FILE:-$SCRIPT_DIR/server.log}"
# Python 解释器: 默认取 PATH 里的 python3 (服务只依赖标准库, 3.9+ 均可);
# 用 QASR_PYTHON=/path/to/python3 可固定版本(如 pyenv 的 3.14)。
# 脱离器与 Python 服务都用它, 避免二者解析到不同解释器。
PYTHON="${QASR_PYTHON:-$(command -v python3 || true)}"
# 启动时间, 统一按中国标准时间 (UTC+8) 打印/落盘
START_AT="$(TZ='Asia/Shanghai' date '+%Y-%m-%d %H:%M:%S %Z')"

case "$ORGANIZER" in
  none|rule) ;;
  *) echo "错误: QASR_ORGANIZER 只支持 none|rule, 得到: $ORGANIZER" >&2; exit 1 ;;
esac

case "$STRIP_TRAILING_PUNCT" in
  1) PUNCT_FLAG="--strip-trailing-punct" ;;
  0) PUNCT_FLAG="--no-strip-trailing-punct" ;;
  *) echo "错误: QASR_STRIP_TRAILING_PUNCT 只支持 0|1, 得到: $STRIP_TRAILING_PUNCT" >&2; exit 1 ;;
esac

case "$LOG_RAW" in
  1) LOG_RAW_FLAG="--log-raw" ;;
  0) LOG_RAW_FLAG="--no-log-raw" ;;
  *) echo "错误: QASR_LOG_RAW 只支持 0|1, 得到: $LOG_RAW" >&2; exit 1 ;;
esac

if [[ ! "$REPEAT_PENALTY" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
  echo "错误: QASR_REPEAT_PENALTY 需为数字(>=1.0), 得到: $REPEAT_PENALTY" >&2; exit 1
fi

for f in "$ENGINE" "$MODEL" "$MMPROJ"; do
  [ -f "$f" ] || { echo "错误: 缺少文件 $f
   - 先运行 ./build-llama-server.sh --install (编译 Metal 版 llama-server)
   - 再运行 ./download-models.sh (下载 Qwen3-ASR-1.7B GGUF)" >&2; exit 1; }
done

[ -n "$PYTHON" ] && [ -x "$PYTHON" ] || { echo "错误: 找不到 python3, 请安装或用 QASR_PYTHON=/path/to/python3 指定" >&2; exit 1; }

# 目录被移动/重命名后, 二进制里构建时写死的绝对 rpath 会失效, 启动时报
# "Library not loaded: @rpath/libllama-server-impl.dylib"。这里先自检,
# 一旦引擎跑不起来就调用 fix-rpaths.sh 把 rpath 改写成相对路径再试。
if ! "$ENGINE" --version >/dev/null 2>&1 && [ -x "$SCRIPT_DIR/fix-rpaths.sh" ]; then
  echo "检测到 llama-server 的库路径失效(项目目录已变更?), 正在修复 rpath ..."
  "$SCRIPT_DIR/fix-rpaths.sh" >/dev/null
fi

# Kill anything already listening on the target ports, so the service starts fresh.
for p in "$SERVICE_PORT" "$ENGINE_PORT"; do
  if lsof -nP -iTCP:"$p" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "端口 $p 被占用, 正在停止旧进程 ..."
    lsof -nP -tiTCP:"$p" -sTCP:LISTEN | while read -r pid; do
      kill "$pid" 2>/dev/null || true
    done
    sleep 1
  fi
done

: > "$LOG_FILE"
echo "==== 启动时间: $START_AT ====" >> "$LOG_FILE"
PIDS=()
cleanup() { for pid in "${PIDS[@]:-}"; do kill "$pid" 2>/dev/null || true; done; }
trap cleanup EXIT

# 让子进程彻底脱离当前终端会话, 这样关闭 IDE/终端时不会被内核的 SIGHUP 或
# "杀进程组" 带走(这正是"IDE 一关服务就没了"的原因: &+disown 只从 bash 的
# 任务表里摘掉, 并不改变会话/进程组/控制终端)。
# macOS 没有 setsid 命令, 故用 python3: setsid(2) 新建会话 -> 忽略 SIGHUP ->
# execvp 替换成目标程序(映像被替换, PID 不变), 所以 $! 就是真实服务 PID,
# 便于健康检查/停止; 只忽略 SIGHUP, SIGTERM 仍生效, kill <pid> 照常能用。
DETACH_PY='
import os, sys, signal
try:
    os.setsid()
except OSError:
    pass
try:
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
except (ValueError, OSError):
    pass
os.execvp(sys.argv[1], sys.argv[1:])
'

echo "启动 Qwen3-ASR-1.7B 服务 ..."
echo "  时间   : $START_AT"
echo "  engine : llama-server(Metal) :$ENGINE_PORT  ngl=$NGL  ctx=$CTX  parallel=$PARALLEL  cache-ram=${CACHE_RAM}M"
echo "  tune   : threads=${THREADS:-(auto)}  flash=$FLASH  mlock=$MLOCK  temp=$TEMP  repeat_penalty=$REPEAT_PENALTY"
echo "  model  : $MODEL"
echo "  mmproj : $MMPROJ"
echo "  service: http://$HOST:$SERVICE_PORT  organizer=$ORGANIZER  log_raw=$LOG_RAW"
if [ "$STRIP_TRAILING_PUNCT" = "1" ]; then
  echo "  punct  : 段尾去标点=开 (末尾标点交给下游大模型)"
else
  echo "  punct  : 段尾去标点=关 (保留引擎末尾标点)"
fi
if [ -n "$PROMPT" ]; then
  echo "  prompt : $PROMPT"
else
  echo "  prompt : (空, 用引擎内置 ASR 提示)"
fi
echo "  log    : $LOG_FILE"

# 1) Qwen3-ASR audio engine (resident llama-server).
ENGINE_ARGS=(
  -m "$MODEL"
  --mmproj "$MMPROJ"
  -c "$CTX"
  -np "$PARALLEL"
  -ngl "$NGL"
  --repeat-penalty "$REPEAT_PENALTY"
  --host "$HOST" --port "$ENGINE_PORT"
)
[ -n "$THREADS" ] && ENGINE_ARGS+=(-t "$THREADS")
case "$FLASH" in
  on|off|auto) ENGINE_ARGS+=(-fa "$FLASH") ;;
  *) echo "错误: QASR_FLASH 只支持 on|off|auto" >&2; exit 1 ;;
esac
if [ "$MLOCK" = "1" ]; then
  ENGINE_ARGS+=(--load-mode mlock)
fi
# 关掉 / 限制 prompt cache, 否则服务端会按 -cram 默认值常驻 8G(见文件头部 CACHE_RAM 注释)。
ENGINE_ARGS+=(-cram "$CACHE_RAM")
if [ "$CACHE_IDLE_SLOTS" = "1" ]; then
  ENGINE_ARGS+=(--cache-idle-slots)
else
  ENGINE_ARGS+=(--no-cache-idle-slots)
fi
# 用 python3 做 setsid+ignore-SIGHUP+execvp, 使引擎脱离当前终端会话
# (execvp 保留 PID, $! 仍是引擎真实 PID)。
"$PYTHON" -c "$DETACH_PY" "$ENGINE" "${ENGINE_ARGS[@]}" \
  >> "$LOG_FILE" 2>&1 < /dev/null &
ENGINE_PID=$!
PIDS+=("$ENGINE_PID")

# 2) Python wrapper.
"$PYTHON" -c "$DETACH_PY" "$PYTHON" "$SCRIPT_DIR/server/qwen3_asr_server.py" \
  --host "$HOST" \
  --port "$SERVICE_PORT" \
  --engine-url "http://$HOST:$ENGINE_PORT/v1" \
  --organizer "$ORGANIZER" \
  --prompt "$PROMPT" \
  --temperature "$TEMP" \
  "$PUNCT_FLAG" \
  "$LOG_RAW_FLAG" \
  --timeout "$TIMEOUT" \
  >> "$LOG_FILE" 2>&1 < /dev/null &
SERVICE_PID=$!
PIDS+=("$SERVICE_PID")

# Wait for both /health endpoints (up to ~60s: engine model load takes a while).
UP=0
for _ in $(seq 1 120); do
  OK=1
  curl -sf "http://$HOST:$ENGINE_PORT/health" -o /dev/null || OK=0
  curl -sf "http://$HOST:$SERVICE_PORT/health" -o /dev/null || OK=0
  if [ "$OK" = "1" ]; then UP=1; break; fi
  kill -0 "$ENGINE_PID" 2>/dev/null || break
  sleep 0.5
done

trap - EXIT
if [ "$UP" = "1" ]; then
  echo
  echo "启动成功 ✓  http://$HOST:$SERVICE_PORT/v1/audio/transcriptions"
  echo "  启动时间: $START_AT"
  echo "  engine PID $ENGINE_PID   service PID $SERVICE_PID"
  echo "  （或直接调 llama-server 原生端点 http://$HOST:$ENGINE_PORT/v1/audio/transcriptions）"
  echo "停止:  kill $ENGINE_PID $SERVICE_PID   (或再次运行本脚本自动重启)"
  echo "日志:   $LOG_FILE"
  exit 0
else
  echo
  echo "启动失败 ✗ 请查看日志 $LOG_FILE" >&2
  tail -n 25 "$LOG_FILE" >&2 || true
  cleanup
  exit 1
fi
