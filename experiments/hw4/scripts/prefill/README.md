# Qwen3.5 Prefill 复现实验

本目录复现报告第 3 章的三项优化与第 4、5 章的对照实验。路径 A（OutputO 值维分块）与路径 B（Conv 输出步长）由 `run.sh` 的 00/10/01/11 控制，路径 C（状态检查点补发）由 `patches/hw4_page_state.py` 单独构建与运行。

从仓库根目录执行。使用已安装 TokenSpeed 及 Scheduler 构建依赖的 Python 3.11 环境、CANN 9.0.0、两个可用的 Ascend chip、bash、git、curl 和 npu-smi。需要 Qwen3.5-4B、Qwen3.5-9B 本地模型目录。以下路径可按机器调整。使用支持 bin/activate 的环境；若 OpenSSL 位于 Conda 环境，保留相应的 CONDA_PREFIX。

## 1. 新建实验目录并检查环境

```bash
p=experiments/hw4/scripts/prefill
export TS_VENV_ROOT="${VIRTUAL_ENV:-$HOME/venvs/tokenspeed}"
export TS_DEVICES=4,5
export TS_MODEL_ROOT="$HOME/models"
export TS_PORT=8012
export TS_RUN_ROOT="$(mktemp -d "$HOME/hw4-prefill.XXXXXX")"
echo "$TS_RUN_ROOT"
(
    set -e
    bash "$p/build.sh"
    for c in 00 10 01 11; do
        bash "$p/run.sh" 9b "$c" --check
    done
)
```

可用 TS_CANN_ENV 覆盖 /usr/local/Ascend/cann-9.0.0/set_env.sh。build.sh 自动查找 Conda OpenSSL，安装到 TS_RUN_ROOT 下的独立目录。该目录中的 sitecustomize.py 仅过滤旧 Scheduler 的指定 editable 导入器。检查扩展路径和探针标记，不卸载原扩展。更换 TS_RUN_ROOT 或 Scheduler 源码后重新构建。脚本可能在 Scheduler 源码目录生成构建产物。--check 校验包路径、模型配置和 8 会话 20 请求计划，不启动服务。检查通过后继续，在同一终端保留上述变量。

## 2. 启动服务并回放

| 配置 | OutputO | Conv 输出步长 |
|---|---|---|
| 00 | BV32 | 编译期常量 |
| 10 | BV128 | 编译期常量 |
| 01 | BV32 | 动态整数 |
| 11 | BV128 | 动态整数 |

每次复制 Python 包至临时目录，按第二位还原或保留 Conv 改动，添加加载标记，并把网关启动期限设为 300 秒。第一位经 TS_HW4_OUTPUT_O 设置。BV128 仅针对本实验支持的 NPU BF16 形状。服务使用 TP=2、greedy、Decode 图、eager Prefill、8 个序列槽、65536 总 token 上限和分层缓存比例 4。

单次功能检查可执行 `bash "$p/run.sh" 9b 11`。这会预热 9B 11 对应目录。若需要完整消融，直接从第 1 节的新目录执行以下命令，跳过单次功能检查。

```bash
(
    set -e
    for model in 4b 9b; do
        for c in 00 11 10 01 01 10 11 00; do
            bash "$p/run.sh" "$model" "$c"
        done
    done
)
```

每次启动独立服务，模型和配置相同的运行共享磁盘缓存。前四次各自从空目录开始，后四次复用已有目录，仍可能产生新变体。进一步预热复测沿用上述缓存，每个模型先跑 00、11 各一次，再按 ABBA 测量。原始预热实验复制了消融结束时的缓存，本例直接复用，因此应提前保留需对照的缓存快照。

```bash
(
    set -e
    for model in 4b 9b; do
        for c in 00 11 00 11 11 00; do
            bash "$p/run.sh" "$model" "$c"
        done
    done
)
```

Low 和 High 前分别清前缀缓存，各 20 请求。Dynamic 从 High 继承历史，8 轮各 8 请求，轮间不清缓存。每次成功打印 RESULT_DIR。失败时从 OUTPUT 查 server.log。summary.json 汇总分负载吞吐及延迟，compile.txt 记录整次运行的 Conv 变体数，resources.log 为整次服务采样。并发请求计时和工具等待存在重叠。质量检查通过仍可能出现文本差异。

## 3. 路径 C：状态检查点的三档对照

路径 C 不修改已安装的源码树，而是由 `patches/hw4_page_state.py` 在一份隔离副本上施加改动并构建。正式仓库不受影响。

改动落在 `tokenspeed-scheduler/csrc/scheduler/operations/forward.cpp`：长提示在回放尾部之前，把本地 prefill 切在最后一个页对齐边界上，并在该处发布状态检查点。沿用现有的发布与槽位轮转路径，不新增块或算子。

两个开关：

| 环境变量 | 取值 | 含义 |
|---|---|---|
| `HW4_PAGE_STATE` | 0 / 1 | 关闭或开启检查点补发 |
| `HW4_PAGE_MIN_TOKENS` | 0 或正整数 | 检查点落点的最小位置；0 等价于无条件补发 |

### 3.1 构建隔离副本

```bash
export TS_VENV_ROOT="${VIRTUAL_ENV:-$HOME/venvs/tokenspeed}"
export TS_DEVICES=4,5
python3 -u experiments/hw4/scripts/prefill/patches/hw4_page_state.py build
```

构建结束打印 `BUILD OK <目录>`，该路径同时写入 `$HOME/hw4/latest_page_state_root`。脚本会校验编译出的扩展确实含本次改动的标记，不匹配则报错退出。构建最后会跑一次 `run.sh 9b 11 --check`，因此这一步要占用两个 chip 数分钟。

### 3.2 关闭与无条件两档（ABBA 交错）

```bash
python3 -u experiments/hw4/scripts/prefill/patches/hw4_page_state.py run 0110
```

四次运行，顺序为关闭、开启、开启、关闭。每次都完整执行 Low、High、Dynamic 三种负载，共 104 个请求。

### 3.3 阈值档

```bash
HW4_PAGE_MIN_TOKENS=1024 \
  python3 -u experiments/hw4/scripts/prefill/patches/hw4_page_state.py run 01
```

变量写在命令前面，只对这一次生效。若用 `export` 设置，跑完记得 `unset`，否则后续运行会带着阈值。

### 3.4 换模型

```bash
HW4_MODEL=4b python3 -u experiments/hw4/scripts/prefill/patches/hw4_page_state.py run 01
```

未设时默认 9b。

### 3.5 结果与自检

每次运行打印一行 `RESULT`，字段含义：

| 字段 | 含义 |
|---|---|
| `mode` / `min_tokens` | 本次的两个开关值 |
| `passed` | Dynamic 的任务判据通过数，满分 64 |
| `wall` / `tps` | 八轮动态回放的墙钟与输出吞吐 |
| `remain` | 未复用输入 token 数 |
| `gap_tokens` | 缓存缺口 token 数 |
| `extra_high` / `extra_dynamic` | 新增检查点个数 |
| `changed104` / `output_diff104` | 104 条请求中与首次运行不同的条数 |

脚本内置三道自检，任何一道不过就中止：

- 编译出的扩展必须含本次改动的标记，否则判为构建错误
- 服务日志里的开关取值必须与本次设定一致，分组从产物本身核对
- 开启档若一个检查点都没发出，判为机制未生效

`results.csv` 汇总同一次比较的所有运行，写在 `COMPARE` 打印的目录下。

---

## 4. 历史增长型连续运行

与第 2 节固定计划的连续运行不同，这一项让历史逐轮增长，用来测系统在哪里停下来。轮数由 `TS_STABILITY_ROUNDS` 控制，默认 8。

```bash
export TS_VENV_ROOT="${VIRTUAL_ENV:-$HOME/venvs/tokenspeed}"
export TS_DEVICES=4,5

TS_RUN_ROOT="$(cat $HOME/hw4/latest_page_state_root)" \
HW4_PAGE_STATE=1 TS_STABILITY_ROUNDS=40 \
  bash experiments/hw4/scripts/prefill/run.sh 9b 11
```

`TS_RUN_ROOT` 必须指向 3.1 构建出的隔离副本，否则加载的是未打改动的调度器，`HW4_PAGE_STATE` 会被静默忽略。确认改动已生效：

```bash
grep -c "HW4PageMode" <OUTPUT 目录>/server.log
```

计数为 0 说明改动未加载。

本次实验声明 40 轮，实际在第 32 轮停止，原因是单个会话的历史超出模型 4096 的上下文上限。停止前先出现 `max_new_tokens` 被截断的警告，随后注意力算子报 `sequence lengths ... should be in range [0, KV_S(4096)]`。这是预期内的边界，不是脚本缺陷。

逐轮数据写在运行日志里。过滤 `requests==8` 可排除 Low 与 High 两段，它们各有 20 个请求。

---

## 5. 单算子测试

请在服务退出后单独运行。以下命令将 CSV 写到新建的临时工作目录。仅检查加载时给两个 Python 命令分别追加 --check，Conv 检查会初始化设备。

```bash
(
    set -e
    scripts="$PWD/experiments/hw4/scripts/prefill"
    export ASCEND_RT_VISIBLE_DEVICES=4
    export PYTHONPATH="$(cat "$TS_RUN_ROOT/scheduler.path"):${PYTHONPATH:-}"
    out=$(mktemp -d "$TS_RUN_ROOT/operators.XXXXXX")
    echo "$out"
    cd "$out"
    "$TS_VENV_ROOT/bin/python" "$scripts/bench_output_o.py" --model 9B
    "$TS_VENV_ROOT/bin/python" "$scripts/check_conv_stride.py"
)
```

OutputO 使用单 TP 分片形状、12 种输入、6 个配置，三个输入另做 CPU 对照。Conv 在内存中反转两处源码修改得到基线，核对 39 个用例的输出、状态、未用槽位与 CPU 参考。

## 6. 归档与结果口径

```bash
(cd experiments/hw4/results/prefill && sha256sum -c SHA256SUMS)
```

[归档索引](../../results/prefill/README.md) 覆盖正式回归、历史消融、资源采样与固定计划连续运行。历史诊断插桩和 30 分钟压力测试驱动未包含在 run.sh 中。连续运行的计划及结果见 [stability](../../results/prefill/stability/)，其历史命令用于溯源，依赖原实验目录。使用不同构建或模型时，应保留新结果并独立核对质量，再比较相同条件下的指标。
