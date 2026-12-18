# Prefill 实验数据

配置第一位为 OutputO BV128，第二位为 Conv 动态输出步长。CSV 中应保留两位配置码。
ablation.csv 为 4B 和 9B 消融。Cold 和 Warm 指启动时各配置独立的 Triton 磁盘缓存状态，三个负载依次执行。compile.csv 每行对应整次服务运行，变体增量不可按负载重复累加。
timing.csv 包括消融和稳态实验。稳态只统计 Measure，Prime 用于预热。9B Measure Run 6 资源采样不足，保留性能数据。资源日志的 CPU 为进程累计占比，RSS 为两个 scheduler 的合计。
operators 为原算子实验数据。提交版测试脚本按当前仓库接口适配，Conv 基线由逆向还原两处修改得到。
stability 为 9B 固定计划，排除预热。30 分钟观测到 RSS 增长，不能据此排除长期泄漏。
regression 为独立提交分支的 11 配置回归。differences.csv 对比同模型消融 Run 2，包含历史变化导致的输入差异。任务检查通过不代表输出逐字一致。hashes.txt 路径已改为仓库相对路径，反映回归运行时的文件。
