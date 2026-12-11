# 竞争风险生存训练台 · adc-020
Python 3.9+，仅标准库，CPU本机及真实多进程训练。

```sh
make check
make demo
make bench
```

记录为 UTF-8 NDJSON，每行一名观察对象：id、entry、exit、cause（0为右删失，1..K为互斥原因）、weight（默认1）、revision（默认0）。每条记录以换行结束。完整记录才发布；同身份更高修订替换旧观察；冲突拒收。
时间段是 (前端点,后端点]；恰落分界的事件属于左段。入组以前不计暴露，观察到退出时终止。模型参数是每段每原因的对数发生强度。似然以无事件生存到退出、并在已知事件退出时发生该原因解释观察；训练按观察权重平均。预测条件为起始时刻仍无事件；各原因共享生存量，生存加全部累计发生概率为1。

职责与所有权：observations 的不可变观察及 Cohort 发布版本；stream 持有尚未完成记录；timeline 负责时间域及暴露编译；objective 产生不可变似然贡献；training 持有不可变模型/动量与步号并由父进程完成一次更新；prediction 计算联合概率；diagnostics 负责风险暴露/事件量及MLE；checkpoint 负责完整训练状态和时间口径的校验恢复。CLI把这些能力连成同一链路。各模块只通过返回值/公开方法交接，无共享可变模型。

当前支持精确事件、右删失、延迟入组、固定段强度及已知事件原因。不会把检查区间、重复发作、多状态转移或随访选择机制当作精确事件。研究扩展应保持既有契约兼容。
输入数据为本项目合成观察，无现实个体数据。项目源码为本次原创，采用 MIT 许可。模型背景参见 lifelines 的 PiecewiseExponentialFitter / AalenJohansenFitter 文档；未复制其代码。

多进程浮点汇合允许末位舍入差异；固定负载测试以绝对误差 1e-13 对照集中训练，不承诺跨分片逐位相同。

## 联合模型（目标事件 + 观察终止机制）

`survival.joint` 在既有单类模型之上增加潜在健康类别：

* 每个类别 `z` 有分段常数目标原因强度 `rates[b][z][c]` 与非随机失访强度 `loss[b][z]`；
* 独立行政截止与独立停止跟踪沿用既有右删失语义，不引入类别参数；
* 类别先验为**已知**设计量，训练中固定不更新；联合更新只估计各类别目标原因与失访强度。

似然按精确分段常数强度写成 `rate * exp(-积分强度)`；非随机失访只作为观察终止机制进入生存因子，
**从不作为目标原因**，也从不进入目标事件风险。`log_loss is None` 时（无失访机制）称其为
“独立停止跟踪”退化例，其训练概率与既有 `survival.training.train_step` 在 1e-8 内一致。

输出：

* `class_posteriors` / `posterior_means`：各类别后验；
* `population_risk`：原始入组人群目标事件风险 `sum_z pi_z CIF_z(c,0->t)`（按已知先验对类别边缘化，
  逐类别 CIF 只含目标原因），覆盖全部入组对象（含失访者）；
* `tracked_risk`：仍在跟踪者的条件风险，显式标注 `population=False`，**不**称其为总体风险。

```sh
# 旧链路不变
python3 -m survival data/demo.jsonl
# 联合链路：需要抽查结果与已知入选概率
python3 -m survival data/demo.jsonl --ends 1,3,8 --joint --prior 0.2,0.5,0.3 \
    --audit /tmp/audit.jsonl --design all=0.5 --strata all
```

抽查结果（`survival.audit`）只在被抽中的对象存在，并且必须带版本号与跟踪记录匹配；它**替换**该对象
的删失解释而非叠加。`received_at` 晚于当前截止、或抽查退出晚于截止的结果不得用于旧截止的预测。
若某人群的抽查入选概率为零（或该截止下没有可用抽查结果），`population_risk` 返回
`null` 与 `cannot-validate-population-risk-from-audit-design`，不借用其他人群替代。

跟踪记录与抽查结果由不同进程持有，仅通过 `tracking_summary` / `audit_summary` 白名单摘要交换；
同一截止下，联合更新与全部合法信息集中计算一致（`tests/test_audit.py`）。

### 高精度参照与种子 24 生成性检验

`benchmarks/reference.py` 用 50 位十进制独立实现同一联合似然与总体风险；
`benchmarks/generative.py` 以种子 24、600 名对象、3 个潜在类别、2 种目标原因、16 段，
先生成完整病程，再分别施加两种失访机制，对照训练概率、总体风险与信息泄漏（限 1e-8）。
实测误差约 1e-15，信息泄漏为 0。
