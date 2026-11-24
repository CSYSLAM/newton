# 药盒 demo 性能实验记录：2026-11-24

目标是让双盒参考场景 `demo_w1_pharmacy_carton` 在普通交互窗口中达到
20 FPS，即平均每帧约 50 ms。本轮没有达到目标。

最终决定：保留 `147ce42d` 的通用优化，停止将本轮 cuDSS、加法两层预条件器和
对称多重网格原型继续工程化。药盒入口恢复原来的 PCG，实验后端、私有接入钩子和
实验 changelog 均已撤回。本目录保存结果与取舍依据，不引入运行时功能。

这一决定针对本机、当前场景和这些具体实现，不表示直接求解或多重网格在其他场景没有价值。

## 基线、环境与测量口径

- 分支：`cha-demo-perf`；实验代码基线：
  `147ce42d834e907877db572e935064c7b7d622e8`。
- `147ce42d` 保留的改动：表面接触线性化复用、小凸网格平面符号快判。
- 平台：Windows，Python 3.12，Warp `1.20.0.dev20261117`，CUDA toolkit 13.4，
  驱动报告 CUDA 13.3。
- GPU：NVIDIA GeForce RTX 5060 Ti，8 GiB，36 SM；原生 NVIDIA OpenGL 4.6。
- 场景：两个相同的空心纸盒，分别温和抓取和限力压溃；2,888 个材料顶点，
  2,960 个求解器 vec3 行，8,880 个标量未知量，8,640 个四面体，18 个刚体。
- 参数保持：每帧 8 子步，每子步 4 次牛顿迭代；原版每次线性求解固定 120 步 PCG；
  `young=8e6`，`yield_strain=0.04`，手指限力 2.5 / 30 N，切线 stream 数为 8。
- 完整 15 秒过程包含 900 个物理帧、28,800 次线性求解。

窗口计时使用普通 `main()` / `live()` 路径、默认相机、1920×1080、VSync 开启，
记录相邻渲染开始时刻之间的墙钟间隔。包含物理、渲染、后端同步及接触结构重建；
不额外读取或导出轨迹。排除前 40 个间隔及预先约定的截图间隔，保留全部重建慢帧。
“抓取阶段”指区间起始帧 360–539，排除截图所在的第 420 帧间隔。

下面严格区分窗口 FPS、无窗口整段耗时和冻结线性系统计时。单系统的倍数不能直接
换算成完整 demo 的倍数。窗口三组各运行一次，属于初测，不构成统计置信区间。

## 1. cuDSS：正确性有证据，端到端收益不足

每次牛顿迭代重新组装当前 GN 稀疏算子，float64 累加后打包到 float32 CSR，
调用 cuDSS 分解并求解。存储的是组装算子的对称部分；仅在原算子对称的条件下
才能称为同一方程。数值舍入、固定 120 步迭代解与直接解之间的差异都会改变牛顿步。

用原始无矩阵算子重新计算 `b - A*x`。材料行、刚体行分别检查：

```text
||r_group||² <= 0.003² * ||b_group||² + 1e-25
```

出现非有限残差或检查失败时，丢弃直接解，重新执行原版完整 120 步 PCG。
如果新接触超出预留稀疏模式，当次求解直接走 PCG，再在帧边界扩充模式和重捕获图。
DLL 缺失、接口调用报错等程序错误没有被这一数值回退机制覆盖。

同一份 `A、b` 的影子对比保留了原版物理轨迹，候选解只作测量后丢弃。
2,560 个系统中，2,529 次直接解被接受；这些接受的直接解在全局、材料和刚体残差上
均优于对照。材料残差比值中位数约为 0.000422，即原版的约 1/2,400。
这证明所测线性残差改善，不能据此声称塑性轨迹更真实或两种算法结果等价。
见 [影子结果](data/cudss-shadow.json)。

窗口完整流程对照：

| 版本 | 整段平均间隔 | 整段 FPS | 抓取阶段 FPS | 超过 200 ms 的间隔 | 模式重建次数 |
|---|---:|---:|---:|---:|---:|
| 原版 PCG | 130.17 ms | 7.68 | 7.31 | 0 | 0 |
| cuDSS 立即重建 | 126.01 ms | 7.94 | 5.45 | 12 | 12 |
| cuDSS 合并重建 | 111.12 ms | 9.00 | 7.39 | 2 | 2 |

合并策略：连续 8 帧没有新增缺块时重建，最长等待 32 帧；等待期间，缺块的系统
仍完整执行原版 PCG。立即重建版中 66 / 28,800 次走 PCG；合并版为 1,436 次，
约 5%。两组均没有直接解残差拒绝。求解方式的占比改变，轨迹也可能改变。

立即重建累计停顿约 10.70 秒；合并后约 1.85 秒。合并后的两次完整重建仍分别
约 0.93 / 0.92 秒，最长完整帧约 1.07 秒。先前“重建约 240 ms”的统计只覆盖了
部分过程，不含全部图重捕获、实例化等开销，不能用来描述实际窗口卡顿。

原始报告：[PCG](data/viewer-pcg.json)、[立即重建](data/viewer-cudss-immediate.json)、
[合并重建](data/viewer-cudss-batched.json)。全部 900 个间隔分别保存为
[PCG CSV](data/frame-intervals-pcg.csv)、[立即重建 CSV](data/frame-intervals-cudss-immediate.csv)、
[合并重建 CSV](data/frame-intervals-cudss-batched.csv)，包含统计区间标记，便于重新计算。

另一次独立的无窗口完整流程：立即重建约 89.07 秒，合并重建约 80.72 秒。
这不是窗口 FPS；两次没有交替重复，不能把全部差异归因于合并策略。
两种轨迹均通过既有 12 项检查：有限状态、双盒抬升、温和盒恢复与弹性、压溃盒
保留折痕、变形区别、采样四面体正体积及夹爪稳定性等。

最终最大塑性应变从 0.89028 变为 0.90548；最终粒子**坐标** RMS 差约 0.1375 mm。
检查通过不代表逐子步无穿透、轨迹等价或物理真实性提高。原始记录：
[立即重建运行](data/cudss-headless-immediate.json)、[验证](data/cudss-validation-immediate.json)，
[合并重建运行](data/cudss-headless-batched.json)、[验证](data/cudss-validation-batched.json)。

接入还存在明显工程成本：本地 Windows DLL、借用 PyTorch DLL 目录、固定 `cuda:0`、
药盒配置限制和手指名称关联、`n²` 查找表，以及替换私有方法和访问 Warp 内部接口。
因此没有将约 9 FPS、仍存在长停顿的实现包装成正式默认后端。

## 2. 加法两层预条件器：不能只看冻结矩阵提速

该原型组合局部厚度配对块、刚体耦合块和材料平移粗空间；粗空间拓扑固定，
数值来自当前算子。改变预条件器后减少 PCG 步数属于求解算法变化，必须验证精度。

既有 80 帧、2,560 个同系统影子比较结果如下。“不差”逐项相对于该系统的原版
PCG120 测量值判断；原子累加本身存在浮点顺序差异。

| 候选步数 | 全局残差不差比例 | 材料残差不差比例 | 刚体残差不差比例 | 二次目标改善量不差比例 |
|---|---:|---:|---:|---:|
| 32 | 77.15% | 58.32% | 80.86% | 100% |
| 64 | 99.77% | 98.87% | 99.53% | 100% |

32 步不能被描述成逐系统等精度替代；64 步也并非所有指标、所有系统都优于原版。
数据见 [32 步](data/two-level-shadow32.json)、[64 步](data/two-level-shadow64.json)。

追加的 64 步完整 899 帧窗口运行正常结束，GPU 图平均耗时 **96.12 ms/帧**，
这一具体实现的 GPU 工作量已经超过整个 20 FPS 的 50 ms 预算。

该次运行的墙钟窗口结果约 3.88 FPS，同时 viewer end-frame 处理约 156 ms，
存在额外的窗口/环境阻塞，**不作为干净的算法性能对照**。这里的去留依据是记录到的
GPU 图耗时，而不是把额外窗口等待归咎于预条件器。
见 [完整记录](data/two-level64-live.json) 和 [stdout](logs/two-level64-viewer.txt)。

## 3. 对称多重网格循环：追加 GPU 可行性验证

为避免只是在原加法方案上调整步数，补试了带前、后平滑的对称乘法两层循环。
CPU float64 筛选覆盖静置、负载保持、释放三个系统，以及三种粗空间尺寸、三种阻尼。
筛选要求全局、材料、刚体相对残差和相对能量误差四项均不劣于同系统 PCG120。

它能减少外层迭代次数，但每次预条件器应用额外需要两次原算子乘积。
GPU 原型保留原始无矩阵算子，并把当前局部块、粗矩阵组装和因子构建计入成本。

负载阶段 frame420 / Newton3 上的代表性测量：

| 方法 | 迭代部分 | 构建部分 | 合计 | 所测四项精度均不差 |
|---|---:|---:|---:|---|
| 原版 PCG120 | 2.29 ms | 已包含于原流程 | 2.29 ms | 对照 |
| 对称循环 12 步 | 1.10 ms | 0.45 ms | 1.55 ms | 是 |
| 对称循环 16 步 | 1.47 ms | 0.45 ms | 1.92 ms | 是 |
| 对称循环 20 步 | 1.83 ms | 0.45 ms | 2.28 ms | 是 |

将该代表性系统的 1.55 ms 按每帧 32 次求解折算，线性部分约 49.7 ms，
还没有算其余物理和渲染。这只是该点的工作量估算，不是所有场景的理论速度下界；
没有把它当成完整 demo 的实测 FPS。它缺乏足够的实测余量支持继续为当前目标工程化。

校验过程也保留在记录中：最初误用了加法预条件器的参考公式，已纠正。
完整 FP64 循环与 GPU 输出仍有约 0.12% 差异；原算子乘积及相减在该探针上产生约
`4.3e-5` 的误差，粗修正会放大它。使用 GPU 中间量的分阶段 CPU 校验误差为
`1.29e-6`。后者只能验证分阶段计算，**不能证明与完整 FP64 循环等价**。
外层求解的四项精度仍与原算子和参考解比较，没有用分阶段参考替换外层精度门槛。

见 [CPU 筛选](data/symmetric-cycle-cpu.json)、[GPU 测量](data/symmetric-cycle-gpu.json)、
[GPU stdout 与阶段校验](logs/symmetric-cycle-gpu.txt)。

## 历史运行命令与证据边界

以下命令记录当时的实验入口。实验脚本及 checkpoint 位于本机被忽略的 `build/`
归档，不随本次日志提交发布；**仅克隆本目录不能重新运行那些原型**。
本目录的 JSON、CSV 和 stdout 用于审计已得到的测量结果。

```powershell
# 当时临时接入 cuDSS 的普通入口；该接入现已撤回
uv run --no-sync -m newton.examples.coupled_high_accuracy.demos.demo.demo_w1_pharmacy_carton --no-viewer --seconds 15 --output build/cha-pharmacy-research/batched-pattern-full

# 当时调用普通 main()/live() 的三个窗口计时变体
uv run --no-sync <qa>/measure_default_viewer.py pcg
uv run --no-sync <qa>/measure_default_viewer.py batched
uv run --no-sync <qa>/measure_default_viewer.py immediate

# 两层预条件器的完整窗口运行
uv run --no-sync build/cha-pharmacy-tools/validate_two_level_live.py --frame 1 --frames 899 --iterations 64 --size 32 --mode candidate --viewer --checkpoint-frame 0 --output build/cha-pharmacy-two-level/decision64-viewer

# 对称循环 CPU 与 GPU 筛选
uv run --no-sync build/cha-pharmacy-tools/screen_symmetric_cycle.py
$env:SYM_OMEGA = '.4'
uv run --no-sync build/cha-pharmacy-tools/benchmark_symmetric_cycle.py --frame 420 --solve-index 3 --checkpoint build/cha-pharmacy-two-level/live-coarse-420/warm_state.npz --checkpoint-frame 420 --sizes 32 --iterations 12 16 20 24 32 --factor32 --live-coarse --output build/cha-pharmacy-two-level/decision-symmetric-gpu
```

`<repo>` 表示仓库根目录，`<qa>` 表示本机独立 QA 输出目录。复制记录时只统一了
编码、换行、JSON 排版和机器绝对根路径，保留测量数值。
[记录清单](data/record-manifest.json) 保存来源标识与复制前后 SHA-256；
[源码指纹](data/retired-source-manifest.json) 保存已撤回的八个文件及本机完整补丁的 SHA-256。
实验源码副本和补丁仍在本机 `build/cha-pharmacy-research/retired-solvers-20261124/`。

这轮同时核对了 [StiffGIPC](https://arxiv.org/abs/2411.06224)、
[ParaBMG](https://arxiv.org/abs/2611.27396) 和 [MAS-PNCG](https://arxiv.org/abs/2604.19892)
的原始论文信息。这里只借鉴了研究方向，未实现完整论文方法，也未把论文中的加速倍数
当作本工程的结果。网络访问使用既有 Clash 代理。

## 清理及恢复验证

- 恢复时保留 `147ce42d`，撤回八个文件上的全部实验 diff，包括六个新增文件。
- 恢复后的 `test_linear_schedule.py`：11 项测试、6 个子测试通过。
- 普通药盒入口无窗口运行 0.1 秒，原生退出码为 0；见 [stdout](logs/restored-pcg-smoke.txt)。
- 当前正常命令不依赖 cuDSS，也没有新增的 `--linear-solver` 参数：

```powershell
uv run --no-sync -m newton.examples.coupled_high_accuracy.demos.demo.demo_w1_pharmacy_carton
```

清理完成时 Git 工作区为空；随后只新增本目录的开发实验记录与结果文件。
没有将失败原型恢复到 solver 或 demo，也没有以此宣称完成 20 FPS 目标。
