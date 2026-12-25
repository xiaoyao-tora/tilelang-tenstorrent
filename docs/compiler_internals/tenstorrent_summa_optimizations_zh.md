# TileLang 在 Tenstorrent 上的两项 SUMMA 优化

**同一个 256³ BF16 GEMM，在 Wormhole B0 的 4×4 核网格上，设备周期从 20,332 降到 11,504.5，减少 43.4%。** 第一步用 `row_col` 让两个搬运核分担行、列广播，并让源核直接消费本地面板。第二步用 DST Resident Accumulation 让 TRISC 把部分和留在目的寄存器中，直到所有 K 阶段结束。

在同一轮 12 组二维网格测试中，两项优化一起开启的设备周期降幅中位数为 **48.0%**，各组加速比的中位数为 **1.92×**。这些配置每核计算 1 到 4 个输出 tile。对于只有一个广播方向的网格，或者每核输出超过 DST 容量的算子，需要分别判断。

## 1. 从同一个 GEMM 看两项优化

本文的基线是 TileLang 原有的 `endpoint` 数据搬运与 `default` 累加。下文用 **CB** 表示基线中通过 L1 环形缓冲区（Circular Buffer）保存跨轮部分和的做法，用 **DST** 表示整个 K 归约期间的寄存器常驻。两种做法都需要输入和最终输出 CB。

| 256³，4×4 网格 | 搬运策略 | 累加策略 | 设备周期中位数 | 物理 CB 数 | 较基线少用周期 |
| --- | --- | --- | ---: | ---: | ---: |
| 原版 | `endpoint` | CB | 20,332 | 7 | — |
| 仅优化搬运 | `row_col` | CB | 14,278 | 5 | 29.8% |
| 仅优化累加 | `endpoint` | DST | 18,093 | 5 | 11.0% |
| 两项都开启 | `row_col` | DST | **11,504.5** | **3** | **43.4%** |

先改搬运，省下 6,054 个周期。再改累加，省下 2,773.5 个周期，相对 14,278 又减少 19.4%。若先改累加，它只能节省 2,239 个周期。搬运与计算可以重叠，改变一侧的耗时会改变另一侧对总时间的影响，因此应直接比较四种组合。

### 每个核在算什么

[SUMMA 示例](../../examples/tenstorrent/summa.py) 固定用第 0 列提供 A，第 0 行提供 B。网格记作列数 × 行数，核坐标是 `(x, y)`。本例每个核计算一个 64×64 的 C 块，K 方向分 4 轮，每轮宽 64。每个 32×32 tile 含 1,024 个元素，每核的 4 个输出 tile 在 4 轮中反复更新。

以核 `(1, 2)` 为例，它负责 `C[128:192, 64:128]`。下图只画第 k 轮送到这个核的两路面板。下标是块编号。

```text
                     x=1
                     (1,0)  B[k,1]
                       │
                       ▼
                     (1,1)
                       │
                       ▼
y=2   (0,2) ───────► (1,2) ───────► (2,2) ───────► (3,2)
      A[2,k]           │
                       ▼
                     (1,3)

C[2,1] = A[2,0] @ B[0,1] + ... + A[2,3] @ B[3,1]
```

箭头表示广播覆盖的行和列。源核向多个目的核发送，图中相邻核之间没有逐跳转发的要求。两项优化都保留这个矩阵切分、面板来源和输出归属。

## 2. 优化一 · 按行列分配搬运任务

### 先分工，再去掉源核回环

在原版中，左上角核 `(0, 0)` 同时是 A 和 B 的源。它的 BRISC 要依次处理两个面板的加载和发送。改为 `row_col` 后，NCRISC 和 BRISC 各负责一个方向，两路传输可以并行推进。TRISC 依然要等本轮 A、B 都就绪才开始 GEMM。

| 每核的职责 | 原版 `endpoint` | `row_col` |
| --- | --- | --- |
| A 沿行广播 | BRISC 加载并发送，NCRISC 接收 | NCRISC 负责源端和接收端 |
| B 沿列广播 | BRISC 加载并发送，NCRISC 接收 | BRISC 负责源端和接收端 |
| C 写回 DRAM | NCRISC | BRISC |
| 计算 | TRISC 消费 A、B，计算 C | 同左 |

最初的 `row_col` 版本（`31d2a761`）保留了源核回环。以 A 为例，源核已从 DRAM 读到 A，却还要通过广播给自己再接收一份，因为源码把源核也列为消费者。后续版本（`ea22841c`）保留逻辑消费者集合，只把源核从**物理发送目的范围**中移除。

```text
源核回环    DRAM → 发送暂存槽 → 广播到本核和远端 → 本核接收槽 → TRISC
本地复用    DRAM → 本核预留槽 → 发给远端 → 等待发送完成 → 发布同一槽 → TRISC
远端接收    预留接收槽 → 提交接收 → 等待接收完成 → 发布 → TRISC
```

数据流缓冲区（DFB）用 `reserve` 预留可写位置，用 `push` 发布已经写好的数据。接收端的搬运线程负责预留并完成传输，TRISC 只需 `wait → 消费 → pop`。源核要等发送完成才发布，防止本地消费者过早释放、复用仍在发送的数据。对本例两路广播，这一步去掉了 A、B 两个发送暂存 CB。

### 哪些通信可以复用本地面板

[FormTenstorrentDeviceProgram](../../src/tenstorrent/transform/form_device_program.cc) 识别目的范围包含源核、至少覆盖两个核的单行或单列广播。它按方向分配搬运线程，要求源面板来自尚未消费的 Tensor 加载。以下情形要分开处理。

- **源核在行或列的一端**，广播紧跟整块加载，源和目的使用同一缓冲区，且为直线代码或普通串行循环时，可在预留槽上直接发送。planner 用 `tt.forward_reserved` 标记推迟发布，[TTL 发射器](../../tilelang/tenstorrent/ttl_codegen/stmt.py) 在发送完成后发布。
- **源核在中间或收发使用不同面板**，保留回环。若收发同属一个搬运线程，须先提交接收，再发出数据，最后等接收完成。若先等接收完成，就会等到自己尚未执行的发送。
- **其他拓扑**沿用端点分工。函数选择 `row_col` 后，Tensor 写回统一交给 BRISC，当前要求输入和输出 Tensor 分开。对同一 Tensor 既读又写会报错。

### 源核复用单独贡献了多少

早期的 [13 组搬运对照](../../testing/python/tenstorrent/hardware/summa_wormhole_cycles.csv) 固定使用 BF16 和 CB 累加，比较原版、按行列分工但保留回环、按行列分工并复用本地面板。每项同步启动 12 次，去掉前两次，取其余 10 次的中位数。下表选取四个能说明边界的例子。

| M×N×K | 网格 | endpoint | row_col 回环 | row_col 本地复用 | 复用相对回环的降幅 |
| --- | --- | ---: | ---: | ---: | ---: |
| 64×64×64 | 2×2 | 7,764.5 | 5,556 | 4,754.5 | 14.4% |
| 256×256×256 | 4×4 | 20,225 | 14,565.5 | 14,270.5 | 2.0% |
| 32×256×160 | 4×1 | 10,476.5 | 11,050.5 | 10,501 | 5.0% |
| 32×32×96 | 1×1 | 5,524.5 | 5,478 | 5,490.5 | −0.2% |

有广播的 12 组中，本地复用相对回环的周期降幅中位数为 **6.4%**。但 4×1 的例子只有 A 需要广播，即使去掉回环，仍比原版多用约 0.2% 的周期。1×1 没有广播，可用作对照。本轮与第 1 节分开计时，同一形状的绝对数值会有波动。

## 3. 优化二 · 让部分和跨 K 阶段留在 DST

### 原版为何有中间 CB

`T.alloc_fragment` 声明计算用的逻辑矩阵。能否在整个循环中保留它的物理寄存器，由后端决定。原版在循环外对 `c_local` 清零，在循环内更新它，[通用循环发射器](../../tilelang/tenstorrent/ttl_codegen/stmt.py) 会为跨轮状态分配 CB。每轮需要把旧值加载到 DST，计算后再把结果写回 L1。

在本例的 `row_col` 路径中，除了 A、B、C，最终代码还有状态 CB 和临时 CB。切换到 `gemm_accumulation="dst"` 后，两个中间 CB 都消失了，TRISC 的 12 处静态 `copy_tile` 调用也全部消失。这里统计的是生成代码中的调用位置，循环执行次数另计。

### 改动发生在 K 循环的哪一层

下面用伪代码压缩同一个核的 TRISC 执行过程。每轮输入面板宽 64，包含两个宽 32 的 K tile。原版和新版本都在 DST 内计算一个面板的乘积，区别在于下一轮到来时，上一轮的 C 还在不在 DST。

```text
原版 CB                             DST 常驻
初始化状态 CB                       预留最终输出 C
                                    acquire DST
for k in 0..3                       for k in 0..3
    等待 A、B 和旧的 C                  等待 A、B
    acquire DST
    将旧 C 复制到 DST
    按两个 K tile 更新 4 个槽           按两个 K tile 更新同一组 4 个槽
    commit / wait / pack / release
    更新 L1 中的部分和，释放 A、B         释放 A、B
从最终状态生成输出 C                  commit / wait
                                    pack_tile_block(0, C, 4)
                                    release DST
发布 C                              发布 C
```

这里的 `pack` 由 TRISC 将结果写入 L1 输出 CB。对 `row_col`，BRISC 随后等到 C 已发布，才将结果写回 DRAM。DST 常驻保留了这次最终写回。

### 编译器如何保证正确性

1. [Device IR 校验](../../src/tenstorrent/transform/verify_device_ir.cc) 检查每核只有一个完整、零初始化的二维 fragment。静态正次数的 `T.serial` 或 `T.Pipelined` 循环中每轮更新一次。最终输出切片必须对齐、在界内且各核互不重叠。
2. [DST 分析与发射](../../tilelang/tenstorrent/ttl_codegen/dst.py) 将整段计算放入一个 `ttl.dst_section`。A、B 的角色由 GEMM 操作数决定。先加载 B 或先释放 B，仍要计算 `A @ B`。
3. [TT-Lang 适配器](../../tilelang/tenstorrent/ttlang_adapter.py) 在物理 CB 分配后记录逻辑 DFB 映射。[TTKernel 校验](../../tilelang/tenstorrent/ttl_codegen/verify_dst.py) 在 EmitC 前检查实际位宽、两层 K 迭代、输入身份、DST 生命周期和最终 pack 的每个槽位。显式请求 `dst` 但校验失败时停止编译。

这条路径目前不支持转置、Split-K 或中途读取部分和。串行 BF16 归约完成后可在同一个 TRISC 中执行[同形逐元素后处理](../../testing/python/tenstorrent/e2e/gemm_variation/README.md#bf16-pointwise-consumers)。双缓冲 DST 每次可用 8 个 BF16 或 4 个 FP32 输出 tile。**容量按每核的输出计算**，所需槽数为 `(BM // 32) × (BN // 32)`。减小 BK 只会缩小输入面板。显式指定 `dst` 时，超过容量仍会拒绝编译。

### 流式 K 的大输出块

使用 `default` 时，满足条件的 BF16 和 FP32 流式归约在块大小不超过 DST 容量时自动常驻。每核可以用串行循环依次计算多个互不重叠的输出块，容量按单块计算。每块输出超过 DST 容量时，编译器可以在每轮 K 内对输出分块。以 BF16 输入、FP32 累加、每核输出 96×96 为例，每轮分三次计算，每次使用三个 DST 槽。第一轮向 L1 覆盖写入九个 tile，后续轮次由 Packer L1 在相同地址累加。所有轮次结束后再发布结果。若最终输出为 BF16，每核还需要 36 KiB 的 FP32 部分和缓冲区，最后只转一次格式。

这条路径要求输入面板、部分和及输出缓冲区能同时放入 L1。[离线回归](../../testing/python/tenstorrent/codegen/test_streaming_l1_gemm.py)覆盖两种架构。下文的设备性能数据仅覆盖原有小块配置。

## 4. 两项优化一起测

### BF16 的四组对照

下表取自同一轮 [Wormhole B0 测量](../../benchmark/tenstorrent/summa_dst_wormhole.csv)。形状和分块均以元素为单位，网格按列 × 行表示。E 表示 `endpoint`，R 表示带源核复用的 `row_col`。每列的数值是 20 次正式启动的设备周期中位数，越低越好。

| M×N×K | 网格 | BM×BN×BK | K 轮数 | E + CB | R + CB | E + DST | R + DST | 合计降幅 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64×64×64 | 2×2 | 32×32×32 | 2 | 7,720.5 | 4,772.5 | 6,435.5 | 3,304.5 | 57.2% |
| 64×96×32 | 3×2 | 32×32×32 | 1 | 5,143.5 | 3,679 | 3,830.5 | 2,368.5 | 54.0% |
| 64×320×192 | 5×2 | 32×64×64 | 3 | 13,850 | 9,516.5 | 12,187 | 7,830 | 43.5% |
| 320×64×192 | 2×5 | 64×32×64 | 3 | 13,140.5 | 8,759.5 | 11,550.5 | 7,210.5 | 45.1% |
| 128×128×128 | 2×2 | 64×64×64 | 2 | 11,276.5 | 8,310.5 | 9,074.5 | 5,590 | 50.4% |
| 128×128×128 | 4×2 | 64×32×64 | 2 | 9,640 | 6,411.5 | 8,098.5 | 4,861.5 | 49.6% |
| 128×128×128 | 2×4 | 32×64×64 | 2 | 9,735.5 | 7,398 | 8,194.5 | 5,817 | 40.2% |
| 256×256×256 | 4×4 | 64×64×64 | 4 | 20,332 | 14,278 | 18,093 | 11,504.5 | 43.4% |
| 96×192×1024 | 3×3 | 32×64×64 | 16 | 53,160.5 | 33,107.5 | 51,495.5 | 31,372.5 | 41.0% |
| 512×512×256 | 8×8 | 64×64×32 | 8 | 40,318 | 23,385 | 37,863.5 | 18,945 | 53.0% |
| 256×256×1024 | 4×4 | 64×64×64 | 16 | 62,474.5 | 40,805 | 59,945 | 33,525.5 | 46.3% |
| 512×512×1024 | 8×8 | 64×64×64 | 16 | 87,358.5 | 44,998 | 85,056.5 | 40,224.5 | 54.0% |

每组先算 `1 − 优化后周期 / 基准周期`，再对 12 组降幅取中位数。加速比单独按 `基准周期 / 优化后周期` 取中位数。每个配置权重相同。

| 固定条件 | 只改变一项 | 周期降幅中位数 |
| --- | --- | ---: |
| CB 累加 | endpoint → row_col | **33.4%** |
| DST 累加 | endpoint → row_col | 38.7% |
| endpoint 搬运 | CB → DST | 12.1% |
| row_col 搬运 | CB → DST | **19.2%** |
| 两项同时改变 | endpoint + CB → row_col + DST | **48.0%** |

12 组中 `row_col + dst` 的周期中位数均最低。固定 `row_col` 后，DST 的增益从 5.2% 到 35.6% 不等。即使只有一个 K 阶段，消除初始状态和最终输出之间的复制仍有收益。长 K 也不保证更高收益，`96×192×1024` 的 16 轮归约只减少了 5.2%。

### 与 TT-Lang balanced 的差别

TT-Lang 的 [balanced 示例](../../3rdparty/tt-lang/test/python/pipe/test_mcast_matmul.py) 同样把 A、B 分配给两个搬运线程。它对预留的输出块使用 `out_blk += a_blk @ b_blk`，面板内部在 DST 累加，面板之间由 Packer 将当前结果加到 L1 中已有的部分和。它省去了显式读回旧 C 的 `copy_tile`，仍需每轮 pack。这与表中 TileLang 的普通 CB 路径不同。

比较时已将 balanced 改为相同网格、分块和 BF16 DST 设置。12 组中，`row_col + dst` 相对 balanced 的周期降幅中位数为 **4.1%**。在 256³ 上两者为 11,504.5 和 11,754.5，四分位区间有重叠，而且 DM 代码也有差异。这个结果只能说明两套完整实现的表现，不能把全部差值归给累加方式。上游原例每块 256×256 的场景也超出了本表的常驻容量。

## 5. 如何选配置

```python
from examples.tenstorrent.summa import make_summa

# 生成 M=N=K=256 的 PrimFunc。显式固定 BF16，便于复现四组对照。
kernel = make_summa(
    core_m=4, core_n=4,
    block_m=64, block_n=64, block_k=64, k_stages=4,
    input_dtype="bfloat16", accum_dtype="bfloat16", output_dtype="bfloat16",
    dm_schedule="row_col",
    gemm_accumulation="dst",
)
```

当前默认调度也会对满足条件的 BF16 小块选择 DST 常驻。复现表中的 CB 基线请使用下文的基准脚本，它仅在编译 CB 对照组时关闭自动选择。自定义 kernel 可使用 `T.func_attr({"tt.dm_schedule": "row_col", "tt.gemm_accumulation": "dst"})`。两个选项不改变 `T.comm.broadcast` 或 `T.gemm` 的写法。

示例工厂默认 `accum_dtype="float32"`，复现 BF16 基线时应显式指定累加类型。

使用 `default` 做 FP32 累加时，编译器会先检查能否证明完整的 DST 调度。上例每阶段有 2 个 K tile，4 阶段共 8 个。符合条件的串行或流水循环可以在 Wormhole B0 和 Blackhole 上跨阶段保留部分和，完成 8 个 K tile 后写回。如果无法匹配上述调度，Wormhole B0 还可验证单个全 FP32 fragment。该路径要求一个静态 `matmul_block` 覆盖完整 K，每次只覆盖 2 个 K tile 的更新会被拒绝。

| A、B 存储 | DST 累加 | C 存储 | 每核槽数上限 | 256³ 的 row_col + DST 周期 | 最差核相对 L2 误差 |
| --- | --- | --- | ---: | ---: | ---: |
| BF16 | BF16 | BF16 | 8 | 11,504.5 | 0.009392 |
| BF16 | FP32 | BF16 | 4 | 11,503 | 0.001720 |
| FP32 | FP32 | FP32 | 4 | 17,269.5 | 0.001034 |

对长 K 或精度敏感的 BF16 输入，如果每核输出不超过 4 个 tile，建议优先测 **FP32 累加、最后一次 pack 转 BF16**。在 256³ 上它与 BF16 常驻耗时接近，误差更低。纯 BF16 常驻在 K=2048 的测试中，最差核相对 L2 误差达到 0.039592，接近测试上限 0.04。12 组 BF16 性能对照中，balanced 有 11 组的最差核误差更低。改变累加顺序可能改变数值结果。

[精度测试](../../testing/python/tenstorrent/hardware/test_summa_dst.py) 还专门检查了跨阶段舍入。用 1,024 加 14 个单位增量，再在一半列中减去 1,024。FP32 常驻并最终转 BF16 得到 1,040 和 14，若每轮都舍入到 BF16 则得到 1,024 和 0。FP32 DST 保证的是累加路径，Wormhole 的矩阵乘法输入仍可能损失低位尾数。

## 6. 测量与复现

- **版本**　下列提交号对应开发分支 `feat/tenstorrent-row-col` 上的原始测量和修复记录。搬运分工和本地复用对应 `31d2a761`、`ea22841c`。四组对照使用 `0bf2b11a`，报告及原始表由 `4db3ce17` 收录。`ba518b65` 后续补强输出边界、TRISC 执行条件和物理 CB 映射验证。
- **环境**　Wormhole B0 设备 0，1,000 MHz，TT-Lang `4ca4b89d`，TT-Metal `ea042c4a`，HiFi4，双缓冲 DST。使用相同的设备驻留输入、随机种子 29 和预分配的输出。每种实现预热两次，正式测量时轮换起点并交替反转顺序。
- **计时**　按设备 profiler 的 run host ID 分组。每次启动取所有参与核的 BRISC、NCRISC 和三个 TRISC 线程中最晚的 kernel 结束时间减去最早的开始时间。指标不含主机编译和端到端调用开销，也不能把各 RISC 的周期相加。
- **验证范围**　[硬件测试记录](../../testing/python/tenstorrent/hardware/README.md) 包含 26 个原始 SUMMA 用例、92 个 DST 数值与精度用例、18 个 B 先加载的用例。Blackhole 仅做过编译验证。本文表格采用初次测量。另一次 Wormhole 复测使用修复提交 `ba518b65`，12 组 BF16 配置的周期降幅中位数为 47.9%。

在功能分支 worktree 根目录、已配置对应 TileLang 与 TT-Lang 的环境中运行主机回归。

```bash
python -m pytest -q \
  testing/python/tenstorrent/lower/test_tilelang_tenstorrent_dm_schedule.py \
  testing/python/tenstorrent/codegen/test_tilelang_tenstorrent_summa_schedule.py \
  testing/python/tenstorrent/codegen/test_tilelang_tenstorrent_dst_gemm.py \
  testing/python/tenstorrent/device_ir/test_tilelang_tenstorrent_dst_verification.py
```

在具有可用 Wormhole 设备和匹配 TTNN、TT-Metal 环境的主机上，执行数值测试并复测本文的 256³ 对照。每次性能测试使用新的输出目录。

```bash
export PYTHONPATH="$PWD" TT_DEVICE_ID=0 OMP_NUM_THREADS=4
unset TTLANG_COMPILE_ONLY
TILELANG_TT_RUN_EXPERIMENTAL_SUMMA=1 python -m pytest -q -s \
  testing/python/tenstorrent/hardware/test_multicore_summa.py \
  testing/python/tenstorrent/hardware/test_summa_dst.py

python benchmark/tenstorrent/summa_dst.py --case 256-square --precision bf16 \
  --output "build/summa-256-$(date +%s)"
```

[完整测试矩阵与复现命令](../../benchmark/tenstorrent/summa_dst.md) · [计时脚本](../../benchmark/tenstorrent/summa_dst.py) · [搬运策略的适用范围](tenstorrent_lower_composition.md) · [累加精度与验证](tenstorrent_accumulator_precision.md)
