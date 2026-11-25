# llama.cpp x86 CPU 内核补丁（AVX-VNNI / F16）

三个独立的补丁，加快 llama.cpp 在没有 AVX-512 的 Intel CPU 上的矩阵乘法。改动全在 CPU 后端，可以单独应用，也可以一起应用。

- 基于：llama.cpp master `de306972853640223d20ce57a3d9e44f6719d3db`（2026-11-25）。三个补丁在 b11655（`47f5a64a`）上也能应用。
- 结论：0002 和 0003 让 Q4_K_M 模型的预填充（prompt processing）快约 46%，结果逐字节不变，逐字生成不变。0001 在当前 master 上没有收益，只适用于更早的版本。

| 补丁 | 改的文件 | 内容 | 运行时开关 | 在当前 master 上的效果 |
|---|---|---|---|---|
| [0001](patches/0001-ggml-cpu-f16-weights-f32-activations.patch) | `llamafile/sgemm.cpp`（+139 行） | F16 权重 × F32 激活的 tinyBLAS 内核：每批 16 行权重只转换一次，供 36 列复用 | `GGML_F16A_OFF=1` 关闭 | k ≤ 64 时快约 1.7 倍；大矩阵慢一倍以上；整体**不建议在 master 上使用** |
| [0002](patches/0002-ggml-cpu-q4k-gemm-avx-vnni.patch) | `arch/x86/repack.cpp`（+123 行） | 重排后 Q4_K 的 GEMM 改用 AVX-VNNI（`vpdpbusd`） | 无（按编译选项生效） | pp512 约 +28%，逐字节相同 |
| [0003](patches/0003-ggml-cpu-tiled-q5k-q6k-avx-vnni.patch) | `tiled/tiled-kernel.cpp`（+148 行） | tiled 路径的 Q5_K/Q6_K 微内核移植到 256 位 AVX-VNNI | `GGML_TILED_VNNI_OFF=1` 关闭 | 在 0002 之上再约 +14%，逐字节相同 |

## 适用范围

- **0002、0003**：编译时定义了 `__AVX2__` 和 `__AVXVNNI__`、没有定义 `__AVX512F__` 时生效。
  - 适用：Alder Lake、Raptor Lake、Meteor Lake、Arrow Lake、Lunar Lake 等，比如 i3-12100、i7-13700、Core Ultra 5 225U。上游发布包的 `alderlake` 变体会编进这些路径。
  - 行为不变：有 AVX-512 的 CPU（Zen 4/5、Sapphire Rapids 等）照旧走 AVX-512 路径；只有 AVX2 的 CPU 照旧走 AVX2 路径。
- **0001**：AVX2 + FMA + F16C 的构建里，F16 权重 × F32 激活的矩阵乘法先走它。在多模态模型里，主要用于 F16 的视觉编码器。
- **逐字生成**：一次只算 1 个 token，走矩阵–向量路径（gemv、vec_dot），三个补丁都不经过。

## 测试结果（当前 master）

环境：i7-13700，WSL2，静态编译（参数见“使用”），模型为 Qwen3.5-4B Q4_K_M（语言部分）和它的 F16 视觉编码器，6 线程，2026-11-25。master 与补丁版交替运行。测试时机器上有其他负载（load 5–9），绝对值仅供同表比较。

**正确性**：用 `llama-perplexity --kl-divergence-base` 保存一段 1,536 个 token 文本的全部 logits（约 380 MB），三个补丁全开、关掉 0003、master 三者逐字节相同（PPL 都是 15.0076）。

**预填充与生成**（`llama-bench`，轮换 3 轮）：

| 版本 | pp512（tok/s） | tg64（tok/s） |
|---|---|---|
| master | 89.9 / 90.3 / 91.6 | 10.11 / 10.12 |
| + 0002 | 114.6 / 116.3 / 116.5（均值 +28%） | — |
| + 0002 + 0003 | 131.9 / 132.1 / 132.2（均值 +46%） | 10.08 / 10.16（不变） |

**0001 的算子速度**（`test-backend-ops perf -o MUL_MAT`，`type_a=f16, type_b=f32`，默认线程数，两轮取范围）：

| 形状（m, n, k） | master（GFLOPS） | + 0001（GFLOPS） | 变化 |
|---|---|---|---|
| 2048, 512, 16 | 105–106 | 175–179 | 约 1.7 倍 |
| 2048, 512, 64 | 261–263 | 436–447 | 约 1.7 倍 |
| 4096, 8, 14336 | 289–292 | 191–196 | 慢约 33% |
| 4096, 512, 14336 | 528–530 | 248–251 | 慢一倍以上 |
| 4096, 1, 14336 | 37–38 | 39 | 不变（gemv 路径） |

视觉编码器把一张 1600×1200 的图编码成 972 个 token：master 10.4–10.5 s，开 0001 10.7–12.4 s，用 `GGML_F16A_OFF=1` 关掉后 10.2–10.8 s。所以在当前 master 上，0001 没有带来收益。

## 在旧版本上的结果（b11655，2026-11-24/25）

b11655 还没有上游的 [#31854](https://github.com/ggml-org/llama.cpp/pull/31854)。在那个版本上，x86 的 F16 矩阵乘法会先把激活值舍入成 F16，再在内层循环里把两边都转回 FP32，转换指令和乘加抢同一组端口。0001 在这个版本上的作用更大。

| 机器 | 测试 | 原版 | 补丁版 |
|---|---|---|---|
| Core Ultra 5 225U（WSL2），12 线程 | pp1024 | 36.8–40.5 tok/s | + 0002：47.3–53.8（+35%）；+ 0002 + 0003：58.5–63.9（+60%） |
| i7-13700（WSL2），6 线程 | pp1024 | 88.1–91.4 tok/s | + 0002：114.6–117.9（+29%）；+ 0002 + 0003：139.4–140.1（+56%） |
| Core Ultra 5 225U，6 线程 | 视觉编码器编码一张图 | 21.4–21.7 s | + 0001：17.6–19.7 s（约 −10%） |
| i7-13700，16 线程 | 同上 | 8.6–10.1 s | + 0001：8.2–9.8 s（约 −3%） |

在 b11655 上，0001 保留 FP32 激活值，所以结果与原 F16×F16 路径略有不同，生成的文字在约一半的样本上有细小差异，有好有坏，整体持平。当前 master 的上游路径同样保留 FP32 激活值，0001 与它只差累加顺序。

## 原理

- **0002（Q4_K）**：
  - 原内核用 `vpmaddubsw` 先累加到 16 位，大部分指令花在重排、16 位加法和整理行上，最多只能用到 int8 点积上限的约 40%。
  - 新内核每 64 个 k 把 8 列权重的 4 位值解包一次（`vshufps` 0x88/0xDD 加移位和掩码），同一个 tile 的 16 行都复用这份结果。
  - 每行激活取 4 字节广播，用 `vpdpbusd`（复用文件里已有的 `mul_sum_us8_pairs_acc_int32x8`）直接累加到 32 位。
  - 列顺序是 0,1,4,5,2,3,6,7，这个排列的逆排列就是它自己，写回时用同一个 `perm` 换回。
  - 原内核每个 16 位通道最多累加 16 个乘积，绝对值不超过 16 × 15 × 128 = 30,720，不会溢出。所以两种算法的整数结果相同；浮点部分的运算和顺序照搬原内核，结果逐字节相同。
- **0003（Q5_K/Q6_K tiled）**：
  - 上游只有 AVX-512 VNNI 版本，没有 AVX-512 的 CPU 走 AVX2 路径。
  - 这里把那个微内核移植到 256 位 AVX-VNNI：激活值做 16×16 的 int32 转置；每轮算 8 行权重 × 8 列；Q6_K 的偏移用 bsums 扣除；最后的浮点运算与原 AVX2 内核顺序相同。
  - 与上游一样，只在至少 8 行时使用（`ggml_tiled_min_batch`）。
- **0001（F16 × F32）**：每个任务把 16 行 F16 权重转换成 FP32，放进线程本地缓冲区，再用 4×3 的 FMA 块算 36 列。k 很大时这块缓冲区放不进 L2，这就是它在大矩阵上变慢的原因（推测，未用硬件计数器证实）。

## 使用

```sh
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout de306972853640223d20ce57a3d9e44f6719d3db
git apply /path/to/patches/0002-ggml-cpu-q4k-gemm-avx-vnni.patch /path/to/patches/0003-ggml-cpu-tiled-q5k-q6k-avx-vnni.patch
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX_VNNI=ON -DGGML_BMI2=ON
cmake --build build -j
```

- 在要运行的机器上直接编译时，也可以用 `-DGGML_NATIVE=ON`。
- 0001 只建议用在 #31854 之前的版本上。
- 复现逐字节比较：两个版本各运行一次 `llama-perplexity -m model.gguf -f text.txt -c 512 -b 512 -ub 512 --chunks 3 -t 6 --kl-divergence-base logits-X.bin`，再用 `cmp` 比较。

## 限制

- 只在 WSL2 下的 Intel 机器上测过：没测过非 WSL 的真机、AMD 和 MSVC 编译，也没跑过上游的完整 CI。
- `test-backend-ops` 测不到 0002 和 0003：测试里的权重不经过 repack 或 tiled 的重排，走的是另一条路径。这两个补丁的速度只能用 `llama-bench` 和 perf 采样来看。

## 与上游的关系（截至 2026-11-25）

- **0002**：上游还没有。相关的开放 PR：
  - [#29397](https://github.com/ggml-org/llama.cpp/pull/29397)：同一函数的 AVX-512 VNNI+VBMI 版本；
  - [#22525](https://github.com/ggml-org/llama.cpp/pull/22525)：AVX-512 路径的数据准备优化；
  - [#23309](https://github.com/ggml-org/llama.cpp/pull/23309)：生成阶段 gemv 的 AVX-VNNI 优化。

  它们与 0002 互不冲突。
- **0003**：与开放中的 [#30991](https://github.com/ggml-org/llama.cpp/pull/30991) 重复，后者覆盖 13 种量化格式。
- **0001**：思路已由 [#31854](https://github.com/ggml-org/llama.cpp/pull/31854)（2026-11-08 合并）以更通用的方式进入上游。
- 提交给上游时注意：llama.cpp 规定 PR 描述、提交说明和回复评审必须由本人撰写，不能用 AI 生成。
