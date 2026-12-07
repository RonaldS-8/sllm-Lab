# sllm-Lab：RK3588 上的 llama.cpp 加速补丁

我们在 RK3588（4×A76 + 4×A55、Mali-G610、3 核 NPU）上做 CPU、GPU、
NPU 统一调度的端侧推理框架，模型为 Qwen3.5-4B Q4_K_M。本库公开其中
对 llama.cpp 本身的改进：ARM CPU 内核、Qwen3.5 的 DeltaNet 层、
MTP 投机解码，以及一组 x86 AVX-VNNI 内核。这些是框架中可开源的部分；
NPU/GPU 后端等闭源部分不在本库。

- 基于 llama.cpp b11655（提交 `47f5a64`），补丁按编号顺序应用。
- 许可证 MIT，与 llama.cpp 相同。

## 效果

完整框架预填充约 **115 tok/s**，是原生 CPU llama.cpp 的 6.7 倍；出字
最高约 **8.2 tok/s**，比原生 llama.cpp 快 22–28%，约为原生 RKLLM 的
2 倍。预填充靠的是闭源的 NPU/GPU 部分，本库不含。

| 方案 | 预填充 pp512 | 出字 tg128 | MTP 投机，猜 1 个 |
|---|---|---|---|
| 我们的框架（完整） | 114.0–115.9 | 7.03 | 7.85–8.18 |
| 原生 llama.cpp b11655，CPU | 17.25 | 6.41 | 5.30 |
| 原生 RKLLM 1.3.1，NPU W8A8 | 47.2–50.4（1024 token） | 3.54–3.67 | — |

单位 tok/s。

- 同为 1024 token 时，我们的预填充为 104–105 tok/s，是 RKLLM 的
  2.1 倍，且不需要另转一份 `.rkllm` 模型。
- 上下文 512 时出字：我们 6.70，原生 llama.cpp 6.12。
- MTP 用 Qwen3.5 自带的 MTP 头：同一段提示（p1）我们 7.85，原生
  llama.cpp 5.30；3 段提示的接受率 79–88%，速度随提示内容变化。
  RKLLM 1.3.1 上投机解码不可用。
- 精度：与纯 CPU 输出的平均 KL 散度 0.0245，top-1 一致 95.0%，
  4 块困惑度与纯 CPU 持平。
- 稳定性：20 轮连续压测 20/20。
- 首次请求（406 token 提示）预填充 4.61–4.69 s。
- 只打本库补丁、不带闭源部分时，速度低于上表；上表是完整框架的数字。

## 补丁

ARM、Qwen3.5 与投机解码（`patches/`）：

| 补丁 | 内容 | 结果是否逐位不变 |
|---|---|---|
| 0002 | `concat_f32` 按行分线程（DeltaNet 卷积输入 73→19 ms/层） | 是 |
| 0003 | qwen35：DeltaNet 卷积融合，不再拼接转置后的输入 | 是 |
| 0004 | 调度器：无权重的算子也可由加速后端经 `offload_op` 认领 | 无加速后端时无变化 |
| 0005 | qwen35：出字时 DeltaNet 状态在缓存里原地更新 | 是（Arm） |
| 0006 | AArch64 更快的 Q6_K 点积（18.6→21.4 GB/s） | 是 |
| 0007、0010、0012、0016 | Q4_K/Q6_K 一行权重解包一次供 1–4 列（投机验证） | 是 |
| 0008、0018 | qwen35：投机模式下也原地更新、融合卷积，快照直写 | 逐 token 计算不变 |
| 0009 | 注意力 2–4 行也按 KV 分段 | 与单 token 算法一致 |
| 0011 | MTP 草稿头只算前 `LLAMA_MTP_HEAD_ROWS` 个词（默认 131072） | 输出文本不变 |
| 0013 | 有 RKNPU 后端时用 32 token 热身 | 无该后端时无变化 |
| 0014 | MTP 补算与下一次起草合成一张图 | 输出文本不变 |
| 0017 | 默认每步猜 1 个（上游默认 3） | 输出文本不变 |

编号 0001（NPU 后端注册）与 0015（已放弃）不在本库。

x86（`patches/x86/`，基于 b11655 与 2026-11-25 的 master 均可应用）：
没有 AVX-512 的 Intel CPU 上 Q4_K_M 预填充约 +46%，结果逐字节不变，
详见 [patches/x86/README.md](patches/x86/README.md)。

## 使用

```sh
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp && git checkout 47f5a64
for p in /path/to/sllm-Lab/patches/0*.patch; do git apply "$p"; done
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4 --target llama-bench llama-speculative-simple
```

ARM 补丁与 x86 补丁互不依赖，可只打其中一组。

MTP 投机解码（Qwen3.5 自带 MTP 头，不需要另一个草稿模型）：

```sh
./build/bin/llama-speculative-simple -m Qwen3.5-4B-Q4_K_M.gguf \
    -f prompt.txt -n 256 -t 4 -C f0 --temp 0 --top-k 1 \
    --spec-type draft-mtp
```

`llama-server` 接受同样的 `--spec-type` 参数；本页的数字都用
`llama-speculative-simple` 测得。

| 环境变量 | 作用 |
|---|---|
| `LLAMA_MTP_HEAD_ROWS=n` | 草稿头只算前 n 个词，默认 131072，0 为全部 |
| `LLAMA_MTP_FUSE_CATCHUP=0\|1` | MTP 补算并入下一次起草，适用时默认开 |
| `--spec-draft-n-max n` | 每步猜几个，默认 1 |

## 测试方法

板子正点原子 ATK-DLRK3588（RK3588，4×A76 + 4×A55，8 GB LPDDR4X，
实测纯读约 22 GB/s），Debian 13，桌面 UI 停掉；模型 Qwen3.5-4B Q4_K_M
（一份 GGUF）。

| 项 | 条件 |
|---|---|
| 线程 | `-t 4 -C f0`（4 个 A76） |
| NPU / GPU | NPU 600 MHz，GPU 上限 1 GHz |
| 预填充、出字 | `llama-bench -p 512 -n 128 -d 0,512 -r 3` |
| MTP | `llama-speculative-simple -c 4096 -n 256 --temp 0 --top-k 1` |
| | `--spec-type draft-mtp --spec-draft-n-max 1` |
| MTP 提示 | 一篇中文文档：p1 前 1500 字节（406 token）、p2 第 120–400 行、 |
| | p3 第 30–119 行，各跑 1 次 |
| 日期 | 我们的框架与原生 llama.cpp：2026-12-07，同一块板 |
| | 原生 RKLLM：2026-11-26，同一块板，输入 1024 token |

- 贪心采样下，投机解码的每个 token 都由主模型验证；但 2 个 token 的
  验证批与逐 token 在 CPU 上不保证逐位一致，个别接近平票的位置会走向
  不同的文本，精度不变。
- 数字只在这一块板子上测过；温度、后台负载（例如桌面 UI 占用内存）
  会让出字慢几个百分点。

## 贡献者

RonaldS-8、lyy26299、Cyh28。
