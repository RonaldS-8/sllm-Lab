<div align="center">

# sllm-Lab

**RK3588、QCS9075 端侧大模型推理：llama.cpp 加速补丁**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![llama.cpp](https://img.shields.io/badge/llama.cpp-b11655-orange.svg)](https://github.com/ggml-org/llama.cpp/tree/47f5a64ae12833b9092c6c47b54aa9f310c4f6f1)
[![Platform](https://img.shields.io/badge/platform-RK3588%20%7C%20QCS9075%20%7C%20x86-lightgrey.svg)](#性能)
[![Model](https://img.shields.io/badge/model-Qwen3.5--4B-green.svg)](https://huggingface.co/Qwen/Qwen3.5-4B)

[性能](#性能) ·
[快速开始](#快速开始) ·
[补丁列表](#补丁列表) ·
[获取完整框架](#获取完整框架) ·
[参与贡献](#参与贡献) ·
[许可证](#许可证)

</div>

---

我们在 RK3588（4×A76 + 4×A55、Mali-G610、3 核 NPU）上做 CPU、GPU、
NPU 统一调度的端侧推理框架，只存一份 Q4 GGUF 模型。**sllm-Lab 是这个
框架中可开源的部分**：对 llama.cpp 本身的改进，可以单独应用到上游
llama.cpp。

- RK3588：NPU/GPU 后端等闭源部分不在本库，这里是 CPU 和投机解码的补丁。
- QCS9075：NPU 用的是上游自带的 Hexagon 后端，对它的改进也在本库，见
  [patches/qcs9075/](patches/qcs9075/README.md)。

两个平台用的 llama.cpp 提交不同，补丁不能混用。

## 亮点

- **预填充约 121 tok/s**：完整框架在 RK3588 上跑 Qwen3.5-4B Q4_K_M，是
  原生 CPU llama.cpp 的 6.7 倍；1024 token 时是原生 RKLLM 的 2.1 倍。
  上下文到 3072 时仍有 93 tok/s。
- **出字约 10 tok/s**：用模型自带的 MTP 头做投机解码，不需要另一个草稿
  模型，比原生 llama.cpp 的 MTP 快 66–79%，约为 RKLLM 的 2.7–2.9 倍。
- **一份模型，内存不涨**：直接用 GGUF，不需要另转 `.rkllm`；运行时占用
  2.91–2.96 GB，比原生 CPU llama.cpp 的 3.01 GB 还少。
- **加速不损精度**：完整框架的困惑度（PPL）16.34，原生 CPU llama.cpp 为
  16.61；我们早期 NPU 直接 int8、不处理异常值的版本是 17.06。
- **QCS9075 上出字约 25 tok/s**：完整框架比同一版本的原生 llama.cpp 快约
  37%，连续对话的首字时间约为一半，两边都开 MTP。
- **结果可核对**：大部分 CPU 内核改动与原实现逐位一致，每个补丁都写明
  是否改变输出。

## 性能

先是 RK3588 的数字，QCS9075 的见[本节末尾](#qcs9075-性能)。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)"
            srcset="docs/images/prefill-dark.svg">
    <img alt="预填充速度对比" src="docs/images/prefill-light.svg" width="760">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)"
            srcset="docs/images/decode-dark.svg">
    <img alt="出字速度对比" src="docs/images/decode-light.svg" width="760">
  </picture>
</p>

Qwen3.5-4B Q4_K_M，正点原子 ATK-DLRK3588，单位 tok/s：

| 方案 | 预填充 pp512 | 出字 tg128 | MTP 投机，猜 1 个 |
|---|---:|---:|---:|
| **sllm 完整框架** | **约 121** | **7.11–7.24** | **9.81–10.23** |
| 原生 llama.cpp b13156，CPU | 18.1 | 6.48 | 5.70–5.92 |
| 原生 RKLLM 1.3.1，NPU W8A8 | 47.2–50.4 ¹ | 3.54–3.67 | — ² |

¹ 输入 1024 token；同为 1024 token 时 sllm 为 105.3–105.9（12-14）。
² RKLLM 1.3.1 上投机解码不可用。

- 长上下文预填充（pp512）：上下文 1024 / 2048 / 3072 时 sllm 为
  112 / 101 / 93。
- 长提示与带图（完整框架的服务）：2796 token 的文档提问，首字 28.2 s；
  972 token 的图，首字 19.8 s，其中图像编码 9.2 s。
- 上下文 512 时出字（12-14）：sllm 6.80–6.91，原生 llama.cpp 6.23。
- MTP：3 段提示分别为 sllm 10.07–10.23 / 9.81–10.07 / 9.97–10.20，
  原生 llama.cpp 5.71 / 5.92 / 5.70，速度随提示内容变化。
- 内存（MemAvailable 降幅，1024 token 提示，12-14）：sllm 2.91–2.96 GB，
  原生 llama.cpp 3.01 GB。
- 精度：困惑度（PPL）见下表；与纯 CPU 输出的平均 KL 散度 0.016，
  top-1 一致 95.1%。

| 配置 | PPL（4 块） | PPL（全文） |
|---|---:|---:|
| **sllm 完整框架** | **16.34** | **21.83** |
| 原生 llama.cpp b13156，CPU | 16.61 | 21.98 |
| 早期版本：NPU 直接 int8，不处理异常值 | 17.06 | — |

PPL 越低越好。同一篇中文文档（ctx 512），`llama-perplexity`；全文 PPL
的误差约 ±1.1。最后一行是我们自己的早期版本，说明直接量化会明显抬高
PPL。原生 RKLLM 的 PPL 未测。

- 稳定性（12-14）：NPU 600 MHz 下 60 轮连续压测 60/60；首次请求
  （406 token 提示）预填充 4.61–4.69 s。
- 表中第一行是完整框架（含闭源部分）的数字；只打本库补丁时速度低于此。

<details>
<summary>测试条件</summary>

| 项 | 条件 |
|---|---|
| 板子 | ATK-DLRK3588，8 GB LPDDR4X（纯读约 22 GB/s），Debian 13，桌面 UI 停掉 |
| 线程 | `-t 4 -C f0`（4 个 A76） |
| NPU / GPU | NPU 600 MHz，GPU 上限 1 GHz |
| 预填充、出字 | `llama-bench -p 128,512,1024 -n 128 -d 0,512 -r 3`；sllm 12-23 另加 `-fa 1`、`-d 1024,2048,3072` |
| MTP，原生 llama.cpp | `llama-speculative-simple -c 4096 -n 256 --temp 0 --top-k 1` |
| | `--spec-type draft-mtp --spec-draft-n-max 1` |
| MTP，sllm | 完整框架自带的程序，每步猜 1 个，贪心，生成 128 token，3 轮 |
| MTP 提示 | 一篇中文文档的 3 段，各 1500 字节（p1 为 406 token） |
| 日期 | sllm：2026-12-23（标了 12-14 的除外）；原生 llama.cpp b13156：2026-12-11；原生 RKLLM：2026-11-26 |
| RKLLM | 沿用 11-26 数据，当时 NPU 频率未记录；DDR 1560 MHz |

贪心采样下投机解码的每个 token 都由主模型验证。上表的 MTP 数字测于 0037、
0038 之前，那时验证批与逐 token 不保证逐位一致，个别接近平票的位置会走向
不同的文本，精度不变；打上这两个补丁后见补丁列表的脚注 ⁵。数字只在这
一块板子上测过，温度与后台负载会让出字慢几个百分点。

</details>

### QCS9075 性能

Qwen3.5-4B Q4_K_M，两边都用 NPU、都开 MTP 每步猜 1 个，2026-12-26：

| 项目 | **sllm 完整框架 0.3.0** | 原生 llama.cpp `1d113fe` |
|---|---:|---:|
| 出字（tok/s） | **24.95–24.98** | 18.22–18.23 |
| 短问题，首字（ms） | **234** | 337 |
| 连续对话，第 2 轮起的首字（ms） | **266** | 508–509 |
| 约 900–1000 token 的文档，追问的首字（ms） | **243** | 548 |
| 1241 token 的提示，首字（ms） | **806–808** | 867–869 |
| 和 NPU 共享的内存（MiB） | **4014** | 4468 |

**只问一个问题时，原生 llama.cpp 关掉缓存，首字比我们短**
（`--cache-ram 0 --ctx-checkpoints 0`，这样设置时没有测连续对话）：

| 提示长度（token） | sllm 完整框架，首字 | 原生，关掉缓存，首字 |
|---:|---:|---:|
| 42 | 235 ms | 225 ms |
| 85 | 249 ms | 179 ms |
| 357 | 346 ms | 276 ms |
| 1241 | 807 ms | 746 ms |

- 回答：40 道有标准答案的题，两边都对 39 道；一张票据的 3 个问题，两边都对。
  测速的 50 个回答里 40 个逐字相同，其余措辞不同。
- 精度：完整框架没有单独测困惑度。原生 llama.cpp 打上本库的补丁后是
  6.4128，不打也是 6.4128，纯 CPU 是 6.4179（误差约 ±0.36）。
- 完整框架含闭源部分；只打本库补丁时速度低于此。

<details>
<summary>测试条件</summary>

| 项 | 条件 |
|---|---|
| 板子 | QCS9075，36 GB 内存，风扇全速，NPU 不超过 77 °C |
| 共同设置 | 同一个模型文件，1 人使用，上下文 4096，8 线程，贪心，关闭思考 |
| 原生 llama.cpp | `llama-server`，命令见 [patches/qcs9075/README.md](patches/qcs9075/README.md#运行)，不设 `GGML_HEXAGON_MM_PIPE_ROWS`（那是补丁才有的） |
| sllm | 自带的服务，`--mtp 1`；默认设置可能不同 |
| 出字 | 16 个短问题，每个生成 75 token，不含第一个 token |
| 首字 | 从发出请求到收到第一段文字；短问题和各长度取中位数，对话和文档取平均 |
| 重复 | 各启动两次，表中是两次的范围，相同时只写一个数 |
| 困惑度 | `llama-perplexity`，llama.cpp 的 `docs/build.md`，8 块，每块 512 token |

同一次开机内测完。两个程序不是交替跑的，前后约隔 25 分钟；中间用同一个程序
在前后两轮各测两次，出字平均相差 0.7%。只在这一块板子上测过。

</details>

## 快速开始

### 环境

- llama.cpp 提交 `47f5a64`（b11655）的源码；
- CMake 3.18+、GCC/Clang；
- ARM 补丁面向 AArch64（RK3588 等），x86 补丁面向有 AVX-VNNI、
  没有 AVX-512 的 Intel CPU。两组互不依赖。

**QCS9075 用另一个 llama.cpp 提交**（`1d113fe`），编译和运行见
[patches/qcs9075/README.md](patches/qcs9075/README.md)。以下是 RK3588 和 x86 的。

### 应用补丁并编译

```sh
git clone https://github.com/ggml-org/llama.cpp
git clone https://github.com/RonaldS-8/sllm-Lab
cd llama.cpp
git checkout 47f5a64ae12833b9092c6c47b54aa9f310c4f6f1
for p in ../sllm-Lab/patches/0*.patch; do git apply "$p"; done
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4 --target llama-bench llama-speculative-simple
```

x86 补丁换成 `../sllm-Lab/patches/x86/*.patch`。

### 运行 MTP 投机解码

Qwen3.5 自带 MTP 头，一个 GGUF 即可：

```sh
./build/bin/llama-speculative-simple -m Qwen3.5-4B-Q4_K_M.gguf \
    -f prompt.txt -n 256 -t 4 -C f0 --temp 0 --top-k 1 \
    --spec-type draft-mtp
```

`llama-server` 接受同样的 `--spec-type` 参数；本页数字均用
`llama-speculative-simple` 测得。

| 参数 / 环境变量 | 作用 | 默认 |
|---|---|---|
| `LLAMA_MTP_HEAD_ROWS=n` | 草稿头只算前 n 个词，0 为全部 | 131072 |
| `LLAMA_MTP_FUSE_CATCHUP=0\|1` | MTP 补算并入下一次起草 | 适用时开 |
| `--spec-draft-n-max n` | 每步猜几个 token | 1 |
| `GGML_CPU_FA_GROUP=0\|1` | 出字注意力按 KV 头分组（0022） | 1 |

取值非法时程序报错退出，不会悄悄改用默认值。

## 补丁列表

### ARM、Qwen3.5 与投机解码（`patches/`）

| 补丁 | 内容 | 输出 |
|---|---|---|
| 0002 | `concat_f32` 按行分线程（73→19 ms/层） | 逐位不变 |
| 0003 | qwen35：DeltaNet 卷积融合 | 逐位不变 |
| 0004 | 调度器：无权重算子可由加速后端认领 | 无加速后端时无变化 |
| 0005 | qwen35：出字时 DeltaNet 状态原地更新 | 逐位不变（Arm） |
| 0006 | AArch64 更快的 Q6_K 点积（18.6→21.4 GB/s） | 逐位不变 |
| 0007、0010、0012、0016 | Q4_K/Q6_K 一行权重供 1–4 列 | 逐位不变 |
| 0008、0018 | qwen35：投机模式下原地更新与融合卷积 | 逐 token 计算不变 |
| 0009 | 注意力 2–4 行按 KV 分段 | 与单 token 一致 |
| 0011 | MTP 草稿头只算前 N 个词 | 输出文本不变 |
| 0013 | 有 RKNPU 后端时 32 token 热身 | 无该后端时无变化 |
| 0014 | MTP 补算与下一次起草合并 | 输出文本不变 |
| 0017 | 默认每步猜 1 个（上游默认 3） | 输出文本不变 |
| 0019 | 绑定的输出矩阵复用 `token_embd`，Qwen3.5-4B 省约 0.5 GB | 输出不变 |
| 0022 | FA 出字按 KV 头分组、按地址读 KV（深度 2048 出字 +19%） | 求和顺序变化 ³ |
| 0025 | MTP：文本与图像嵌入混在一个批里时，草稿上下文按同类段分开解码 | 只影响混合批 |
| 0026 | MTP 起草器状态随提示检查点一起保存与恢复 | 不存取状态时无变化 |
| 0028 | MTP 按起草器的把握决定每步猜几个（`p_keep`、`p_next2`、`p_next3`，调用方设置） | 默认 0，不生效 |
| 0031 | qwen35：出字与投机小批量的 DeltaNet 卷积和状态写回合成一个算子 | 未单独测 |
| 0032 | qwen35：草稿头 logits 的补齐合成一个算子 | 未单独测 |
| 0033 | AArch64 批量 FA：K/V 每块打包一次、半精度计算（512 行 2560 位置 365→116 ms） | 数值变化，KLD 持平 ⁴ |
| 0034 | qwen35：状态在 GPU 类设备上时，不用只能在 CPU 上跑的原地算子（否则状态更新丢失） | 状态在 CPU 时无变化 |
| 0036 | MTP：起草器只处理本批里有输入的序列，别的序列的行留着 | 单序列无变化 |
| 0037 | 出字注意力按固定位置分段，求和顺序只由位置决定 | 求和顺序变化 ⁵ |
| 0038 | qwen35：两个融合卷积按同样的顺序舍入 | 投机与逐 token 逐位一致 ⁵ |
| 0039 | qwen35：DeltaNet 状态原地更新支持一批里有多条序列 | 与单独算一致 ⁶ |
| 0040 | 出字注意力支持多条序列，每条与单独出字一样（与 0039 一起，2–3 条合批出字约 +10%） | 与单独算一致 ⁶ |
| 0041 | MTP：不起草的几步先留着行，下次起草时一起补算 | 输出文本不变 |
| 0042 | AArch64 重排的 Q6_K、Q8_0：满 4 列的内核与单列内核舍入一致 | 单列逐位不变，批量末位变化 ⁶ |

³ 只改出字与投机验证（1–4 行）的注意力，PPL 用的批量路径不经过它；
求和顺序不同，greedy 文本会在某处与原路径分开（逐 token 出字约 3.7 KB
后，MTP 投机约 100 字节后）。
⁴ 半精度计算、F32 累加，V 很大时缩短每次的半精度求和以免溢出；
greedy 文本会在某处与原路径分开。完整框架上平均 KLD 0.0164 → 0.0161、
top-1 95.10% → 95.08%，在误差（±0.0026）以内。
⁵ 只打本库补丁、只用 CPU 实测：4B 模型在有 1–3 个回退槽与没有时，提示
40 token 后再解码 1、2、4 个，300 token 后再解码 4 个，logits 都逐位相同。
与打 0037 之前相比，greedy 文本会在某处分开；PPL 用的批量路径不经过它。
⁶ 同样条件，3 条序列各出 1、2 个 token：合批与单独算逐位相同。0042 之前，
一批满 4 个 token 时上游的 Q6_K 内核多舍入一次，末位不同。F32、F16 权重
走 llamafile 内核，满 4 列（F16 满 8 列）仍会不同，编译时加
`-DGGML_LLAMAFILE=OFF` 可避免。只在带 dotprod、没有 i8mm 的 Arm 上测过。
0042 不改单列内核，出字速度不变；批量末位变化后，PPL（只打本库补丁，4 块）
16.53 → 16.55，误差 ±1.67。

`GGML_CPU_FA_GROUP=0` 关掉 0022，走原来的逐行路径。编号 0001、0015、
0020、0021、0023、0024、0027、0029、0030、0035 不在本库。补丁按编号顺序应用。

### QCS9075（`patches/qcs9075/`）

12 个补丁，基于 llama.cpp `1d113fe`，编号只在该目录内有效：

| 补丁 | 内容 |
|---|---|
| 0011、0014、0025、0028 | MTP 投机解码：`patches/` 里同号补丁按新底版改写 |
| 0201、0202 | Hexagon 后端：按名字设置参数；能读权重的前若干行（0011 需要） |
| 0203、0206 | 小批次边算边搬权重（0206 默认关） |
| 0205 | NPU 侧取请求时不用阻塞式等待 |
| 0208、0209、0211 | 内存：设上限、超过时报错；去掉两处多占的内存 |

每个补丁对输出的影响、怎么关、已知限制，见
[patches/qcs9075/README.md](patches/qcs9075/README.md)。

### x86（`patches/x86/`）

没有 AVX-512 的 Intel CPU 上，Q4_K_M 预填充约 +46%，结果逐字节不变；
在 b11655 与 2026-11-25 的 master 上都能应用。详见
[patches/x86/README.md](patches/x86/README.md)。

## 仓库结构

```text
sllm-Lab/
├── patches/           ARM、Qwen3.5、投机解码补丁（git format-patch）
│   ├── qcs9075/       QCS9075 补丁及说明（另一个 llama.cpp 提交）
│   └── x86/           x86 AVX-VNNI / F16 内核补丁及说明
├── docs/images/       README 用图
├── .github/           Issue 与 PR 模板
├── CONTRIBUTING.md    贡献规范
└── LICENSE            MIT
```

## 获取完整框架

本库只含可开源的部分。完整框架（RK3588 和 QCS9075 都有）不公开，保留所有
权利，也不适用本库的 MIT 许可证。需要的话请联系作者：

- 提 Issue，选择"获取完整框架 / 商务合作"模板，写明用途、硬件与模型；
- 或发邮件到 song.s.z@outlook.com。

## 参与贡献

欢迎提交 Issue 和 Pull Request。提交前请先读
[CONTRIBUTING.md](CONTRIBUTING.md)，要点如下：

- **Issue**：用模板分类提交（缺陷、性能、功能建议、获取完整框架），
  写清楚板子与 CPU、系统与内核、llama.cpp 提交号、打了哪些补丁、完整
  命令和日志。
  性能问题请附测试条件。一个 Issue 只说一件事。
- **Pull Request**：
  - 一个 PR 只做一个改动，对应一个补丁文件；
  - 补丁用 `git format-patch` 基于 `47f5a64` 生成，编号从 0100 起；QCS9075 的
    基于 `1d113fe`，放在 `patches/qcs9075/`，编号从 0300 起；
  - 说明是否改变输出（逐位不变，或给出困惑度 / KL 散度），并附改动前后
    的速度与测试条件；
  - 非法输入要明确报错，不允许悄悄回退到默认值。
- 安全问题请不要公开提 Issue，请在本库 Security 页面用
  "Report a vulnerability" 私下报告。

## 许可证

本库以 [MIT](LICENSE) 许可证发布。补丁修改的 llama.cpp / ggml 同为 MIT，
版权归 The ggml authors。提交到本库的贡献同样按 MIT 许可证发布。
MIT 只适用于本库里的内容，不包括完整框架。

## 贡献者

RonaldS-8 · lyy26299 · Cyh28
