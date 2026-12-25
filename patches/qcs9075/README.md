# llama.cpp QCS9075 补丁（Hexagon NPU、MTP）

12 个补丁，让上游 llama.cpp 自带的 Hexagon 后端在高通 QCS9075 上能用 MTP 投机
解码，并减少小批次的等待和内存占用。

- 基于：llama.cpp `1d113fe07aaf9ab8cd2348b386df10c6df711374`。和 `patches/` 用的
  `47f5a64`（b11655）**不是同一个提交**，两组补丁不能混用。
- 编号只在本目录内有效，引用时写 `qcs9075/0203` 这样。0011、0014、0025、0028 和
  `patches/` 里同号的补丁是同一个功能，按这个底版改写（0028 没有变）。
- 只在一块板、一个模型上验证过：QCS9075，36 GB 内存；Qwen3.5-4B Q4_K_M，带 MTP 层。

## 补丁

| 补丁 | 内容 | 对输出的影响 | 怎么关 |
|---|---|---|---|
| 0011 | MTP 草稿头只算前 N 个词；需要 0202 | 只影响草稿，主模型照样逐个验证 | `LLAMA_MTP_HEAD_ROWS=0` |
| 0014 | MTP 补算与下一次起草合并 | 同上 | `LLAMA_MTP_FUSE_CATCHUP=0` |
| 0025 | 图文混合的提示词，MTP 分段补算；没有它，开 MTP 时第一张图就失败 | 只影响混合批 | 不打这个补丁 |
| 0028 | MTP 按起草器的把握决定每步猜几个，由调用方设置 | 默认不生效 | 默认就是关 |
| 0201 | 程序可以按名字设置后端参数，取值不对时报错 | 无 | 不调用即可 |
| 0202 | NPU 能直接读权重“前若干行”的视图 | 修正错误：没有它，0011 的草稿全是错的 | 不打 0011、0202 |
| 0203 | 2–16 行的批次提前取权重 | 算法不变，没有单独做逐位比较 | 不打这个补丁 |
| 0205 | NPU 侧取请求时不用阻塞式等待 | 测试中回答逐字相同 ¹ | 不打这个补丁 |
| 0206 | 小批次的矩阵乘也边算边搬权重 | 测试中回答逐字相同 ¹ | 默认是关，设 `GGML_HEXAGON_MM_PIPE_ROWS=1` 才开 |
| 0208 | 每个设备的内存可以设上限，超过或映射失败时报错，不再崩溃 | 无 | 默认不设上限 |
| 0209 | 两个设备是同一对 NPU 时，不开流水线并行，省内存 | 测试中回答逐字相同 ¹ | `LLAMA_PIPELINE_PARALLEL=1` |
| 0211 | 几条序列的状态不再按权重的分块预留内存 | 测试中回答逐字相同 ¹ | `GGML_HEXAGON_F32_TILE_ROWS=2` |

¹ 2026-12-24 在我们的完整框架里，用少量请求单独开关对比。全部打上后和原版的
对比见[验证结果](#验证结果)。

0205、0206 和 lyy26299 共同完成。

依赖：0011 要和 0202 一起打；0206、0211 要先打 0201。按编号顺序全部应用即可。

**0209 对所有多设备的机器都生效。** 如果你的几个设备不是同一颗硬件，请设
`LLAMA_PIPELINE_PARALLEL=1`，恢复上游的做法。

## 编译

需要 Docker。用 llama.cpp 指定的工具链镜像和它自带的预设：

```sh
git clone https://github.com/ggml-org/llama.cpp
git clone https://github.com/RonaldS-8/sllm-Lab
cd llama.cpp
git checkout 1d113fe07aaf9ab8cd2348b386df10c6df711374
for p in ../sllm-Lab/patches/qcs9075/0*.patch; do
    git apply "$p" || break
done
cp docs/backend/snapdragon/CMakeUserPresets.json .
image=$(python3 ggml/src/ggml-hexagon/toolchain.py image --target linux)
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/workspace" \
    -w /workspace -e HOME=/tmp --platform linux/amd64 "$image" sh -c '
    cmake --preset arm64-linux-snapdragon-release -B build \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF \
        -DLLAMA_USE_PREBUILT_UI=OFF &&
    cmake --build build -j 4 --target llama-server htp-v73'
```

把程序和库放进一个目录，再整个传到板上：

```sh
mkdir -p pkg/bin pkg/lib
cp build/bin/llama-server pkg/bin/
cp -P build/bin/lib*.so* pkg/lib/
cp build/ggml/src/ggml-hexagon/libggml-htp-v73.so pkg/lib/
tar czf pkg.tgz pkg
```

库之间有符号链接，请在板上解开这个压缩包，不要在 Windows 上解开再传。

## 运行

一个会话只能用约 3 GB 地址空间，所以把同一对 NPU 分成两个逻辑设备，各放一半层：

```sh
export LD_LIBRARY_PATH=$PWD/pkg/lib ADSP_LIBRARY_PATH=$PWD/pkg/lib
export GGML_HEXAGON_DEVICES='HTP0[0-1:0],HTP1[0-1:1]'
export GGML_HEXAGON_OPPOLL=1 GGML_HEXAGON_MM_PIPE_ROWS=1
pkg/bin/llama-server -m Qwen3.5-4B-Q4_K_M.gguf \
    --device HTP0,HTP1 -ngl 99 -sm layer -ts 1,1 -t 8 \
    -np 1 -c 4096 -b 2048 -ub 1024 \
    --spec-type draft-mtp --spec-draft-n-max 1
```

模型文件要带 MTP 层，本库不提供。看图时再加一个逻辑设备给视觉编码器：
`GGML_HEXAGON_DEVICES` 后面加 `,HTP2[0-1:2]`，命令加
`--mmproj <文件> -mmdev HTP2 --image-max-tokens 1024`。

| 环境变量 | 作用 | 默认 |
|---|---|---|
| `LLAMA_MTP_HEAD_ROWS=n` | 草稿头只算前 n 个词，0 为全部（0011） | 131072 |
| `LLAMA_MTP_FUSE_CATCHUP=0\|1` | MTP 补算并入下一次起草（0014） | 适用时开 |
| `LLAMA_PIPELINE_PARALLEL=0\|1` | 1 为上游的流水线并行（0209） | 0 |
| `GGML_HEXAGON_MM_PIPE_ROWS=n` | 每颗 NPU 分到 n 行起，边算边搬权重；0 为上游的规则（0206） | 0 |
| `GGML_HEXAGON_MBUF=动态,静态,总量` | 第三个数是每个设备的内存上限，0 为不限（0208） | 总量 0 |
| `GGML_HEXAGON_F32_TILE_ROWS=n` | 不到 n 行的 F32 矩阵不预留分块，2 为上游的做法（0211） | 16 |

前三个取值不对时程序报错退出。`GGML_HEXAGON_*` 用环境变量设置时，仍按上游的方式
解析，写错了不一定报错。

## 验证结果

2026-12-26 在板上测，两边都是上游的 `llama-server`，用上面的命令（原版不设
`GGML_HEXAGON_MM_PIPE_ROWS`），1 人使用，贪心，
关闭思考：

| 项目 | 打上 12 个补丁 | 原版 `1d113fe` |
|---|---:|---:|
| 40 道有标准答案的题 | 对 39 道 | 对 39 道 |
| 一张票据，3 个问题 | 全对 | 全对 |
| 困惑度，NPU | 6.4128 | 6.4128 |
| 和 NPU 共享的内存 | 4034 MiB | 4468 MiB |

- 另外 50 个回答，两边逐字相同。出字和首字，每一项都不比原版慢。
- 困惑度用 `llama-perplexity` 和 llama.cpp 的 `docs/build.md`，8 块，每块 512
  token；纯 CPU 是 6.4179，误差约 ±0.36。
- 原版关掉缓存（`--cache-ram 0 --ctx-checkpoints 0`）时，单个问题的首字更短；
  打了补丁再关掉缓存没有测。

速度见[主 README](../../README.md#qcs9075-性能)，那里是完整框架的数字。

## 限制

- 启动时，内核偶尔映射不上 NPU 要用的内存（日志里是 `failed to map buffer`），
  程序就起不来，再运行一次即可。这次测试里，原版启动 8 次遇到 1 次，打了补丁的
  启动 7 次没有遇到；但我们的完整框架前一天也遇到过 1 次，所以这些补丁不能
  保证避免它。原因还没有查清。
- NPU 上不同行数的批次，舍入不同。所以开与不开 MTP、同时有没有别人在问，回答的
  措辞可能不同；同样的条件下重复，回答是一样的。
- 0205 去掉的是一个偶尔不返回的等待调用。在这个底版上我们没有复现过卡死，只能说
  不再使用这个调用。
- 只编译过 Linux 目标，没有跑过上游的完整测试。
- 用这里的补丁版没有测过长时间连续运行。
