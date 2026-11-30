# ref-opt-patch

MiniMax-H3 Ref2VA 的三项实验性缓存补丁：请求间 KV 池/拼接缓冲复用、请求结束 allocator 缓存保留、预解码 allocator 缓存保留。

## 固定版本与文件选择

- **适配目标**：[ccbethebest/vllm-omni-1112 @ 7f2904b95f0025f11e90be14d9fa4c3094fd8901](https://github.com/ccbethebest/vllm-omni-1112/commit/7f2904b95f0025f11e90be14d9fa4c3094fd8901)。这是本次八卡对比实验的源码版本，不能用不断变化的 `main` 替代。
- **实验依赖**：[MindIE-SD-1112 @ f3f467d10816f3959db5173558c9fe7a0a2d0239](https://gitcode.com/gcw_LqYBdzql/MindIE-SD-1112/commit/f3f467d10816f3959db5173558c9fe7a0a2d0239)，从该源码完整编译原生算子及 Torch 插件后安装。wheel 版本号为 `3.3.1`，相同版本号不代表相同源码。
- [`patches/`](patches/)：针对上述 Omni 提交的适配补丁，按 [`series`](patches/series) 顺序应用。
- [`originals/a13644b39/`](originals/a13644b39/)：用户提供的三个旧基线补丁，逐字节保留。不要将这组原文件与适配补丁混用；新版 SDK 分包路径需要适配版的额外接入。
- [`SHA256SUMS`](SHA256SUMS)：上述六个补丁文件的校验值。

本仓库的三个适配补丁全部应用后，两个修改文件与八卡实验实际使用的源码逐字节一致。它们只修改 vLLM-Omni，不修改 MindIE-SD。

## 应用补丁

在独立目录克隆，避免影响已有工作区。需要已安装 Git；执行前确保目标源码工作区无未提交改动。

```bash
git clone https://github.com/march7th-26/ref-opt-patch.git
git clone https://github.com/ccbethebest/vllm-omni-1112.git
cd vllm-omni-1112
git checkout --detach 7f2904b95f0025f11e90be14d9fa4c3094fd8901

test "$(git rev-parse HEAD)" = 7f2904b95f0025f11e90be14d9fa4c3094fd8901
test -z "$(git status --porcelain)"

# 按顺序检查并应用；后一个补丁的上下文可能依赖前一个补丁。
while IFS= read -r patch_name; do
  git apply --check "../ref-opt-patch/patches/$patch_name" || exit 1
  git apply "../ref-opt-patch/patches/$patch_name" || exit 1
done < ../ref-opt-patch/patches/series

git diff --check
git diff --stat
```

预期仅修改：

```text
vllm_omni/diffusion/models/minimax_h3/reference_kv_cache.py
vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py
```

第一个补丁同时覆盖 `process_post_ulysses_packet()` 的 KV 池分配和参考 KV 拼接。复用的是存储空间，每次请求重写内容，不复用上一请求的 KV 数值。

将修改后的源码按目标仓库安装说明安装到实际推理环境，或使用正确的 editable 安装。启动前检查 `python -c 'import vllm_omni; print(vllm_omni.__file__)'`，确保加载的是本次源码，而不是镜像自带副本。仅在宿主机打补丁不会自动修改容器里的代码。

## 启用与对比

启动服务前设置：

```bash
export HCCL_ALGO='AllGather:Sole{level0=Mesh}'
export H3_REQUEST_END_CACHE_POLICY=retain
export H3_PREDECODE_CACHE_POLICY=retain
```

Mesh 是本次 Ascend A5 八卡复现所用配置。默认 HCCL 曾在 VAE 解码处报 `HcclAllgather / EI0006` 超时；不声称所有硬件都需要这个覆盖项。

两个缓存变量默认均为 `release`，只接受 `release` 或 `retain`。`retain` 还必须满足空闲 allocator 缓存 `reserved - allocated <= 8 GiB`、设备空闲 `>= 16 GiB`，否则回退释放；遥测失败也回退释放。阈值未重新调优。

**同步视频请求必须在 `extra_params` 中显式加入 `"preencode_mp4": false`，才能进入预解码补丁覆盖的普通 `decode()`。** 例如 case1 的该字段为：

```json
{"task": "ref2va", "duration": 4, "preencode_mp4": false}
```

新版 HTTP 接口可默认使用 `decode_to_mp4()`；本补丁没有扩大到该路径。请求结束策略也仅替换普通 `forward()` 的现有输出清理点，不代表所有输出路径都覆盖。

| 组别 | 源码 | 请求结束策略 | 预解码策略 |
|---|---|---|---|
| C | 原始固定提交，不打补丁 | 原版释放 | 原版释放 |
| A | 应用全部三个补丁，包含缓冲复用 | retain | release |
| B | 同 A | retain | retain |

A 对 C 测缓冲复用与请求结束保留的合计效果；B 对 A 测预解码保留的增量。两个变量都设为 `release` 仍保留缓冲复用改动，不能作为原版 C。

## 本次八卡验证结果

同一台八卡 Ascend950DT，顺序 C1/A1/B1/C2/A2/B2；每轮重启服务、1 次预热、3 次正式；每组共 6 个正式样本。统一使用上述 Mesh 和普通 decode 路径。

实验环境：`quay.io/ascend/vllm-omni:v0.34.0-a5`、CANN 9.3.0、torch 2.10.0+cpu、torch_npu 2.10.0.post7、vLLM 0.34.0+empty。case1 为 4 秒、单参考图、768 短边、9:16、24 fps、seed 580331635、8 步；USP=8、ring=1、文本 TP=8、VAE tile 并行=8。MXFP8、RainFusion mix/0.8、SDK 通算掩盖与重排、eager 执行、NPU 常驻参考 KV（刷新间隔8），Turbo LoRA distill/scale=1。

| 配置 | 正式平均 E2E | 相对 C 耗时降低 |
|---|---:|---:|
| C | 22.910 秒 | — |
| A | 22.535 秒 | 1.63% |
| B | 22.502 秒 | 1.78% |

**B 对 A 仅降低约 0.15%，两轮的增量方向相反，没有复现旧实验约 3.23% 的端到端增量收益。** B 的 rank0 decode 平均缩短约 0.345 秒，但请求结束空闲缓存为约 8.31–8.90 GiB，超过 8 GiB 阈值，48/48 个正式 rank/request 记录均触发释放；A 的相应记录均保留。这个现象与局部收益被抵消一致，未经独立消融不能将全部差值归因于此。

全部 24 次输出（含预热）MP4 SHA256 相同。以上是固定用例的小样本结果，不保证其他长度、参考素材或环境的收益，也不能证明长期连续请求无显存增长。

发布前验证：适配补丁依序 `git apply --check` / `git apply` 通过，结果与实验源码逐字节一致，Python AST 解析通过；逆序撤销后恢复为固定提交的原始文件。旧补丁原文件校验一致。未将这些检查称为完整单元测试或 Ruff 检查。

## 撤销

仅适用于应用补丁后未再修改这两个文件的工作区：

```bash
for patch_name in \
  ref2va-predecode-cache-policy.patch \
  ref2va-request-end-cache-policy.patch \
  ref2va-request-buffer-reuse.patch; do
  git apply -R --check "../ref-opt-patch/patches/$patch_name" || exit 1
  git apply -R "../ref-opt-patch/patches/$patch_name" || exit 1
done
```

如果任何一步检查失败，停止并检查本地差异，不要强制覆盖。

## 许可

补丁涉及的上游源码采用 Apache-2.0，保留其许可与版权声明；见 [LICENSE](LICENSE)。
