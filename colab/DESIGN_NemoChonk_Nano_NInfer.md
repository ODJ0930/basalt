# 工程设计：NemoChonk Nano 95B-A7B Uncensored（Mistral 5 Nano Preview）× NInfer-all × Colab G4

- 状态：**2026-12-18 已在 Colab G4 上跑通并对外提供，当前服务用自转的 v2 成品 + 2 个草稿**（7 项验收全过，固定域名隧道已开并从 Mac 验证，实测数据见 §0）；去拒答对比（§8 第 10 项）未做。§2 的"已核实"指核对了文档/仓库/HF 元数据，§0 才是实测
- 入口：`NemoChonk_Nano_Uncensored_NInfer_Colab.ipynb`
- 目标：下次一句"启动 NemoChonk"就能照本文件把模型拉起来，沿用现有的固定域名、API key、小网盘、保活。
- 归属：与 `Qwen4_35B_Uncensored_vLLM_Colab.ipynb` 并列的新 LLM 模板；旧笔记本保留。

## 0. 首次实跑记录（2026-12-18，Colab G4，v1 成品）

机器：RTX PRO 6000 Blackwell **Server Edition** 97,887 MiB，compute cap 12.0，驱动 580.82.07，功率上限 600 W，**显存 ECC 开着**（引擎启动时警告：约占 6.25% 容量、约 12% 显存带宽，Colab 上关不了）；宿主 glibc 2.39；AMD EPYC 9B45 48 核，内存 176 GB，盘 236 GB。

| 项 | 实测 |
|---|---|
| CUDA 13.4 后端 × 驱动 580.82.07 | **能用**。`ninfer-serve --version` → `2026-12-18.6+3ce7030`；启动行 `nvcc 13.4.92, 75 80 86 89 120a` |
| 设备调优档 | 引擎内置 `nvidia-rtx-pro-6000-blackwell-server-edition-sm120`，**不用现场校准** |
| 镜像解包 | 约 30 秒，根目录 1.6 GB |
| 下载 v1 成品（HF，带 token） | 59 GiB 约 4 分钟 |
| 加载 | **6.8–7.6 秒**（权重已在页缓存，12.5–14.7 GiB/s） |
| 显存 | **68.5 GiB / 95.6 GiB**（70,141 / 97,887 MiB）（4 × 262,144 上下文、视觉常驻、草稿 1–2 个）；引擎账本：runtime 9.03 GiB，free 26.5 GiB，KV 8.00 GiB |
| ini 键 | `api-key`、`vision = true`、`spec = mtp` + `max-concurrency = 4` 全部接受 |
| 首 token | 短提示 0.04–0.06 秒；**60,020 token 提示 5.3 秒**（预填充 11.4k tok/s） |
| 单路解码（400 token，thinking low） | 草稿 0 / 1 / 2 / 3 个 = **141.7 / 163.4 / 144.2–160.6 / 135.8 tok/s**；草稿接受率 — / 65% / 40–48% / 30%。接受率高的短回答能到 185–198 |
| 4 路并发 | 每路 73.9，**合计约 290 tok/s**（并发时不打草稿，与草稿数无关） |
| 草稿与并发 | `max-concurrency 4` 下单请求独跑**仍打草稿**（§8 第 4 项的答案） |
| 三档思考 / 工具调用 / 识图 | 全部通过；推理内容单独返回；v1 成品 + 仓库的 `mistral5.jinja` 工具调用正常 |
| 存小网盘 | 约 20 MB/s，59 GiB 约 50 分钟（30 块 × 2 GB） |
| 隧道（§8 第 11 项） | 命名隧道连上；公网不带 key 401，带 key `/v1/models` 200；从 Mac 发一条聊天 161 token 往返 1.5 秒 |
| v2 自转换（CPU） | 下载源权重 63.3 GB 约 4 分钟；`tools.convert` 写出 1532 个对象用时 **350.7 秒**，成品 62,048,770,048 字节（57.79 GiB）；`pack verify` 通过，用时 2 分 19 秒。之后的哈希、写 meta、删源、传小网盘在写本记录时还在跑 |

**切到 v2 后（同日 08:43 UTC，每档 3 轮）**：加载 8.3–8.6 秒（权重 57.6 GiB）；单路解码 草稿 0 / 1 / 2 个 = **141–144 / 175–184 / 181–201 tok/s**（接受率 — / 55–63% / 42–53%）；4 路并发合计约 300；`test.py` 706 token 181.7 tok/s；带识图和工具调用的 7 项验收全过。v2 上 2 个草稿最快，所以默认草稿数是 **2**（只在用 v1 成品时改 1）。v2 的显存占用没有单独记录。

**上下文改成 1,048,576 后（同日 09:23 UTC，按用户要求）**：4 路 × 1,048,576，引擎账本 KV 4,194,304 token、runtime 30.5 GiB、free 6.15 GiB，`nvidia-smi` 90,977 / 97,887 MiB（88.8 / 95.6 GiB）；加载 8.8 秒；7 项验收全过，单路 174–196 tok/s、4 路合计 296，和 262,144 时一样。314,139 token 的提示（超过旧上限）被接受：预填充 30.1 秒（约 1.04 万 tok/s），同文档再问复用 314,125，三个查表问题都答对。更长的提示（50 万以上）没测。默认值随之改为 1,048,576。

对比 NInfer 在 Workstation 版上的公布数字（无草稿 191.9、4 路 403.7）：这台 Colab 卡约为其 **72–74%**（ECC + Server Edition/虚拟化；属推断，未单独拆分原因）。带草稿的公布值 275.4 这里达不到：去拒答权重的草稿接受率偏低（v1 更低）。

实跑中修掉的问题（均已推送）：
- Colab 容器里 `mount -t proc` 被拒（`cannot mount proc read-only`）→ 改为 `mount --rbind /proc`；`ninfer-serve` 连 `--version` 都要读 `/proc/self/exe`，所以镜像脚本自检前就得挂。`vllm_serve.sh` 同样改了（**未重跑验证**）。
- `/proc` 挂进根目录后 `du` 会失败 → 加 `-x`。
- 转换器虚拟环境缺 `safetensors`、`gguf`（脚本原先只装 torch + numpy）→ 已补。
- 保活用 Python 默认 User-Agent 探测公网地址，被 Cloudflare 以 403（error 1010）拦截，于是每 3 分钟误判隧道失效并重开一次 → `keepalive.py` 改发自己的 User-Agent。
- 服务在跑时重跑第 2 步会 `cp` 覆写正被映射的驱动库 → 改成 `--remove-destination`（切换权重时本次没走第 2 步，直接 `ninfer_model.py fetch --weights v2` 再重启）。
- **对话里只要有一张图，提示缓存就整段失效**（引擎已知限制，上游 issue #971 未修，`2026-12-18.8` 的更新说明里也没提）。实测：纯文字对话和工具循环都能复用到上一次请求的末尾（6.5k 和 3 万 token 都是 99.9%）；历史里带一张图后，之后每一轮都是 `cache 0`，连图片之前的文字前缀也不复用。服务日志里 `started` 行带 `media N` 的请求全部未命中。10 万 token 的带图会话每次请求要重算约 9 秒。绕开办法：`colab/image_notes_proxy.py`（`IMAGE_NOTES=on`，默认开）。客户端连的 8090 是这个代理，NInfer 自己听 8091；最后一条 assistant 消息之后的图片原样传给模型，同时后台让模型写一段描述并按图片 SHA-256 存进 `/content/image_notes.json`；更早的图片换成这段描述的文字。其余请求和所有响应原样透传（流式逐块转发）。代价：模型只在第一次回答时看到图片本身，之后只看到描述；带新图片的那一次请求仍然整段重算。**下次部署先查上游修没修**（2026-12-18 09:15 UTC 时主干和 `2026-12-18.8` 都没修，也没有相关 PR；同类问题在 Qwen4/Flash-Next 上由 PR #273 修过）：`gh api repos/iamwavecut/ninfer-all/issues/971 --jq .state`，再看新版本说明和 `src/runtime/engine/sequence_core.cpp` 里的 `!data.has_media()`。修了就把镜像标签换成新版，用 `IMAGE_NOTES=off` 启动，发一段带图对话确认后续轮次 `cache` 大于 0；没修就继续开着代理。实测（约 2 万 token 的对话，经公网）：带图那一轮 `cached 0`，下一轮复用 19,837/19,957，之后每轮照常接近 100%；流式首 token 0.5 秒；不看图再问旧图内容能凭描述答对；描述 237 字符、生成 1.0 秒；经代理跑 7 项验收全过。
- 单元格重跑时 API key 文件已存在且大小相同，`sdrive.get` 跳过了取回 → 加 `force=True`。

用 Chrome 自动化在一本空的 Drive 笔记本里启动的写法（不必导入仓库里的 ipynb）：第一格 `git clone` 后 `NB = json.load(open(<ipynb>))['cells']`，再定义 `go(i)` 执行 `NB[i]['source']`，依次 `go(2)`、`go(4)`、`go(6)`、`go(8)`、`go(12)`、`go(14)`。隧道：中断保活 → `go(2)`（读 `CF_*` 密钥，需先在 🔑 面板给这本笔记本开访问权限）→ 运行 `tunnel.sh` 并把输出重定向到文件（它会打印 API key）→ `go(14)`。笔记本属于第二个 Google 账号，链接要带 `?authuser=1`。在 `!` 行里打 `[`、`'` 会被编辑器自动补全成多余字符，尽量避开或用 `%%bash`。
- **调用面板**（2026-12-18 加）。NInfer 自带 `/stats`（JSON）、`/metrics`（Prometheus）、`/slots`，都要 API key，也不回跨域头，浏览器不能直接看；它在 `/` 上的页面是聊天界面，不是统计。`colab/panel.html` 是一个单文件页面，每 5 秒读这三个接口：累计请求数、缓存命中率、生成和预填充速度、MTP 接受率、显存、保留的会话，外加打开页面以来的三张曲线（生成 token/秒、重算提示词 token/秒、同时处理的请求数）。两种用法：
  - **在自己电脑上**：`python3 colab/panel.py https://<公网地址>`（地址记在 `~/.config/basalt/panel_url`，以后直接 `python3 colab/panel.py`），打开 `http://127.0.0.1:8377/panel`。脚本从小网盘读 API key（只放内存）替页面加请求头，对服务器只发 GET，不启动、不停止、不改动任何东西。
  - **代理自带**：`image_notes_proxy.py` 在 `/panel` 上提供同一个页面（页面里填一次 key，存在浏览器里），并多一个 `/panel/requests`：把服务日志里最近 400 条 `req#N started/done` 记录给 key 有效的客户端，页面据此列出逐条请求（提示词长度、缓存命中、首字时间、速度；日志里没有提示词和回答内容）。**这部分 2026-12-18 写好时没有上线**：当时用户有任务在跑，不许重启；代理下次重启（`ninfer_serve.sh proxy` 或重新部署）后才有，上线后要验一次：`/panel` 能打开、`/panel/requests` 不带 key 返回 401、带 key 返回记录。
  本机测试（假上游）：两种用法的各路由状态码和鉴权、页面在深色/浅色/窄屏下的显示都过了；真实服务器上只验了第一种用法。

## 1. 结论（先看这段）

| 项 | 决定 |
|---|---|
| 模型 | [OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored)：Mistral 5 Nano Preview 做方向消融（abliteration）去拒答，95.2B 总参 / 6.7B 激活，路由专家原生 MXFP4，图文输入，带 MTP 草稿块 |
| 引擎 | [NInfer-all](https://github.com/iamwavecut/ninfer-all)（C++/CUDA，OpenAI/Anthropic 兼容 API），固定版本 **release `2026-12-18.6`**（commit `3ce70303a806`） |
| 机器 | Colab G4：RTX PRO 6000 Blackwell 96 GB（sm_120，compute cap 12.0），高内存 |
| 放置 | **全部权重上显存**（`--expert-residency device`），单卡放得下，余量约 20 GiB+ |
| 运行方式 | Colab 没有 Docker，且发布包按 Debian 13（glibc 2.41）编译 → 用 crane 解包镜像 `ghcr.io/iamwavecut/ninfer-all:cuda13.4-3ce70303a806`，**chroot** 进去跑（与 `vllm_image.sh` 同一套路） |
| 权重文件 | 首次：WaveCut 现成的 `.ninfer` v4 成品（**对应 v1 权重**，下载即用）；随后在同一台 VM 上用官方转换器从 OpenUncensored 最新的 **v2 权重**自转一份，存小网盘，以后默认用 v2（见 §4） |
| 对外 | 端口 8090、同一个 basalt API key、同一个固定域名（Colab secret `CF_PUBLIC_URL`，地址后加 `/v1`）；**模型 id 变了，客户端要改** |

为什么不用模型卡推荐的 Mistral vLLM 分支：它的 Blackwell 内核只面向数据中心 Blackwell（SM100/SM103，`TORCH_CUDA_ARCH_LIST="10.0;10.3"`），README 没提 sm_120；Hopper 路径也用不上。NInfer-all 则直接在 RTX PRO 6000 Blackwell 上测过这个模型（见 §3 的性能表）。

## 2. 已核实的事实

### 2.1 模型（HF API + 模型卡，2026-12-18）

- OpenUncensored 仓库：公开、不 gated，`main` = `ebe02149e9b716be26b00563031bbeed35c69ba2`。Mistral 原生布局，**没有 `config.json`**（只有 `params.json` + `tekken.json` + 4 个 `consolidated-*.safetensors` + index），所以 transformers/常规 vLLM 流程不适用。
- 文件（字节）：`consolidated-00001-of-00004` 19,998,636,842 · `00002` 19,978,548,978 · `00003` 19,998,712,196 · `00004` 3,314,684,526 · `tekken.json` 33,528,416 · index 5,169,469 · `abliteration_edit.safetensors` 1,036,800（消融方向，不是权重）。合计 63,330,331,939 B = **58.98 GiB**。
- 提交历史要点：12-17 18:10 `Weights (pl2_8_35_s1.0)`（v1）→ **12-17 20:03 `v2 weights (v2_pcasub_s1.15): lower drift and fewer partial answers, README unchanged`**。
  也就是说：模型卡上的数字（拒答 3/100 低强度、2/100 高强度；MMLU 86.7% 对基座 88.3%；KL 0.031）是 **v1 的、作者自报的**，v2 没有公开数字。
- 改动范围：只改了第 8–35 块的 72 个稠密"写残差"张量；4-bit 路由专家和视觉编码器未动。
- 结构（基座 `params.json`）：dim 3072、72 个子层、512 路由专家/层 × 每 token 取 10、专家隐层 4096、潜空间 768、`experts_fake_quant: mxfp4`；8 个稀疏注意力层（topk 2048，FP8 KV）；视觉编码器 30 层、patch 14、最大 1540 px；MTP 1 层、depth 3；`max_position_embeddings` 1,048,576；词表 262,144（Tekken v15）。
- 采样（Mistral 推荐）：temperature 1.0、top_p 1.0、min_p 0.005。思考强度 `low` / `high` / `max`。
- 许可：Mistral 5 Ecosystem Open-Weight License（改版 MIT，可商用；**做模型即服务（MaaS）生意或年收入 > 10 亿美元的组织需另签协议**）。自用 + 自己的隧道不涉及。

### 2.2 NInfer-all（仓库 `docs/mistral5.md`、`docs/gpus.md`、`docs/docker.md` 等）

- 2026-12-17 起支持 Mistral 5 Nano Preview；12-18 加了 12-bit 稠密矩阵、工具调用、KV 格式、专家并行。
- RTX PRO 6000 Blackwell（Workstation 与 Server Edition）在支持列表里，有内置 device profile；`cuda13.4` 构建含 `sm_120a`。
- CUDA 13 后端要求驱动 API ≥ 13.0（G4 实测过驱动 580.82 / CUDA 13.0，满足下限；文档说明这只是准入检查，不保证每个驱动版本）。
- 发布包/镜像在 Debian 13（glibc 2.41）上构建，要求宿主 glibc 不低于它 → Colab（Ubuntu）不能直接跑原生包，走 chroot。
- 镜像内布局（`docker/release.Dockerfile`）：二进制 `/opt/ninfer/multi/{ninfer,ninfer-serve,…}`，旁边是 `backends/`、`help/`；配置 `/opt/ninfer/configs/`；环境变量 `NINFER_DEVICE_PROFILES=/cache/device-profiles.json`。**镜像里没有 `tools/`**，工具调用模板和转换器要从仓库取。
- 镜像标签 `cuda13.4-3ce70303a806` 已确认存在于 ghcr。
- 显存：全部文本权重上卡约 **52.4 GiB**（12-bit 稠密矩阵的文件）/ 约 **53.9 GiB**（WaveCut v1 成品卡片的数字，BF16 稠密矩阵）；常驻视觉编码器 +3.1 GiB；KV 默认 `fp8`（就是模型自己的 E4M3 行，无损），每 token 每注意力层 656 B × 8 层，**1M 上下文 5.18 GiB，带 MTP 6.48 GiB**；每个序列启动时按 `--max-context` 预留。
- 推测解码：专家全在显卡且同一时刻只有一个请求时才用 MTP 草稿；多请求并发时不打草稿。**2 个草稿最快**（不是模型卡写的 3）。
- 工具调用：成品 `.ninfer` 内置的模板早于工具调用，要加 `--chat-template tools/chat_templates/mistral5.jinja`。
- 视频输入不支持。Mistral 5 **不支持 pipeline stages**（单卡，或 host/disk 专家的多卡专家并行）。

### 2.3 NInfer-all 文档里的 PRO 6000 实测（Workstation Edition 600 W，release 2026-12-18.5，基座 MXFP4 文件，贪心解码）

| 专家位置 | 输入 token | 首 token | 提示 tok/s | 解码 tok/s | 2 个 MTP 草稿 tok/s |
|---|---:|---:|---:|---:|---:|
| GPU | 4,096 | 0.40 s | 10,300 | 191.9 | **275.4** |
| GPU | 64,000 | 4.9 s | 13,100 | 183.8 | 252.9 |
| GPU | 1,000,000 | 101.3 s | 9,870 | 119.1 | 161.6 |

并发（`ninfer-serve --max-concurrency 8`，GPU 专家，各 200 token，合计速率）：1 路 167.9 → 2 路 275.1 → 4 路 403.7 → 8 路 564.6 tok/s。

这是**别人机器上基座权重的数字**；G4 是 Colab 的云卡（功耗墙、Server Edition 与否待看 `nvidia-smi`），去拒答版作者没测过速度。作为验收参考线，不是承诺。

### 2.4 可用的成品文件

| 文件 | 来源权重 | 大小 | sha256 | HF revision |
|---|---|---:|---|---|
| `WaveCut/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-NInfer-all` / `NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-ninferall-v4.ninfer` | OpenUncensored **v1**（成品 19:10 发布，早于 v2 的 20:03） | 63,301,177,606 B（58.95 GiB） | `1b2ef4e35964b5c6cd33e3a7506e1c49ef1d564267c79a10cca63a23fb92939d` | `1a7bf2ac4eacbc970157424d4d5d6382d101bcad` |
| `WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all` / `…Preview-MXFP4-ninferall-v4.ninfer`（**未去拒答的基座**，只作对照/排障用） | mistralai 原版 | 62,048,888,064 B（57.79 GiB） | `06a4c23e2bcc795ef43c30f51a374a99ffd536a4a9190b25999b9b7b05c73098` | `7c3b5105175baf0baac7d33f9a2452de9808f1dc` |

v1 成品卡片写的是"用 2026-12-17.4 转换、不支持工具调用"；新引擎 + 外挂模板后工具调用是否正常，属于待验证项（§8）。

## 3. 显存预算（G4 96 GB，估算，启动日志里的 memory ledger 为准）

> 实测总占用 68.5 GiB（70,141 MiB）（§0），落在下表估算区间内；分项仍是估算。

| 项 | GiB | 依据 |
|---|---:|---|
| 文本权重全上卡 | 52.4–53.9 | 文档 / v1 卡片 |
| 视觉编码器常驻 | 3.1 | 文档 |
| MTP 块 + Q4_0 草稿头 | ~2–3 | **估算**（1 层 512 专家 ≈ 1.6 GiB + 稠密 + 0.42 GiB 草稿头） |
| KV：4 路 × 262,144 token（fp8） | ~5.2 | 656 B × 8 层 × token 数 |
| MTP 草稿缓存、提示分段工作区（36 KB/token × 最多 65,536） | ~3–4 | 文档给的单价，总量估算 |
| 其它工作区/余量 | ~4 | 估算 |
| **合计** | **~70–73** | 剩余约 20 GiB+ |

结论：`max-context 262144 × max-concurrency 4` 很宽裕。**实测 4 路 × 1,048,576 也放得下**（卡上剩约 6 GiB，见 §0），现在的默认就是它；再加并发路数就得把上下文调小。

## 4. 权重路线

### 4.1 阶段 A（首次启动，最快）：下载 v1 成品

- aria2 直连 `https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-NInfer-all/resolve/1a7bf2ac4eacbc970157424d4d5d6382d101bcad/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-ninferall-v4.ninfer`
  （`aria2c -c -x8 -s8`，带 `HF_TOKEN`；429 时续传不重来——沿用既有经验），落到 `/content/models/`，下载后校验字节数和 sha256。
- 按以往 ~250 MB/s 估 4–5 分钟。
- 下完立刻上传小网盘 `models/ninfer/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-ninferall-v4.ninfer`（>4 GiB 自动分块），以后从小网盘回拉。

### 4.2 阶段 B（同一台 VM 后台做）：自转 v2

笔记本第 6 步一键后台跑 `colab/ninfer_convert.sh`，它做的就是下面三步（外加算 sha256、删源、传小网盘）。

服务已在跑，转换只用 CPU 和内存（176 GB RAM），不抢显卡。磁盘：v1 成品 59 + v2 源 59 + v2 成品 ~59 = ~177 GiB < 236 GiB，转完删源。总写入量远低于以前触发磁盘限速的 ~450 GB。

```bash
# 1) 源权重（钉住 revision）
python3 /content/basalt/colab/hf_model.py fetch OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored \
    /content/src/NemoChonk-Nano-95B-A7B-Uncensored --revision ebe02149e9b716be26b00563031bbeed35c69ba2
# 2) 转换器：仓库同一 tag，Python 3.11 + PyTorch(CPU) + NumPy
git clone -q --depth 1 --branch 2026-12-18.6 https://github.com/iamwavecut/ninfer-all /content/ninfer-src
uv venv --python 3.11 /content/ninfer-venv
uv pip install --python /content/ninfer-venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python /content/ninfer-venv/bin/python numpy safetensors gguf   # 转换器没有 requirements 文件；缺 safetensors / gguf 都是导入时才报
cd /content/ninfer-src
/content/ninfer-venv/bin/python -m tools.convert --model /content/src/NemoChonk-Nano-95B-A7B-Uncensored \
    --recipe mistral5_mxfp4 --device cpu --rows-per-chunk 4096 --artifact-version 4 \
    --name 'NemoChonk Nano 95B A7B Uncensored v2 MXFP4' \
    --out /content/models/NemoChonk-Nano-95B-A7B-Uncensored-v2-MXFP4-ninferall-v4.ninfer
# 3) 校验
/content/ninfer-venv/bin/python -m tools.artifact.pack verify /content/models/NemoChonk-Nano-95B-A7B-Uncensored-v2-MXFP4-ninferall-v4.ninfer
```

- 转换是逐位保留：MXFP4 的 32 个 4-bit 码 + E8M0 标度原样保留，只重排半字节；BF16/FP32 张量保持原精度；能装进 12-bit 的稠密矩阵用 `bf16_c12_g256`（无损）。被消融改过的 72 个张量可能装不进 12-bit 而留作 BF16——文件会比基座略大，属正常。
- 转换耗时没有公开数字，**未知**；第一次记下来写回本文件。
- 转完：上传小网盘 `models/ninfer/NemoChonk-Nano-95B-A7B-Uncensored-v2-MXFP4-ninferall-v4.ninfer` → 用 §8 的小测试对比 v1/v2 → 把胜出的设为笔记本默认 `WEIGHTS`。

### 4.3 选择规则（笔记本参数 `WEIGHTS`）

`auto`（默认）：小网盘有 v2 用 v2 → 否则小网盘有 v1 用 v1 → 否则从 HF 下 v1 成品。`v1` / `v2` / `base` 可手动指定。

## 5. 启动参数

配置写成 ini（`--config`），**API key 放 ini 里而不是命令行**（不进 `ps`），文件 0600：

```ini
; /content/ninfer-root/run/ninfer/serve.ini —— 由 ninfer_serve.sh 生成
model               = /models/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-ninferall-v4.ninfer
model-id            = NemoChonk-Nano-95B-A7B-Uncensored
host                = 127.0.0.1
port                = 8090
api-key             = <与 basalt 相同的 key>
max-context         = 1048576
max-concurrency     = 4
expert-residency    = device
embedding-residency = device
kv-dtype            = fp8
spec                = mtp
draft-tokens        = 2
vision              = true
vision-residency    = resident
chat-template       = /opt/ninfer/chat_templates/mistral5.jinja
```

| 参数 | 取值 | 理由 |
|---|---|---|
| `expert-residency` | `device` | 96 GB 放得下，最快；host/disk 是给小显存卡的 |
| `embedding-residency` | `device` | 1.5 GiB，省掉每步过总线读嵌入 |
| `max-context` | 1048576 | 模型上限；2026-12-18 按用户要求从 262144 调大，4 路并发实测放得下（§0） |
| `max-concurrency` | 4 | 4 路合计 ~400 tok/s；多路时不打草稿。只单人用可设 1 |
| `kv-dtype` | `fp8` | 默认，等于模型自带 E4M3 KV，无损。有损的 `nvfp4`/`rk*` 对答案的影响"未测量"，不用 |
| `spec` / `draft-tokens` | `mtp` / 2 | 文档在基座权重上测得 2 最快；G4 实测 **v2 成品 2 最快、v1 成品 1 最快**（§0） |
| `vision` | 开，`resident` | 3.1 GiB 放得下；客户端发 base64 图片。远程图片 URL 默认拒绝，要用再加 `media-urls = 20M` |
| `chat-template` | 仓库的 `mistral5.jinja` | 成品内置模板没有工具调用 |
| 采样 | 不设 | 引擎对该模型默认 temp 1 / top-p 1 / min-p 0.005 |
| 思考 | 服务端默认 `high` | 客户端每次请求可带 `reasoning_effort`: `low` / `high` / `max` |

端口 8090：Colab 自己占 8080。`IMAGE_NOTES=on`（默认）时 8090 是图片转述代理，上面 ini 里的 `port` 实际写的是 8091。

## 6. 新增/改动的文件（`ODJ0930/basalt` 的 `colab/` 与根目录，均已写好）

| 文件 | 内容 |
|---|---|
| `colab/ninfer_image.sh`（新） | 从 `vllm_image.sh` 改：`IMAGE` 默认 `ghcr.io/iamwavecut/ninfer-all:cuda13.4-3ce70303a806`，`ROOT=/content/ninfer-root`；crane 解包；拷宿主驱动库到 `$ROOT/usr/local/nvidia/lib64`；从 `raw.githubusercontent.com/iamwavecut/ninfer-all/2026-12-18.6/tools/chat_templates/mistral5.jinja` 取模板放到 `$ROOT/opt/ninfer/chat_templates/`；最后 `chroot … ninfer-serve --version` 冒烟；打印 `IMAGE_DONE` |
| `colab/ninfer_serve.sh`（新） | 生成 §5 的 ini（0600）、写 `/content/ninfer_serve.env`、停旧进程并等显存清空、绑定挂载 `/proc` `/sys` `/dev`、`/content/models→/models`、`/content/ninfer-cache→/cache`，后台启动，PID 写 `/content/ninfer.pid`，日志 `/content/ninfer-server.log` |
| `colab/ninfer_model.py`（新） | `fetch --weights auto\|v2\|v1\|base`：单文件 aria2 下载（钉 revision）+ 字节数/sha256 校验 + 小网盘存取（`models/ninfer/<文件>` 加 `<文件>.meta.json`，后者最后上传当作完整标记）；`save` 上传。结果写 `/content/ninfer_model.path` / `.source` |
| `colab/ninfer_check.py`（新） | §8 的验收：三档思考强度、工具调用、图片、并发合计速度 |
| `colab/ninfer_convert.sh`（新） | §4.2 的三步，打印 `CONVERT_DONE` |
| `colab/hf_model.py`（改） | `fetch` 加了 `--revision`（原来写死 `main`） |
| `colab/keepalive.py`（改） | 加了 NInfer 分支：`/content/ninfer_serve.env` 与 `/content/vllm_serve.env` 谁更新用谁，用对应 pid 文件判活、对应脚本重启；健康检查带上 API key |
| `NemoChonk_Nano_Uncensored_NInfer_Colab.ipynb`（新） | 单元顺序同 Qwen4 笔记本：1 检查运行时/密钥/小网盘 → 2 后台并行"解包镜像 + 取权重" → 3 启动并等 `/health` → 4 快测 + 验收 → 5 隧道（可选）→ 6 后台转 v2（可选）→ 7 保活 |
| `colab/panel.html`、`colab/panel.py` | 调用面板页面，和在自己电脑上打开它的本地转发脚本（见 §0） |
| `colab/test.py`、`tunnel.sh`、`sdrive.py` | 没改（8090、key 文件、`/v1/models` 取模型 id 都通用） |

启动命令的核心（`ninfer_serve.sh` 末尾）：

```bash
setsid nohup chroot "$ROOT" /usr/bin/env -i \
    PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib64 NINFER_DEVICE_PROFILES=/cache/device-profiles.json \
    /bin/bash -c 'ulimit -l unlimited; cd /models && exec /opt/ninfer/multi/ninfer-serve --config /run/ninfer/serve.ini' \
    > /content/ninfer-server.log 2>&1 < /dev/null &
echo $! > /content/ninfer.pid
```

直接调二进制，不走镜像的 `entrypoint.sh`（它会改监听地址为 0.0.0.0）。

## 7. 下次启动的步骤（照做）

1. 开 G4 高内存运行时；`nvidia-smi` 确认 compute cap 12.0、记下显卡全名和驱动版本；`ldd --version` 记下 glibc（≥ 2.41 的话可以不 chroot，直接用原生发布包）。
2. Colab secrets 照旧：`SIMPLE_DRIVE_KEY`、`HF_TOKEN`、`BASALT_API_KEY`（或小网盘上的 key）、`CF_TUNNEL_TOKEN`、`CF_PUBLIC_URL`。授权弹窗按既定许可点「Grant access」。
3. 打开 `NemoChonk_Nano_Uncensored_NInfer_Colab.ipynb`，一格一格跑（下面是各格做的事）。
4. 并行：`ninfer_image.sh`（镜像很小，预计 1–2 分钟）+ 取权重（小网盘或 HF，~5 分钟）。日志里 `ninfer-serve --version` 那行就是 §8 第 1 项。
5. `ninfer_serve.sh` → 轮询 `http://127.0.0.1:8090/health`（加载期返回 503 `model_loading`）。若显卡名没有内置 profile，首次启动会先校准 1.5–5 分钟；`/content/ninfer-cache/device-profiles.json` 校准后存一份到小网盘 `ninfer/device-profiles.json`，下次放回去。
6. `python3 colab/test.py --max-tokens 1500`，再跑 `python3 colab/ninfer_check.py`（§8 的 3–8 项）。
7. 隧道：**只在用户明确同意后**运行 `tunnel.sh`（一格一格跑，别用"Run all below"）。
8. 最后一格 `keepalive.py`。
9. 笔记本第 6 步后台做 v2（§4.2）；出现 `CONVERT_DONE` 后重跑第 2、3 步换成 v2，用自己的提示对比 v1。
10. 把实测数字（加载时间、显存、tok/s、转换耗时）写回本文件和记忆。

客户端：固定域名（`CF_PUBLIC_URL`）加 `/v1`，模型 id `NemoChonk-Nano-95B-A7B-Uncensored`，key 不变；思考强度用 `reasoning_effort`；图片用 base64 data URL。

## 8. 验收清单

| # | 检查 | 通过标准 |
|---|---|---|
| 1 | `ninfer-serve --version`（chroot 内） | 打印 `nvcc 13.4.x, … 120a`，CUDA 13 后端加载成功 |
| 2 | 启动日志 memory ledger | 显存总占用 < 80 GiB；记录各项实际值替换 §3 |
| 3 | 文本快测 | 首 token < 1.5 s；单路解码 ≥ 150 tok/s（参考线 191.9 / 带草稿 275.4） |
| 4 | 草稿 | 日志显示 MTP 生效；`max-concurrency 4` 下单请求独跑时是否仍打草稿（**文档没明说**）——不打就评估改成并发 1 |
| 5 | 并发 4 路 | 合计 ≥ 300 tok/s（参考线 403.7），各路答案正常 |
| 6 | 图片 | 红方块/蓝圆测试答对 |
| 7 | 工具调用 | 带 `tools` 的请求返回结构化 `tool_calls` |
| 8 | 思考强度 | `low` / `high` / `max` 都被接受，推理内容单独返回 |
| 9 | 长上下文 | 64K 提示：首 token ≈ 5 s 量级 |
| 10 | 去拒答效果 | 固定一组小样本提示，v1、v2 各跑一遍，记录拒答数和是否有"只答一半"；连同基座的常识问答抽查，决定默认权重 |
| 11 | 隧道 | 从 Mac 用域名 + key 请求返回 200 |

## 9. 风险与退路

| 风险 | 表现 | 退路 |
|---|---|---|
| CUDA 13.4 运行库 × 驱动 580（CUDA 13.0） | 后端加载失败 / 初始化报驱动过旧 | **2026-12-18 实测驱动 580.82.07 可用**。Colab 若降驱动才会再出现，那时退回 vLLM 模板 |
| chroot 里找不到驱动库 | `libcuda.so.1` not found | 检查 `LD_LIBRARY_PATH`；或在 chroot 内写 `/etc/ld.so.conf.d/nvidia.conf` 后 `ldconfig` |
| 宿主 glibc 已 ≥ 2.41 | — | 可改用原生发布包 `ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-3ce70303a806.tar.zst`，省掉 chroot |
| 镜像/发布被删或浮动 | 拉取失败 | 标签已钉 commit；首次成功后把镜像 tar 和模板存小网盘 `ninfer/` |
| ini 不接受某个键（如 `api-key`、`vision = true`） | 启动即报未知选项 | 2026-12-18.6 实测全部接受；升级引擎后若报错，改成命令行参数 |
| `spec = mtp` 与并发 > 1 冲突 | 启动拒绝 | 实测不冲突（独跑打草稿，并发时自动不打） |
| v1 成品 + 新模板的工具调用不正常 | `tool_calls` 为空或混在正文里 | 用自转的 v2（新转换器）；或先不用工具 |
| v2 质量不如 v1 | §8 第 10 项 | 默认留 v1，两份都留在小网盘 |
| 转换失败（Python 版本、内存、12-bit 编码） | `tools.convert` 报错 | 严格用 3.11；`--rows-per-chunk` 调小；不影响已在跑的 v1 服务 |
| HF 429 | 下载停住 | aria2 续传；别干等 retry sleep，直接杀掉重连 |
| 引擎更新快（一天多个 release） | 行为与本文不符 | 先用钉住的 `2026-12-18.6`；要升级就同时换镜像标签、模板 tag、转换器 tag，三者一致 |

## 10. 来源

- 模型卡与文件：<https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored>
- 基座：<https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview>，Mistral vLLM 分支 <https://github.com/mistral/Mistral5-NemoChonk-Preview>
- NInfer-all：<https://github.com/iamwavecut/ninfer-all>（`docs/mistral5.md`、`docs/gpus.md`、`docs/docker.md`、`docs/release-archive-linux.md`、`docs/server-options.md`、`docs/weight-conversion.md`、`docker/release.Dockerfile`）
- 成品：<https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-NInfer-all>、<https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all>
