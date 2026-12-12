# 设计：用 `ga` 和编辑器出短音效

> 2026-12-10。需求方：《三国守御录》（需求原文见对话里的"需求：音效生成流水线"）。出音效走哪家：最初写的是"和仓库主人确认过：ElevenLabs 直连"，这一条不属实，仓库主人没有 ElevenLabs 的账号，也不打算开。同日改为**默认走出图那家中转站（aihubmix）**，用同一个地址和密钥，音效模型写在 `providers.aihubmix.sound_models` 里；原因是整个项目只想配一家。直连 ElevenLabs 仍可配置。下文里说"直连"的地方以这一条为准。其余确认过的：自动截到清单写的时长；**编辑器和命令行共用一份预设**（编辑器里保存的工作流 `.json`，和出图一样）。

## 为什么做

游戏第一批试玩缺音效，最急的是四条打击音（弓出手、弓命中、法命中、阵命中），没有它们就调不了打击感。外面的素材一条条找、核授权太慢，音色也凑不齐。所以要像出图一样：一句中文描述 → 一条能直接放进游戏的短音效，能先估费用、能质检、能修、能定稿。

工作流会交给不懂代码的人用，他们习惯在编辑器里点着操作，所以编辑器里要能走完整个流程。项目里除了制作人，其他人都听不了声音，所以质检要给数字，每条声音还要配一张图。

## 目标

- 编辑器：打开 `sound_effect` 工作流（或项目里另存的预设）→ 点 item 选一条 → 运行 → 节点上能看到波形频谱图和各项数字，接 ComfyUI 自带的「预览音频」节点还能直接试听。修音效、定稿都靠节点上的参数和按钮。
- 命令行：`ga run --preset <sfx.json> --item <id>`、`ga regen`、`ga fix`、`ga qc`、`ga final`，用法和出图一致。
- 支持 `--dry-run`（只估费用）、`--max-cost`（估算超过上限就不出，退出码 9）。
- 候选带五位编号，只有定稿去掉编号，不覆盖已有的候选。每条旁边有同名 `.json` 和 `.preview.png`。
- 厂商名、模型名、单价、授权只写在配置里，代码里不写。

## 不做

- 不做音乐、循环段、人声，也不做批量。
- 不评价好不好听，代码里没有任何主观打分。

## 算失败的情况（就算能跑）

- 自动处理改坏了声音，而且找不回原样。所以原始声音要单独存一份。
- 估算费用和实际花费差了一个量级。
- 授权没有记，或者记成了别家的条款。
- 编辑器里修一次音效，又调用了一次云端、多花了一次钱。

## 约束

- ElevenLabs 最短只能出 0.5 秒，而要的四条是 0.15–0.4 秒，所以**必须在本机截短**。需求第 7 节写的是"超过时长只提示、不自动截"，按确认过的方案改成：自动截到清单写的时长，截了多少记进 `.json`，原始声音另外保留一份。
- 出 44.1 kHz 的 wav 需要 ElevenLabs 较贵的套餐。所以默认要 `mp3_44100_128`，在本机用 `ffmpeg` 解码。这台 Mac 上已经装了 ffmpeg，`ga config check` 会检查它在不在。输出格式写在配置的 `params.output_format` 里，换成 `pcm_44100` 就不需要 ffmpeg 了。解码在 ComfyUI 进程里做，所以 ComfyUI 也要能找到 ffmpeg：先按 PATH 找，再找 `/opt/homebrew/bin` 和 `/usr/local/bin`；配置里可以用 `ffmpeg:` 写死路径。
- 不加新的 Python 依赖：没有 scipy，所以滤波、重采样、频谱都用 numpy 写，画图用 Pillow。torch 只在 `comfy_nodes/` 里用，用来和 ComfyUI 的 AUDIO 类型互相转换。
- 不读取密钥。新的环境变量叫 `ELEVENLABS_API_KEY`，写在 `~/.game_art/.env` 里。
- 测试不调用云端，用假的 provider。

## 方案（已选 A）

- **A. 一份预设，两边共用（已选）**：预设就是在编辑器里保存的工作流。`ga run`、`ga regen` 把它交给 ComfyUI 去跑；`ga fix`、`ga qc`、`ga final` 不花钱，直接在本机调用核心库里的同一组函数，不用开 ComfyUI。
- B. 两套入口：命令行用 YAML 预设、直接调用接口，编辑器另有一套节点。清单路径、风格卡、处理参数要在两边各写一份，容易改了一边忘了另一边。没有选。
- C. 本机开源模型：在这台 Mac 上能不能跑没有验证，留作以后的另一种 provider。

## 怎么做

### 配置

```yaml
providers:
  elevenlabs:
    type: elevenlabs_sfx
    base_url: https://api.elevenlabs.io/v1
    api_key_env: ELEVENLABS_API_KEY
    license:                       # 新字段：写进每条声音的 .json 和 CREDITS 那一行
      name: ElevenLabs Sound Effects Terms（ElevenCreative Terms 附件 4，付费套餐可商用）
      url: https://elevenlabs.io/sound-effects-terms
profiles:
  sound:
    - {provider: elevenlabs, model: eleven_text_to_sound_v3,
       params: {output_format: mp3_44100_128, prompt_influence: 0.6}}
pricing:
  "elevenlabs:eleven_text_to_sound_v3":
    per_second: 0.002              # 新字段：按请求的秒数计价
```

- `Pricing` 加 `per_second` 字段，`ProviderConfig` 加可选的 `license` 字段，`Settings` 加可选的 `ffmpeg` 字段。
- 账本：`LedgerEntry.kind` 加 `"sound"`，加 `seconds` 字段；`_cost` 里加上 `seconds × per_second`。
- 新协议 `SoundProvider`，只有一个方法 `sound(req: SoundRequest, *, model) -> SoundResult`（返回音频字节、格式、请求的秒数和原始报文）。单独定义这个协议，是为了不让现有的图片 provider 都加一个用不上的空方法。`Router.sound(...)` 和出图一样：按组里的顺序逐个尝试，失败就换下一个，每次尝试都记账。
- 新文件 `providers/elevenlabs_sfx.py`：`POST <base_url>/sound-generation?output_format=…`，请求头带 `xi-api-key`，请求体是 `text`、`duration_seconds`、`model_id`、`prompt_influence`、`loop=false`。返回的不是音频时，报上游错误，并带上报文片段。`registry.get_provider` 里加一个 `elevenlabs_sfx` 分支。

### 核心库（两边共用，不依赖 torch）

**`audio.py`**：用 numpy 数组表示声音（float32、单声道、−1 到 1）。

- `decode(data, fmt)`：mp3 交给 ffmpeg 解码；pcm 和 wav 直接读。解码后转成单声道（取各声道的平均），再重采样到 44.1 kHz。
- `process(x, sr, target_s, params) -> (y, info)`：依次做下面几步，每一步截了多少、调了多少都记进 `info`。
  1. 去掉开头低于 `silence_db`（默认 −50 dB）的部分。
  2. 截到目标时长：在 [目标 − 0.05 秒, 目标 + 0.05 秒] 这个窗口里，找 5 毫秒能量最小的那一点截断；整条比目标还短就不截。
  3. 去掉结尾的静音。
  4. 手动修整，参数默认都不生效：截掉开头多少毫秒、截到多长（秒）、变调（半音）、增益（dB）。变调靠重采样实现，所以时长会跟着变。
  5. 淡入淡出（默认淡入 2 毫秒、淡出 8 毫秒）。
  6. 把响度调到目标（默认 −16）。峰值不能超过 `peak_db`（默认 −1 dB）；峰值先到上限的话，就以峰值为准，并记下"响度没到目标"。
- `measure(y, sr, target_s) -> qc`：时长、和目标时长的差、开头静音多少毫秒、峰值、削波的样本数、响度、前 0.1 秒占总能量的百分比、能量最集中的 50 毫秒在哪一段。给出 `ok` 和 `fails`（每条不合格的写成一句中文）。默认的判定线：

  | 指标 | 不合格的条件 |
  |---|---|
  | 和清单时长的差 | 超过 0.1 秒 |
  | 开头静音 | 超过 5 毫秒 |
  | 峰值 | 超过 `peak_db` + 0.1 dB |
  | 削波（样本绝对值 ≥ 0.999 的个数） | 大于 0 |
  | 响度、前 0.1 秒能量占比、能量最集中的位置 | 只记录，不判 |

  **响度的算法**：标准的 LUFS 要按 400 毫秒分块来算，0.15 秒的声音没法用标准方法测。这里先做 BS.1770 规定的 K 加权滤波，再对整条声音算均方，换算成"短片段近似 LUFS"。README 里要写明：这个数只用来让几条声音彼此对齐，不能和别处测出的 LUFS 直接比较。
- `preview(y, sr, qc, title) -> Image`：一张约 900×420 的图。
  - 上半部分是波形，画出 −1 dB 线和清单时长那条竖线。
  - 下半部分是频谱：对数频率轴，50 Hz–20 kHz。
  - 底部一行写主要的数字和不合格项。
  - 时间轴用毫秒标注。
- `compare(images, names) -> Image`：把几张预览图竖着拼成一张对照图。
- `write_wav` / `read_wav`：标准库的 `wave`，单声道、44.1 kHz、16 位。

**`sound.py`**：

- `requested_seconds(target)`：向接口要多长的声音。等于 max(0.5, 目标 + 0.3)，按 0.1 秒向上取整。多要 0.3 秒，是给"找声音最小的地方截断"留余地。
- `next_number(folder, name)`：扫描文件夹里已有的 `<名>_NNNNN.*`，取最大编号加一。保存节点和 `ga fix` 都用它。
- `save_candidate(folder, name, src, y, record) -> 路径`：写 `<名>_NNNNN.wav`、`.src.wav`（原始声音）、`.json`、`.preview.png`。
- `fix_file(wav, ops) -> 新路径`：从同名的 `.src.wav` 出发，带上记录里的处理参数，再叠加这次的修整，重新处理、重新质检，存成下一个编号。`.json` 里的 `from` 和 `fix` 记下来源和这次的修整。修整是在原始声音上重算的，所以改几次都不会越改越差。
- `credits_line(final_wav, record)`：生成 CREDITS 那一行。

### 节点

| 节点类（中文名） | 输入 | 输出 | 做什么 |
|---|---|---|---|
| `GAStyleCard`（已有） | | | 风格卡里写音色要求 |
| `GAPromptExpand`（已有） | `asset_type` 新增一种 `sound_effect` | prompt、negative、meta | `asset_type` 是 `sound_effect` 时，`expand_prompt` 改用模板 `prompts/expand_sfx.md`，把中文描述扩写成英文的音效提示词。不想要的东西写成正面说法并进 prompt（比如 "dry, no reverb tail"），negative 输出留空。扩写缓存、修订意见、选 item 的用法都和出图一样 |
| `GASoundGenerate`（出音效） | prompt、`duration`（清单时长，秒）、`profile`、`seed`、tag、meta | `audio`（原始声音，ComfyUI 的 AUDIO 类型）、meta | 按 `requested_seconds` 向接口要声音，解码后输出，meta 里记下模型、参数、请求秒数、估算费用、授权、生成时间 |
| `GASoundProcess`（本机处理） | `audio`、meta（这两个都是按需读取的输入）、处理参数（`silence_db`、`loudness`、`peak_db`、淡入淡出、`trim_start_ms`、`length`、`pitch`、`gain_db`）、判定线、`source`（隐藏用，由页面脚本填） | `audio`（处理后的）、`source`（原始的）、meta | 执行 `process` 和 `measure`，节点上显示预览图和数字（`ui`）。`source` 不为空时，不向上游要 `audio` 和 meta，改从那条候选的 `.src.wav` 和 `.json` 读，所以上游的扩写和出音效都不会运行，不花钱 |
| `GASaveSound`（保存音效） | `audio`、`source`、meta、`subfolder`、`name` | | 用 `save_candidate` 存文件，节点上显示预览图和文件路径（`ui.ga_files`）。按钮：「保存为定稿」（复用 `/game_art/save_final`，后台按后缀认出 wav）和「按处理参数重做这条」 |

- 这几个新节点放在 `comfy_nodes/nodes/sound_*.py`，登记进注册表。AUDIO 和 numpy 之间的互相转换写在 `comfy_nodes/tensors.py`。
- **编辑器里怎么修**：先改「本机处理」节点上的参数，再点「保存音效」上的「按处理参数重做这条」。页面脚本（`web/save_sound.js`）把最近那条候选的路径写进处理节点的 `source`，排队运行，然后马上清空 `source`。新结果存成下一个编号。整个过程不经过云端。这和「质检结果」节点「修这张」用的是同一套机制。
- **选 item**：`/game_art/briefs` 返回的每一项多带一个 `duration`。`prompt_expand.js` 选中一项后，除了现有的填 brief、改保存的文件名，还要把时长填进「出音效」节点的 `duration`。命令行的 `preset.apply_item` 做同样的事。
- **试听**：工作流里默认接一个 ComfyUI 自带的「预览音频」节点，接在处理后的 `audio` 上。命令行跑预设时，`prune_to("save")` 会把它去掉。
- 新的 API 工作流是 `workflows/sound/sound_effect.json`，节点名是 `style`、`expand`、`gen`、`proc`、`save`、`listen`。项目方在编辑器里打开它，填好清单和风格卡后另存为项目预设，比如 `art/common/workflows/sfx.json`。

### 清单和风格卡（放在游戏项目里）

- 清单就是现有的 `briefs.yaml` 格式，整份清单写 `asset_type: sound_effect`。`BriefItem` 加一个 `duration` 字段（单位秒，取值 0.1–4），`asset_type` 是 `sound_effect` 的项必须写。`prefix` 照旧拼在每条描述前面。
- 风格卡就是现有的 `StyleCard`，`description`、`positive`、`rules` 里写音色要求。

### 命令行

- `ga run --preset sfx.json --item hit_1 [--max-cost] [--dry-run] [--json]`：和出图走同一条路（读预设 → 套用 item → 提交给 ComfyUI → 从保存节点的 `ga_files` 取结果）。输出新候选的路径、质检结果、预览图路径和费用。
- `ga regen <候选.wav> --note "…" [--reset]`：和出图的 regen 一样，修订意见会累积；要开着 ComfyUI；花钱。
- `ga fix <候选.wav> [--start 毫秒] [--length 秒] [--pitch 半音] [--gain dB] [--fade-in 毫秒] [--fade-out 毫秒]`：调用 `sound.fix_file`，纯本机，不花钱。一个选项都不写时报错。
- `ga qc <候选.wav>`：重新量指标、重新画预览图，写回 `.json`。纯本机。
- `ga final <候选.wav> [--name] [--force]`：拷成 `<名>.wav` 和 `<名>.json`（`.src.wav` 和预览图不跟着拷），候选不删。输出 CREDITS 那一行，也写进 `.json` 的 `credits` 字段：

  `| hit_1.wav | ElevenLabs eleven_text_to_sound_v3 生成（2026-12-10），提示词见 hit_1.json | ElevenLabs Sound Effects Terms … <url> |`

- `ga compare <wav…> [--out 图.png]`：多条候选拼成一张对照图。
- 现有的 `fix`、`regen`、`qc`、`final` 按文件后缀分流：`.wav` 走音效，`.png` 照旧走图片。图片专用的选项（`--issue`、`--layout` 等）用在 `.wav` 上时报错。
- `assets` 里的 `checked_asset`、`finalize` 等函数改成认 `.png` 和 `.wav` 两种后缀。
- `estimate.py`：`GASoundGenerate` 的费用 = `requested_seconds(duration)` × `per_second`。`GASoundProcess` 的 `source` 不为空时，上游不运行，不计费用。
- `ga config check`：配置了 `sound` 组时，检查密钥的环境变量有没有设（只看有没有，不看值），以及能不能找到 ffmpeg。

### `.json` 记录

```json
{"kind": "sound", "file": "hit_1_00001.wav", "source": "hit_1_00001.src.wav", "item": "hit_1",
 "brief": "…完整描述…", "duration": 0.15, "prompt": "…英文提示词…", "feedback": [],
 "provider": "elevenlabs", "model": "eleven_text_to_sound_v3",
 "params": {"duration_seconds": 0.5, "output_format": "mp3_44100_128", "prompt_influence": 0.6},
 "generated_at": "2026-12-10T…", "license": {"name": "…", "url": "…"},
 "cost": 0.001, "tag": "run/xxxx", "preset": "/abs/sfx.json",
 "process": {"params": {"...": "..."}, "trim_head_ms": 12, "cut_at_s": 0.153, "gain_db": 4.2, "loudness_reached": true},
 "qc": {"kind": "sound", "ok": true, "metrics": {"...": "..."}, "fails": []},
 "from": null, "fix": null}
```

### 示例和文档

- `examples/sound/briefs.yaml`（就是要的那四条）和 `examples/sound/style_card.yaml`。README 的"示例文件"表里列出来。
- README 加一节"出音效"：配置、密钥、编辑器里怎么用、命令、费用、授权、响度数字怎么理解、已知限制。
- CLAUDE.md：在节点对应表里加新节点，补上实现原理，在"想改 X 该动哪里"表里加几行，在命令表里加几条。
- 改完要重启 ComfyUI，再运行 `ga comfy export-editor`。交付时提醒使用者这两步。

## 交给实现时决定的事

- 频谱的窗长和配色，预览图的具体版式。
- 截断点搜索的步长。
- 节点上参数的排列顺序和 tooltip 的写法（照规矩用大白话写）。
- 测试里用什么合成声音当样例。

## 验收（要真花钱，等项目方配好密钥并点头后再做）

1. 四条都跑一遍 `--dry-run`，看估算费用。
2. 每条各出 2–3 个候选（命令行和编辑器各试一次），看质检结果和预览图。
3. 试 `fix` 和编辑器里的「按处理参数重做这条」，确认账本里没有新的扣费。
4. 试 `final`，看 CREDITS 那一行。
5. 核对账本里的实际花费，预计总共不到 0.05 美元（不含月费）。

好不好听要靠制作人去听。
