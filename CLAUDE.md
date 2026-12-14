# CLAUDE.md

给 Claude 和其他 AI 工具的工作说明。[README.md](README.md) 是门面，`docs/guide/` 讲怎么使用；干活的规矩、实现原理、代码导读和扩展方法都在这里。

## 项目名

项目叫 **Galley**（2026-12 由 ComfyUI-GameArt 改名，取印刷"校样"的意思）。2026-12-12 的重构把代码里的旧名字也一次换掉了，不留别名：包名 `galley`、命令 `galley`、配置目录 `~/.galley`、节点类前缀 `Galley`、数据类型 `GALLEY_*`、后台接口前缀 `/galley/`、临时目录 `galley_*`、环境变量 `GALLEY_API_KEY` / `GALLEY_BASE_URL` / `GALLEY_CONFIG`。唯一的例外是 `custom_nodes/` 下的链接名 `galley_nodes`：ComfyUI 按目录名把入口登记成模块，叫 `galley` 会遮住同名的核心包。旧版（标签 `v0.1-game-art`）留下的配置、预设和记录用 `tools/migrate_from_game_art.py` 迁移，ComfyUI 里的旧链接由 `galley comfy install` 去掉。**使用者看得见的名字都要用 Galley**。

## 文档分工

- **README 只做门面**，版式参照 agent-sprite-forge：开头一句话和一张动图（出图、动画都要看得到），然后出图、动画各一节（以图为主，文字几行），快速开始，文档索引，示例文件（折叠），许可。不写"为什么做""功能列表""怎么用"这类大段文字，不展开讲每个节点和每条命令；**不出现具体游戏项目的名字**（2026-12-13 仓库主人定）。配图放 `docs/assets/readme/`，都要是 Galley 真实出的。
- **详细用法写在 `docs/guide/`**：`workflows.md`（每个工作流做什么、节点怎么连、默认设置；新增或改了工作流要更新）、`image.md`（出图：编辑器里的每个节点、序列帧、模板合成）、`cli.md`（全部命令、预设、批量、退出码）、`sound.md`（音效）、`config.md`（配置）、`faq.md`（常见问题）。不写实现细节。
- **实现原理、代码导读、扩展方法写在本文件。**
- 每个功能在 `examples/` 下保留一份对应的配置或描述示例（配置、风格卡、描述清单、标准风格图、合成版式、批量清单）。风格卡、描述清单和标准风格图是配套的一组，取自《三国守御录》项目的 `art/style/`，那边定稿有变化时这里要跟着换，README 的"示例文件"表里要列出来。
- 新增功能时三处一起更新：用法进 `docs/guide/` 对应的那篇（README 的功能列表、工作流表视情况加一行），原理进本文件，示例进 `examples/`。

## 提交

- **提交信息里不要加 AI 署名**：不写 `Co-Authored-By: Claude …`，不写 `Claude-Session: …`，也不写"Generated with …"之类的行。提交信息只有标题和正文。这条规矩优先于工具自带的默认做法。
- 提交信息用简体中文，标题格式 `类型(范围): 说明`，类型用 `feat`、`fix`、`refactor`、`docs`、`test`、`chore`。
- 按功能分批提交，一个提交只做一件事，每个提交单独都能通过检查。
- 提交前先征得同意；推送默认由仓库主人自己执行，仓库主人明确要求推送时直接推送，不用再确认。

## 提交前的检查

三项都必须 0 错误、0 告警，不用 `# type: ignore`、`# noqa` 压制：

```bash
uv run pytest -q -W error
uv run mypy
uv run ruff check
```

## 改动时要注意

- `workflows/*.json` 是给命令行和批量流程用的 API 格式；`build/editor-workflows/*.json` 是由它们生成的编辑器格式（`galley comfy export-editor`），只在本机生成、不入库（已写进 `.gitignore`）。改了节点的输入输出或 API 工作流，要重新生成编辑器格式。
- ComfyUI 侧边栏里的 `Galley/` 链接到 `build/editor-workflows/`，使用者在编辑器里存的工作现场也会落在这里；整个 `build/` 是本机生成物，不提交。
- 改了 Python 代码要重启 ComfyUI 才生效；改了 `src/galley/nodes/web/` 下的脚本刷新页面即可。改完要提醒使用者。
- 节点的说明文字（`DESCRIPTION`、`tooltip`）是写给不懂技术的美术和策划看的，用大白话。
- 新增节点：在 `src/galley/nodes/<领域>/` 新建文件，并加进 `src/galley/nodes/registry.py` 的注册表；用法写进 `docs/guide/image.md`，对应的核心代码登记到本文件的"节点对应的核心代码"表里。

## 安全

- 不要读取、打印或索要任何密钥，不要查看 `~/.galley/.env`。
- 出图和改图要花钱：不要自行运行会调用云端出图模型的命令（包括 e2e 测试），除非使用者明确要求。

## 实现原理和代码导读

分四块：

```
        命令行 / AI 助手                              ComfyUI 编辑器
             │ 敲命令                                      │ 点"运行"
             ▼                                            ▼
   ┌──────────────────┐   HTTP：提交工作流 JSON   ┌───────────────────┐
   │ ① 命令行 galley  │ ────────────────────────▶ │  ComfyUI 服务      │
   │ galley/cli       │ ◀──────────────────────── │                   │
   └────────┬─────────┘   HTTP：查进度、下载结果   └─────────┬─────────┘
            │ 批量时                                         │ 按连线顺序执行节点
            ▼                                              ▼
   ┌──────────────────┐                          ┌───────────────────┐
   │ ④ 批量流程       │                          │ ② 节点            │
   │ galley/batch     │                          │ galley/nodes      │
   └────────┬─────────┘                          └─────────┬─────────┘
            │ 质检时直接调用                                 │ 每个节点的 run() 只是薄薄一层
            ▼                                              ▼
   ┌────────────────────────────────────────────────────────────────┐
   │ ③ 核心库（galley 下的其余部分）                                   │
   │ core（配置、记账、估价、记录） · providers（调云端模型）             │
   │ prompting（风格卡、清单、扩写、看图、质检、修图指令）                 │
   │ image（图片） · sound（音效） · anim（动画） · comfyapi（调 ComfyUI） │
   └────────────────────────────────────────────────────────────────┘
```

**目录**（2026-12-12 重构后）。按领域分：image / sound / anim 三个领域各自有核心代码、节点、工作流、示例、文档、测试，六处一一对应。依赖是单向的：`core ← providers ← prompting ← {image, sound, anim} ← {nodes, cli, batch}`，领域之间不互相引用（anim 要用图片工具时只用 `image` 的公共函数）。一个例外：`prompting/briefs.py` 读清单时要校验序列帧的切法，引用了 `image/sprite_sheet.py`。

```
comfyui/__init__.py      ComfyUI 入口，整个仓库唯一改 sys.path 的地方；custom_nodes/galley_nodes 链到这个目录
src/galley/
  core/                  config paths errors ledger estimate catalog（模型列表缓存）records（.json 附带记录）
                         pictures（图片编码、给看图模型的棋盘格底）media（ffmpeg）
  providers/             base（协议）registry router openai_compat gemini_image elevenlabs_sfx video/（图生视频）
  prompting/             style briefs refs expand analyze qc fix，模板在 templates/{image,sound,anim}/
  image/                 alpha subject seamless sheet_preview compose sprite_sheet pixel/（调色板、像素网格、hibit）
  sound/                 dsp（本机处理）candidates（候选和定稿）
  anim/                  图生视频 → 游戏动画（见下文"动画"）
  comfyapi/              client workflow editor：Galley 调 ComfyUI 的 HTTP 客户端
  nodes/                 registry common tensors routes，节点在 image/ sound/ anim/，页面脚本在 web/{image,sound,anim,shared}/
  batch/                 manifest store image_graph anim_graph
  cli/                   __init__（main）_apps（typer 对象）common（共用部分）preset commands/（一组子命令一个文件）
workflows/{image,sound,anim}/   API 格式（入库）
build/editor-workflows/          编辑器格式（本机生成，不入库）
examples/{image,sound,anim,batch}/
tools/migrate_from_game_art.py   旧版数据的一次性迁移
tests/                           和 src/galley 一一对应
```

**有两个进程。** `galley` 在终端里运行，它自己不出图，只负责"提交、等待、下载"，完全不知道工作流里有什么节点。真正执行节点、调用云端模型的是 ComfyUI 进程。核心库被两边共用，只依赖 requests / pydantic / PyYAML / Pillow / numpy，所以能在 ComfyUI 自带的 Python 里直接运行；torch 只出现在 `src/galley/nodes/`。

**三个入口**

| 入口 | 位置 | 说明 |
|---|---|---|
| 命令行 | `src/galley/cli/__init__.py` 的 `main` | 每组子命令一个文件（`cli/commands/`），每个子命令是一个函数，真正的逻辑在其内部的 `body()` 里，外层 `common.guarded()` 把错误统一转成中文提示和退出码 |
| ComfyUI 加载节点 | `comfyui/__init__.py` | `galley comfy install` 在 `custom_nodes/` 下建符号链接 `galley_nodes` 指向 `comfyui/`；这个文件把 `src/` 加进搜索路径，从 `galley.nodes` 取 `NODE_CLASS_MAPPINGS`，`WEB_DIRECTORY` 写成 `src/galley/nodes/web` 的绝对路径（ComfyUI 按链接本身的路径拼接，相对路径里的 `..` 会退到 `custom_nodes/`） |
| 编辑器里的脚本 | `src/galley/nodes/web/` | 按领域放在 `image/`、`sound/`、`anim/`，几个领域共用的在 `shared/`（ComfyUI 会递归加载子目录；脚本里引用 ComfyUI 自己的模块要写 `../../../scripts/app.js`）。每个文件服务一个节点，需要后台配合的接口在 `src/galley/nodes/routes.py`。`style_card.js`：把风格卡文件读进编辑框、支持拖入。`reference_images.js`：把拖进来的图片变成「加载图像」节点并连线。`prompt_expand.js`：读描述清单、点 `item` 选一项并填进 `brief`。`save_asset.js`：点 `subfolder` 弹系统的文件夹选择窗口；「保存为定稿」按钮调 `/galley/save_final`，后台不弹窗，用 `finalize_asset` 把图和记录存成 `subfolder` 里的 `<name>.png`，已有的直接替换；节点上的「定稿后删除候选图」开关（默认关，状态存在 `node.properties.galley_final_cleanup`，不是节点的输入）打开时请求里带 `cleanup: true`，后台存好定稿后用 `_remove_candidates` 删掉同目录下 `<name>_五位编号` 的图和记录，别的文件不碰（`saveFinal` 是导出的，`qc_review.js` 的同名按钮也用它）；「另存选中的图…」按钮调 `/galley/save_as`，后台弹窗选文件夹后用 `copy_asset` 把图和记录复制过去（节点运行时在 `ui.galley_files` 里给出每张图的完整路径）。`qc_review.js`：「质检结果」节点上的面板，把勾选的问题写回「提示词扩写」的 `feedback`。`save_sound.js`：「保存音效」上的「按处理参数重做这条」（选文件夹、定稿、另存由 `save_asset.js` 一起处理，它认 `GalleySaveAsset` 和 `GalleySaveSound` 两种节点）。`anim/anim_review.js`：动画「审阅」节点上的面板（接受这段、带意见重拍、只重剪，见下文"动画"） |

**一次 `galley run` 走过的路**（`cli/commands/run.py`）

```
load_workflow ─▶ apply_sets ─▶ fill_tags ─▶ upload ─▶ submit ─▶ wait ─▶ download_outputs
   读 JSON        套用 --set     填记账标签    传参考图   提交      轮询等待    下载图片
```

前两步在 `comfyapi/workflow.py`，后四步在 `comfyapi/client.py`。

**工作流文件**是一个字典，键是节点名：

```json
"gen": {
  "class_type": "GalleyCloudGenerate",
  "inputs": { "prompt": ["expand", 0], "negative": ["expand", 1], "size": "1024x1024", "n": 1 }
}
```

`class_type` 对应 `src/galley/nodes/` 里的一个节点类；普通值是参数；`["expand", 0]` 是连线，表示取 `expand` 节点的第 0 个输出。`--set gen.n=1` 改的就是 `gen` 节点的 `n`。

**节点类的结构**都一样，读任何一个只需要看 `INPUT_TYPES`（有哪些参数）和 `run`（做了什么）：

```python
class GalleyCloudGenerate:
    RETURN_TYPES = ("IMAGE", "MASK", "GALLEY_META")   # 输出口的类型和顺序
    RETURN_NAMES = ("image", "mask", "meta")      # 输出口的名字

    @classmethod
    def INPUT_TYPES(cls): ...                     # 输入口和控件

    def run(self, prompt, negative, size, n, ...):
        return (image, mask, meta)                # 按 RETURN_TYPES 的顺序返回
```

输出口的顺序和名字由 `RETURN_TYPES` / `RETURN_NAMES` 决定，`return` 的元组按位置填进去。改顺序要这几处一起改，并更新工作流里按序号引用的连线。

**节点对应的核心代码**

| 节点类 | `run` 里的关键调用 | 核心库位置 |
|---|---|---|
| `GalleyStyleCard` | `load_style_card` | `prompting/style.py` |
| `GalleyReferenceImages` | `parse_ref_paths`、`load_ref_images` | `prompting/refs.py` |
| `GalleyPromptExpand` | `expand_prompt`；`brief` 为空时按 `item` 用 `load_briefs` 从描述清单取 | `prompting/`，模板在 `templates/image/expand.md`；描述清单在 `prompting/briefs.py` |
| `GalleyReferenceAnalyze` | `analyze_reference` | `prompting/`，模板在 `templates/image/analyze.md` |
| `GalleyCloudGenerate` / `GalleyCloudEdit` | `router.generate` / `router.edit` | `providers/router.py` |
| `GalleyRemoveBackground` | `remove_background` | `image/` |
| `GalleyMakeSeamless` | `make_seamless`、`tile_preview`（本机处理，不调模型） | `image/` |
| `GalleyQCScore` | `qc_score` | `prompting/`，模板在 `templates/image/qc.md` |
| `GalleyQCReview` | `qc_score`、`common_issues`；修图时 `fix_instruction`、`router.edit` | `prompting/`，模板在 `templates/image/qc.md`、`templates/image/common_issues.md`；节点上的面板在 `src/galley/nodes/web/image/qc_review.js` |
| `GalleyComposeTemplate` | `compose` | `image/compose.py` |
| `GalleySpriteSheet` | `slice_sheet`、`check_frames`、`save_preview`（本机处理，不调模型） | `image/sprite_sheet.py` |
| `GalleySoundGenerate` | `router.sound`、`dsp.decode`、`candidates.requested_seconds` | `providers/elevenlabs_sfx.py`（`SoundProvider` 协议在 `providers/base.py`），解码在 `sound/dsp.py` |
| `GalleySoundProcess` | `candidates.render`（`dsp.process` + `dsp.measure`）、`dsp.preview`；重做时 `_redo_source` 读 `.src.wav` | `sound/dsp.py`、`sound/candidates.py` |
| `GalleySaveSound` | `candidates.save_candidate`；定稿走 `save_asset.finalize_asset`（认 `.wav`，调 `candidates.add_credits`） | `sound/candidates.py`；按钮在 `src/galley/nodes/web/shared/save_asset.js`（和保存资产共用）和 `save_sound.js` |
| `GalleySaveAsset` | 直接写 PNG 和 `.json`；`clean_faint_alpha`；记录里有 `sheet` 时调 `sprite_sheet.process` 写对齐图和动图；定稿和另存是 `finalize_asset`、`copy_asset`，序列图定稿时调 `sprite_sheet.export_final` | 写文件的逻辑在节点里，清理在 `image/`，复制图和记录的 `copy_with_record` 在 `core/records.py`（和 `galley final` 共用） |
| `GalleyAnimMaster` / `GalleyAnimAction` | `job.create`、`job.for_action`；选 item 时 `load_anim_briefs` | `anim/job.py`、`anim/briefs.py` |
| `GalleyMotionExpand` | `pipeline.expand`（`motion.expand_motion`） | `prompting/motion.py`，模板在 `templates/anim/` |
| `GalleyAnimPrepare` / `GalleyVideoGenerate` / `GalleyAnimLoadClip` | `pipeline.prepare`、`pipeline.generate`（`router.video`）、`pipeline.load_clip` | `anim/prepare.py`、`providers/video/unified.py` |
| `GalleyAnimGates` / `GalleyAnimMatte` / `GalleyAnimRegister` | `pipeline.gates`、`pipeline.matte`、`pipeline.register` | `anim/gates.py`、`anim/clip.py`、`anim/register.py` |
| `GalleyAnimFinish` / `GalleyAnimCut` | `pipeline.finish`（`finish_clip`）、`pipeline.cut`（`loop.select` / `retime.retime_oneshot`；跳拖影、补帧在 `pick`） | `anim/finish/`、`anim/loop.py`、`anim/retime.py`、`anim/pick.py` |
| `GalleyAnimReview` | `pipeline.review`（接触表、预览动图、`qc_anim`）、`review.panel` | 面板在 `src/galley/nodes/web/anim/anim_review.js` |
| `GalleyAnimExport` / `GalleyAnimProfile` | `pipeline.export`（`export.package`、`verify`、`export_godot`）、`pipeline.cast_check` | `anim/export.py`、`anim/export_godot.py`、`anim/register.py` |

节点之间传八种数据：`STRING`、`IMAGE`、`MASK`、`GALLEY_STYLE`（风格卡对象）、`GALLEY_REFS`（参考图列表，每张保留原始尺寸）、`GALLEY_META`（随图流转的元数据字典）、`GALLEY_ANIM`（动画的任务句柄，见下文"动画"），以及音效用的 ComfyUI 自带类型 `AUDIO`（`{"waveform": [B, 声道, 样本数], "sample_rate"}`，和 numpy 的互转是 `nodes/tensors.py` 的 `audio_to_np` / `np_to_audio`，核心库只认单声道、44.1 kHz 的 numpy 数组）。ComfyUI 的 `IMAGE` 不带透明度，所以透明度单独放在 `MASK` 里并排传，约定 `mask = 1 - alpha`；少接一根 `mask` 线，透明背景就丢了。转换代码在 `src/galley/nodes/tensors.py`。

**调用云端模型的链路**

```
节点.run() ─▶ Router.generate(profile, req, tag)      providers/router.py
                │  resolve：模型组名 → 目标列表；或直接解析 provider:model
                │  _run：按顺序逐个尝试，失败换下一个，每次尝试都记账
                ▼
              get_provider(settings, 名字)             providers/registry.py
                ▼
              OpenAICompatProvider.generate(...)       providers/openai_compat.py
                │  普通模型：POST <base_url>/images/generations
                │  Gemini 图片模型：providers/gemini_image.py 组请求体、解析响应
                ▼
              ImageResult ─▶ 回到节点，转成 IMAGE + MASK
```

`providers/base.py` 定义数据结构和 `Provider` 协议（`chat`、`generate`、`edit` 三个方法）；`core/ledger.py` 是账本，每次调用追加一行到 `<data_dir>/ledger.jsonl`，按标签前缀统计花费；`core/catalog.py` 获取并缓存服务商的模型列表；`core/config.py` 读配置并加载同目录的 `.env`。

**批量**在 `src/galley/batch/`：`manifest.py`（清单格式和校验）、`store.py`（批次目录里的文件怎么摆）、`batch/image_graph.py`（用 LangGraph 写的状态图，流程定义在 `build_graph`）。它和单次运行的衔接点是 `build_workflow`：把这一项的描述填到 `expand.brief`，候选数填到 `gen.n`（或 `edit.n`），风格卡填到 `style.path`。所以批量用的工作流要求节点叫 `expand`、`gen` 或 `edit`、`style`、`save`。

**编辑器里的交互怎么做的**

ComfyUI 的图不能成环，节点之间也只能顺着连线传数据。凡是"下游的结果影响上游的输入"或"点一下弹个东西"的功能，都不走连线，而是由 `src/galley/nodes/web/` 下的页面脚本直接改节点上的控件值：

- **质检问题回流**：`GalleyQCReview.run` 返回 `{"ui": {"galley_qc": [...]}, "result": (...)}`，页面脚本在 `onExecuted` 里拿到 `ui` 部分画面板，状态存在 `node.properties.galley_qc`。点「采纳并重新生成」时，脚本顺着输入连线往上找到 `GalleyPromptExpand`，把勾选的问题追加到它的 `feedback` 控件，再调用 `app.queuePrompt`。
- **修这张**：`GalleyQCReview` 的 `image` / `mask` / `meta` 是按需读取的输入（`"lazy": True`）。页面脚本把 `{"file", "notes"}` 写进节点的 `fix` 控件再排队；`check_lazy_status` 看到 `fix` 非空就不向上游要这三个输入，上游的扩写和出图不执行。节点改从临时目录 `galley_qc/` 取上次存下的原图和记录（每次质检都会存一份）。`fix_instruction`（模板 `templates/image/fix.md`）让看图模型**对着这张图**写完整指令：先如实描述要保留的画面，再写具体改动，末尾由代码拼上风格卡的 `positive`。改图请求里原图排第一，`refs` 输入里的标准风格图跟在后面当画风的锚（`fix_with_refs` 可关）。修图的模型、画质、保真度都是节点上的控件（`edit_profile`、`fix_quality`、`fix_fidelity`），作为 `ImageRequest.params` 发出去，优先于配置里给模型写的 `params`；模型不认 `input_fidelity` 时去掉它重试一次。使用者不想为这些事去改配置文件，以后同类的可调项也优先做成节点上的控件。返回的 `ui` 里 `mode` 是 `fix`，脚本据此把新图追加到列表而不是替换。排队后脚本立刻清空 `fix`，所以它只对那一次运行有效。
- **为什么修图要这样设计**（2026-11 实测关羽连修三轮的教训）：只发"原图 + 改动清单"时，指令里没有画风，质检意见里又混着"太卡通""细节太少"这类和 Q 版风格相反的话，每修一轮画风就往写实偏一点，而且下一轮是在已经偏了的图上继续改。所以现在：指令带完整的保留描述和风格卡；带画风锚；质检的问题分 `detail` / `layout`，页面上只把细节类带进修图且一次最多 3 条（`MAX_FIX_ISSUES`）；`qc.md` 明确"风格卡规定的画风特征不是问题"。给节点加可选输入时排在 `optional` 的最后，旧工作流里存的控件值才不会错位。
- **质检结果和保存资产的联动**：两个节点之间没有回传的连线，靠页面脚本对号入座。`qc_review.js` 在每次运行后把"这次产出的是第几张"记在 `state.lastBatch`；紧接着 `save_asset.js` 收到保存结果（`ui.images` 和 `ui.galley_files`），顺着输入连线找到上游的质检结果节点，按顺序把文件记到对应那几条的 `saved` 上（张数对不上就不记）。之后点缩略图时，`showInSave` 把 `app.nodeOutputs[保存节点 id]` 换成这张图，让编辑器重画预览；「保存为定稿」调 `/galley/save_final`（位置和名字取下游保存节点的 `subfolder` 和 `name`），「另存这张…」调 `/galley/save_as`。没有 `saved` 的图退回用质检时存在临时目录里的原样（`path`）。
- **省钱的三个开关**（2026-11 按账本实测加的：带参考图出一张图，输入约占费用的两到三成；质检每次约 1 美分）：
  - 参考图缩小：`GalleyReferenceImages` 的 `shrink` / `shrink_size`，在节点里用 `subject.shrink_to` 缩到长边 512 再输出，下游拿到的就是小图。「修这张」的底图取自质检节点自己存的原图，不受影响。
  - 扩写复用：`GalleyPromptExpand` 的 `reuse`。`expand.expand_key` 把描述、素材种类、风格卡内容、参考图描述、整理后的修订意见、模型组算成指纹，命中时直接返回 `<data_dir>/expand_cache.json` 里存的提示词（最多 300 条）。关着 `reuse` 时仍会写入，所以重新打开后沿用的是最近一版。
  - 主体大小由程序管，不问模型：`subject.subject_ratio` 按透明度（不低于 `SUBJECT_ALPHA`）量主体的高度占比，随质检结果一起发给页面（`subject`，不透明的图是 `null`）；`templates/image/qc.md` 里明确要求模型不评价主体大小，因为它估不准。「调整大小」把 `{"file", "resize": true}` 写进 `fix` 再排队，节点调 `subject.fit_subject`（裁出主体、等比例缩放、居中贴回原尺寸画布），不调任何模型，`ui` 的 `mode` 是 `fix` 并带 `resized: true`，页面脚本的 `appendFix` 把原来那张的得分和问题沿用过来。命令行的 `galley fit` 用的是同一个函数。主体很宽时 `fit_subject` 以宽度不超过画面的 `MAX_SUBJECT_WIDTH` 为准，高度到不了目标；`subject.subject_target` 算出这张图实际能到几成（`subject_target`），页面和 `galley fit` 都拿它而不是目标值来判断"要不要调"，否则会一直提示调整却调不动。差多少算偏离是节点参数 `subject_tolerance`，随结果发给页面（`tolerance`）；负数表示不检查，页面不显示占比也不出按钮（`subjectChecked`）。占比是按整个不透明范围量的，举着长兵器的角色身体会比空手的略小，这是已知的局限。
  - 质检按需：`GalleyQCReview` 的 `auto_qc`。关掉后结果里 `score` 是 `null`；「质检这张」把 `{"file", "qc": true}` 写进 `fix` 再排队，节点只给那一张调 `qc_score`，输出用 `ExecutionBlocker` 拦住下游（否则保存节点会把同一张图再存一遍），`ui` 的 `mode` 是 `qc`，页面脚本用 `applyQC` 把分数填回原来那一条。
- **描述清单**：网页没有 yaml 解析器，也拿不到拖入文件的路径，所以清单交给后台的 `/galley/briefs` 解析。选中一项后脚本把描述写进 `brief` 控件，后台运行时只认 `brief`；`brief` 为空且给了 `item` 时才自己读文件（命令行用法）。
- **拖入的文件**：拿不到完整路径时，控件里写 `拖入:<文件名>`（Python 和 JS 两边的 `DROPPED_PREFIX` 要一致），内容存在编辑框或 `node.properties` 里。
- **节点上的自定义面板**用 `node.addDOMWidget`，并设 `serialize: false`，不占 `widgets_values` 的位置，也不随任务发给后台。面板的宽度要自己卡住：编辑器给面板的宽度取的是 `node.width`，在新版前端里它是"节点大小和内容量出来的大小里较大的那个"，节点被拖窄后会比画出来的节点宽，内容冲出右边。`qc_review.js` 在 `onDraw` 里把面板的 `max-width` 设成 `node.size[0]` 减去两侧边距。

**序列帧（sprite sheet）**（2026-12 应《三国守御录》美术的需求加的）。一张图里排多帧，出图走的还是「扩写 → 生图 → 质检 → 去背景 → 保存」那条线，只在保存前多一个「序列帧」节点；不做逐帧出图、补帧、骨骼。

- **切法从哪来、怎么流到各处**：清单里序列帧的项（`BriefItem` 的 `cols` / `rows` / `anchor` / `loop` / `fps` / `frames` / `same_as_ref`）在 `parse_briefs` 里就校验（`_check_sheet`：三个字段写全、`frames` 条数等于格数、排法在 `sprite_sheet.LAYOUTS` 里），所以报错在提交之前。`BriefList.full_brief` 用 `sprite_sheet.sheet_brief` 把固定那段话拼进描述，下游的扩写、记录、`regen` 都只认这段完整的 `brief`；没写 `asset_type` 时是 `sprite_sheet`（`expand.ASSET_TYPES` 里那条让扩写模型原样保留格数）。选 item 时，命令行的 `preset.apply_item` 和页面的 `prompt_expand.js`（`applySheet`，数据来自 `/galley/briefs` 每项的 `sheet`）做同一件事：把切法填进 `sheet` 节点（`GalleySpriteSheet`）的控件，把 `gen.size` 改成 `canvas_for` 给的画布。预览底色 `background` 是项目在预设里配的，选 item 不动它。
- **节点只管显示，写文件在保存节点**：`GalleySpriteSheet` 把图原样往下传，只在 meta 里加 `sheet`（切法），自己算一遍切帧和检查用来在节点上播动图（`ui.images` + `animated`，GIF 存在临时目录 `galley_sheet/`）和出 `report`。`GalleySaveAsset` 看到 meta 里有 `sheet`，存完 PNG 后调 `sprite_sheet.process` 对**存下来的那张图**再算一遍，在旁边写 `<名>_00001.aligned.png`、`<名>_00001.preview.gif`，把帧大小、对齐点、检查结果写进 `.json` 的 `sheet`。保存节点的预览（`ui.images`）对序列图给的是这张动图而不是原图，并带 `animated`，所以流程最后看到的是会动的结果；`galley_files` 仍是原图的路径，和 `images` 按顺序一一对应，定稿、另存、质检面板的联动都不受影响（`qc_review.js` 的 `showInSave` 换图时看到 `.gif` 也会带上 `animated`）。这样 `galley slice`、`galley final` 和节点用的是同一个函数、同一份记录；`fix`、`regen` 的新图经过同一条下游，自然会重新切。
- **对齐**（`slice_sheet`）：等分切格 → 每格量"有东西"的外框（透明度 > `SOLID_ALPHA`，100）→ 把整格平移到让对齐点重合（`center` 是外框中心，`bottom` 是外框底边中点）→ 所有帧同样大，取最大那帧加边。只平移不缩放，所以不存在预乘透明度的问题；切之前 `clear_hidden` 把全透明像素的颜色清零（模型出的透明底图那里可能藏着光雾）。不把人缩放到和参考图一样高，那是引擎的事。
- **每帧时长和最强帧**（2026-12 按逐帧看命中特效的结论加的）：`SheetSpec.durations`（毫秒，条数等于格数，空 = 按 fps 每帧一样长）和 `peak`（第几帧最强，0 = 不标）。`frame_durations` 给预览动图和定稿的 `.frames.json`（`durations_ms`、`peak`）用；节点上 `durations` 是一行逗号隔开的文字（`parse_durations` / `sheet_inputs`），排在 optional 最后。
- **帧检查**（`check_frames`，结果是 `{"check", "level", "text", "frames"}` 的列表）：`count` 空格子、`bleed` 分界线两侧紧挨着都有东西（`must`）；`bottom` 对齐时 `size` 某帧高度离中位数超过 15%（`warn`，倒地的动作会正常触发，只是提醒）、`baseline` 各帧脚底在格子里差多少（`info`）。`ok` 只看有没有 `must`。
- **质检**：`GalleyQCReview` 的 `standard` 选「序列帧」时 `qc_score` 换用 `templates/image/qc_sheet.md`；格数、每格画什么、是不是循环都从 `brief` 里读，节点不用另外知道切法。工作流里 `subject_tolerance=-1`（不查整张图的主体大小），「参考图」的 `shrink` 关。`galley fit` 跳过序列图和它的附带文件。
- **定稿**（`export_final`）：`galley final` 和编辑器的「保存为定稿」（`finalize_asset`）都在定稿旁边写 `<名>.frames.png` 和 `<名>.frames.json`；`--layout row`、`--split` 只有命令行有。勾了「定稿后删除候选图」时，候选的 `.aligned.png` 和 `.preview.gif` 一起删。
- **修图、重出时的切法**：预设里存的切法可能是上次选的另一项的，`preset._sheet_from_record` 按这张图自己 `.json` 里的 `sheet` 填（`regen` 时连画布一起）；记录里有 `item` 时 `apply_item` 再按清单覆盖一次。
- **模型表现**（需求方实测 6 张）：4、6、8 帧都能一次画对格子数，同一张图里各帧的人物和画风一致；炸开、走路、死亡画得出变化；**烧着的火这类循环晃动的东西画不好**，6 帧几乎一样。

**短音效**（2026-12 应《三国守御录》的需求加的，需求原文见那个项目给的"音效生成流水线"；设计在 `docs/design/2026-12-10-sound-effects.md`）。走法和出图一样：清单选一条 → 扩写 → 出音效 → 本机处理 → 保存 → 修 / 定稿。

- **出音效走中转站，整个项目只配一家**（2026-12-10 按《三国守御录》的问题报告改的）。最初做成 ElevenLabs 直连，设计文档里还写了"和仓库主人确认过"，其实仓库主人没有 ElevenLabs 的账号，也不打算开，结果流水线做完了却出不了音效。教训：**没有问过的事不要写成"确认过"**；要求使用者多开一个账号、多配一把密钥之前先问。现在默认是中转站（aihubmix）用同一个地址、同一把密钥转发 Eleven SFX v3，走 ElevenLabs 的原生接口 `POST <base_url>/sound-generation`。直连仍可配置（`type: elevenlabs_sfx`）。调研时还比较过 Stability 接口（每条 0.08 美元、最短 1 秒）和本机开源模型（这台 Mac 跑不跑得动没验证）。
- **音效模型怎么归到中转站那一家**：`ProviderConfig.sound_models`（通配符，写法照 `gemini_image_models`），而不是另配一个 `elevenlabs_sfx` 类型的 provider 再把地址指过去。理由：配置里真的只有一家，地址和密钥变量只写一遍；账本、记录、CREDITS 里的厂商名就是实际收钱的那家（`aihubmix:eleven_text_to_sound_v3`），不会让人以为是直连的。`config.is_sound_model(settings, provider, model)` 判断一个模型是不是出音效的（纯音效厂商的全部模型，或 `sound_models` 里声明的），模型下拉、`config check`、`Router.sound` 都用它；`is_sound_provider` 只剩"这一家要不要去探 `/models`"一个用处。`registry.get_sound_provider` 对声明了 `sound_models` 的 `openai_compatible` 厂商也返回 `ElevenLabsSFXProvider`，并让它多带一个 `Authorization: Bearer` 头（中转站的音效接口认 `xi-api-key` 还是 Bearer 没有文档，两个都带）。`Router.sound` 挡住把同一家的非音效模型发到音效接口（`not_sound_model`）。
- **`config check` 对音效模型只能"按声明放行"**：它不在 `/v1/models` 里；音效接口没有不花钱的探测办法（中转站对不带时长的请求按 5 秒计费，不敢拿残缺的请求去试），所以输出里照实写"没查"。没配单价的模型另出一行 `! 单价`（`warn`，不算失败）。
- **估价**：`Pricing.second_step` 是计费的取整档（中转站按秒向上取整，写 1；直连不取整），`Pricing.seconds_cost`（音效和视频按秒计价共用）被估价、账本、节点三处共用。`estimate._charges` 列出一次运行里每一笔要花钱的调用，`estimate_cost` 和 `unpriced` 都从它算；出图、出音效的模型没配单价时 `cli._check_cost` 说"估不出来"，带了 `--max-cost` 就抛 `no_pricing`（退出码 3）。只是文字、看图模型没配单价时照常放行，在估算后面注明不含哪些（否则现有的出图预设大多会被拦住）。
- **授权没有核实**（2026-12-10 查的）：aihubmix 条款（`/legal/terms` 2.1、12.2）说输出的权利以上游条款为准；ElevenLabs 的音效条款说"套餐允许商用时才能商用"、不能单独转卖或做成素材库，没提经第三方转发。所以示例配置的 `license` 写"商用授权未核实"，记录里多一个 `via`（请求发到的域名），`credits_line` 带上"经 xxx"。核实之前不要在文档或配置里写"可商用"。
- **没有实测过的**：经中转站实际出一条通不通（认不认两个头、认不认 `output_format` 和 `prompt_influence`）；中转站支不支持 `pcm_44100`（模型页没有参数列表；直连时它要 Pro 以上套餐），所以默认仍是 mp3 加 ffmpeg；中转站模型页的价格有两个数（标价 0.132、正文 0.12 美元/分钟），示例按 0.132。
- **出音效和出图是两套协议**：`SoundProvider` 是单独的协议，`registry.get_sound_provider` 单独实例化，`Router.sound` 复用 `_run`（按顺序尝试、每次记账，`kind="sound"`、`seconds`）。文字、出图节点的下拉里没有音效的模型组和模型，`model_choices(sound=True)` 只给「出音效」节点用；`catalog.provider_models` 不去探纯音效厂商的 `/models`。
- **最短 0.5 秒**：接口出不了更短的，所以 `requested_seconds` 向模型要 max(0.5, 目标 + 0.3) 秒（多 0.3 秒给找截断点留余地），估价、记账都按这个秒数。截短在本机做：`dsp._quiet_cut` 先量窗口（目标 ±0.05 秒）里 5 毫秒能量最小的值，再在不超过它 4 倍的点里取离目标最近的。最初直接取能量最小的点，结果一路衰减的声音总是截在窗口最右边，偏长 0.05 秒。
- **原始声音单独存**：每条候选旁边有 `.src.wav`。`galley fix` 和编辑器的「按处理参数重做这条」都是从它出发、用记录里的处理参数叠加这次的改动重新算，所以改几次都不会累积损失。处理参数（`dsp.ProcessParams`）和判定线（`QCLimits`）记在 `.json` 的 `process.params`、`qc_limits`，命令行就是靠它们和编辑器算得一样。
- **编辑器里的重做**：和「修这张」同一套机制。「本机处理」的 `audio`、`meta` 是按需读取的输入；`save_sound.js` 把「保存音效」最近保存的那条 wav 路径写进处理节点的 `source` 再排队，`check_lazy_status` 看到它就不向上游要，扩写和出音效都不运行，然后脚本立刻清空 `source`。`core/estimate.py` 也认这个：`source` 不为空时上游不计费。
- **响度**：BS.1770 的 K 加权（两段双二阶滤波，系数按采样率用 RBJ 公式现算，参数和 pyloudnorm 一样）后对整条求均方，不分块、不门限，叫"短片段近似 LUFS"。0.15 秒不够标准的 400 毫秒分块，所以不能和别处测的 LUFS 比。滤波是逐样本的 Python 循环，几秒的声音要零点几秒，够用。
- **扩写**：复用「提示词扩写」节点，`asset_type` 选 `sound_effect` 时 `expand_prompt` 改用 `templates/sound/expand_sfx.md`，输出英文提示词；接口没有反向提示词，模板要求把"不要什么"写成正面说法并进 prompt，negative 为空，也不把风格卡的 `positive` 原样拼上去（那是中文的）。
- **清单**：`BriefItem.duration`，`asset_type` 是 `sound_effect` 的项必须写，0.1–4 秒（`_check_sound`）。选 item 时 `prompt_expand.js` 的 `applyDuration` 和命令行的 `preset._set_duration` 把它填进 `gen.duration`；`regen` 按记录里的 `duration` 填。
- **命令行的分工**：`run`、`regen` 把预设交给 ComfyUI；`fix`、`qc`、`final`、`compare` 看到 `.wav` 就直接调 `sound/candidates.py`，不连 ComfyUI。结果在 `--json` 里是 `sounds`（不是 `images`）。
- **定稿**：`records.finalize` 和编辑器的 `finalize_asset` 都认 `.wav`；`candidates.add_credits` 往定稿的 `.json` 写 `credits`（一行 `| 文件 | 来源 | 授权 |`），编辑器把它复制到剪贴板。`.src.wav` 和 `.preview.png` 不跟着拷；勾了"定稿后删除候选"时一起删。

**动画**（2026-12-12 起，设计和验证记录在 `docs/design/2026-12-12-restructure-and-animation.md`）。定稿图 → 图生视频 → 本机抠图、对位、后期、剪辑 → 动画包。算法改编自 agent-sprite-forge 0.7.0（MIT），来源对照见下文。

- **节点之间传任务句柄，不传图**：`GALLEY_ANIM` 是 `anim/job.py` 的 `AnimJob`（动作目录 + 走到哪一步 + 上一步结果的指纹 `token`）。ComfyUI 的 `IMAGE` 装不下预乘透明度、锚点、缩放，一段视频上百帧放显存也没意义。动作目录是确定的：`<根>/<角色>/<动作 id>/`，原画在旁边的 `<角色>/_master/`；同一个动作总是同一个目录，换了原画（内容不同）时旧的挪进 `_old/<时间>/`。记录在动作目录的 `anim.json`（`AnimRecord`：原画、动作、提示词、每段视频 `takes`、接受的是哪段 `accepted`、每一步的结果 `steps`、累计费用）。
- **每一步都缓存**：`job.cached(job, 步骤名, 参数)` 把 `token + 步骤名 + 参数` 算成指纹，和 `steps` 里记的一样且输出目录还在就直接用上次的结果；`job.finish` 记下新结果并返回新的 `token`，下游因此跟着失效。效果：视频只生成一次，只改剪辑参数时重跑约 3 秒（实测，ComfyUI 里和命令行里都是）。
- **步骤顺序**（`anim/pipeline.py`，每步一个子目录）：`prepare`（`prepare.prepare_input`：画布留白、铺底色、拼提示词、写对位用的 `registration_job.json`）→ 生成或载入视频（`takes/`）→ `gates`（`gates.judge_take` 每段打分）→ `matte`（`clip.process`，底色用 prepare 定的）→ `register`（`register.register_frames`，走、跑锁脚底）→ `finish`（`finish.run.finish_clip`，hibit 不做颜色锁定）→ `cut`（循环用 `loop.select`，单次用 `retime.retime_oneshot`；给了 `hit` 时先自动跑一遍拿 `suggestedContact.sourceIndex`，再用 `hit=<帧>@<比例>+<毫秒>` 重跑）→ `review`（接触表、`loop.loop_preview_gif`、可选 `motion.qc_anim`）→ `package`（`export.package` + `export.verify`，可选 `export_godot`）。**后期在剪辑之前**：打包按哈希核对 `selection.json` 里的帧，所以选帧必须在后期之后的帧上做（上游的顺序也是这样）。
- **头顶留空**（2026-12-13 按《三国守御录》的反馈加的：管亥的攻击拍了 3 段，刀尖全都从上边出画，对位一律拒）。上游的摆放让人物占画面高 73%（`SUBJECT_HEIGHT_FRACTION`），Q 版头大，刀一举过肩就出去了，改描述救不回来。现在 `ActionTemplate.headroom`（attack、cast、victory 是 `RAISED_HEADROOM` 0.4，其余 0）或清单里的 `headroom` 由 `pipeline.prepare` 传给 `prepare_input`：`fit_scale` 让头顶上方再留出主体高的这么多，`default_root` 把脚底放到 `LOW_ROOT_Y_FRACTION`（少缩一点），动作的工作区域（padding 上边）至少包住这段空，`registration_job.json` 记 `headroom`。`prepare_input` 自己的默认仍是 0，和上游的测试一致。后果：同一个角色的动作摆上视频画布时缩放不同（上游要求一个角色一个缩放），对位后都回到原画像素，成品一样大；所以 `cast_check` 在各动作 headroom 不同时不按缩放核对（`scale_tolerance=1.0`），只核对原画、对位点和脚底线。
- **每段视频按它自己的摆放对位**：收下一段视频时（`generate`、`load_clip`）把当时的 `prepare/` 复制到 `takes/take_NN.prepare/`（`_keep_placement`），初检和对位用 `take_job_file` 取这段自己的 `registration_job.json`。早先（加头顶留空之前）收下的视频没有副本，拍它们时一律不留空：当前摆放也不留空就用当前的，留了空就由 `_legacy_placement` 按 headroom 0 补一份副本（底色、像素画沿用当前的）。第一版漏了这一步，旧片子套上新摆放，需求方实测差 78 像素、大小差 15%，被拒。对位这一步的缓存参数里带着这份文件的哈希。
- **按动作选视频模型**（2026-12-13 第三份请求：wan2.7 不照描述做方向和握法，想换 kling、seedance 比一比，而全局配置他们不改）：`AnimAction.model`、`RunOptions.model`（`--model`），`runner.video_model` 定优先级（`--model` > 清单 > `video_profile`）。名字由 `config.video_profile` 解析：模型组名、`provider:model` 原样，只写模型名时找 `video_models` 里声明它的那一家（恰好一家）。`Router.video` 和估价（`estimate._video`，找不到时照旧估 0）都过它。节点「图生视频」的模型选 `video` 时用清单里的。`take_key` 里有模型组，换模型就是新的一段。中转站对每个模型按自己的 JSON Schema 严格校验（`additionalProperties: false`），所以参数特殊的模型在示例配置里各排一个模型组（`video_kling` 等），参数是按模型说明写的，没实测。
- **提示词长度上限**（2026-12-13 第四份反馈：kling-video-o1 两次被中转站拒收，"prompt: size must be between 0 and 2500"，提示词 2941、2703 个字符，清单里的描述缩到一句也不够）。超出的主要是扩写写的人物长描述（关羽那段 861 个字符）和模板里的固定要求。`providers/video/unified.py` 的 `PROMPT_LIMITS`（`kling-*` 2500）或模型组 params 的 `max_prompt`（0 = 不限）定上限；`pipeline.generate` 每次都用 `prepare.shorten_prompt` 备一份压缩版（人物描述换成 `subject_head` 的短名——模型手里有首帧图，长相不靠文字；去掉和 Avoid 重复的 Body only 一行；不调模型）放进 `VideoRequest.short_prompt`，`fit_prompt` 在原版超了时改发它，还超就报 `prompt_too_long`（这时还没发请求）。关羽那段 2879 → 2076。`Take.prompt_shortened` 记下发的是哪版；`take_key` 仍按原版算。没有用 kling 真实拍过。
- **关掉声音**：`UnifiedVideoProvider.body` 一律带 `generate_audio: false`（seedance、happywan 默认出声音、多花钱）；minimax-h3-max 不认这个字段，模型组的 params 里写 `generate_audio: null` 去掉。
- **关键帧**（同一份请求）：`AnimAction.keyframe`（读清单时按清单所在的文件夹换成绝对路径；循环动作不许写）。`pipeline.prepare` 把它交给 `prepare_input(keyframe=…)`：`place_keyframe` 用原画的缩放和偏移摆上画布（画布要和原画一样大，比例一样时先缩放；不透明的按原画的办法抠一次），写 `prepare/keyframe.png`，`registration_job.json` 记 `keyframe`；时间轴换成 `actions.with_keyframe`（动到最后一帧的姿势后停住）；工作区域并上关键帧里人物的外框。`generate` 拿它当尾帧（停在新姿势的动作也发），`take_key` 多带关键帧的哈希（没有关键帧时指纹不变，旧片子照常认）。**单次动作的回收靠倒放**：`video.bounce` 把原片接上自己的倒放（`Take.bounced`，原片在 `take_NN.raw.mp4`），初检、抠图、对位都对着这段"原片 + 倒放"做、结尾回到原画姿势，不用改；`cut` 看到 `bounced` 就把打击点钉在正中（`count // 2`，没写 `hit` 时放在 `KEYFRAME_HIT` 0.4）。没做：另拍一段"关键帧 → 站姿"当回收；`--clip` 载入的片子不倒放。没有真实拍过。
- **分段拍**（2026-12-13 第六份请求：关羽出手要转刀、跨步，只给首尾两帧时 seedance 转不到位、kling 来回抡好几次，想把"蓄力到顶"也画出来）。清单的 `keyframes`（`briefs.KeyPose`：`image`、`brief`、`share`、`hit`；和 `keyframe` 二选一，`hit` 只许标在最后一张，`share` 不许超过 1）。
  - **所有段共用原画的一套摆放**：`prepare_input(keyframes=…)` 按原画的缩放和偏移摆每一张（`keyframe_01.png`……），每段一份提示词（`segment_01.txt`……，`actions.segment_template`：动作说明换成"整个动作的第几段，只做这一步"，时间轴动到 `SEGMENT_ARRIVE_S` 再停一小会儿，每段 `SEGMENT_DURATION_S` 4 秒），`registration_job.json` 的 `segments` 记每段的首帧、尾帧、提示词。所以接起来以后只抠一次图、按原画对一次位，接缝处的位置和大小天然一致，不用每段各对各的。
  - **扩写**：`pipeline.expand` 看到 `keyframes` 走 `_expand_segments`：整个动作扩写一次（取主体、朝向），每段再按 `segment_text` 扩写一次动作，记进 `prompt.segments`（各自的 `key`、`fixes`、`feedback`、`extra`）。整个动作的修正语句和意见加给每一段；`segment_fixes`、`segment_feedback` 只加给某一段，没给的段沿用上次记下的。
  - **生成**：`generate` 看到 `segments` 走 `_generate_segments`。每段的片子是 `J.Part`，存在 `parts/seg<段>_<次>.mp4`，钱记在 Part 上；每段按自己的指纹（带段号）补齐到 n 段，`reroll` 里的段不管有没有都再拍 n 段（`retake --segment`）。然后选组合交给 `_join_take`：这次新拍的段用新的（几段都新拍时按序号配对），没新拍的段用当前接受（或分最高）那段视频里用的，指纹不对了才用最新的。`video.join` 一次 ffmpeg 接好（后一段去掉第一帧，各段换成第一段的大小和帧率），单次动作再接整段的倒放，收成一个 `source="joined"` 的 Take（`parts`、`marks`：每张关键帧落在整段的第几成），之后初检、抠图、对位、剪辑和普通的一段视频一样。各段已经花钱收下了、接失败时报 `anim_join_failed`，下次运行再接。
  - **剪辑**：打击点仍按倒放钉在正中；写了 `share` 时 `share_keys` 把中间几张关键帧钉在"打击点位置 × 前几段 share 之和"（retime 的 `key1=SRC@F`），钉住的帧不跳。
  - **看图质检**：`segment_qc_brief` 告诉模型每段在接触表的第几格、只该做什么、接缝在哪两格之间、后半是倒放；`issue_segments` 按问题里写的"第 N 帧 / 格"标上是第几段（`segment_of`，倒放的一半按镜像算），命令行输出里提示 `retake --segment`。
  - **秒数**：`RunOptions.segment_seconds`（`run --segment-seconds`）。中转站各模型最短时长不一样，配置的模型组 params 写 `min_seconds`，`UnifiedVideoProvider.body` 按它抬（提示词里的时间轴仍按要的秒数写）。估价按段算（`cli/commands/anim.py` 的 `_estimate`、`_segment_plan`）；编辑器「图生视频」节点的估价没改，还是按一段算。
  - 没做：最后一张"收刀"关键帧不倒放、自己拍回收；没有真实拍过。
- **单次动作的取帧**（2026-12-13 第五份反馈：关羽第 5 段 Seedance 加关键帧，0.67 秒的剪法起手一步从站姿跳到刀过头顶，劈下去那几帧是模型画的拖影，倒放又让它出现两次）。都在 `anim/pick.py`，由 `retime.auto_oneshot` / `_retime_auto` 的 `skip`、`fill_jumps` 接进去，`pipeline.cut` 决定跳哪些：
  - **拖影帧整帧跳过，不修**：`smear_frames` 量两样——和最大那块断开的第二块占它超过 `SMEAR_PIECE`（甩出去的刀片），或面积比前后各 `SMEAR_WINDOW` 帧的中位数大出 `SMEAR_GROWTH`（大刀光）。阈值是拿那段片子量的：第 61 帧断开的一块 0.29，第 62、63 帧面积 1.17、1.47 倍，其余帧和管亥的四个动作都在 1.05 以下、没有断开的块。半透明像素的比例也量过，拖影帧只多两成，分不开，没用。`auto_oneshot` 把 `skip` 里的帧从 `kept` 里拿掉，首尾两帧和 keys（打击点）不跳。
  - 跳哪些 = 本地量的 ∪ 看图质检报过 `no-extras` 的（`Take.smears`）∪ `--skip`；倒放的片子再并上镜像（`pick.mirrored`，`count - 1 - i`）。质检说的"第 N 帧"是接触表的第 N 格，`pipeline.review` 用 `qc_smears` 按这次的 `sourceIndices` 换成源帧号，**累计**进 `Take.smears`、不清：要是每次按最新的质检算，跳过以后质检不再报，下一次又会选回来。质检在剪辑之后，所以它报的帧要到下一次剪辑才生效。
  - **补帧**：`fill_jumps` 在相邻两帧轮廓变化（`alpha > 100` 的异或 / 较大那帧的面积）超过 `JUMP_CHANGE` 时，从中间挑让前后两步里较大那步最小的一帧，降到 `JUMP_GAIN` 以下才补；时间从前一帧对半分，前一帧是打击点那帧（含定住）或太短时从后一帧的开头分，总时长不变、tick 网格不变。0.78 这条线：关羽 45→53 是 0.83（跳）、45→50 是 0.67、管亥举刀直接接砍到位是 0.73（看着干脆，不能补）。不是按"运动量均匀取帧"重写 `auto_oneshot` 的插值，那会改上游的行为和测试。"起手、收手各至少两帧过渡"没有单独做：打击点在 0.4 时起手本来有两格，跳得大的那步会被补。
  - **手动**：`--frames`（`RunOptions.frames`）走 `retime` 的 `spans`，每帧一样长，倒放的片子里正中那帧在里面时记成打击点；`--skip`（`RunOptions.skip`）二选一。两样都记下 `frames_take`，接受了别的一段就不用（帧号只对那一段有意义）。`--keep-smears` 关掉自动跳（`skip_smears`，连质检报的一起不跳）。
  - 剪辑的缓存参数里带 `pick`（版本号、手动的帧、质检报的帧），所以更新后第一次 recut 会按新办法重剪一次。
  - 有关键帧时 `actions.with_keyframe` 的那句时间轴要求"每帧清晰、没有动态模糊、拖影和刀光"，没有真实拍过；它让提示词变了，下次 `retake` 是新的一段，`recut` 照旧用已有的视频。
- **底色残留检查对照原画的颜色**（2026-12-14 小乔的出手被拦：品红底，外圈溢色 2.9%，限 1%，美术看不出品红边，而 `--allow-key-residue` 命令行上没有）。`export.package` 对每帧外圈量偏底色的像素（`matte.matte_qa`，偏向度 > 20 且两个通道平衡）。现在 `pipeline.export` 把动作目录的 `master.png` 作为 `PackageOptions.design` 传进去，`matte.design_palette` 取原画透明度 ≥ 128 的颜色，外圈里离某个原画颜色不超过 `DESIGN_TOLERANCE`（RGB 12）的不算溢色，个数记在 `keyResidue.outerRingDesignPx`，原画记在 `keyResidue.design`。实测：貂蝉被标的外圈像素全在原画颜色 12 以内；小乔的只有一部分（2.9% → 1.9%），其余是衣边暗红被染得 G 降约 8、B 升约 12，是真的轻微溢色，所以仍要人看过后 `final --allow-key-residue`（节点「导出」的 `allow_key_residue`）放行，放行记进包的 QA（warn）和 provenance。量法变了，`pipeline.RESIDUE_VERSION` 进了打包的缓存参数，已有的包下次 `final` 会重打。批量的 `finalize` 没有放行的开关。`key: auto` 选底色用的是偏向度 ≥ 40（`OVERLAP_DOMINANCE`），小乔的粉色够不到，所以仍选品红；没有改成"粉色角色换绿底"。
- **参考视频（`motion_ref`）没做**：中转站的 `input_references` 里视频只认公开的 http 地址（happywan 的说明写明不认 data: URL，别的没写），本机文件要先传到哪里没有定，seedance 还不许它和首尾帧一起用。
- **不花钱的命令不去要新视频**：`run_chain` 在 `router is None` 且已经有视频时走 `pipeline.use_takes`，不调 `generate`。模板或摆放改过、提示词变了时，`recut`、`accept`、`final` 以前会因为"这个提示词还缺一段"报 `anim_would_pay`。
- **碰边容忍**：对位的 `video-edge-touch` 默认一碰就报错。`ApplyOptions.max_edge_share`：碰边的帧里贴着边（最外 `EDGE_BAND` 6 像素）的主体像素占这一帧主体的比例都不超过它时只记警告，`canvas-overflow` 也一起放宽（`_edge_share`，检查结果里有 `edgeShare`）。命令行是 `--allow-edge-touch 1%`（存进 `cli.json` 的 `edge_touch`），节点是「对位」的 `edge_touch`。需求方量过的那段是 15 帧、0.54%。
- **画布不够时自动扩**（2026-12-13 第二轮反馈：头顶留空后刀不出画了，劈出去时却超出右边留边 12 像素，`canvas-overflow` 拒，而报错让改的 `action_padding` 使用者改不了）。没过的只有 `canvas-overflow` 时，`RegistrationQAError.grown_padding` 给出每边按需扩大后的留边（和报错里算的一样），`pipeline.register` 换上它再对位，最多 `GROW_TRIES` 次，结果里记 `grown_padding`，命令行输出里会说。只多留透明边、不缩人，符合上游"never shrink the body"。手动指定是 `recut --padding L,T,R,B`（`cli.json` 的 `padding`）和「对位」节点的 `padding`。各动作的画布因此可能不同；批量合成一份 Godot 资源时 `export_godot` 要求各动作的 `encodedAnchor` 一样，这点没有因此验证过。
- **重拍意见优先**：只把描述发给扩写模型时，它会把意见当点缀、把动作改回清单里的写法（重拍攻击时"往身后拉开、腰间横扫"被改回"举到肩上、斜劈右下"）。现在 `expand_motion` 有意见时把描述和意见一起放进用户消息并写明以意见为准，模板 `expand_motion.md` 也要求矛盾时按意见改写整个动作。`retake --brief` 写进 `cli.json` 的 `brief`，只换这个动作目录的描述；看图质检也用实际扩写的那条描述（`prompt.brief`）。
- **算法函数拒绝已存在的输出目录**（先写在旁边、核对通过再发布），所以 pipeline 每步先 `_clear` 删掉旧的再调；`job.fresh_dir` 会建目录，不能用在这些调用之前。
- **初检的项换算成修正语句**：`judge_take` 的 `failed` 是检查项（如 `edge-key-purity`），`gates` 是按 `gates.CHECK_GATES` 换算后的分类（`edge`、`background`……）。挑修正语句（`motion.clauses_for_gates`，规则在 `templates/anim/fix_clauses.yaml` 的 `gatefix`）一律用 `gates`，用 `failed` 会什么都对不上（2026-12-13 实测时踩过）。
- **视频接口**：`providers/video/unified.py` 是中转站的统一视频接口（提交 → 轮询 → 下载，首帧尾帧用 data: URL），`registry.get_video_provider` 对声明了 `video_models` 的 `openai_compatible` 厂商返回它，`Router.video` 复用 `_run`（`kind="video"`，账本优先记接口报的 `usage.cost`）。写法照搬音效的 `sound_models`：中转站的模型列表查不到视频模型，声明了就放行，`config check` 照实写"没查"。尾帧：回到原画姿势的动作把输入图同时当尾帧发，倒地、胜利不发；配置 `params.last_frame: false` 表示模型不支持。`generate` 按 `take_key`（提示词、输入图、模型组、时长、分辨率、尾帧）补齐到 n 段，同样的请求不重复花钱。
- **动作扩写**：`prompting/motion.py` 的 `expand_motion`（模板 `templates/anim/expand_motion.md`，动作类型的约束取自 `actions.ACTIONS[...].motion`），按 `motion_key` 缓存在 `anim.json` 的 `prompt`；加修正语句不用再问模型（拼在动作后面）。看图质检 `qc_anim`（模板 `qc_anim.md`）对着原画看接触表，每条问题带修正语句 id。
- **审阅面板**（`web/anim/anim_review.js`）：节点返回 `ui.galley_anim`（`nodes/anim/review.py` 的 `panel`），状态存在 `node.properties.galley_anim`。「接受这段」顺着连线找到「视频初检」把 `take` 填成第几段再排队；「带意见重拍」把勾选的修正语句并进「动作扩写」的 `fixes`、意见追加到 `feedback`，把 `take` 清零再排队；「只重剪」直接排队。和「质检结果」一样不走连线。
- **命令行**（`cli/commands/anim.py`）不经过 ComfyUI，直接调 `anim/runner.py` 的 `run_chain`（批量也用它）。`run` 在跑之前就把选项存进动作目录的 `cli.json`（`RunOptions`；动作目录由 `runner.action_job` 定，后面哪一步失败了，已经花钱的视频也能接着 `retake`、`recut`），`recut`、`retake`、`accept`、`final` 读它、按同样的顺序再走一遍，靠缓存跳过没变的步骤。不许花钱的命令传 `router=None`，`runner.need` 给一个一调用就报 `anim_would_pay` 的替身，而不是悄悄花钱。算法里的 `ValueError` 由 `runner.step_errors` 转成 `anim_step_failed`（退出码 3）。估价沿用 `common.check_cost`：拼一个只有花钱节点的小工作流交给 `estimate_cost`。
- **批量**（`batch/anim_graph.py`）：清单写 `kind: anim`，`cli/commands/batch.py` 的 `_batch_graph` 按清单或批次目录里的 `kind` 分派，状态复用出图批量的 `BatchStatus`（候选 = 每段视频，挑选 = 接受第几段）。`process` 一次处理一个动作；初检没过且换算出了新的修正语句、轮数没超 `max_retakes` 时带上再拍一轮，否则 `needs_review`；看图质检的 must 问题只有 `retake_on_qc: true` 时才触发重拍。全部做完后 `sheet` 把各动作的接触表摞成一张，`select` 停下等人，`finalize` 对每个动作 `accept` → 不花钱地再走一遍 → `export`，然后 `cast_check` 和合成一份 Godot 资源。`rerun` 把这个动作的 n 加一轮的段数（同一个提示词多拍几段）。
- **角色档案**（`pipeline.cast_check`、节点 `GalleyAnimProfile`）：用几个动作的 `registration.json` 写 `register.write_profile`、再 `validate_profile`（缩放、静止时的脚底线），并把各动作后期后的第一帧按原大小、脚底对齐并排成一张；结果在 `<角色>/_cast/`。
- **ffmpeg**：动画要 VP9（带透明度）和 libx264，`anim/video.py` 的 `encoder_problems()` 给 `config check` 用；配置里的 `ffmpeg` 路径由 `video.set_ffmpeg_path` 带进去（「载入原画」节点和 `run_chain` 都会设）。
- **验证记录**：
  - 2026-12-12 第 0 阶段：wan2.7-i2v 5 秒 720p 一段 0.705 美元；上游原版在 Mac 上处理管亥的攻击和走路都成功。
  - 2026-12-13：`clip_to_anim` 在 ComfyUI 里跑通（93 秒，含 Godot 导出），只改剪辑参数 3 秒；`galley anim run` 真实生成一段（0.846 美元）。第一段初检没过 `edge-key-purity`，看图质检挑出 3 条问题；`retake --fix face-visible --fix visible-motion` 的第二段初检 1.0 分、脸露出来了，但质检指出"劈了两刀、方向反了"，属实。
  - 看图质检的判断这两段里大多属实，也有一条不对（说刀变细了），所以批量默认不按质检自动重拍。
- **没做 / 没验证的**：
  - Godot 的 `.tres`：需求方 2026-12-13 用脚本在 Godot 4 里加载过走路和倒地两份，帧数、帧率、循环、每帧大小都对；没在编辑器里播放过。单个动作导出的文件名是 `<角色>-<动作>`（以前是 `<角色>`，同一个角色的两个动作放进一个目录就撞名）。
  - 待机的起伏：wan2.7-i2v 做呼吸很保守，两段待机肩膀只动了身高的 3%、头 0.4%。`idle` 模板改成了"幅度约身高的 5%"的夸张写法，改后没有实测；文档里建议待机先在引擎里做。
  - 头顶留空、碰边容忍、意见优先这几处是按反馈改的，改后没有真实拍过。
  - 像素、hibit、pixel looks 后期没有真实项目验收。
  - 只实测过 wan2.7-i2v。
  - turn、extra、motion、colour、timing、loop 这几类初检没有数值检查，只能靠看图质检和人。
  - 算法里的错误文字还是上游的英文，有的提到上游的命令行参数名。
  - 上游的行内注释是英文，没翻。

**动画：上游来源对照**（agent-sprite-forge 0.7.0，commit `7c9266a`；上游路径省略 `skills/`）

| Galley | 上游 | 改了什么 |
|---|---|---|
| `anim/actions.py`、`anim/prepare.py` | `video2dsprite/scripts/prepare_i2v_input.py` | 动作模板单独成文件；去掉命令行 |
| `anim/clip.py` | `video2dsprite/scripts/video2dsprite.py`（clean、process 等） | 去掉命令行，`process` 一步完成解帧、抠图、抽帧 |
| `anim/matte.py` | `shared/forge_matte.py` | 只改命名和类型 |
| `anim/register.py`、`anim/gates.py` | `video2dsprite/scripts/register_clip.py` | qc 子命令拆成 `gates.py`，多给总分和换算后的分类 |
| `anim/loop.py` | `video2dsprite/scripts/gait_loop.py` | 去掉命令行；阈值不动 |
| `anim/retime.py` | `video2dsprite/scripts/retime.py` | 去掉命令行，`retime_oneshot` 对应 `--auto-oneshot`；`auto_oneshot` 多了 `skip`、`fill_jumps`（见上文"单次动作的取帧"） |
| `anim/finish/`（common hd pixel hibit run palette_build lineup） | `video2dsprite/scripts/finish_frames.py` | 按后期模式和子命令拆开 |
| `anim/finish/pixel_looks.py` | `video2dsprite/scripts/pixel_motion.py` | 子进程调用改成直接调 `prepare`、`export` |
| `anim/colour_lock.py` | `video2dsprite/scripts/colour_lock.py` | 去掉命令行 |
| `anim/review.py`、`review_page.html` | `video2dsprite/scripts/animation_review.py` | 去掉命令行 |
| `anim/export.py`、`anim/validate.py`、`anim/schema.py` | `video2dsprite/scripts/engine_export.py`、`validate_animation.py`、`shared/forge_schema.py` | 去掉命令行，`PackageOptions.create` 收参数 |
| `anim/export_godot.py` | `generate2dsprite/scripts/export_engine.py` 的 Godot 部分 | 改成读 Galley 自己打的包（animation.json 3.0） |
| `anim/video.py` | `shared/forge_av.py` | ffmpeg 路径可配置；`encoder_problems` 给 config check |
| `image/pixel/`（palette grid hibit） | `shared/forge_palette.py`、`forge_pixelgrid.py`、`forge_hibit.py` | 放在 image 下，以后像素原画也用 |
| `image/raster.py`、`core/files.py` | `shared/forge_core.py` | 按"像素"和"文件"拆两半 |
| `prompting/templates/anim/` | `video2dsprite/references/motion-prompts.md`、`prompt-rules.md` | 改写成扩写、质检模板和 `fix_clauses.yaml` |
| `anim/job.py`、`pipeline.py`、`runner.py`、`batch/anim_graph.py` | `video2dsprite/scripts/sprite_set.py`（只参考） | 重写：调度、状态、重拍改由任务目录和 LangGraph 做 |

跟上游同步时：看上游的 CHANGELOG，按这张表找到对应文件挑着改；改算法时跑 `tests/anim/`、`tests/image/pixel/` 里从上游搬来的测试。

页面脚本里的纯函数（如 `buildState`、`selectedLines`、`mergeFeedback`、`menuLabel`）都 `export` 出来了，改动后可以在浏览器里用假的 `app` / `api` 模块加载脚本做验证。

**想改 X，该动哪里**

| 想做的事 | 改哪里 |
|---|---|
| 换模型、换厂商、调画质档 | 配置文件，不用改代码 |
| 调整 AI 扩写提示词的方式 | `src/galley/prompting/templates/image/expand.md` |
| 增减资产类型 | `prompting/` 的 `ASSET_TYPES` |
| 给节点加参数 | `src/galley/nodes/<领域>/<节点>.py` 里的 `INPUT_TYPES` 和 `run`；重启 ComfyUI，再 `galley comfy export-editor` |
| 新增节点 | 在 `src/galley/nodes/` 新建一个文件写节点类（公共输入定义和辅助函数在 `src/galley/nodes/common.py`），再到 `src/galley/nodes/registry.py` 里登记 |
| 改风格卡的字段 | `prompting/style.py` 的 `StyleCard` |
| 改描述清单的字段 | `prompting/briefs.py` 的 `BriefList` / `BriefItem`；接口在 `nodes/routes.py` 的 `briefs_items` |
| 调整序列帧的画布、切法、检查的阈值 | `image/sprite_sheet.py` 的 `LAYOUTS`、`SOLID_ALPHA`、`SIZE_JUMP`；拼提示词的固定那段话在 `sheet_brief` |
| 调整音效的处理默认值、质检判定线 | `sound/dsp.py` 的 `ProcessParams`、`QCLimits`（节点上的默认值在 `sound_process.py` 里，两处一起改） |
| 调整音效扩写的写法 | `src/galley/prompting/templates/sound/expand_sfx.md` |
| 调整动作扩写、动画质检的写法 | `src/galley/prompting/templates/anim/expand_motion.md`、`qc_anim.md` |
| 加修正语句、改初检项对应哪些修正语句 | `src/galley/prompting/templates/anim/fix_clauses.yaml`（`clauses`、`gatefix`）；初检项到分类的换算在 `anim/gates.py` 的 `CHECK_GATES` |
| 加动作类型、改某类动作的默认时长、画布留白和头顶留空 | `anim/actions.py` 的 `ACTIONS`（`padding`、`headroom`），清单这边的 `anim/briefs.py` 的 `ACTION_KINDS`、`DEFAULT_SECONDS` |
| 换图生视频的模型 | 配置：写进那一家的 `video_models`、`profiles.video` 和 `pricing`；各模型的时长、分辨率、提示词上限（`max_prompt`）写在 `params`，内置的上限在 `providers/video/unified.py` 的 `PROMPT_LIMITS`。只给某个动作换：清单的 `model` 或 `--model` |
| 调整导出时底色残留检查的宽严 | `anim/export.py` 的 `RESIDUE_LIMITS`；原画颜色的容差在 `anim/matte.py` 的 `DESIGN_TOLERANCE`（改了把 `pipeline.RESIDUE_VERSION` 加一） |
| 调整拖影帧、补帧的判断 | `anim/pick.py` 的 `SMEAR_GROWTH`、`SMEAR_PIECE`、`JUMP_CHANGE`、`JUMP_GAIN`；质检里哪些修正语句算拖影在 `pipeline.SMEAR_CLAUSES` |
| 改关键帧的时间轴（什么时候到位、停多久） | `anim/actions.py` 的 `with_keyframe`、`KEYFRAME_MOVE_S`；倒放在 `anim/video.py` 的 `bounce` |
| 改分段拍每段的时间轴、默认秒数、怎么接 | `anim/actions.py` 的 `segment_template`、`SEGMENT_ARRIVE_S`；`anim/prepare.py` 的 `SEGMENT_DURATION_S`（`pipeline.SEGMENT_SECONDS` 一起改）；接片子在 `anim/video.py` 的 `join`，选哪几段接在 `pipeline._generate_segments` |
| 视频接口不是中转站统一接口那种 | 在 `providers/video/` 新写一个，`registry.get_video_provider` 加分支 |
| 让中转站的另一个音效模型可用 | 配置：加进那一家的 `sound_models`，再写进 `profiles.sound` 和 `pricing` |
| 换出音效的厂商（接口不是 ElevenLabs 那种） | 新写一个 `SoundProvider`，在 `registry.get_sound_provider` 加分支，类型名加进 `config.SOUND_PROVIDER_TYPES` |
| 调整质检的标准和问题的写法 | `src/galley/prompting/templates/image/qc.md`（序列帧是 `qc_sheet.md`）；共性问题的归并在 `templates/image/common_issues.md` |
| 改合成版式 | `examples/image/layouts/` 下的 YAML，不用改代码 |

改了 `src/galley/nodes/` 或核心库的 Python 代码后要重启 ComfyUI；只改配置时刷新页面即可。

边读边验证：`galley run <工作流> --set ... --dry-run` 看补丁后的工作流；`curl -s http://127.0.0.1:8188/api/object_info/GalleyCloudGenerate` 看节点向 ComfyUI 声明了哪些输入；`tests/` 下每个模块都有同名测试，测试名基本就是行为说明。

## 扩展

**新增厂商**

1. 在 `src/galley/providers/` 新建一个类，实现 `providers/base.py` 里的 `Provider` 协议，参考 `openai_compat.py`。要求：返回 URL 时自动下载、数量不足时 `partial=True`、返回的不是图片时报上游错误并带报文片段。
2. 在 `providers/registry.py` 的 `get_provider` 里为新的 `type` 增加一个分支。
3. 在配置里增加 `providers.<名>`，把 `<名>:<模型>` 放进 `profiles` 和 `pricing`。
4. 在 `tests/providers/` 补测试。业务代码里不要出现厂商名或模型名。

**新增工作流**

1. 在 ComfyUI 编辑器里搭好，用"导出（API）"保存为 API 格式 JSON，放进 `workflows/`。
2. 把节点 id 改成可读名（如 `expand`、`gen`、`save`），给每个节点设 `_meta.title`。要用于批量时，节点名按上文的约定取。
3. 仓库内的资源路径写成 `@repo/...`，不要写绝对路径。
4. 所有 `tag` 输入留空字符串：`galley run` 和批量会自动填入，账本按 tag 前缀统计预算。
5. `galley run <工作流> --dry-run --set ...` 验证，再 `galley comfy export-editor` 生成编辑器格式。

## 命令行细节

命令在仓库根目录执行，前缀 `uv run`。所有命令都支持 `--json`：stdout 恰好一个 JSON 对象，进度和错误走 stderr。

| 目的 | 命令 |
|---|---|
| 检查配置和环境 | `galley config check` |
| 把节点和工作流装进 ComfyUI | `galley comfy install [--comfy-root P]` |
| 重新生成编辑器格式工作流 | `galley comfy export-editor` |
| 给项目生成一份预设 | `galley comfy export-editor --only sound_effect --out <项目>/sfx.json --set style.path=… --set expand.briefs_path=… --set save.subfolder=…`（`--set`、`--out` 只能和 `--only` 一起用） |
| 续等已提交的任务 | `galley comfy wait <prompt_id> [--timeout S] [--out D]` |
| 文案 → 资源 | `galley run workflows/image/text_to_asset.json --set expand.brief=<描述> --set gen.n=1` |
| 参考图 + 文案 → 资源 | `galley run workflows/image/ref_to_asset.json --set ref.paths=<图片路径> --set expand.brief=<描述>`（多张用分号隔开） |
| 风格样张 | `galley run workflows/image/style_samples.json --set expand.brief=<描述>` |
| 无缝贴图 | `galley run workflows/image/seamless_texture.json --set expand.brief=<描述>`（出图时 `transparent=false`，再过 `GalleyMakeSeamless`） |
| 模板合成 | `galley run workflows/image/compose_template.json --set 'art.image=@upload{<图>}' --set 'compose.vars_json={"name":"萬"}'`（先按 `examples/image/fonts/README.md` 下载示例字体） |
| 序列帧 | `galley run workflows/image/sprite_sheet.json --item hit_arrow`（清单默认是示例那份，换清单加 `--set expand.briefs_path=<清单>`）（单位的动作加 `--set ref.paths=<定稿图>`） |
| 出一条音效 | `galley run --preset <sfx 预设.json> --item hit_1`（预设由 `workflows/sound/sound_effect.json` 在编辑器里另存） |
| 音效：本机修 / 重新质检 / 定稿 / 对照图 | `galley fix <候选.wav> --length 0.12 --gain -3`、`galley qc <候选.wav>`、`galley final <候选.wav>`、`galley compare <wav…>`（都不花钱，不连 ComfyUI） |
| 定稿图做成一个动作 | `galley anim run <动作清单.yaml> --item attack [--clip <视频>] [--dry-run] [--max-cost 1]`；之后 `galley anim recut/retake/accept/final <动作目录>` |
| 重新切帧 | `galley slice <序列图> [--cols N --rows N --anchor center\|bottom --fps N --loop/--once --bg 颜色]`（本机处理，不花钱；不写的沿用 `.json` 里的） |
| 只看补丁后的工作流 | `galley run <工作流> --set ... --dry-run`（不联网、不花钱） |
| 按项目预设出一张 | `galley run --preset <预设.json> --item <id> [--max-cost 美元]` |
| 修这张 / 采纳并重新生成 | `galley fix <候选图> --issue N --note 文字`、`galley regen <候选图> --issue N [--reset]` |
| 质检这张 / 定稿 | `galley qc <图>`、`galley final <候选图> [--name 名字] [--force]`（序列图另有 `--layout grid\|row`、`--split`） |
| 批量开始 | `galley batch start <清单.yaml> [--out D]` |
| 批次状态 | `galley batch status <批次目录>` |
| 挑图 | `galley batch select <批次目录> 1 3 5` 或 `--item warrior=1,2 --item granary=3` |
| 重跑 | `galley batch rerun <批次目录> <项...> [--brief 新描述]` |
| 续跑 / 提高预算 | `galley batch resume <批次目录> [--budget 新上限]` |

`galley run` 的要点：

- `--set <节点>.<输入>=<值>` 可重复。节点或输入写错会报错并列出可用的名字。原值是字符串时按原文传入，是数字、布尔、列表时按 JSON 解析。
- `@upload{<本地路径>}` 会先把文件上传到 ComfyUI；`@repo/...` 表示仓库根目录下的路径。
- `--out` 默认 `./outputs/<日期>/<tag>`；`--timeout` 默认 600 秒，超时**不会**取消 ComfyUI 里的任务，用 `galley comfy wait` 续等。
- `gen.seed` 默认不发给上游（多数图片接口不支持），只用于 ComfyUI 的缓存判断：`-1` 每次都重新出图，固定值在输入不变时复用上次结果。

**按项目预设逐张出图和修图**（`galley run --preset`、`galley fix`、`galley regen`、`galley qc`、`galley final`，2026-11 应《三国守御录》美术的需求加的，需求原文在那个项目的 `art/common/ga-requests.md`）。出图改成"美术在命令行逐张跑、负责人定稿"，所以编辑器「质检结果」面板上的几个按钮要能在命令行里做。不做批量、自动挑图、自动定稿，每条命令只处理一张图。实现思路是**不另写一套出图逻辑**，而是把预设交给 ComfyUI 跑，只改几个输入，和编辑器里点按钮时页面脚本做的事一样：

- 预设是编辑器格式。`comfyapi/editor.py` 的 `from_editor_graph` 是 `to_editor_graph` 的反向：按 `/api/object_info` 的输入顺序把 `widgets_values` 对回输入名（种子后面多一个 `fixed` 之类的值、上传控件后面多一个 `image`，两边规则要一致），节点名取 `properties.galley_id`。说明框去掉、转接点连通、静音节点去掉，旁路节点报错。所以带 `--preset` 时 `--dry-run` 也要连 ComfyUI 读节点定义。
- 命令行这边的拼装在 `cli/preset.py`：`apply_item`（对应编辑器里选 item：填 brief、asset_type，清空 feedback，改 `save.name`）、`prepare_fix`、`prepare_regen`、`prepare_qc`。要求预设的节点叫 `expand`、`qc`、`save`（由 `text_to_asset_qc` 生成的都是）。fix 和 qc 用 `prune_to(wf, "save")` 只留保存节点的上游，去掉「查看提示词」这类输出节点，否则它们会让扩写多跑一次。
- **修图和补质检怎么拿到原图**：`GalleyQCReview` 的 `fix` 里 `file` 除了临时目录里的名字，也可以是已保存候选图的完整路径（要求是 `.png` 且旁边有 `.json`，见 `_saved_asset`），记录就从那个 `.json` 读。注意命令行修的是保存下来的图（已经过去背景和 `clean_alpha`），编辑器修的是质检时存在临时目录里的原样，二者略有差别。命令行修图时 `fix` 还带 `issues`（选的第几条），节点把 `from`（原图文件名）和 `issues` 记进新图的 `fix`。
- 新图存到候选图所在的文件夹，名字取候选图去掉五位编号的部分（`records.base_name`），编号交给「保存资产」节点照常往下排。结果从任务历史里「保存资产」的 `galley_files`（完整路径）取，不下载；补质检的结果从「质检结果」节点的 `galley_qc` 取，命令行写回 `.json` 的 `qc`。
- **问题的序号**是 `.json` 里 `qc.details` 的顺序，从 1 数（`records.issues_of`）。fix 只许选细节类、最多 `MAX_FIX_ISSUES` 条（和页面脚本一致）；regen 的修订意见 = 记录里的 `feedback`（这张图出图时带的）+ 这次选的问题 + `--note`，按 `feedback_lines` 去重，`--reset` 丢掉前一部分。
- 预设路径记在新图 `.json` 的 `preset` 里（命令行事后补写，`_mark_preset`），之后的命令不用再写 `--preset`；编辑器出的图没有这一项。
- **费用**：`core/estimate.py` 提交前按配置单价估算（出图取模型组里最贵的，文字和看图调用按固定 token 数），超过 `--max-cost` 抛 `BudgetExceeded`（退出码 9）。它会跳过修图/补质检时「质检结果」不向上游要的那条线。实际花费是事后从账本按这次的 tag（`run/`、`fix/`、`regen/`、`qc/` 加 8 位随机）汇总的，所以要求 ComfyUI 和命令行用同一个 `data_dir`。估算和实际花费都依赖配置里的 `pricing`：验收时（2026-11-27）文字和看图模型没写单价，质检、扩写都记成 0，报出来的只有出图的钱。
- **验收记录**（2026-11-27，《三国守御录》`tower.json` + `archer_lv1`）：run → fix → regen → qc → final 全部跑通，`.json` 字段和编辑器出的一致（只多 `preset`），游戏原型读到了定稿图，共约 0.15 美元。第一次失败是因为重启后的 ComfyUI 没继承终端的代理，云端连接超时；终端里 `galley config check` 是通的，不能用它判断 ComfyUI 那边的网络。
- 定稿是纯本机操作（`records.finalize`）：和编辑器的「保存为定稿」不同，目标已存在时默认拒绝，`--force` 时先把旧定稿挪到 `_final_backup/<名字>_<时间>.png`。`copy_with_record` 和「保存资产」节点共用。

退出码：

| 码 | 含义 | 处理 |
|---|---|---|
| 0 | 成功 | |
| 2 | 用法错误 | 对照 `--help` 修正 |
| 3 | 本地输入错误（配置、缺密钥、文件、`--set` 路径、挑选编号等；带 `--max-cost` 而出图或出音效的模型没配单价也算） | 按错误信息修正 |
| 4 | 上游错误（云端或 ComfyUI 不可达、报错） | `galley config check` 定位；错误里会列出每个目标的原因 |
| 5 | 等待超时，任务**未**取消 | `galley comfy wait <prompt_id>`；批量用 `galley batch resume` |
| 6 | ComfyUI 执行失败 | 看错误详情，常见是节点缺依赖 |
| 9 | 预算超限：批次已暂停，或估算费用超过 `--max-cost`（没有提交） | 批量用 `galley batch resume <目录> --budget <新上限>`；单张的问使用者要不要放宽上限 |
| 130 | 用户中断 | 批量用 `resume` 续跑 |

`--json` 失败时 stdout 为 `{"ok": false, "error": {"code", "message", "details"}}`。

## 批量流程细节

一次出一整套：逐项出候选图 → 自动质检 → 不合格自动重跑 → 拼成一张编号总览图 → 等你挑选 → 定稿。

```
generate ──▶ qc ──▶ route ──┐ 还有没处理完的项：回到 generate
                     │      │
                     ▼ 全部处理完
                   sheet ──▶ select（停下来等你挑） ──▶ finalize
```

清单格式见 `examples/batch/smoke.yaml`：`batch_id`、`workflow`、`style_card`、`candidates`（每项候选数）、`qc_threshold`（及格线，默认 7）、`max_retries`、`budget`（美元）、`defaults`、`items[].{id, brief, sets}`。项 `id` 只能含字母、数字、汉字和 `_ - .`，不能以 `_<数字>` 结尾，不能重复。

批次目录：

```
<out>/<batch_id>/              默认 out = ./outputs/batches
  batch.json                   启动时冻结的清单
  state.sqlite                 断点
  items/<项>/<第几次>/          候选 PNG 和元数据
  sheets/selection.png         挑选用的总览图（带全局编号）
  final/<项>.png               定稿图和同名 .json；同一项多选时是 <项>_1.png、<项>_2.png
  manifest.json                最终清单（含费用）
  archive/<项>/<n>/            重跑时挪走的旧图
```

- **断点续跑**：进程被杀、关机、Ctrl-C 之后 `galley batch resume <目录>`，已完成的项不会重复花钱，已提交到 ComfyUI 的任务会续等而不是重新提交。
- **预算**：每项出图前检查累计费用，超过后暂停（退出码 9）。是"超过后才暂停"，实际花费可能略超上限。
- **挑选**：每个出图成功的项至少选一张；质检多次不过（`needs_review`）和出图失败（`failed`）的项不会出现在总览图上，可以 `rerun`。
- **重跑**：`galley batch rerun` 只在等待挑选或已完成时可用，旧图移到 `archive/`，总览图和编号会重新生成。

## 替使用者操作 `galley` 命令

使用者用自然语言提需求时，把它翻译成 `galley` 命令、执行、把结果拿给他看。约定如下。

**基本规则**

- 命令在仓库根目录执行，前缀 `uv run`，默认加 `--json` 并解析 stdout 里的 JSON；不确定用法时先 `galley <子命令> --help`。
- **绝不读取、打印、复述或索要用户的密钥。** 不要查看 `~/.galley/.env`，不要输出相关环境变量，不要把密钥写进命令、日志或回复。缺密钥时只告诉用户自己把它写进 `~/.galley/.env`。
- 图上需要文字或精确数量的图案时，走模板合成，不要让模型画字。
- 首次使用或遇到退出码 3、4 时，先跑 `galley config check`。
- 会花钱的命令（`run`、`fix`、`regen`、`qc`、`anim run`、`anim retake`、`batch start`、`batch rerun`）开跑前，说明一次大致规模（张数 × 单价；单张的可先加 `--dry-run` 看估算）。
- 提高预算、重跑、覆盖文件这类决定由用户做，不要自作主张。

**需求怎么翻译成命令**

| 用户说 | 做法 |
|---|---|
| "给我一座粮仓" | `galley run workflows/image/text_to_asset.json --set expand.brief=<描述> --set gen.n=1 --json` |
| 给了一张图，"做同风格的灯笼" | `galley run workflows/image/ref_to_asset.json --set ref.paths=<绝对路径> --set expand.brief=<描述> --json` |
| "先看看风格" | `galley run workflows/image/style_samples.json --set expand.brief=<描述> --json` |
| "做一个 6 帧的命中特效 / 走路动作" | 在描述清单里加一项序列帧（`cols`、`rows`、`anchor`、`loop`、`fps`、`frames`，格式见 `examples/image/briefs/sprite_demo.yaml`），**先给用户确认**，再用 `sprite_sheet` 的预设 `galley run --preset … --item …`；把预览动图路径和帧检查结果告诉用户。烧着的火这类一直晃动的不适合，直接说明 |
| "出一个箭命中的音效" | 在项目的音效清单里加一项（`id`、`brief`、`duration`，格式见 `examples/sound/briefs.yaml`），**先给用户确认**，再 `galley run --preset <sfx 预设> --item <id> --json`；把波形频谱图（`sounds[].preview`）、质检的 `fails` 和费用告诉用户。好不好听要用户自己听 |
| "这条音效截短一点 / 小声点" | `galley fix <候选.wav> --length 0.12 --gain -3 --json`（不花钱） |
| "把管亥做成攻击动画" | 动作清单里有这一项就直接 `galley anim run <清单> --item attack --json`（没有就先加一项，`action` 选动作类型、`brief` 写一句动作描述，**先给用户确认**）；跑之前说一次费用（一段约 0.85 美元，`--dry-run` 看估算）。把接触表、预览动图、每段的得分和问题（带修正语句 id）给用户看，接受、重拍由用户定 |
| "脸被挡住了 / 别转身，重拍" | `galley anim retake <动作目录> --fix face-visible --fix never-turn --json`（要花钱，先说）；修正语句 id 取 run 输出里问题后面的那个 |
| "这几帧有拖影 / 起手跳得太大 / 就用这几帧" | 拖影和大跳本来就会自动处理，先 `recut` 看输出里"用的帧""跳过的帧""补了"；还不对时 `galley anim recut <动作目录> --skip 61-63 --json` 或 `--frames 45,48,51,55-59,64,145 --json`（不花钱；帧号是 `finish/frames/` 的编号） |
| "攻击短一点 / 打击点早一点 / 换像素风" | `galley anim recut <动作目录> --seconds 0.5 --hit 0.3 --finish pixel --height 80 --json`（不花钱） |
| 报 `video-edge-touch`，"刀尖冒出去一点，切掉算了" | 看报错里贴边的比例，很小时 `galley anim recut <动作目录> --allow-edge-touch 1% --json`（不花钱）；多了就重拍，必要时清单里把 `headroom` 写大。伸出成品画布（`canvas-overflow`）不用管，会自动扩 |
| "重拍，改成腰间横扫" | `galley anim retake <动作目录> --note "…"`；想整个换掉动作描述用 `--brief "…"`（要花钱，先说） |
| "方向、握法改不过来，换个模型 / 用关键帧" | 换模型：`galley anim retake <动作目录> --model video_kling`（要花钱，先说）；关键帧：请美术用改图从原画改出"打到位"那一张（同样大小、透明底），清单里加 `keyframe:`（**先给用户确认**），再 `galley anim run <清单> --item <id>` |
| "首尾差太远，中间加一张蓄力的关键帧分段拍" | 请美术从原画改出中间那张（同样大小、透明底），清单里把 `keyframe:` 换成 `keyframes:`（每张写 `image`、`brief`，**先给用户确认**），`galley anim run <清单> --item <id> --dry-run` 按段报费用，再去掉 `--dry-run` 跑（要花钱，先说） |
| "第一段拍坏了，只重拍第一段" | `galley anim retake <动作目录> --segment 1 [--note "…"] --json`（只花一段的钱，先说） |
| "用第二段 / 就这个，导出给 Godot" | `galley anim accept <动作目录> --take 2 --json`；`galley anim final <动作目录> --godot --json`（不花钱） |
| "把这个角色的待机、走、攻击、倒地一起做了" | 写一份 `kind: anim` 的批量清单（见 `examples/batch/anim_smoke.yaml`，**一定设 `budget`，先给用户确认**），`galley batch start <清单> --json`；停在等待接受时把总览图和每段的得分给用户，`galley batch select <目录> --item idle=1 …` |
| "这张序列图换成按脚底对齐 / 帧率改 8" | `galley slice <图> --anchor bottom --fps 8 --json`（不花钱） |
| "把这张图做成牌面，字写'萬'" | `galley run workflows/image/compose_template.json --set 'art.image=@upload{<路径>}' --set 'compose.vars_json={"name":"萬"}' --json` |
| "用 tower 预设出 archer_lv1" | `galley run --preset <项目>/art/common/workflows/tower.json --item archer_lv1 --json`，把图和带序号的问题列给用户 |
| "修第 2、4 条，旗子改草黄" | `galley fix <候选图> --issue 2 --issue 4 --note "旗子改成草黄色" --json`；构图类问题改用 `galley regen` |
| "这张定稿" | `galley final <候选图> --json`；已有定稿时问用户要不要 `--force` |
| 给了一批物品 | 写一份清单 YAML，**先给用户确认**（建议总是设 `budget`），再 `galley batch start <清单> --json` |
| "换一种画风" | 新写一张风格卡，`--set style.path=<卡路径>` |
| "照这几张图的画风来" | 在出图命令上加 `--set 'ref.paths=<图1>;<图2>'`（`text_to_asset`、`style_samples` 也支持） |
| "脚下有淡阴影 / 抠图有雾边" | 加 `--set save.clean_alpha=96` |

常用可调项：`expand.asset_type`、`gen.size`、`gen.n`、`gen.profile`（用哪个模型）、`ref.paths`（参考图）、`bg.method`、`save.clean_alpha`、`save.subfolder`（保存位置，可写完整路径）。完整场景要把 `expand.asset_type` 设为 `illustration` 或 `background`，并保持 `bg.method=none`。不确定有哪些键时用 `--dry-run` 看全貌。

每次出图后：把图片给用户看，说明用了什么描述和风格、文件在哪、估算费用多少（来自同名 `.json` 或批次的 `cost`；是按配置单价的估算）。

**批量的挑图流程**

1. `galley batch status <批次目录> --json`，关注 `stage`、`items[].status`、`numbers`、`sheet_path`、`cost`、`budget`。
2. 把总览图 `sheet_path` 展示给用户，同时用文字列出编号表（编号、所属项、质检分）。图上是全局编号。
3. 请用户回复编号。每个状态为 `generated` 的项都必须至少选一张。
4. 提交：`galley batch select <批次目录> 1 3 5`，或按项 `--item warrior=1,2 --item granary=3`。
5. 退出码 3（`bad_selection`）表示编号不存在、有项漏选或编号不属于该项，状态不会改变。把原因转述给用户，请其重选。
6. 成功后 `stage=finished`，成品在 `final/`，汇总在 `manifest.json`。告诉用户路径和总费用。

用户说"第 3 张不行重来"时，先用编号表换算出它属于哪一项，再 `galley batch rerun <批次目录> <项> [--brief "新描述"]`。`--brief` 会应用到所有指定的项，不同的新描述要分开调用。重跑后编号会变，要重新展示总览图。

**遇到暂停和出错**

- 退出码 9（预算超限）：汇报已花多少、预算多少、还剩几项，问用户是否提高预算。用户同意后 `galley batch resume <目录> --budget <新上限>`。
- 退出码 5（超时）：任务还在 ComfyUI 里跑。用 `galley comfy wait <prompt_id>` 续等，**不要重新提交**，否则会重复花钱。
- 退出码 4：ComfyUI 没开就请用户启动；云端报错时错误信息里有每个目标的原因，照实转述。
- `batch_locked`：另一个 `galley batch` 进程还在跑，等它结束。`batch_exists`：批次目录已存在，改用 `status` / `resume`，或换一个 `batch_id`。
- 汇报错误时说清楚：发生了什么、已经做了什么、还需要用户做什么。

## 已知限制

- **Gemini 图片模型**不支持透明背景和遮罩局部重绘；需要透明底时接"去背景"节点。
- **无缝贴图只适合没有主体的材质**：`make_seamless` 分两遍做，先左右后上下：每一遍把图沿这个方向错开半张，再和没错开的图融合（靠近两边用错开后的图，中间用没错开的图，过渡带宽度是边长的 `blend` 倍）。不要改成一次同时错开两个方向，那样错开后的图中间的十字接缝会在四边露出来。草地、土地、石板、水面效果好；图上有单独的物体，或纹理有明显方向（斜向木纹、透视的砖墙）时，过渡带里会出现重影，这类图要换描述重出，不是调 `blend` 能解决的。
- **预算是"超过后暂停"**，不是硬上限，最多会超出约"一项出图加质检"的费用。
- **费用是估算**：按配置里的单价计算，没写单价的模型记为 0。以服务商账单为准。
- **预算核算要求 ComfyUI 和命令行共用同一份配置**（同一个 `data_dir`），否则账本会分叉。
- **模板合成的文字需要自备字体**：字体文件不随仓库分发。示例版式引用的思源宋体要先按 `examples/image/fonts/README.md` 下载，否则会报"字体文件不存在"。`font: default` 是 Pillow 自带字体，没有中文字形。
- **序列帧不适合循环晃动的东西**（烧着的火、飘动的旗）：模型画出来的几帧几乎一样。序列图每格只有约 512 像素，细节比单张图少。只支持 2×2、3×2、4×2、2×3 四种排法。预览动图是 GIF，只有 256 色、时间精确到百分之一秒，只用来看动作，不是成品。
- **音效最短只能向模型要 0.5 秒**，更短的靠本机截；经中转站时不足 1 秒按 1 秒计费。经中转站生成的音效能不能商用没有核实；`galley config check` 查不了音效接口通不通。需要 ffmpeg 解码 mp3（`output_format` 改成 `pcm_44100` 就不用，但要 ElevenLabs 较高档的套餐）。响度是短片段近似值，不能和标准 LUFS 比。"好不好听"程序判断不了。
- **动画**：只实测过 wan2.7-i2v 一个视频模型（一段 6 秒约 0.85 美元）。看图质检会看错，批量默认不按它自动重拍。待机的呼吸幅度常常太小，建议在引擎里做。Godot 的 SpriteFrames 只用脚本加载验证过，没在编辑器里播放；像素、hibit 后期没有真实项目验收。处理一个动作约一分半钟。需要 ffmpeg 带 VP9 和 libx264。
- **本机模型只能用于文字类节点。**
