# 技术方案：Galley 目录重构 + 图生动画

> 2026-12-12。范围有两件事：
> 1. **重构**：把 Galley（原 ComfyUI-GameArt）的目录结构和命名一次理顺，不背历史包袱；
> 2. **动画**：把 [0x0funky/agent-sprite-forge](https://github.com/0x0funky/agent-sprite-forge)（MIT）里“图生视频 → 游戏动画”的能力，连同它的 agent 能力，迁进 Galley。
>
> 定位：Galley 负责出图，也负责从定稿图做动画。重构先做，动画在新结构上做。
> 2026-12-12 仓库主人已确认：命令名用 `galley`；**像素和 hibit 后期要保留**（《三国守御录》用不上，以后的项目会用）；视频模型到需要时再去中转站找；《三国守御录》的迁移等 Galley 功能完善后由那边自己做。

---

## 0. 背景和结论

### 0.1 为什么要做动画

Galley 现在的序列帧是“生图模型在一张图里画 4–8 格 → 切开 → 平移对齐”。这在《三国守御录》的实物上暴露的问题（逐帧看过 `hj_blade` 走路 6 帧、`hit_cannon` / `hit_fire`）：

| 问题 | 根源 | Galley 调参能否解决 |
|---|---|---|
| 走路节奏不对：第 1、4 帧几乎一样，第 3 帧高抬腿 | 每格是模型单独想象的姿势，不是一段连续动作 | 否 |
| 刀每帧换位置、换角度 | 同上 | 否 |
| 头巾的结、表情每帧略有不同 | 同上 | 否 |
| 特效相邻帧跳变太大、每帧时长一样 | 帧太少，没有逐帧时长 | 能（见 7.3） |
| 对齐（脚底、身体位置） | — | 已经没问题，脚底同一条线，水平偏移约 6/650 像素 |

前三条只有“图生视频 + 后期处理”能解决，这正是 agent-sprite-forge 的 `video2dsprite` 做的事。

### 0.2 结论

- **可行**。上游每个步骤都是“读一个文件夹 → 写一个新文件夹 → 打一行 JSON”的独立工具，本来就是节点的形状。处理部分只用 numpy、Pillow 和 ffmpeg，不需要 GPU，也不需要 agent。
- **放进 Galley，不另起项目**：视频接口、记账、质检面板、预设、批量、安装和自检，Galley 都已经有了，节点这一侧的大部分工作可以复用。
- **拷代码，不用 submodule**：只拷需要的算法，按 Galley 的规矩重写。代价是一次性分叉，以后靠来源对照表挑着同步。
- **agent 能力也迁移**：分别挂到 Galley 已有的扩写、质检、带意见重出、LangGraph 批量和 CLAUDE.md 上（第 5 节）。

---

## 1. 现状盘点

### 1.1 Galley 现在的结构（Python 约 8,500 行，JS 约 1,500 行）

```
Galley/
├── comfy_nodes/              # ComfyUI 节点（在 src 之外，靠 __init__.py 改 sys.path 加载）
│   ├── __init__.py common.py routes.py tensors.py
│   ├── nodes/                # 17 个节点，一个文件一个，图片/音效/序列帧混在一起
│   └── web/                  # 6 个页面脚本
├── src/game_art/             # 核心库：16 个平铺的模块，图片、音效、序列帧、配置混在一层
│   ├── assets audio briefs compose config errors estimate imaging ledger
│   │   models paths refs sound sprite steps style .py
│   ├── batch/ cli/ comfy/ providers/ prompts/
├── workflows/*.json          # API 格式，平铺
│   └── editor/*.json         # 生成物（不入库），但放在源目录里
├── examples/                 # 按文件类型分（briefs/ refs/ style_cards/ sfx/ …），不按功能分
├── tests/                    # 一半按子包分，一半平铺
├── docs/guide/ docs/handoffs/ docs/superpowers/{specs,plans}/
└── config/config.example.yaml
```

### 1.2 结构上的问题

1. **核心库平铺**：`imaging.py`（图片）、`audio.py`/`sound.py`（音效）、`sprite.py`（序列帧）、`config.py`/`ledger.py`（基础）放在同一层，看不出谁依赖谁。再加一个 2 万行的动画模块，这一层就没法维护了。
2. **节点在包外**：`comfy_nodes/` 不在 `src/galley` 里，要靠改 `sys.path` 才能导入；mypy 和测试只能把它当另一个根目录处理。
3. **`cli/app.py` 有 1,050 行**，所有子命令都塞在一个文件里。
4. **`steps.py` 一个文件承担了扩写、看图分析、质检、修图指令四件事**。
5. **生成物和源码混放**：`workflows/editor/` 是本机生成的，却放在源目录里。
6. **examples 按文件类型分**：同一个功能的配套文件（风格卡、清单、参考图）散在不同目录里。
7. **`docs/superpowers/` 是工具名**，不是内容名。

### 1.3 遗留的 GameArt 命名（要全部换掉）

| 位置 | 现在 | 改成 |
|---|---|---|
| Python 包 | `game_art` | `galley` |
| 命令 | `ga` | `galley`（已确认） |
| 配置和数据目录 | `~/.game_art/` | `~/.galley/` |
| 节点类前缀 | `GA`（`GACloudGenerate` 等 17 个） | `Galley`（`GalleyCloudGenerate`） |
| 自定义数据类型 | `GA_STYLE` `GA_REFS` `GA_META` | `GALLEY_STYLE` `GALLEY_REFS` `GALLEY_META` |
| `custom_nodes/` 下的链接名 | `game_art_nodes` | `galley` |
| 后台接口前缀 | `/game_art/briefs` 等 5 个 | `/galley/…` |
| 临时目录 | `game_art_qc/`、`game_art_sheet/` 等 | `galley_qc/`、`galley_sheet/` |
| 页面上的状态字段 | `ui.ga_files`、`ui.ga_qc`、`node.properties.ga_qc`、`ga_final_cleanup` | `galley_files`、`galley_qc`… |
| 环境变量 | `COMFYUI_LLM_BASE_KEY` / `COMFYUI_LLM_BASE_URL`、`GA_E2E` | `GALLEY_API_KEY` / `GALLEY_BASE_URL`、`GALLEY_E2E` |
| 内部常量 | `GA_NODE_MARKER`、`GA_SHELL_ONLY`、`GA_DOTENV_GONE` 等 | `GALLEY_` 前缀 |

出现最多的文件：`tests/comfy_nodes/test_nodes.py`（137 处）、`CLAUDE.md`（44 处）、`tests/cli/test_app.py`（33 处）、`comfy_nodes/nodes/__init__.py`（30 处）、`cli/app.py`（22 处）。

---

## 2. 目标目录结构

原则：
- **按领域分**：image / sound / anim 三个领域，各自包含核心代码、节点、工作流、示例、文档、测试，六处一一对应；
- **依赖单向**：`core ← providers ← prompting ← {image, sound, anim} ← {nodes, cli, batch}`。领域之间不互相引用，anim 只能通过 `image` 的公共函数取用图片工具；
- **全部代码都在 `src/galley` 里**：ComfyUI 的入口只保留一个十几行的薄文件；
- **生成物不进源目录**。

```
Galley/
├── pyproject.toml                 # name = "galley"；[project.scripts] galley = "galley.cli:main"
├── README.md  CLAUDE.md  LICENSE  THIRD_PARTY_NOTICES.md   # 新增：上游 MIT 声明
├── comfyui/                       # ComfyUI 加载入口：custom_nodes/galley → 链接到这里
│   └── __init__.py                # 唯一改 sys.path 的地方；导出 NODE_CLASS_MAPPINGS 和 WEB_DIRECTORY
├── src/galley/
│   ├── core/                      # 和领域无关的基础设施
│   │   ├── config.py  paths.py  errors.py
│   │   ├── ledger.py  estimate.py # 记账、费用估算
│   │   ├── catalog.py             # 原 models.py：服务商模型列表缓存（改名，避免和“数据模型”混淆）
│   │   ├── records.py             # 原 assets.py：候选/定稿的 .json 附带记录、带记录复制
│   │   └── media.py               # 新：ffmpeg 定位与能力检查（音效和动画共用）
│   ├── providers/
│   │   ├── base.py                # Provider 协议：chat / generate / edit / sound / video（新增 video）
│   │   ├── registry.py  router.py
│   │   ├── openai_compat.py  gemini_image.py  elevenlabs_sfx.py
│   │   └── video/                 # 新：图生视频的接口实现（见 4.4）
│   ├── prompting/                 # 所有“跟大模型说话”的步骤
│   │   ├── style.py  briefs.py  refs.py
│   │   ├── expand.py  analyze.py  qc.py  fix.py     # 原 steps.py 拆开
│   │   └── templates/
│   │       ├── image/   expand.md analyze.md qc.md qc_sheet.md fix.md common_issues.md
│   │       ├── sound/   expand_sfx.md
│   │       └── anim/    expand_motion.md qc_anim.md fix_clauses.yaml    # 新
│   ├── image/
│   │   ├── alpha.py  subject.py  seamless.py  sheet_preview.py   # 原 imaging.py 按功能拆开
│   │   ├── compose.py
│   │   ├── pixel/                 # 新：调色板、像素网格、hibit 核心（动画的像素后期和以后的像素原画共用）
│   │   └── sprite_sheet.py        # 原 sprite.py（保留：给命中特效这类短特效用）
│   ├── sound/
│   │   ├── dsp.py                 # 原 audio.py
│   │   └── candidates.py          # 原 sound.py
│   ├── anim/                      # 新，见第 4 节
│   ├── comfyapi/                  # 原 comfy/：Galley 作为客户端调 ComfyUI 的 HTTP 接口
│   │   ├── client.py  workflow.py  editor.py
│   ├── nodes/                     # 原 comfy_nodes/：节点本身（进包，正常导入、正常做类型检查）
│   │   ├── registry.py            # 原 nodes/__init__.py 的注册表
│   │   ├── common.py  tensors.py  routes.py
│   │   ├── image/   style_card.py reference_images.py reference_analyze.py prompt_expand.py
│   │   │            cloud_generate.py cloud_edit.py remove_background.py make_seamless.py
│   │   │            qc_score.py qc_review.py compose_template.py sprite_sheet.py save_asset.py
│   │   ├── sound/   sound_generate.py sound_process.py sound_save.py
│   │   ├── anim/    （新，第 4.6 节的 14 个节点）
│   │   └── web/     image/ sound/ anim/ shared/          # 页面脚本也按领域分
│   ├── batch/
│   │   ├── manifest.py  store.py
│   │   ├── image_graph.py         # 原 graph.py
│   │   └── anim_graph.py          # 新，见 5.4
│   └── cli/
│       ├── __init__.py            # main；_guarded 统一错误和退出码
│       ├── preset.py
│       └── commands/  run.py image.py sound.py anim.py batch.py comfy.py config.py
│                                  # 原 app.py 1,050 行按子命令组拆开
├── workflows/                     # 只放 API 格式（入库）
│   ├── image/  text_to_asset.json text_to_asset_qc.json ref_to_asset.json style_samples.json
│   │           seamless_texture.json compose_template.json sprite_sheet.json
│   ├── sound/  sound_effect.json
│   └── anim/   （新，第 4.7 节的 5 个工作流）
├── build/                         # 本机生成物，整个目录写进 .gitignore
│   └── editor-workflows/          # galley comfy export-editor 的输出；编辑器侧边栏 Galley/ 链到这里
├── examples/                      # 按功能分，每个功能一套配齐的文件
│   ├── image/  style_cards/ briefs/ refs/ layouts/ fonts/
│   ├── sound/  style_card.yaml briefs.yaml
│   ├── anim/   briefs.yaml masters/  （新：管亥、刀兵的定稿图做示例）
│   └── batch/  smoke.yaml anim_smoke.yaml
├── config/config.example.yaml
├── docs/
│   ├── guide/   getting-started.md image.md sound.md animation.md workflows.md cli.md config.md faq.md
│   ├── design/  2026-12-10-sound-effects.md  2026-12-12-restructure-and-animation.md（本文件）
│   ├── plans/   2026-12-10-sound-effects.md …
│   └── handoffs/
├── tools/
│   └── migrate_from_game_art.py   # 一次性迁移脚本，见 3.3
└── tests/                         # 结构和 src/galley 一一对应
    ├── core/ providers/ prompting/ image/ sound/ anim/ comfyapi/ nodes/ batch/ cli/
    ├── e2e/
    └── fixtures/  image/ sound/ anim/
```

### 2.1 几个取舍

- **节点进包**：可以直接 `from galley.image import …`，mypy 和 ruff 也用同一套配置。代价是多一个 `comfyui/__init__.py` 薄入口，ComfyUI 要求入口目录里有 `__init__.py`，这避不开。
- **`comfyapi/` 和 `nodes/` 分开命名**：一个是“Galley 调 ComfyUI”（客户端），一个是“ComfyUI 调 Galley”（节点）。原来叫 `comfy/` 和 `comfy_nodes/`，容易搞混。
- **`image/sprite_sheet.py` 保留**：动画上线后，“一张图画多格”这条路仍然适合命中火花这类短特效，便宜也够用。角色动作走 `anim/`。
- **不保留兼容层**：旧的类名、命令名、目录名都不留别名，靠一次性迁移脚本处理已有数据（3.3）。

---

## 3. 重构怎么做

### 3.1 原则

- **只改结构和命名，不改行为**。重构结束时，所有测试（改名后）照样通过，同一份输入出的图和记录逐字节一致。
- 按提交拆小：每个提交只做一件事，单独都能通过三项检查（`pytest -q -W error`、`mypy`、`ruff check`）。

### 3.2 步骤（每步一个提交）

1. `chore`：`pyproject.toml` 包名和命令改为 `galley`；`src/game_art` → `src/galley`；全局替换 import。
2. `refactor(core)`：建 `core/`，移入 config、paths、errors、ledger、estimate、`models→catalog`、`assets→records`。
3. `refactor(prompting)`：建 `prompting/`，拆 `steps.py`，模板按领域分子目录。
4. `refactor(image)` / `refactor(sound)`：拆 `imaging.py`，移动 compose、sprite、audio、sound。
5. `refactor(nodes)`：`comfy_nodes/` 进包变成 `galley/nodes/`，建 `comfyui/` 入口；节点类、数据类型、接口前缀、页面字段统一改名；`galley comfy install` 负责删掉旧链接 `game_art_nodes` 和侧边栏旧链接，再建新链接。
6. `refactor(cli)`：拆 `app.py`。
7. `refactor`：`comfy/` → `comfyapi/`；`batch/graph.py` → `image_graph.py`。
8. `chore`：workflows、examples、docs、tests 按新结构搬家；编辑器格式的输出改到 `build/editor-workflows/`。
9. `chore`：环境变量和配置目录改名；新增 `tools/migrate_from_game_art.py`。
10. `docs`：README、CLAUDE.md（代码导读、节点对照表、“用户说 X 就执行 Y”那张表）、docs/guide 全部按新名字更新。

### 3.3 不影响正在用 Galley 的项目

《三国守御录》现在直接使用本机的 `../Galley` 目录（见 12-10 的交接文档）。重构一开始，那边就会跑不起来，所以：

- **重构前在当前提交上打一个标签**，比如 `v0.1-game-art`。《三国守御录》在迁移之前一直用这个版本：可以用 `git worktree` 在旁边另开一个检出目录，把它的预设指向那里；
- Galley 的重构和动画开发都在 `main` 上进行，不再顾及那边的兼容；
- **Galley 功能完善后（第 6 阶段结束），再由《三国守御录》自己做迁移**。Galley 这边提供迁移脚本和一份交接文档，不替那边改文件。

### 3.4 迁移脚本（交给使用方自己运行）

`python tools/migrate_from_game_art.py [--apply] [--project <路径>…]`，默认只打印将要做的改动：

| 迁移对象 | 做法 |
|---|---|
| `~/.game_art/`（config.yaml、.env、ledger.jsonl、expand_cache.json） | 移到 `~/.galley/`；`.env` 里的两个变量名改掉（只改变量名，不读、不打印密钥的值） |
| 游戏项目里保存的预设和编辑器工作流（如《三国守御录》的 `art/common/workflows/*.json`） | `class_type` 的 `GA*` 改成 `Galley*`，数据类型 `GA_*` 改成 `GALLEY_*`，`properties.ga_*` 改成 `galley_*` |
| 候选图和定稿旁边的 `.json` 记录 | 检查里面有没有旧名字（工具名、临时目录路径），有就改 |
| ComfyUI 的 `custom_nodes/game_art_nodes`、侧边栏的 `game_art/`、`GameArt/` 链接 | 交给 `galley comfy install` 处理 |

第 6 阶段结束时，给《三国守御录》写一份交接文档（和 12-10 那份同样的格式），说明：改了哪些名字、迁移脚本怎么跑、新增了哪些动画功能。迁移由那边执行。

---

## 4. 动画模块设计

### 4.1 从上游拷什么

上游基于本地已有的 0.6.0（`游戏角色分解`）。**开工前先和 GitHub 最新版本比对，以最新版为准。**

| 上游文件（`skills/video2dsprite/scripts/`） | 行数 | 去向 | 处理 |
|---|---|---|---|
| `prepare_i2v_input.py` | 850 | `anim/prepare.py` + `anim/actions.py` | 动作模板（idle/walk/run/attack/cast/guard/hurt/victory/defeat）、画布留白、抠图底色、提示词拼装 |
| `yx_matte.py` + `video2dsprite.py` 的 clean/process | 1,425 + 约 600 | `anim/matte.py` | 软边抠图、保护颜色、角色抠图档案 |
| `register_clip.py` 的 qc | 约 600 | `anim/gates.py` | 数值检查：面积、脚底、身份、缩放、转身、出画、背景、多余物体、运动量、结束姿势、颜色溢出 |
| `register_clip.py` 的 apply/profile | 约 900 | `anim/register.py` | 对位、锁脚底、角色档案 |
| `gait_loop.py` | 1,938 | `anim/loop.py` | 挑循环（走、跑、待机、悬浮）、步幅测量 |
| `retime.py` | 805 | `anim/retime.py` | 单次动作调节奏：去停顿、固定打击点、按运动量压缩到目标时长 |
| `finish_frames.py` | 2,288 | `anim/finish/`：`hd.py` `pixel.py` `hibit.py` | 三种后期：HD（预乘 alpha 缩小、干净的 alpha）；像素（共用 OKLab 调色板、迟滞压闪烁、二值 alpha）；hibit（每个角色一套调色板、8×8 多数决缩小、自动描边）。另有调色板生成和阵容对比 |
| `colour_lock.py` | 483 | `anim/colour_lock.py` | 把颜色锁回原画，压闪烁（hd 和像素用，hibit 不用） |
| `yx_palette.py` `yx_pixelgrid.py` `yx_hibit.py` | 1,406 + 1,426 + 377 | `image/pixel/`：`palette.py` `grid.py` `hibit.py` | 调色板、像素网格识别、hibit 核心。**放在 `image/` 而不是 `anim/`**，因为以后图片这边也要用它们做像素风原画（见 4.1.1） |
| `pixel_motion.py` | 1,144 | `anim/finish/pixel_looks.py` | pixel looks：把视频帧读回参考 sprite 的网格和调色板 |
| `engine_export.py` | 2,177 | `anim/export.py` | PNG 图集、WebM alpha、animation.json 3.0、校验 |
| `generate2dsprite/scripts/export_engine.py` 的 Godot 部分 | 按需 | `anim/export_godot.py` | Godot SpriteFrames |
| `yx_av.py` | 1,033 | `core/media.py` + `anim/video.py` | ffmpeg 解码和编码 |
| `yx_core.py` / `yx_schema.py` 用到的部分 | 按需 | 拆到 `anim/` 各模块，或放 `anim/_common.py` | 不整体拷 |
| `sprite_set.py` | 3,474 | **不拷代码**，只参考 | 它的调度、状态、重拍逻辑改由 `anim/job.py` 和 `batch/anim_graph.py` 重写 |
| `references/motion-prompts.md` | — | `prompting/templates/anim/` | 动作提示词规则和修正语句库（never-turn、weapon-shape、face-visible、no-text、no-flares、keep-colours 等） |

**不拷**：地图、代码画图、生图生视频路由（`generate2dmedia`）、每个脚本的命令行参数层、每个技能各拷一份共享文件的做法、改 `sys.path` 的写法、给 agent 用的锁文件和状态机。

**规模**：动画需要的模块（含像素和 hibit 后期）加上共享代码，原样约 2.2 万行。去掉命令行层、调度和重复的共享文件后会少一些，准确数字要拆的时候才知道。像素和 hibit 全部保留，所以 `finish_frames.py` 不用拆依赖，按三种后期分成三个文件即可。

#### 4.1.1 像素和 hibit：这次拷什么，以后再拷什么

《三国守御录》用不上像素和 hibit，但以后的项目会用。分两批：

| 批次 | 内容 | 什么时候做 |
|---|---|---|
| **这次（动画的一部分）** | 动画的像素、hibit、pixel looks 三种后期，以及它们依赖的调色板、网格、hibit 核心；后期节点的 `finish` 选项开放 `hd` / `pixel` / `hibit` / `pixel_looks` | 第 2、3 阶段和 HD 一起拷、一起改造；第 4 阶段节点上开放 |
| **以后（图片这边，等有项目要用时再做）** | 上游 `generate2dsprite` 的像素原画工具：`pixel_look.py`（照参考做 1x 像素小人）、`master_still.py --finish hibit`（平涂无线稿原画）、`hibit_plate.py`（像素背景）、`hibit_fx.py` 和 `fx_pixelfx.py`（像素特效） | 不在本方案的阶段里。因为调色板、网格这些核心代码这次已经放进了 `image/pixel/`，以后只需要补上层工具和节点 |

这样拆的理由：后期算法和动画流程绑在一起，测试也连在一起，现在不拷，以后再拆会更难；而像素原画的工具是图片领域的独立功能，没有用户的时候做了也没人验证效果。

**不加新依赖**：上游的 scipy 是可选的，有等价的 numpy 实现。按 Galley 的约定继续只用 numpy 和 Pillow。ffmpeg 原来出音效就要用，这次多一个要求：编译时要带 libvpx-vp9 和 libx264（`brew install ffmpeg` 默认都有），由 `galley config check` 检查。

### 4.2 拷代码的顺序（保证改造时不改坏）

1. **原样拷入，连测试一起**：算法放进 `src/galley/anim/` 和 `src/galley/image/pixel/`；上游对应的测试和用到的夹具放进 `tests/anim/`、`tests/image/pixel/`。HD 这条线的测试（`test_yx_matte`、`test_video2dsprite_matte`、`test_video_registration`、`test_gait_loop`、`test_retime`、`test_finish_frames`、`test_colour_lock`、`test_engine_export`、`test_engine_export_v3`、`test_yx_av` 等）约 8,000 行；像素这条线再加 `test_pixel_motion`、`test_yx_palette`、`test_pixelgrid`、`test_hibit` 等。在 Mac 上让它们全部通过，这一步同时验证了 macOS 能不能跑（上游只在 Windows 上测过）。
   - 这一步**临时**在 `pyproject.toml` 里给 `galley.anim` 加 mypy/ruff 的例外，**第 2 步结束必须删掉**。这是唯一一次例外。
   - 夹具里有真实素材（`fixtures/real/`，2.6 MB），拷之前看一下它的 `PROVENANCE.json`，确认能随仓库分发。
2. **逐模块改造**：去掉命令行层，改成库函数（入参是对象，出参是数据类）；补类型；去掉 `# noqa`；命名和中文注释改成 Galley 的风格。每改完一个模块，跑一遍上游的测试守住结果。抠图、挑循环这些算法里有大量从实测视频调出来的阈值，改的时候不要碰阈值本身。
3. **来源对照**：CLAUDE.md 里写明“上游版本号、commit、Galley 文件 ← 上游文件”的对照表；`THIRD_PARTY_NOTICES.md` 保留 MIT 声明。

### 4.3 核心数据：动画任务（`AnimJob`）

节点之间**不传图像张量，传任务句柄**。原因：ComfyUI 的 `IMAGE` 不带预乘 alpha，也装不下锚点、缩放、抠图档案这些元数据；而且一段视频有上百帧，放在显存里没有意义。

```
<任务目录>/                       # 默认放在 Galley 的输出目录下，按 角色/动作/编号 分
├── anim.json                    # 任务记录：角色、动作、提示词、模型、费用、每一步的参数和结果
├── master.png                   # 原画（Galley 定稿）
├── input.png  prompt.txt        # 准备好的视频输入
├── takes/take_01.mp4 …          # 每段视频
├── takes.jsonl                  # 每段视频的初检结果
├── keyed/  registered/          # 抠图、对位后的帧
├── cut/selection.json           # 挑出的循环 / 调好的节奏
├── finished/                    # 后期后的帧
├── review/sheet.png loop3x.gif  # 审阅用
└── package/                     # 导出结果
```

- `GALLEY_ANIM` 类型 = `AnimJob`：任务目录的路径，加上当前阶段的指针。
- 每个节点读上一阶段的子目录，写自己的子目录，**参数没变就不重算**。这和 ComfyUI 的节点缓存配合：视频只生成一次，之后反复调抠图、循环、后期都不花钱。
- 节点上的预览图单独生成，和数据流分开。

### 4.4 视频接口（providers）

- `providers/base.py` 新增 `VideoProvider` 协议：`image_to_video(req: VideoRequest) -> VideoResult`。请求字段包括：首帧、可选尾帧、提示词、时长、分辨率、种子、`params`；结果字段包括：视频文件、实际时长、是否用了尾帧、费用。
- 配置新增模型组 `profiles.video`，单价写在 `pricing` 里按秒计。厂商和模型名只写在配置里，代码里不写。
- **实现：走中转站（aihubmix）**，和出图、出音效共用一个地址、一把密钥。
  - **具体用哪个模型，到需要的时候再去中转站官网找**。中转站的模型列表接口返回的模型不全，不能靠它判断有没有图生视频模型，要到官方的模型页面和接口文档里看：模型名、请求格式（视频接口多半是“提交任务 → 轮询 → 下载”的异步模式，和出图的同步接口不同）、是否支持尾帧、单价。
  - 所以配置要能**手动声明**视频模型，不依赖模型列表，写法照搬音效的 `sound_models`：

    ```yaml
    providers:
      aihubmix:
        type: openai_compatible
        base_url_env: GALLEY_BASE_URL
        api_key_env: GALLEY_API_KEY
        video_models: ["<到官网查到的模型名>"]   # 声明了就放行，不查模型列表
    profiles:
      video:
        - {provider: aihubmix, model: "<模型名>", params: {duration: 6, resolution: 720p}}
    pricing:
      "aihubmix:<模型名>": {per_second: <官网单价>}
    ```

    `galley config check` 对视频模型只报告“按声明放行，没有实际调用”，和音效一样；要实际生成一段，才知道接口通不通。
  - 不同视频模型的请求格式可能不一样，`providers/video/` 下每种格式一个适配器（比如 Kling 系、Veo 系、Seedance 系），按模型名的规则选适配器。上游 `media_providers.py` 里有这几家的请求格式，可以参考。
  - 再加一条不经过 Galley 的路：ComfyUI 里任何图生视频节点（API 节点或本地 Wan）的输出，都能接到「载入视频」节点上。
- 尾帧：idle 和 attack 要求最后一帧回到原画姿势（上游的做法）。接口不支持尾帧时，在 `anim.json` 里记下 `last_frame_used: false`，交给初检的“结束姿势”检查去兜底。

### 4.5 动作清单（描述清单的动画版）

`examples/anim/briefs.yaml`：

```yaml
character: hj_boss_guanhai
master: ../image/refs/guanhai.png        # Galley 定稿图（旁边的 .json 一起读）
key: auto                                # 抠图底色；auto 按原画配色推荐，紫色系的角色不能用品红
target_height: 256                       # 后期高度；首领显示 140，留余量
actions:
  - id: idle
    brief: 握着大刀站着呼吸，刀尖朝下
  - id: walk
    brief: 扛着大刀向右走，原地踏步
  - id: attack
    brief: 双手举刀从右上方劈向左下方
    duration: 0.7                        # 默认取动作模板的值
    hit: 0.4                             # 打击点在 40% 处
  - id: defeat
    brief: 向后倒下，刀脱手
```

### 4.6 节点（14 个：核心 12 个，可选 2 个）

| # | 节点（类名） | 输入 → 输出 | 做什么 | 来源 |
|---|---|---|---|---|
| 1 | 载入原画 `GalleyAnimMaster` | 定稿图路径 → `GALLEY_ANIM` | 读 Galley 定稿和它的 `.json`，建任务目录；推荐抠图底色，列出可能被抠掉的颜色 | `key-plan` |
| 2 | 动作设定 `GalleyAnimAction` | 任务、动作清单项 → 任务 | 选动作，设循环或单次、时长、打击点；页面上点选清单项（复用 `prompt_expand.js` 的做法） | `actions.py` |
| 3 | 动作扩写 `GalleyMotionExpand` | 任务、风格卡、一句描述 → 任务、提示词 | 用 `expand_motion.md` 把一句中文扩写成视频提示词，套用动作模板和禁止项；可以带上修正语句 | 第 5 节 ① |
| 4 | 准备视频输入 `GalleyAnimPrepare` | 任务 → 任务、首帧预览 | 加画布留白和纯色底，写出 `input.png`、`prompt.txt` | `prepare.py` |
| 5 | 图生视频 `GalleyVideoGenerate` | 任务、模型组、段数 n → 任务 | 走 `providers` 生成 n 段视频，记账；支持 `--dry-run` 估算费用 | 4.4 |
| 6 | 载入视频 `GalleyAnimLoadClip` | 任务、VIDEO 或文件路径 → 任务 | 接收外部生成的视频（任何 ComfyUI 视频节点，或者手上现成的片子） | — |
| 7 | 视频初检 `GalleyAnimGates` | 任务 → 任务、报告 | 对每段视频做数值检查并打分，挑出最好的一段；给出失败项和对应的修正语句 | `gates.py` |
| 8 | 抠图 `GalleyAnimMatte` | 任务 → 任务、预览 | 软边抠图；可保护指定颜色；可用角色抠图档案 | `matte.py` |
| 9 | 对位 `GalleyAnimRegister` | 任务 → 任务、预览 | 对齐到原画；可锁定脚底 | `register.py` |
| 10 | 剪辑 `GalleyAnimCut` | 任务 → 任务、预览动图 | `mode=loop` 时挑循环（走、跑、待机）；`mode=oneshot` 时调节奏（攻击、受击、死亡） | `loop.py`、`retime.py` |
| 11 | 后期 `GalleyAnimFinish` | 任务 → 任务、预览 | `finish` 选 `hd` / `pixel` / `hibit` / `pixel_looks`；目标高度（HD 默认 256，像素和 hibit 默认 80）；颜色锁定开关（hibit 不锁）；pixel looks 要接一张参考 sprite | `finish/`、`colour_lock.py` |
| 12 | 审阅 `GalleyAnimReview` | 任务 → 任务 | 接触表、循环三遍的预览动图、和其他动作的阵容对比；看图质检（可关）；面板上可以勾问题、接受、带修正语句重拍 | 第 5 节 ②③ |
| 13 | 导出 `GalleyAnimExport` | 任务、格式 → 包路径 | PNG 图集、WebM、animation.json、Godot SpriteFrames；导出后校验；定稿 | `export.py` |
| 14 | 角色档案 `GalleyAnimProfile`（可选） | 多个任务 → 档案 | 同一个角色的所有动作共用缩放和抠图参数 | `register.py profile` |

第 3 个和第 5 个节点也是可选的：手写提示词时不用第 3 个，视频在外部生成时不用第 5 个。

### 4.7 工作流（5 个）

| 工作流 | 节点链 | 用途 |
|---|---|---|
| `anim/clip_to_anim.json` | 1→2→6→7→8→9→10→11→12→13 | **处理现成视频**。最先做，也是验证效果最便宜的一条 |
| `anim/loop_action.json` | 1→2→3→4→5→7→8→9→10(loop)→11→12→13 | idle、walk、run |
| `anim/oneshot_action.json` | 同上，10 用 oneshot，要求视频结尾回到原画姿势 | attack、hurt、defeat、cast |
| `anim/recut.json` | 从已有任务目录开始：8→9→10→11→12→13 | 只调后期，**不花钱** |
| `anim/cast_check.json` | 多个任务 → 14 → 阵容对比 | 检查同一角色各动作的大小和颜色是否一致 |

### 4.8 命令行

```bash
galley anim run --preset <预设.json> --item attack [--dry-run] [--max-cost 0.5]   # 出一个动作
galley anim recut <任务目录> --mode oneshot --duration 0.6 --hit 0.35              # 重新剪辑，不花钱
galley anim retake <任务目录> --issue 2 --fix never-turn                            # 带修正语句重拍
galley anim accept <任务目录> --take 2 [--window 12:40]                             # 接受某一段
galley anim final <任务目录> --formats png,webm,godot                               # 导出并定稿
galley batch start examples/anim/briefs.yaml --budget 5                              # 整个角色或整个阵容
```

所有命令都支持 `--json`，退出码沿用 Galley 现有的约定（预算超限 9、用户中断 130 等）。

---

## 5. agent 能力的迁移

上游的 agent 做五件事，在 Galley 里逐一找到对应的位置：

| | 上游 agent 做的事 | Galley 里放在哪 | 实现 |
|---|---|---|---|
| ① | 按动作模板写视频提示词 | **提示词扩写** | `templates/anim/expand_motion.md`：把上游的动作模板、提示词规则（`prompt-rules.md`）、禁止项写成系统提示词。输入一句中文和风格卡，输出视频提示词。缓存复用沿用 `expand_key` 的做法 |
| ② | 亲眼看接触表，判断人物有没有走样、有没有转身、刀变没变、脸有没有被挡住 | **看图质检** | `templates/anim/qc_anim.md`，交给 `prompting/qc.py`。输入接触表和原画，按条输出问题，每条带上对应的修正语句 id。数值检查仍然由 `gates.py` 做，不花钱 |
| ③ | 根据失败项挑修正语句，再生成一次 | **带着意见重出** | 和 `ga regen --issue` 同一个模式：问题对应到 `fix_clauses.yaml`，勾选后拼进提示词重拍。编辑器里用审阅面板，命令行用 `galley anim retake` |
| ④ | 整套动作的调度、最多重拍 3 次、断点续跑 | **LangGraph 批量** | `batch/anim_graph.py`，见 5.4 |
| ⑤ | `SKILL.md` 指导外部 agent 怎么调用 | **CLAUDE.md** | 在“用户说 X 就执行 Y”那张表里加动画相关的几行；所有命令都带 `--json`。以后可以再单独做成一个 Claude 技能 |

**不迁移**：上游在不同生成路线之间切换的逻辑（API → 本机 CLI → 代码画图）。Galley 用模型组和配置来决定走哪家，不需要它。

### 5.1 看图质检要先验证

上游自己写明了，程序检查看不出人物走样，所以才必须让 agent 看图。用看图模型判断动画接触表（几十个小格子），比判断一张单图难得多。**第 0 步要专门测一下**：拿 5 到 10 段视频，把看图模型的判断和你自己的判断对比。

- 准确率够：质检结果可以驱动批量时的自动重拍；
- 准确率不够：退一步，模型只负责列出问题，重拍和接受都由人来决定。

### 5.2 原则

- **定稿永远由人决定**，沿用 Galley “不做自动定稿”的原则。agent 可以挑出最好的一段、给出建议，接受由负责人来点。
- **重拍要花钱**：一段视频比一张图贵得多。每个动作的重拍次数有上限（默认 3 次，和上游一致），批量清单必须设 `budget`。

### 5.3 编辑器里的交互

沿用 Galley 质检面板的做法：`GalleyAnimReview` 返回 `ui.galley_anim`，页面脚本画出面板，内容包括每段视频的得分、失败项、接触表、预览动图。三个按钮：
- 「接受这段」：写入 `anim.json`，下游的导出节点接着运行；
- 「带意见重拍」：把勾选的修正语句写回「动作扩写」节点，然后排队运行；
- 「只重剪」：改剪辑参数，从第 10 个节点开始重跑，不花钱。

### 5.4 批量图（`anim_graph.py`）

```
对每个动作：
  expand ─▶ prepare ─▶ generate(n 段) ─▶ gates ─▶ qc_anim ─▶ route
                ▲                                              │
                └──── retake（带修正语句，次数 < 3 且预算够）◀───┤ 不合格
                                                               │ 合格，或重拍次数用完
                                                               ▼
                       matte ─▶ register ─▶ cut ─▶ finish ─▶ interrupt（等人接受）─▶ export
```

- 用 sqlite 存检查点，沿用 `image_graph.py` 的崩溃保护：已经下载到本地的视频不重复生成、不重复花钱；
- ComfyUI 的连线不能形成循环，但 LangGraph 可以。所以**重拍的循环放在批量里，编辑器只负责单次生成加手动审阅**。

---

## 6. 交接：Galley 出图 → 动画

两者在同一个仓库里，交接就是文件约定：
- 动画的输入：Galley 定稿 `<名>.png` 和 `<名>.json`（读取 id、风格卡、尺寸、出图记录）；
- 原画要求：纯色背景或透明背景、全身、朝向和动作清单一致。上游的经验是：原画在纯色底上抠图更稳，紫色系的角色不能用品红底；
- 动画的输出：`<名>.<动作>.anim/` 包，加 `anim.json` 记录（费用记进同一个账本，按标签前缀 `anim:` 统计）。

---

## 7. 计划

### 7.1 阶段

| 阶段 | 内容 | 完成标准 | 粗估 |
|---|---|---|---|
| **0 验证**（不写节点） | 到中转站官网找一个支持图生视频的模型，手动生成管亥的 attack 和 walk 视频；在 Mac 上用上游原版的命令行处理这两段视频（走“处理现成视频”的路线，不需要上游支持中转站）；测看图模型判断接触表的准确率 | 和 Galley 现在的序列帧并排比较，你觉得值得做；不值得就停在这里 | 1–2 天，费用几美元 |
| **1 重构** | 打标签 `v0.1-game-art`；第 3 节的 10 个提交，加迁移脚本 | 行为不变，三项检查全部通过 | 2–3 天 |
| **2 拷入算法** | 4.2 的第 1 步：HD、像素、hibit、pixel looks 原样拷入，上游测试在 Mac 上全部通过 | 测试通过；临时例外只限 `galley.anim` 和 `galley.image.pixel` | 2–3 天 |
| **3 改造算法** | 4.2 的第 2 步：改成库函数，补类型 | 去掉临时例外，三项检查零告警，上游测试仍然通过 | 6–9 天 |
| **4 最小可用** | 节点 1、2、4、6、8、9、10、11、13，工作流 `clip_to_anim` | 用外部生成的视频，做出能放进 Godot 的管亥攻击动作 | 3–4 天 |
| **5 生成和审阅** | 视频接口、节点 3、5、7、12，工作流 `loop_action` 和 `oneshot_action`、`recut`，命令行 `anim *` | 在编辑器里从定稿图一路做到导出，能重拍 | 4–5 天 |
| **6 批量和 agent** | `anim_graph.py`、节点 14、`cast_check`、CLAUDE.md 动画部分、`docs/guide/animation.md`；给《三国守御录》写迁移交接文档 | `galley batch start` 一次做完一个首领的 4 个动作；交接文档写好 | 3–4 天 |

像素和 hibit 后期在第 4 阶段的后期节点上开放。因为《三国守御录》用不上，它们的效果只靠上游测试和上游自带的示例素材来验证，等以后的项目真正用到时再做实际验收。

工作量按一个人、熟悉代码估算，只能当数量级参考。第 3 阶段最难估：它取决于上游代码离 mypy strict 有多远（上游大约 85% 的函数有返回类型标注）。

### 7.2 每个阶段都要做的事

- 三项检查零告警，不用 `# type: ignore` 或 `# noqa` 压告警（第 2 阶段的临时例外除外）；
- 新功能三处一起更新：`docs/guide/`、CLAUDE.md、`examples/`；
- 测试不调用云端，视频接口用假实现。e2e 测试由 `GALLEY_E2E=1` 开启。

### 7.3 顺手做的特效改进（和动画无关，第 1 阶段之后随时可以做）

逐帧看命中特效发现的问题，用便宜的办法就能明显改善：
- `sprite_sheet` 的清单项支持 `durations`（每帧单独设时长，比如峰值帧停 2 到 3 倍长、尾巴加速），导出到 `.frames.json`；
- 特效默认改成 8 帧（4×2）；
- 发光层（加法混合）、缩放缓动、余烬粒子交给 Godot 做，Galley 这边只要在 `.frames.json` 里标出峰值帧，供引擎对齐时机。

---

## 8. 风险

| 风险 | 影响 | 应对 |
|---|---|---|
| 上游只在 Windows 上测过 | macOS 上可能跑不通 | 第 0 步和第 2 步就能暴露出来 |
| 上游的抠图阈值只用一段黑描边卡通视频校准过 | 对你们的深褐描边 Q 版不一定合适 | 第 0 步用管亥实测；阈值可以改成按角色设定 |
| 还不确定中转站上哪个图生视频模型能画好 Q 版、能不能指定尾帧；中转站的模型列表不全 | 决定动画质量的上限 | 第 0 步到中转站官网找模型并实测；配置里手动声明模型；接口按协议抽象，换模型只改配置 |
| 像素和 hibit 后期这次没有真实项目验收 | 以后用的时候可能要返工 | 靠上游测试守住算法；以后第一个用到的项目做验收 |
| 重构期间《三国守御录》还在用旧版 | 那边跑不起来 | 打标签，那边固定用标签版本，等 Galley 完善后自己迁移 |
| 看图模型判断接触表的准确率 | 决定批量时的自动重拍靠不靠得住 | 5.1：准确率不够就只做提示，由人决定 |
| 一次性分叉，享受不到上游的修复 | 上游迭代快（两个月从 0.4 到 0.6） | 记清来源对照表，定期看上游的 CHANGELOG，有针对性地挑过来 |
| 重构的改名会影响《三国守御录》已有的预设和记录 | 迁移后那边要改不少文件 | 迁移脚本默认只预览；交接文档写清步骤；重构和动画分开提交，可以单独回退 |
| 视频费用 | 重拍多了会超预算 | 每次调用都记账，支持 `--dry-run` 和 `--max-cost`，批量设 `budget`，重拍次数有上限 |

---

## 9. 已确认的决定（2026-12-12）

| 问题 | 决定 |
|---|---|
| 命令名 | `galley` |
| 像素和 hibit 后期 | 保留。这次随动画一起拷入并开放在后期节点上；像素原画工具等有项目要用时再做（4.1.1） |
| 视频模型 | 需要时到中转站官网找一个支持的模型（模型列表接口返回的不全）；配置里手动声明（4.4） |
| 《三国守御录》的迁移 | Galley 功能完善后由那边自己做；Galley 提供迁移脚本和交接文档，重构前打标签供那边继续使用旧版（3.3） |

还没确认的只有一项：重构和动画分成两个阶段、两批提交（方案里是这样安排的，先重构）。

---

## 10. 实施记录

### 10.1 第 0 步验证（2026-12-12）

- **视频模型**：中转站的统一视频接口 `POST https://aihubmix.com/ai/v1/videos`（提交任务 → `GET /videos/<id>` 轮询 → `GET /videos/<id>/content` 下载），请求体 `model`、`prompt`、`duration`、`resolution`、`frame_images`（`first_frame` / `last_frame`，图片用 data: URL 直接放进去可以）。模型列表在 `https://aihubmix.com/api/v1/models?type=video`（37 个），各模型的参数在 `https://aihubmix.com/call/schema/models/<模型>/endpoints`。
- **实测 wan2.7-i2v**（720p、5 秒、首尾帧都是准备好的输入图）：攻击一段生成 280 秒，走路一段 63 秒；接口报的费用都是 0.705 美元（约 0.141 美元/秒）。
- **上游处理在 Mac 上跑通**：管亥的攻击 `register_clip qc` 通过 → 软边抠图 → 对位 → HD 后期（256 高）→ `retime --auto-oneshot`（150 帧剪成 8 帧 667 毫秒，打击点 250 毫秒）→ 打包 → 校验 15 项全过。人物、刀、头巾全程一致，刀从举起、劈出到收回，最后回到原画姿势——序列帧方案解决不了的三个问题（节奏、刀每帧换样、头巾每帧不同）都没有出现。走路的 `gait_loop` 要给源帧率 `--fps 30`，挑出 36–99 帧（约两个步幅），置信度低，要人看。
- **结论**：值得做，进入后面的阶段。

### 10.2 和方案不一样的地方

- `custom_nodes/` 下的链接叫 `galley_nodes` 不叫 `galley`：ComfyUI 按目录名把入口登记成模块，叫 `galley` 会遮住同名的核心包。
- 迁移脚本复制而不是移动 `~/.game_art`，旧版（标签 `v0.1-game-art`）还能接着用。
- 上游的 `forge_core.py` 拆成 `core/files.py`（原子写入、锁、JSON、哈希）和 `image/raster.py`（像素）；`forge_av.py` 放在 `anim/video.py`，ffmpeg 的查找单独放 `core/media.py`（音效也用）。
- 上游拿 jsonschema 对照自己的校验器的测试（`test_forge_schema`）没拷：Galley 不加 jsonschema 依赖。
- 剪辑（挑循环、调节奏）放在后期之后：上游打包时要求选帧是在同一组帧上做的（按哈希核对），所以先后期、再在后期的帧上剪。
- 命令行 `galley anim run` 读的是动作清单（`<清单.yaml> --item <id>`），不是编辑器预设：动画的处理链是纯库函数，命令行直接调用、不经过 ComfyUI，所以不需要编辑器格式的预设。选项存在动作目录的 `cli.json`，`recut`、`retake`、`accept`、`final` 读它。
- `galley anim recut` 的参数是 `--seconds`、`--hit`、`--hold`（方案里写的 `--mode`、`--duration` 不要了：循环还是单次由动作类型决定）。`galley anim accept` 没有 `--window`，挑循环的窗口由算法定，要改就换一段视频。
- 动画的批量没有单独的命令：`galley batch start/status/select/rerun/resume` 按清单里的 `kind: anim` 分派到 `batch/anim_graph.py`，状态的格式和出图批量一样（候选 = 每段视频，挑选 = 接受第几段）。
- 方案里的 14 个节点做了 14 个；「角色档案」的检查用的是上游 `register_clip profile` 的 `write_profile` / `validate_profile`，阵容图是自己画的（各动作第一帧按原大小、脚底对齐），没用上游面向多角色的 `lineup`。
- 初检没过的项要先换算成分类（`gates.CHECK_GATES`）再挑修正语句；第一版直接拿检查项去查，什么都查不到。

### 10.3 第 4–6 阶段的验证（2026-12-13）

- `clip_to_anim` 在 ComfyUI（临时开在 8199 端口）里用第 0 步的攻击视频跑通，93 秒，含 Godot 导出；只改剪辑参数（0.6 秒、打击点 0.35）重跑 3 秒，剪成 7 帧。
- `galley anim run` 从定稿图真实生成一段（0.846 美元）并处理到审阅：初检没过 `edge-key-purity`，看图质检挑出 3 条 must（方向不对、脸被挡、刀变细）。前两条属实，第三条不对。
- `galley anim retake --fix face-visible --fix visible-motion` 生成第二段（0.846 美元）：初检 1.0 分并被自动选用，脸露出来了；看图质检指出"劈了两刀""方向反了"，都属实。
- 结论（对应 5.1）：看图质检两段里 7 条问题 6 条属实，可以当提示；还不够稳，批量默认不按它自动重拍（`retake_on_qc: false`），只按数值初检重拍。
- 没验证的：Godot 编辑器里打开导出的 `.tres`；像素、hibit 后期的真实项目验收；wan2.7-i2v 以外的视频模型；动画批量的真实运行（只有替身测试）。
