<h1 align="center">Galley</h1>

<p align="center">
  <b>给游戏美术用的 AI 素材流水线</b>：ComfyUI 节点加命令行 <code>galley</code>
  <br>风格卡管画风，出图、质检、修图、定稿一条龙；定稿图再做成游戏动画；序列帧、无缝贴图、模板合成、短音效也在里面，每次调用都记账。
  <br><br><a href="#功能">功能</a> • <a href="#快速开始">快速开始</a> • <a href="#怎么用">怎么用</a> • <a href="#文档">文档</a> • <a href="#示例文件">示例文件</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/许可-MIT-blue" alt="MIT"></a> <img src="https://img.shields.io/badge/Python-3.12+-blue" alt="Python 3.12+"> <img src="https://img.shields.io/badge/ComfyUI-节点包-brightgreen" alt="ComfyUI 节点包">
</p>

<p align="center">
  <img src="examples/image/refs/warrior.png" width="150" alt="年轻武将">
  <img src="examples/image/refs/lady.png" width="150" alt="年轻女子">
  <img src="examples/image/refs/elder.png" width="150" alt="年长文官">
  <img src="examples/image/refs/soldier.png" width="150" alt="士兵">
  <img src="examples/image/refs/granary.png" width="150" alt="粮仓">
  <br><sub>同一张风格卡出的五张图，文件在 <code>examples/image/refs/</code>，描述在 <code>examples/image/briefs/demo.yaml</code></sub>
</p>

## 为什么做 Galley

用 AI 给游戏出图，出一张好看的不难，难的是出一整套：几十张图要是同一种画风；每张都要有人挑毛病、改、再挑，直到能定稿；定稿的人物还要动起来，动起来以后还得是同一个人；过了三个月还要能说清某张图是用什么描述、哪个模型、花了多少钱出的。

Galley 把这件事做成固定的流程：**风格卡**规定画风，**描述清单**写每张图要什么，出来的是带编号的**候选图**，质检列出问题，按问题修或重出，满意了再**定稿**；定稿图交给**图生视频**，再在本机抠图、对位、剪成循环或调好节奏、导出成引擎能直接用的动画包。名字取自印刷的"校样"（galley proof），就是定稿前拿来挑毛病的那一版。

```
风格卡 + 一句描述 ─▶ 扩写 ─▶ 出图 ─▶ 质检 ─┬─▶ 定稿 ─▶ 图生视频 ─▶ 抠图 · 对位 · 剪辑 · 后期 ─▶ 动画包
                                          └─▶ 修这张 / 带着意见重出 ─▶ 再质检
```

## 功能

- **画风统一**：一张风格卡加几张标准风格图管一整套素材；扩写、质检、修图都对照它。
- **一句话出图**：写一句中文描述，或从描述清单里选一项，扩写成完整的提示词再交给云端模型；参考图可以一起带上。
- **质检和修订**：看图模型给每张图打分、逐条列问题；勾选问题后在原图上修，或带着意见整张重出。主体大小由程序量，本机调整不花钱。
- **定稿图做成动画**：一句中文动作描述扩写成视频提示词，图生视频，本机软边抠图、对位锁脚底、挑循环或按打击点调节奏，HD、像素、hibit 三种后期，导出 PNG 图集、WebM、`animation.json` 和 Godot SpriteFrames。人物、兵器、服饰全程一致，这是"一张图画几格"的序列帧做不到的。
- **不止单张图**：序列帧（切帧、对齐、每帧时长）、无缝贴图、带字的模板合成、0.1–4 秒的短音效。
- **编辑器和命令行都能用**：美术在 ComfyUI 画布上一张一张做，每个节点都有中文说明；同一套流程可以用 `galley` 命令逐张跑或批量跑，也方便交给 AI 助手操作。
- **不绑定厂商**：厂商和模型名只写在配置文件里，任何 OpenAI 兼容接口都能用；出图、音效、视频都可以走同一家中转站，一个地址一把密钥。
- **每次调用都记账**：每张图、每条音效、每段视频都有记录：描述、提示词、模型、质检结果和费用；提交前可以先看估算、设上限，重新运行不会为已有的结果再付钱。

## 快速开始

**准备**：[ComfyUI Desktop](https://www.comfy.org/download)、[uv](https://docs.astral.sh/uv/)、一个 OpenAI 兼容接口的密钥（示例配置按 aihubmix 写）；出音效和做动画再装 ffmpeg（`brew install ffmpeg`）。

```bash
git clone https://github.com/huxiaohei/Galley.git && cd Galley && uv sync
mkdir -p ~/.galley && cp config/config.example.yaml ~/.galley/config.yaml   # 再把里面的 comfy_root 改成自己的 ComfyUI 目录
```

在 `~/.galley/.env` 里写上密钥和地址（`GALLEY_API_KEY=…`、`GALLEY_BASE_URL=https://aihubmix.com/v1`），然后：

```bash
uv run galley comfy install          # 把节点和工作流装进 ComfyUI，装完重启 ComfyUI
uv run galley config check           # 每一项都是 ✓ 才算装好
uv run galley comfy export-editor    # 生成编辑器里能打开的工作流
uv run galley run workflows/image/text_to_asset.json --set expand.brief=一座圆筒形的茅草顶小粮仓 --set gen.n=1
```

最后一条会出一张图（约 0.04 美元），结束时打印保存的位置。每一步的说明、出错时怎么办、从旧版 ComfyUI-GameArt 迁移，见 [上手](docs/guide/getting-started.md)。

## 怎么用

**在 ComfyUI 编辑器里**：左侧"工作流"的 `Galley/` 文件夹里有现成的工作流，分 `image`、`sound`、`anim` 三组，打开后先"另存为"再改。

- 出图最常用 `text_to_asset_qc`：拖入风格卡 → 写一句描述或从清单选一项 → 运行 →「质检结果」列出每张图的得分和问题 → 勾选后「修这张」或「采纳并重新生成」→「保存为定稿」。见 [出图指南](docs/guide/image.md)。
- 动画从 `loop_action`（待机、走、跑）或 `oneshot_action`（攻击、受击、倒地）开始：选定稿图和动作 → 运行 →「审阅」节点上看接触表和预览动图，接受、带意见重拍或只重剪 → 导出。手上已有视频就用 `clip_to_anim`。见 [动画指南](docs/guide/animation.md)。
- 全部工作流各自做什么，见 [工作流](docs/guide/workflows.md)。

**在命令行里**（命令在仓库根目录执行，前缀 `uv run`；出图要 ComfyUI 在后台开着，动画的命令不用）：

```bash
galley run workflows/image/text_to_asset.json --set expand.brief=<描述>   # 出一张
galley run --preset <预设.json> --item <id>                         # 按项目预设出清单里的一项
galley fix <候选图.png> --issue 2 --note "旗子改成草黄色"           # 在原图上修
galley final <候选图.png>                                          # 定稿
galley anim run examples/anim/briefs.yaml --item attack           # 定稿图做成一个动作
galley anim recut <动作目录> --seconds 0.6 --hit 0.35              # 重新剪辑，不花钱
galley anim final <动作目录> --godot                               # 导出动画包和 Godot 资源
galley batch start <清单.yaml>                                     # 批量出一整套（清单写 kind: anim 是一套动作）
```

所有命令都支持 `--json`；会花钱的命令可以先加 `--dry-run` 看估算，或用 `--max-cost` 设上限。完整的命令、参数和退出码见 [命令行指南](docs/guide/cli.md)。

## 文档

| 文档 | 内容 |
|---|---|
| [上手](docs/guide/getting-started.md) | 第一次装好、配好、出第一张图；从旧版迁移 |
| [工作流](docs/guide/workflows.md) | 每个工作流做什么、节点怎么连、默认设置、适合和不适合的场合 |
| [出图指南](docs/guide/image.md) | 风格卡、参考图、描述清单；质检和修图；保存和定稿；序列帧；模板合成 |
| [动画指南](docs/guide/animation.md) | 原画要求、动作清单、图生视频、审阅和重拍、后期、导出到引擎 |
| [音效指南](docs/guide/sound.md) | 出音效、本机修、定稿、费用和授权 |
| [命令行指南](docs/guide/cli.md) | 全部命令、按预设逐张出图和修图、批量、退出码 |
| [配置说明](docs/guide/config.md) | 服务商、模型组、单价 |
| [常见问题](docs/guide/faq.md) | 改了不生效、连不上云端、阴影和雾边等 |
| [CLAUDE.md](CLAUDE.md) | 实现原理、代码导读、扩展方法 |

## 示例文件

风格卡、描述清单、标准风格图和动画的两张原画取自三国题材塔防游戏《三国守御录》。

| 文件 | 是什么 |
|---|---|
| `config/config.example.yaml` | 配置示例，每项有注释，复制成 `~/.galley/config.yaml` |
| `examples/image/style_cards/sanguo_chibi.yaml` | 风格卡 |
| `examples/image/briefs/demo.yaml` | 描述清单（上面那五张图的描述） |
| `examples/image/briefs/sprite_demo.yaml` | 序列帧的描述清单（一个 8 帧特效、一个单位的走路） |
| `examples/image/refs/*.png` | 五张标准风格图 |
| `examples/image/layouts/demo_tile.yaml` | 模板合成的版式 |
| `examples/anim/briefs.yaml`、`examples/anim/masters/` | 动作清单（管亥的待机、走、攻击、倒地）和两张原画 |
| `examples/sound/briefs.yaml`、`examples/sound/style_card.yaml` | 音效的描述清单和风格卡 |
| `examples/batch/smoke.yaml`、`examples/batch/anim_smoke.yaml` | 批量清单：出图的一套、一个角色的一套动作 |

## 开发

提交前三项检查必须全部通过：

```bash
uv run pytest -q -W error && uv run mypy && uv run ruff check
```

## 许可

代码以 [MIT 协议](LICENSE)发布。动画算法改编自 [agent-sprite-forge](https://github.com/0x0funky/agent-sprite-forge)（MIT），见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。`examples/` 下的风格卡、描述和图片取自《三国守御录》项目，随仓库一起提供，用来演示。
