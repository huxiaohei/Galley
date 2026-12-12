<h1 align="center">Galley</h1>

<p align="center">
  <b>给游戏美术用的 AI 出图流水线</b>：ComfyUI 自定义节点加命令行 <code>ga</code>
  <br>风格卡约束画风，提示词扩写、云端出图、自动质检、修图、定稿一条龙，支持序列帧、无缝贴图、模板合成和短音效，每次调用都记账。
  <br><br><a href="#功能">功能</a> • <a href="#快速开始">快速开始</a> • <a href="#怎么用">怎么用</a> • <a href="#文档">文档</a> • <a href="#示例文件">示例文件</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/许可-MIT-blue" alt="MIT"></a> <img src="https://img.shields.io/badge/Python-3.11+-blue" alt="Python 3.11+"> <img src="https://img.shields.io/badge/ComfyUI-节点包-brightgreen" alt="ComfyUI 节点包">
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

用 AI 给游戏出图，出一张好看的不难，难的是出一整套：几十张图要是同一种画风；每张都要有人挑毛病、改、再挑，直到能定稿；过了三个月还要能说清某张图是用什么描述、哪个模型、花了多少钱出的。

Galley 把这件事做成一条固定的流程：**风格卡**规定画风，**描述清单**写每张图要什么，出来的是带编号的**候选图**，质检列出问题，按问题修或重出，满意了再**定稿**。名字取自印刷的"校样"（galley proof），就是定稿前拿来挑毛病的那一版。

```
风格卡 + 一句描述 ─▶ 提示词扩写 ─▶ 云端出图 ─▶ 自动质检 ─┬─▶ 定稿
                                                     └─▶ 修这张 / 带着意见重出 ─▶ 再质检
```

## 功能

- **画风统一**：一张风格卡加几张标准风格图管一整套素材；扩写、质检、修图都对照它。
- **一句话出图**：写一句中文描述，或从描述清单里选一项，扩写成完整的提示词再交给云端模型出图；参考图可以一起带上。
- **质检和修订**：看图模型给每张图打分、逐条列问题；勾选问题后在原图上修，或带着意见整张重出。主体大小由程序量，本机调整不花钱。
- **不止单张图**：序列帧（切帧、对齐、预览动图）、无缝贴图、带字的模板合成、0.1–4 秒的短音效。
- **编辑器和命令行都能用**：美术在 ComfyUI 画布上一张一张做，每个节点的参数带中文说明；同一套流程可以用 `ga` 命令逐张跑或批量跑，也方便交给 AI 助手操作。
- **不绑定厂商**：厂商和模型名只写在配置文件里，任何 OpenAI 兼容接口都能用，另外支持 Gemini 原生出图接口；音效也走同一家中转站，不用另开账号。
- **每次调用都记账**：每张图、每条音效旁边有一份同名 `.json`，记录描述、提示词、模型、质检结果和估算费用；账本按任务汇总花费，提交前可以先看估算、设上限。

## 快速开始

第一次在一台新机器上用，按下面 8 步走，大约 10 分钟。

**准备：** 装好 [ComfyUI Desktop](https://www.comfy.org/download) 并能正常打开；装好 [uv](https://docs.astral.sh/uv/)；有一个 OpenAI 兼容接口的密钥（示例配置按 aihubmix 写，换成别家只改配置）。要出音效的话再装 ffmpeg（`brew install ffmpeg`）。

1. 拿到本仓库，进入目录，安装依赖：

   ```bash
   git clone https://github.com/huxiaohei/Galley.git
   cd Galley
   uv sync
   ```

2. 复制示例配置：

   ```bash
   mkdir -p ~/.game_art && cp config/config.example.yaml ~/.game_art/config.yaml
   ```

3. **改 `~/.game_art/config.yaml` 里的 `comfy_root`**，写成你机器上 ComfyUI 的目录（里面有 `custom_nodes/` 和 `main.py` 的那一层）。不改的话第 5 步会报"ComfyUI 根目录不存在"。

4. 新建 `~/.game_art/.env`，写入自己的密钥和接口地址（不要提交、不要发给别人）：

   ```
   COMFYUI_LLM_BASE_KEY=sk-...
   COMFYUI_LLM_BASE_URL=https://aihubmix.com/v1
   ```

5. 把节点和工作流装进 ComfyUI，然后**重启 ComfyUI**：

   ```bash
   uv run ga comfy install
   ```

6. 保持 ComfyUI 开着，检查一遍。四项都是 ✓ 才算装好，有 ✗ 时按输出里的修复建议处理：

   ```bash
   uv run ga config check
   ```

7. 生成编辑器能打开的工作流（同样要 ComfyUI 开着），生成后左侧"工作流"里才会有 `Galley/` 下的内容：

   ```bash
   uv run ga comfy export-editor
   ```

8. 出第一张图（会调用云端模型，按示例配置约 0.04 美元）：

   ```bash
   uv run ga run workflows/image/text_to_asset.json --set expand.brief=一座圆筒形的茅草顶小粮仓 --set gen.n=1
   ```

   命令结束时会打印图片保存的位置。也可以在 ComfyUI 编辑器左侧"工作流"里打开 `Galley/text_to_asset`，填好"提示词扩写 · expand"节点的 `brief` 后点运行。

## 怎么用

**在 ComfyUI 编辑器里**：左侧"工作流"的 `Galley/` 文件夹里有现成的工作流，打开后先"另存为"再改。

自带 8 个工作流：出图（带或不带质检）、照参考图改图、风格样张、无缝贴图、模板合成、序列帧、短音效，逐个的介绍见 [工作流](docs/guide/workflows.md)。

以最常用的 `text_to_asset_qc` 为例：把风格卡拖到「风格卡」节点 → 在「提示词扩写」里写一句描述，或从描述清单里选一项 → 运行 →「质检结果」节点列出每张图的得分和问题 → 勾选问题后点「修这张」或「采纳并重新生成」→ 满意了点「保存为定稿」。每个节点的详细说明见 [编辑器指南](docs/guide/editor.md)。

**在命令行里**：不开编辑器的窗口也能做同样的事（ComfyUI 要在后台开着）。命令在仓库根目录执行，前缀 `uv run`。

```bash
ga run workflows/image/text_to_asset.json --set expand.brief=<描述>      # 出一张
ga run --preset <预设.json> --item <id>                            # 按项目预设出清单里的一项
ga fix   <候选图.png> --issue 2 --note "旗子改成草黄色"             # 在原图上修
ga regen <候选图.png> --issue 1                                    # 带着意见整张重出
ga final <候选图.png>                                              # 定稿
ga batch start <清单.yaml>                                         # 批量出一整套
```

预设就是在编辑器里搭好、存进游戏项目的工作流。所有命令都支持 `--json`；会花钱的命令可以先加 `--dry-run` 看估算，或用 `--max-cost` 设上限。完整的命令、参数和退出码见 [命令行指南](docs/guide/cli.md)。

## 文档

| 文档 | 内容 |
|---|---|
| [工作流](docs/guide/workflows.md) | 8 个工作流各自做什么、节点怎么连、默认设置、适合和不适合的场合 |
| [编辑器指南](docs/guide/editor.md) | 风格卡、参考图、描述清单的写法；质检和修图；保存和定稿；序列帧；模板合成 |
| [命令行指南](docs/guide/cli.md) | 全部命令、按预设逐张出图和修图、批量、退出码 |
| [音效指南](docs/guide/sound.md) | 准备工作、出音效、本机修、定稿、费用和授权 |
| [配置说明](docs/guide/config.md) | 服务商、模型组、单价 |
| [常见问题](docs/guide/faq.md) | 改了不生效、连不上云端、阴影和雾边等 |
| [CLAUDE.md](CLAUDE.md) | 实现原理、代码导读、扩展方法 |

## 示例文件

风格卡、描述清单和标准风格图是配套的一组，取自三国题材塔防游戏《三国守御录》：用这张风格卡加清单里的描述，出的就是那五张图。

| 文件 | 是什么 | 用在哪 |
|---|---|---|
| `config/config.example.yaml` | 配置示例，每项有注释 | 复制成 `~/.game_art/config.yaml` |
| `examples/image/style_cards/sanguo_chibi.yaml` | 风格卡 | 「风格卡」节点 |
| `examples/image/briefs/demo.yaml` | 描述清单 | 「提示词扩写」节点的 `briefs_path` |
| `examples/image/briefs/sprite_demo.yaml` | 序列帧的描述清单（一个特效、一个单位的走路） | `sprite_sheet` 工作流里「提示词扩写」节点的 `briefs_path` |
| `examples/image/refs/*.png` | 五张标准风格图 | 「参考图」节点 |
| `examples/sound/briefs.yaml` | 音效的描述清单（弓出手、弓命中、法命中、阵命中） | `sound_effect` 工作流里「提示词扩写」节点的 `briefs_path` |
| `examples/sound/style_card.yaml` | 音效的风格卡（整体音色要求） | `sound_effect` 工作流的「风格卡」节点 |
| `examples/image/layouts/demo_tile.yaml` | 合成版式 | 「模板合成」节点 |
| `examples/batch/smoke.yaml` | 批量清单 | `ga batch start` |

## 开发

包名 `game_art` 和命令 `ga` 是改名前留下的，没有跟着换。提交前三项检查必须全部通过：

```bash
uv run pytest -q -W error && uv run mypy && uv run ruff check
```

## 许可

代码以 [MIT 协议](LICENSE)发布。`examples/` 下的风格卡、描述和图片取自《三国守御录》项目，随仓库一起提供，用来演示。
