<h1 align="center">Galley</h1>

<p align="center">
  <b>能出图，也能出动画：一句话出一套画风统一的游戏素材，定稿图再做成能进引擎的动画。</b>
  <br>给游戏美术用的 AI 素材流水线：ComfyUI 节点加命令行 <code>galley</code>。
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/许可-MIT-blue" alt="MIT"></a> <img src="https://img.shields.io/badge/Python-3.12+-blue" alt="Python 3.12+"> <img src="https://img.shields.io/badge/ComfyUI-节点包-brightgreen" alt="ComfyUI 节点包"> <img src="https://img.shields.io/badge/导出-Godot_4-478cbf" alt="导出 Godot 4">
</p>

<p align="center">
  <img src="docs/assets/readme/cast.gif" alt="Galley 出的角色在场上动起来" width="860" />
  <br />
  <em>图和动画都是 Galley 出的，没有手工修过：黄巾刀兵（走路、砍）和首领管亥（走路、劈）。每个动作是一段 6 秒的图生视频剪出来的。</em>
</p>

## 一句话 → 定稿图 → 一整套动作

<table>
  <tr>
    <td align="center" width="30%">
      <img src="docs/assets/readme/guanhai_master.png" alt="管亥的定稿图" width="240" />
      <br />
      <strong>1. 出图、质检、定稿</strong>
      <br />
      <sub>一句中文描述 + 风格卡，看图模型逐条挑问题，修到满意再定稿</sub>
    </td>
    <td align="center" width="70%">
      <img src="docs/assets/readme/guanhai_set.gif" alt="管亥的待机、走路、攻击、倒地" width="600" />
      <br />
      <strong>2. 定稿图做成动画</strong>
      <br />
      <sub>待机 · 走路 · 攻击 · 倒地：图生视频，本机抠图、对位、剪辑，导出 PNG 图集、WebM 和 Godot SpriteFrames</sub>
    </td>
  </tr>
</table>

<p align="center">
  <a href="#出图一套画风统一的素材">出图</a> ·
  <a href="#动画动起来还是同一个人">动画</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#文档">文档</a> ·
  <a href="#示例文件">示例文件</a>
</p>

## 出图：一套画风统一的素材

<p align="center">
  <img src="docs/assets/readme/style_set.png" alt="同一张风格卡出的五张图" width="860" />
  <br />
  <em>同一张风格卡出的五张图。描述在 <code>examples/image/briefs/demo.yaml</code>，每张一句话。</em>
</p>

一张**风格卡**管画风，**描述清单**写每张图要什么。一句话交给模型扩写成完整的提示词再出图；看图模型给每张图打分、逐条列出问题，勾选问题在原图上修，或带着意见整张重出，满意了再定稿。每张图旁边都有一份记录：描述、提示词、模型、质检结果、花了多少钱。

```
风格卡 + 一句描述 ─▶ 扩写 ─▶ 出图 ─▶ 质检 ─┬─▶ 定稿
                                          └─▶ 修这张 / 带着意见重出 ─▶ 再质检
```

同一条线上还有：序列帧（命中、炸开这类短特效）、无缝贴图、带字的模板合成、0.1–4 秒的短音效。见 [出图指南](docs/guide/image.md)、[音效指南](docs/guide/sound.md)。

## 动画：动起来还是同一个人

<table>
  <tr>
    <th width="50%">一张图里画 6 格（序列帧）</th>
    <th width="50%">图生视频（动画）</th>
  </tr>
  <tr>
    <td align="center"><img src="docs/assets/readme/sheet_walk.gif" alt="序列帧走路" width="300" /></td>
    <td align="center"><img src="docs/assets/readme/video_walk.gif" alt="图生视频走路" width="300" /></td>
  </tr>
  <tr>
    <td>每格是模型单独想象的姿势：刀每帧换位置，头巾的结、表情每帧略有不同，腰带的颜色和原画都不一样；6 帧，步子一顿一顿的</td>
    <td>一段连续的动作：人物、头巾、腰带全程一致，刀跟着手连续地动；挑出首尾接得上的 25 帧做循环</td>
  </tr>
</table>

定稿图交给图生视频拍一段几秒的视频，后面全在本机做：软边抠图、对齐到原画、锁脚底，循环动作挑一段首尾接得上的，单次动作按打击点调节奏，再做后期（HD、像素、hibit 三种），导出 PNG 图集、带透明的 WebM、`animation.json` 和 Godot 4 的 SpriteFrames。

每段视频先过数值初检（背景、边缘、身份、出画……），再由看图模型对着原画看一遍接触表；没过的项换算成**修正语句**（"别转身""露出脸""只劈一刀"），带上再拍一段。接受哪一段由人定。

| 2026-12-13 实测（wan2.7-i2v，经 aihubmix） | |
|---|---:|
| 一段 6 秒 720p 视频 | 0.85 美元 |
| 拍完到出动画包（抠图、对位、后期、剪辑、导出） | 约 90 秒，本机 |
| 只改剪辑参数重做（时长、打击点、后期） | 约 3 秒，不花钱 |
| 管亥的攻击：150 帧视频 → 成品 | 7 帧，583 毫秒 |
| 这页上的 6 个动作 | 拍了 7 段：刀兵走路的第一段步子太小、找不到循环，带修正语句重拍了一次 |

见 [动画指南](docs/guide/animation.md)。动画算法改编自 [agent-sprite-forge](https://github.com/0x0funky/agent-sprite-forge)。

## 快速开始

**1. 安装。** 要 [ComfyUI Desktop](https://www.comfy.org/download)、[uv](https://docs.astral.sh/uv/)、一个 OpenAI 兼容接口的密钥（示例配置按 aihubmix 写）；出音效、做动画再装 ffmpeg（`brew install ffmpeg`）。

```bash
git clone https://github.com/huxiaohei/Galley.git && cd Galley && uv sync
mkdir -p ~/.galley && cp config/config.example.yaml ~/.galley/config.yaml   # 把里面的 comfy_root 改成自己的 ComfyUI 目录
```

在 `~/.galley/.env` 里写上 `GALLEY_API_KEY=…` 和 `GALLEY_BASE_URL=https://aihubmix.com/v1`。

**2. 装进 ComfyUI。**

```bash
uv run galley comfy install          # 装好后彻底退出 ComfyUI Desktop 再打开（只关窗口不算）
uv run galley config check           # 每一项都是 ✓ 才算装好
uv run galley comfy export-editor    # 编辑器左侧"工作流"里出现 Galley/
```

**3. 出一张图**（约 0.04 美元）：

```bash
uv run galley run workflows/image/text_to_asset.json --set expand.brief=一座圆筒形的茅草顶小粮仓 --set gen.n=1
```

**4. 做一个动作**（一段视频约 0.85 美元，先 `--dry-run` 看估算）：

```bash
uv run galley anim run examples/anim/briefs.yaml --item attack --dry-run
uv run galley anim run examples/anim/briefs.yaml --item attack
```

编辑器里对应的是 `Galley/image/text_to_asset_qc` 和 `Galley/anim/oneshot_action`。每一步的说明和出错时怎么办见 [上手](docs/guide/getting-started.md)。

## 文档

| 文档 | 内容 |
|---|---|
| [上手](docs/guide/getting-started.md) | 第一次装好、配好、出第一张图；从旧版迁移 |
| [工作流](docs/guide/workflows.md) | 每个工作流做什么、节点怎么连、默认设置 |
| [出图指南](docs/guide/image.md) | 风格卡、参考图、描述清单；质检和修图；定稿；序列帧；模板合成 |
| [动画指南](docs/guide/animation.md) | 原画要求、动作清单、图生视频、审阅和重拍、后期、导出到引擎 |
| [音效指南](docs/guide/sound.md) | 出音效、本机修、定稿、费用和授权 |
| [命令行指南](docs/guide/cli.md) | 全部命令、按预设逐张出图和修图、批量、退出码 |
| [配置说明](docs/guide/config.md) | 服务商、模型组、单价、视频模型 |
| [常见问题](docs/guide/faq.md) | 改了不生效、连不上云端、阴影和雾边等 |
| [CLAUDE.md](CLAUDE.md) | 实现原理、代码导读、扩展方法；交给 AI 助手操作时的约定 |

## 示例文件

风格卡、描述清单、标准风格图和两张原画取自三国题材塔防游戏《三国守御录》。

| 文件 | 是什么 |
|---|---|
| `config/config.example.yaml` | 配置示例，每项有注释，复制成 `~/.galley/config.yaml` |
| `examples/image/style_cards/sanguo_chibi.yaml` | 风格卡 |
| `examples/image/briefs/demo.yaml`、`sprite_demo.yaml` | 描述清单：上面那五张图；一个 8 帧特效和一个走路的序列帧 |
| `examples/image/refs/*.png` | 五张标准风格图 |
| `examples/image/layouts/demo_tile.yaml` | 模板合成的版式 |
| `examples/anim/briefs.yaml`、`examples/anim/masters/` | 动作清单（管亥的待机、走、攻击、倒地）和两张原画 |
| `examples/sound/briefs.yaml`、`examples/sound/style_card.yaml` | 音效的描述清单和风格卡 |
| `examples/batch/smoke.yaml`、`anim_smoke.yaml` | 批量清单：出图的一套、一个角色的一套动作 |

## 开发

提交前三项检查必须全部通过：

```bash
uv run pytest -q -W error && uv run mypy && uv run ruff check
```

## 许可

代码以 [MIT 协议](LICENSE)发布。动画算法改编自 [agent-sprite-forge](https://github.com/0x0funky/agent-sprite-forge)（MIT），见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。`examples/` 和 `docs/assets/` 下的风格卡、描述、图片和动画取自或出自《三国守御录》项目，随仓库一起提供，用来演示。
