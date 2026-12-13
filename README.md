<h1 align="center">Galley</h1>

<p align="center">
  <b>能出图，也能出动画。</b>
  <br />
  一句话出一套画风统一的游戏素材，定稿图再做成能进引擎的动画。
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/许可-MIT-blue" alt="MIT" /></a>
  <img src="https://img.shields.io/badge/Python-3.12+-blue" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/ComfyUI-节点包-brightgreen" alt="ComfyUI 节点包" />
  <img src="https://img.shields.io/badge/导出-Godot_4-478cbf" alt="导出 Godot 4" />
</p>

<p align="center">
  <img src="docs/assets/readme/cast.gif" alt="Galley 出的角色动起来" width="860" />
  <br />
  <sub>图和动画都由 Galley 生成，未经手工修改</sub>
</p>

<p align="center">
  <a href="#出图">出图</a> ·
  <a href="#动画">动画</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#文档">文档</a>
</p>

<table>
  <tr>
    <td align="center" width="30%">
      <img src="docs/assets/readme/guanhai_master.png" alt="定稿图" width="220" />
      <br /><b>定稿图</b>
      <br /><sub>一句描述 + 风格卡</sub>
    </td>
    <td align="center" width="70%">
      <img src="docs/assets/readme/guanhai_set.gif" alt="待机、走路、攻击、倒地" width="600" />
      <br /><b>一整套动作</b>
      <br /><sub>待机 · 走路 · 攻击 · 倒地</sub>
    </td>
  </tr>
</table>

## 出图

<p align="center">
  <img src="docs/assets/readme/style_set.png" alt="同一张风格卡出的五张图" width="860" />
  <br />
  <sub>同一张风格卡，五句描述</sub>
</p>

**风格卡**管画风，**描述清单**写每张要什么。一句话扩写成提示词再出图，看图模型逐条挑问题，在原图上修或带着意见重出，满意了再定稿。每张图都记下描述、模型、质检结果和花费。

还能出：序列帧特效 · 无缝贴图 · 带字的模板合成 · 短音效

## 动画

<div align="center">
<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/readme/sheet_walk.gif" alt="序列帧走路" width="400" />
      <br /><b>一张图画 6 格</b>
      <br /><sub>每格单独画：刀、头巾、腰带每帧都在变</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/readme/video_walk.gif" alt="图生视频走路" width="400" />
      <br /><b>图生视频</b>
      <br /><sub>一段连续的动作：始终是同一个人</sub>
    </td>
  </tr>
</table>
</div>

定稿图 → 图生视频 → 本机抠图、对位、剪成循环或按打击点调节奏 → 导出 PNG 图集、WebM、Godot SpriteFrames。
每段视频自动初检并看图质检，没过的项换成修正语句（"别转身""只劈一刀"）重拍；用哪一段由人定。

| 实测 · wan2.7-i2v | |
|---|---:|
| 一段 6 秒视频 | 0.85 美元 |
| 视频 → 动画包 | 约 90 秒，本机 |
| 改时长、打击点后重做 | 约 3 秒，不花钱 |

## 快速开始

需要 [ComfyUI Desktop](https://www.comfy.org/download)、[uv](https://docs.astral.sh/uv/)、ffmpeg，以及一个 OpenAI 兼容接口的密钥（示例按 aihubmix 写）。

```bash
git clone https://github.com/huxiaohei/Galley.git && cd Galley && uv sync
mkdir -p ~/.galley && cp config/config.example.yaml ~/.galley/config.yaml   # 改里面的 comfy_root
```

在 `~/.galley/.env` 里写上 `GALLEY_API_KEY=<你的密钥>` 和 `GALLEY_BASE_URL=https://aihubmix.com/v1`，然后：

```bash
uv run galley comfy install        # 装进 ComfyUI，然后彻底退出 ComfyUI Desktop 再打开
uv run galley config check         # 全是 ✓ 就装好了
uv run galley comfy export-editor  # 编辑器左侧出现 Galley/ 工作流
```

出一张图（约 0.04 美元），做一个动作（先看估算，一段视频约 0.85 美元）：

```bash
uv run galley run workflows/image/text_to_asset.json --set expand.brief=一座茅草顶小粮仓 --set gen.n=1
uv run galley anim run examples/anim/briefs.yaml --item attack --dry-run
```

编辑器里从 `Galley/image/text_to_asset_qc` 和 `Galley/anim/oneshot_action` 开始。详细步骤见 [上手](docs/guide/getting-started.md)。

## 文档

| 文档 | 内容 |
|---|---|
| [上手](docs/guide/getting-started.md) | 安装、配置、第一张图 |
| [出图](docs/guide/image.md) · [动画](docs/guide/animation.md) · [音效](docs/guide/sound.md) | 各领域的完整用法 |
| [工作流](docs/guide/workflows.md) · [命令行](docs/guide/cli.md) · [配置](docs/guide/config.md) | 参考 |
| [常见问题](docs/guide/faq.md) | 不生效、连不上、雾边等 |
| [CLAUDE.md](CLAUDE.md) | 实现原理、代码导读、扩展方法 |

<details>
<summary><b>示例文件</b></summary>

| 文件 | 是什么 |
|---|---|
| `config/config.example.yaml` | 配置示例，复制成 `~/.galley/config.yaml` |
| `examples/image/style_cards/sanguo_chibi.yaml` | 风格卡 |
| `examples/image/briefs/demo.yaml`、`sprite_demo.yaml` | 描述清单：上面五张图；一个特效和一个走路的序列帧 |
| `examples/image/refs/*.png` | 五张标准风格图 |
| `examples/image/layouts/demo_tile.yaml` | 模板合成的版式 |
| `examples/anim/briefs.yaml`、`masters/` | 动作清单和两张原画 |
| `examples/sound/briefs.yaml`、`style_card.yaml` | 音效的描述清单和风格卡 |
| `examples/batch/smoke.yaml`、`anim_smoke.yaml` | 批量清单：一套图、一个角色的一套动作 |

</details>

## 许可

[MIT](LICENSE)。动画算法改编自 [agent-sprite-forge](https://github.com/0x0funky/agent-sprite-forge)（MIT），见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。示例和演示素材仅用于演示。

<sub>开发：提交前 `uv run pytest -q -W error && uv run mypy && uv run ruff check` 全部通过。</sub>
