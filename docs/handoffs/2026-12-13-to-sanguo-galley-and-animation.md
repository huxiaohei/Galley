# 交接：Galley 改名重构完成，新增"定稿图做成动画"

> 2026-12-13，Galley 给《三国守御录》项目。
> 对应设计：`docs/design/2026-12-12-restructure-and-animation.md`。
> 按约定，迁移由你们自己做：Galley 这边只提供迁移脚本和这份说明，没有改你们仓库里的任何文件。

## 先说结论

- **Galley 里所有旧名字都换掉了，而且不留别名**：命令 `ga` → `galley`，配置目录 `~/.game_art` → `~/.galley`，节点 `GA…` → `Galley…`。你们现在的预设、配置在新版里**直接用不了**，要先跑一次迁移脚本（第 2 节）。
- **还没准备好迁移，就先固定在旧版**：Galley 在重构前打了标签 `v0.1-game-art`，用法见第 1 节。
- **新功能**：
  - 定稿的角色图可以做成游戏动画（待机、走、攻击、倒地……），人物、兵器全程一致，能导出给 Godot（第 3 节）。
  - 序列帧支持每帧单独的时长和"最强帧"标记，示例的命中特效改成了 8 帧（第 4 节）。
- **没验证过的**：
  - Godot 资源没在 Godot 编辑器里实际打开过；
  - 动画只用管亥的攻击实测过两段视频；
  - 你们的预设经迁移脚本转换后能不能直接跑，Galley 这边没有你们的仓库，没法试。

## 1. 暂时不迁移：固定用旧版

在 Galley 仓库旁边另开一个检出目录，指向旧版标签：

```bash
cd ../Galley
git worktree add ../Galley-v0.1 v0.1-game-art
cd ../Galley-v0.1 && uv sync
```

之后在 `../Galley-v0.1` 下照旧用 `uv run ga …`，配置目录还是 `~/.game_art/`。ComfyUI 里的节点链接也要指回旧版：在旧版目录下运行 `uv run ga comfy install`，然后重启 ComfyUI。

新版和旧版的配置目录、节点名字都不一样，配置可以并存。两套节点理论上也能同时装进 ComfyUI，但没试过；稳妥起见一次只装一套，换的时候在对应目录下重新 `comfy install` 并重启 ComfyUI。

## 2. 迁移到新版

**按这个顺序做：**

1. **更新 Galley**：`cd ../Galley && git pull && uv sync`。
2. **先预览**，脚本只看不改：

   ```bash
   python tools/migrate_from_game_art.py --project ../三国守御录
   ```

   它会列出三类改动：
   - `~/.game_art/` 下的文件**复制**到 `~/.galley/`，旧目录原样留着，旧版还能用；
   - `config.yaml` 里的环境变量名、`data_dir` 跟着改；
   - `.env` 只改变量名，`COMFYUI_LLM_BASE_KEY` → `GALLEY_API_KEY`、`COMFYUI_LLM_BASE_URL` → `GALLEY_BASE_URL`，不读出、不打印密钥的值。
   - 你们项目里 `.json`、`.yaml` 中的旧名字：
     - 节点类 `GA*` → `Galley*`；
     - 数据类型 `GA_*` → `GALLEY_*`；
     - 页面字段 `ga_*` → `galley_*`；
     - 临时目录名；
     - `@repo/examples/...` 搬家后的路径。
3. 看过没问题再加 `--apply` 真改。改之前原文件备份在 `<项目>/_migrate_backup_<时间>/`。
4. **装节点**：`uv run galley comfy install`。它会去掉 ComfyUI 里旧的 `game_art_nodes` 链接和侧边栏的旧文件夹，装上新的 `galley_nodes`。然后**重启 ComfyUI**。
5. `uv run galley comfy export-editor`，再 `uv run galley config check`，每项都是 ✓。
6. 用迁移后的预设各出一张试试：
   - 塔：`uv run galley run --preset art/common/workflows/tower.json --item archer_lv1 --max-cost 0.2`；
   - 音效：`… --preset art/common/workflows/sfx.json --item hit_1`；
   - 序列帧：用你们的序列帧预设出一条。

   都通了再提交你们仓库里被脚本改动的文件。

**名字对照**（脚本会改的就是这些）：

| 以前 | 现在 |
|---|---|
| 命令 `ga` | `galley` |
| `~/.game_art/` | `~/.galley/` |
| `COMFYUI_LLM_BASE_KEY` / `COMFYUI_LLM_BASE_URL` | `GALLEY_API_KEY` / `GALLEY_BASE_URL` |
| 节点 `GACloudGenerate` 等 | `GalleyCloudGenerate` 等 |
| 数据类型 `GA_STYLE` `GA_REFS` `GA_META` | `GALLEY_STYLE` `GALLEY_REFS` `GALLEY_META` |
| 后台接口 `/game_art/…` | `/galley/…` |
| `workflows/*.json` | `workflows/image/`、`workflows/sound/`、`workflows/anim/` 下 |
| `examples/style_cards/` 等 | `examples/image/style_cards/` 等 |

候选图、定稿旁边的 `.json` 记录里如果写着旧的工具名或临时目录，脚本也会一起改；里面的描述、提示词、质检结果不动。

**出问题时**：把完整的错误信息贴过来，不要自己改 Galley 的代码。迁移之后想退回旧版，用第 1 节的办法；脚本的备份在 `_migrate_backup_<时间>/`。

## 3. 新功能：定稿图做成动画

序列帧（一张图里画几格）做角色动作时，每格是模型单独想象的姿势，走路节奏不对、刀每帧换位置、头巾和表情每帧略有不同。现在可以改成：
1. 定稿图交给**图生视频**拍一段几秒的视频；
2. 本机抠图、对位、剪成循环或调好节奏、做后期；
3. 导出 PNG 图集、带透明的 WebM、`animation.json`，以及 Godot 4 的 SpriteFrames。

**你们要加的配置**（照抄 Galley 的 `config/config.example.yaml`）：

```yaml
providers:
  aihubmix:
    video_models: ["wan2.7-i2v"]          # 加在原来那一家下面
profiles:
  video:
    - {provider: aihubmix, model: wan2.7-i2v, params: {resolution: 720p}}
pricing:
  "aihubmix:wan2.7-i2v": {per_second: 0.141}
```

还要 ffmpeg 带 VP9 和 libx264（Homebrew 装的默认就有），`galley config check` 里「动画的 ffmpeg」一行会检查。

**怎么用**：
1. 给每个角色写一份动作清单，照 `examples/anim/briefs.yaml`：角色名、定稿图、每个动作一行描述。示例就是管亥。
2. 选一种方式跑：
   - 编辑器里用 `Galley/anim/` 下的 `loop_action`、`oneshot_action`；
   - 命令行 `galley anim run <清单> --item attack`；
   - 一个角色几个动作一起做，用 `kind: anim` 的批量清单（`examples/batch/anim_smoke.yaml`）。

详细的步骤、审阅面板上的按钮、每个参数，见 Galley 的 `docs/guide/animation.md`。

**费用和实测**（2026-12-13，管亥的攻击）：
- 一段 6 秒的视频约 0.85 美元；
- 处理一个动作约一分半钟；
- 第一段劈的方向不对、举刀时脸被挡住，带两条修正语句重拍后脸露出来了，但还是劈了两刀、方向反了。

所以一个动作可能要拍两三段才满意，预算按每个动作 2–3 美元估比较稳。看图质检会挑问题，但也会看错，接不接受由人定。

**还不适合的**：
- Godot 资源没在 Godot 里实际打开验证过，第一次用请先打开看看，有问题把报错贴过来；
- 像素风和 hibit 风的后期没在真实项目里验收过；
- 命中火花这类一闪而过的小特效，仍然用序列帧更便宜。

## 4. 序列帧的改动

- 清单项可以写 `durations`：每帧多少毫秒，条数等于格数；不写时按 `fps` 一样长。
- 还可以写 `peak`：第几帧最强，从 1 数。
- 定稿的 `.frames.json` 里多了 `durations_ms` 和 `peak`，给引擎对齐命中时机用。
- 示例的 `hit_arrow` 改成 4×2 共 8 帧，峰值帧停得更久。
- 你们已有的序列帧清单不写这两项照样能用。
- 节点上多了两个可选输入，排在最后，旧预设存的控件值不会错位。

## 5. 你们要做的

1. 决定什么时候迁移；迁移前固定用 `v0.1-game-art`（第 1 节）。
2. 迁移时按第 2 节的顺序做，结果（通了，或完整的错误信息）告诉 Galley。
3. 想试动画的话，先在配置里加视频模型（第 3 节），挑一个角色的一个动作试，`--max-cost 1` 兜底。
