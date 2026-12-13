# 给《三国守御录》：Galley 新版的迁移，和用它给单位做动画

> 2026-12-13，Galley 给《三国守御录》项目（美术、制作人、程序、小黑）。
> 对应设计：`docs/design/2026-12-12-restructure-and-animation.md`；动画的完整用法见 `docs/guide/animation.md`。
> 按约定，迁移由你们自己做：Galley 这边只提供迁移脚本和这份说明，没有改你们仓库里的任何文件。

## 先说结论

- **Galley 改了名、换了结构，而且不留旧名字的别名**：命令 `ga` → `galley`，配置目录 `~/.game_art` → `~/.galley`，节点 `GA…` → `Galley…`。你们现在的预设、配置在新版里**直接用不了**，要先跑一次迁移脚本（第 2 节）。还没准备好的话，先固定用旧版标签 `v0.1-game-art`（第 1 节）。
- **新功能：定稿图做成动画。** 定稿图交给图生视频拍一段几秒的视频，本机抠图、对位、剪成循环或调好节奏，导出 PNG 图集、带透明的 WebM 和 Godot 4 的 SpriteFrames。和你们 12-07 试过的序列帧（丙）比，**人物、头巾全程一致，动作是连续的**，没有"每格换一把刀"的问题（挥动时刀的长短偶尔会变）。
- **它不替代 12-07 的结论**：普通敌兵在场上只有 75 像素，用乙（整张图在引擎里动）就够，不值得花视频的钱。动画适合**首领、武将这类显示大、要看清动作的单位**（第 4 节）。
- **钱**：一段 6 秒的视频 0.85 美元；一个动作往往要拍一两段才满意，按每个动作 1–2.5 美元估。序列帧一张约 0.05 美元，便宜得多。
- **没验证过的**：Godot 的 SpriteFrames 没在 Godot 编辑器里打开过（第一次用请先打开看看）；你们的预设经迁移脚本转换后能不能直接跑，Galley 这边没有你们的仓库，没法试。

## 1. 暂时不迁移：固定用旧版

在 Galley 仓库旁边另开一个检出目录，指向旧版标签：

```bash
cd ../Galley
git worktree add ../Galley-v0.1 v0.1-game-art
cd ../Galley-v0.1 && uv sync
```

之后在 `../Galley-v0.1` 下照旧用 `uv run ga …`，配置目录还是 `~/.game_art/`。ComfyUI 里的节点也要指回旧版：在旧版目录下运行 `uv run ga comfy install`，然后**彻底退出** ComfyUI Desktop 再打开（见第 2 节第 4 步）。

新版和旧版的配置目录、节点名字都不一样，配置可以并存；两套节点理论上也能同时装进 ComfyUI，但没试过，稳妥起见一次只装一套。

## 2. 迁移到新版

**按这个顺序做：**

1. **更新 Galley**：`cd ../Galley && git pull && uv sync`。
2. **先预览**，脚本只看不改：

   ```bash
   python tools/migrate_from_game_art.py --project ../ThreeKingdomsBastion
   ```

   它列出三类改动：
   - `~/.game_art/` 下的文件**复制**到 `~/.galley/`（旧目录原样留着，旧版还能用）；`config.yaml` 里的环境变量名、`data_dir` 跟着改；`.env` 只改变量名（`COMFYUI_LLM_BASE_KEY` → `GALLEY_API_KEY`、`COMFYUI_LLM_BASE_URL` → `GALLEY_BASE_URL`），不读出、不打印密钥的值。
   - 你们项目里 `.json`、`.yaml` 中的旧名字：节点类、数据类型、页面字段、临时目录名，以及 `@repo/examples/...` 搬家后的路径。
   - 候选图、定稿旁边的 `.json` 记录里的旧工具名和临时目录；描述、提示词、质检结果不动。
3. 看过没问题再加 `--apply` 真改。改之前原文件备份在 `<项目>/_migrate_backup_<时间>/`。
4. **装节点，然后彻底重启 ComfyUI**：

   ```bash
   uv run galley comfy install
   osascript -e 'quit app "Comfy Desktop"'
   lsof -nP -iTCP:8188 -sTCP:LISTEN          # 没有输出才是真的停了
   open -a "Comfy Desktop"                   # 停在选择安装的界面时，点一下你们那个安装
   ```

   **只关窗口不算重启**：Galley 这边 12-13 就踩了这个坑，后台的 ComfyUI 从两天前一直跑着，节点一直是旧的。`install` 会去掉旧的 `game_art_nodes` 链接和侧边栏的旧文件夹，装上新的 `galley_nodes`。
5. `uv run galley config check`，每项都是 ✓（"单价"一行是 ! 不要紧，见第 3 节）；再 `uv run galley comfy export-editor`。
6. 用迁移后的预设各出一张试试：
   - 塔：`uv run galley run --preset art/common/workflows/tower.json --item archer_lv1 --max-cost 0.2`
   - 音效：`… --preset art/common/workflows/sfx.json --item hit_1`
   - 序列帧：`… --preset art/common/workflows/anim_sheet.json --item walk6 --set ref.paths=<定稿图>`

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

你们 `art/README.md`、`art/anim/README.md` 里写的 `uv run ga …` 命令，迁移后要改成 `uv run galley …`（脚本只改 `.json`、`.yaml`，不改 Markdown）。

**出问题时**：把完整的错误信息贴过来，不要自己改 Galley 的代码。想退回旧版，用第 1 节的办法；脚本的备份在 `_migrate_backup_<时间>/`。

## 3. 配置里要加的

做动画要配视频模型。照抄 Galley 的 `config/config.example.yaml`，加进 `~/.galley/config.yaml`：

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

还要 ffmpeg 带 VP9 和 libx264（Homebrew 装的默认就有），`config check` 里「动画的 ffmpeg」一行会检查。

`config check` 里"单价"那一行的 `!`：扩写和看图质检用的 `gpt-6.2-sol` / `astra` 没配单价，估价里不含它们（每次几美分）。查到中转站的单价后写进 `pricing` 就没了。

## 4. 用动画给单位做动作

### 4.1 和 12-07 的三条路放在一起比

你们 `art/anim/README.md` 比过三条路。动画是第四条，记作"丁"：

| | 乙：整张图在引擎里动 | 丙：序列帧（一张图画 6 格） | 丁：图生视频（新） |
|---|---|---|---|
| 一个动作的钱 | 0 | 约 0.05 美元 | 0.85 美元一段，一般一两段，1–2.5 美元 |
| 和定稿图像不像 | 就是定稿图 | 认得出，细节每格不同（刀的位置、头巾的结） | 全程是同一个人；刀、头巾不会每帧换样子，但挥动时刀的长短偶尔会变（见 4.4） |
| 动作 | 只能整体动 | 6 格，节奏靠模型猜 | 连续的视频挑出来的，循环首尾接得上，单次动作按打击点调节奏 |
| 出完以后 | 填腰线 | 切帧、对齐，自动 | 抠图、对位、剪辑、后期、导出，自动，约 90 秒 |
| 缩到 75 像素看 | 够 | 够 | 够（多花的钱看不出来） |
| 140 像素的首领 | 只能整体动，看得出是假的 | 看得出每格的人略有不同 | 看得清动作，人不变 |

Galley 的 README 里有一张并排的动图（`docs/assets/readme/sheet_walk.gif` 和 `video_walk.gif`）：左边是你们 12-07 的 `walk6` 序列帧，右边是同一个 `hj_blade` 用视频做的走路。

**建议**（只是建议，用不用由小黑和制作人定）：
- 普通敌兵：维持 12-07 的结论，用乙。
- 首领、精英（100–140 像素）：原来打算用丙，可以拿一个首领试丁，对比再定。`hj_boss_guanhai` 的待机、走、攻击、倒地 Galley 这边已经做过（第 4.4 节），可以直接拿去在游戏里看。
- 武将（130 像素，站在塔上）：待机、出手都可以试丁；出手动作用 `attack` 类型，打击点可调。

### 4.2 第一次做一个动作

1. 给单位写一份**动作清单**，照 Galley 的 `examples/anim/briefs.yaml`：角色名、定稿图、每个动作一行中文描述和动作类型（`idle` `walk` `run` `attack` `cast` `guard` `hurt` `victory` `defeat`）。建议放在 `art/anim/<单位>.yaml`。

   ```yaml
   character: hj_boss_guanhai
   master: ../soldier/imgs/hj_boss_guanhai.png
   key: auto
   target_height: 256          # 后期高度；首领在场上 140，留余量
   actions:
     - {id: walk, action: walk, brief: 扛着大刀向右走，原地踏步}
     - {id: defeat, action: defeat, brief: 向后倒下，刀脱手}
   ```

2. 先看估算，再真的做（在 `../Galley` 下）：

   ```bash
   uv run galley anim run <本仓库>/art/anim/hj_boss_guanhai.yaml --item walk --out <本仓库>/art/anim/out --dry-run
   uv run galley anim run <本仓库>/art/anim/hj_boss_guanhai.yaml --item walk --out <本仓库>/art/anim/out --max-cost 1
   ```

3. 看结果：动作目录 `art/anim/out/<角色>/<动作>/` 里 `review/sheet.png` 是接触表、`review/preview.gif` 是预览动图；命令输出里有每段的得分和问题，每条问题后面跟着一个**修正语句** id。
4. 不满意时：
   - 动作本身不对（转身、脸被挡、劈两刀）：带修正语句重拍，**要花钱**：`uv run galley anim retake <动作目录> --fix never-turn --fix single-action`
   - 只是长短、打击点、大小不对：重剪，不花钱：`uv run galley anim recut <动作目录> --seconds 0.6 --hit 0.35 --height 200`
5. 满意了导出：`uv run galley anim final <动作目录> --godot`。包在动作目录的 `package/`，Godot 资源在 `godot/`。

在 ComfyUI 编辑器里做也行：`Galley/anim/loop_action`（待机、走、跑）、`oneshot_action`（攻击、受击、倒地），「审阅」节点上有「接受这段」「带意见重拍」「只重剪」三个按钮。

一个角色几个动作一起做，用批量（照 `examples/batch/anim_smoke.yaml`，**一定写 `budget`**）：`uv run galley batch start <清单>`，做完停下来等你给每个动作选一段。

### 4.3 往左走

和 12-07 的结论一样，水平翻转就行。Godot 里 `AnimatedSprite2D.flip_h`。

### 4.4 Galley 这边做过的（2026-12-13）

| 单位 · 动作 | 段数 | 钱（美元） | 结果 |
|---|---|---|---|
| 管亥 · 攻击 | 3 | 2.40 | 第 0 步那段一次就好：150 帧剪成 7 帧、583 毫秒。另外两段是试重拍：第一段劈的方向不对、举刀挡脸；带 `face-visible`、`visible-motion` 重拍后脸露出来了，却劈了两刀 |
| 管亥 · 走路 | 1 | 0.71 | 挑出 63 帧（两步）的循环 |
| 管亥 · 待机 | 1 | 0.85 | 39 帧的循环；起伏很小，看图质检说"游戏尺寸下看不出呼吸"，属实 |
| 管亥 · 倒地 | 1 | 0.85 | 14 帧、1.2 秒；松了刀跪下去，没有向后倒（质检也挑出来了），要真倒下得带意见重拍 |
| 刀兵 `hj_blade` · 走路 | 2 | 1.69 | 第一段步子太小，找不到循环，处理失败；带 `steady-cycle`、`visible-motion` 重拍后挑出 25 帧的循环。刀从垂着抬到了腰前，质检挑出来了 |
| 刀兵 `hj_blade` · 攻击 | 1 | 0.85 | 7 帧、583 毫秒；挥砍时刀身比原画长 |

Galley 的 README 里的动图就是这些动作合成的（`docs/assets/readme/`）。动作目录是 Galley 这边的临时目录，没有保留；要在游戏里看，按第 4.2 节在你们那边做一遍。

处理中发现并修了两个问题，**迁移时拉最新的 Galley**：循环动作（待机、走、跑）的接触表会取错帧报错；`galley anim run` 在视频生成后某一步失败时，不能接着 `retake`、`recut`。

**踩过的坑**：
- 看图质检大体靠谱，也会看错（说"刀变细了"，其实没有）。接不接受由人看。
- 模型偶尔会多劈一刀、劈的方向反了；`single-action`、`visible-motion` 两条修正语句管用，但不保证一次就对。
- 原画背景要干净，角色身上不要有和抠图底色接近的颜色。`key: auto` 会按原画的颜色挑一个原画里没有的底色。

## 5. 序列帧的改动

- 清单项可以写 `durations`（每帧多少毫秒，条数等于格数；不写时按 `fps` 一样长）和 `peak`（第几帧最强，从 1 数）。
- 定稿的 `.frames.json` 里多了 `durations_ms` 和 `peak`，给引擎对齐命中时机用。
- 示例的 `hit_arrow` 改成 4×2 共 8 帧，峰值帧停得更久。
- 已有的序列帧清单不写这两项照样能用；节点上多的两个输入排在最后，旧预设存的控件值不会错位。

## 6. 你们要做的

1. 决定什么时候迁移；迁移前固定用 `v0.1-game-art`（第 1 节）。
2. 迁移时按第 2 节的顺序做，把结果（通了，或完整的错误信息）告诉 Galley。
3. 想试动画：先按第 3 节配好视频模型，挑一个首领的一个动作试，`--max-cost 1` 兜底；Godot 资源请在 Godot 里打开看一眼，有问题把报错贴过来。
4. 动画用不用、用在哪类单位上，由小黑和制作人定；定了以后更新 `art/anim/README.md` 的结论。
