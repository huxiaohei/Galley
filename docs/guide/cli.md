# 命令行

不开编辑器也能出图、做动画。命令在仓库根目录执行，前缀 `uv run`。出图和出音效的命令要 ComfyUI 开着；动画的命令（`galley anim`）和本机处理的命令（`fit`、`slice`、音效的 `fix`/`qc`/`final`）不用。

| 目的 | 命令 |
|---|---|
| 检查配置和环境 | `galley config check` |
| 把节点和工作流装进 ComfyUI | `galley comfy install` |
| 描述 → 资源 | `galley run workflows/image/text_to_asset.json --set expand.brief=<描述>` |
| 从描述清单里取一项 | `galley run workflows/image/text_to_asset.json --set expand.briefs_path=<清单.yaml> --set expand.item=<id>` |
| 参考图 + 描述 → 资源 | `galley run workflows/image/ref_to_asset.json --set ref.paths=<图片路径> --set expand.brief=<描述>` |
| 风格样张 | `galley run workflows/image/style_samples.json --set expand.brief=<描述>` |
| 统一一批图的主体大小 | `galley fit <文件夹或图片> [--ratio 0.7]`：本机处理、不花钱；先加 `--dry-run` 看会改哪些。改之前原图备份在同目录的 `_fit_backup/` |
| 无缝贴图 | `galley run workflows/image/seamless_texture.json --set expand.brief=<描述>` |
| 模板合成 | `galley run workflows/image/compose_template.json --set 'art.image=@upload{<图>}' --set 'compose.vars_json={"name":"萬"}'` |
| 序列帧 | `galley run workflows/image/sprite_sheet.json --item hit_arrow`（清单默认是示例那份，换清单加 `--set expand.briefs_path=<清单.yaml>`）；单位的动作加 `--set ref.paths=<定稿图>` |
| 重新切帧、出预览动图 | `galley slice <序列图.png> [--cols 4 --rows 2 --anchor bottom --fps 12 --loop --bg '#6a994e' --durations 40,110,60,50,50,40,40,30 --peak 2]`：本机处理、不花钱 |
| 按项目预设出一张 | `galley run --preset <预设.json> --item <id>`，修图和定稿见下文 |
| 定稿图做成一个动作 | `galley anim run <动作清单.yaml> --item attack`，之后的 `recut`、`retake`、`accept`、`final` 见下文 |
| 给项目生成预设 | `galley comfy export-editor --only <工作流名> --out <项目>/<预设>.json --set <节点>.<参数>=<值>`：把某个工作流改几个输入后转成编辑器格式，直接存进项目 |
| 只看参数，不出图 | 在 `galley run` 后面加 `--dry-run`（不提交、不花钱；用 `--preset` 时要读 ComfyUI 的节点定义） |

`--set <节点>.<参数>=<值>` 可以写多个，节点名就是编辑器里节点标题"·"后面的那个词。常用的有 `style.path`（风格卡）、`ref.paths`（参考图，多张用分号隔开）、`expand.asset_type`、`gen.size`、`gen.n`、`save.subfolder`、`save.name`、`save.clean_alpha`。所有命令都支持 `--json`。

出错时的退出码：2 用法写错；3 配置、文件或参数有问题；4 云端或 ComfyUI 连不上；5 等待超时（任务还在跑，用 `galley comfy wait <prompt_id>` 续等，不要重新提交）；6 ComfyUI 执行失败；9 超出预算（批量超预算，或估算费用超过 `--max-cost`）。

## 按项目预设逐张出图、修图

在编辑器里搭好、存进游戏项目的工作流（风格卡、参考图、描述清单、保存位置都定好了）叫预设。命令行可以直接用它，效果和编辑器里「质检结果」面板上的按钮一样，每条命令只处理一张图：

```bash
galley run --preset <项目>/art/common/workflows/tower.json --item archer_lv1   # 出一张：和在编辑器里选 item 后点运行一样
galley fix   <候选图.png> --issue 2 --issue 4 --note "旗子改成草黄色"          # 修这张
galley regen <候选图.png> --issue 1 --note "支脚垂直，底架下窄上宽"            # 采纳并重新生成
galley qc    <图.png>                                                         # 质检这张（手动修过的也行）
galley final <候选图.png> --name archer_lv1                                   # 保存为定稿
```

- **出图**：图和 `.json` 存到预设里的保存位置，编号接着往下排（`archer_lv1_00002.png`）。命令行会把每张图的质检分数和问题列出来，问题前面的序号就是 `.json` 里 `qc.details` 的顺序，`fix` 和 `regen` 的 `--issue` 用的就是它。
- **修这张（fix）**：在原图上改，原图不动，结果是下一个编号的新候选，改完自动质检一次。`--issue` 只能选细节类问题，一次最多 3 条；选了构图类会报错，请改用 `regen`。`--note` 是「我的补充」，可以写多条。默认带上预设里的风格参考图（`--no-refs` 不带）；改图模型、画质、保真度沿用预设，可用 `--edit-profile`、`--edit-model`、`--quality`、`--fidelity` 换。新图 `.json` 的 `fix` 里记着修自哪一张（`from`）、选了哪几条（`issues`）、按什么意见改的（`notes`）。
- **采纳并重新生成（regen）**：用这张图的描述，带上选中的问题（细节类、构图类都可以）和补充整张重出。修订意见逐轮累积，新图 `.json` 的 `feedback` 里能看到累积了哪些；加 `--reset` 清空重来。
- **质检这张（qc）**：按图 `.json` 里的描述和预设的风格卡重新打分，结果写回 `.json`。
- **定稿（final）**：把图和 `.json` 拷成同目录下的 `<name>.png`、`<name>.json`，`--name` 不写时用候选图去掉编号的名字。定稿已存在时不覆盖，要替换加 `--force`，旧定稿先备份到同目录的 `_final_backup/`。候选图不删。不花钱。
- **用的是哪个预设**：`galley run --preset` 出的图，`.json` 里记着 `preset`，之后 `fix`、`regen`、`qc` 不用再写。在编辑器里出的图没有这一项，要加 `--preset <预设.json>`。
- **费用**：这几条命令都支持 `--json`（输出新图路径、质检分数、是否及格、带序号的问题列表、这次花了多少钱）和 `--max-cost <美元>`（按配置估算，超过就不提交，退出码 9）；加 `--dry-run` 只看要提交的内容和估算费用。修一张大约是改图一张加两次看图的钱。配置里没给文字、看图模型写单价时，它们记为 0，报出来的花费和估算都会偏低（质检每次约 1 美分），要算准就在 `pricing` 里补上。出图、出音效的模型没写单价时估算会明说"估不出来"，这时带 `--max-cost` 不会提交（退出码 3）。
- **序列帧**：预设由 `sprite_sheet` 生成时，这几条命令照常用，输出里多一段 `sheet`（对齐后的整图和预览动图的路径、每帧大小、帧检查结果）。`fix`、`regen` 出的新图会重新切帧；想换对齐方式或帧率、或者手动改过图，用 `galley slice <图>` 重切，不写的参数沿用 `.json` 里记的。`galley final` 另存 `<name>.frames.png` 和 `<name>.frames.json`，加 `--layout row` 排成一行，加 `--split` 再在 `<name>.frames/` 里一帧存一张。

这几条命令需要 ComfyUI 开着，而且节点是最新的（更新本仓库后重启 ComfyUI）。批量出图、自动挑图、自动定稿不在这里做，每张图都要有人看过。

## 动画

```bash
galley anim run    examples/anim/briefs.yaml --item attack [--style <风格卡>] [--n 2] [--clip <视频>] [--segment-seconds 4] [--dry-run] [--max-cost 1]
galley anim recut  <动作目录> [--seconds 0.6 --hit 0.35 --hold 80 --finish pixel --height 80] [--allow-edge-touch 1%] [--padding L,T,R,B] [--frames 45,48,55-59 | --skip 61-63] [--keep-smears]   # 不花钱
galley anim retake <动作目录> --fix face-visible --fix never-turn [--note "…"] [--brief "…"] [--segment 1] [--n 1]   # 要花钱
galley anim accept <动作目录> --take 2                                                          # 不花钱
galley anim final  <动作目录> [--formats png,webm] [--godot] [--name 名字] [--allow-key-residue]   # 不花钱
```

- **run** 做到审阅为止：生成视频（或用 `--clip` 给的现成视频）→ 初检 → 抠图、对位、后期、剪辑 → 接触表和预览动图，看图质检（`--no-qc` 关掉）。输出里有动作目录（默认 `outputs/anim/<角色>/<动作>/`）、每段视频的得分和问题、这次的花费。选项存在动作目录的 `cli.json`，之后几条命令沿用。
- **recut** 只改剪辑、后期、对位、抠图的参数，没改的步骤直接沿用，几秒就完。单次动作自动跳过拖影帧、在跳得太大的两帧之间补一帧；`--skip 61-63` 再手动排除几帧，`--frames …` 直接指定播哪几帧（帧号是 `finish/frames/` 的编号，输出里"用的帧"那一行），`--keep-smears` 不跳拖影。`--allow-edge-touch 1%`：人物冒出视频画面、但贴边的部分不超过人物的 1% 时照常往下做（刀尖被切掉一点），不用重拍。人物伸出成品画布（刀平伸出去）时自动扩留边，`--padding` 可以手动指定。`recut`、`accept`、`final` 只用已经拍好的视频，每段按拍它时的摆放对位，更新前拍的片子也能用。
- **retake** 带修正语句（`--fix`，id 见 run 输出里每条问题后面的"修正语句"）和意见（`--note`，和清单里的描述矛盾时以它为准）重新扩写、生成新的一段；`--brief` 整个换掉这个动作的描述（清单不改）。旧的几段还在，自动用分最高的。清单写了 `keyframes`（分段拍）时 `--segment 1` 只重拍第 1 段，`--fix`、`--note` 只加给这一段，别的段不动；`run --dry-run` 按段列出模型、秒数和估价。
- **accept** 指定用第几段往下做（从 1 数）。
- **final** 导出动画包，解码核对一遍；`--godot` 另出 Godot 4 的 SpriteFrames。

用法和每个选项的意思见 [动画指南](animation.md)。

## 批量

一次出一整套：逐项出候选图 → 自动质检 → 不合格自动重出 → 拼成一张编号总览图 → 等你挑选 → 定稿。适合图标这类数量多、要求相对统一的素材；角色、主视觉这类关键素材建议在编辑器里一张一张做。

```bash
galley batch start examples/batch/smoke.yaml     # 开始，清单格式见这个示例
galley batch status <批次目录>                        # 看进度和候选编号
galley batch select <批次目录> 1 3 5                  # 按总览图上的编号挑图定稿
galley batch rerun <批次目录> <项> --brief "新描述"    # 个别项不满意，换描述重出
galley batch resume <批次目录> --budget 5            # 中断或超预算后继续
```

清单里可以设 `candidates`（每项出几张候选）、`qc_threshold`（及格线，默认 7）、`budget`（预算上限，美元；超过后暂停）。成品在批次目录的 `final/` 下。

**动画的批量**：清单写 `kind: anim`（见 `examples/batch/anim_smoke.yaml`），一次做完一个角色的几个动作。初检没过时自动带修正语句重拍（最多 `max_retakes` 轮），做完后停下来等你给每个动作接受一段：`galley batch select <批次目录> --item idle=1 --item attack=2`（或按总览图上的编号）。接受后导出每个动作的动画包、核对各动作的大小和脚底线，并合成一份 Godot SpriteFrames（`final/godot/`）。`rerun <动作>` 给这个动作再多拍一段。

[← 回到 README](../../README.md)
