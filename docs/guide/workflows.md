# 工作流

Galley 自带 13 个工作流，按领域分在 `workflows/image/`、`workflows/sound/`、`workflows/anim/` 下，装好后出现在 ComfyUI 左侧"工作流"的 `Galley/` 文件夹里。

- **在编辑器里用**：打开后先"另存为"自己的工作流再改。`Galley/` 直接指向本机生成的模板，原地保存会覆盖模板（覆盖了运行 `uv run galley comfy export-editor` 恢复）。
- **在命令行里用**：`galley run workflows/<领域>/<名字>.json --set <节点>.<参数>=<值>`（动画的工作流在命令行里改用 `galley anim`，见下文）。节点名就是下面每个流程图里括号中的词，也是编辑器里节点标题"·"后面的那个词。

| 想做的事 | 用哪个 |
|---|---|
| 出图标、道具、角色，边出边挑毛病 | [`text_to_asset_qc`](#text_to_asset_qc带质检的出图推荐) |
| 同上，但不要质检 | [`text_to_asset`](#text_to_asset不带质检的出图) |
| 照着一张现成的图改 | [`ref_to_asset`](#ref_to_asset照着参考图改) |
| 还没定画风，先看几种可能 | [`style_samples`](#style_samples定画风的样张) |
| 能平铺的地面、墙面贴图 | [`seamless_texture`](#seamless_texture无缝贴图) |
| 图上要有字或精确的图案 | [`compose_template`](#compose_template模板合成) |
| 命中、炸开这类一闪而过的特效 | [`sprite_sheet`](#sprite_sheet序列帧) |
| 短音效 | [`sound_effect`](#sound_effect短音效) |
| 定稿的角色做成待机、走、跑 | [`loop_action`](#动画五个工作流) |
| 定稿的角色做成攻击、受击、倒地 | [`oneshot_action`](#动画五个工作流) |
| 手上已有视频，做成动画 | [`clip_to_anim`](#动画五个工作流) |
| 动画只改剪辑、后期 | [`recut`](#动画五个工作流) |
| 同一个角色的几个动作放在一起比 | [`cast_check`](#动画五个工作流) |

出图的工作流（除了 `compose_template`）和动画的工作流默认用示例风格卡 `examples/image/style_cards/sanguo_chibi.yaml`，做自己的项目时换成自己的。

## text_to_asset_qc：带质检的出图（推荐）

```
风格卡(style) ─┐
参考图(ref) ───┼▶ 提示词扩写(expand) ▶ 云端生图(gen) ▶ 质检结果(qc) ▶ 去背景(bg) ▶ 保存资产(save)
```

**用来做什么**：日常出图的主力。写一句描述，出图后看图模型给每张图打分、逐条列问题，你勾选问题后在原图上修，或带着意见整张重出，满意了定稿。

**默认设置**：1024×1024，一次 1 张，透明底，及格线 7 分，存到 ComfyUI 输出目录的 `galley/text_to_asset_qc/`。参考图留空就是纯文字出图。

**怎么用**：每个节点怎么设、质检面板上每个按钮做什么，见 [编辑器指南](image.md)。这个工作流另存进游戏项目后就是"预设"，命令行的 `galley run --preset`、`galley fix`、`galley regen`、`galley final` 都基于它，见 [命令行指南](cli.md#按项目预设逐张出图修图)。

**费用**：每张图一次出图加一次质检（约 1 美分）。不想每张都质检时关掉「质检结果」的 `auto_qc`，想看哪张再点「质检这张」。

## text_to_asset：不带质检的出图

```
风格卡(style) ─┐
参考图(ref) ───┼▶ 提示词扩写(expand) ▶ 云端生图(gen) ▶ 去背景(bg) ▶ 保存资产(save)
```

**用来做什么**：和上一个相同，少了「质检结果」节点。适合试一句描述、跑通安装，或者要求不高、自己看一眼就行的素材。

**默认设置**：1024×1024，一次 1 张，透明底，存到 `galley/text_to_asset/`。

```bash
galley run workflows/image/text_to_asset.json --set expand.brief=一座圆筒形的茅草顶小粮仓 --set gen.n=1
```

没有质检节点，所以不能「修这张」；出得不满意只能改描述重出。

## ref_to_asset：照着参考图改

```
参考图(ref) ─┬▶ 参考图分析(analyze) ─┐
             │    风格卡(style) ─────┼▶ 提示词扩写(expand) ─┐
             └─────────────────────────────────────────────┴▶ 云端改图(edit) ▶ 去背景(bg) ▶ 保存资产(save)
```

**用来做什么**：手上有一张图，要做"和它一样画风的灯笼"或"这个人换一身衣服"。看图模型先把参考图描述一遍，描述交给扩写；改图模型再对着参考图原图出新图。

**和前两个的区别**：前两个里参考图只是画风的参照；这里参考图是底稿，新图会沿用它的构图和细节。所以参考图**不缩小**（`shrink` 默认关），用的是改图模型组 `image_edit`。

**默认设置**：1024×1024，一次 1 张，透明底，存到 `galley/ref_to_asset/`。「参考图分析」的 `focus` 默认是"风格"。

```bash
galley run workflows/image/ref_to_asset.json --set ref.paths=<图片路径> --set expand.brief=<描述>
```

多张参考图用分号隔开。

## style_samples：定画风的样张

```
风格卡(style) ─┐
参考图(ref) ───┼▶ 提示词扩写(expand) ▶ 云端生图(gen) ▶ 保存资产(save)
```

**用来做什么**：项目刚开始、风格卡还在改的阶段。同一句描述一次出 4 张，看这张风格卡出来的东西稳不稳、是不是想要的样子；不满意就改风格卡再出。

**默认设置**：1024×1024，一次 **4 张**（按张计费），**不透明底**，不去背景，存到 `style_samples/`。

```bash
galley run workflows/image/style_samples.json --set expand.brief=<描述>
```

挑出最满意的一张后，可以拿它当参考图去出其余几张，凑成一组标准风格图，做法见 [编辑器指南的"参考图"一节](image.md#2-参考图统一画风可选)。

## seamless_texture：无缝贴图

```
风格卡(style) ─┐
参考图(ref) ───┼▶ 提示词扩写(expand) ▶ 云端生图(gen) ▶ 无缝贴图(seamless) ▶ 保存资产(save)
                                                              └▶ 铺开看接缝(show_tiled)
```

**用来做什么**：草地、土地、石板、水面这类要平铺的材质。模型出一张从正上方看的材质图，「无缝贴图」节点在本机把四边处理成能首尾相接的，不花钱；「铺开看接缝」把它拼成几块给你检查。

**默认设置**：1024×1024，不透明底，素材种类 `texture`，过渡带宽度 `blend` 0.25（边长的四分之一），存到 `galley/seamless_texture/`，文件名前缀 `texture`。

```bash
galley run workflows/image/seamless_texture.json --set expand.brief=<描述>
```

**只适合没有主体的材质**。图上有单独的物体，或纹理有明显方向（斜向木纹、带透视的砖墙）时，过渡带里会出现重影，这要换描述重出，调 `blend` 解决不了。

## compose_template：模板合成

```
素材图(art) ▶ 模板合成(compose) ▶ 保存资产(save)
```

**用来做什么**：牌面、徽章、按钮这类图上有字或精确图案的成品。模型画不准字，所以分两步：先用别的工作流出不带字的素材图，再用这个工作流按版式文件把底框、素材图、文字拼起来。**不调用任何模型，不花钱。**

**默认设置**：版式 `examples/image/layouts/demo_tile.yaml`，文字变量 `{"name": "萬"}`，存到 `galley/compose_template/`。

```bash
galley run workflows/image/compose_template.json --set 'art.image=@upload{<图>}' --set 'compose.vars_json={"name":"萬"}'
```

示例版式用的思源宋体不随仓库分发，先按 `examples/image/fonts/README.md` 下载，否则会报"字体文件不存在"。换版式只改 YAML，不用改代码。

## sprite_sheet：序列帧

```
风格卡(style) ─┐
参考图(ref) ───┼▶ 提示词扩写(expand) ▶ 云端生图(gen) ▶ 质检结果(qc) ▶ 去背景(bg) ▶ 序列帧(sheet) ▶ 保存资产(save)
```

**用来做什么**：命中、炸开这类一闪而过的特效。走路、死亡这类角色动作也能画，但每帧是模型单独想象的姿势，人物、兵器会每帧略有不同、节奏也不准；角色动作建议用[动画](#动画五个工作流)。模型一次出一张排好几帧的图，费用和出一张图一样；「序列帧」节点在本机切帧、对齐、拼成动图播给你看，并检查有没有少帧、有没有画过格子的边界。

**和普通出图的区别**：

- 描述从清单里选（每一帧画什么要逐条写），选中后列数、行数、对齐方式、帧率和画布大小自动填好。
- 质检换了一套标准，只看"每格一帧、是不是同一个东西、相邻帧有没有变化"，不查单帧细节，也不查主体大小。
- 参考图不缩小，免得人物细节丢掉。

**默认设置**：清单 `examples/image/briefs/sprite_demo.yaml`，3×2 共 6 帧，画布 1536×1024，透明底，12 帧/秒，存到 `galley/sprite_sheet/`。支持 2×2、3×2、4×2、2×3 四种排法。

```bash
galley run workflows/image/sprite_sheet.json --item hit_arrow
```

单位的动作加 `--set ref.paths=<定稿图>`，画出来的就是同一个人。清单怎么写、保存后多出哪些文件，见 [编辑器指南的"序列帧"一节](image.md#序列帧一张图里排好几帧)。

**不适合**：烧着的火、飘动的旗这类一直晃动的东西，模型画出来的几帧几乎一样。每格只有约 512 像素，细节比单张图少。

## sound_effect：短音效

```
风格卡(style) ▶ 提示词扩写(expand) ▶ 出音效(gen) ▶ 本机处理(proc) ▶ 保存音效(save)
                                                          └▶ 试听(listen)
```

**用来做什么**：出手、命中这类 0.1–4 秒的短音效。不做音乐、人声和能无缝循环的长段。出完后本机自动去静音、截到指定时长、调响度，并画出波形频谱图、量指标；想再截短或调音量，改「本机处理」的参数重做，不花钱。

**默认设置**：清单 `examples/sound/briefs.yaml`，风格卡 `examples/sound/style_card.yaml`，响度 −16，峰值不超过 −1 dB，存到 `galley/sfx/`。

**用之前要准备**：不用另开账号，用出图那家中转站的密钥；配置里要有 `sound_models`、`sound` 模型组和单价，还要装 ffmpeg。经中转站生成的音效商用授权目前没有核实。准备步骤、每个参数、费用和授权见 [音效指南](sound.md)。

## 动画：五个工作流

```
载入原画(master) ▶ 动作设定(action) ▶ 动作扩写(expand) ▶ 准备视频输入(prepare) ▶ 图生视频(video)
  ▶ 视频初检(gates) ▶ 抠图(matte) ▶ 对位(register) ▶ 后期(finish) ▶ 剪辑(cut) ▶ 审阅(review) ▶ 导出(export)
风格卡(style) ──▶ 动作扩写、审阅
```

**用来做什么**：把定稿的角色图做成游戏动作。图生视频拍一段几秒的视频，本机抠图、对位、剪辑、做后期，导出 PNG 图集、WebM、`animation.json`，需要时再出 Godot 的 SpriteFrames。

| 工作流 | 和上面的链有什么不同 | 花钱吗 |
|---|---|---|
| `loop_action` | 整条链，默认选 `walk`；剪辑时挑一段首尾接得上的循环 | 扩写、视频（约 0.85 美元一段）、看图质检 |
| `oneshot_action` | 整条链，默认选 `attack`；剪辑时按动作快慢压到设定的时长，打击点放在 `hit` 那一成 | 同上 |
| `clip_to_anim` | 没有扩写和图生视频，换成「载入视频」(clip)，`path` 填视频文件；看图质检默认关 | 不花钱 |
| `recut` | 没有生成视频的那一段：「载入原画」+「动作设定」找到已有的动作目录，从初检往下重做 | 不花钱 |
| `cast_check` | 「载入原画」接四个「动作设定」（idle、walk、attack、defeat），都接到「角色档案」(cast) | 不花钱 |

**默认设置**：原画 `examples/anim/masters/hj_boss_guanhai.png`，动作清单 `examples/anim/briefs.yaml`，成品高 256 像素，后期 `hd`，结果存在 ComfyUI 输出目录的 `galley_anim/<角色>/<动作>/`。

**用之前要准备**：配置里要有 `video_models`、`video` 模型组和单价，还要装 ffmpeg。审阅面板上的按钮、每个节点的参数、命令行和批量的用法，见 [动画指南](animation.md)。

[← 回到 README](../../README.md)
