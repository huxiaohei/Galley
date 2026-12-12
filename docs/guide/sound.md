# 出音效

游戏里出手、命中这类 0.1–4 秒的短音效，用 `sound_effect` 工作流，过程和出图一样：选一条 → 运行 → 看质检 → 修 → 定稿。不做音乐、人声和能无缝循环的长段。

**准备（只做一次）**

1. **不用另开账号。** 音效模型（Eleven SFX v3）走的是出图那家中转站，用 `~/.galley/.env` 里已有的 `GALLEY_API_KEY` 和 `GALLEY_BASE_URL`。
2. 配置里要有三处，照抄 `config/config.example.yaml`：`providers.aihubmix.sound_models`（声明哪些模型是出音效的）、模型组 `profiles.sound`、`pricing` 里它的单价。从旧版本升级的，把原来单独的 `providers.elevenlabs` 那一段删掉或留着都行，只要 `profiles.sound` 指向中转站。
3. 装 ffmpeg（`brew install ffmpeg`），接口给的 mp3 要靠它解码。从 Dock 启动的 ComfyUI 找不到它时，在配置里写 `ffmpeg: /opt/homebrew/bin/ffmpeg`。
4. 运行 `uv run galley config check`。音效模型那一行会写"按 sound_models 声明放行，音效接口通不通没查"：它不在中转站的模型列表里，也没有不花钱的探测办法，通不通要出一条才知道。
5. 更新过本仓库的代码要重启 ComfyUI；只改配置和 `.env` 不用重启，刷新页面即可。

想直连 ElevenLabs（不经中转站）也可以，示例配置里有注释掉的另一种写法，需要 ElevenLabs 自己的账号和密钥。

**给项目生成自己的预设**：不用手抄工作流，一条命令把风格卡、清单、保存位置换成项目的，直接存进项目（要开着 ComfyUI）：

```bash
galley comfy export-editor --only sound_effect --out <项目>/sfx.json --set style.path=<风格卡.yaml> --set expand.briefs_path=<清单.yaml> --set save.subfolder=<保存的文件夹>
```

**在编辑器里**：打开 `sound_effect`，节点依次是 风格卡 → 提示词扩写 → 出音效 → 本机处理 → 保存音效，另接一个「预览音频」可以直接试听。

1. 「提示词扩写」的 `briefs_path` 填清单（格式见 `examples/sound/briefs.yaml`：每条写 `id`、`brief`、`duration`），点 `item` 选一条，描述和时长都会填好。风格卡写整体的音色要求，见 `examples/sound/style_card.yaml`。
2. 运行。「本机处理」和「保存音效」上会显示波形加频谱的图：上半是波形（红线是 −1 dB，蓝线是清单写的时长），下半是频谱，底部是时长、开头空当、峰值、响度，不合格的项用红字写出来。
3. **修**：在「本机处理」上改 `trim_start_ms`（截掉开头多少毫秒）、`length`（截到多少秒）、`gain_db`（音量）、`pitch`（变调），再点「保存音效」上的「按处理参数重做这条」。只在本机重算刚保存的那一条，不重新出音效、不花钱，结果存成下一个编号。
4. **定稿**：点「保存为定稿」，存成 `<id>.wav` 和 `<id>.json`，并给出一行可以贴进游戏 `audio/CREDITS.md` 的文字（已复制到剪贴板）。

**在命令行里**：把编辑器里填好的工作流另存进游戏项目当预设，然后：

```bash
galley run --preset <项目>/sfx.json --item hit_1 [--dry-run] [--max-cost 0.01]   # 出一条（要开着 ComfyUI）
galley regen <候选.wav> --note "更闷一点"                                       # 带意见重出，花钱
galley fix   <候选.wav> --length 0.12 --gain -3                                 # 本机修：--start --length --gain --pitch --fade-in --fade-out
galley qc    <候选.wav>                                                         # 本机重新量指标、重画波形频谱图
galley final <候选.wav>                                                         # 定稿，输出 CREDITS 那一行
galley compare <候选1.wav> <候选2.wav>                                          # 几条的波形频谱图拼成一张对照
```

`fix`、`qc`、`final`、`compare` 不花钱，也不用开 ComfyUI。

**每条候选有四个文件**：`<id>_00001.wav`（单声道、44.1 kHz、16 位，游戏里用它）、`.src.wav`（接口给的原始声音；修都从它重新算，改几次都不会越改越差）、`.json`（描述、提示词、模型、参数、处理了什么、质检结果、估算费用、授权）、`.preview.png`（波形频谱图）。

**出完自动做的处理**：去掉头尾低于 −50 dB 的静音；截到清单写的时长（在前后 0.05 秒里找最安静的地方截）；淡入 2 毫秒、淡出 8 毫秒；响度调到 −16，峰值不超过 −1 dB。这些数都是「本机处理」节点上的参数。**质检不合格的条件**：和清单时长差超过 0.1 秒、开头空当超过 5 毫秒、峰值超上限、有削波。前 0.1 秒占了多少能量只记录、不判，用来看够不够干脆。

**费用**：按向模型要的秒数算。模型最短只能出 0.5 秒，所以实际要的是 max(0.5, 清单时长 + 0.3) 秒。中转站标价 0.132 美元/分钟（约 0.0022 美元/秒），**不足 1 秒按 1 秒算**：0.15 秒的音效要 0.5 秒、按 1 秒计费，一条约 0.0022 美元；1 秒的音效要 1.3 秒、按 2 秒计费。另加一次扩写的文字费用。取整方式是单价里的 `second_step`（中转站写 1，直连 ElevenLabs 不取整、不写）。

配置里没给音效模型写单价时，`--dry-run` 会明说"估不出来"而不是显示 0；这时带 `--max-cost` 不会提交（退出码 3），先把单价补上。

**授权**：每条的 `.json` 里记着是哪家的哪个模型、请求发到了哪个域名（`via`）、配置里写的授权条款；定稿给出的 CREDITS 那一行也带着"经 aihubmix.com"。**经中转站生成的音效能不能商用，目前没有核实**（2026-12-10 查的）：

- aihubmix 的条款（https://aihubmix.com/legal/terms 第 2.1、12.2 条）说，第三方模型的使用和输出的权利以上游厂商的条款为准，自己没有另作约定。
- ElevenLabs 的条款（https://elevenlabs.io/sound-effects-terms 附件 4）说，音效"套餐允许商用时"才能商用，且不能单独转卖、不能做成素材库；没有提经第三方转发的情形。经中转站调用时你并没有 ElevenLabs 的套餐，这一条是否满足，两边的条款里都找不到答案。

所以示例配置的 `license` 如实写着"商用授权未核实"。要商用发行，请向中转站或 ElevenLabs 确认后再改这一项；直连 ElevenLabs 并开了允许商用的套餐，是条款里写明了的路。

**要知道的**：响度是"短片段近似 LUFS"（0.15 秒的声音没法按标准测），只用来让几条音效彼此对齐，不能和别的软件测出的数直接比。好不好听程序判断不了，要有人听。

[← 回到 README](../../README.md)
