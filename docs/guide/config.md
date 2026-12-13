# 配置

配置文件是 `~/.galley/config.yaml`，从 `config/config.example.yaml` 复制而来，每一项都有注释。

**密钥和接口地址写在 `~/.galley/.env`，不要写进 `config.yaml`。**

| 配置项 | 含义 |
|---|---|
| `providers.<名>` | 一个服务商：接口地址和密钥用哪两个环境变量 |
| `providers.<名>.gemini_image_models` | 走 Gemini 原生出图接口的模型名（支持通配符） |
| `providers.<名>.sound_models` | 这一家里出音效的模型名（支持通配符），走 ElevenLabs 的原生音效接口，用同一个地址和密钥 |
| `providers.<名>.video_models` | 这一家里图生视频的模型名（支持通配符），走中转站的统一视频接口（`/ai/v1/videos`），用同一个地址和密钥。中转站的模型列表不全，要到官网的模型页查到后写在这里。声明过的模型在动作清单的 `model`、`galley anim run --model` 里可以只写模型名 |
| `profiles.<组名>` | 模型组：按顺序尝试的模型列表，写 `服务商:模型名`。节点的 `profile` 下拉里选的就是它 |
| `pricing` | 估算费用用的单价（`per_image` 按张、`per_1k_*_tokens` 按 token、`per_second` 按音效、视频的秒数，`second_step: 1` 表示不足 1 秒按 1 秒算）。只是估算，以服务商账单为准。没写单价的模型 `galley config check` 会列出来 |
| `providers.<名>.license` | 这家生成内容的授权条款（名字和链接），写进音效的记录和 CREDITS 那一行 |
| `image_sizes` | 尺寸下拉里的选项 |
| `comfy_url`、`comfy_root` | ComfyUI 的地址和安装目录 |

默认的模型组：`text`（扩写）、`vision`（看图分析、质检、写修图指令）、`image`（出图）、`image_edit`（按参考图出图、修图）、`sound`（出音效）、`video`（图生视频，做动画用）。视频接口完成时会报实际费用，账本记的是它。

两处值得用好一点的模型：

- **`vision`**：质检的问题准不准、修图指令写得好不好都靠它，放一个看图能力强的模型。
- **修图用的模型**：不在这里配，直接在「质检结果」节点上选模型、画质和保真度。

改完配置后运行 `uv run galley config check`，它会核对每个模型是否真的存在（音效、视频模型除外：它们不在模型列表里，按 `sound_models`、`video_models` 的声明放行，接口通不通要真的出一条才知道）。

**什么时候要重启 ComfyUI**：

- 不用重启：改 `config.yaml`（换模型、换地址或密钥的变量名、改单价）和改 `.env`（换密钥、换地址）。下一次运行就会用新的；节点下拉里的选项要刷新页面才更新。
- 要重启：更新了本仓库的代码（`git pull` 之后）、第一次 `galley comfy install`、给 ComfyUI 装了新的依赖。

Gemini 图片模型不支持透明背景，需要透明底时接「去背景」节点。本机模型（Ollama、LM Studio）可以作为服务商加进来，但只能用于文字类节点。

[← 回到 README](../../README.md)
