# 上手

第一次在一台新机器上用，按下面 8 步走，大约 10 分钟。

**准备：**

- 装好 [ComfyUI Desktop](https://www.comfy.org/download) 并能正常打开；
- 装好 [uv](https://docs.astral.sh/uv/)；
- 有一个 OpenAI 兼容接口的密钥（示例配置按 aihubmix 写，出图、音效、视频都走这一家，换成别家只改配置）；
- 要出音效或做动画的话再装 ffmpeg（`brew install ffmpeg`，自带动画要用的 libvpx-vp9 和 libx264）。

## 1. 拿到仓库、装依赖

```bash
git clone https://github.com/huxiaohei/Galley.git
cd Galley
uv sync
```

## 2. 复制示例配置

```bash
mkdir -p ~/.galley && cp config/config.example.yaml ~/.galley/config.yaml
```

用过旧版（ComfyUI-GameArt，配置在 `~/.game_art`）的，改用迁移脚本，它会把配置、密钥、账本一起搬过来（默认只打印要做的事，加 `--apply` 才动手）：

```bash
python3 tools/migrate_from_game_art.py --apply
```

## 3. 改 `comfy_root`

把 `~/.galley/config.yaml` 里的 `comfy_root` 写成你机器上 ComfyUI 的目录（里面有 `custom_nodes/` 和 `main.py` 的那一层）。不改的话第 5 步会报"ComfyUI 根目录不存在"。

## 4. 写密钥

新建 `~/.galley/.env`，写入自己的密钥和接口地址（不要提交、不要发给别人）：

```
GALLEY_API_KEY=sk-...
GALLEY_BASE_URL=https://aihubmix.com/v1
```

## 5. 装进 ComfyUI，然后重启 ComfyUI

```bash
uv run galley comfy install
```

它在 ComfyUI 的 `custom_nodes/` 下建一个链接 `galley_nodes`，在侧边栏的工作流目录下建一个 `Galley` 链接；旧版留下的链接会一起去掉。

**重启要彻底退出。** ComfyUI Desktop 关掉窗口后，后台的 ComfyUI 还在跑，再点开只是重开窗口，节点还是旧的。要在菜单栏选「Comfy Desktop → 退出」（或 Cmd+Q），也可以在终端里：

```bash
osascript -e 'quit app "Comfy Desktop"'
lsof -nP -iTCP:8188 -sTCP:LISTEN     # 没有输出才是真的停了
open -a "Comfy Desktop"
```

打开后有时会停在选择安装的界面，要点一下对应的安装，ComfyUI 才会启动。

## 6. 检查一遍

保持 ComfyUI 开着：

```bash
uv run galley config check
```

每一项都是 ✓ 才算装好，有 ✗ 时按输出里的修复建议处理。音效、视频模型只能"按声明放行"，接口通不通要真的出一条才知道。

## 7. 生成编辑器能打开的工作流

同样要 ComfyUI 开着。生成后左侧"工作流"里才会有 `Galley/` 下的内容：

```bash
uv run galley comfy export-editor
```

## 8. 出第一张图

会调用云端模型，按示例配置约 0.04 美元：

```bash
uv run galley run workflows/image/text_to_asset.json --set expand.brief=一座圆筒形的茅草顶小粮仓 --set gen.n=1
```

命令结束时会打印图片保存的位置。也可以在 ComfyUI 编辑器左侧"工作流"里打开 `Galley/image/text_to_asset`，填好「提示词扩写」节点的 `brief` 后点运行。

接下来：出图看 [出图指南](image.md)，音效看 [音效指南](sound.md)，做动画看 [动画指南](animation.md)，全部命令看 [命令行指南](cli.md)。

[← 回到 README](../../README.md)
