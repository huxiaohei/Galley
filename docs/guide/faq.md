# 常见问题

- **改了节点代码后不生效**：Python 改动要重启 ComfyUI；只有 `src/galley/nodes/web/` 下的页面脚本刷新页面即可。
- **重启了还是旧节点，`config check` 报"ComfyUI 未加载 GalleyCloudGenerate"**：ComfyUI Desktop 只关窗口不会停掉后台的 ComfyUI。要彻底退出（Cmd+Q，或 `osascript -e 'quit app "Comfy Desktop"'`），`lsof -nP -iTCP:8188 -sTCP:LISTEN` 没有输出后再打开。见 [上手](getting-started.md) 第 5 步。
- **节点上点了没反应，提示"请重启 ComfyUI"**：页面脚本是新的，后台还是旧的，重启即可。
- **命令行和编辑器行为不一样**：从 Dock 启动的 ComfyUI 读不到终端里 `export` 的环境变量，密钥请统一写在 `~/.galley/.env`。
- **出图时报 `network_error`、连接云端超时，而 `galley config check` 是通的**：多半是终端走了代理、ComfyUI 没有。把 `HTTPS_PROXY=<代理地址>`（需要时再加 `HTTP_PROXY`）写进 `~/.galley/.env`，重启 ComfyUI。
- **拖进来的文件改了没更新**：浏览器不告诉网页文件在硬盘上的位置。`path` 显示"拖入:文件名"时，内容是拖的那一刻读进来的，文件改了要重新拖一次，或者填完整路径。
- **图片脚下有淡阴影、边缘有雾**：把「保存资产」的 `clean_alpha` 调到 64–128。
- **费用**：`.json` 里的 `cost` 是按配置单价的估算，没写单价的模型记为 0，以服务商账单为准。

[← 回到 README](../../README.md)
