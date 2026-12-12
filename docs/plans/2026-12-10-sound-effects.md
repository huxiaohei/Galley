# 出短音效 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 用编辑器工作流和 `ga` 命令出短音效：扩写 → ElevenLabs 出声 → 本机处理和质检 → 保存候选 → 修 / 定稿。

**Architecture:** 核心库新增 `audio.py`（纯 numpy 的信号处理、测量、画图）和 `sound.py`（文件、编号、修整、CREDITS），provider 层新增 `elevenlabs_sfx`。ComfyUI 新增三个节点，`ga run/regen` 照旧经由 ComfyUI 跑预设，`ga fix/qc/final/compare` 在本机直接调用核心库。

**Tech Stack:** Python 3.12、numpy、Pillow、requests、标准库 `wave`/`subprocess`；ffmpeg（解码 mp3）；ComfyUI 的 AUDIO 类型（torch）；页面脚本 ES 模块。

**Spec:** `docs/design/2026-12-10-sound-effects.md`

## Global Constraints

- 检查：`uv run pytest -q -W error`、`uv run mypy`、`uv run ruff check` 全部 0 错 0 告警，不用 ignore/noqa。
- 不加 Python 依赖；核心库不 import torch。
- 输出 wav：单声道、44100 Hz、16 位。
- 默认值：`silence_db=-50`、淡入 2 毫秒、淡出 8 毫秒、`loudness=-16`、`peak_db=-1`、请求秒数 = max(0.5, 目标+0.3) 按 0.1 向上取整、截断窗口 ±0.05 秒、判定：时长差 > 0.1 秒、开头静音 > 5 毫秒、峰值 > peak_db+0.1、削波样本数 > 0。
- 厂商、模型名、单价、授权只在配置里；密钥环境变量 `ELEVENLABS_API_KEY`，不读不打印。
- 节点说明文字用大白话；提交信息中文、无 AI 署名，`类型(范围): 说明`，按功能分批。

## Review Focus

- 编辑器里「按处理参数重做这条」不能触发出音效节点：lazy 输入 + `source` 非空时不向上游要。测试：`check_lazy_status` 在 `source` 非空时返回 `[]`。
- 接口返回的是 JSON 错误而不是音频：报上游错误带报文片段。测试：provider 收到 `application/json` 时抛 `UpstreamError`。
- 声音全程很轻（全低于 −50 dB）或比目标还短：不能截成空的。测试：`process` 对全静音输入返回至少 1 毫秒、不报错，`measure` 把它标成不合格。
- 已有 `<名>_00003.wav` 和 `<名>_00001.png` 混在同一目录：编号按 wav 系列取下一个且不覆盖。测试：`next_number` 返回 4。
- 找不到 ffmpeg 时给出中文提示而不是堆栈。测试：`decode` 在 ffmpeg 路径无效时抛 `InputError("no_ffmpeg")`。

---

### Task 1: 配置、账本、ElevenLabs provider、Router.sound

**Files:** Modify `src/game_art/config.py`、`ledger.py`、`providers/base.py`、`providers/registry.py`、`providers/router.py`、`config/config.example.yaml`；Create `providers/elevenlabs_sfx.py`；Test `tests/providers/test_elevenlabs_sfx.py`、`tests/test_ledger.py`、`tests/providers/test_router.py`。

**Interfaces — Produces:**
- `Pricing.per_second: float = 0`；`ProviderConfig.license: dict[str, str] | None`；`Settings.ffmpeg: str = ""`。
- `LedgerEntry.kind` 增加 `"sound"`，新字段 `seconds: float = 0`；`Ledger.record(..., seconds=0.0)`，费用加 `seconds * per_second`。
- `SoundRequest(prompt: str, duration: float, params: dict)`；`SoundResult(data: bytes, format: str, seconds: float, raw: dict)`；`class SoundProvider(Protocol): name; def sound(self, req, *, model) -> SoundResult`。
- `ElevenLabsSFXProvider(name, cfg, api_key)`；`registry.get_sound_provider(settings, name) -> SoundProvider`。
- `Router.sound(profile, req, *, tag) -> tuple[SoundResult, Target]`（顺序尝试、记账 kind="sound", seconds=req.duration）。

- [ ] 测试：请求 URL `…/sound-generation?output_format=mp3_44100_128`、头 `xi-api-key`、体 `text/duration_seconds/model_id/prompt_influence/loop=false`；返回 `audio/mpeg` 字节；返回 JSON 时 `UpstreamError`；账本费用 = 0.5×0.002。
- [ ] 实现，跑测试通过，三项检查，提交 `feat(providers): ElevenLabs 音效接口和按秒计价`。

### Task 2: audio.py

**Files:** Create `src/game_art/audio.py`、`tests/test_audio.py`。

**Interfaces — Produces:**
- `SR = 44100`；`Audio = npt.NDArray[np.float32]`（单声道）。
- `find_ffmpeg(configured: str = "") -> str`；`decode(data: bytes, fmt: str, *, ffmpeg: str = "") -> Audio`（重采样到 SR、单声道）。
- `resample(x, sr_from, sr_to) -> Audio`（线性插值即可）。
- `ProcessParams`（pydantic：silence_db、fade_in_ms、fade_out_ms、loudness、peak_db、trim_start_ms=0、length=0、pitch=0、gain_db=0）。
- `process(x, target_s, p) -> tuple[Audio, dict]`；`loudness(x) -> float`（K 加权均方，近似 LUFS）。
- `QCLimits`（max_diff=0.1、max_lead_ms=5、peak_margin=0.1）；`measure(x, target_s, p: ProcessParams, limits) -> dict`（`kind/ok/fails/metrics`）。
- `preview(x, qc, title) -> Image.Image`；`compare(images, names) -> Image.Image`；`write_wav(path, x)`、`read_wav(path) -> Audio`。

- [ ] 测试：合成"5 毫秒静音 + 0.6 秒衰减噪声"，`process(target=0.2)` 后时长在 0.15–0.25、开头静音 ≤ 5 毫秒、峰值 ≤ −1 dB；全静音输入不报错；`measure` 对削波输入给出 fails；wav 读写往返；`preview` 尺寸；`decode` 的 pcm 路径与 no_ffmpeg 错误。
- [ ] 实现，提交 `feat(audio): 音效的本机处理、测量和波形频谱图`。

### Task 3: 清单时长、音效扩写、sound.py、assets 认 wav

**Files:** Modify `briefs.py`（`duration`，`asset_type==sound_effect` 时必填 0.1–4）、`steps.py`（`ASSET_TYPES["sound_effect"]`，`expand_prompt` 按它换模板 `prompts/expand_sfx.md`，negative 为空）、`assets.py`（`checked_asset(path, suffixes=(".png",))`、`finalize` 按源后缀）、`routes.py`（`briefs_items` 带 `duration`；`save_final` 认 wav）；Create `sound.py`、`prompts/expand_sfx.md`、`tests/test_sound.py`。

**Interfaces — Produces:**
- `sound.requested_seconds(target: float) -> float`；`sound.next_number(folder, name) -> int`；`sound.save_candidate(folder, name, src: Audio, y: Audio, record: dict) -> Path`（写 wav、`.src.wav`、`.json`、`.preview.png`）；`sound.fix_file(wav: Path, ops: dict) -> Path`；`sound.requalify(wav: Path) -> dict`（重测重画写回）；`sound.credits_line(final_wav, record) -> str`；`sound.finalize(wav, name, force) -> tuple[Path, Path|None, str]`。

- [ ] 测试：requested_seconds(0.15)=0.5、(0.4)=0.7、(1.0)=1.3；next_number 混合目录；fix_file 从 src 重算、新编号、原文件不变、记录 from/fix；credits_line 格式；briefs 缺 duration 报错。
- [ ] 实现，提交 `feat(sound): 音效候选的保存、修整、定稿和清单时长`。

### Task 4: 节点、页面脚本、工作流

**Files:** Create `comfy_nodes/nodes/sound_generate.py`、`sound_process.py`、`sound_save.py`、`comfy_nodes/web/save_sound.js`、`workflows/sound/sound_effect.json`；Modify `comfy_nodes/tensors.py`（`audio_to_np`、`np_to_audio`）、`nodes/__init__.py`、`web/prompt_expand.js`（选中带 `duration` 的项时填 `GASoundGenerate.duration`）、`tests/comfy_nodes/test_nodes.py`、`tests/test_workflows.py`。

- [ ] 测试：生成节点用假 router 输出 AUDIO 和 meta（cost=0.5×0.002、license）；处理节点 `check_lazy_status` 在 `source` 非空时 `[]`、从 src 读；保存节点写文件、`ui.ga_files`；工作流可加载并通过 `--dry-run`。
- [ ] 实现，提交 `feat(comfy): 音效节点和 sound_effect 工作流`。

### Task 5: 命令行与估价

**Files:** Modify `cli/app.py`（fix/regen/qc/final 按后缀分流，`compare` 新命令，config check 检查 ffmpeg 和密钥变量）、`cli/preset.py`（`apply_item` 填 `gen.duration`；regen 对 wav 的记录）、`estimate.py`（`GASoundGenerate`）；Test `tests/cli/test_sound_cli.py`、`tests/test_estimate.py`。

- [ ] 测试：`ga fix x.wav --gain -3 --json` 产生新编号；`ga qc`、`ga final` 输出 credits；`ga fix x.wav --issue 1` 报错；估价 0.15 秒 = 文字 + 0.001。
- [ ] 实现，提交 `feat(cli): 命令行支持音效`。

### Task 6: 示例和文档

- [ ] `examples/sound/briefs.yaml`（四条）、`examples/sound/style_card.yaml`；README "出音效"一节和示例表；CLAUDE.md 节点表、原理、改哪里、命令表。三项检查，提交 `docs: 出音效的用法和实现说明`。
