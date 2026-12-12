"""动画的批量：一个角色的几个动作一次做完。

    process（一次处理一个动作：扩写 → 生成 → 初检 → 抠图、对位、后期、剪辑 → 审阅）
       │  初检没过、还能重拍、预算够：加上对应的修正语句，回到 process 再拍
       ▼  全部处理完
    select（停下来等人接受：每个动作选用第几段）──▶ finalize（导出动画包、阵容核对、合成 Godot 资源）

和出图的批量共用命令（galley batch start / status / select / rerun / resume）、批次目录的锁和断点，
清单里写 kind: anim 就走这里。每段视频生成后立刻记进动作目录的 anim.json，进程被杀后续跑时同一个提示词
不会再生成一次，所以已经花的钱不会重花。ComfyUI 的图不能成环，自动重拍的循环只在这里做。
"""
from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict, cast

import yaml
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, StateSnapshot, interrupt
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field, ValidationError, field_validator

from galley.anim import job as J
from galley.anim import pipeline, runner
from galley.anim.briefs import load_anim_briefs
from galley.batch.image_graph import BatchStatus, ItemStatus, NumberEntry, _halts_run
from galley.batch.manifest import _check_id, _resolve
from galley.batch.store import BatchStore
from galley.core import files
from galley.core.config import Settings, load_settings
from galley.core.errors import BudgetExceeded, GalleyError, InputError
from galley.core.ledger import Ledger
from galley.prompting.motion import clauses_for_gates
from galley.providers.router import Router

JSON = dict[str, Any]
App = CompiledStateGraph["AnimState", Any, "AnimState", "AnimState"]
Stage = Literal["interrupted", "awaiting_budget", "awaiting_selection", "finished"]
Status = Literal["pending", "generated", "needs_review", "selected", "failed"]
KIND = "anim"


class AnimManifest(BaseModel):
    """动画批次清单（kind: anim）。动作取自动作清单，items 不写时做清单里的全部动作。"""

    kind: Literal["anim"]
    batch_id: str
    briefs: Path
    items: list[str] = Field(default_factory=list)
    style_card: Path | None = None
    takes: int = Field(1, ge=1, le=4)          # 每次拍几段
    max_retakes: int = Field(3, ge=0, le=6)    # 每个动作最多重拍几次
    retake_on_qc: bool = False                 # 看图质检挑出的问题也触发自动重拍（准确率没验证过，默认只提示）
    qc: bool = True
    finish: str = ""
    formats: list[str] = Field(default_factory=lambda: ["png", "webm"])
    godot: bool = True
    budget: float | None = Field(None, ge=0)

    @field_validator("batch_id")
    @classmethod
    def _bid(cls, v: str) -> str:
        return _check_id(v, "batch_id")


def is_anim_manifest(path: Path) -> bool:
    try:
        raw = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return False
    return isinstance(raw, dict) and raw.get("kind") == KIND


def is_anim_batch(batch_dir: Path) -> bool:
    spec = BatchStore(batch_dir).spec_path
    try:
        return bool(spec.is_file() and json.loads(spec.read_text(encoding="utf-8")).get("kind") == KIND)
    except ValueError:
        return False


def load_anim_manifest(path: Path) -> AnimManifest:
    path = Path(path).expanduser()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise InputError("bad_manifest", f"读取批次清单失败：{path}（{e}）") from e
    base = path.resolve().parent
    for key in ("briefs", "style_card"):
        if key in raw:
            raw[key] = _resolve(raw[key], base)
    try:
        m = AnimManifest.model_validate(raw)
    except ValidationError as e:
        msgs = "；".join(f"{'.'.join(map(str, err['loc'])) or '清单'}: {err['msg']}" for err in e.errors())
        raise InputError("bad_manifest", f"动画批次清单不合法：{path}：{msgs}") from e
    briefs = load_anim_briefs(m.briefs)
    if not m.items:
        m.items = [a.id for a in briefs.actions]
    for item in m.items:
        briefs.get(item)
    if set(m.formats) - {"png", "webm"} or not m.formats:
        raise InputError("bad_manifest", "formats 只能是 png、webm")
    return m


class Item(TypedDict):
    brief: str
    attempts: int            # 已经拍了几轮
    fixes: list[str]         # 当前用的修正语句
    n: int                   # 当前提示词要几段（重跑时加）
    job: str | None
    takes: list[JSON]        # [{file, score, kept, qc_ok, preview}]
    status: Status
    error: str | None


class AnimState(TypedDict):
    items: dict[str, Item]
    current: str | None
    budget: float | None
    numbers: list[list[Any]]   # 编号 n → [动作, 第几段（从 1 数）]
    selection: dict[str, list[int]] | None
    sheet_path: str | None
    result: JSON | None


@dataclass
class Deps:
    settings: Settings
    ledger: Ledger
    router: Any
    chain: Any = runner.run_chain   # 测试时换成替身


def default_deps() -> Deps:
    s = load_settings()
    ledger = Ledger.from_settings(s)
    return Deps(settings=s, ledger=ledger, router=Router(s, ledger))


def _jobs_root(store: BatchStore) -> Path:
    return store.root / "anim"


def _options(m: AnimManifest, store: BatchStore, item_id: str, it: Item) -> runner.RunOptions:
    return runner.RunOptions(briefs=str(m.briefs), item=item_id, root=str(_jobs_root(store)), brief=it["brief"],
                             style=str(m.style_card) if m.style_card else "", n=it["n"], finish=m.finish, qc=m.qc)


def _pending(state: AnimState) -> str | None:
    return next((i for i, it in state["items"].items() if it["status"] == "pending"), None)


def _verdict(job: J.AnimJob) -> tuple[list[JSON], int, bool, list[str], list[str]]:
    """各段视频的摘要、选用的那段、它过没过、初检没过的项、质检里 must 级问题对应的修正语句。"""
    record = job.read()
    chosen, take = job.accepted_take()
    review = record.steps.get(pipeline.REVIEW)
    preview = str(review.result.get("preview")) if review else ""
    takes = [{"file": str(job.path(t.file)), "score": t.score, "kept": (t.gates or {}).get("status") == "kept",
              "qc_ok": (t.qc or {}).get("ok", True), "preview": preview if i == chosen else ""}
             for i, t in enumerate(record.takes)]
    failed = [str(g) for g in (take.gates or {}).get("gates") or []]   # 换算成修正语句库的分类
    must = [str(i.get("clause")) for i in (take.qc or {}).get("issues") or []
            if i.get("level") == "must" and i.get("clause")]
    ok = (take.gates or {}).get("status") == "kept" and bool((take.qc or {}).get("ok", True))
    return takes, chosen, ok, failed, must


def build_graph(m: AnimManifest, store: BatchStore, deps: Deps) -> StateGraph[AnimState, Any, AnimState, AnimState]:
    prefix = f"{m.batch_id}/"

    def await_budget(budget: float | None) -> float | None:
        while True:
            try:
                deps.ledger.check_budget(prefix, budget)
                return budget
            except BudgetExceeded as e:
                value = interrupt({"reason": "budget", "spent": e.details["spent"], "budget": budget})
                budget = float(value["budget"])

    def process(state: AnimState) -> JSON:
        item_id = _pending(state)
        if item_id is None:
            return {"current": None}
        it = cast(Item, dict(state["items"][item_id]))
        budget = await_budget(state["budget"])
        tag = f"{prefix}{item_id}/{it['attempts'] + 1}"
        opts = _options(m, store, item_id, it)
        try:
            job = runner.step_errors(lambda: deps.chain(opts, deps.router, tag=tag, fixes=list(it["fixes"]),
                                                        feedback="", qc=m.qc))
        except GalleyError as e:
            if _halts_run(e):
                e.details["resume"] = f"galley batch resume {store.root}"
                raise
            it.update({"attempts": it["attempts"] + 1, "status": "failed", "error": e.message})
            return {"items": {**state["items"], item_id: it}, "current": None, "budget": budget}
        takes, _chosen, ok, failed, must = _verdict(job)
        action = job.read().action
        more = clauses_for_gates(failed, action=action.action if action else "")
        if m.retake_on_qc:
            more += [c for c in must if c not in more]
        fixes = list(dict.fromkeys([*it["fixes"], *more]))
        attempts = it["attempts"] + 1
        if ok:
            status: Status = "generated"
        elif attempts <= m.max_retakes and fixes != it["fixes"]:
            status = "pending"          # 加了新的修正语句，再拍一轮
        else:
            status = "needs_review"     # 修正语句用尽或次数用完：交给人看
            fixes = it["fixes"]         # 没有再拍：记的是这次实际用的修正语句
        it.update({"attempts": attempts, "fixes": fixes, "job": str(job.dir), "takes": takes, "status": status,
                   "error": None})
        return {"items": {**state["items"], item_id: it}, "current": item_id, "budget": budget}

    def sheet(state: AnimState) -> JSON:
        numbers: list[list[Any]] = []
        rows: list[tuple[str, Path]] = []
        for item_id, it in state["items"].items():
            if it["status"] in ("generated", "needs_review") and it["job"]:
                for j in range(len(it["takes"])):
                    numbers.append([item_id, j + 1])
                review = J.open_job(Path(it["job"])).read().steps.get(pipeline.REVIEW)
                if review:
                    rows.append((item_id, Path(str(review.result["sheet"]))))
        path = store.root / "sheets" / "selection.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        _stack(rows, path)
        return {"numbers": numbers, "sheet_path": str(path)}

    def select(state: AnimState) -> JSON:
        value = interrupt({"reason": "selection", "sheet": state["sheet_path"]})
        if isinstance(value, dict) and "rerun" in value:
            items = dict(state["items"])
            for item_id in value["rerun"]:
                it = cast(Item, dict(items[item_id]))
                it.update({"status": "pending", "attempts": 0, "n": it["n"] + m.takes, "error": None,
                           "brief": value.get("brief") or it["brief"]})
                items[item_id] = it
            return {"items": items, "selection": None}
        return {"selection": resolve_selection(state, value)}

    def finalize(state: AnimState) -> JSON:
        packages: list[str] = []
        jobs: list[J.AnimJob] = []
        out: JSON = {"actions": {}}
        items = dict(state["items"])
        for item_id, picked in (state["selection"] or {}).items():
            it = cast(Item, dict(items[item_id]))
            folder = Path(str(it["job"]))
            pipeline.accept(J.open_job(folder), picked[0] - 1)
            opts = _options(m, store, item_id, it)
            job = runner.step_errors(lambda o=opts: deps.chain(o, None, tag="anim/final"))
            job = runner.step_errors(lambda j=job: pipeline.export(j, formats=tuple(m.formats)))
            done = job.read().steps[pipeline.PACKAGE].result
            packages.append(str(done["package"]))
            jobs.append(job)
            out["actions"][item_id] = {"take": picked[0], "package": done["package"]}
            it["status"] = "selected"
            items[item_id] = it
        if jobs:
            out["cast"] = runner.step_errors(lambda: pipeline.cast_check(jobs))
        if m.godot and packages:
            from galley.anim.export_godot import export_godot

            target = store.final_dir / "godot"
            if target.exists():
                shutil.rmtree(target)
            character = J.open_job(Path(packages[0]).parent).read().character
            export_godot(packages, target, name=character)
            out["godot"] = str(target)
        out["cost"] = deps.ledger.spent(prefix)
        files.write_json(store.manifest_path, out, no_clobber=False)
        return {"items": items, "result": out}

    g: StateGraph[AnimState, Any, AnimState, AnimState] = StateGraph(AnimState)
    for name, fn in (("process", process), ("sheet", sheet), ("select", select), ("finalize", finalize)):
        g.add_node(name, fn)
    g.add_edge(START, "process")
    g.add_conditional_edges("process", lambda s: "process" if _pending(s) else "sheet", ["process", "sheet"])
    g.add_edge("sheet", "select")
    g.add_conditional_edges("select", lambda s: "process" if _pending(s) else "finalize", ["process", "finalize"])
    g.add_edge("finalize", END)
    return g


def _stack(rows: list[tuple[str, Path]], out: Path, *, label: int = 24) -> None:
    """每个动作的接触表上下摞在一起，左上角写动作名：挑选时一张图看完整个角色。"""
    sheets = []
    for name, path in rows:
        with Image.open(path) as im:
            sheets.append((name, im.convert("RGB")))
    width = max((sheet.width for _n, sheet in sheets), default=320)
    height = sum(sheet.height + label for _n, sheet in sheets) or label
    canvas = Image.new("RGB", (width, height), (40, 40, 40))
    draw = ImageDraw.Draw(canvas)
    y = 0
    for name, sheet in sheets:
        draw.text((6, y + 5), name, fill=(240, 240, 240))
        canvas.paste(sheet, (0, y + label))
        y += sheet.height + label
    canvas.save(out)


def resolve_selection(state: AnimState, value: Any) -> dict[str, list[int]]:
    """{"pick_numbers": [全局编号]} 或 {"pick": {动作: [第几段]}} → 每个可选动作恰好选一段。"""
    if not isinstance(value, dict):
        raise InputError("bad_selection", "选择无效")
    picks: dict[str, list[int]] = {}
    problems: list[str] = []
    for n in value.get("pick_numbers") or []:
        if not 1 <= int(n) <= len(state["numbers"]):
            problems.append(f"没有编号 {n}")
            continue
        item_id, j = state["numbers"][int(n) - 1]
        picks.setdefault(item_id, []).append(int(j))
    for item_id, nums in (value.get("pick") or {}).items():
        it = state["items"].get(item_id)
        if it is None:
            problems.append(f"没有动作 {item_id}")
            continue
        for j in nums:
            if not 1 <= int(j) <= len(it["takes"]):
                problems.append(f"{item_id} 没有第 {j} 段")
            picks.setdefault(item_id, []).append(int(j))
    ready = [i for i, it in state["items"].items() if it["status"] in ("generated", "needs_review")]
    for item_id in ready:
        if len(picks.get(item_id, [])) != 1:
            problems.append(f"{item_id} 要恰好选一段（现在选了 {len(picks.get(item_id, []))} 段）")
    for item_id in picks:
        if item_id not in ready:
            problems.append(f"{item_id} 没有可选的视频")
    if problems:
        raise InputError("bad_selection", "选择无效：" + "；".join(problems), {"problems": problems})
    return picks


# ---------------------------------------------------------------- 对外 API（和出图批量同名同返回）
def _config(m: AnimManifest) -> RunnableConfig:
    return {"configurable": {"thread_id": m.batch_id},
            "recursion_limit": len(m.items) * (m.max_retakes + 2) * 3 + 50}


def _save_spec(store: BatchStore, m: AnimManifest) -> None:
    store.root.mkdir(parents=True, exist_ok=True)
    store.spec_path.write_text(m.model_dump_json(indent=2), encoding="utf-8")


@contextmanager
def _opened(batch_dir: Path, deps: Deps, *, lock: bool) -> Iterator[tuple[BatchStore, AnimManifest, App,
                                                                          RunnableConfig]]:
    store = BatchStore(batch_dir)
    if not store.spec_path.is_file():
        raise InputError("not_a_batch", f"不是批次目录（缺少 batch.json）：{store.root}")
    m = AnimManifest.model_validate_json(store.spec_path.read_text(encoding="utf-8"))
    with (store.lock() if lock else nullcontext()), SqliteSaver.from_conn_string(str(store.state_db)) as saver:
        yield store, m, build_graph(m, store, deps).compile(checkpointer=saver), _config(m)


def _waiting(snap: StateSnapshot) -> JSON | None:
    return dict(snap.interrupts[0].value) if snap.interrupts else None


def _stage(snap: StateSnapshot) -> Stage:
    w = _waiting(snap)
    if w:
        return "awaiting_budget" if w["reason"] == "budget" else "awaiting_selection"
    return "interrupted" if snap.next else "finished"


def _status(store: BatchStore, m: AnimManifest, app: App, cfg: RunnableConfig, deps: Deps) -> BatchStatus:
    snap = app.get_state(cfg)
    if not snap.values:
        raise InputError("not_a_batch", f"批次尚未开始运行：{store.root}")
    v, stage = snap.values, _stage(snap)
    prefix, d = f"{m.batch_id}/", store.root
    items = [ItemStatus(id=iid, brief=it["brief"], status=it["status"], attempts=it["attempts"],
                        candidates=len(it["takes"]), error=it["error"],
                        cost=deps.ledger.spent(f"{prefix}{iid}/"), picked=(v["selection"] or {}).get(iid, []))
             for iid, it in v["items"].items()]
    numbers = []
    if stage == "awaiting_selection":
        for n, (iid, j) in enumerate(v["numbers"], 1):
            take = v["items"][iid]["takes"][j - 1]
            numbers.append(NumberEntry(number=n, item_id=iid, label=f"{iid}#{j}", path=take["preview"] or take["file"],
                                       score=take["score"], passed=bool(take["kept"] and take["qc_ok"])))
    next_cmd = {"awaiting_selection": f"galley batch select {d} --item <动作>=<第几段> …（每个动作选一段；"
                                      f"不满意用 galley batch rerun {d} <动作...>）",
                "awaiting_budget": f"galley batch resume {d} --budget <新预算>",
                "interrupted": f"galley batch resume {d}", "finished": None}[stage]
    return BatchStatus(
        batch_id=m.batch_id, batch_dir=str(d), stage=stage, waiting=_waiting(snap), sheet_path=v["sheet_path"],
        cost=deps.ledger.spent(prefix), budget=v["budget"], items=items, numbers=numbers, next_command=next_cmd,
        manifest_path=str(store.manifest_path) if stage == "finished" and store.manifest_path.is_file() else None)


def start_batch(manifest_path: Path, out_root: Path, *, deps: Deps | None = None) -> BatchStatus:
    m = load_anim_manifest(manifest_path)
    store = BatchStore(Path(out_root) / m.batch_id)
    deps = deps or default_deps()
    briefs = load_anim_briefs(m.briefs)
    init: AnimState = {
        "items": {i: {"brief": briefs.get(i).brief, "attempts": 0, "fixes": [], "n": m.takes, "job": None,
                      "takes": [], "status": "pending", "error": None} for i in m.items},
        "current": None, "budget": m.budget, "numbers": [], "selection": None, "sheet_path": None, "result": None}
    with store.lock():
        if store.spec_path.exists() or store.state_db.exists():
            raise InputError("batch_exists", f"批次目录已存在：{store.root}；继续请用 galley batch resume / status")
        _save_spec(store, m)
        with _opened(store.root, deps, lock=False) as (store, m, app, cfg):
            app.invoke(init, cfg)
            return _status(store, m, app, cfg, deps)


def resume_batch(batch_dir: Path, resume_value: JSON | None = None, *, deps: Deps | None = None) -> BatchStatus:
    """resume_value：None（断点续跑）、{"budget": x}、{"pick": …} / {"pick_numbers": …}。"""
    deps = deps or default_deps()
    with _opened(batch_dir, deps, lock=True) as (store, m, app, cfg):
        snap = app.get_state(cfg)
        stage = _stage(snap) if snap.values else None
        if resume_value is None:
            app.invoke(None, cfg)
        else:
            if "budget" in resume_value:
                if stage != "awaiting_budget":
                    raise InputError("not_waiting_budget", f"批次当前不在预算暂停（阶段：{stage}）")
            else:
                if stage != "awaiting_selection":
                    raise InputError("not_waiting_selection", f"批次当前不在等待接受（阶段：{stage}）")
                resolve_selection(cast(AnimState, snap.values), resume_value)  # 先校验，失败不推进
            app.invoke(Command(resume=resume_value), cfg)
        return _status(store, m, app, cfg, deps)


def rerun_batch(batch_dir: Path, item_ids: list[str], brief: str | None = None, *,
                deps: Deps | None = None) -> BatchStatus:
    """等待接受时把几个动作再拍一轮（多拍 takes 段，已有的几段还在）；brief 换掉这些动作的描述。"""
    deps = deps or default_deps()
    with _opened(batch_dir, deps, lock=True) as (store, m, app, cfg):
        snap = app.get_state(cfg)
        stage = _stage(snap) if snap.values else None
        unknown = [i for i in item_ids if i not in (snap.values or {}).get("items", {})]
        if not item_ids or unknown:
            raise InputError("unknown_item", f"动作不存在：{', '.join(unknown) or '（未指定）'}")
        if stage != "awaiting_selection":
            raise InputError("cannot_rerun", f"只能在等待接受时重拍（当前阶段：{stage}）")
        app.invoke(Command(resume={"rerun": list(item_ids), "brief": brief}), cfg)
        return _status(store, m, app, cfg, deps)


def get_status(batch_dir: Path, *, deps: Deps | None = None) -> BatchStatus:
    deps = deps or default_deps()
    with _opened(batch_dir, deps, lock=False) as (store, m, app, cfg):
        return _status(store, m, app, cfg, deps)
