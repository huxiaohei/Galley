// 「审阅」节点上的面板：每段视频的初检得分、没过的项、看图质检的问题，以及三个按钮。
//
// 和「质检结果」一样，下游的决定要改上游的控件，所以不走连线，由这个脚本直接改：
// · 接受这段：把上游「视频初检」的 take 填成第几段，再排队运行（后面几步都换成这段）。
// · 带意见重拍：把勾选的修正语句写进上游「动作扩写」的 fixes、意见追加到 feedback，再排队运行。
//   提示词变了，「图生视频」会按新提示词补一段（要花钱），旧的几段还在。
// · 只重剪：直接排队运行。剪辑、后期的参数在各自的节点上改，视频不重新生成，不花钱。
import { app } from "../../../scripts/app.js";

const NODE_CLASS = "GalleyAnimReview";
const GATES_CLASS = "GalleyAnimGates";
const EXPAND_CLASS = "GalleyMotionExpand";
const STYLE_ID = "galley-anim-review-style";
const CSS = `
.ga-anim { font-size: 12px; line-height: 1.45; color: var(--fg-color, #ddd); padding: 4px 2px; box-sizing: border-box;
  width: 100%; min-width: 0; overflow-x: hidden; overflow-y: auto; overflow-wrap: anywhere; }
.ga-anim-empty { opacity: .6; padding: 8px 4px; }
.ga-anim-take { border: 1px solid var(--border-color, #555); border-radius: 6px; padding: 4px 6px; margin: 4px 0; }
.ga-anim-take.on { border-color: var(--p-primary-color, #4a90e2); }
.ga-anim-take .h { display: flex; gap: 6px; align-items: center; justify-content: space-between; font-weight: 600; }
.ga-anim-take .bad { color: #e5734f; }
.ga-anim-take .ok { color: #58b368; }
.ga-anim-row { display: flex; gap: 6px; align-items: flex-start; padding: 1px 0; cursor: pointer; }
.ga-anim-row input { margin-top: 3px; flex: none; }
.ga-anim-head { font-weight: 600; margin: 6px 0 2px; }
.ga-anim textarea { width: 100%; box-sizing: border-box; min-height: 40px; resize: vertical; margin-top: 4px;
  background: var(--comfy-input-bg, #222); color: inherit; border: 1px solid var(--border-color, #555);
  border-radius: 4px; padding: 4px; font: inherit; }
.ga-anim-actions { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-top: 6px; }
.ga-anim button { cursor: pointer; border-radius: 4px; border: 1px solid var(--border-color, #555); padding: 3px 10px;
  background: var(--comfy-input-bg, #222); color: inherit; font: inherit; }
.ga-anim button.primary { background: var(--p-primary-color, #4a90e2); border-color: transparent; color: #fff; }
.ga-anim-hint { opacity: .65; }
`;

const toast = (severity, detail) =>
  app.extensionManager?.toast?.add({ severity, summary: "动画审阅", detail, life: 7000 });
const widget = (node, name) => node.widgets?.find((w) => w.name === name);

function el(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node[key] = value;
  }
  for (const child of children) if (child) node.append(child);
  return node;
}

// ---------------------------------------------------------------- 纯函数（可在浏览器里单独验证）
// 后台的结果 → 面板状态。默认勾选"接受的那段"建议的修正语句里还没用过的。
export function buildState(payload) {
  const takes = payload?.takes ?? [];
  const current = takes.find((t) => t.index === payload?.accepted) ?? takes[takes.length - 1];
  const used = new Set(payload?.fixes ?? []);
  const checked = {};
  for (const cid of current?.suggested ?? []) checked[cid] = !used.has(cid);
  return { ...payload, checked, note: "" };
}

// 写回「动作扩写」的 fixes：已有的加上这次勾选的，去重、保持顺序。
export function mergeFixes(existing, picked) {
  const out = String(existing ?? "").split(/[,，]/).map((s) => s.trim()).filter(Boolean);
  for (const cid of picked) if (!out.includes(cid)) out.push(cid);
  return out.join(",");
}

// 追加到 feedback：一行一条，已有的不重复。
export function mergeFeedback(existing, lines) {
  const out = String(existing ?? "").split("\n").map((s) => s.trim()).filter(Boolean);
  for (const line of lines) {
    const text = String(line ?? "").trim();
    if (text && !out.includes(text)) out.push(text);
  }
  return out.join("\n");
}

export function takeTitle(take) {
  const score = take.score == null ? "未检" : `得分 ${take.score.toFixed(2)}`;
  return `第 ${take.index + 1} 段 · ${take.file} · ${score}`;
}

// ---------------------------------------------------------------- 找上游节点
function findUp(node, cls) {
  const seen = new Set();
  const queue = [node];
  while (queue.length) {
    const cur = queue.shift();
    if (!cur || seen.has(cur.id)) continue;
    seen.add(cur.id);
    if (cur.comfyClass === cls) return cur;
    for (let i = 0; i < (cur.inputs?.length ?? 0); i++) queue.push(cur.getInputNode?.(i));
  }
  const all = (app.graph?._nodes ?? []).filter((n) => n.comfyClass === cls);
  return all.length === 1 ? all[0] : null;
}

function setWidget(node, name, value) {
  const w = widget(node, name);
  if (!w) return false;
  w.value = value;
  w.callback?.(value);
  node.setDirtyCanvas?.(true, true);
  return true;
}

// ---------------------------------------------------------------- 画面板
function render(node, root) {
  const state = node.properties?.galley_anim;
  root.replaceChildren();
  if (!state?.takes?.length) {
    root.append(el("div", { class: "ga-anim-empty", text: "运行后这里列出每段视频的得分和问题。" }));
    return;
  }
  const labels = state.labels ?? {};
  for (const take of state.takes) {
    const on = take.index === state.accepted;
    const box = el("div", { class: `ga-anim-take${on ? " on" : ""}` });
    const accept = el("button", {
      text: on ? (state.pinned ? "已接受" : "自动选中") : "接受这段",
      disabled: on && state.pinned,
      onclick: async () => {
        const gates = findUp(node, GATES_CLASS);
        if (!gates || !setWidget(gates, "take", take.index + 1)) {
          toast("error", "没找到上游的「视频初检」节点，没法指定用哪一段。");
          return;
        }
        await app.queuePrompt(0, 1);
      },
    });
    box.append(el("div", { class: "h" }, [el("span", { text: takeTitle(take) }), accept]));
    const failed = take.failed?.length ? take.failed.join("、") : "无";
    box.append(el("div", { class: take.failed?.length ? "bad" : "ok", text: `初检没过：${failed}` }));
    for (const issue of take.issues ?? []) {
      box.append(el("div", { text: `${issue.level === "must" ? "必须改" : "建议"}：${issue.text}` }));
    }
    root.append(box);
  }
  const current = state.takes.find((t) => t.index === state.accepted);
  const suggested = current?.suggested ?? [];
  root.append(el("div", { class: "ga-anim-head", text: "重拍时加的修正语句" }));
  if (!suggested.length) root.append(el("div", { class: "ga-anim-hint", text: "这段没有建议的修正语句，可以只写意见。" }));
  for (const cid of suggested) {
    const box = el("input", {
      type: "checkbox", checked: !!state.checked?.[cid],
      onchange: () => { state.checked[cid] = box.checked; },
    });
    root.append(el("label", { class: "ga-anim-row" }, [box, el("span", { text: labels[cid] ?? cid })]));
  }
  const note = el("textarea", { placeholder: "还想改什么，一行一条（会交给动作扩写）", value: state.note ?? "" });
  note.addEventListener("input", () => { state.note = note.value; });
  root.append(note);
  const retake = el("button", {
    class: "primary", text: "带意见重拍",
    onclick: async () => {
      const expand = findUp(node, EXPAND_CLASS);
      if (!expand || !widget(expand, "fixes")) {
        toast("error", "没找到上游的「动作扩写」节点。手写提示词的工作流请直接改提示词再运行。");
        return;
      }
      const picked = Object.entries(state.checked ?? {}).filter(([, on]) => on).map(([cid]) => cid);
      const lines = String(state.note ?? "").split("\n");
      if (!picked.length && !lines.some((l) => l.trim())) {
        toast("warn", "先勾一条修正语句或写一句意见。");
        return;
      }
      setWidget(expand, "fixes", mergeFixes(widget(expand, "fixes").value, picked));
      setWidget(expand, "feedback", mergeFeedback(widget(expand, "feedback")?.value, lines));
      const gates = findUp(node, GATES_CLASS);
      if (gates) setWidget(gates, "take", 0); // 新拍的一段出来后自动挑分最高的
      state.note = "";
      await app.queuePrompt(0, 1);
    },
  });
  const recut = el("button", { text: "只重剪", onclick: () => app.queuePrompt(0, 1) });
  root.append(el("div", { class: "ga-anim-actions" }, [retake, recut,
    el("span", { class: "ga-anim-hint", text: "重拍要生成新视频，会花钱；只重剪不花钱。" })]));
}

function fitNode(node) {
  requestAnimationFrame(() => {
    const want = node.computeSize?.();
    if (want && node.size && want[1] > node.size[1]) node.setSize?.([node.size[0], want[1]]);
    node.setDirtyCanvas?.(true, true);
  });
}

app.registerExtension({
  name: "Galley.AnimReview",
  setup() {
    if (!document.getElementById(STYLE_ID)) document.head.append(el("style", { id: STYLE_ID, textContent: CSS }));
  },
  nodeCreated(node) {
    if (node.comfyClass !== NODE_CLASS) return;
    const root = el("div", { class: "ga-anim" });
    const PANEL_MARGIN = 10;
    node.addDOMWidget?.("galley_anim_panel", "galley_anim_panel", root, {
      serialize: false,
      hideOnZoom: false,
      onDraw: () => { root.style.maxWidth = `${Math.max(120, Math.round((node.size?.[0] ?? 0) - PANEL_MARGIN * 2))}px`; },
      getMinHeight: () => Math.min(Math.max(root.scrollHeight, 60), 520),
    });
    const redraw = () => { render(node, root); fitNode(node); };
    const executed = node.onExecuted?.bind(node);
    node.onExecuted = function (message) {
      executed?.(message);
      const payload = message?.galley_anim?.[0];
      if (!payload) return;
      node.properties = node.properties ?? {};
      node.properties.galley_anim = buildState(payload);
      redraw();
    };
    const configured = node.onConfigure?.bind(node);
    node.onConfigure = function (info) {
      configured?.(info);
      redraw();
    };
    redraw();
  },
});
