// 「保存音效」节点特有的按钮（选文件夹、定稿、另存在 save_asset.js 里，两个保存节点共用）：
// - 「按处理参数重做这条」：先在上游「本机处理」节点上改参数（截头、长度、音量、变调……），再点这个按钮。
//   脚本把这个节点最近保存的那一条候选的路径写进「本机处理」的 source，排队运行一次，马上清空 source。
//   「本机处理」看到 source 不为空，就不向上游要声音，扩写和出音效都不运行，不花钱；
//   结果从那条候选的原始声音（.src.wav）重新算，存成下一个编号，原来那条不动。
import { app } from "../../../scripts/app.js";

const SAVE_CLASS = "GalleySaveSound";
const PROCESS_CLASS = "GalleySoundProcess";

const widget = (node, name) => node.widgets?.find((w) => w.name === name);
const toast = (severity, detail) =>
  app.extensionManager?.toast?.add({ severity, summary: "保存音效", detail, life: 7000 });

function setWidget(node, name, value) {
  const w = widget(node, name);
  if (!w) return false;
  w.value = value;
  w.callback?.(value);
  node.setDirtyCanvas?.(true, true);
  return true;
}

// 顺着输入连线往上游找「本机处理」节点
export function findProcess(node) {
  const seen = new Set();
  const queue = [node];
  while (queue.length) {
    const cur = queue.shift();
    if (!cur || seen.has(cur.id)) continue;
    seen.add(cur.id);
    if (cur.comfyClass === PROCESS_CLASS) return cur;
    for (let i = 0; i < (cur.inputs?.length ?? 0); i++) queue.push(cur.getInputNode?.(i));
  }
  return null;
}

// 最近保存的那一条（后台给的完整路径）
export const lastSaved = (node) => {
  const files = node.properties?.galley_files ?? [];
  return files.length ? String(files[files.length - 1]) : "";
};

async function redo(node) {
  const path = lastSaved(node);
  if (!path) {
    toast("warn", "还没有保存过音效：请先正常运行一次，再改参数重做。");
    return;
  }
  const proc = findProcess(node);
  if (!proc) {
    toast("error", "上游没有连着「本机处理」节点，没法重做。");
    return;
  }
  if (!setWidget(proc, "source", path)) {
    toast("error", "「本机处理」节点上没有 source 这一栏：节点代码更新后需要重启 ComfyUI，并重新放一个「本机处理」节点。");
    return;
  }
  try {
    await app.queuePrompt(0, 1);
    toast("info", `按现在的处理参数重做 ${path.split(/[\\/]/).pop()}，只在本机算，不花钱。`);
  } finally {
    setWidget(proc, "source", ""); // 只对这一次运行有效
  }
}

app.registerExtension({
  name: "Galley.SaveSound",
  nodeCreated(node) {
    if (node.comfyClass !== SAVE_CLASS) return;
    const b = node.addWidget("button", "按处理参数重做这条", null, () => redo(node));
    b.serialize = false;
    b.options = { ...(b.options ?? {}), serialize: false };
    b.tooltip = "先在「本机处理」上改参数，再点这里：用刚保存的那一条的原始声音按新参数重算，存成下一个编号。不重新出音效，不花钱。";
  },
});
