// Tiny DOM helpers. Text is always set via textContent (no HTML injection).
export function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else if (k === "value") el.value = v;
    else if (k === "checked") el.checked = !!v;
    else if (k === "dataset") Object.assign(el.dataset, v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

export function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); return el; }

export function toast(msg, bad = false) {
  const t = h("div", { class: "toast" + (bad ? " bad" : "") }, msg);
  document.getElementById("toasts").append(t);
  setTimeout(() => t.remove(), bad ? 7000 : 3500);
}

export function errText(e) {
  const d = e && e.detail;
  if (!d) return (e && e.message) || "Something went wrong.";
  if (typeof d === "string") return d;
  if (d.message) return d.message + (d.problems ? " " + d.problems.join(" ") : "");
  return JSON.stringify(d);
}

export function problemsBox(e) {
  const d = e && e.detail;
  const items = d && d.problems ? d.problems : [];
  return h("div", { class: "notice bad" }, d && d.message ? d.message : errText(e),
    items.length ? h("ul", {}, items.map((p) => h("li", {}, p))) : null);
}

export function modal(title, body, actions) {
  const back = h("div", { class: "modal-back", onclick: (ev) => { if (ev.target === back) back.remove(); } });
  const close = () => back.remove();
  const box = h("div", { class: "modal", role: "dialog", "aria-modal": "true", "aria-label": title },
    h("h2", {}, title), body, h("div", { class: "row spread" }, h("span"), h("div", { class: "row" }, actions(close))));
  back.append(box);
  document.body.append(back);
  const f = box.querySelector("input,select,textarea,button.primary");
  if (f) f.focus();
  return close;
}

export function confirmDialog(title, text, okLabel = "Confirm", danger = false) {
  return new Promise((resolve) => {
    modal(title, h("p", {}, text), (close) => [
      h("button", { class: "btn", onclick: () => { close(); resolve(false); } }, "Cancel"),
      h("button", { class: "btn primary" + (danger ? " danger" : ""), onclick: () => { close(); resolve(true); } }, okLabel),
    ]);
  });
}

const STATUS = {
  correct: ["good", "✓", "Correct"], incorrect: ["bad", "✗", "Incorrect"], partial: ["warn", "◐", "Partial"],
  unanswered: ["neutral", "–", "Unanswered"], needs_review: ["warn", "!", "Needs review"],
};
export function statusChip(s) {
  const [c, i, l] = STATUS[s] || ["neutral", "", s];
  return h("span", { class: "chip " + c }, i, " ", l);
}

const CONF = {
  high: ["good", "High confidence"], medium: ["info", "Medium confidence"], low: ["warn", "Low confidence"],
  unreadable: ["bad", "Unreadable"], blank: ["neutral", "Blank / missing"],
};
export function confChip(level, conf) {
  const [c, l] = CONF[level] || ["neutral", level];
  return h("span", { class: "chip " + c, title: conf != null ? `Recognition confidence ${(conf * 100).toFixed(0)}%` : "" }, l);
}

const SUB = {
  queued: ["neutral", "Queued"], processing: ["info", "Processing"], graded: ["good", "✓ Graded"],
  needs_review: ["warn", "! Needs review"], finalized: ["good", "✔ Final"], failed: ["bad", "✗ Failed"],
};
export function subChip(s) { const [c, l] = SUB[s] || ["neutral", s]; return h("span", { class: "chip " + c }, l); }

export function fmt(v) {
  if (v === null || v === undefined || v === "") return "—";
  if (Array.isArray(v)) return v.map(fmt).join(" | ");
  if (typeof v === "object") return Object.entries(v).map(([k, x]) => `${k}: ${x}`).join(", ");
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : String(Math.round(v * 100) / 100);
  return String(v);
}
export const pct = (v) => (v === null || v === undefined ? "—" : `${v.toFixed(1)}%`);

// Hover tooltip for chart marks
let tip;
export function attachTip(el, text) {
  el.addEventListener("mousemove", (e) => {
    if (!tip) { tip = h("div", { class: "tooltip" }); document.body.append(tip); }
    tip.textContent = text; tip.style.left = e.clientX + 12 + "px"; tip.style.top = e.clientY + 12 + "px"; tip.style.display = "block";
  });
  el.addEventListener("mouseleave", () => { if (tip) tip.style.display = "none"; });
}
