import { api } from "./api.js";
import { getMeta, onLeave } from "./app.js";
import { dropzone, jobList } from "./assignment.js";
import { clear, confirmDialog, errText, h, problemsBox, toast } from "./ui.js";

const CHOICE_TYPES = new Set(["multiple_choice", "true_false"]);

export async function renderKey(ctx) {
  const { a, body } = ctx;
  const meta = await getMeta();
  let key = null;
  try { key = await api(`/api/assignments/${a.id}/key`); } catch (e) { if (e.status !== 404) throw e; }
  const jobs = (await api(`/api/assignments/${a.id}/jobs`)).filter((j) => j.kind === "analyze_key");
  const running = jobs.find((j) => j.status === "queued" || j.status === "running");
  if (running) return renderKeyProcessing(ctx, jobs);
  if (!key) return renderKeyStart(ctx, jobs);
  return renderEditor(ctx, key, meta, jobs);
}

async function renderKeyProcessing(ctx, jobs) {
  const { a, body } = ctx;
  const docs = await api(`/api/assignments/${a.id}/documents`);
  clear(body).append(h("div", { class: "card stack" }, h("h2", {}, "Reading the answer key…"),
    h("p", { class: "muted" }, "Gradify is straightening the pages, finding question numbers, bubbles and answer lines, and reading the key's answers. This usually takes a few seconds per page."),
    jobList(jobs.slice(0, 3), docs)));
  const t = setTimeout(() => ctx.reload(), 1500);
  onLeave(() => clearTimeout(t));
}

async function renderKeyStart(ctx, jobs) {
  const { a, body } = ctx;
  const others = (await api("/api/assignments")).filter((x) => x.id !== a.id && x.key_confirmed);
  const failed = jobs.find((j) => j.status === "failed");
  const upload = async (files) => {
    if (!files.length) return;
    const fd = new FormData(); fd.append("file", files[0], files[0].name);
    try { await api(`/api/assignments/${a.id}/key/upload`, { method: "POST", form: fd }); ctx.reload(); }
    catch (e) { toast(errText(e), true); }
  };
  const sel = h("select", {}, h("option", { value: "" }, "Choose an assignment…"), others.map((o) => h("option", { value: o.id }, o.title)));
  clear(body).append(h("div", { class: "stack" },
    failed ? h("div", { class: "notice bad" }, `The last upload could not be processed: ${failed.error}`) : null,
    h("div", { class: "card stack" }, h("h2", {}, "Upload the answer key"),
      h("p", { class: "muted" }, "Best: a blank copy of the worksheet with the answers filled in (or a blank worksheet — you can type answers afterwards). Gradify finds the questions and answer areas; you check them before grading."),
      dropzone("Choose or drop the answer key", ".pdf,.jpg,.jpeg,.png", false, upload)),
    h("div", { class: "form-grid" },
      h("div", { class: "card stack" }, h("h3", {}, "Type the key instead"),
        h("p", { class: "small muted" }, "No worksheet file? Enter answers manually. Gradify will then look for question numbers on each student's page (less reliable than with a worksheet)."),
        h("button", { class: "btn", onclick: async () => { await api(`/api/assignments/${a.id}/key/manual`, { method: "POST" }); ctx.reload(); } }, "Create key manually")),
      h("div", { class: "card stack" }, h("h3", {}, "Reuse a previous key"),
        others.length ? [sel, h("button", { class: "btn", onclick: async () => {
          if (!sel.value) return;
          try { await api(`/api/assignments/${a.id}/key/copy`, { method: "POST", body: { from_assignment_id: sel.value } }); ctx.reload(); }
          catch (e) { toast(errText(e), true); }
        } }, "Copy answer key")] : h("p", { class: "small muted" }, "Confirmed keys from your other assignments will appear here.")))));
}

function blankQuestion(n) {
  return { number: String(n), qtype: "short_answer", correct_answer: "", alternatives: [], options: [], points: 1, grading_method: "auto",
    tolerance: 0, tolerance_type: "absolute", partial_credit: false, case_sensitive: false, accept_percent: false, always_review: false,
    notes: null, region: null };
}

function renderEditor(ctx, key, meta) {
  const { a, body } = ctx;
  const qs = key.questions.map((q) => ({ ...q }));
  let nameRegion = key.name_region;
  let selected = qs.length ? 0 : -1;
  let page = 0;
  let drawMode = null; // "blank" | "add_blank" | "option" | "name"
  let dirty = false;
  const nPages = key.template_page_count;
  const report = key.detection_report || {};

  const status = h("div");
  const pageImg = h("img", { alt: "Worksheet page", draggable: "false" });
  const overlay = h("div");
  const view = h("div", { class: "page-view" }, pageImg, overlay);
  const pageTabs = h("div", { class: "row" });
  const list = h("div", { class: "qlist" });
  const drawHint = h("div", { class: "notice info hidden" });

  const markDirty = () => { dirty = true; saveBtn.disabled = false; };

  // ---------- page + overlays
  function showPage(p) {
    page = p;
    if (nPages) pageImg.src = `/api/assignments/${a.id}/key/pages/${p}`;
    clear(pageTabs);
    if (nPages > 1) for (let i = 0; i < nPages; i++) pageTabs.append(h("button", { class: "btn small" + (i === p ? " primary" : ""), onclick: () => showPage(i) }, `Page ${i + 1}`));
    drawOverlay();
  }
  function place(el, b) {
    el.style.left = b[0] * 100 + "%"; el.style.top = b[1] * 100 + "%"; el.style.width = b[2] * 100 + "%"; el.style.height = b[3] * 100 + "%";
    return el;
  }
  function drawOverlay() {
    clear(overlay);
    qs.forEach((q, i) => {
      const r = q.region;
      if (!r || (r.page || 0) !== page) return;
      const sel = i === selected;
      const boxes = r.kind === "choice" ? (r.options || []).map((o) => [o.box, o.label]) : (r.blanks || []).map((b) => [b, null]);
      boxes.forEach(([b, lab], k) => {
        const el = place(h("div", { class: "rbox" + (r.kind === "choice" ? " opt" : "") + (sel ? " sel" : ""), title: `Question ${q.number}`,
          onclick: () => select(i) }), b);
        overlay.append(el);
        if (lab) { const l = place(h("div", { class: "rlabel" + (sel ? " sel" : "") }, lab), [b[0], b[1], 0, 0]); overlay.append(l); }
        if (k === 0) { const l = place(h("div", { class: "rlabel" + (sel ? " sel" : "") }, `Q${q.number}`), [b[0] - 0.035, b[1], 0, 0]); overlay.append(l); }
      });
    });
    if (nameRegion && (nameRegion.page || 0) === page) {
      overlay.append(place(h("div", { class: "rbox name", title: "Student name field" }), nameRegion.box));
      overlay.append(place(h("div", { class: "rlabel" }, "Name"), [nameRegion.box[0], nameRegion.box[1], 0, 0]));
    }
  }

  // ---------- drawing
  let start = null; let ghost = null;
  const rel = (ev) => { const r = view.getBoundingClientRect(); return [(ev.clientX - r.left) / r.width, (ev.clientY - r.top) / r.height]; };
  view.addEventListener("mousedown", (ev) => {
    if (!drawMode) return; ev.preventDefault(); start = rel(ev); ghost = h("div", { class: "drawbox" }); overlay.append(ghost);
  });
  view.addEventListener("mousemove", (ev) => {
    if (!start || !ghost) return; const p = rel(ev);
    place(ghost, [Math.min(start[0], p[0]), Math.min(start[1], p[1]), Math.abs(p[0] - start[0]), Math.abs(p[1] - start[1])]);
  });
  window.addEventListener("mouseup", onUp);
  onLeave(() => window.removeEventListener("mouseup", onUp));
  function onUp(ev) {
    if (!start || !drawMode) { start = null; return; }
    const p = rel(ev);
    const b = [Math.min(start[0], p[0]), Math.min(start[1], p[1]), Math.abs(p[0] - start[0]), Math.abs(p[1] - start[1])].map((x) => Math.round(x * 1e5) / 1e5);
    start = null; if (ghost) ghost.remove(); ghost = null;
    if (b[2] < 0.005 || b[3] < 0.004) return;
    if (drawMode === "name") { nameRegion = { page, box: b }; setDraw(null); markDirty(); drawOverlay(); return; }
    const q = qs[selected]; if (!q) return;
    if (drawMode === "blank" || (drawMode === "add_blank" && (!q.region || q.region.kind !== "text"))) {
      q.region = { page, kind: "text", blanks: [b], box: b }; if (drawMode === "blank") setDraw(null);
    } else if (drawMode === "add_blank") {
      q.region.blanks.push(b);
    } else if (drawMode === "option") {
      if (!q.region || q.region.kind !== "choice" || (q.region.page || 0) !== page) q.region = { page, kind: "choice", options: [], box: b };
      const labels = q.qtype === "true_false" ? ["T", "F"] : "ABCDEFGH".split("");
      const lab = labels[q.region.options.length] || String(q.region.options.length + 1);
      q.region.options.push({ label: lab, box: b, shape: "circle" });
      q.options = q.region.options.map((o) => o.label);
    }
    markDirty(); drawOverlay(); renderList();
  }
  function setDraw(mode, hint) {
    drawMode = mode; view.classList.toggle("drawing", !!mode);
    drawHint.classList.toggle("hidden", !mode);
    clear(drawHint).append(mode ? [hint || "Drag on the page to draw.", " ", h("button", { class: "btn small", onclick: () => setDraw(null) }, "Done")] : "");
  }

  // ---------- question list
  function select(i) { selected = i; drawOverlay(); renderList(); const q = qs[i]; if (q?.region && (q.region.page || 0) !== page) showPage(q.region.page || 0); }

  function answerInput(q) {
    const set = (v) => { q.correct_answer = v; markDirty(); };
    if (q.qtype === "subjective" || q.grading_method === "manual") return h("div", { class: "small muted" }, "Teacher-graded: no answer needed.");
    if (q.qtype === "true_false") {
      return h("select", { onchange: (e) => set(e.target.value) }, h("option", { value: "" }, "Choose…"),
        ["T", "F"].map((v) => h("option", { value: v, selected: String(q.correct_answer).toUpperCase().startsWith(v) }, v === "T" ? "True" : "False")));
    }
    if (q.qtype === "multiple_choice" && q.options && q.options.length) {
      const cur = new Set((Array.isArray(q.correct_answer) ? q.correct_answer : [q.correct_answer]).filter(Boolean).map((x) => String(x).toUpperCase()));
      return h("div", { class: "row" }, q.options.map((o) => h("button", { type: "button", class: "btn small" + (cur.has(o.toUpperCase()) ? " primary" : ""),
        title: "Click to toggle. Select several for multi-answer questions.",
        onclick: () => { cur.has(o) ? cur.delete(o) : cur.add(o); const v = [...cur].sort(); set(v.length === 1 ? v[0] : v.length ? v : ""); renderList(); } }, o)));
    }
    if (q.qtype === "fill_blank") {
      const v = Array.isArray(q.correct_answer) ? q.correct_answer.join(" | ") : q.correct_answer || "";
      return h("input", { value: v, placeholder: "answer 1 | answer 2", oninput: (e) => set(e.target.value.split("|").map((s) => s.trim())) });
    }
    return h("input", { value: q.correct_answer ?? "", placeholder: q.qtype === "numeric" ? "e.g. 3/4 or 0.75" : "Correct answer",
      oninput: (e) => set(e.target.value) });
  }

  function renderList() {
    clear(list);
    qs.forEach((q, i) => {
      const sel = i === selected;
      const typeSel = h("select", { onchange: (e) => { q.qtype = e.target.value; if (q.qtype === "true_false") q.options = ["T", "F"]; markDirty(); renderList(); } },
        Object.entries(meta.question_types).map(([k, l]) => h("option", { value: k, selected: q.qtype === k }, l)));
      const num = h("input", { class: "qnum", value: q.number, "aria-label": "Question number", oninput: (e) => { q.number = e.target.value; markDirty(); } });
      const pts = h("input", { type: "number", min: 0, step: 0.5, value: q.points, oninput: (e) => { q.points = Number(e.target.value); markDirty(); } });
      const regionLabel = !q.region ? h("span", { class: "chip warn" }, "! No answer area")
        : q.region.kind === "choice" ? h("span", { class: "chip neutral" }, `${q.region.options.length} options · p${(q.region.page || 0) + 1}`)
        : h("span", { class: "chip neutral" }, `${q.region.blanks.length} answer area${q.region.blanks.length > 1 ? "s" : ""} · p${(q.region.page || 0) + 1}`);
      const hints = q.region && q.region.detection_notes && q.region.detection_notes.length
        ? h("div", { class: "small muted" }, "Detection: " + q.region.detection_notes.join(" ")) : null;
      const conf = q.detection_confidence != null && q.detection_confidence < 0.6 ? h("span", { class: "chip warn", title: "Automatic detection was unsure" }, "! Check") : null;
      const alts = h("textarea", { placeholder: q.qtype === "fill_blank" ? "One alternative per line, blanks separated by |" : "One accepted alternative per line",
        oninput: (e) => { q.alternatives = e.target.value.split("\n").map((s) => s.trim()).filter(Boolean).map((s) => q.qtype === "fill_blank" ? s.split("|").map((x) => x.trim()) : s); markDirty(); } },
        (q.alternatives || []).map((x) => Array.isArray(x) ? x.join(" | ") : x).join("\n"));
      const cb = (field, label) => h("label", { class: "check" }, h("input", { type: "checkbox", checked: q[field], onchange: (e) => { q[field] = e.target.checked; markDirty(); } }), label);
      const method = h("select", { onchange: (e) => { q.grading_method = e.target.value; markDirty(); renderList(); } },
        Object.entries(meta.grading_methods).map(([k, l]) => h("option", { value: k, selected: q.grading_method === k }, l)));
      const tol = h("input", { type: "number", min: 0, step: "any", value: q.tolerance, oninput: (e) => { q.tolerance = Number(e.target.value) || 0; markDirty(); } });
      const tolType = h("select", { onchange: (e) => { q.tolerance_type = e.target.value; markDirty(); } },
        h("option", { value: "absolute", selected: q.tolerance_type === "absolute" }, "± absolute"), h("option", { value: "relative", selected: q.tolerance_type === "relative" }, "± fraction of answer"));
      const notes = h("textarea", { placeholder: "Notes (e.g. topic or concept)", oninput: (e) => { q.notes = e.target.value; markDirty(); } }, q.notes || "");
      const tools = h("div", { class: "row" },
        h("button", { class: "btn small", onclick: () => { select(i); setDraw("blank", `Drag a box around where the student writes the answer to question ${q.number}.`); } }, "Draw answer area"),
        h("button", { class: "btn small", onclick: () => { select(i); setDraw("add_blank", `Drag one box per blank for question ${q.number}.`); } }, "+ Blank"),
        h("button", { class: "btn small", onclick: () => { select(i); q.region = null; setDraw("option", `Drag a box around each bubble/checkbox of question ${q.number}, in order (A, B, C…).`); drawOverlay(); renderList(); } }, "Draw bubbles"),
        h("button", { class: "btn small danger", onclick: () => { qs.splice(i, 1); selected = Math.min(selected, qs.length - 1); markDirty(); drawOverlay(); renderList(); } }, "Remove"));
      const row = h("div", { class: "qrow" + (sel ? " sel" : ""), onclick: (e) => { if (!sel && e.target.tagName !== "INPUT" && e.target.tagName !== "SELECT" && e.target.tagName !== "BUTTON") select(i); } },
        h("div", { class: "qhead" }, h("strong", {}, "Q"), num, typeSel, h("span", { class: "grow" }), conf, regionLabel),
        h("div", { class: "qgrid" }, h("label", { class: "field" }, "Correct answer", answerInput(q)), h("label", { class: "field" }, "Points", pts)),
        hints,
        sel ? [
          h("details", { open: (q.alternatives || []).length > 0 || q.partial_credit || q.tolerance > 0 },
            h("summary", {}, "Alternatives, partial credit & grading rules"),
            h("div", { class: "qgrid" }, h("label", { class: "field" }, "Accepted alternatives", alts),
              h("div", { class: "stack" }, h("label", { class: "field" }, "Grading method", method),
                q.qtype === "numeric" || q.grading_method === "numeric" ? h("div", { class: "row" }, h("label", { class: "field grow" }, "Tolerance", tol), h("label", { class: "field grow" }, "Type", tolType)) : null)),
            h("div", { class: "qgrid" }, cb("partial_credit", "Allow partial credit (multi-select / multiple blanks / matching)"),
              cb("case_sensitive", "Case sensitive"), q.qtype === "numeric" ? cb("accept_percent", "Treat 25% and 0.25 as equal") : null,
              cb("always_review", "Always ask me to review this question")),
            h("label", { class: "field" }, "Notes", notes)),
          tools] : null);
      list.append(row);
    });
  }

  // ---------- save / confirm
  const payload = () => ({ questions: qs.map((q) => ({ ...q, points: Number(q.points) || 0, number: String(q.number).trim() })), name_region: nameRegion || {} });
  const save = async () => {
    try {
      const k = await api(`/api/assignments/${a.id}/key/questions`, { method: "PUT", body: payload() });
      dirty = false; saveBtn.disabled = true;
      k.questions.forEach((q, i) => { qs[i].id = q.id; });
      toast("Answer key saved. Confirm it to start grading.");
      return true;
    } catch (e) { clear(status).append(problemsBox(e)); return false; }
  };
  const saveBtn = h("button", { class: "btn", disabled: true, onclick: save }, "Save draft");
  const confirmBtn = h("button", { class: "btn primary", onclick: async () => {
    clear(status);
    if (dirty && !(await save())) return;
    try {
      await api(`/api/assignments/${a.id}/key/confirm`, { method: "POST", body: { save_layout: true } });
      toast("Answer key confirmed."); location.hash = `#/a/${a.id}/work`;
    } catch (e) { clear(status).append(problemsBox(e)); }
  } }, key.confirmed ? "Re-confirm key" : "Confirm answer key");
  const addBtn = h("button", { class: "btn", onclick: () => {
    const nums = qs.map((q) => parseInt(q.number, 10)).filter((n) => !isNaN(n));
    qs.push(blankQuestion(nums.length ? Math.max(...nums) + 1 : 1)); selected = qs.length - 1; markDirty(); renderList();
  } }, "+ Add question");
  const replaceBtn = h("button", { class: "btn small", onclick: async () => {
    if (!(await confirmDialog("Replace the answer key?", "Uploading a new key file replaces the detected questions. Existing student grades will be re-checked once you confirm the new key.", "Upload new file"))) return;
    const inp = h("input", { type: "file", accept: ".pdf,.jpg,.jpeg,.png" });
    inp.addEventListener("change", async () => {
      const fd = new FormData(); fd.append("file", inp.files[0], inp.files[0].name);
      try { await api(`/api/assignments/${a.id}/key/upload`, { method: "POST", form: fd }); ctx.reload(); } catch (e) { toast(errText(e), true); }
    });
    inp.click();
  } }, "Upload a different key file");

  const total = qs.reduce((s, q) => s + (Number(q.points) || 0), 0);
  const warnings = (report.warnings || []);
  const header = h("div", { class: "stack" },
    key.confirmed ? h("div", { class: "notice info" }, "✓ This key is confirmed. Any change needs re-confirmation; existing grades are then re-checked (your manual overrides are kept).")
      : h("div", { class: "notice warn" }, "Check every question below: the detected answers and regions are suggestions. Gradify never grades with an unconfirmed key."),
    report.reused_layout ? h("div", { class: "notice info" }, `Recognised this worksheet: reused your confirmed layout “${report.reused_layout.name}”.`) : null,
    report.template_has_answers === false && nPages ? h("div", { class: "notice info" }, "No filled-in answers were found on the key file, so type the correct answers below.") : null,
    warnings.length ? h("div", { class: "notice warn" }, "Detection notes:", h("ul", {}, warnings.map((w) => h("li", {}, w)))) : null,
    status);
  const left = nPages ? h("div", { class: "stack sticky" }, h("div", { class: "row spread" }, pageTabs,
      h("button", { class: "btn small", onclick: () => setDraw("name", "Drag a box around where students write their name.") }, "Mark name field")),
    drawHint, view, h("div", { class: "small muted" }, "Blue boxes are answer areas. Click a box to select its question.")) :
    h("div", { class: "card stack" }, h("h3", {}, "No worksheet image"), h("p", { class: "small muted" },
      "This key was typed manually, so Gradify will look for each question number on the student's page. For more reliable results upload a blank worksheet."), replaceBtn);
  clear(body).append(header, h("div", { class: "key-layout" }, left,
    h("div", { class: "stack" }, h("div", { class: "row spread card" }, h("div", {}, h("strong", {}, `${qs.length} questions`), h("span", { class: "muted" }, ` · ${total} points`)),
      h("div", { class: "row" }, addBtn, saveBtn, confirmBtn)), list, nPages ? replaceBtn : null)));
  if (nPages) showPage(0);
  renderList();
  onLeave(() => { if (dirty) toast("Unsaved answer-key changes were discarded.", true); });
}
