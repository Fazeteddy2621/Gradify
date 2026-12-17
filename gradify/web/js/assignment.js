import { api } from "./api.js";
import { onLeave, runCleanups } from "./app.js";
import { renderKey } from "./keyeditor.js";
import { renderResults } from "./results.js";
import { renderReview } from "./review.js";
import { clear, confirmDialog, errText, fmt, h, pct, subChip, toast } from "./ui.js";

const STEPS = [
  ["details", "Details"], ["key", "Answer key"], ["work", "Student work"], ["review", "Review"], ["results", "Results & export"],
];

export async function renderAssignment(root, id, tab, sub) {
  runCleanups();
  const a = await api(`/api/assignments/${id}`);
  tab = tab || (!a.key_confirmed ? "key" : a.counts.total ? (a.counts.needs_review ? "review" : "results") : "work");
  const done = {
    details: true, key: a.key_confirmed, work: a.counts.total > 0,
    review: a.counts.total > 0 && a.counts.needs_review === 0, results: a.counts.total > 0 && a.counts.finalized === a.counts.total,
  };
  const stepper = h("nav", { class: "stepper", "aria-label": "Grading steps" },
    STEPS.map(([k, label], i) => h("a", { class: "step" + (k === tab ? " active" : "") + (done[k] && k !== tab ? " done" : ""),
      href: `#/a/${id}/${k}` }, h("span", { class: "num" }, done[k] && k !== tab ? "✓" : String(i + 1)), label)));
  const body = h("div");
  clear(root).append(
    h("div", { class: "row spread" },
      h("div", {}, h("a", { href: "#/", class: "small" }, "← All assignments"), h("h1", {}, a.title),
        h("div", { class: "muted small" }, [a.class_name, `${a.question_count} questions`, `${a.counts.total} submissions`].filter(Boolean).join(" · ")))),
    stepper, body);
  const ctx = { a, root, body, reload: () => renderAssignment(root, id, tab, sub) };
  if (tab === "details") return renderDetails(ctx);
  if (tab === "key") return renderKey(ctx);
  if (tab === "work") return renderWork(ctx);
  if (tab === "review") return renderReview(ctx, sub);
  if (tab === "results") return renderResults(ctx);
}

// ------------------------------------------------------------------ details & settings
function renderDetails({ a, body }) {
  const title = h("input", { value: a.title, maxlength: 300 });
  const cls = h("input", { value: a.class_name || "", maxlength: 200 });
  const desc = h("textarea", {}, a.description || "");
  const ret = h("input", { type: "number", min: 0, max: 3650, value: a.retention_days });
  const s = a.settings;
  const toggles = [
    ["unanswered_zero", "Unanswered questions receive zero points", "If off, blank answers are sent to you for a decision."],
    ["review_wrong_handwriting", "Confirm handwritten answers that are graded wrong", "Misreadings usually look like wrong answers, so you check those; handwriting that matches the key is accepted."],
    ["review_medium", "Require review of medium-confidence bubble marks", "Medium-confidence handwriting always needs review; for marks, they are highlighted by default."],
    ["feedback_enabled", "Create student feedback reports", "Students only see feedback after you finalize and release it."],
    ["show_correct_answers", "Show correct answers in student feedback", ""],
    ["save_layout", "Remember confirmed worksheet layouts", "Re-uploading the same worksheet later reuses your confirmed answer regions."],
  ].map(([k, label, help]) => {
    const cb = h("input", { type: "checkbox", checked: s[k], dataset: { key: k } });
    return h("label", { class: "check" }, cb, h("span", {}, label, help ? h("div", { class: "small muted" }, help) : null));
  });
  const save = h("button", { class: "btn primary", onclick: async () => {
    const settings = {};
    body.querySelectorAll("input[type=checkbox][data-key]").forEach((cb) => { settings[cb.dataset.key] = cb.checked; });
    try {
      await api(`/api/assignments/${a.id}`, { method: "PATCH", body: { title: title.value, class_name: cls.value, description: desc.value,
        retention_days: Number(ret.value), settings } });
      toast("Saved.");
    } catch (e) { toast(errText(e), true); }
  } }, "Save changes");
  const del = h("button", { class: "btn danger", onclick: async () => {
    if (!(await confirmDialog("Delete assignment?", "This permanently deletes the answer key, every student submission, all grades and all uploaded files for this assignment.", "Delete everything", true))) return;
    try { await api(`/api/assignments/${a.id}`, { method: "DELETE" }); location.hash = "#/"; toast("Assignment deleted."); }
    catch (e) { toast(errText(e), true); }
  } }, "Delete assignment");
  clear(body).append(h("div", { class: "card stack" },
    h("div", { class: "form-grid" }, h("label", { class: "field" }, "Name", title), h("label", { class: "field" }, "Class", cls)),
    h("label", { class: "field" }, "Description / notes", desc),
    h("h2", {}, "Grading settings"), ...toggles,
    h("h2", {}, "Privacy"),
    h("label", { class: "field" }, "Delete uploaded documents after this many days (0 = keep until you delete them). Grades are kept.", ret),
    h("div", { class: "row spread" }, save, del)));
}

// ------------------------------------------------------------------ student work
export function dropzone(label, accept, multiple, onFiles) {
  const input = h("input", { type: "file", accept, multiple, class: "hidden" });
  const dz = h("div", { class: "dropzone", tabindex: 0, role: "button" }, h("strong", {}, label),
    h("div", { class: "small" }, "PDF, JPG or PNG · drag files here or click to choose"));
  dz.addEventListener("click", () => input.click());
  dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") input.click(); });
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("drag"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
  dz.addEventListener("drop", (e) => { e.preventDefault(); dz.classList.remove("drag"); onFiles([...e.dataTransfer.files]); });
  input.addEventListener("change", () => { onFiles([...input.files]); input.value = ""; });
  return h("div", {}, dz, input);
}

export function jobList(jobs, docs) {
  const byDoc = Object.fromEntries(docs.map((d) => [d.id, d]));
  return h("div", {}, jobs.map((j) => {
    const d = byDoc[j.document_id];
    const bar = h("div");
    bar.style.width = `${Math.round((j.status === "done" ? 1 : j.progress) * 100)}%`;
    const chip = j.status === "failed" ? h("span", { class: "chip bad" }, "✗ Failed") : j.status === "done" ? h("span", { class: "chip good" }, "✓ Done")
      : j.status === "running" ? h("span", { class: "chip info" }, "Processing") : h("span", { class: "chip neutral" }, "Queued");
    return h("div", { class: "job" }, h("div", {}, h("div", { class: "row" }, chip, h("strong", {}, d ? d.filename : "Document")),
      h("div", { class: "small " + (j.status === "failed" ? "" : "muted") }, j.error ? `Error: ${j.error}` : j.message || "")),
      h("div", { class: "progress" }, bar));
  }));
}

async function renderWork({ a, body, reload }) {
  if (!a.key_confirmed) {
    clear(body).append(h("div", { class: "notice warn" }, "Confirm the answer key first. ", h("a", { href: `#/a/${a.id}/key` }, "Go to the answer key →")));
    return;
  }
  const queue = h("div");
  const listBox = h("div");
  const rejected = h("div");
  const upload = async (files) => {
    if (!files.length) return;
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f, f.name));
    clear(rejected);
    try {
      const r = await api(`/api/assignments/${a.id}/submissions/upload`, { method: "POST", form: fd });
      if (r.rejected.length) rejected.append(h("div", { class: "notice bad" }, "Some files were not accepted:",
        h("ul", {}, r.rejected.map((x) => h("li", {}, x.reason)))));
      if (r.accepted.length) toast(`${r.accepted.length} file(s) queued for grading.`);
      poll();
    } catch (e) { toast(errText(e), true); }
  };
  let timer = null;
  let wasBusy = false;
  const poll = async () => {
    clearTimeout(timer);
    try {
      const [jobs, docs, subs] = await Promise.all([api(`/api/assignments/${a.id}/jobs`), api(`/api/assignments/${a.id}/documents`),
        api(`/api/assignments/${a.id}/submissions`)]);
      const subJobs = jobs.filter((j) => j.kind === "process_submissions");
      clear(queue).append(subJobs.length ? h("div", { class: "card" }, h("h2", {}, "Processing queue"), jobList(subJobs.slice(0, 30), docs)) : "");
      renderSubTable(listBox, a, subs);
      const busy = subJobs.some((j) => j.status === "queued" || j.status === "running");
      if (busy) { wasBusy = true; timer = setTimeout(poll, 1500); }
      else if (wasBusy) { wasBusy = false; reload(); } // refresh header counts and step checkmarks
    } catch (e) { clear(queue).append(h("div", { class: "notice bad" }, errText(e))); }
  };
  onLeave(() => clearTimeout(timer));
  clear(body).append(h("div", { class: "stack" },
    h("div", { class: "card stack" }, h("h2", {}, "Upload student work"),
      h("p", { class: "muted" }, "Upload one file per student, or a single PDF containing a whole class — Gradify splits it at each first page. Photos from a phone work; keep the page flat and well lit."),
      dropzone("Choose or drop student work", ".pdf,.jpg,.jpeg,.png", true, upload), rejected),
    queue, listBox));
  poll();
}

export function renderSubTable(box, a, subs) {
  clear(box);
  if (!subs.length) { box.append(h("div", { class: "card empty" }, "No student work uploaded yet.")); return; }
  const rows = subs.map((s) => h("tr", { class: "clickable", onclick: () => { location.hash = `#/a/${a.id}/review/${s.id}`; } },
    h("td", {}, s.student_name || h("span", { class: "muted" }, s.detected_name ? `Unnamed (read: “${s.detected_name}”)` : "Unnamed")),
    h("td", {}, subChip(s.status)),
    h("td", { class: "num" }, s.points_possible ? `${fmt(s.points_earned)} / ${fmt(s.points_possible)}` : "—"),
    h("td", { class: "num" }, pct(s.percentage)),
    h("td", {}, s.review_required ? h("span", { class: "chip warn" }, `! ${s.review_required} to review`) : s.flagged ? h("span", { class: "chip info" }, `${s.flagged} highlighted`) : ""),
    h("td", { class: "small" }, s.error || (s.issues || []).filter((i) => i.severity !== "info").map((i) => i.message).slice(0, 2).join(" · "))));
  box.append(h("div", { class: "card" }, h("h2", {}, `Submissions (${subs.length})`),
    h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Student"), h("th", {}, "Status"), h("th", { class: "num" }, "Score"),
      h("th", { class: "num" }, "%"), h("th", {}, "Review"), h("th", {}, "Issues"))), h("tbody", {}, rows))));
}
