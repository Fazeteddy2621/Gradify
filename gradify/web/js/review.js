import { api, download } from "./api.js";
import { renderSubTable } from "./assignment.js";
import { clear, confChip, confirmDialog, errText, fmt, h, modal, pct, problemsBox, statusChip, subChip, toast } from "./ui.js";

const QTYPE = { multiple_choice: "Multiple choice", true_false: "True/False", short_answer: "Short answer", numeric: "Numeric",
  fill_blank: "Fill in the blank", matching: "Matching", subjective: "Written response" };

export async function renderReview(ctx, subId) {
  const { a, body } = ctx;
  const subs = await api(`/api/assignments/${a.id}/submissions`);
  if (!subs.length) { renderSubTable(body, a, subs); return; }
  const order = [...subs].sort((x, y) => (y.review_required > 0) - (x.review_required > 0) || (x.status === "finalized") - (y.status === "finalized"));
  if (!subId || !subs.find((s) => s.id === subId)) subId = order[0].id;
  let onlyReview = true;
  const side = h("div", { class: "card" });
  const main = h("div", { class: "stack" });
  const renderSide = (list) => {
    clear(side).append(h("h3", {}, "Students"), h("div", { class: "small muted" }, `${list.filter((s) => s.status === "finalized").length} of ${list.length} finalized`),
      h("div", { class: "sublist" }, order.map((s0) => {
        const s = list.find((x) => x.id === s0.id) || s0;
        return h("a", { class: "subitem" + (s.id === subId ? " active" : ""), href: `#/a/${a.id}/review/${s.id}` },
          h("div", {}, h("strong", {}, s.student_name || "Unnamed")),
          h("div", { class: "row small" }, subChip(s.status), s.review_required ? h("span", { class: "chip warn" }, `! ${s.review_required}`) : "",
            h("span", { class: "muted" }, pct(s.percentage))));
      })));
  };
  renderSide(subs);
  clear(body).append(h("div", { class: "review-layout" }, side, main));

  async function load() {
    const s = await api(`/api/submissions/${subId}`);
    clear(main);
    const finalized = s.status === "finalized";
    // ---- header
    const nameInput = h("input", { value: s.student_name || "", placeholder: "Student name", disabled: finalized });
    const saveName = async () => {
      if (nameInput.value === (s.student_name || "")) return;
      try { await api(`/api/submissions/${s.id}`, { method: "PATCH", body: { student_name: nameInput.value } }); toast("Name saved."); refreshList(); }
      catch (e) { toast(errText(e), true); }
    };
    nameInput.addEventListener("change", saveName);
    const comment = h("textarea", { placeholder: "Comment for the student (optional)", disabled: finalized }, s.teacher_comment || "");
    comment.addEventListener("change", async () => {
      try { await api(`/api/submissions/${s.id}`, { method: "PATCH", body: { teacher_comment: comment.value } }); toast("Comment saved."); }
      catch (e) { toast(errText(e), true); }
    });
    const issues = (s.issues || []).filter((i) => i.severity !== "info");
    const finBox = h("div");
    const finBtn = finalized
      ? h("button", { class: "btn", onclick: async () => { await api(`/api/submissions/${s.id}/unfinalize`, { method: "POST" }); refresh(); } }, "Unlock to edit")
      : h("button", { class: "btn primary", onclick: async () => {
        clear(finBox);
        try { await api(`/api/submissions/${s.id}/finalize`, { method: "POST" }); toast("Grade finalized."); nextOrRefresh(); }
        catch (e) { finBox.append(problemsBox(e)); }
      } }, "Finalize grade");
    main.append(h("div", { class: "card stack" },
      h("div", { class: "row spread" },
        h("div", { class: "stack" }, h("label", { class: "field" }, "Student", nameInput),
          s.detected_name && s.name_source !== "ocr" ? h("div", { class: "small muted" }, `Name field read as “${s.detected_name}” (${Math.round((s.detected_name_confidence || 0) * 100)}% confidence)`,
            !finalized && !s.student_name ? h("button", { class: "btn small ghost", onclick: () => { nameInput.value = s.detected_name; saveName(); } }, "Use it") : "") : null,
          s.name_source ? h("div", { class: "small muted" }, `Name source: ${s.name_source === "filename" ? "file name" : s.name_source === "ocr" ? "read from the page" : "entered by you"}`) : null),
        h("div", {}, h("div", { class: "scorebig" }, `${fmt(s.points_earned)} / ${fmt(s.points_possible)}`),
          h("div", { class: "row" }, h("span", { class: "muted" }, pct(s.percentage)), subChip(s.status)))),
      s.error ? h("div", { class: "notice bad" }, s.error) : null,
      issues.length ? h("div", { class: "notice warn" }, "Document issues:", h("ul", {}, issues.map((i) => h("li", {}, i.message)))) : null,
      h("label", { class: "field" }, "Comment", comment),
      h("div", { class: "row spread" }, h("div", { class: "row" },
        h("button", { class: "btn small", onclick: () => showPages(s) }, `View pages (${s.page_count})`),
        h("button", { class: "btn small", onclick: () => download(`/api/submissions/${s.id}/report.pdf`).catch((e) => toast(errText(e), true)) }, "Report PDF"),
        !finalized ? h("button", { class: "btn small", onclick: async () => {
          if (!(await confirmDialog("Re-read this submission?", "Gradify will read the pages again. Your manual changes to this submission will be lost.", "Re-read"))) return;
          await api(`/api/submissions/${s.id}/reprocess`, { method: "POST" }); refresh();
        } }, "Re-read pages") : null,
        h("button", { class: "btn small danger", onclick: async () => {
          if (!(await confirmDialog("Delete this submission?", "The student's uploaded pages, extracted answers and grade will be deleted.", "Delete", true))) return;
          await api(`/api/submissions/${s.id}`, { method: "DELETE" }); location.hash = `#/a/${a.id}/review`;
        } }, "Delete")), finBtn), finBox));

    // ---- answers
    const toggle = h("label", { class: "check" }, h("input", { type: "checkbox", checked: onlyReview, onchange: (e) => { onlyReview = e.target.checked; load(); } }),
      "Show only answers that need attention");
    const need = s.answers.filter((x) => x.review_state === "required" || x.review_state === "flagged");
    main.append(h("div", { class: "row spread" }, h("h2", {}, "Answers"), toggle));
    const shown = onlyReview && need.length ? need : s.answers;
    if (onlyReview && !need.length) main.append(h("div", { class: "notice info" }, "✓ Nothing needs attention — all answers were read with high confidence. Showing all answers."));
    shown.forEach((ans) => main.append(answerCard(ans, s, finalized)));
  }

  function answerCard(ans, s, finalized) {
    const correct = ans.qtype === "subjective" ? "Teacher graded" : fmt(ans.correct_answer) + (ans.alternatives.length ? `  (also: ${fmt(ans.alternatives)})` : "");
    const pts = h("input", { type: "number", min: 0, max: ans.max_points, step: 0.5, value: ans.points_awarded ?? "", "aria-label": "Points" });
    const resp = h("input", { class: "wide", value: Array.isArray(ans.extracted) ? ans.extracted.join(" | ") : ans.extracted ?? "", placeholder: "What the student wrote",
      "aria-label": "Student response" });
    const comment = h("input", { class: "wide", value: ans.teacher_comment || "", placeholder: "Comment (optional)" });
    const act = async (action, extra = {}) => {
      try {
        const body = { action, teacher_comment: comment.value, ...extra };
        await api(`/api/answers/${ans.id}`, { method: "PATCH", body });
        load(); refreshList();
      } catch (e) { toast(errText(e), true); }
    };
    const parseResp = () => {
      const v = resp.value.trim();
      if (ans.qtype === "fill_blank") return v.split("|").map((x) => x.trim());
      if (ans.qtype === "multiple_choice" && v.includes(",")) return v.split(",").map((x) => x.trim().toUpperCase()).filter(Boolean);
      return v;
    };
    const img = ans.has_crop ? h("img", { class: "crop", alt: `Student's answer to question ${ans.question_number}`, src: `/api/answers/${ans.id}/crop`, loading: "lazy" })
      : h("div", { class: "small muted" }, "No image");
    const stateChip = ans.review_state === "required" ? h("span", { class: "chip warn" }, "! Review required")
      : ans.review_state === "flagged" ? h("span", { class: "chip info" }, "Check suggested")
      : ans.review_state === "overridden" ? h("span", { class: "chip neutral" }, "✎ Set by you")
      : ans.review_state === "confirmed" ? h("span", { class: "chip good" }, "✓ Confirmed") : null;
    const fills = ans.extraction_detail && ans.extraction_detail.fills
      ? Object.entries(ans.extraction_detail.fills).map(([k, v]) => `${k} ${Math.round(v * 100)}%`).join(" · ") : null;
    return h("div", { class: "ans " + (ans.review_state === "required" ? "required" : ans.review_state === "flagged" ? "flagged" : "") },
      h("div", {}, h("div", { class: "qn" }, ans.question_number), h("div", { class: "small muted" }, QTYPE[ans.qtype] || "")),
      h("div", {}, img, fills ? h("div", { class: "small muted" }, `Mark darkness: ${fills}`) : null),
      h("div", {},
        h("div", { class: "row" }, statusChip(ans.status), confChip(ans.confidence_level, ans.recognition_confidence), stateChip),
        h("dl", {},
          h("dt", {}, "Read as"), h("dd", {}, ans.extracted_display || (ans.confidence_level === "blank" ? "(blank)" : "—")),
          h("dt", {}, "Correct answer"), h("dd", {}, correct),
          h("dt", {}, "Points"), h("dd", {}, `${fmt(ans.points_awarded)} / ${fmt(ans.max_points)}`),
          h("dt", {}, "Why"), h("dd", { class: "small" }, ans.grading_reason || "")),
        ans.review_reasons.length ? h("ul", { class: "reasons" }, ans.review_reasons.map((r) => h("li", {}, r))) : null),
      finalized ? null : h("div", { class: "ans-actions" },
          h("div", { class: "actions" },
            ans.points_awarded != null && ans.review_state !== "confirmed" ? h("button", { class: "btn small primary", onclick: () => act("confirm") }, "✓ Looks right") : null,
            h("span", { class: "small muted" }, "Student wrote:"), resp,
            h("button", { class: "btn small", onclick: () => act("edit_response", { extracted: parseResp() }), title: "Correct the reading; Gradify re-grades it" }, "Fix reading & re-grade")),
          h("div", { class: "actions" }, h("span", { class: "small muted" }, "Points:"), pts, h("span", { class: "small muted" }, `/ ${fmt(ans.max_points)}`),
            h("button", { class: "btn small", onclick: () => { if (pts.value === "") return toast("Enter points first.", true); act("override", { points_awarded: Number(pts.value) }); } }, "Set points"),
            h("button", { class: "btn small", onclick: () => act("unreadable", { points_awarded: 0 }) }, "Unreadable (0)"),
            ans.review_state === "overridden" || ans.review_state === "confirmed" ? h("button", { class: "btn small ghost", onclick: () => act("reset") }, "Undo") : null,
            comment)));
  }

  function showPages(s) {
    modal(`Pages — ${s.student_name || "student"}`, h("div", { class: "pages-strip" },
      Array.from({ length: s.page_count }, (_, i) => h("a", { href: `/api/submissions/${s.id}/pages/${i}`, target: "_blank", rel: "noopener" },
        h("img", { src: `/api/submissions/${s.id}/pages/${i}`, alt: `Page ${i + 1}` })))), (close) => [h("button", { class: "btn primary", onclick: close }, "Close")]);
  }

  async function refreshList() { try { renderSide(await api(`/api/assignments/${a.id}/submissions`)); } catch { /* ignore */ } }
  async function refresh() { await load(); refreshList(); }
  async function nextOrRefresh() {
    const list = await api(`/api/assignments/${a.id}/submissions`);
    const next = list.find((x) => x.status !== "finalized" && x.id !== subId);
    if (next) location.hash = `#/a/${a.id}/review/${next.id}`; else { renderSide(list); load(); }
  }
  await load();
}
