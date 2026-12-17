import { api, download } from "./api.js";
import { attachTip, clear, confirmDialog, errText, fmt, h, pct, subChip, toast } from "./ui.js";

const EXPORTS = [
  ["gradebook.xlsx", "Gradebook (Excel)"],
  ["grades.csv", "Grades (CSV)"],
  ["questions.csv", "Question analysis (CSV)"],
  ["class-report.pdf", "Class report (PDF)"],
];

export async function renderResults(ctx) {
  const { a, body } = ctx;
  let finalizedOnly = a.counts.finalized > 0 && a.counts.finalized === a.counts.total;
  const view = h("div", { class: "stack" });

  async function draw() {
    const d = await api(`/api/assignments/${a.id}/analytics?finalized_only=${finalizedOnly}`);
    const s = d.summary;
    clear(view);
    const q = `?finalized_only=${finalizedOnly}`;

    // ---- controls & exports (one row above the charts)
    const unfinal = a.counts.total - a.counts.finalized;
    view.append(h("div", { class: "card stack" },
      h("div", { class: "row spread" },
        h("label", { class: "check" }, h("input", { type: "checkbox", checked: finalizedOnly, onchange: (e) => { finalizedOnly = e.target.checked; draw(); } }),
          "Finalized grades only"),
        h("div", { class: "row" }, EXPORTS.map(([k, label]) =>
          h("button", { class: "btn small", onclick: () => download(`/api/assignments/${a.id}/export/${k}${q}`).catch((e) => toast(errText(e), true)) }, label)))),
      !finalizedOnly && s.provisional ? h("div", { class: "notice warn" },
        `! ${s.provisional} of ${s.submissions} grades included here are not finalized yet and may still change.`) : null,
      s.failed ? h("div", { class: "notice bad" }, `${s.failed} uploaded document(s) could not be processed — see Student work.`) : null,
      h("div", { class: "row spread" },
        h("div", { class: "small muted" }, `${a.counts.finalized} of ${a.counts.total} grades finalized.`),
        unfinal ? h("button", { class: "btn primary", onclick: finalizeAll }, "Finalize all reviewed grades") : null)));

    if (!s.submissions) {
      view.append(h("div", { class: "card muted" }, finalizedOnly ? "No finalized grades yet." : "No graded submissions yet."));
      view.append(feedbackCard());
      return;
    }

    // ---- headline tiles
    const tile = (label, value, sub) => h("div", { class: "card tile" }, h("div", { class: "label" }, label), h("div", { class: "value" }, value),
      sub ? h("div", { class: "small muted" }, sub) : null);
    view.append(h("div", { class: "tiles" },
      tile("Students", String(s.submissions), s.provisional ? `${s.provisional} provisional` : "all finalized"),
      tile("Average", pct(s.average), s.points_possible ? `of ${fmt(s.points_possible)} points` : null),
      tile("Median", pct(s.median)),
      tile("Highest", pct(s.highest)),
      tile("Lowest", pct(s.lowest)),
      tile("Std. deviation", s.std_dev == null ? "—" : `${s.std_dev.toFixed(1)} pts`, "percentage points")));

    // ---- distribution (vertical bars, one series)
    const maxCount = Math.max(1, ...s.distribution.map((b) => b.count));
    const bars = s.distribution.slice().reverse();
    view.append(h("div", { class: "card" }, h("h2", {}, "Score distribution"),
      h("div", { class: "vbars", role: "img", "aria-label": "Number of students in each score range" }, bars.map((b) => {
        const fill = h("div", { class: "fill" });
        fill.style.height = `${(100 * b.count) / maxCount}%`;
        const col = h("div", { class: "vbar" }, h("div", { class: "cnt" }, b.count ? String(b.count) : ""), fill);
        attachTip(col, `${b.label}%: ${b.count} student${b.count === 1 ? "" : "s"}`);
        return col;
      })),
      h("div", { class: "vlabels" }, bars.map((b) => h("div", {}, b.label)))));

    // ---- per-question accuracy (horizontal bars) + table view
    const qs = d.questions.filter((x) => x.accuracy !== null);
    const chart = h("div", { role: "img", "aria-label": "Percent of points earned on each question" }, qs.map((x) => {
      const fill = h("div", { class: "fill" });
      fill.style.width = `${Math.max(0, Math.min(100, x.accuracy))}%`;
      const row = h("div", { class: "hbar" }, h("div", {}, `Q${x.number}`), h("div", { class: "track" }, fill), h("div", { class: "val" }, `${x.accuracy.toFixed(0)}%`));
      attachTip(row, `Q${x.number}: ${x.correct} correct, ${x.partial} partial, ${x.incorrect} incorrect, ${x.unanswered} blank`);
      return row;
    }));
    const table = h("table", { class: "table" },
      h("thead", {}, h("tr", {}, ["Question", "Type", "Points earned", "Correct", "Partial", "Incorrect", "Blank", "Common wrong answers"].map((t) => h("th", {}, t)))),
      h("tbody", {}, d.questions.map((x) => h("tr", {},
        h("td", {}, `Q${x.number}`), h("td", {}, x.qtype.replace("_", " ")), h("td", { class: "num" }, x.accuracy === null ? "—" : `${x.accuracy.toFixed(1)}%`),
        h("td", { class: "num" }, x.correct), h("td", { class: "num" }, x.partial), h("td", { class: "num" }, x.incorrect), h("td", { class: "num" }, x.unanswered),
        h("td", { class: "small" }, x.common_wrong_answers.map((w) => `${w.answer} (${w.count})`).join(", ") || "—")))));
    let asTable = false;
    const holder = h("div", {}, chart);
    const switchBtn = h("button", { class: "btn small ghost", onclick: () => {
      asTable = !asTable; clear(holder).append(asTable ? h("div", { class: "table-wrap" }, table) : chart);
      switchBtn.textContent = asTable ? "Show chart" : "Show table";
    } }, "Show table");
    view.append(h("div", { class: "card" }, h("div", { class: "row spread" }, h("h2", {}, "Points earned by question"), switchBtn),
      h("div", { class: "small muted" }, "Share of available points students earned on each question."), holder));

    // ---- most missed / needs instruction (factual)
    view.append(h("div", { class: "two-col" },
      h("div", { class: "card" }, h("h2", {}, "Most missed"),
        d.most_missed.length ? h("ol", {}, d.most_missed.map((m) => h("li", {}, `Question ${m.number} — ${m.accuracy.toFixed(0)}% of points earned (${m.incorrect} of ${m.responses} wrong or partial)`)))
          : h("div", { class: "muted" }, "—")),
      h("div", { class: "card" }, h("h2", {}, "Below 50% of points"),
        d.needs_instruction.length ? h("ul", {}, d.needs_instruction.map((m) => h("li", {}, `Question ${m.number} — ${m.accuracy.toFixed(0)}%`, m.notes ? h("span", { class: "muted" }, ` · ${m.notes}`) : null)))
          : h("div", { class: "muted" }, "No question fell below 50% of points earned."))));

    // ---- students
    view.append(h("div", { class: "card" }, h("h2", {}, "Students"), h("div", { class: "table-wrap" }, h("table", { class: "table" },
      h("thead", {}, h("tr", {}, ["Student", "Score", "Percent", "Status", ""].map((t) => h("th", {}, t)))),
      h("tbody", {}, d.students.map((st) => h("tr", {},
        h("td", {}, h("a", { href: `#/a/${a.id}/review/${st.submission_id}` }, st.student_name)),
        h("td", { class: "num" }, `${fmt(st.points_earned)} / ${fmt(st.points_possible)}`),
        h("td", { class: "num" }, pct(st.percentage)), h("td", {}, subChip(st.status)),
        h("td", {}, h("button", { class: "btn small ghost", onclick: () => download(`/api/submissions/${st.submission_id}/report.pdf`).catch((e) => toast(errText(e), true)) }, "Report"),
          a.settings.feedback_enabled && st.status === "finalized"
            ? h("button", { class: "btn small ghost", onclick: () => download(`/api/submissions/${st.submission_id}/feedback.pdf`).catch((e) => toast(errText(e), true)) }, "Feedback")
            : null))))))));
    view.append(feedbackCard());
  }

  function feedbackCard() {
    const enabled = a.settings.feedback_enabled;
    return h("div", { class: "card stack" }, h("h2", {}, "Student feedback"),
      !enabled ? h("div", { class: "muted" }, "Student feedback is turned off. Turn it on under Details to create feedback reports.")
        : h("div", { class: "stack" },
          h("div", {}, a.feedback_released
            ? h("span", { class: "chip good" }, "✓ Released — feedback PDFs for finalized grades are ready to share")
            : h("span", { class: "chip neutral" }, "Not released")),
          h("div", { class: "small muted" }, "Gradify never sends anything to students. Releasing marks feedback as approved; download each student's feedback PDF from the table above to share it. Only finalized grades have feedback."),
          h("div", {}, h("button", { class: "btn", onclick: async () => {
            try { const r = await api(`/api/assignments/${a.id}/feedback/release`, { method: "POST", body: { released: !a.feedback_released } });
              Object.assign(a, r); draw(); toast(r.feedback_released ? "Feedback released." : "Feedback withdrawn."); }
            catch (e) { toast(errText(e), true); }
          } }, a.feedback_released ? "Withdraw feedback" : "Release feedback"))));
  }

  async function finalizeAll() {
    if (!(await confirmDialog("Finalize all grades?", "Every submission with no unresolved review items and a student name will be finalized. Others are skipped and listed.", "Finalize"))) return;
    try {
      const r = await api(`/api/assignments/${a.id}/finalize`, { method: "POST" });
      toast(`${r.finalized.length} grade(s) finalized.`);
      if (r.blocked.length) toast(`${r.blocked.length} not finalized: ${r.blocked.map((b) => `${b.student_name || "Unnamed"} (${b.problems[0]})`).join("; ")}`, true);
      ctx.reload();
    } catch (e) { toast(errText(e), true); }
  }

  clear(body).append(view);
  try { await draw(); } catch (e) { view.append(h("div", { class: "notice bad" }, errText(e))); }
}
