import { api, setCsrf } from "./api.js";
import { renderAssignment } from "./assignment.js";
import { clear, errText, h, pct, toast } from "./ui.js";

const app = document.getElementById("app");
export const state = { user: null, meta: null };

async function boot() {
  document.getElementById("logout").addEventListener("click", async () => {
    try { await api("/api/auth/logout", { method: "POST" }); } catch { /* ignore */ }
    state.user = null; location.hash = "#/"; route();
  });
  try {
    const me = await api("/api/auth/me");
    signedIn(me);
  } catch { state.user = null; }
  window.addEventListener("hashchange", route);
  route();
}

function signedIn(me) {
  state.user = me;
  setCsrf(me.csrf_token);
  document.getElementById("topbar").classList.remove("hidden");
  document.getElementById("whoami").textContent = me.name;
}

export async function getMeta() {
  if (!state.meta) state.meta = await api("/api/meta");
  return state.meta;
}

let cleanups = [];
export function onLeave(fn) { cleanups.push(fn); }
export function runCleanups() { for (const fn of cleanups.splice(0)) { try { fn(); } catch { /* ignore */ } } }

async function route() {
  runCleanups();
  if (!state.user) return renderAuth();
  const parts = location.hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  try {
    if (parts[0] === "a" && parts[1]) return await renderAssignment(app, parts[1], parts[2] || null, parts[3] || null);
    return await renderDashboard();
  } catch (e) {
    if (e.status === 401) { state.user = null; return renderAuth(); }
    clear(app).append(h("div", { class: "notice bad" }, errText(e)));
  }
}

function renderAuth() {
  document.getElementById("topbar").classList.add("hidden");
  let mode = "login";
  const err = h("div");
  const name = h("input", { autocomplete: "name", required: true });
  const school = h("input", { autocomplete: "organization" });
  const email = h("input", { type: "email", autocomplete: "email", required: true });
  const pw = h("input", { type: "password", autocomplete: "current-password", required: true, minlength: 10 });
  const extra = h("div", { class: "stack hidden" }, h("label", { class: "field" }, "Your name", name),
    h("label", { class: "field" }, "School (optional)", school));
  const submit = h("button", { class: "btn primary", type: "submit" }, "Sign in");
  const tabs = h("div", { class: "tabs" });
  const setMode = (m) => {
    mode = m; clear(tabs);
    tabs.append(h("button", { type: "button", class: mode === "login" ? "active" : "", onclick: () => setMode("login") }, "Sign in"),
      h("button", { type: "button", class: mode === "register" ? "active" : "", onclick: () => setMode("register") }, "Create account"));
    extra.classList.toggle("hidden", mode !== "register");
    name.required = mode === "register";
    submit.textContent = mode === "login" ? "Sign in" : "Create account";
    pw.autocomplete = mode === "login" ? "current-password" : "new-password";
  };
  setMode("login");
  const form = h("form", { class: "stack", onsubmit: async (ev) => {
    ev.preventDefault(); clear(err); submit.disabled = true;
    try {
      const body = { email: email.value, password: pw.value };
      if (mode === "register") Object.assign(body, { name: name.value, school: school.value });
      const me = await api(`/api/auth/${mode === "login" ? "login" : "register"}`, { method: "POST", body });
      signedIn(me); location.hash = "#/"; route();
    } catch (e) { err.append(h("div", { class: "notice bad" }, errText(e))); } finally { submit.disabled = false; }
  } }, extra, h("label", { class: "field" }, "Email", email),
  h("label", { class: "field" }, "Password", pw, h("span", { class: "small muted" }, mode === "register" ? "" : "")),
  err, submit);
  clear(app).append(h("div", { class: "auth" },
    h("div", { class: "row" }, h("span", { class: "brand-mark" }, "G"), h("h1", {}, "Gradify")),
    h("p", { class: "muted" }, "Grade worksheets in minutes. Your students' work stays on this server."),
    h("div", { class: "card" }, tabs, form),
    h("p", { class: "small muted" }, "Passwords need at least 10 characters.")));
}

async function renderDashboard() {
  const list = await api("/api/assignments");
  const grid = h("div", { class: "grid-cards" });
  const newBtn = h("button", { class: "btn primary", onclick: newAssignment }, "+ New assignment");
  clear(app).append(
    h("div", { class: "row spread" }, h("div", {}, h("h1", {}, "Assignments"),
      h("p", { class: "muted" }, "Create an assignment → upload the answer key → upload student work → review → finalize → export.")), newBtn),
    list.length ? grid : h("div", { class: "card empty" }, h("h2", {}, "No assignments yet"),
      h("p", {}, "Start by creating your first assignment."), newBtn.cloneNode(true)));
  app.querySelectorAll(".empty .btn").forEach((b) => b.addEventListener("click", newAssignment));
  for (const a of list) {
    const c = a.counts;
    const status = !a.key_confirmed ? h("span", { class: "chip warn" }, "! Answer key needed")
      : c.needs_review ? h("span", { class: "chip warn" }, `! ${c.needs_review} to review`)
      : c.total && c.finalized === c.total ? h("span", { class: "chip good" }, "✔ All finalized")
      : c.total ? h("span", { class: "chip info" }, `${c.graded} graded`) : h("span", { class: "chip neutral" }, "Ready for student work");
    grid.append(h("div", { class: "card a-card", tabindex: 0, role: "link",
      onclick: () => { location.hash = `#/a/${a.id}`; },
      onkeydown: (e) => { if (e.key === "Enter") location.hash = `#/a/${a.id}`; } },
      h("div", { class: "row spread" }, h("h3", {}, a.title), status),
      h("div", { class: "muted small" }, a.class_name || "No class set"),
      h("div", { class: "meta" }, h("span", {}, `${a.question_count} questions`), h("span", {}, `${c.total} submissions`),
        h("span", {}, a.average_percent != null ? `avg ${pct(a.average_percent)}` : ""))));
  }
}

function newAssignment() {
  import("./ui.js").then(({ modal }) => {
    const title = h("input", { placeholder: "e.g. Unit 3 Review Quiz", maxlength: 300 });
    const cls = h("input", { placeholder: "e.g. Period 2 Science", maxlength: 200 });
    const err = h("div");
    modal("New assignment", h("div", { class: "stack" }, h("label", { class: "field" }, "Assignment name", title),
      h("label", { class: "field" }, "Class (optional)", cls), err), (close) => [
      h("button", { class: "btn", onclick: close }, "Cancel"),
      h("button", { class: "btn primary", onclick: async () => {
        if (!title.value.trim()) { clear(err).append(h("div", { class: "notice bad" }, "Enter a name.")); return; }
        try {
          const a = await api("/api/assignments", { method: "POST", body: { title: title.value, class_name: cls.value } });
          close(); location.hash = `#/a/${a.id}/key`;
        } catch (e) { clear(err).append(h("div", { class: "notice bad" }, errText(e))); }
      } }, "Create")]);
  });
}

export function rerender() { route(); }
export { toast };
boot();
