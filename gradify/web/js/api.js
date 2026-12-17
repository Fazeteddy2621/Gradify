// JSON API client with CSRF header and readable errors.
let csrf = null;
export const setCsrf = (t) => { csrf = t; };

export async function api(path, { method = "GET", body, form } = {}) {
  const opts = { method, headers: {}, credentials: "same-origin" };
  if (method !== "GET" && csrf) opts.headers["X-CSRF-Token"] = csrf;
  if (form) opts.body = form;
  else if (body !== undefined) { opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
  const r = await fetch(path, opts);
  let data = null;
  const ct = r.headers.get("content-type") || "";
  if (ct.includes("application/json")) data = await r.json();
  if (!r.ok) {
    const err = new Error(typeof data?.detail === "string" ? data.detail : data?.detail?.message || r.statusText);
    err.status = r.status; err.detail = data?.detail;
    throw err;
  }
  return data;
}

export async function download(path) {
  const r = await fetch(path, { credentials: "same-origin" });
  if (!r.ok) {
    let d; try { d = await r.json(); } catch { d = {}; }
    const e = new Error(typeof d.detail === "string" ? d.detail : "Download failed"); e.detail = d.detail; throw e;
  }
  const blob = await r.blob();
  const cd = r.headers.get("content-disposition") || "";
  const m = cd.match(/filename="([^"]+)"/);
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = m ? m[1] : "download";
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}
