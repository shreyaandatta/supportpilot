import { $, el, api, countdown } from "./common.js";
import { postWithProof, prepare } from "./pow.js";

const VIEWS = ["loading", "disabled", "login", "panel"];
const LOGIN_NOTE = $("login-note").textContent;

let csrf = null;
let stopCountdown = () => {};

function announce(message) {
  $("announce").textContent = "";
  requestAnimationFrame(() => ($("announce").textContent = message));
}

function show(view) {
  for (const name of VIEWS) $(`view-${name}`).hidden = name !== view;
  $("logout").hidden = view !== "panel";
}

function showLogin(note = LOGIN_NOTE) {
  csrf = null;
  if ($("confirm").open) $("confirm").close("cancel");
  // Nothing from the session stays in the page.
  for (const id of ["documents", "unanswered", "usage"]) $(id).replaceChildren();
  $("upload-status").hidden = true;
  $("login-note").textContent = note;
  show("login");
  $("password").focus();
}

// Handles a dead session. Returns the message for anything else.
async function problem(error) {
  if (error.status === 401) {
    showLogin("Your session ended. Please log in again.");
    return null;
  }
  if (error.status === 403) {
    await checkSession(); // the token went stale, for example after logging in elsewhere
  }
  return error.message;
}

async function checkSession() {
  try {
    const session = await api("/api/admin/session");
    if (!session.enabled) return show("disabled");
    if (!session.authenticated) return showLogin();
    csrf = session.csrf_token;
    if ($("view-panel").hidden) {
      show("panel");
      refresh();
    }
  } catch (error) {
    show("loading");
    $("loading-text").textContent = error.message;
    $("loading-retry").hidden = false;
  }
}

$("loading-retry").addEventListener("click", () => {
  $("loading-retry").hidden = true;
  $("loading-text").textContent = "Checking your session…";
  checkSession();
});

// --- Log in and out ---

$("password").addEventListener("input", () => prepare("login"));

$("login").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = $("login-button");
  const message = $("login-error");
  if (button.disabled) return;
  stopCountdown();
  message.hidden = true;
  button.disabled = true;
  button.textContent = "Logging in…";
  try {
    const result = await postWithProof("login", "/api/admin/login", { password: $("password").value });
    csrf = result.csrf_token;
    $("password").value = "";
    button.textContent = "Log in";
    button.disabled = false;
    show("panel");
    $("main").focus();
    announce("Logged in.");
    refresh();
  } catch (error) {
    message.textContent = error.message;
    message.hidden = false;
    if (error.retryAfter) {
      stopCountdown = countdown(button, error.retryAfter, "Log in", () => announce("You can log in now."));
    } else {
      button.textContent = "Log in";
      button.disabled = false;
      $("password").select();
    }
  }
});

$("logout").addEventListener("click", async () => {
  $("logout").disabled = true;
  try {
    await api("/api/admin/logout", { method: "POST", csrf });
    showLogin("You are logged out.");
  } catch (error) {
    const message = await problem(error);
    if (message) uploadStatus(`Could not log out. ${message}`);
  } finally {
    $("logout").disabled = false;
  }
});

// --- Loading the panel ---

async function load(id, url, render) {
  const container = $(id);
  if (!container.firstChild) container.append(el("p", { class: "muted", text: "Loading…" }));
  try {
    const data = await api(url);
    if (csrf === null) return; // logged out meanwhile
    container.replaceChildren(...[render(data)].flat());
  } catch (error) {
    const message = await problem(error);
    if (!message) return;
    container.replaceChildren(
      el("div", { class: "notice" },
        el("p", { text: message }),
        el("button", { class: "button small", type: "button", text: "Reload", onclick: () => load(id, url, render) }),
      ),
    );
  }
}

const loadDocuments = () => load("documents", "/api/documents", renderDocuments);
const loadUnanswered = () => load("unanswered", "/api/admin/unanswered", renderUnanswered);
const loadUsage = () => load("usage", "/api/admin/usage", renderUsage);

function refresh() {
  loadDocuments();
  loadUnanswered();
  loadUsage();
}

const dateTime = (value) =>
  new Date(value).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;

// --- Documents ---

function uploadStatus(message) {
  $("upload-status").textContent = message;
  $("upload-status").hidden = false;
}

function renderDocuments(documents) {
  if (!documents.length) {
    return el("p", { class: "empty", text: "No documents yet. Upload one and visitors can ask about it." });
  }
  return el("ul", { class: "rows" }, ...documents.map((doc) =>
    el("li", {},
      el("div", {},
        el("p", { class: "row-title", text: doc.name }),
        el("p", { class: "hint", text: `${plural(doc.chunks, "section")} · added ${dateTime(doc.created_at)}` }),
      ),
      el("button", {
        class: "button small", type: "button", text: "Delete",
        "aria-label": `Delete ${doc.name}`,
        onclick: (event) => remove(doc, event.currentTarget),
      }),
    ),
  ));
}

function confirmDelete(name) {
  const dialog = $("confirm");
  $("confirm-text").textContent =
    `“${name}” will be removed and answers will no longer use it. This cannot be undone.`;
  dialog.returnValue = "cancel";
  dialog.showModal();
  return new Promise((resolve) =>
    dialog.addEventListener("close", () => resolve(dialog.returnValue === "delete"), { once: true }),
  );
}

async function remove(doc, button) {
  if (!(await confirmDelete(doc.name))) return;
  button.disabled = true;
  button.textContent = "Deleting…";
  try {
    await api(`/api/documents/${encodeURIComponent(doc.id)}`, { method: "DELETE", csrf });
    uploadStatus(`Deleted ${doc.name}.`);
  } catch (error) {
    const message = await problem(error);
    if (!message) return;
    uploadStatus(`Could not delete ${doc.name}. ${message}`);
  }
  await loadDocuments();
  loadUsage();
  $("docs-title").focus(); // the row that had focus is gone
}

$("upload").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = $("upload-button");
  const file = $("file").files[0];
  if (!file || button.disabled) return;
  const data = new FormData();
  data.append("file", file);
  button.disabled = true;
  button.textContent = "Uploading…";
  uploadStatus(`Uploading and indexing ${file.name}. This can take a minute.`);
  try {
    const result = await api("/api/documents", { method: "POST", body: data, csrf });
    uploadStatus(`Added ${result.name} (${plural(result.chunks, "section")}).`);
    $("upload").reset();
    loadDocuments();
    loadUsage();
  } catch (error) {
    const message = await problem(error);
    if (message) uploadStatus(message);
  } finally {
    button.disabled = false;
    button.textContent = "Upload";
  }
});

// --- Unanswered questions and usage ---

function renderUnanswered(questions) {
  if (!questions.length) {
    return el("p", { class: "empty", text: "Nothing unanswered so far." });
  }
  return el("ul", { class: "rows" }, ...questions.map((item) =>
    el("li", {},
      el("div", {},
        el("p", { class: "row-title", text: item.question }),
        el("p", { class: "hint", text: `Last asked ${dateTime(item.last_asked)}` }),
      ),
      el("span", { class: "count", text: `${item.count}×`, "aria-label": `asked ${plural(item.count, "time")}` }),
    ),
  ));
}

function meter(label, value, limit) {
  return el("div", { class: "meter" },
    el("p", {}, el("span", { text: label }), el("strong", { text: `${value} of ${limit}` })),
    el("progress", { max: Math.max(limit, 1), value: Math.min(value, limit), "aria-label": label }),
  );
}

function renderUsage(usage) {
  const day = new Intl.DateTimeFormat(undefined, { day: "numeric", month: "short", timeZone: "UTC" });
  const columns = ["Day", "Questions", "Unanswered", "Cached", "Gemini calls"];
  return [
    el("div", { class: "meters" },
      meter("Gemini calls today", usage.gemini_calls_today, usage.gemini_calls_limit),
      meter("Documents", usage.documents, usage.documents_limit),
    ),
    el("p", { class: "feedback", text: `Feedback: ${usage.feedback.up} helpful, ${usage.feedback.down} not helpful.` }),
    el("div", { class: "table-wrap", tabindex: "0", role: "region", "aria-label": "Last 14 days" },
      el("table", {},
        el("caption", { text: "Last 14 days (UTC)" }),
        el("thead", {}, el("tr", {}, ...columns.map((name) => el("th", { scope: "col", text: name })))),
        el("tbody", {}, ...usage.days.map((row) =>
          el("tr", {},
            el("th", { scope: "row", text: day.format(new Date(row.day)) }),
            ...[row.questions, row.unanswered, row.cached, row.gemini_calls].map((value) =>
              el("td", { text: String(value), class: value ? null : "zero" }),
            ),
          ),
        )),
      ),
    ),
  ];
}

checkSession();
