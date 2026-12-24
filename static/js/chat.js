import { $, el, api, countdown } from "./common.js";
import { postWithProof, prepare } from "./pow.js";
import { scrollToElement as scrollTo } from "./scroll.js";

const SVG = "http://www.w3.org/2000/svg";
const ICONS = {
  up: "M7 10v11H4V10zM7 10l5-7c1.7 0 2.5 1.3 2 3l-1 3h5.5c1.3 0 2.2 1.2 1.9 2.4l-1.7 7.8c-.2 1-1 1.8-2.1 1.8H7",
  down: "M7 14V3H4v11zM7 14l5 7c1.7 0 2.5-1.3 2-3l-1-3h5.5c1.3 0 2.2-1.2 1.9-2.4l-1.7-7.8C18.4 3.8 17.6 3 16.5 3H7",
  copy: "M9 9h11v11H9zM15 5V4H4v11h1",
};

const form = $("ask");
const input = $("question");
const send = $("send");
const log = $("log");

let config = { max_question_chars: 500, max_history_turns: 2, support_contact: null };
const history = []; // ids of the answers so far, oldest first
let pending = null; // AbortController of the question being answered
let failed = null; // { item, stop } of the last failed question
let turnCount = 0;

// The pilot in the 3D scene reacts to the chat (static/js/scene.js).
const pilot = (mood) => document.dispatchEvent(new CustomEvent("pilot", { detail: mood }));

function announce(message) {
  $("announce").textContent = "";
  requestAnimationFrame(() => ($("announce").textContent = message));
}

function icon(name) {
  const svg = document.createElementNS(SVG, "svg");
  for (const [key, value] of Object.entries({
    viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": "1.5",
    "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true",
  })) svg.setAttribute(key, value);
  const path = document.createElementNS(SVG, "path");
  path.setAttribute("d", ICONS[name]);
  svg.append(path);
  return svg;
}

// --- Composer ---

function updateCounter() {
  const used = input.value.length;
  const max = config.max_question_chars;
  $("counter").textContent = `${used} / ${max}`;
  $("counter").classList.toggle("near", used >= max * 0.9);
  send.disabled = pending !== null || !input.value.trim();
}

function setPending(controller) {
  pending = controller;
  for (const button of $("suggestions").querySelectorAll("button")) button.disabled = controller !== null;
  updateCounter();
}

input.addEventListener("input", updateCounter);
input.addEventListener("input", () => prepare("chat"));
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") pending?.abort();
});

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = input.value.trim();
  if (!question || pending) return;
  input.value = "";
  ask(question);
});

// --- Asking ---

async function ask(question, item) {
  if (pending) return;
  if (failed) {
    failed.stop();
    if (failed.item !== item) failed.item.remove();
    failed = null;
  }
  if (!item) {
    item = el("li", { class: "turn" }, el("p", { class: "question", text: question }), el("div", { class: "reply" }));
    log.append(item);
  }
  const reply = item.querySelector(".reply");
  const controller = new AbortController();
  setPending(controller);

  reply.replaceChildren(
    el("div", { class: "loading" },
      el("p", { text: "Searching the help docs…" }),
      el("div", { class: "skeleton", "aria-hidden": "true" }, el("span"), el("span"), el("span")),
      el("button", { class: "button small", type: "button", text: "Cancel", onclick: () => controller.abort() }),
    ),
  );
  announce("Searching the help docs.");
  pilot("thinking");
  scrollTo(item, "start");

  const turns = config.max_history_turns;
  try {
    const result = await postWithProof(
      "chat",
      "/api/chat",
      { question, history: turns > 0 ? history.slice(-turns) : [] },
      controller.signal,
    );
    renderAnswer(reply, result);
    history.push(result.id);
    announce(`Answer: ${result.answer}`);
    pilot(result.known ? "answer" : "unknown");
    scrollTo(item, "start");
  } catch (error) {
    pilot(error.name === "AbortError" ? "idle" : "error");
    if (error.name === "AbortError") {
      item.remove();
      if (!input.value) input.value = question;
      input.focus();
      announce("Cancelled. Your question is back in the box.");
    } else {
      renderFailure(item, question, error);
    }
  } finally {
    setPending(null);
  }
}

function renderFailure(item, question, error) {
  const reply = item.querySelector(".reply");
  const box = el("div", { class: "notice failure" }, el("p", { text: error.message }));
  reply.replaceChildren(box);
  announce(error.message ?? "Something went wrong.");
  failed = { item, stop: () => {} };

  const retryable = error.status === 0 || error.status === 429 || error.status >= 500;
  if (retryable) {
    const retry = el("button", {
      class: "button small", type: "button", text: "Retry",
      onclick: () => {
        input.focus();
        ask(question, item);
      },
    });
    box.append(retry);
    if (error.retryAfter) {
      failed.stop = countdown(retry, error.retryAfter, "Retry", () => announce("You can retry now."));
    }
  } else if (!input.value) {
    input.value = question;
  }
  scrollTo(item, "nearest");
}

// --- Answers ---

function sourceLabel(source) {
  return [source.document, source.heading, source.page && `page ${source.page}`].filter(Boolean).join(", ");
}

// The answer as text, with each [n] or [1, 2] turned into links to its source cards.
function answerNodes(text, sources, prefix) {
  const byNumber = new Map(sources.map((source) => [source.n, source]));
  return text.split(/(\[\s*\d+(?:\s*,\s*\d+)*\s*\])/).flatMap((part, i) => {
    if (i % 2 === 0) return part ? [document.createTextNode(part)] : [];
    const numbers = part.match(/\d+/g).map(Number);
    if (!numbers.every((n) => byNumber.has(n))) return [document.createTextNode(part)];
    return numbers.map((n) =>
      el("a", {
        class: "cite", href: `#${prefix}-${n}`, text: String(n),
        "aria-label": `Source ${n}: ${sourceLabel(byNumber.get(n))}`,
        onclick: (event) => {
          event.preventDefault();
          showSource($(`${prefix}-${n}`));
        },
      }),
    );
  });
}

function showSource(card) {
  for (const other of log.querySelectorAll(".source.active")) other.classList.remove("active");
  card.classList.add("active");
  card.focus({ preventScroll: true });
  scrollTo(card, "nearest");
}

function sourceCard(source, prefix) {
  const where = [source.heading, source.page && `Page ${source.page}`].filter(Boolean).join(" · ");
  return el("li", { class: "source", id: `${prefix}-${source.n}`, tabindex: "-1" },
    el("span", { class: "cite", text: String(source.n) }),
    el("div", {},
      el("p", { class: "source-doc", text: source.document }),
      where && el("p", { class: "source-where", text: where }),
      el("p", { class: "source-snippet", text: source.snippet }),
    ),
  );
}

function supportNotice() {
  const contact = config.support_contact;
  const box = el("p", { class: "notice support" });
  if (!contact) {
    box.textContent = "Need more help? Please contact the shop's support team.";
    return box;
  }
  let href = null;
  if (/^https?:\/\//i.test(contact)) href = contact;
  else if (/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(contact)) href = `mailto:${contact}`;
  box.append("Need more help? Contact support: ", href ? el("a", { href, text: contact }) : contact);
  return box;
}

function renderAnswer(reply, result) {
  const prefix = `source-${++turnCount}`;
  const sources = result.sources ?? [];
  // Degraded: the AI limit is used up, so these are search results, not citations.
  const title = result.degraded ? "Closest help passages" : "Sources";
  reply.replaceChildren(el("p", { class: "answer" }, ...answerNodes(result.answer, sources, prefix)));
  if (sources.length) {
    reply.append(
      el("p", { class: "sources-title", text: title }),
      el("ol", { class: "sources", "aria-label": title }, ...sources.map((s) => sourceCard(s, prefix))),
    );
  }
  if (!result.known) reply.append(supportNotice());
  reply.append(...actions(result));
}

function actions(result) {
  const status = el("p", { class: "hint action-status", role: "status" });
  const votes = [
    [true, "up", "Helpful"],
    [false, "down", "Not helpful"],
  ].map(([helpful, name, label]) => {
    const button = el("button", { class: "button small", type: "button", "aria-pressed": "false" }, icon(name), label);
    button.addEventListener("click", () => vote(helpful, button));
    return button;
  });

  let saving = false;
  async function vote(helpful, button) {
    if (saving || button.getAttribute("aria-pressed") === "true") return;
    saving = true;
    status.textContent = "";
    try {
      await api("/api/feedback", { method: "POST", json: { answer_id: result.id, helpful } });
      for (const other of votes) other.setAttribute("aria-pressed", String(other === button));
      status.textContent = "Thanks for the feedback.";
    } catch (error) {
      status.textContent = error.message;
    } finally {
      saving = false;
    }
  }

  const copy = el("button", { class: "button small", type: "button" }, icon("copy"), "Copy answer");
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(result.answer);
      status.textContent = "Answer copied.";
    } catch {
      status.textContent = "Could not copy. Select the answer text and copy it instead.";
    }
  });

  return [el("div", { class: "actions" }, ...votes, copy), status];
}

// --- Start ---

async function loadConfig() {
  try {
    config = { ...config, ...(await api("/api/config")) };
  } catch {
    return; // asking still works with the defaults
  }
  input.maxLength = config.max_question_chars;
  updateCounter();
  const list = $("suggestions");
  list.replaceChildren(
    ...config.suggested_questions.map((question) =>
      el("li", {},
        el("button", {
          class: "button", type: "button", text: question, disabled: pending !== null,
          onclick: () => ask(question),
        }),
      ),
    ),
  );
  list.hidden = !config.suggested_questions.length;
}

updateCounter();
loadConfig();
