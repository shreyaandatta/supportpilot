// Shared by both pages. Text from the server only ever becomes text nodes.

export const $ = (id) => document.getElementById(id);

export function el(tag, props = {}, ...children) {
  const element = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (name === "class") element.className = value;
    else if (name === "text") element.textContent = value;
    else if (name.startsWith("on")) element.addEventListener(name.slice(2), value);
    else element.setAttribute(name, value === true ? "" : value);
  }
  element.append(...children.filter((child) => child !== null && child !== undefined && child !== false));
  return element;
}

export class ApiError extends Error {
  constructor(message, status, retryAfter) {
    super(message);
    this.status = status;
    this.retryAfter = retryAfter;
  }
}

export async function api(url, { method = "GET", json, body, csrf, signal } = {}) {
  const headers = {};
  if (json !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(json);
  }
  if (csrf) headers["X-CSRF-Token"] = csrf;

  let response, text;
  try {
    response = await fetch(url, { method, headers, body, signal });
    text = await response.text();
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new ApiError("Could not reach the server. Check your connection and try again.", 0);
  }

  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    // An oversized body can be refused in plain text.
  }
  if (response.ok) return data;

  const fallback = response.status === 413
    ? "That file is too large to upload."
    : `The request failed (${response.status}). Please try again.`;
  const retryAfter = Number(data?.retry_after ?? response.headers.get("Retry-After")) || 0;
  throw new ApiError(typeof data?.detail === "string" ? data.detail : fallback, response.status, retryAfter);
}

export function formatWait(seconds) {
  if (seconds < 60) return `${seconds}s`;
  const minutes = Math.ceil(seconds / 60);
  if (minutes < 60) return `${minutes} min`;
  const hours = Math.floor(minutes / 60);
  return minutes % 60 ? `${hours} h ${minutes % 60} min` : `${hours} h`;
}

// Keeps a button disabled, showing the time left. Returns a function that stops it.
export function countdown(button, seconds, label, onDone) {
  const end = Date.now() + seconds * 1000; // timers are throttled in background tabs
  let timer;
  const tick = () => {
    const left = Math.ceil((end - Date.now()) / 1000);
    if (left > 0) {
      button.disabled = true;
      button.textContent = `${label} in ${formatWait(left)}`;
      timer = setTimeout(tick, 500);
      return;
    }
    button.disabled = false;
    button.textContent = label;
    onDone?.();
  };
  tick();
  return () => clearTimeout(timer);
}
