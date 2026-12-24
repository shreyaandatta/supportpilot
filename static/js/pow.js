// The server wants a small proof of work with each question and login (app/proof.py).
//   prepare("chat")                                  optional: solve one ahead of time
//   postWithProof("chat", "/api/chat", json, signal) POST with a proof in json.pow
import { api, ApiError } from "./common.js";

const KEEP_MS = 4 * 60 * 1000; // the server accepts a challenge for 5 minutes
const ready = new Map(); // purpose: { since, proof: Promise }

function work(challenge, difficulty, signal) {
  return new Promise((resolve, reject) => {
    const worker = new Worker("/static/js/pow-worker.js");
    const stop = () => {
      worker.terminate();
      signal?.removeEventListener("abort", cancel);
    };
    const cancel = () => {
      stop();
      reject(new DOMException("Cancelled", "AbortError"));
    };
    if (signal?.aborted) return cancel();
    signal?.addEventListener("abort", cancel);
    worker.onmessage = ({ data }) => {
      stop();
      resolve({ challenge, nonce: data });
    };
    worker.onerror = () => {
      stop();
      reject(new ApiError("Your browser could not run the security check. Reload the page.", 0));
    };
    worker.postMessage({ challenge, difficulty });
  });
}

async function solve(purpose, signal) {
  const { challenge, difficulty } = await api(`/api/challenge?for=${purpose}`, { signal });
  return work(challenge, difficulty, signal);
}

export function prepare(purpose) {
  const kept = ready.get(purpose);
  if (kept && Date.now() - kept.since < KEEP_MS) return;
  const proof = solve(purpose);
  ready.set(purpose, { since: Date.now(), proof });
  proof.catch(() => ready.delete(purpose)); // it is tried again when it is needed
}

async function take(purpose, signal) {
  const kept = ready.get(purpose);
  ready.delete(purpose); // each proof works once
  if (kept && Date.now() - kept.since < KEEP_MS) {
    const aborted = new Promise((_, reject) => {
      signal?.addEventListener("abort", () => reject(new DOMException("Cancelled", "AbortError")), { once: true });
    });
    try {
      return await Promise.race([kept.proof, aborted]);
    } catch (error) {
      if (error.name === "AbortError") throw error;
    }
  }
  return solve(purpose, signal);
}

export async function postWithProof(purpose, url, json, signal) {
  const send = async (pow) => api(url, { method: "POST", json: { ...json, pow }, signal });
  try {
    return await send(await take(purpose, signal));
  } catch (error) {
    if (error.status !== 428) throw error;
    return send(await solve(purpose, signal)); // it expired or got harder meanwhile
  }
}
