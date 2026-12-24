// Finds a nonce so that SHA-256("<challenge>:<nonce>") starts with enough zero bits.
// Plain synchronous SHA-256: crypto.subtle is async and far slower for tiny inputs.

const K = new Uint32Array(64);
const START = new Uint32Array(8);

// The constants are the fractional parts of roots of the first primes.
(() => {
  const fraction = (x) => ((x - Math.floor(x)) * 2 ** 32) >>> 0;
  let count = 0;
  for (let n = 2; count < 64; n++) {
    let prime = true;
    for (let d = 2; d * d <= n; d++) if (n % d === 0) prime = false;
    if (!prime) continue;
    if (count < 8) START[count] = fraction(Math.sqrt(n));
    K[count++] = fraction(Math.cbrt(n));
  }
})();

const W = new Uint32Array(64);

// Mixes the 64 bytes at offset into the state.
function compress(state, bytes, offset) {
  for (let i = 0; i < 16; i++) {
    const at = offset + i * 4;
    W[i] = (bytes[at] << 24) | (bytes[at + 1] << 16) | (bytes[at + 2] << 8) | bytes[at + 3];
  }
  for (let i = 16; i < 64; i++) {
    const x = W[i - 15], y = W[i - 2];
    const s0 = ((x >>> 7) | (x << 25)) ^ ((x >>> 18) | (x << 14)) ^ (x >>> 3);
    const s1 = ((y >>> 17) | (y << 15)) ^ ((y >>> 19) | (y << 13)) ^ (y >>> 10);
    W[i] = (W[i - 16] + s0 + W[i - 7] + s1) | 0;
  }
  let a = state[0], b = state[1], c = state[2], d = state[3];
  let e = state[4], f = state[5], g = state[6], h = state[7];
  for (let i = 0; i < 64; i++) {
    const s1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
    const t1 = (h + s1 + ((e & f) ^ (~e & g)) + K[i] + W[i]) | 0;
    const s0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
    const t2 = (s0 + ((a & b) ^ (a & c) ^ (b & c))) | 0;
    h = g; g = f; f = e; e = (d + t1) | 0;
    d = c; c = b; b = a; a = (t1 + t2) | 0;
  }
  state[0] += a; state[1] += b; state[2] += c; state[3] += d;
  state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

function solve(challenge, difficulty) {
  const prefix = new TextEncoder().encode(`${challenge}:`);
  // Whole blocks at the start never change, so they are hashed once.
  const fixed = prefix.length - (prefix.length % 64);
  const middle = START.slice();
  for (let at = 0; at < fixed; at += 64) compress(middle, prefix, at);
  const rest = prefix.subarray(fixed);

  const state = new Uint32Array(8);
  const block = new Uint8Array(128);
  const view = new DataView(block.buffer);
  for (let nonce = 0; ; nonce++) {
    const digits = String(nonce);
    let length = rest.length;
    block.fill(0);
    block.set(rest);
    for (let i = 0; i < digits.length; i++) block[length++] = digits.charCodeAt(i);
    block[length] = 0x80;
    const size = length + 9 <= 64 ? 64 : 128;
    view.setUint32(size - 4, (fixed + length) * 8);
    state.set(middle);
    for (let at = 0; at < size; at += 64) compress(state, block, at);

    // The server never asks for more than 32 bits.
    if (Math.clz32(state[0]) >= difficulty) return digits;
  }
}

onmessage = ({ data }) => postMessage(solve(data.challenge, data.difficulty));
