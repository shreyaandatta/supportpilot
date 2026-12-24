// Runs before the first paint. "live" turns on the scroll story and its 3D scene; without it the page is
// a plain document with still renders (reduced motion, no WebGL, data saver, very small devices).
(() => {
  const root = document.documentElement;
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches
    || navigator.connection?.saveData
    || navigator.deviceMemory < 2
    || navigator.hardwareConcurrency < 3
    || new URLSearchParams(location.search).has("still");
  if (still) return;
  try {
    const gl = document.createElement("canvas").getContext("webgl2");
    if (!gl) return;
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    root.classList.add("live");
  } catch {
    // The still version is already on the page.
  }
})();
