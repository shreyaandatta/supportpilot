// One place that scrolls the page, so the chat and the story never fight over it.

let lenis = null;
export const useLenis = (instance) => (lenis = instance);

const calm = matchMedia("(prefers-reduced-motion: reduce)");

export function scrollToElement(element, block = "start") {
  const box = element.getBoundingClientRect();
  const style = getComputedStyle(element);
  const top = box.top - (parseFloat(style.scrollMarginTop) || 0);
  const bottom = box.bottom + (parseFloat(style.scrollMarginBottom) || 0) - innerHeight;
  let by = top;
  if (block === "nearest") by = top < 0 || bottom > top ? top : Math.max(0, bottom);
  else if (top > 0) { // no further than the end of the chat: a short answer should not pull the footer in
    const panel = element.closest(".panel");
    if (panel) by = Math.max(0, Math.min(top, panel.getBoundingClientRect().bottom + 24 - innerHeight));
  }
  if (Math.abs(by) < 2) return;
  if (lenis) {
    lenis.resize(); // an answer has just changed the height of the page
    lenis.scrollTo(scrollY + by, { duration: 0.9 });
  } else scrollTo({ top: scrollY + by, behavior: calm.matches ? "auto" : "smooth" });
}
