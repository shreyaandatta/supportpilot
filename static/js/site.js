// The scroll story around the chat: smooth scrolling, chapter progress, text entrances and the 3D scene.
// Nothing here is needed to read the page or use the chat.
import { useLenis } from "./scroll.js";

const root = document.documentElement;
const $ = (id) => document.getElementById(id);
const clamp = (x) => Math.min(1, Math.max(0, x));
const part = (t, from, to) => clamp((t - from) / (to - from));
const chapters = [...document.querySelectorAll(".chapter")];

// One hundred questions: found before tuning, found after, still missed.
const dots = Array.from({ length: 100 }, (_, i) => {
  const dot = document.createElement("i");
  dot.className = i < 69 ? "before" : i < 91 ? "after" : "";
  return dot;
});
$("dots").append(...dots);

function script(src) {
  return new Promise((resolve, reject) => {
    const tag = document.createElement("script");
    tag.src = src;
    tag.onload = resolve;
    tag.onerror = reject;
    document.head.append(tag);
  });
}

// The bar turns solid once the chat slides under it.
new IntersectionObserver(([entry]) => {
  document.querySelector(".bar").classList.toggle("solid", entry.boundingClientRect.top < 80);
}, { rootMargin: "-76px 0px 0px", threshold: [0, 0.5, 0.9, 1] }).observe($("chat-title"));

if (root.classList.contains("live")) start().catch(giveUp);

let cleanUp = () => {};
function giveUp(error) {
  console.warn("The still version is shown instead.", error);
  cleanUp();
  root.classList.remove("live"); // the plain document, with still renders
}

async function start() {
  await script("/static/vendor/gsap.min.js");
  await Promise.all([script("/static/vendor/ScrollTrigger.min.js"), script("/static/vendor/SplitText.min.js"), script("/static/vendor/lenis.min.js")]);
  const { gsap, ScrollTrigger, SplitText, Lenis } = window;
  gsap.registerPlugin(ScrollTrigger, SplitText);
  ScrollTrigger.config({ ignoreMobileResize: true });

  const lenis = new Lenis({ lerp: 0.09 });
  useLenis(lenis);
  lenis.on("scroll", ScrollTrigger.update);
  const tickLenis = (time) => lenis.raf(time * 1000);
  gsap.ticker.add(tickLenis);
  gsap.ticker.lagSmoothing(0);

  // --- Story time: 0 at the top, one unit per chapter ---
  const last = chapters.length - 1;
  const spans = chapters.map((section, i) => ScrollTrigger.create({
    trigger: section,
    start: i ? "top 50%" : "top top",
    end: i === last ? "top top" : "bottom 50%",
  }));
  const storyTime = () => spans.reduce((sum, span) => sum + span.progress, 0);

  const rail = buildRail();
  const example = splitExample();
  const rows = [...$("rows").children];
  const copies = chapters.slice(0, last).map((section) => section.querySelector(".copy"));
  let scene = null;
  let shown = -1;

  function draw(T) {
    // Sky: climb above the clouds, then come down into the morning.
    const climb = Math.min(part(T, 0.1, 1.2), 1 - part(T, 6.6, 7.6));
    $("sky").style.transform = `translate3d(0, ${8 + climb * 19}%, 0)`;
    $("dawn").style.opacity = part(T, 4.8, 7.6);

    $("scrim").style.opacity = Math.min(part(T, 0.7, 1.05), 1 - part(T, 6.8, 7.1)); // phones only

    // Big words behind the pilot
    const crowd = Math.min(part(T, 0.75, 1.15), 1 - part(T, 1.72, 1.98));
    $("rows").style.visibility = crowd ? "visible" : "hidden";
    if (crowd) {
      $("rows").style.opacity = crowd;
      rows.forEach((row, i) => (row.style.transform = `translate3d(${i % 2 ? -46 + (T - 1) * 26 : -4 - (T - 1) * 26 - i * 5}vw, 0, 0)`));
    }
    const shrug = Math.min(part(T, 3.93, 4.22), 1 - part(T, 4.74, 4.95));
    $("unknown").style.visibility = shrug ? "visible" : "hidden";
    if (shrug) {
      $("unknown").style.opacity = shrug;
      $("unknown").style.transform = `scale(${1.12 - 0.12 * part(T, 3.93, 4.8)})`;
    }

    // Words fade as they leave, before they reach the bar.
    copies.forEach((copy, i) => {
      const left = (i + 1 - T) * (spans[i].end - spans[i].start) / innerHeight;
      copy.style.opacity = part(left, 0.05, 0.36);
    });

    example(T - 3);

    // Hinglish: the 22 extra finds light up one by one.
    const gained = Math.round(22 * part(T, 5.3, 5.62));
    dots.forEach((dot, i) => i >= 69 && i < 91 && (dot.className = i < 69 + gained ? "after" : ""));
    $("pct").textContent = `${69 + gained}%`;

    rail(T);
    scene?.setTime(T);
  }

  const panel = $("panel");
  const tick = (_, delta) => {
    const T = storyTime();
    if (T !== shown) draw((shown = T));
    if (!scene) return;
    if (T >= last + 1) { // on a phone the chat can cover the whole scene
      const box = panel.getBoundingClientRect();
      if (box.top <= 0 && box.bottom >= innerHeight && box.width > innerWidth * 0.9) return;
    }
    scene.frame(delta / 1000);
  };
  gsap.ticker.add(tick);

  // --- Links that jump inside the page ---
  // How far into each chapter everything has arrived: a jump lands there, not on a half-told story.
  const settled = { night: 0.4, docs: 0.35, answer: 0.75, honest: 0.5, hinglish: 0.7, limits: 0.75 };
  const landing = (target) => {
    const span = spans[chapters.indexOf(target)];
    return target.id in settled ? span.start + settled[target.id] * (span.end - span.start) : target;
  };
  const onClick = (event) => {
    const link = event.target.closest('a[href^="#"]');
    const target = link && $(link.hash.slice(1));
    if (!target || event.defaultPrevented || event.metaKey || event.ctrlKey || event.shiftKey) return;
    event.preventDefault();
    history.pushState(null, "", link.hash);
    if (target.id === "chat") return toChat();
    lenis.scrollTo(landing(target), { duration: 1.6 });
    const heading = target.querySelector("h1, h2");
    heading.tabIndex = -1;
    heading.focus({ preventScroll: true });
  };
  document.addEventListener("click", onClick);

  // Straight to the chat, without racing through the whole story.
  function toChat() {
    const heading = $("chat-title");
    gsap.timeline()
      .set("#veil", { visibility: "visible" })
      .to("#veil", { opacity: 1, duration: 0.25, ease: "power2.in" })
      .add(() => {
        lenis.resize();
        lenis.scrollTo($("chat"), { immediate: true, force: true });
        ScrollTrigger.update();
        const typing = matchMedia("(pointer: fine)").matches ? $("question") : heading;
        typing.focus({ preventScroll: true });
      })
      .to("#veil", { opacity: 0, duration: 0.5, ease: "power2.out" }, "+=0.08")
      .set("#veil", { visibility: "hidden" })
      .add(() => scene?.react("wave"), "<");
  }

  // --- Words arriving ---
  const splits = [];
  document.fonts.ready.then(() => {
    if (!root.classList.contains("live")) return;
    for (const section of chapters) {
      const heading = section.querySelector("h1, h2");
      const rest = [...section.querySelectorAll(".copy > :not(h1, h2, .sr-only), .chat-wrap > .lede")];
      const first = section.id === "top";
      const trigger = first ? null : { trigger: section, start: "top 42%", toggleActions: "play none none reverse" };
      splits.push(SplitText.create(heading, {
        type: "lines", mask: "lines", linesClass: "line", autoSplit: true,
        onSplit: (self) => gsap.from(self.lines, { yPercent: 115, rotate: 2.5, transformOrigin: "0 100%", duration: 1.1, ease: "expo.out", stagger: 0.09, scrollTrigger: trigger }),
      }));
      gsap.from(rest, { y: 28, autoAlpha: 0, duration: 0.9, ease: "power3.out", stagger: 0.08, delay: first ? 0.35 : 0.18, scrollTrigger: trigger });
    }
    const signoff = document.querySelector(".signoff");
    splits.push(SplitText.create(signoff, {
      type: "chars", mask: "chars",
      onSplit: (self) => gsap.from(self.chars, { yPercent: 110, duration: 0.9, ease: "expo.out", stagger: 0.025, scrollTrigger: { trigger: signoff, start: "top 88%" } }),
    }));
    ScrollTrigger.refresh();
    // The same for a page opened or reloaded on a chapter's address.
    const linked = location.hash.slice(1);
    if (linked in settled) {
      lenis.resize();
      lenis.scrollTo(landing($(linked)), { immediate: true, force: true });
    }
  });

  cleanUp = () => {
    gsap.ticker.remove(tick);
    gsap.ticker.remove(tickLenis);
    splits.forEach((split) => split.revert());
    ScrollTrigger.getAll().forEach((trigger) => trigger.kill(true));
    gsap.globalTimeline.getChildren(true, true, true).forEach((tween) => tween.revert());
    document.removeEventListener("click", onClick);
    example(1);
    copies.forEach((copy) => (copy.style.opacity = ""));
    dots.forEach((dot, i) => i >= 69 && i < 91 && (dot.className = "after"));
    $("pct").textContent = "91%";
    lenis.destroy();
    useLenis(null);
    scene?.dispose();
    scene = null;
  };

  // The chat changes the height of the page.
  let settle;
  new ResizeObserver(() => {
    clearTimeout(settle);
    settle = setTimeout(() => ScrollTrigger.refresh(), 200);
  }).observe(panel);

  // --- 3D, once the words are on screen ---
  await new Promise((resolve) => (window.requestIdleCallback ?? setTimeout)(resolve, { timeout: 600 }));
  const { createScene } = await import("./scene.js");
  const made = createScene($("scene"), $("labels"), freeSpace);
  made.setTime(storyTime());
  await made.ready;
  scene = made;
  document.fonts.ready.then(() => scene?.layout());
  scene.setTime(storyTime());
  scene.flyIn();
  $("scene").addEventListener("webglcontextlost", () => giveUp(new Error("The graphics context was lost.")));
  document.addEventListener("pilot", (event) => scene?.react(event.detail));
  if (matchMedia("(pointer: fine)").matches) {
    addEventListener("pointermove", (event) => scene?.pointer(event.clientX / innerWidth * 2 - 1, 1 - event.clientY / innerHeight * 2), { passive: true });
  }
}

// Phones: the part of the screen, per chapter, that the words leave to the pilot. [top, bottom] in px.
function freeSpace() {
  const bar = document.querySelector(".bar").offsetHeight;
  return chapters.map((section) => {
    const words = section.querySelector(".copy");
    if (section.id === "top") return [words.offsetTop + words.offsetHeight + 28, section.querySelector(".pane").offsetHeight - 34];
    if (section.id === "chat") return [bar, $("chat-title").offsetTop - 18];
    return [section.id === "honest" ? bar + innerWidth * 0.13 : bar, words.offsetTop - 18];
  });
}

function buildRail() {
  const list = $("rail").firstElementChild;
  const links = chapters.map((section) => {
    const item = document.createElement("li");
    const link = document.createElement("a");
    const bar = document.createElement("i");
    const name = document.createElement("span");
    link.href = `#${section.id}`;
    name.textContent = section.dataset.name;
    link.append(bar, name);
    item.append(link);
    list.append(item);
    return { link, bar };
  });
  let current = -1;
  return (T) => {
    links.forEach(({ bar }, i) => bar.style.setProperty("--p", clamp(T - i)));
    $("rail").classList.toggle("away", T > chapters.length - 0.98);
    const now = Math.min(chapters.length - 1, Math.floor(T));
    document.querySelector(".bar").classList.toggle("top", T < 0.55);
    document.querySelector(".bar").classList.toggle("here", T > chapters.length - 0.4);
    if (now === current) return;
    links[current]?.link.removeAttribute("aria-current");
    links[(current = now)].link.setAttribute("aria-current", "step");
  };
}

// The example question types itself, then the answer arrives word by word with its two citations.
function splitExample() {
  const question = $("ex-question").firstElementChild;
  const answer = $("ex-answer");
  const pieces = (node, pattern) => node.textContent.match(pattern).map((text) => {
    const span = document.createElement("span");
    span.textContent = text;
    return span;
  });
  const letters = pieces(question, /[\s\S]/g);
  question.replaceChildren(...letters);
  const words = [...answer.childNodes].flatMap((node) => (node.nodeType === Node.TEXT_NODE ? pieces(node, /\s*\S+\s?/g) : [node]));
  answer.replaceChildren(...words);
  const marks = words.filter((word) => word.tagName === "B");
  const split = words.indexOf(marks[0]);
  const show = (node, on) => (node.style.opacity = on ? 1 : 0);
  return (t) => {
    const typed = part(t, 0.12, 0.3) * letters.length;
    show($("ex-question"), typed >= 1);
    letters.forEach((letter, i) => show(letter, i < typed));
    show(answer, t > 0.34);
    words.forEach((word, i) => {
      const at = i <= split ? 0.36 + (0.13 * i) / split : 0.51 + (0.14 * (i - split)) / (words.length - 1 - split);
      show(word, t >= at);
    });
    show($("ex-source-1"), t >= 0.5);
    show($("ex-source-2"), t >= 0.66);
  };
}
