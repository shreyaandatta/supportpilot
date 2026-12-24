// The 3D layer: sculpted models from static/models, posed by the scroll position.
//   createScene(canvas, labels) -> { ready, setTime, frame, react, pointer, dispose }
// setTime takes "story time": 0 is the top of the page and each chapter lasts 1.
// Every shape comes from a .glb file. Only the stars are made here.
import {
  AdditiveBlending, BufferAttribute, BufferGeometry, Color, DirectionalLight, GLTFLoader, Group, HemisphereLight,
  MathUtils, NeutralToneMapping, PerspectiveCamera, Points, Scene, ShaderMaterial, Vector3, WebGLRenderer,
} from "../vendor/three.min.js";

const { gsap } = window;
const { clamp, lerp } = MathUtils;
const MODELS = ["pilot", "bubble", "docs", "plane", "pin", "shield"];
const FOV = 28;
const LABELS = [
  "Mera order kahan hai?", "Refund kab aayega?", "Order cancel kaise karu?", "Where is my order?",
  "COD milega?", "Refund kab aayega?", "Password bhool gaya", "Mera order kahan hai?", "Delivery kab hogi?",
];

// --- Poses: one per chapter, desktop first, then what a phone changes ---
// Camera: az/el orbit angles, dist, target (tx, ty, tz), and sx/sy, which slide the picture across the
// screen (fractions of its size, right and up) to leave room for the words. On a phone the camera is
// instead fitted so that "box" (width, height, centre x, y) fills the space the words leave free.
const BASE = {
  az: 0, el: 0, dist: 4, tx: 0, ty: 0, tz: 0, sx: 0, sy: 0,
  px: 0, py: 0, pz: 0, rx: 0, ry: 0, rz: 0,
  aLz: 0.12, aLx: 0, aRz: -0.12, aRx: 0, hx: 0, hy: 0, hz: 0, wave: 0, shrug: 0,
  bubbles: 0, swarm: 0, doc: 0, shield: 0, dawn: 0,
};
const POSES = [
  { // hero
    at: { az: -0.12, el: 0.02, dist: 3.7, sx: 0.23, sy: -0.02, ry: -0.3, hy: -0.12, wave: 1, bubbles: 1 },
    phone: { box: [0.96, 1.2, 0, 0.02], ry: -0.1 },
    drift: { az: 0.12, dist: 3.95 },
  },
  { // the problem: small pilot, crowded sky
    at: { az: 0.28, el: 0.12, dist: 5.6, sy: 0.09, hx: 0.1, bubbles: 1, swarm: 1, aLz: 0.35, aRz: -0.35, dawn: 0 },
    phone: { box: [1.35, 1.35, 0, 0.06] },
    drift: { az: -0.3 },
  },
  { // docs fly in
    at: { az: 0.55, el: 0.1, dist: 3.9, sx: -0.22, ry: 0.75, hx: -0.12, aLz: 0.5, aRz: -0.5, aLx: -1.35, aRx: -1.35 },
    phone: { box: [1.1, 1.2, 0, 0.03] },
    drift: { az: 0.25, dist: 3.7 },
  },
  { // the answer: the page, with pins
    at: { az: -0.15, el: 0.04, dist: 4.1, sx: 0.2, px: 0.36, pz: -0.35, ry: -0.5, hx: 0.12, hy: -0.35, aRz: -1.05, aRx: -0.75, doc: 1 },
    phone: { box: [1.56, 1.22, 0.02, 0.02] },
    drift: { az: 0.2, dist: 3.8 },
  },
  { // the shrug, close and from below
    at: { az: 0, el: -0.1, dist: 3.15, sy: 0.05, shrug: 1, hz: 0.2, hx: -0.05 },
    phone: { box: [1.2, 1.2, 0, 0.02] },
    drift: { az: 0.14 },
  },
  { // Hinglish: proud
    at: { az: -0.3, el: -0.04, dist: 3.6, sx: -0.24, ry: 0.15, rz: -0.06, aLz: 1.8, aRz: -1.8, hx: -0.18, dawn: 0.25 },
    phone: { box: [1.05, 1.2, 0, 0.02] },
    drift: { az: 0.2 },
  },
  { // shield
    at: { az: 0.3, el: 0.03, dist: 3.9, sx: 0.22, px: 0.36, pz: -0.35, ry: 0, hy: -0.2, hz: -0.12, aRz: -0.9, aRx: -0.9, shield: 1, dawn: 0.6 },
    phone: { box: [1.5, 1.36, 0.05, -0.06] },
    drift: { az: 0.42 },
  },
  { // beside the chat
    at: { az: 0, el: 0.03, dist: 4.7, sx: 0.31, sy: -0.06, ry: -0.45, hy: -0.15, wave: 1, dawn: 1 },
    phone: { box: [0.98, 1.2, 0, 0.02], ry: 0 },
  },
];

const HERO_BUBBLES = [ // x, y, z, scale
  [-0.86, 0.52, -0.3, 0.6], [0.6, 0.78, -0.9, 0.62], [0.67, -0.4, 0.1, 0.48],
];
const HERO_BUBBLES_PHONE = [[-0.5, 0.6, 0.1, 0.52], [0.5, 0.72, -0.2, 0.58]];
const SWARM = [
  [-1.15, 0.72, 0.2, 0.72], [1.1, 0.75, -0.1, 0.78], [1.5, -0.12, 0.5, 0.62], [-1.75, -0.02, -0.4, 0.8], [-0.62, 1.12, -0.9, 0.7],
  [0.42, 1.12, -0.6, 0.66], [2.15, 0.5, -0.9, 0.8], [-0.95, -0.3, 0.75, 0.52], [-2.3, 0.85, -1, 0.8],
];
const SWARM_PHONE = [
  [-0.5, 0.75, 0.1, 0.6], [0.5, 0.66, 0.2, 0.6], [0.62, -0.05, 0.3, 0.46], [-0.6, 0.12, -0.2, 0.5],
];

const smooth = (t) => t * t * (3 - 2 * t);
const part = (t, from, to) => clamp((t - from) / (to - from), 0, 1);
const bezier = (out, a, b, c, d, t) => {
  const u = 1 - t;
  for (const k of ["x", "y", "z"]) out[k] = u * u * u * a[k] + 3 * u * u * t * b[k] + 3 * u * t * t * c[k] + t * t * t * d[k];
  return out;
};
const v = (x, y, z) => new Vector3(x, y, z);

export function createScene(canvas, labelLayer, freeSpace) {
  const phoneQuery = matchMedia("(max-width: 859px)");
  let phone = phoneQuery.matches;
  const renderer = new WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: "high-performance" });
  renderer.toneMapping = NeutralToneMapping;
  renderer.toneMappingExposure = 1.05;
  let ratio = Math.min(devicePixelRatio || 1, phone ? 1.75 : 2);

  const scene = new Scene();
  const camera = new PerspectiveCamera(FOV, 1, 0.1, 60);

  // --- Light: moonlit key, coral rim. Dawn warms all of it. ---
  const hemi = new HemisphereLight(0x9aa4ff, 0x3a2350, 1.25);
  const key = new DirectionalLight(0xfff1df, 2.5);
  key.position.set(2.4, 3.2, 4);
  const rim = new DirectionalLight(0xff7a59, 2.6);
  rim.position.set(-3, 1.2, -2.6);
  const edge = new DirectionalLight(0x7f86ff, 2);
  edge.position.set(3.4, 0.8, -2.4);
  scene.add(hemi, key, key.target, rim, edge);
  if (!phone) {
    renderer.shadowMap.enabled = true;
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    Object.assign(key.shadow.camera, { left: -1.6, right: 1.6, top: 1.6, bottom: -1.6, near: 1, far: 12 });
    key.shadow.normalBias = 0.02;
    key.shadow.radius = 5;
  }
  const NIGHT = { hemi: new Color(0x9aa4ff), key: new Color(0xfff1df), rim: new Color(0xff7a59) };
  const DAWN = { hemi: new Color(0xffd9c4), key: new Color(0xffe2c0), rim: new Color(0xffb45c) };

  // --- Stars ---
  const stars = (() => {
    const count = phone ? 160 : 380;
    const position = new Float32Array(count * 3);
    const seed = new Float32Array(count * 2);
    for (let i = 0; i < count; i++) {
      position[i * 3] = (Math.random() - 0.5) * 34;
      position[i * 3 + 1] = (Math.random() - 0.4) * 18;
      position[i * 3 + 2] = -4 - Math.random() * 16;
      seed[i * 2] = Math.random() * 6.28;
      seed[i * 2 + 1] = 0.35 + Math.random() ** 3 * 1.6;
    }
    const geometry = new BufferGeometry();
    geometry.setAttribute("position", new BufferAttribute(position, 3));
    geometry.setAttribute("seed", new BufferAttribute(seed, 2));
    const material = new ShaderMaterial({
      transparent: true, depthWrite: false, blending: AdditiveBlending,
      uniforms: { time: { value: 0 }, size: { value: 1 }, fade: { value: 1 } },
      vertexShader: `
        attribute vec2 seed; uniform float time; uniform float size; varying float glow;
        void main() {
          vec4 view = modelViewMatrix * vec4(position, 1.0);
          glow = 0.55 + 0.45 * sin(time * (0.6 + seed.y * 0.5) + seed.x);
          gl_PointSize = clamp(size * seed.y * 34.0 / -view.z, 1.5, 14.0);
          gl_Position = projectionMatrix * view;
        }`,
      fragmentShader: `
        uniform float fade; varying float glow;
        void main() {
          float d = length(gl_PointCoord - 0.5) * 2.0;
          gl_FragColor = vec4(1.0, 0.86, 0.62, exp(-d * d * 4.5) * glow * fade * 0.8);
        }`,
    });
    const points = new Points(geometry, material);
    points.frustumCulled = false;
    scene.add(points);
    return points;
  })();

  // --- State ---
  const S = { ...BASE };
  const intro = { p: 1, spin: 0 }; // 1: still far away, 0: arrived
  const R = { hop: 0, hx: 0, hy: 0, hz: 0, shrug: 0, wave: 0, think: 0, lift: 0 }; // reactions, added to the pose
  const look = { x: 0, y: 0, tx: 0, ty: 0 };
  let story = null;
  let time = 0;
  let clock = 0;
  let flap = 0;
  let actor = null;
  let bubbles = [];
  let thought = null;
  let pages = [];
  let page = null;
  let pins = [];
  let plane = null;
  let shield = null;
  let width = 1;
  let height = 1;

  function buildStory() {
    story?.kill();
    const spaces = phone ? freeSpace() : [];
    const pose = (i) => {
      const { at, phone: { box, ...changes } } = POSES[i];
      if (!phone) return { ...BASE, ...at };
      const [top, bottom] = spaces[i];
      const [w, h, x, y] = box;
      const seen = Math.max((h * height) / Math.max(120, bottom - top), (w * height) / (width - 12));
      const dist = seen / (2 * Math.tan((FOV * Math.PI) / 360));
      return { ...BASE, ...at, ...changes, dist, tx: x, ty: y, sx: 0, sy: 0.5 - (top + bottom) / 2 / height };
    };
    Object.assign(S, pose(0));
    story = gsap.timeline({ paused: true });
    POSES.forEach(({ drift }, i) => {
      if (i) story.to(S, { ...pose(i), duration: 0.4, ease: "power2.inOut" }, i - 0.14);
      if (drift) {
        const { dist, ...rest } = drift;
        const change = phone || !dist ? rest : drift; // phone distances are set by the narrow screen
        story.to(S, { ...change, duration: 0.56, ease: "none" }, i ? i + 0.28 : 0.02);
      }
    });
    story.progress(1).progress(0); // records every start value in order
    story.time(time);
  }

  // --- Models ---
  const centred = (model, y) => {
    const group = new Group();
    model.position.y = -y;
    group.add(model);
    scene.add(group);
    return group;
  };

  async function load() {
    const loader = new GLTFLoader();
    const files = await Promise.all(MODELS.map((name) => loader.loadAsync(`/static/models/${name}.glb`)));
    const model = Object.fromEntries(MODELS.map((name, i) => [name, files[i].scene]));
    for (const root of Object.values(model)) {
      root.traverse((node) => {
        if (!node.isMesh) return;
        node.castShadow = node.receiveShadow = true;
      });
    }

    const group = centred(model.pilot, 0.55);
    group.rotation.order = "YXZ";
    const get = (name) => model.pilot.getObjectByName(name);
    actor = { group, head: get("pilot_head"), armL: get("pilot_arm_L"), armR: get("pilot_arm_R"), wingL: get("pilot_wing_L"), wingR: get("pilot_wing_R") };
    actor.shoulder = actor.armL.position.y;
    model.pilot.traverse((node) => { // the face is a screen, so it gives off a little light
      if (node.isMesh && node.material.name === "MAT_Clay_Mint") {
        node.material = node.material.clone();
        node.material.emissive.copy(node.material.color);
        node.material.emissiveIntensity = 0.45;
      }
    });

    bubbles = LABELS.map((text, i) => {
      const copy = model.bubble.clone();
      copy.traverse((node) => (node.receiveShadow = false)); // most hang outside the shadow map
      for (const n of [1, 2, 3]) copy.getObjectByName(`bubble_dot_${n}`).visible = false; // words take their place
      const label = document.createElement("p");
      label.textContent = text;
      labelLayer.append(label);
      return { group: centred(copy, 0.35), label, phase: i * 1.7 };
    });
    const dots = model.bubble.clone();
    thought = { group: centred(dots, 0.35), dots: [1, 2, 3].map((n) => dots.getObjectByName(`bubble_dot_${n}`)) };
    thought.y = thought.dots[0].position.y;

    pages = Array.from({ length: 5 }, () => centred(model.docs.clone(), 0.34));
    page = centred(model.docs, 0.34);
    pins = [0, 1].map(() => {
      const pin = model.pin.clone();
      model.docs.add(pin);
      return pin;
    });
    plane = centred(model.plane, 0.1);
    shield = { group: centred(model.shield, 0.38), star: model.shield.getObjectByName("shield_star") };

    resize();
    buildStory();
    pose(0);
    await renderer.compileAsync(scene, camera);
    renderer.render(scene, camera);
    canvas.classList.add("ready");
  }

  function flyIn() {
    gsap.timeline()
      .to(intro, { p: 0, duration: 2.3, ease: "power3.out" })
      .fromTo(intro, { spin: 1 }, { spin: 0, duration: 2.1, ease: "power2.inOut" }, 0);
  }

  // --- Per frame ---
  const point = v(0, 0, 0);
  const ahead = v(0, 0, 0);
  const A = v(0, 0, 0), B = v(0, 0, 0), C = v(0, 0, 0), D = v(0, 0, 0);

  function placeCamera() {
    const level = Math.cos(S.el);
    camera.position.set(
      S.tx + S.dist * Math.sin(S.az) * level + look.x * 0.12,
      S.ty + S.dist * Math.sin(S.el) + look.y * 0.08,
      S.tz + S.dist * Math.cos(S.az) * level,
    );
    camera.lookAt(S.tx, S.ty, S.tz);
    camera.setViewOffset(width, height, -S.sx * width, S.sy * height, width, height);
    camera.updateMatrixWorld();
  }

  function placePilot() {
    const { group, head, armL, armR, wingL, wingR } = actor;
    const far = intro.p;
    const settle = 1 - far;
    group.position.set(
      S.px + far * 2.4 + Math.sin(far * 3.1) * -1.6,
      S.py + Math.sin(clock * 1.5) * 0.028 * settle + far * 1.5 + R.hop,
      S.pz - far * 9,
    );
    group.rotation.set(
      S.rx + far * 0.5 + Math.sin(clock * 1.1) * 0.02,
      S.ry - intro.spin * 1.1,
      S.rz + Math.sin(far * Math.PI) * 0.7 + Math.sin(clock * 0.9) * 0.025,
    );
    const shrug = clamp(S.shrug + R.shrug, 0, 1);
    const wave = clamp(S.wave * settle * settle + R.wave, 0, 1) * (1 - R.think);
    const swing = Math.sin(clock * 1.5 + 0.6) * 0.05;
    armL.rotation.set(lerp(S.aLx, -0.75, shrug), 0, lerp(lerp(S.aLz, 1.15, shrug), 2 + Math.sin(clock * 6.5) * 0.24, wave) + swing + R.lift);
    armR.rotation.set(lerp(lerp(S.aRx, -0.75, shrug), -1.9, R.think), 0, lerp(lerp(S.aRz, -1.15, shrug), 0.35, R.think) - swing - R.lift);
    armL.position.y = armR.position.y = actor.shoulder + shrug * (0.045 + Math.max(0, Math.sin(clock * 1.8)) * 0.015);
    head.rotation.set(S.hx + R.hx - look.y * 0.16, S.hy + R.hy + look.x * 0.3, S.hz + R.hz + Math.sin(clock * 0.8) * 0.02);
    const beat = Math.sin(flap) * (0.2 + far * 0.35);
    wingL.rotation.y = 0.12 + beat;
    wingR.rotation.y = -0.12 - beat;
  }

  function placeBubbles() {
    const hero = phone ? HERO_BUBBLES_PHONE : HERO_BUBBLES;
    const swarm = phone ? SWARM_PHONE : SWARM;
    const guard = part(time, 6.12, 6.86);
    const arrived = clamp(1 - intro.p * 1.6, 0, 1);
    bubbles.forEach((bubble, i) => {
      const { group, label, phase } = bubble;
      const from = hero[i];
      const to = swarm[i];
      let size = 0;
      if (guard > 0 && guard < 1 && i < 4) { // thrown at the shield, and turned away
        const t = part(guard, i * 0.17, i * 0.17 + 0.48);
        A.set(-1.5 + i * 0.25, 1.5 + (i % 2) * 0.3, 2.6);
        B.set(-0.32 + i * 0.05, 0.1 + (i % 2) * 0.12, 0.78);
        C.set(1.9 - (i % 2) * 3.9, 1.5 + i * 0.15, 1.3);
        if (t < 0.5) point.lerpVectors(A, B, smooth(t * 2));
        else point.lerpVectors(B, C, 1 - (1 - (t - 0.5) * 2) ** 2);
        group.position.copy(point);
        size = 0.36 * smooth(part(t, 0, 0.2)) * (1 - smooth(part(t, 0.78, 1)));
      } else if (to) {
        const late = clamp(S.swarm * 1.7 - i * 0.08, 0, 1);
        const t = from ? S.swarm : smooth(late);
        const start = from ?? [to[0] * 2.2, to[1] * 1.6 + 0.5, to[2] - 3, 0];
        group.position.set(
          lerp(start[0], to[0], t) + Math.sin(clock * 0.6 + phase) * 0.05,
          lerp(start[1], to[1], t) + Math.sin(clock * 0.9 + phase) * 0.05,
          lerp(start[2], to[2], t),
        );
        size = lerp(start[3], to[3], t) * S.bubbles * arrived;
      }
      group.visible = size > 0.02;
      label.style.visibility = group.visible ? "visible" : "hidden";
      if (!group.visible) return;
      group.scale.setScalar(size);
      group.quaternion.copy(camera.quaternion); // the words must stay readable
      group.rotateZ(Math.sin(clock * 0.7 + phase) * 0.05);

      point.copy(group.position).project(camera);
      const depth = camera.position.distanceTo(group.position);
      const scale = (size * height) / (2 * Math.tan((FOV * Math.PI) / 360) * depth) / 245;
      label.style.opacity = clamp((scale - 0.25) * 4, 0, 1);
      label.style.transform = `translate(${(point.x * 0.5 + 0.5) * width}px, ${(0.5 - point.y * 0.5) * height}px) `
        + `scale(${scale}) rotate(${-Math.sin(clock * 0.7 + phase) * 0.05}rad)`;
    });

    thought.group.visible = R.think > 0.02;
    if (thought.group.visible) {
      thought.group.position.copy(actor.group.position).add(point.set(phone ? 0.6 : -0.52, phone ? 0.42 : 0.72, 0.1));
      thought.group.scale.setScalar(0.55 * R.think);
      thought.group.quaternion.copy(camera.quaternion);
      thought.dots.forEach((dot, i) => (dot.position.y = thought.y + Math.max(0, Math.sin(clock * 6 - i * 0.8)) * 0.07));
    }
  }

  function placeProps() {
    // Pages: sail in from the words' side, hang for a moment, then dive into the pilot's hands.
    const feed = part(time, 1.98, 2.86);
    let gulp = 0;
    pages.forEach((group, i) => {
      const raw = clamp(feed * 2.1 - i * 0.25, 0, 1);
      const t = 0.5 + ((2 * raw - 1) ** 3 + (2 * raw - 1)) / 4;
      group.visible = raw > 0 && raw < 1;
      gulp += Math.sin(part(raw, 0.86, 1) * Math.PI);
      if (!group.visible) return;
      const side = i % 2 ? 1 : -1;
      if (phone) A.set(side * 0.5, 1.9, 0.8); else A.set(0.9 + side * 0.5, 2.6, -0.4);
      if (phone) B.set(side * 0.56, 1, 0.8); else B.set(0.86 + side * 0.22, 1.15, 0.3);
      if (phone) C.set(side * 0.4, 0.2, 1.1); else C.set(0.72 + side * 0.1, 0.35, 0.9);
      D.set(0.16, -0.14, 0.2);
      bezier(group.position, A, B, C, D, t);
      group.scale.setScalar(lerp(0.85, 0.12, smooth(part(t, 0.45, 1))) * (phone ? 0.6 : 1));
      group.rotation.set(Math.sin(clock + i) * 0.12 - t * 0.6, S.az + side * 0.35 * (1 - t), side * (0.5 - t) * 0.7);
    });
    actor.group.scale.setScalar(1 + gulp * 0.035);

    // The cited page, and a pin for each source.
    page.visible = S.doc > 0.01;
    if (page.visible) {
      const s = smooth(clamp(S.doc, 0, 1));
      page.position.set(-0.36, -0.06 + Math.sin(clock * 1.2) * 0.015 - (1 - s) * 1.4, 0.3);
      page.rotation.set(0, 0.22 - (1 - s) * 2.4, 0.03);
      page.scale.setScalar(1.3 * s + 0.001);
      [[3.5, 0.03, 0.365], [3.66, -0.05, 0.235]].forEach(([at, x, y], i) => {
        const t = part(time, at - 0.07, at);
        const fall = (1 - t) ** 3;
        pins[i].visible = t > 0;
        pins[i].position.set(x, y + fall * 0.4, 0.075 + fall * 1.1);
        pins[i].rotation.set(0.42 + fall * 0.8, 0, i ? 0.22 : -0.2);
        pins[i].scale.setScalar(0.34 * Math.min(1, t * 3) + 0.001);
      });
    }

    // The plane carries a question from one chapter to the next.
    const routes = [
      [0.62, 1.12, [-2.6, -0.9, 1.2], [-0.8, -0.2, 1.6], [0.9, 0.3, 1], [3.2, 1.9, -1]],
      [2.92, 3.3, [-2.4, -0.5, 1.4], [-1.4, 0.9, 1.4], [-0.3, 1, 0.6], [0.4, 0.2, -0.1]],
      [6.8, 7.3, [1.2, 0.2, -0.5], [0.6, 1.2, 1], [-1.2, 0.9, 1.6], [-3.6, -0.3, 1.2]],
    ];
    const route = routes.find(([from, to]) => time > from && time < to);
    plane.visible = Boolean(route);
    if (route) {
      const t = part(time, route[0], route[1]);
      [A, B, C, D].forEach((corner, i) => corner.set(...route[i + 2]));
      bezier(plane.position, A, B, C, D, t);
      bezier(ahead, A, B, C, D, t + 0.02);
      plane.lookAt(ahead);
      plane.rotateZ(Math.sin(t * Math.PI) * 0.5);
      plane.scale.setScalar(0.85 * smooth(part(t, 0, 0.12)) * (1 - smooth(part(t, 0.88, 1))) + 0.001);
    }

    shield.group.visible = S.shield > 0.01;
    if (shield.group.visible) {
      const s = smooth(clamp(S.shield, 0, 1));
      const guard = part(time, 6.12, 6.86);
      let hit = 0;
      for (let i = 0; i < 4; i++) hit += Math.exp(-(((guard - (i * 0.17 + 0.24)) / 0.022) ** 2));
      shield.group.position.set(-0.24, -0.12 - (1 - s) * 1.8, 0.55 - hit * 0.05);
      shield.group.rotation.set(-hit * 0.08, 0.12 + (1 - s) * 3.4 + Math.sin(clock * 0.8) * 0.06, 0);
      shield.group.scale.setScalar(1.22 * s + 0.001);
      shield.star.rotation.z = Math.sin(clock * 1.3) * 0.12;
      shield.star.scale.setScalar(1 + hit * 0.3);
    }
  }

  function pose(dt) {
    clock += dt;
    flap += dt * (7 + intro.p * 22 + R.hop * 60);
    look.x += (look.tx - look.x) * (1 - Math.exp(-dt * 5));
    look.y += (look.ty - look.y) * (1 - Math.exp(-dt * 5));
    placeCamera();
    placePilot();
    placeProps();
    placeBubbles();
    const day = S.dawn;
    hemi.color.lerpColors(NIGHT.hemi, DAWN.hemi, day);
    key.color.lerpColors(NIGHT.key, DAWN.key, day);
    rim.color.lerpColors(NIGHT.rim, DAWN.rim, day);
    rim.intensity = lerp(2.6, 4, day);
    stars.material.uniforms.time.value = clock;
    stars.material.uniforms.fade.value = 1 - day;
    stars.position.set(-S.az * 1.5, time * -0.7, 0);
  }

  // --- Size and frame-rate guard ---
  function resize() {
    width = canvas.clientWidth || innerWidth;
    height = canvas.clientHeight || innerHeight;
    renderer.setPixelRatio(ratio);
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    stars.material.uniforms.size.value = ratio * (phone ? 0.8 : 1);
    if (phone || phoneQuery.matches) {
      phone = phoneQuery.matches;
      buildStory();
    }
  }
  const observer = new ResizeObserver(() => actor && resize());
  observer.observe(canvas);

  let slow = 0;
  function guardFrameRate(dt) {
    if (dt > 0.12) return; // the tab was in the background
    slow = clamp(slow + (dt > 0.024 ? 1 : -1.5), 0, 90);
    if (slow < 90 || ratio <= 1) return;
    slow = 0;
    ratio = Math.max(1, ratio - 0.35);
    if (ratio === 1) key.castShadow = false;
    resize();
  }

  function frame(dt) {
    if (!actor) return;
    guardFrameRate(dt);
    pose(Math.min(dt, 0.1));
    renderer.render(scene, camera);
  }

  // --- Reactions to the live chat ---
  let reaction = null;
  function react(mood) {
    if (!actor) return;
    reaction?.kill();
    reaction = gsap.timeline({ defaults: { duration: 0.45, ease: "power3.out" } });
    const rest = { hop: 0, hx: 0, hy: 0, hz: 0, shrug: 0, wave: 0, think: 0, lift: 0 };
    if (mood === "thinking") reaction.to(R, { ...rest, think: 1, hx: -0.2, hz: 0.14 });
    else if (mood === "answer") {
      reaction.to(R, { ...rest, hop: 0.16, lift: 1.7, hx: -0.15, duration: 0.3 })
        .to(R, { hop: 0, duration: 0.45, ease: "power2.in" })
        .to(R, { hx: 0.22, duration: 0.2 }).to(R, { hx: -0.05, duration: 0.25 })
        .to(R, { ...rest, duration: 0.9 }, "+=0.5");
    } else if (mood === "unknown") reaction.to(R, { ...rest, shrug: 1, hz: 0.2 }).to(R, { ...rest, duration: 0.9 }, "+=3.5");
    else if (mood === "error") {
      reaction.to(R, { ...rest, hx: 0.3 }).to(R, { hy: 0.3, duration: 0.2 }).to(R, { hy: -0.3, duration: 0.3 })
        .to(R, { ...rest, duration: 0.7 });
    } else if (mood === "wave") reaction.to(R, { ...rest, wave: 1 }).to(R, { ...rest, duration: 0.8 }, "+=1.2");
    else reaction.to(R, rest);
  }

  return {
    ready: load(),
    flyIn,
    frame,
    react,
    layout: resize,
    setTime(value) {
      time = value;
      story?.time(value);
    },
    pointer(x, y) {
      look.tx = x;
      look.ty = y;
    },
    dispose() {
      observer.disconnect();
      story?.kill();
      renderer.dispose();
      labelLayer.replaceChildren();
    },
  };
}
