# SupportPilot website: design brief

## Concept: "the night flight desk"
A customer asks at 2 a.m. in Hinglish; a small pilot answers, and shows where it read the answer.
Warm, hand-sculpted clay characters in a deep night sky that turns to dawn as you scroll.

## Palette
Night #0d1030, dusk #2a2660, cloud white #f4f1ea, coral #ff7a59 (actions), amber #ffc35c (citations),
mint #6fe0b7 (verified). Soft matte clay materials, no photorealism.

## 3D models (all sculpted, see .claude/agents/sculptor.md)
| name | what | used in |
|---|---|---|
| pilot | friendly rounded robot pilot: goggles, headset, little wings or backpack; separate head, body, arms | hero walk-in/fly-in, reacts through the page; shrugs at "I don't know" |
| bubble | plump speech bubble | questions drifting in the hero |
| docs | stack of thick pages with a folded corner; top page separate | "drop in your docs" |
| plane | folded paper plane | carries the question between sections |
| pin | bookmark / map pin marker | citations |
| shield | rounded shield with a star or keyhole | safety section |

## Delivery
`static/models/<name>.glb` (under 400 KB and about 15k triangles each, origin at base centre,
+Y up, materials embedded, no textures needed, no Draco) and `static/models/node.json` listing
each model: name, file, parts (node names), height in metres, role on the page.
Save the Blender file as `design/supportpilot.blend` and a preview render per model in `design/previews/`.

## Page story (scroll)
1. Hero: pilot flies in, bubbles with real Hinglish questions drift around, one button to the live chat.
2. The problem: same questions, every night.
3. Docs fly into the pilot (upload).
4. Ask: a question types itself, the answer assembles, pins mark its sources.
5. It doesn't guess: pilot shrugs, honest "I don't know".
6. Hinglish tuning: top-6 retrieval 69% to 91% (vector search, generated test data).
7. Built for the public internet: shield, limits.
8. Live chat, then footer with stack, GitHub link and license.

## Reference patterns (studied 2026-12-24)
- DJI Avata 2 flight concept (Awwwards nominee, dji-avata-2.openship.mdxcorp.net): one persistent 3D
  canvas pinned behind numbered chapters; scrolling moves the camera to a new angle or close-up per
  chapter; large headline left, small spec card corner, thin chapter progress rail at the bottom.
- lenis.dev: smooth momentum scrolling and oversized type as the hero itself.
- Use: GSAP ScrollTrigger (pin + scrub), Lenis, three.js with GLTFLoader, all self-hosted (CSP is self only).
  Entrance ("walk-in") animations: the pilot flies in on load; each chapter's text and props enter on scroll.
- Respect reduced motion; on phones or weak GPUs show preview renders instead of live 3D.
