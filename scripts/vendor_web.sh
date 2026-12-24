#!/bin/sh
# Rebuilds static/vendor from npm. The site's Content-Security-Policy allows no CDNs.
# Run: sh scripts/vendor_web.sh   (needs Node; nothing here runs on Vercel)
set -eu
out="$(cd "$(dirname "$0")/.." && pwd)/static/vendor"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$work"
npm init -y >/dev/null
npm install --ignore-scripts --no-audit --no-fund three@0.188.0 gsap@3.15.1 lenis@1.3.32 esbuild \
  @fontsource-variable/baloo-2@5 @fontsource-variable/anek-latin@5 >/dev/null

mkdir -p "$out/fonts"
# Only the parts of three.js that static/js/scene.js uses, in one minified file.
cat > three-entry.js <<'JS'
export {
  AdditiveBlending, BufferAttribute, BufferGeometry, Color, DirectionalLight, Group, HemisphereLight,
  MathUtils, NeutralToneMapping, PerspectiveCamera, PointLight, Points, Scene, ShaderMaterial, Vector3,
  WebGLRenderer,
} from "three";
export { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
JS
npx esbuild three-entry.js --bundle --minify --format=esm --target=es2022 --legal-comments=inline \
  --outfile="$out/three.min.js"

cp node_modules/three/LICENSE "$out/three.LICENSE.txt"
cp node_modules/lenis/LICENSE "$out/lenis.LICENSE.txt"
for f in gsap ScrollTrigger SplitText; do sed '/^\/\/# sourceMappingURL/d' "node_modules/gsap/dist/$f.min.js" > "$out/$f.min.js"; done
sed '/^\/\/# sourceMappingURL/d' node_modules/lenis/dist/lenis.min.js > "$out/lenis.min.js"
for f in baloo-2 anek-latin; do
  cp "node_modules/@fontsource-variable/$f/files/$f-latin-wght-normal.woff2" "$out/fonts/"
  cp "node_modules/@fontsource-variable/$f/LICENSE" "$out/fonts/$f.LICENSE.txt"
done
ls -l "$out" "$out/fonts"
