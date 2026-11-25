// Tiny LLM Smart House: iki katlı three.js evi + SSE istemcisi (derleme adımı yok, tamamen çevrimdışı).
//
// Sahne düzeni (birim ~ metre, ön cephe +z, kamera önden-sağdan bakar):
//   zemin kat : living room, kitchen, hallway (merdiven), downstairs bathroom (WC), garage
//   üst kat   : kids room, office, bathroom, bedroom (+ merdiven sahanlığı = hallway)
// Ön duvarlar alçak, çatı yok (bebek evi kesiti). Üst kat bir THREE.Group; "explode" için
// y'de kaldırılır. Statik geometri malzeme başına tek mesh'e birleştirilir (az draw call):
// renkler vertex color olarak gömülür, zeminler canvas'ta üretilen dokularla çizilir.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/CSS2DRenderer.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

const $ = (id) => document.getElementById(id);
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = String(text);
  return e;
}
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

// ------------------------------------------------------------ ayarlar (URL > localStorage > varsayılan)
const params = new URLSearchParams(location.search);
function pref(key, def, allowed) {
  let v = params.get(key);
  if (v === null) { try { v = localStorage.getItem('house.' + key); } catch (e) { v = null; } }
  return allowed.includes(v) ? v : def;
}
function savePref(key, v) { try { localStorage.setItem('house.' + key, v); } catch (e) { /* isteğe bağlı */ } }
const opts = {
  floor: pref('floor', 'all', ['all', 'ground', 'upper']),
  sky: pref('sky', 'auto', ['auto', 'day', 'night']),
  quality: pref('q', 'high', ['high', 'low']),
  autocam: pref('autocam', '1', ['1', '0']) === '1',
};

// ------------------------------------------------------------ ev planı
const FLOOR_H = 3.0;              // üst katın zemin kotu (patlatmasız)
const H_GROUND = 2.8, H_UPPER = 2.7, T_EXT = 0.2, T_INT = 0.12, H_INT = 1.3;
const LIFT = { all: 2.6, upper: 0, ground: 13, focus: 9 };
const ROOMDEF = {
  'living room':         { floor: 'ground', r: [-8, 0, -0.5, 5],  tex: 'wood',      wall: 0xf3e6d3 },
  'kitchen':             { floor: 'ground', r: [-8, 0, -5, -0.5], tex: 'tile',      wall: 0xe3efe4 },
  'hallway':             { floor: 'ground', r: [0, 3.5, -5, 5],   tex: 'woodDark',  wall: 0xefe8dc, lamp: [1.2, -1.8], labelAt: [1.1, 1.2, 3.4] },
  'downstairs bathroom': { floor: 'ground', r: [3.5, 8, -5, -1.5], tex: 'tileBlue', wall: 0xd8eaf2, label: 'Downstairs WC' },
  'garage':              { floor: 'ground', r: [3.5, 8, -1.5, 5], tex: 'concrete',  wall: 0xdcdcd6 },
  'kids room':           { floor: 'upper',  r: [-8, 0, -0.5, 5],  tex: 'woodLight', wall: 0xf7e8c6 },
  'office':              { floor: 'upper',  r: [-8, 0, -5, -0.5], tex: 'wood',      wall: 0xdde5ee },
  'bathroom':            { floor: 'upper',  r: [3.5, 8, -5, -1.5], tex: 'tileBlue', wall: 0xd8eaf2 },
  'bedroom':             { floor: 'upper',  r: [3.5, 8, -1.5, 5], tex: 'carpet',    wall: 0xebe2f2 },
};
const ROOM_NAMES = Object.keys(ROOMDEF);
const displayName = (n) => (ROOMDEF[n] && ROOMDEF[n].label) || n;
// Pencereler: kat, oda, cephe, cephe boyunca [a,b], yükseklik [y0,y1]
const WINDOWS = [
  ['ground', 'kitchen', 'back', -6.7, -5.1, 1.25, 2.25], ['ground', 'kitchen', 'left', -3.8, -2.0, 0.9, 2.2],
  ['ground', 'living room', 'left', 1.0, 3.6, 0.6, 2.3],
  ['ground', 'hallway', 'back', 0.5, 1.7, 0.9, 2.3],
  ['ground', 'downstairs bathroom', 'right', -4.1, -3.0, 1.5, 2.3],
  ['ground', 'garage', 'right', 0.6, 2.6, 1.5, 2.3],
  ['upper', 'office', 'back', -6.6, -4.6, 0.9, 2.2], ['upper', 'office', 'left', -3.6, -1.6, 0.9, 2.2],
  ['upper', 'kids room', 'left', 1.2, 3.6, 0.9, 2.2],
  ['upper', 'hallway', 'back', 0.6, 2.4, 0.9, 2.2],
  ['upper', 'bathroom', 'back', 4.4, 5.4, 1.5, 2.3], ['upper', 'bathroom', 'right', -3.9, -2.6, 1.5, 2.3],
  ['upper', 'bedroom', 'right', 0.4, 2.6, 0.9, 2.2],
];

// ------------------------------------------------------------ renderer, sahne, kamera
const host = $('scene');
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
host.appendChild(renderer.domElement);
const labelRenderer = new CSS2DRenderer();
Object.assign(labelRenderer.domElement.style, { position: 'absolute', top: '0', left: '0', pointerEvents: 'none' });
host.appendChild(labelRenderer.domElement);

const scene = new THREE.Scene();
scene.fog = new THREE.Fog(0xdcecff, 55, 120);
const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 300);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.maxPolarAngle = 1.42;
controls.minDistance = 6;
controls.maxDistance = 60;

const G = { ground: new THREE.Group(), upper: new THREE.Group(), garden: new THREE.Group() };
G.upper.position.y = FLOOR_H + LIFT[opts.floor];
scene.add(G.ground, G.upper, G.garden);

// ---- ışıklar
const hemi = new THREE.HemisphereLight(0xcfe3ff, 0x7a6a55, 1.1);
scene.add(hemi);
const sun = new THREE.DirectionalLight(0xfff1dc, 2.4);
sun.position.set(14, 26, 14);
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -17, right: 17, top: 17, bottom: -17, near: 5, far: 70 });
sun.shadow.bias = -0.0004;
sun.shadow.normalBias = 0.03;
scene.add(sun, sun.target);

// ---- gökyüzü kubbesi (dikey renk geçişi)
const skyU = { top: { value: new THREE.Color(0x4f93dc) }, bottom: { value: new THREE.Color(0xdcecff) } };
const sky = new THREE.Mesh(new THREE.SphereGeometry(150, 24, 12), new THREE.ShaderMaterial({
  uniforms: skyU, side: THREE.BackSide, depthWrite: false, fog: false,
  vertexShader: 'varying vec3 vP; void main(){ vP = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }',
  fragmentShader: `uniform vec3 top; uniform vec3 bottom; varying vec3 vP;
    void main(){ float h = clamp(vP.y * 1.6 + 0.08, 0.0, 1.0); gl_FragColor = vec4(mix(bottom, top, pow(h, 0.8)), 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
    }`,
}));
scene.add(sky);

// ------------------------------------------------------------ prosedürel dokular (canvas)
function canvasTex(size, draw, repeat = true) {
  const c = document.createElement('canvas');
  c.width = c.height = size;
  const g = c.getContext('2d');
  draw(g, size);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  if (repeat) t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.anisotropy = 4;
  return t;
}
let seed = 7;
const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
function noise(g, s, n, colors, rmax = 2) {
  for (let i = 0; i < n; i++) {
    g.fillStyle = colors[Math.floor(rnd() * colors.length)];
    g.fillRect(rnd() * s, rnd() * s, 1 + rnd() * rmax, 1 + rnd() * rmax);
  }
}
function planks(base, vary, line) {
  return (g, s) => {
    const rows = 8, h = s / rows;
    for (let r = 0; r < rows; r++) {
      let x = -rnd() * s * 0.5;
      while (x < s) {
        const len = s * (0.35 + rnd() * 0.45);
        const c = new THREE.Color(base).offsetHSL((rnd() - 0.5) * 0.02, 0, (rnd() - 0.5) * vary);
        g.fillStyle = '#' + c.getHexString();
        g.fillRect(x, r * h, len, h);
        g.strokeStyle = line; g.globalAlpha = 0.18;
        for (let k = 0; k < 4; k++) {
          g.beginPath(); const yy = r * h + rnd() * h; g.moveTo(x, yy);
          g.bezierCurveTo(x + len * 0.3, yy + (rnd() - 0.5) * 6, x + len * 0.6, yy + (rnd() - 0.5) * 6, x + len, yy); g.stroke();
        }
        g.globalAlpha = 1; g.fillStyle = line; g.fillRect(x, r * h, 2, h);
        x += len;
      }
      g.fillStyle = line; g.fillRect(0, r * h, s, 2);
    }
  };
}
function tiles(n, a, b, grout) {
  return (g, s) => {
    const w = s / n;
    g.fillStyle = grout; g.fillRect(0, 0, s, s);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const c = new THREE.Color((i + j) % 2 ? a : b).offsetHSL(0, 0, (rnd() - 0.5) * 0.03);
      g.fillStyle = '#' + c.getHexString();
      g.fillRect(i * w + 2, j * w + 2, w - 4, w - 4);
    }
  };
}
const TEX = {
  wood: canvasTex(512, planks(0xa8774a, 0.08, '#4a2e17')),
  woodDark: canvasTex(512, planks(0x7d5636, 0.07, '#2e1b0d')),
  woodLight: canvasTex(512, planks(0xd2ae7c, 0.07, '#7a5a35')),
  tile: canvasTex(256, tiles(4, 0xf2efe8, 0x3e4a57, '#9aa0a6')),
  tileBlue: canvasTex(256, tiles(6, 0xd9ecf4, 0xbfdcea, '#f6fbff')),
  carpet: canvasTex(256, (g, s) => { g.fillStyle = '#8a7fa6'; g.fillRect(0, 0, s, s); noise(g, s, 9000, ['#7f739c', '#958ab0', '#857aa1', '#9c92b6']); }),
  concrete: canvasTex(256, (g, s) => { g.fillStyle = '#9a9a96'; g.fillRect(0, 0, s, s); noise(g, s, 7000, ['#8f8f8a', '#a6a6a1', '#93938f', '#b0b0aa'], 3); }),
  grass: canvasTex(256, (g, s) => { g.fillStyle = '#5f9a45'; g.fillRect(0, 0, s, s); noise(g, s, 14000, ['#55903e', '#6aa64e', '#4f8838', '#76b058', '#5c9741'], 2.5); }),
  stone: canvasTex(256, (g, s) => {
    g.fillStyle = '#8c8577'; g.fillRect(0, 0, s, s);
    for (let i = 0; i < 26; i++) {
      const c = new THREE.Color(0xcfc6b4).offsetHSL(0, 0, (rnd() - 0.5) * 0.12);
      g.fillStyle = '#' + c.getHexString(); g.beginPath();
      g.ellipse(rnd() * s, rnd() * s, 18 + rnd() * 22, 14 + rnd() * 16, rnd() * 3, 0, Math.PI * 2); g.fill();
    }
  }),
  asphalt: canvasTex(256, (g, s) => { g.fillStyle = '#3b3e44'; g.fillRect(0, 0, s, s); noise(g, s, 8000, ['#34373c', '#44474d', '#2f3236']); }),
};
const glowTex = canvasTex(128, (g, s) => {
  const gr = g.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
  gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(0.55, 'rgba(255,255,255,.55)'); gr.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = gr; g.fillRect(0, 0, s, s);
}, false);

// ------------------------------------------------------------ malzemeler ve geometri birleştirme
const MATS = {
  vc: new THREE.MeshLambertMaterial({ vertexColors: true }),
  gloss: new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.3, metalness: 0.15 }),
};
for (const [k, t] of Object.entries(TEX)) MATS[k] = new THREE.MeshLambertMaterial({ map: t });
const NO_SHADOW_CAST = new Set(['grass', 'asphalt', 'stone', 'concrete', 'tile', 'tileBlue', 'wood', 'woodDark', 'woodLight', 'carpet']);
const buckets = new Map();
function put(grp, key, geom) {
  const id = grp.uuid + '|' + key;
  if (!buckets.has(id)) buckets.set(id, { grp, key, geoms: [] });
  buckets.get(id).geoms.push(geom);
}
function paint(g, color) {
  const c = new THREE.Color(color), n = g.attributes.position.count, a = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) { a[i * 3] = c.r; a[i * 3 + 1] = c.g; a[i * 3 + 2] = c.b; }
  g.setAttribute('color', new THREE.BufferAttribute(a, 3));
  return g;
}
function place(g, x, y, z, o) {
  if (o.rx) g.rotateX(o.rx);
  if (o.rz) g.rotateZ(o.rz);
  if (o.ry) g.rotateY(o.ry);
  g.translate(x, y, z);
  return g;
}
// box: (x, z) taban merkezi, y taban kotu
function box(grp, w, h, d, color, x, y, z, o = {}) {
  put(grp, o.mat || 'vc', paint(place(new THREE.BoxGeometry(w, h, d), x, y + h / 2, z, o), color));
}
function cyl(grp, rt, rb, h, color, x, y, z, o = {}) {
  put(grp, o.mat || 'vc', paint(place(new THREE.CylinderGeometry(rt, rb, h, o.seg || 14), x, y + h / 2, z, o), color));
}
function ball(grp, r, color, x, y, z, o = {}) {
  const g = new THREE.IcosahedronGeometry(r, o.detail ?? 1);
  if (o.sy) g.scale(1, o.sy, 1);
  put(grp, o.mat || 'vc', paint(place(g, x, y, z, o), color));
}
function floorPlane(grp, x0, x1, z0, z1, key, tile = 1.6, y = 0.012) {
  const w = x1 - x0, d = z1 - z0, g = new THREE.PlaneGeometry(w, d);
  g.rotateX(-Math.PI / 2);
  const uv = g.attributes.uv;
  for (let i = 0; i < uv.count; i++) uv.setXY(i, (x0 + uv.getX(i) * w) / tile, (z0 + uv.getY(i) * d) / tile);
  g.translate((x0 + x1) / 2, y, (z0 + z1) / 2);
  put(grp, key, paint(g, 0xffffff));
}
function mergeAll() {
  for (const { grp, key, geoms } of buckets.values()) {
    const list = geoms.map((g) => (g.index ? g.toNonIndexed() : g));
    let n = 0;
    for (const g of list) n += g.attributes.position.count;
    const pos = new Float32Array(n * 3), nor = new Float32Array(n * 3), uv = new Float32Array(n * 2), col = new Float32Array(n * 3);
    let o = 0;
    for (const g of list) {
      const c = g.attributes.position.count;
      pos.set(g.attributes.position.array, o * 3);
      nor.set(g.attributes.normal.array, o * 3);
      if (g.attributes.uv) uv.set(g.attributes.uv.array, o * 2);
      col.set(g.attributes.color.array, o * 3);
      o += c;
      g.dispose();
    }
    const m = new THREE.BufferGeometry();
    m.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    m.setAttribute('normal', new THREE.BufferAttribute(nor, 3));
    m.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    m.setAttribute('color', new THREE.BufferAttribute(col, 3));
    m.computeBoundingSphere();
    const mesh = new THREE.Mesh(m, MATS[key]);
    const glass = key.startsWith('glass');
    mesh.castShadow = !NO_SHADOW_CAST.has(key) && !glass;
    mesh.receiveShadow = !glass;
    if (glass) mesh.renderOrder = 3;
    mesh.matrixAutoUpdate = false;
    mesh.updateMatrix();
    grp.add(mesh);
  }
  buckets.clear();
}

// ------------------------------------------------------------ duvarlar ve pencereler
const C = { facade: 0xf0ebe2, trim: 0x5b5048, partition: 0xf4efe7, frame: 0xfbfbf8, plinth: 0x8d8a84, slab: 0x6d625a };
// axis 'x': z=c üzerinde x boyunca; 'z': x=c üzerinde z boyunca. openings: {a,b,y0,y1}
function wallRun(grp, axis, c, a0, a1, h, t, color, openings = []) {
  const ops = openings.filter((o) => o.b > a0 && o.a < a1).sort((p, q) => p.a - q.a);
  const seg = (s, e, yb, yt) => {
    yt = Math.min(yt, h);
    if (e - s < 1e-3 || yt - yb < 1e-3) return;
    const len = e - s, mid = (s + e) / 2;
    if (axis === 'x') box(grp, len, yt - yb, t, color, mid, yb, c);
    else box(grp, t, yt - yb, len, color, c, yb, mid);
  };
  let cur = a0;
  for (const o of ops) {
    const a = Math.max(a0, o.a), b = Math.min(a1, o.b);
    seg(cur, a, 0, h);
    seg(a, b, 0, o.y0);
    seg(a, b, o.y1, h);
    cur = b;
  }
  seg(cur, a1, 0, h);
}
const SIDES = { back: ['x', -5], left: ['z', -8], right: ['z', 8] };
function windowGlass(grp, room, side, a, b, y0, y1) {
  const [axis, c] = SIDES[side];
  const w = b - a, h = y1 - y0, m = (a + b) / 2;
  const at = (len, hh, th, along, y, color = C.frame, mat = 'vc') => (axis === 'x'
    ? box(grp, len, hh, th, color, along, y, c, { mat })
    : box(grp, th, hh, len, color, c, y, along, { mat }));
  at(w, h, 0.03, m, y0, 0xffffff, 'glass:' + room);     // cam (odaya özel malzeme)
  at(w + 0.1, 0.07, T_EXT + 0.06, m, y0 - 0.07);         // denizlik
  at(w + 0.1, 0.07, T_EXT + 0.02, m, y1);                // lento
  at(0.07, h, T_EXT + 0.02, a - 0.035, y0);              // kasa
  at(0.07, h, T_EXT + 0.02, b + 0.035, y0);
  at(0.05, h, 0.06, m, y0);                              // orta kayıt
}
function buildShell(grp, floor, H) {
  const ops = { back: [], left: [], right: [] };
  for (const [f, room, side, a, b, y0, y1] of WINDOWS) {
    if (f !== floor) continue;
    ops[side].push({ a, b, y0, y1 });
    windowGlass(grp, room, side, a, b, y0, y1);
  }
  wallRun(grp, 'x', -5, -8.1, 8.1, H, T_EXT, C.facade, ops.back);
  wallRun(grp, 'z', -8, -5, 5.1, H, T_EXT, C.facade, ops.left);
  wallRun(grp, 'z', 8, -5, 5.1, H, T_EXT, C.facade, ops.right);
  // iç boya katmanı: her odanın dış duvarlarının iç yüzü kendi renginde
  for (const d of Object.values(ROOMDEF)) {
    const isHall = d === ROOMDEF.hallway;
    if (d.floor !== floor && !(isHall && floor === 'upper')) continue;
    const [x0, x1, z0, z1] = d.r, eps = T_EXT / 2 + 0.012;
    if (z0 === -5) wallRun(grp, 'x', -5 + eps, x0, x1, H - 0.01, 0.02, d.wall, ops.back);
    if (x0 === -8) wallRun(grp, 'z', -8 + eps, z0, z1, H - 0.01, 0.02, d.wall, ops.left);
    if (x1 === 8) wallRun(grp, 'z', 8 - eps, z0, z1, H - 0.01, 0.02, d.wall, ops.right);
  }
}
function partition(grp, axis, c, a0, a1, doors, h = H_INT) {
  wallRun(grp, axis, c, a0, a1, h, T_INT, C.partition, doors.map(([a, b]) => ({ a, b, y0: 0, y1: 99 })));
  for (const [a, b] of doors) for (const p of [a, b]) {           // kapı kenarlarında koyu pervaz
    if (axis === 'x') box(grp, 0.05, h, T_INT + 0.03, C.trim, p, 0, c);
    else box(grp, T_INT + 0.03, h, 0.05, C.trim, c, 0, p);
  }
}

// ------------------------------------------------------------ odalar: zemin, lamba, ışık, etiket
const room3d = {};
for (const [name, d] of Object.entries(ROOMDEF)) {
  const grp = G[d.floor];
  const [x0, x1, z0, z1] = d.r, cx = (x0 + x1) / 2, cz = (z0 + z1) / 2;
  const [lx, lz] = d.lamp || [cx, cz];
  const ceil = d.floor === 'ground' ? H_GROUND : H_UPPER;
  floorPlane(grp, x0, x1, z0, z1, d.tex, d.tex.startsWith('tile') ? 1.2 : 2.4);
  // sarkıt lamba (kablo + abajur birleşik geometride; ampul odaya özel malzeme)
  const lamps = [[grp, lx, lz, ceil]];
  if (name === 'hallway') lamps.push([G.upper, 1.2, -2.6, H_UPPER]);   // sahanlık lambası
  const bulbMat = new THREE.MeshStandardMaterial({ color: 0x333333, emissive: 0xffd9a0, emissiveIntensity: 0 });
  for (const [g, x, z, top] of lamps) {
    box(g, 0.025, 0.4, 0.025, 0x2a2a2a, x, top - 0.4, z);
    cyl(g, 0.12, 0.36, 0.24, 0x2f3a46, x, top - 0.62, z, { seg: 16 });
    const bulb = new THREE.Mesh(new THREE.SphereGeometry(0.12, 16, 10), bulbMat);
    bulb.position.set(x, top - 0.66, z);
    g.add(bulb);
  }
  const light = new THREE.PointLight(0xffd9a0, 0, 9, 1.3);
  light.position.set(lx, ceil - 0.85, lz);
  grp.add(light);
  // zemindeki yumuşak ışık lekesi (+ vurgulama yanıp sönmesi)
  const glowMat = new THREE.MeshBasicMaterial({ map: glowTex, color: 0xffd9a0, transparent: true, opacity: 0,
    blending: THREE.AdditiveBlending, depthWrite: false });
  const glow = new THREE.Mesh(new THREE.PlaneGeometry(x1 - x0 - 0.2, z1 - z0 - 0.2), glowMat);
  glow.rotation.x = -Math.PI / 2;
  glow.position.set(cx, 0.03, cz);
  glow.renderOrder = 2;
  grp.add(glow);
  // pencere camı: oda ışığı yanınca (özellikle gece) dışarıdan parlar
  const glassMat = MATS['glass:' + name] = new THREE.MeshStandardMaterial({ color: 0x9cc4e4, transparent: true,
    opacity: 0.42, roughness: 0.08, metalness: 0.3, emissive: 0x000000, depthWrite: false });
  // termostat paneli (odanın arka duvarında): turuncu ısıtma, mavi soğutma, yeşil sabit
  const tMat = new THREE.MeshStandardMaterial({ color: 0x1a1d22, emissive: 0xff9a3c, emissiveIntensity: 0.6, roughness: 0.4 });
  const tp = new THREE.Mesh(new THREE.BoxGeometry(0.26, 0.34, 0.05), tMat);
  tp.position.set(name === 'hallway' ? 2.75 : x1 - 0.55, name === 'hallway' ? 1.45 : 1.0,
    z0 + (z0 === -5 ? T_EXT / 2 + 0.05 : T_INT / 2 + 0.03));
  grp.add(tp);
  // etiket
  const lab = el('div', 'room-label ' + d.floor);
  const rn = el('div', 'rn', displayName(name)), rt = el('div', 'rt', '');
  lab.append(rn, rt);
  const labObj = new CSS2DObject(lab);
  // zemin kat etiketleri odanın ön kenarına ve alçağa: kaldırılmış üst katın altındaki boşlukta görünsünler
  const lp = d.labelAt || (d.floor === 'ground' ? [cx, 0.9, z1 - 0.7] : [cx, 2.55, cz]);
  labObj.position.set(...lp);
  grp.add(labObj);
  room3d[name] = { def: d, bulbMat, light, glowMat, glassMat, tMat, lab, labObj, rt, mode: 'hold', flash: 0,
    cur: { b: 0, color: new THREE.Color(0xffd9a0) }, tgt: { b: 0, color: new THREE.Color(0xffd9a0) } };
}
MATS['glass:stair'] = new THREE.MeshStandardMaterial({ color: 0xbcd6ea, transparent: true, opacity: 0.3, roughness: 0.1, depthWrite: false });

// ------------------------------------------------------------ kabuk: zemin kat
const GR = G.ground, UP = G.upper, GD = G.garden;
box(GR, 16.7, 0.35, 10.7, C.plinth, 0, -0.35, 0.05);
box(GR, 2.0, 0.17, 0.9, C.plinth, 1.2, -0.35, 5.8);                       // giriş basamağı
buildShell(GR, 'ground', H_GROUND);
// ön cephe: alçak parapet, giriş kapısı ve garaj açıklığı
wallRun(GR, 'x', 5, -8.1, 8.1, 0.55, T_EXT, C.facade, [{ a: 0.55, b: 1.85, y0: 0, y1: 99 }, { a: 3.6, b: 8.1, y0: 0, y1: 99 }]);
for (const x of [0.5, 1.9]) box(GR, 0.12, 2.25, 0.26, C.trim, x, 0, 5);
box(GR, 1.52, 0.12, 0.26, C.trim, 1.2, 2.25, 5);
box(GR, 0.07, 2.1, 0.95, 0x8a4f2c, 0.62, 0, 4.45);                          // açık kapı kanadı
box(GR, 0.25, 2.8, 0.3, C.facade, 7.98, 0, 5);                              // garaj köşe pilastrı
box(GR, 4.3, 0.25, 0.3, C.trim, 5.75, 2.55, 5);                             // garaj lentosu
box(GR, 3.9, 0.05, 2.0, 0xc9ccd1, 5.8, 2.45, 3.9);                          // tavana kalkmış garaj kapısı
for (const z of [3.1, 3.6, 4.1, 4.6]) box(GR, 3.9, 0.02, 0.03, 0x9097a0, 5.8, 2.42, z);
// iç bölmeler (alçak: içerisi görünsün)
partition(GR, 'z', 0, -5, 5, [[-3.1, -2.1], [2.0, 3.1]]);
partition(GR, 'x', -0.5, -8, -4.6, [], 1.0);                                // mutfak/salon yarım duvar
partition(GR, 'z', 3.5, -5, 5, [[-3.6, -2.8], [-1.35, -0.45]]);
partition(GR, 'x', -1.5, 3.5, 8, []);
// merdiven (hol, arkaya doğru yükselir) + korkuluk
const STEPS = 14, RISE = FLOOR_H / STEPS, RUN = 0.3;
for (let i = 0; i < STEPS; i++) {
  const z = 4.2 - (i + 0.5) * RUN;
  box(GR, 1.2, (i + 1) * RISE - 0.04, RUN, 0xe9e4da, 2.8, 0, z);
  box(GR, 1.24, 0.04, RUN + 0.02, 0x9a6a3e, 2.8, (i + 1) * RISE - 0.04, z);
}
for (let i = 0; i <= STEPS; i += 2) box(GR, 0.04, 0.9, 0.04, 0x2f2f33, 2.22, i * RISE, 4.2 - (i + 0.5) * RUN);
{
  const g = new THREE.BoxGeometry(0.07, 0.07, Math.hypot(STEPS * RUN, FLOOR_H) + 0.2);
  g.rotateX(Math.atan2(FLOOR_H, STEPS * RUN));
  g.translate(2.22, 0.9 + FLOOR_H / 2, 4.2 - STEPS * RUN / 2);
  put(GR, 'gloss', paint(g, 0x6b4428));
}

// ------------------------------------------------------------ kabuk: üst kat
// döşeme (alt katın tavanı), merdiven boşluğu x 2.15..3.45, z 0..4.25
box(UP, 10.35, 0.2, 10.4, C.slab, -8.2 + 10.35 / 2, -0.2, 0);
box(UP, 4.75, 0.2, 10.4, C.slab, 3.45 + 4.75 / 2, -0.2, 0);
box(UP, 1.3, 0.2, 5.2, C.slab, 2.8, -0.2, -2.6);
box(UP, 1.3, 0.2, 0.95, C.slab, 2.8, -0.2, 4.725);
buildShell(UP, 'upper', H_UPPER);
wallRun(UP, 'x', 5, -8.1, 8.1, 0.6, T_EXT, C.facade);                       // ön korkuluk duvarı
box(UP, 16.5, 0.14, 0.34, C.trim, 0, H_UPPER, -5);                          // saçak bandı
box(UP, 0.34, 0.14, 10.25, C.trim, -8, H_UPPER, 0.025);
box(UP, 0.34, 0.14, 10.25, C.trim, 8, H_UPPER, 0.025);
partition(UP, 'z', 0, -5, 5, [[-2.6, -1.6], [1.0, 2.0]]);
partition(UP, 'x', -0.5, -8, 0, [[-2.2, -1.2]]);
partition(UP, 'z', 3.5, -5, 5, [[-3.6, -2.8], [-1.3, -0.4]]);
partition(UP, 'x', -1.5, 3.5, 8, []);
// merdiven boşluğu korkuluğu (cam panel + küpeşte)
box(UP, 0.05, 0.95, 4.25, 0xffffff, 2.12, 0, 2.125, { mat: 'glass:stair' });
box(UP, 1.33, 0.95, 0.05, 0xffffff, 2.8, 0, 4.25, { mat: 'glass:stair' });
box(UP, 0.08, 0.06, 4.3, 0x6b4428, 2.12, 0.95, 2.125);
box(UP, 1.4, 0.06, 0.08, 0x6b4428, 2.8, 0.95, 4.25);
// sahanlık zemini (hol odası zemin katta; burada yalnızca döşeme kaplaması)
floorPlane(UP, 0, 3.5, -5, 0, 'woodDark', 2.4);
floorPlane(UP, 0, 2.15, 0, 5, 'woodDark', 2.4);
floorPlane(UP, 2.15, 3.5, 4.25, 5, 'woodDark', 2.4);

// ------------------------------------------------------------ mobilya
function rug(grp, w, d, color, x, z, border) {
  box(grp, w, 0.02, d, border || color, x, 0.012, z);
  if (border) box(grp, w - 0.2, 0.025, d - 0.2, color, x, 0.012, z);
}
function plant(grp, x, z, s = 1) {
  cyl(grp, 0.2 * s, 0.15 * s, 0.4 * s, 0xb5673e, x, 0, z, { seg: 10 });
  ball(grp, 0.38 * s, 0x3f8f4a, x, 0.75 * s, z, { detail: 0 });
  ball(grp, 0.26 * s, 0x58a85e, x + 0.12 * s, 1.0 * s, z - 0.05, { detail: 0 });
}
function chair(grp, x, z, ry, color = 0x8a5a36) {
  const s = Math.sin(ry), c = Math.cos(ry);
  const at = (dx, dz) => [x + dx * c + dz * s, z - dx * s + dz * c];
  box(grp, 0.45, 0.06, 0.45, color, x, 0.45, z, { ry });
  for (const [dx, dz] of [[-0.18, -0.18], [0.18, -0.18], [-0.18, 0.18], [0.18, 0.18]]) {
    const [px, pz] = at(dx, dz); box(grp, 0.05, 0.45, 0.05, 0x4a3020, px, 0, pz);
  }
  const [bx, bz] = at(0, -0.2);
  box(grp, 0.45, 0.5, 0.05, color, bx, 0.5, bz, { ry });
}
function bookshelf(grp, x, z, w, h, ry = 0) {
  box(grp, w, h, 0.35, 0x7b5a3f, x, 0, z, { ry });
  const cols = [0xc0392b, 0x2e86c1, 0xf1c40f, 0x27ae60, 0x8e44ad, 0xe67e22, 0xecf0f1];
  const s = Math.sin(ry), c = Math.cos(ry);
  for (let shelf = 0; shelf < Math.floor(h / 0.45); shelf++) {
    let off = -w / 2 + 0.08;
    while (off < w / 2 - 0.15) {
      const bw = 0.06 + rnd() * 0.07, bh = 0.25 + rnd() * 0.12;
      box(grp, bw, bh, 0.26, cols[Math.floor(rnd() * cols.length)], x + off * c + 0.06 * s, 0.06 + shelf * 0.45, z - off * s + 0.06 * c, { ry });
      off += bw + 0.015;
    }
  }
}
function toilet(grp, x, z, ry) {
  box(grp, 0.4, 0.42, 0.55, 0xffffff, x, 0, z, { ry, mat: 'gloss' });
  const s = Math.sin(ry), c = Math.cos(ry);
  box(grp, 0.42, 0.45, 0.18, 0xf4f6f8, x - 0.32 * s, 0.4, z - 0.32 * c, { ry, mat: 'gloss' });
}
function sinkUnit(grp, x, z, w) {
  box(grp, w, 0.8, 0.5, 0x6f8fa6, x, 0, z);
  box(grp, w + 0.04, 0.05, 0.54, 0xf5f5f2, x, 0.8, z, { mat: 'gloss' });
  cyl(grp, 0.17, 0.14, 0.04, 0xdde6ee, x, 0.84, z, { mat: 'gloss' });
  box(grp, w * 0.8, 0.7, 0.03, 0xcfe6f5, x, 1.25, z - 0.27, { mat: 'gloss' });    // ayna
}

// ---- oturma odası (TV arkada, kanepe önde: kamera TV'yi görür)
{
  const g = GR;
  rug(g, 3.6, 2.4, 0xc9a77a, -4.2, 2.3, 0x8c5f3c);
  box(g, 2.6, 0.5, 0.5, 0x3b3631, -4.2, 0, -0.05);                          // TV sehpası
  box(g, 2.0, 1.1, 0.07, 0x101215, -4.2, 0.75, 0.0);                         // TV kasası
  box(g, 3.0, 0.42, 0.95, 0x4f7896, -4.4, 0, 3.95);                         // kanepe (L)
  box(g, 3.0, 0.5, 0.25, 0x44698a, -4.4, 0.42, 4.33);
  box(g, 0.25, 0.3, 0.95, 0x44698a, -5.78, 0.42, 3.95);
  box(g, 0.95, 0.42, 1.4, 0x4f7896, -2.65, 0, 3.2);
  for (const x of [-5.2, -4.35, -3.5]) box(g, 0.78, 0.12, 0.7, 0x5d89a8, x, 0.42, 3.85);
  box(g, 0.45, 0.3, 0.12, 0xf0c05a, -5.3, 0.55, 4.15, { ry: 0.2 });
  box(g, 0.45, 0.3, 0.12, 0xe07a5f, -3.3, 0.55, 4.15, { ry: -0.2 });
  box(g, 1.3, 0.38, 0.75, 0x9a6b44, -4.2, 0, 2.2);                           // sehpa
  box(g, 0.3, 0.06, 0.2, 0xe8e2d8, -4.0, 0.38, 2.1);
  plant(g, -7.5, 4.5, 1.2);
  bookshelf(g, -7.7, 1.3, 1.6, 1.8, Math.PI / 2);
  cyl(g, 0.02, 0.02, 1.5, 0x2b2b2b, -1.3, 0, 4.4, { seg: 6 });               // ayaklı lamba
  cyl(g, 0.15, 0.25, 0.3, 0xf3e2c0, -1.3, 1.45, 4.4);
}
// TV ekranı ve hoparlör (dinamik)
const tvMat = new THREE.MeshStandardMaterial({ color: 0x05070a, emissive: 0x3d6bff, emissiveIntensity: 0, roughness: 0.25 });
const tv = new THREE.Mesh(new THREE.PlaneGeometry(1.88, 0.98), tvMat);
tv.position.set(-4.2, 1.3, 0.04);
GR.add(tv);
const speakerX = -1.4, speakerZ = 0.0;
box(GR, 0.5, 1.15, 0.45, 0x26262c, speakerX, 0, speakerZ);
const coneMat = new THREE.MeshStandardMaterial({ color: 0x111111, emissive: 0x5ec8ff, emissiveIntensity: 0 });
const cones = [];
for (const [y, r] of [[0.85, 0.16], [0.45, 0.11]]) {
  const cone = new THREE.Mesh(new THREE.CylinderGeometry(r, r, 0.04, 20), coneMat);
  cone.rotation.x = Math.PI / 2;
  cone.position.set(speakerX, y, speakerZ + 0.23);
  GR.add(cone);
  cones.push(cone);
}
const eqMat = new THREE.MeshStandardMaterial({ color: 0x5ec8ff, emissive: 0x5ec8ff, emissiveIntensity: 1.2 });
const eqBars = [];
for (let i = 0; i < 5; i++) {
  const b = new THREE.Mesh(new THREE.BoxGeometry(0.07, 1, 0.07), eqMat);
  b.position.set(speakerX - 0.18 + i * 0.09, 1.2, speakerZ);
  b.scale.y = 0.04;
  GR.add(b);
  eqBars.push(b);
}
const notes = [];
for (const [i, ch] of ['♪', '♫', '♪'].entries()) {
  // CSS2DRenderer kapsayıcının transform'unu yönetir; animasyon içteki span'de
  const wrap = el('div');
  const n = el('span', `note n${i + 1}`, ch);
  wrap.append(n);
  const o = new CSS2DObject(wrap);
  o.position.set(speakerX, 1.6, speakerZ);
  GR.add(o);
  notes.push(n);
}

// ---- mutfak
const ZB = -5 + T_EXT / 2;     // arka duvarın iç yüzü
{
  const g = GR;
  box(g, 0.9, 2.05, 0.7, 0xdfe3e8, -7.45, 0, ZB + 0.38, { mat: 'gloss' });       // buzdolabı
  box(g, 0.03, 0.8, 0.03, 0x9aa3ad, -7.1, 1.0, ZB + 0.75);
  box(g, 4.3, 0.86, 0.62, 0xf3efe6, -4.75, 0, ZB + 0.33);                        // alt dolaplar
  box(g, 4.36, 0.05, 0.68, 0x30353c, -4.75, 0.86, ZB + 0.35, { mat: 'gloss' });  // tezgâh
  for (let x = -6.6; x < -2.7; x += 0.62) if (Math.abs(x + 0.3 + 4.1) > 0.35) box(g, 0.56, 0.7, 0.02, 0xe8e2d5, x + 0.3, 0.08, ZB + 0.65);
  box(g, 2.2, 0.62, 0.36, 0xf3efe6, -3.6, 1.65, ZB + 0.2);                       // üst dolaplar
  box(g, 0.6, 0.06, 0.4, 0xb8c2cc, -5.9, 0.88, ZB + 0.35, { mat: 'gloss' });     // eviye
  box(g, 0.04, 0.3, 0.04, 0xb8c2cc, -5.9, 0.9, ZB + 0.12);
  box(g, 0.66, 0.6, 0.02, 0x1c1f24, -4.1, 0.12, ZB + 0.655, { mat: 'gloss' });   // fırın kapağı
  for (const [dx, dz] of [[-0.15, 0.12], [0.15, 0.12], [-0.15, 0.42], [0.15, 0.42]]) cyl(g, 0.09, 0.09, 0.012, 0x15171a, -4.1 + dx, 0.91, ZB + dz);
  box(g, 0.8, 0.5, 0.45, 0x8f969e, -4.1, 1.6, ZB + 0.25, { mat: 'gloss' });       // davlumbaz
  box(g, 1.6, 0.06, 0.95, 0xb07c4f, -4.6, 0.74, -2.4);                           // yemek masası
  for (const [dx, dz] of [[-0.7, -0.4], [0.7, -0.4], [-0.7, 0.4], [0.7, 0.4]]) box(g, 0.06, 0.74, 0.06, 0x6b4428, -4.6 + dx, 0, -2.4 + dz);
  chair(g, -5.0, -3.15, 0); chair(g, -4.2, -3.15, 0); chair(g, -5.0, -1.65, Math.PI); chair(g, -4.2, -1.65, Math.PI);
  ball(g, 0.14, 0xe67e22, -4.7, 0.86, -2.4, { detail: 0 }); ball(g, 0.12, 0xc0392b, -4.45, 0.85, -2.3, { detail: 0 });
  plant(g, -1.0, -4.4, 0.9);
}
const ovenMat = new THREE.MeshStandardMaterial({ color: 0x111111, emissive: 0xff9a3c, emissiveIntensity: 0 });
const ovenDisplay = new THREE.Mesh(new THREE.PlaneGeometry(0.4, 0.09), ovenMat);
ovenDisplay.position.set(-4.1, 0.79, ZB + 0.668);
GR.add(ovenDisplay);
const ovenGlowMat = new THREE.MeshBasicMaterial({ color: 0xff7a1a, transparent: true, opacity: 0 });
const ovenGlow = new THREE.Mesh(new THREE.PlaneGeometry(0.46, 0.3), ovenGlowMat);
ovenGlow.position.set(-4.1, 0.38, ZB + 0.669);
GR.add(ovenGlow);

// ---- hol
{
  const g = GR;
  rug(g, 0.9, 3.2, 0x9b3d3d, 1.0, 2.6, 0x6d2525);
  box(g, 1.0, 0.5, 0.35, 0xe6ddd0, 0.75, 0, -4.7);                          // ayakkabılık
  cyl(g, 0.03, 0.03, 1.8, 0x3b2a1e, 0.35, 0, -3.6, { seg: 6 });             // portmanto
  ball(g, 0.18, 0x355c7d, 0.35, 1.6, -3.5, { sy: 1.6 });
  plant(g, 0.4, 4.5, 0.8);
}
// ---- WC
toilet(GR, 7.4, ZB + 0.45, 0);
sinkUnit(GR, 5.0, ZB + 0.3, 0.8);
box(GR, 0.05, 0.6, 0.4, 0xe0e7ee, 7.92, 0.8, -2.4);
// ---- garaj: araba, raf, tezgâh
{
  const g = GR, cx = 5.85, cz = 2.0;
  box(g, 1.85, 0.55, 4.1, 0xc0392b, cx, 0.3, cz, { mat: 'gloss' });
  box(g, 1.6, 0.5, 2.1, 0xb03528, cx, 0.85, cz - 0.2, { mat: 'gloss' });
  box(g, 1.62, 0.36, 1.6, 0x1d2a38, cx, 0.92, cz - 0.2, { mat: 'gloss' });
  box(g, 1.5, 0.36, 2.12, 0x1d2a38, cx, 0.92, cz - 0.2, { mat: 'gloss' });
  for (const [dx, dz] of [[-0.85, -1.3], [0.85, -1.3], [-0.85, 1.3], [0.85, 1.3]]) {
    cyl(g, 0.33, 0.33, 0.25, 0x16171a, cx + dx, 0.33 - 0.125, cz + dz, { rz: Math.PI / 2, seg: 14 });
  }
  for (const dx of [-0.6, 0.6]) box(g, 0.3, 0.12, 0.04, 0xfff3c4, cx + dx, 0.55, cz + 2.06);
  for (const dx of [-0.6, 0.6]) box(g, 0.3, 0.1, 0.04, 0xff3b3b, cx + dx, 0.6, cz - 2.06);
  box(g, 2.6, 1.8, 0.45, 0x7c858f, 5.4, 0, -1.2);                            // raf
  for (const y of [0.45, 0.9, 1.35]) for (const x of [4.5, 5.1, 5.8]) box(g, 0.45, 0.3, 0.35, [0xd35400, 0x2980b9, 0x95a5a6][Math.floor(rnd() * 3)], x + 0.15, y, -1.2);
  box(g, 0.6, 0.9, 1.6, 0x8d6e4f, 7.6, 0, 3.8);                              // tezgâh
}
// ---- yatak odası
{
  const g = UP;
  rug(g, 2.8, 2.2, 0xb9a3c9, 5.75, 0.6);
  box(g, 1.95, 0.35, 2.25, 0x7a5a42, 5.75, 0, -0.18);                      // karyola
  box(g, 1.95, 1.0, 0.1, 0x6a4a34, 5.75, 0, -1.33);                        // başlık
  box(g, 1.85, 0.2, 2.1, 0xf4f1ea, 5.75, 0.35, -0.2);                      // şilte
  box(g, 1.9, 0.12, 1.45, 0x5d6fb8, 5.75, 0.52, 0.12);                     // yorgan
  box(g, 0.7, 0.14, 0.4, 0xffffff, 5.3, 0.55, -1.0); box(g, 0.7, 0.14, 0.4, 0xffffff, 6.2, 0.55, -1.0);
  box(g, 0.5, 0.5, 0.42, 0x7a5a42, 4.35, 0, -1.1); box(g, 0.5, 0.5, 0.42, 0x7a5a42, 7.15, 0, -1.1);
  cyl(g, 0.1, 0.13, 0.32, 0xf2e3c2, 4.35, 0.5, -1.15);
  box(g, 0.62, 2.2, 1.7, 0xd9cbb8, 7.55, 0, 3.9);                           // gardırop
  box(g, 0.02, 2.0, 0.02, 0x8f7f6b, 7.23, 0.1, 3.9);
  for (const dz of [-0.2, 0.2]) box(g, 0.03, 0.25, 0.03, 0x6a5a48, 7.22, 1.0, 3.9 + dz);
  plant(g, 4.0, 4.5, 0.9);
}
const clockMat = new THREE.MeshStandardMaterial({ color: 0x111111, emissive: 0x40e0ff, emissiveIntensity: 0.8 });
const alarmClock = new THREE.Group();
{
  const body = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.18, 0.12), new THREE.MeshStandardMaterial({ color: 0xd64541, roughness: 0.4 }));
  const face = new THREE.Mesh(new THREE.PlaneGeometry(0.24, 0.11), clockMat);
  face.position.z = 0.061;
  const bells = new THREE.Mesh(new THREE.SphereGeometry(0.06, 10, 6, 0, Math.PI * 2, 0, Math.PI / 2),
    new THREE.MeshStandardMaterial({ color: 0xc9c9c9, metalness: 0.6, roughness: 0.3 }));
  bells.position.y = 0.09;
  alarmClock.add(body, face, bells);
  alarmClock.position.set(7.15, 0.59, -1.05);
  UP.add(alarmClock);
}
// ---- çocuk odası
{
  const g = UP;
  rug(g, 2.0, 2.0, 0x7fc8a9, -4.0, 2.6, 0xf6d55c);
  box(g, 1.05, 0.3, 2.1, 0xf2f2f2, -7.3, 0, 3.6);                           // yatak
  box(g, 0.95, 0.15, 2.0, 0xffffff, -7.3, 0.3, 3.6);
  box(g, 1.0, 0.1, 1.4, 0xff8fab, -7.3, 0.45, 3.9);
  box(g, 0.6, 0.12, 0.35, 0xffffff, -7.3, 0.47, 2.85);
  box(g, 1.05, 0.7, 0.08, 0x6cc3e8, -7.3, 0, 2.52);
  box(g, 0.9, 0.5, 0.55, 0xf39c12, -1.0, 0, 4.4);                           // oyuncak kutusu
  box(g, 1.2, 0.06, 0.6, 0xffffff, -6.9, 0.6, 0.0);                         // küçük masa
  for (const dx of [-0.55, 0.55]) box(g, 0.05, 0.6, 0.55, 0x6cc3e8, -6.9 + dx, 0, 0.0);
  chair(g, -6.9, 0.55, Math.PI, 0xe74c3c);
  ball(g, 0.25, 0xe74c3c, -3.4, 0.25, 3.2);
  ball(g, 0.18, 0x3498db, -4.6, 0.18, 2.0);
  const bc = [0xe74c3c, 0xf1c40f, 0x2ecc71, 0x3498db, 0x9b59b6];
  for (let i = 0; i < 6; i++) box(g, 0.22, 0.22, 0.22, bc[i % 5], -4.4 + (i % 3) * 0.28, Math.floor(i / 3) * 0.22, 3.1, { ry: i * 0.3 });
  bookshelf(g, -2.2, 0.0, 1.4, 1.35, Math.PI);
}
// ---- ofis
{
  const g = UP;
  rug(g, 2.4, 1.8, 0x55606e, -3.9, -3.3);
  box(g, 2.0, 0.06, 0.85, 0x9b7653, -3.9, 0.74, ZB + 0.5);                  // masa
  for (const dx of [-0.95, 0.95]) box(g, 0.06, 0.74, 0.8, 0x3a3f46, -3.9 + dx, 0, ZB + 0.5);
  box(g, 0.06, 0.32, 0.06, 0x2a2d33, -3.9, 0.8, ZB + 0.25);
  box(g, 1.04, 0.62, 0.05, 0x15171a, -3.9, 1.0, ZB + 0.22);
  box(g, 0.5, 0.02, 0.17, 0xd0d4da, -3.9, 0.8, ZB + 0.65);                  // klavye
  box(g, 0.56, 0.08, 0.56, 0x2c3340, -3.9, 0.42, ZB + 1.35);               // sandalye
  box(g, 0.56, 0.65, 0.08, 0x2c3340, -3.9, 0.5, ZB + 1.62);
  cyl(g, 0.04, 0.04, 0.4, 0x777777, -3.9, 0.02, ZB + 1.35, { seg: 6 });
  bookshelf(g, -7.7, -2.5, 1.8, 2.0, Math.PI / 2);
  plant(g, -1.0, -4.4, 1.1);
  box(g, 0.8, 0.6, 0.5, 0xb0b7bf, -6.2, 0, ZB + 0.35);                      // dosya dolabı
}
const monitorMat = new THREE.MeshStandardMaterial({ color: 0x0a0a0a, emissive: 0x5e8bff, emissiveIntensity: 0.25 });
const monitor = new THREE.Mesh(new THREE.PlaneGeometry(0.96, 0.54), monitorMat);
monitor.position.set(-3.9, 1.31, ZB + 0.25);
UP.add(monitor);
// ---- banyo
{
  const g = UP;
  box(g, 2.0, 0.58, 0.85, 0xffffff, 6.85, 0, ZB + 0.45, { mat: 'gloss' });  // küvet
  box(g, 1.8, 0.02, 0.65, 0x7cc4ff, 6.85, 0.5, ZB + 0.45, { mat: 'gloss' });
  cyl(g, 0.03, 0.03, 0.35, 0xcfd6dd, 7.7, 0.58, ZB + 0.45, { seg: 6 });
  sinkUnit(g, 4.35, ZB + 0.3, 0.9);
  toilet(g, 7.5, -2.3, -Math.PI / 2);
  box(g, 0.6, 0.02, 0.4, 0x82c3a5, 5.6, 0.012, -2.5);
  box(g, 0.08, 1.0, 0.5, 0xffffff, 3.65, 0.6, -2.2);                        // havlu
}

// ------------------------------------------------------------ bahçe
{
  const g = GD;
  const lawn = new THREE.PlaneGeometry(120, 120);
  lawn.rotateX(-Math.PI / 2);
  const uv = lawn.attributes.uv;
  for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) * 40, uv.getY(i) * 40);
  lawn.translate(0, -0.36, 0);
  put(g, 'grass', paint(lawn, 0xffffff));
  floorPlane(g, 0.3, 2.1, 6.25, 14, 'stone', 1.6, -0.33);                    // giriş yolu
  floorPlane(g, 3.8, 7.9, 5.3, 14, 'concrete', 3, -0.335);                   // garaj yolu
  floorPlane(g, -40, 40, 14, 20, 'asphalt', 4, -0.34);                       // sokak
  for (let x = -38; x < 40; x += 4) box(g, 2, 0.01, 0.15, 0xf1f1e8, x, -0.335, 17);
  box(g, 80, 0.12, 0.3, 0xa9a59c, 0, -0.36, 13.9);                           // bordür
  // çit (arka ve yanlar), çalılar, çiçekler
  for (let x = -14; x <= 14; x += 1.0) box(g, 0.08, 0.9, 0.08, 0xf4efe6, x, -0.36, -10);
  box(g, 28.2, 0.07, 0.05, 0xf4efe6, 0, 0.3, -10); box(g, 28.2, 0.07, 0.05, 0xf4efe6, 0, -0.05, -10);
  for (const x of [-14, 14]) {
    for (let z = -9; z <= 13; z += 1.0) box(g, 0.08, 0.9, 0.08, 0xf4efe6, x, -0.36, z);
    box(g, 0.05, 0.07, 23.2, 0xf4efe6, x, 0.3, 1.5); box(g, 0.05, 0.07, 23.2, 0xf4efe6, x, -0.05, 1.5);
  }
  for (const x of [-7.5, -5.8, -4.1, -2.4, -0.7]) ball(g, 0.55, 0x3f7f3a, x, 0.05, 6.0, { detail: 0, sy: 0.8 });
  for (const x of [-6.6, -3.2]) for (const c of [0xff6b8b, 0xffd166, 0xf8f8f8]) ball(g, 0.12, c, x + rnd() * 0.8, 0.45, 6.0 + rnd() * 0.4 - 0.2, { detail: 0 });
  const tree = (x, z, s, pine) => {
    cyl(g, 0.12 * s, 0.18 * s, 1.2 * s, 0x6b4a2f, x, -0.36, z, { seg: 7 });
    if (pine) {
      for (const [y, r, h] of [[0.9, 1.1, 1.6], [1.8, 0.85, 1.4], [2.6, 0.55, 1.2]]) {
        const c = new THREE.ConeGeometry(r * s, h * s, 7).toNonIndexed();
        c.computeVertexNormals();
        c.translate(x, -0.36 + y * s + h * s / 2, z);
        put(g, 'vc', paint(c, 0x2f6b3e));
      }
    } else {
      ball(g, 1.15 * s, 0x4c9a45, x, -0.36 + 2.1 * s, z, { detail: 0 });
      ball(g, 0.8 * s, 0x5fae52, x + 0.5 * s, -0.36 + 2.6 * s, z + 0.3 * s, { detail: 0 });
      ball(g, 0.75 * s, 0x3f8a3d, x - 0.6 * s, -0.36 + 1.8 * s, z - 0.2 * s, { detail: 0 });
    }
  };
  tree(-11.5, -6.5, 1.3, false); tree(-11.8, 2.5, 1.0, true); tree(-10.5, 9.5, 1.1, false);
  tree(11.5, -7.0, 1.2, true); tree(12.0, 1.0, 1.1, false); tree(10.8, 9.8, 0.9, true);
  tree(-4.5, -8.3, 1.0, true); tree(4.0, -8.5, 1.2, false);
  box(g, 1.6, 0.08, 0.5, 0x9a6b44, -9.5, 0.1, 6.5);                            // bank
  for (const dx of [-0.65, 0.65]) box(g, 0.08, 0.46, 0.45, 0x333333, -9.5 + dx, -0.36, 6.5);
  cyl(g, 0.07, 0.09, 4.0, 0x2c2f33, -2.0, -0.36, 13.2, { seg: 8 });           // sokak lambası
  box(g, 0.9, 0.08, 0.12, 0x2c2f33, -1.6, 3.5, 13.2);
}
const streetLampMat = new THREE.MeshStandardMaterial({ color: 0x222222, emissive: 0xffd28a, emissiveIntensity: 0 });
const streetBulb = new THREE.Mesh(new THREE.BoxGeometry(0.45, 0.1, 0.25), streetLampMat);
streetBulb.position.set(-1.25, 3.47, 13.2);
GD.add(streetBulb);
const porchMat = new THREE.MeshStandardMaterial({ color: 0x222222, emissive: 0xffd28a, emissiveIntensity: 0 });
const porchLamp = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.22, 0.1), porchMat);
porchLamp.position.set(2.15, 1.9, 5.16);
GR.add(porchLamp);

mergeAll();

// ---- zamanlayıcı halkası (fırının üstünde, CSS2D + SVG)
const ringEl = el('div', 'timer-ring hidden');
ringEl.innerHTML = '<svg viewBox="0 0 44 44"><circle class="bg" cx="22" cy="22" r="18"/><circle class="fg" cx="22" cy="22" r="18"/></svg><span></span>';
const ringFg = ringEl.querySelector('.fg'), ringTxt = ringEl.querySelector('span');
const RING_C = 2 * Math.PI * 18;
ringFg.style.strokeDasharray = RING_C;
room3d.kitchen.lab.classList.add('has-ring');      // halka mutfak etiketinin içinde: her görünümde odayla birlikte
room3d.kitchen.lab.prepend(ringEl);

// ------------------------------------------------------------ post-process (bloom yalnız gece + yüksek kalite)
const composer = new EffectComposer(renderer, new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 }));
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.0, 0.5, 0.82);
composer.addPass(bloom);
composer.addPass(new OutputPass());

// ------------------------------------------------------------ boyutlandırma ve kalite
function resize() {
  const w = host.clientWidth, h = host.clientHeight;
  if (!w || !h) return;
  const pr = opts.quality === 'high' ? Math.min(window.devicePixelRatio || 1, 1.5) : 1;
  renderer.setPixelRatio(pr);
  renderer.setSize(w, h, false);
  renderer.domElement.style.width = w + 'px';
  renderer.domElement.style.height = h + 'px';
  composer.setPixelRatio(pr);
  composer.setSize(w, h);
  labelRenderer.setSize(w, h);
  camera.fov = w / h < 1.1 ? 56 : 40;
  // soldaki HUD kartları evi örtmesin: görüntü merkezini HUD genişliği kadar sağa kaydır
  const hud = $('hud');
  const hudW = hud && hud.offsetParent !== null && w > 700 ? hud.offsetWidth + 12 : 0;
  camera.setViewOffset(w + hudW, h, 0, 0, w, h);
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(host);
function applyQuality() {
  sun.castShadow = opts.quality === 'high';
  resize();
}

// ------------------------------------------------------------ kamera: ev görünümü + odaya odaklanma
const HOME = {
  all:    { pos: new THREE.Vector3(9.5, 21, 26), tgt: new THREE.Vector3(0.5, 3.6, 0.5) },
  ground: { pos: new THREE.Vector3(7.5, 15, 19.5), tgt: new THREE.Vector3(0.3, 0.6, 0.5) },
  upper:  { pos: new THREE.Vector3(8, 19, 20.5), tgt: new THREE.Vector3(0.3, 3.4, 0.5) },
};
camera.position.copy(HOME[opts.floor].pos);
controls.target.copy(HOME[opts.floor].tgt);
controls.update();
let tween = null;            // {fromP, fromT, toP, toT, t0, dur}
let focusUntil = 0;          // bu zamana kadar odak görünümü (kat kaldırma dahil) sürer
let focusReturnCam = false;
let override = null;         // odak sırasında geçici kat ayarı {lift, showUpper}
let clockNow = 0;
function tweenTo(pos, tgt, dur = 1.3) {
  tween = { fromP: camera.position.clone(), fromT: controls.target.clone(), toP: pos.clone(), toT: tgt.clone(), t0: clockNow, dur };
}
function goHome() { tweenTo(HOME[opts.floor].pos, HOME[opts.floor].tgt, 1.4); }
function floorLift() { return override && override.lift !== null ? override.lift : LIFT[opts.floor]; }
controls.addEventListener('start', () => { tween = null; focusReturnCam = false; });   // kullanıcı kamerayı aldı
const DIR = new THREE.Vector3(0.3, 0.85, 1).normalize();
function focusRooms(rooms) {
  if (!opts.autocam) return;
  const defs = [...new Set(rooms)].map((r) => ROOMDEF[r]).filter(Boolean);
  if (!defs.length) return;
  const floors = new Set(defs.map((d) => d.floor));
  if (floors.size > 1) {               // iki kat birden: genel görünüme dön
    override = null; focusUntil = 0;
    goHome();
    return;
  }
  const floor = [...floors][0];
  let x0 = 99, x1 = -99, z0 = 99, z1 = -99;
  for (const d of defs) { x0 = Math.min(x0, d.r[0]); x1 = Math.max(x1, d.r[1]); z0 = Math.min(z0, d.r[2]); z1 = Math.max(z1, d.r[3]); }
  if (floor === 'ground') override = { floor, lift: opts.floor === 'ground' ? null : LIFT.focus, showUpper: opts.floor !== 'ground' };
  else override = { floor, lift: opts.floor === 'ground' ? 0 : LIFT[opts.floor], showUpper: true };
  const baseY = floor === 'ground' ? 0 : FLOOR_H + floorLift();
  const tgt = new THREE.Vector3((x0 + x1) / 2, baseY + 0.7, (z0 + z1) / 2);
  const span = Math.max(x1 - x0, (z1 - z0) * 0.9);
  const dist = clamp(5 + 1.25 * span, 10, 26);
  tweenTo(tgt.clone().addScaledVector(DIR, dist), tgt, 1.3);
  focusUntil = clockNow + 6;
  focusReturnCam = true;
}

// ------------------------------------------------------------ durum
let state = null;
let timeOffset = 0;       // sunucu saati - tarayıcı saati (ms)
let ringingKinds = new Set();
const flashCards = {};
let nightTarget = 0;
const fmtT = (v) => Number(v).toFixed(1).replace(/\.0$/, '');

function applyState(s) {
  state = s;
  if (s.server_time) timeOffset = s.server_time * 1000 - Date.now();
  let lit = 0;
  for (const [name, r3] of Object.entries(room3d)) {
    const rs = s.rooms[name];
    if (!rs) continue;
    r3.tgt.b = rs.light.on ? rs.light.brightness / 100 : 0;
    if (rs.light.on) lit++;
    r3.tgt.color.set(rs.light.hex || '#ffd9a0');
    r3.rt.textContent = `${rs.light.on ? rs.light.brightness + '%' : 'off'} · ${fmtT(rs.temp)}°C`;
    r3.lab.classList.toggle('lit', rs.light.on);
    r3.mode = !s.thermostat.on ? 'off' : rs.temp > 21.25 ? 'heat' : rs.temp < 20.75 ? 'cool' : 'hold';
  }
  // gökyüzü: otomatik modda odaların yarısından azı yanıyorsa gece (yanan odalar parlar)
  nightTarget = opts.sky === 'night' ? 1 : opts.sky === 'day' ? 0 : (lit < ROOM_NAMES.length / 2 ? 1 : 0);
  // termostat kartı
  const th = s.thermostat;
  const modes = ROOM_NAMES.map((n) => room3d[n].mode);
  const heat = modes.filter((m) => m === 'heat').length, cool = modes.filter((m) => m === 'cool').length;
  const mode = !th.on ? 'off' : heat && heat >= cool ? 'heat' : cool ? 'cool' : 'hold';
  $('thermo-target').textContent = `${fmtT(th.target)}°`;
  $('thermo-mode').textContent = { off: 'OFF', heat: 'HEATING', cool: 'COOLING', hold: 'HOLDING' }[mode];
  $('thermo-mode').className = 'thermo-mode ' + mode;
  const rt = $('room-temps');
  rt.replaceChildren();
  for (const [fl, title] of [['upper', 'Upstairs'], ['ground', 'Downstairs']]) {
    rt.append(el('div', 'rt-head', title));
    for (const name of ROOM_NAMES.filter((n) => ROOMDEF[n].floor === fl)) {
      const d = el('div', 'rt-' + room3d[name].mode);
      const short = { 'downstairs bathroom': 'WC', 'living room': 'living', 'kids room': 'kids' }[name] || name;
      d.append(el('span', null, short + ' '), el('b', null, `${fmtT(s.rooms[name].temp)}°`));
      rt.append(d);
    }
  }
  // medya
  const m = s.media, playing = m.status === 'playing';
  $('media-status').textContent = m.status + (m.query ? `  ·  track ${m.track}` : '');
  $('media-status').classList.toggle('play', playing);
  $('media-query').textContent = m.query ? (playing ? `Now playing: ${m.query}` : m.query) : '—';
  $('eq').classList.toggle('play', playing);
  $('vol-bar').style.width = m.volume + '%';
  $('vol-num').textContent = m.volume;
  for (const n of notes) n.classList.toggle('play', playing);
  renderAlarms(); renderTimers(); renderReminders();
  if (s.weather) {
    $('card-weather').classList.remove('hidden');
    $('w-loc').textContent = s.weather.location;
    $('w-day').textContent = s.weather.day;
    $('w-note').textContent = s.weather.note;
  } else {
    $('card-weather').classList.add('hidden');
  }
  if (s.question) {
    $('question-text').textContent = s.question.text;
    $('question').classList.remove('hidden');
  } else {
    $('question').classList.add('hidden');
  }
  ringingKinds = new Set((s.ringing || []).map((x) => x.kind));
  if (s.ringing && s.ringing.length) {
    $('ringing-text').textContent = s.ringing[s.ringing.length - 1].text;
    $('ringing').classList.remove('hidden');
  } else {
    $('ringing').classList.add('hidden');
  }
  monitorMat.emissiveIntensity = s.reminders.length ? 1.2 : 0.25;
  ringEl.classList.toggle('hidden', !s.timers.length);
}

function nowServer() { return Date.now() + timeOffset; }
function fmtLeft(ms) {
  const t = Math.max(0, Math.round(ms / 1000));
  const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t % 60;
  const mm = String(m).padStart(2, '0'), ss = String(s).padStart(2, '0');
  return h ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}
function fmtIn(ms) {
  const t = Math.max(0, Math.round(ms / 60000));
  const h = Math.floor(t / 60), m = t % 60;
  return 'in ' + (h ? `${h}h ${m}m` : `${m}m`);
}
function emptyItem(text) { const li = el('li'); li.append(el('span', 'empty', text)); return li; }

function renderAlarms() {
  const ul = $('alarms'); ul.replaceChildren();
  if (!state.alarms.length) { ul.append(emptyItem('none')); return; }
  for (const a of state.alarms) {
    const li = el('li');
    const extra = [a.repeat !== 'once' ? a.repeat : '', a.label].filter(Boolean).join(' · ');
    li.append(el('span', 't', a.time), el('span', 'lab', extra || fmtIn(a.fire_at * 1000 - nowServer())));
    ul.append(li);
  }
}
const timerEls = new Map();
function renderTimers() {
  const ul = $('timers'); ul.replaceChildren(); timerEls.clear();
  if (!state.timers.length) { ul.append(emptyItem('none')); return; }
  for (const t of state.timers) {
    const li = el('li');
    const left = el('span', 't', '');
    li.append(left, el('span', 'lab', t.label || 'timer'));
    timerEls.set(t.id, left);
    ul.append(li);
  }
  tickTimers();
}
function tickTimers() {
  if (!state) return;
  for (const t of state.timers) {
    const e = timerEls.get(t.id);
    if (e) e.textContent = fmtLeft(t.end_at * 1000 - nowServer());
  }
  // fırındaki halka: en yakın biten zamanlayıcı
  if (state.timers.length) {
    const t = state.timers.reduce((a, b) => (a.end_at < b.end_at ? a : b));
    const left = t.end_at * 1000 - nowServer();
    ringFg.style.strokeDashoffset = RING_C * (1 - clamp(left / (t.total * 1000), 0, 1));
    ringTxt.textContent = fmtLeft(left);
  }
}
function renderReminders() {
  const ul = $('reminders'); ul.replaceChildren();
  if (!state.reminders.length) { ul.append(emptyItem('none')); return; }
  for (const r of state.reminders) {
    const li = el('li');
    li.append(el('span', null, r.text || '(no text)'), el('span', 'lab', r.when || ''));
    ul.append(li);
  }
}

// ------------------------------------------------------------ vurgulama, toast, ses
const DEVICE_CARD = { thermostat: 'card-thermo', media: 'card-media', alarm: 'card-alarms',
  timer: 'card-timers', reminder: 'card-reminders', weather: 'card-weather' };
function highlight(aff) {
  if (!aff) return;
  for (const r of aff.rooms || []) {
    const r3 = room3d[r];
    if (!r3) continue;
    r3.flash = 1;
    r3.lab.classList.add('flash');
    setTimeout(() => r3.lab.classList.remove('flash'), 2200);
  }
  for (const d of aff.devices || []) {
    const id = DEVICE_CARD[d];
    if (!id) continue;
    const c = $(id);
    c.classList.add('pulse');
    clearTimeout(flashCards[id]);
    flashCards[id] = setTimeout(() => c.classList.remove('pulse'), 1800);
  }
  if (aff.rooms && aff.rooms.length) focusRooms(aff.rooms);
}
let toastTimer = null;
function toast(text, bad = false) {
  if (!text) return;
  const t = $('toast');
  t.textContent = text;
  t.classList.toggle('bad', bad);
  t.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.add('hidden'), 4000);
}
let audio = null;
function unlockAudio() {
  if (audio) return;
  try { audio = new (window.AudioContext || window.webkitAudioContext)(); } catch (e) { audio = null; }
}
window.addEventListener('pointerdown', unlockAudio, { once: true });
window.addEventListener('keydown', unlockAudio, { once: true });
function beep(times = 3) {
  if (!audio) return;
  try {
    const t0 = audio.currentTime;
    for (let i = 0; i < times; i++) {
      const o = audio.createOscillator(), g = audio.createGain();
      o.frequency.value = 880; o.type = 'square';
      g.gain.setValueAtTime(0.0001, t0 + i * 0.35);
      g.gain.exponentialRampToValueAtTime(0.15, t0 + i * 0.35 + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, t0 + i * 0.35 + 0.25);
      o.connect(g).connect(audio.destination);
      o.start(t0 + i * 0.35); o.stop(t0 + i * 0.35 + 0.3);
    }
  } catch (e) { /* ses isteğe bağlı */ }
}

// ------------------------------------------------------------ komut günlüğü
function sourceBadge(src) {
  if (src === 'esp32p4') return el('span', 'badge esp', 'ESP32-P4');
  if (src === 'pc') return el('span', 'badge pc', 'PC');
  return el('span', 'badge other', String(src || '?').toUpperCase());
}
function addLog(c, isNew) {
  const li = el('li', isNew ? 'new' : '');
  const row = el('div', 'row1');
  row.append(sourceBadge(c.source), el('span', 'text', c.text || '(no text)'));
  li.append(row);
  li.append(c.parsed ? el('pre', null, JSON.stringify(c.parsed, null, 2)) : el('pre', 'err', `${c.error || 'invalid'}\n${c.json || ''}`));
  const st = c.stats || {};
  const meta = el('div', 'meta');
  const add = (k, v) => { if (v === undefined || v === null || v === '') return; const s = el('span'); s.append(el('b', null, v), ' ' + k); meta.append(s); };
  add('tok/s', st.tok_s !== undefined && st.tok_s !== null ? Number(st.tok_s).toFixed(1) : null);
  add('ms', st.ms !== undefined && st.ms !== null ? Math.round(st.ms) : null);
  add('tokens', st.n_tokens);
  add('cores', st.cores);
  add('', new Date(c.ts * 1000).toLocaleTimeString());
  li.append(meta);
  const intent = c.parsed && c.parsed.intent;
  li.append(el('div', 'reply' + (c.error || intent === 'unknown' ? ' bad' : ''), '→ ' + (c.reply || '')));
  const log = $('log');
  log.prepend(li);
  while (log.children.length > 60) log.lastChild.remove();
  if (isNew) setTimeout(() => li.classList.remove('new'), 2500);
}

// ------------------------------------------------------------ ağ
function connect() {
  const es = new EventSource('/api/events');
  es.onopen = () => { $('conn').textContent = 'live'; $('conn').className = 'pill on'; };
  es.onerror = () => { $('conn').textContent = 'reconnecting…'; $('conn').className = 'pill off'; };
  es.onmessage = (ev) => {
    let d;
    try { d = JSON.parse(ev.data); } catch (e) { return; }
    if (d.reset) $('log').replaceChildren();
    if (d.state) applyState(d.state);
    if (d.command) {
      addLog(d.command, true);
      highlight(d.command.affected);
      const bad = !!d.command.error || (d.command.parsed && d.command.parsed.intent === 'unknown');
      toast(d.reply, bad);
    } else if (d.alert) {
      toast(d.alert.text);
      beep(d.alert.kind === 'alarm' ? 5 : 3);
      const room = { alarm: 'bedroom', timer: 'kitchen', reminder: 'office' }[d.alert.kind];
      highlight({ rooms: room ? [room] : [], devices: [d.alert.kind] });
    } else if (d.reset) {
      toast(d.reply);
    }
  };
}

async function loadHistory() {
  try {
    const r = await fetch('/api/history');
    const d = await r.json();
    for (const c of d.history) addLog(c, false);
    if (!d.model_ready) {
      $('model-note').textContent = 'PC model unavailable: ' + (d.model_error || '') + ' (ESP commands still work)';
    }
  } catch (e) { /* sunucu yoksa SSE yeniden dener */ }
}

const SAMPLES = [
  'Turn off the kitchen lights', 'Make the bedroom lights blue', 'Turn on the lights in the kids room',
  'Turn on the lights upstairs', 'Dim the living room lights', 'Turn on the garage light',
  'Set the heat to 23', 'Pasta timer, 10 minutes', 'Wake me up at 7 tomorrow',
  'Remind me to call mom in 20 minutes', 'Play the beatles', 'Turn the volume up',
  'Will it rain tomorrow in Izmir?', 'Set an alarm', 'Cancel all timers', 'Turn off all the lights', 'Tell me a joke',
];
for (const s of SAMPLES) {
  const b = el('button', null, s);
  b.type = 'button';
  b.addEventListener('click', () => { $('cmd-input').value = s; send(); });
  $('chips').append(b);
}

let busy = false;
async function send() {
  const text = $('cmd-input').value.trim();
  if (!text || busy) return;
  busy = true;
  const btn = $('send-btn');
  btn.disabled = true; btn.textContent = 'Running…';
  try {
    const r = await fetch('/api/simulate', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }) });
    const d = await r.json();
    if (!d.ok) toast(d.reply + (d.error ? ' ' + d.error.slice(0, 160) : ''), true);
    else $('cmd-input').value = '';
  } catch (e) {
    toast('Server unreachable', true);
  } finally {
    busy = false; btn.disabled = false; btn.textContent = 'Send';
    $('cmd-input').focus();
  }
}
$('send-form').addEventListener('submit', (e) => { e.preventDefault(); send(); });
$('reset-btn').addEventListener('click', () => fetch('/api/reset', { method: 'POST' }));
const dismiss = () => fetch('/api/dismiss', { method: 'POST' });
$('question-close').addEventListener('click', dismiss);
$('ringing-stop').addEventListener('click', dismiss);

// ------------------------------------------------------------ görünüm çubuğu (kat / gökyüzü / kamera / kalite)
const SEGS = [['seg-floor', 'floor'], ['seg-sky', 'sky'], ['seg-q', 'quality']];
function syncBar() {
  for (const [id, key] of SEGS) for (const b of $(id).querySelectorAll('button')) b.classList.toggle('on', b.dataset.v === opts[key]);
  $('opt-autocam').checked = opts.autocam;
}
function setOpt(key, v) {
  if (key === 'autocam') {
    opts.autocam = v === true || v === '1' || v === 1;
    savePref('autocam', opts.autocam ? '1' : '0');
    if (!opts.autocam && focusUntil) { override = null; focusUntil = 0; goHome(); }
    syncBar();
    return;
  }
  opts[key] = v;
  savePref(key === 'quality' ? 'q' : key, v);
  if (key === 'floor') { override = null; focusUntil = 0; goHome(); }
  if (key === 'quality') applyQuality();
  if (key === 'sky' && state) applyState(state);
  syncBar();
}
for (const [id, key] of SEGS) for (const b of $(id).querySelectorAll('button')) b.addEventListener('click', () => setOpt(key, b.dataset.v));
$('opt-autocam').addEventListener('change', (e) => setOpt('autocam', e.target.checked));
window.addEventListener('keydown', (e) => {   // kısayollar: 1/2/3 kat, d/n/a gökyüzü, h ev görünümü
  if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) return;
  const k = { 1: ['floor', 'all'], 2: ['floor', 'ground'], 3: ['floor', 'upper'], d: ['sky', 'day'], n: ['sky', 'night'], a: ['sky', 'auto'] }[e.key];
  if (k) setOpt(k[0], k[1]);
  if (e.key === 'h') goHome();
});
syncBar();
applyQuality();

// ------------------------------------------------------------ döngü
const clock = new THREE.Clock();
let lastSec = -1, lastQuarter = -1, night = 0, lift = G.upper.position.y - FLOOR_H;
let fpsFrames = 0, fpsT0 = performance.now(), fps = 0;
const C_DAY = { top: new THREE.Color(0x4f93dc), bottom: new THREE.Color(0xdcecff), hemiSky: new THREE.Color(0xcfe3ff), hemiGnd: new THREE.Color(0x7a6a55), sun: new THREE.Color(0xfff1dc) };
const C_NIGHT = { top: new THREE.Color(0x03060f), bottom: new THREE.Color(0x182444), hemiSky: new THREE.Color(0x30406e), hemiGnd: new THREE.Color(0x0c0e16), sun: new THREE.Color(0x8fa8ff) };
const SUN_DAY = new THREE.Vector3(14, 26, 14), SUN_NIGHT = new THREE.Vector3(-12, 22, 10);
const MODE_COL = { heat: new THREE.Color(0xff8a2a), cool: new THREE.Color(0x3aa0ff), hold: new THREE.Color(0x63e6a8), off: new THREE.Color(0x222830) };
const FLASH_COL = new THREE.Color(0xffa733);
const tmpC = new THREE.Color();
const easeIO = (x) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);

function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.1), t = clock.elapsedTime;
  clockNow = t;
  const k = 1 - Math.exp(-dt * 6), kSlow = 1 - Math.exp(-dt * 1.6);

  // odak süresi doldu: kat ayarını ve (kullanıcı kamerayı almadıysa) kamerayı geri al
  if (focusUntil && t > focusUntil) {
    focusUntil = 0; override = null;
    if (focusReturnCam) goHome();
  }
  // üst kat yüksekliği / görünürlüğü, etiketler
  lift += (floorLift() - lift) * (1 - Math.exp(-dt * 3.5));
  G.upper.position.y = FLOOR_H + lift;
  const showUpper = override ? override.showUpper : opts.floor !== 'ground';
  G.upper.visible = showUpper || lift < 10;
  // odak sırasında yalnızca odaklanılan katın etiketleri; "Upper" modunda alttaki katın etiketleri gizli
  const focusFloor = override ? override.floor : null;
  const hideGroundLabels = focusFloor ? focusFloor === 'upper' : opts.floor === 'upper';
  for (const r3 of Object.values(room3d)) {
    r3.labObj.visible = r3.def.floor === 'ground' ? !hideGroundLabels : G.upper.visible && lift < 8.5 && focusFloor !== 'ground';
  }
  // kamera geçişi
  if (tween) {
    const p = clamp((t - tween.t0) / tween.dur, 0, 1), e = easeIO(p);
    camera.position.lerpVectors(tween.fromP, tween.toP, e);
    controls.target.lerpVectors(tween.fromT, tween.toT, e);
    if (p >= 1) tween = null;
  }

  // gündüz / gece
  night += (nightTarget - night) * kSlow;
  const n = night;
  skyU.top.value.copy(C_DAY.top).lerp(C_NIGHT.top, n);
  skyU.bottom.value.copy(C_DAY.bottom).lerp(C_NIGHT.bottom, n);
  scene.fog.color.copy(skyU.bottom.value);
  hemi.color.copy(C_DAY.hemiSky).lerp(C_NIGHT.hemiSky, n);
  hemi.groundColor.copy(C_DAY.hemiGnd).lerp(C_NIGHT.hemiGnd, n);
  hemi.intensity = 1.15 - 0.7 * n;
  sun.color.copy(C_DAY.sun).lerp(C_NIGHT.sun, n);
  sun.intensity = 2.5 - 2.05 * n;
  sun.position.lerpVectors(SUN_DAY, SUN_NIGHT, n);
  renderer.toneMappingExposure = 1.0 + 0.15 * n;
  streetLampMat.emissiveIntensity = 3 * n;
  porchMat.emissiveIntensity = 2.5 * n;
  bloom.strength = 0.85 * n;

  // odalar: ışık, pencere camı, termostat, vurgulama
  for (const r3 of Object.values(room3d)) {
    r3.cur.b += (r3.tgt.b - r3.cur.b) * k;
    r3.cur.color.lerp(r3.tgt.color, k);
    const b = r3.cur.b;
    r3.light.intensity = b * (5 + 7 * n);
    r3.light.color.copy(r3.cur.color);
    r3.bulbMat.emissive.copy(r3.cur.color);
    r3.bulbMat.emissiveIntensity = b > 0.01 ? 1.2 + 3 * b : 0;
    r3.glassMat.emissive.copy(r3.cur.color);
    r3.glassMat.emissiveIntensity = b * (0.08 + 0.9 * n);
    let glowO = b * (0.12 + 0.22 * n);
    tmpC.copy(r3.cur.color);
    if (r3.flash > 0) {
      r3.flash = Math.max(0, r3.flash - dt / 2.2);
      tmpC.lerp(FLASH_COL, Math.min(1, r3.flash * 1.5));
      glowO = Math.max(glowO, 0.55 * r3.flash * (0.55 + 0.45 * Math.sin(t * 12)));
    }
    r3.glowMat.color.copy(tmpC);
    r3.glowMat.opacity = glowO;
    r3.tMat.emissive.copy(MODE_COL[r3.mode]);
    r3.tMat.emissiveIntensity = r3.mode === 'off' ? 0.1 : 0.9 + 0.5 * Math.sin(t * 2.2);
  }

  // hoparlör, TV
  const playing = state && state.media.status === 'playing';
  eqBars.forEach((bar, i) => {
    const target = playing ? 0.12 + 0.45 * Math.abs(Math.sin(t * (5 + i * 1.7) + i)) : 0.04;
    bar.scale.y += (target - bar.scale.y) * k * 2;
    bar.position.y = 1.15 + bar.scale.y / 2;
  });
  for (const c of cones) c.scale.setScalar(playing ? 1 + 0.1 * Math.sin(t * 18) : 1);
  coneMat.emissiveIntensity = playing ? 0.9 : 0;
  tvMat.emissive.setHSL((t * 0.05) % 1, 0.6, 0.5);
  tvMat.emissiveIntensity = playing ? 0.5 + 0.25 * Math.sin(t * 3) : 0.03;
  // alarm saati: çalarken titrer ve kırmızı yanıp söner
  if (ringingKinds.has('alarm')) {
    alarmClock.rotation.z = 0.28 * Math.sin(t * 45);
    alarmClock.position.x = 7.15 + 0.02 * Math.sin(t * 60);
    clockMat.emissive.set(Math.sin(t * 10) > 0 ? 0xff3030 : 0x401010);
  } else {
    alarmClock.rotation.z = 0; alarmClock.position.x = 7.15;
    clockMat.emissive.set(state && state.alarms.length ? 0x40e0ff : 0x1c3040);
  }
  // fırın: zamanlayıcı varken ekran ve iç ışık; bitince yanıp söner
  const timerOn = state && state.timers.length;
  ovenMat.emissiveIntensity = ringingKinds.has('timer') ? (Math.sin(t * 10) > 0 ? 2.5 : 0.2) : timerOn ? 1.2 + 0.4 * Math.sin(t * 4) : 0;
  ovenGlowMat.opacity = timerOn ? 0.55 + 0.15 * Math.sin(t * 2) : 0;

  controls.update();
  if (opts.quality === 'high' && n > 0.03) composer.render(dt);
  else renderer.render(scene, camera);
  labelRenderer.render(scene, camera);

  // fps ve saniyelik işler
  fpsFrames++;
  const now = performance.now();
  if (now - fpsT0 >= 1000) {
    fps = fpsFrames * 1000 / (now - fpsT0);
    fpsFrames = 0; fpsT0 = now;
    $('fps').textContent = `${Math.round(fps)} fps`;
  }
  const q = Math.floor(nowServer() / 250);
  if (q !== lastQuarter) {
    lastQuarter = q;
    tickTimers();
    const sec = Math.floor(q / 4);
    if (sec !== lastSec) {
      lastSec = sec;
      $('clock').textContent = new Date(nowServer()).toLocaleTimeString([], { hour12: false });
    }
  }
}
// test/ölçüm kancası (headless ekran görüntüsü ve fps ölçümü için)
window.__house = { get fps() { return fps; }, get calls() { return renderer.info.render.calls; },
  get tris() { return renderer.info.render.triangles; }, focusRooms, setOpt, renderer, scene, camera, composer,
  renderFrame: () => (opts.quality === 'high' && night > 0.03 ? composer.render(0.016) : renderer.render(scene, camera)) };

loadHistory().then(connect);
animate();
