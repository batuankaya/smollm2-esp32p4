// Tiny LLM Smart House: three.js sahnesi + SSE istemcisi (derleme adımı yok).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/CSS2DRenderer.js';

const $ = (id) => document.getElementById(id);
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = String(text);
  return e;
}

// ------------------------------------------------------------ sahne
const ROOM_W = 6, ROOM_D = 5, WALL_H = 2.2, WALL_T = 0.15;
const ROOMS = {
  'bedroom':     { x: -6, z: -2.5, floor: 0x6b5a7a },
  'bathroom':    { x: 0,  z: -2.5, floor: 0x5a7f8c },
  'office':      { x: 6,  z: -2.5, floor: 0x6f6a58 },
  'living room': { x: -6, z: 2.5,  floor: 0x7a5f45 },
  'hallway':     { x: 0,  z: 2.5,  floor: 0x5d5f66 },
  'kitchen':     { x: 6,  z: 2.5,  floor: 0x7d7468 },
};

const host = $('scene');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setClearColor(0x0b0f17);
host.appendChild(renderer.domElement);
const labelRenderer = new CSS2DRenderer();
labelRenderer.domElement.style.position = 'absolute';
labelRenderer.domElement.style.top = '0';
labelRenderer.domElement.style.left = '0';
labelRenderer.domElement.style.pointerEvents = 'none';
host.appendChild(labelRenderer.domElement);

const scene = new THREE.Scene();
scene.fog = new THREE.Fog(0x0b0f17, 30, 60);
const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 200);
camera.position.set(0, 17, 16);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0, 0.5);
controls.enableDamping = true;
controls.maxPolarAngle = 1.3;
controls.minDistance = 8;
controls.maxDistance = 40;
controls.update();

scene.add(new THREE.HemisphereLight(0x9fb4dd, 0x1a1a26, 1.1));
const moon = new THREE.DirectionalLight(0x8fa8ff, 0.35);
moon.position.set(-8, 14, 6);
scene.add(moon);

function mat(color, extra = {}) {
  return new THREE.MeshStandardMaterial({ color, roughness: 0.85, metalness: 0.05, ...extra });
}
function box(w, h, d, color, x, y, z, parent = scene, m = null) {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), m || mat(color));
  mesh.position.set(x, y + h / 2, z);
  parent.add(mesh);
  return mesh;
}

// zemin plakası
box(ROOM_W * 3 + 1.2, 0.3, ROOM_D * 2 + 1.2, 0x1c2330, 0, -0.32, 0);
// grass-like ground
const ground = new THREE.Mesh(new THREE.CircleGeometry(40, 48), mat(0x0f1a14));
ground.rotation.x = -Math.PI / 2;
ground.position.y = -0.33;
scene.add(ground);

const wallMat = mat(0xd9dde6, { roughness: 0.9 });
const lowWallMat = mat(0xb9bfcc, { roughness: 0.9 });
// dış duvarlar: arka ve yanlar tam, ön duvar alçak (cut-away)
const W = ROOM_W * 3, D = ROOM_D * 2;
box(W + WALL_T, WALL_H, WALL_T, 0, 0, 0, -D / 2, scene, wallMat);
box(WALL_T, WALL_H, D, 0, -W / 2, 0, 0, scene, wallMat);
box(WALL_T, WALL_H, D, 0, W / 2, 0, 0, scene, wallMat);
box(W + WALL_T, 0.45, WALL_T, 0, 0, 0, D / 2, scene, lowWallMat);
// iç duvarlar (kapı boşluklu)
function wallWithDoor(x1, z1, x2, z2, h) {
  const len = Math.hypot(x2 - x1, z2 - z1), door = 1.2, seg = (len - door) / 2;
  const horiz = Math.abs(z2 - z1) < 1e-6;
  for (const s of [-1, 1]) {
    const c = s * (door / 2 + seg / 2);
    const cx = (x1 + x2) / 2 + (horiz ? c : 0), cz = (z1 + z2) / 2 + (horiz ? 0 : c);
    box(horiz ? seg : WALL_T, h, horiz ? WALL_T : seg, 0, cx, 0, cz, scene, wallMat);
  }
}
wallWithDoor(-W / 2, 0, -W / 2 + ROOM_W, 0, 1.6);
wallWithDoor(-W / 2 + ROOM_W, 0, W / 2 - ROOM_W, 0, 1.6);
wallWithDoor(W / 2 - ROOM_W, 0, W / 2, 0, 1.6);
wallWithDoor(-3, -D / 2, -3, 0, 1.6);
wallWithDoor(3, -D / 2, 3, 0, 1.6);
wallWithDoor(-3, 0, -3, D / 2, 1.6);
wallWithDoor(3, 0, 3, D / 2, 1.6);

const room3d = {};
for (const [name, r] of Object.entries(ROOMS)) {
  const floorMat = mat(r.floor, { roughness: 0.75 });
  const floor = box(ROOM_W - WALL_T, 0.06, ROOM_D - WALL_T, 0, r.x, -0.04, r.z, scene, floorMat);

  // tavan lambası: kablo + ampul + nokta ışık + zemindeki ışık halkası
  const cord = box(0.03, 0.5, 0.03, 0x333333, r.x, 2.6, r.z);
  const bulbMat = new THREE.MeshStandardMaterial({ color: 0x222222, emissive: 0xffd9a0, emissiveIntensity: 0 });
  const bulb = new THREE.Mesh(new THREE.SphereGeometry(0.2, 20, 14), bulbMat);
  bulb.position.set(r.x, 2.45, r.z);
  scene.add(bulb);
  const shade = new THREE.Mesh(new THREE.ConeGeometry(0.42, 0.3, 20, 1, true),
    mat(0x30343c, { side: THREE.DoubleSide }));
  shade.position.set(r.x, 2.62, r.z);
  scene.add(shade);
  const light = new THREE.PointLight(0xffd9a0, 0, 10, 1);
  light.position.set(r.x, 2.3, r.z);
  scene.add(light);
  const glow = new THREE.Mesh(new THREE.CircleGeometry(2.3, 40),
    new THREE.MeshBasicMaterial({ color: 0xffd9a0, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }));
  glow.rotation.x = -Math.PI / 2;
  glow.position.set(r.x, 0.04, r.z);
  scene.add(glow);

  const lab = el('div', 'room-label');
  const rn = el('div', 'rn', name), rt = el('div', 'rt', '');
  lab.append(rn, rt);
  const labObj = new CSS2DObject(lab);
  labObj.position.set(r.x, 3.15, r.z);
  scene.add(labObj);

  room3d[name] = { floor, floorMat, bulb, bulbMat, light, glow, lab, rt,
    cur: { b: 0, color: new THREE.Color(0xffd9a0) }, tgt: { b: 0, color: new THREE.Color(0xffd9a0) },
    flash: 0 };
  void cord;
}

// ---- mobilyalar
const R = ROOMS;
// yatak odası: yatak, yastık, komodin + alarm saati
box(2.2, 0.45, 3.0, 0x41507a, R.bedroom.x - 1.2, 0, R.bedroom.z - 0.6);
box(2.2, 0.15, 2.0, 0xdfe6f5, R.bedroom.x - 1.2, 0.45, R.bedroom.z - 0.1);
box(1.6, 0.18, 0.5, 0xffffff, R.bedroom.x - 1.2, 0.45, R.bedroom.z - 1.75);
box(0.6, 0.55, 0.5, 0x6a4c35, R.bedroom.x + 0.4, 0, R.bedroom.z - 1.8);
const clockMat = new THREE.MeshStandardMaterial({ color: 0x111111, emissive: 0x40e0ff, emissiveIntensity: 0.6 });
const alarmClock = box(0.4, 0.22, 0.14, 0, R.bedroom.x + 0.4, 0.55, R.bedroom.z - 1.8, scene, clockMat);
box(1.4, 1.5, 0.5, 0x8a6a4f, R.bedroom.x + 2.1, 0, R.bedroom.z + 1.9);
// banyo: küvet, lavabo, klozet
box(1.0, 0.55, 2.2, 0xf2f6fa, R.bathroom.x + 2.2, 0, R.bathroom.z - 0.9);
box(0.8, 0.12, 2.0, 0x7cc4ff, R.bathroom.x + 2.2, 0.48, R.bathroom.z - 0.9, scene,
  new THREE.MeshStandardMaterial({ color: 0x7cc4ff, transparent: true, opacity: 0.7, roughness: 0.1 }));
box(0.9, 0.85, 0.5, 0xe8edf2, R.bathroom.x - 1.4, 0, R.bathroom.z - 2.1);
box(0.5, 0.45, 0.7, 0xffffff, R.bathroom.x - 2.4, 0, R.bathroom.z - 1.7);
// ofis: masa, monitör, sandalye, kitaplık
box(2.2, 0.08, 1.0, 0x9a7b5a, R.office.x + 0.3, 0.75, R.office.z - 1.6);
for (const dx of [-0.95, 0.95]) box(0.08, 0.75, 0.9, 0x5a4636, R.office.x + 0.3 + dx, 0, R.office.z - 1.6);
const monitorMat = new THREE.MeshStandardMaterial({ color: 0x0a0a0a, emissive: 0x5e8bff, emissiveIntensity: 0.15 });
const monitor = box(1.0, 0.6, 0.06, 0, R.office.x + 0.3, 0.9, R.office.z - 1.95, scene, monitorMat);
box(0.6, 0.5, 0.6, 0x2c3340, R.office.x + 0.3, 0, R.office.z - 0.7);
box(0.4, 1.9, 1.8, 0x7b5c44, R.office.x + 2.7, 0, R.office.z + 0.9);
// oturma odası: kanepe, sehpa, TV, hoparlör
box(2.8, 0.45, 1.0, 0x3d6e8f, R['living room'].x - 0.2, 0, R['living room'].z + 1.6);
box(2.8, 0.6, 0.25, 0x356080, R['living room'].x - 0.2, 0.45, R['living room'].z + 2.0);
box(1.4, 0.35, 0.8, 0x8a6a4f, R['living room'].x - 0.2, 0, R['living room'].z + 0.3);
box(2.0, 0.5, 0.45, 0x2b2b30, R['living room'].x - 0.2, 0, R['living room'].z - 2.0);
box(1.8, 1.0, 0.08, 0x050505, R['living room'].x - 0.2, 0.6, R['living room'].z - 2.05);
const speakerX = R['living room'].x + 2.2, speakerZ = R['living room'].z - 1.8;
box(0.6, 1.1, 0.6, 0x222228, speakerX, 0, speakerZ);
const coneMat = new THREE.MeshStandardMaterial({ color: 0x111111, emissive: 0x5ec8ff, emissiveIntensity: 0 });
const cone = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.2, 0.05, 20), coneMat);
cone.rotation.x = Math.PI / 2;
cone.position.set(speakerX, 0.7, speakerZ + 0.31);
scene.add(cone);
const eqBars = [];
for (let i = 0; i < 5; i++) {
  const m = new THREE.MeshStandardMaterial({ color: 0x5ec8ff, emissive: 0x5ec8ff, emissiveIntensity: 0.8 });
  const b = new THREE.Mesh(new THREE.BoxGeometry(0.08, 1, 0.08), m);
  b.position.set(speakerX - 0.2 + i * 0.1, 1.1, speakerZ);
  b.scale.y = 0.05;
  scene.add(b);
  eqBars.push(b);
}
const notes = [];
for (const [i, ch] of ['♪', '♫', '♪'].entries()) {
  // CSS2DRenderer kapsayıcının transform'unu yönetir; animasyon içteki span'de
  const wrap = el('div');
  const n = el('span', `note n${i + 1}`, ch);
  wrap.append(n);
  const o = new CSS2DObject(wrap);
  o.position.set(speakerX, 1.5, speakerZ);
  scene.add(o);
  notes.push(n);
}
// hol: termostat paneli, paspas, portmanto
const thermoMat = new THREE.MeshStandardMaterial({ color: 0x111111, emissive: 0xff9a3c, emissiveIntensity: 0.8 });
const thermoPanel = box(0.5, 0.5, 0.08, 0, R.hallway.x - 1.5, 1.2, R.hallway.z - 2.38, scene, thermoMat);
const thermoLab = el('div', 'room-label');
const thermoLabT = el('div', 'rt', '21°');
thermoLab.append(thermoLabT);
const thermoLabObj = new CSS2DObject(thermoLab);
thermoLabObj.position.set(R.hallway.x - 1.5, 2.05, R.hallway.z - 2.3);
scene.add(thermoLabObj);
box(1.4, 0.03, 0.9, 0x7a3b3b, R.hallway.x, 0, R.hallway.z + 1.8);
box(0.15, 1.8, 0.15, 0x5a4636, R.hallway.x + 2.4, 0, R.hallway.z - 1.9);
// mutfak: tezgâh, fırın (zamanlayıcı ekranı), buzdolabı, masa
box(4.0, 0.9, 0.7, 0xcfd5de, R.kitchen.x - 0.5, 0, R.kitchen.z - 2.0);
box(4.0, 0.06, 0.75, 0x3a3f48, R.kitchen.x - 0.5, 0.9, R.kitchen.z - 2.0);
const ovenMat = new THREE.MeshStandardMaterial({ color: 0x111111, emissive: 0xff9a3c, emissiveIntensity: 0 });
const ovenDisplay = box(0.6, 0.15, 0.04, 0, R.kitchen.x + 0.4, 0.65, R.kitchen.z - 1.64, scene, ovenMat);
box(0.9, 2.0, 0.8, 0xe8edf2, R.kitchen.x + 2.4, 0, R.kitchen.z - 1.9);
box(1.4, 0.75, 1.0, 0x9a7b5a, R.kitchen.x - 0.3, 0, R.kitchen.z + 0.9);
void alarmClock; void monitor; void thermoPanel; void ovenDisplay;

// ------------------------------------------------------------ boyutlandırma
function resize() {
  const w = host.clientWidth, h = host.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  renderer.domElement.style.width = w + 'px';
  renderer.domElement.style.height = h + 'px';
  labelRenderer.setSize(w, h);
  // dar ekranda evi sığdırmak için uzaklaş
  camera.fov = w / h < 1.1 ? 58 : 42;
  // soldaki HUD kartları evi örtmesin: görüntü merkezini HUD genişliği kadar sağa kaydır
  const hud = $('hud');
  const hudW = hud && hud.offsetParent !== null && w > 700 ? hud.offsetWidth + 12 : 0;
  camera.setViewOffset(w + hudW, h, 0, 0, w, h);   // aspect = (w + hudW) / h
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(host);
resize();

// ------------------------------------------------------------ durum
let state = null;
let timeOffset = 0;       // sunucu saati - tarayıcı saati (ms)
let ringingOn = false;
const flashCards = {};

function applyState(s) {
  state = s;
  if (s.server_time) timeOffset = s.server_time * 1000 - Date.now();
  // ışıklar
  for (const [name, r3] of Object.entries(room3d)) {
    const rs = s.rooms[name];
    if (!rs) continue;
    r3.tgt.b = rs.light.on ? rs.light.brightness / 100 : 0;
    r3.tgt.color.set(rs.light.hex || '#ffd9a0');
    const lightTxt = rs.light.on ? `${rs.light.brightness}%` : 'off';
    r3.rt.textContent = `${lightTxt} · ${Number(rs.temp).toFixed(1).replace(/\.0$/, '')}°C`;
  }
  // termostat
  const th = s.thermostat;
  $('thermo-target').textContent = `${Number(th.target).toFixed(1).replace(/\.0$/, '')}°`;
  $('thermo-mode').textContent = th.on ? 'HEATING ON' : 'OFF';
  $('thermo-mode').classList.toggle('off', !th.on);
  thermoMat.emissive.set(th.on ? 0xff9a3c : 0x334455);
  thermoLabT.textContent = th.on ? `${Number(th.target).toFixed(1).replace(/\.0$/, '')}°C` : 'heat off';
  const rt = $('room-temps');
  rt.replaceChildren();
  for (const name of Object.keys(ROOMS)) {
    const d = el('div');
    d.append(el('span', null, name + ' '), el('b', null, `${Number(s.rooms[name].temp).toFixed(1).replace(/\.0$/, '')}°`));
    rt.append(d);
  }
  // medya
  const m = s.media, playing = m.status === 'playing';
  $('media-status').textContent = m.status + (m.query ? `  ·  track ${m.track}` : '');
  $('media-status').classList.toggle('play', playing);
  $('media-query').textContent = m.query ? `Now playing: ${m.query}` : '—';
  if (!playing && m.query) $('media-query').textContent = m.query;
  $('eq').classList.toggle('play', playing);
  $('vol-bar').style.width = m.volume + '%';
  $('vol-num').textContent = m.volume;
  for (const n of notes) n.classList.toggle('play', playing);
  coneMat.emissiveIntensity = playing ? 0.8 : 0;
  // listeler
  renderAlarms(); renderTimers(); renderReminders();
  // hava durumu
  if (s.weather) {
    $('card-weather').classList.remove('hidden');
    $('w-loc').textContent = s.weather.location;
    $('w-day').textContent = s.weather.day;
    $('w-note').textContent = s.weather.note;
  } else {
    $('card-weather').classList.add('hidden');
  }
  // geri soru
  if (s.question) {
    $('question-text').textContent = s.question.text;
    $('question').classList.remove('hidden');
  } else {
    $('question').classList.add('hidden');
  }
  // çalan alarm
  ringingOn = s.ringing && s.ringing.length > 0;
  if (ringingOn) {
    $('ringing-text').textContent = s.ringing[s.ringing.length - 1].text;
    $('ringing').classList.remove('hidden');
  } else {
    $('ringing').classList.add('hidden');
  }
  monitorMat.emissiveIntensity = s.reminders.length ? 0.9 : 0.15;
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
    setTimeout(() => r3.lab.classList.remove('flash'), 1800);
  }
  for (const d of aff.devices || []) {
    const id = DEVICE_CARD[d];
    if (!id) continue;
    const c = $(id);
    c.classList.add('pulse');
    clearTimeout(flashCards[id]);
    flashCards[id] = setTimeout(() => c.classList.remove('pulse'), 1800);
  }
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
  let body;
  if (c.parsed) {
    body = el('pre', null, JSON.stringify(c.parsed, null, 2));
  } else {
    body = el('pre', 'err', `${c.error || 'invalid'}\n${c.json || ''}`);
  }
  li.append(body);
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
  'Turn off the kitchen lights', 'Make the bedroom lights blue', 'Dim the living room lights',
  'Set the heat to 23', 'Pasta timer, 10 minutes', 'Wake me up at 7 tomorrow',
  'Remind me to call mom in 20 minutes', 'Play the beatles', 'Turn the volume up',
  'Will it rain tomorrow in Izmir?', 'Set an alarm', 'Cancel all timers', 'Tell me a joke',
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

// ------------------------------------------------------------ döngü
const clock = new THREE.Clock();
let lastSec = -1;
function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.1), t = clock.elapsedTime;
  const k = 1 - Math.exp(-dt * 6);
  for (const r3 of Object.values(room3d)) {
    r3.cur.b += (r3.tgt.b - r3.cur.b) * k;
    r3.cur.color.lerp(r3.tgt.color, k);
    const b = r3.cur.b;
    r3.light.intensity = 9 * b;
    r3.light.color.copy(r3.cur.color);
    r3.bulbMat.emissive.copy(r3.cur.color);
    r3.bulbMat.emissiveIntensity = b > 0.01 ? 0.4 + 1.6 * b : 0;
    r3.glow.material.color.copy(r3.cur.color);
    r3.glow.material.opacity = 0.28 * b;
    if (r3.flash > 0) {
      r3.flash = Math.max(0, r3.flash - dt / 1.6);
      const p = r3.flash * (0.6 + 0.4 * Math.sin(t * 14));
      r3.floorMat.emissive.setRGB(1.0 * p * 0.55, 0.7 * p * 0.55, 0.28 * p * 0.55);
    } else {
      r3.floorMat.emissive.setRGB(0, 0, 0);
    }
  }
  // hoparlör ekolayzırı
  const playing = state && state.media.status === 'playing';
  eqBars.forEach((b, i) => {
    const target = playing ? 0.15 + 0.5 * Math.abs(Math.sin(t * (5 + i * 1.7) + i)) : 0.05;
    b.scale.y += (target - b.scale.y) * k * 2;
    b.position.y = 1.1 + b.scale.y / 2;
  });
  cone.scale.setScalar(playing ? 1 + 0.08 * Math.sin(t * 18) : 1);
  // alarm saati ve fırın ekranı
  const ring = ringingOn && Math.sin(t * 10) > 0;
  clockMat.emissive.set(ring ? 0xff3030 : (state && state.alarms.length ? 0x40e0ff : 0x204050));
  ovenMat.emissiveIntensity = state && state.timers.length ? 0.6 + 0.4 * Math.sin(t * 4) : 0;
  controls.update();
  renderer.render(scene, camera);
  labelRenderer.render(scene, camera);
  // saniyede bir: saat, sayaçlar
  const sec = Math.floor(nowServer() / 1000);
  if (sec !== lastSec) {
    lastSec = sec;
    $('clock').textContent = new Date(nowServer()).toLocaleTimeString([], { hour12: false });
    tickTimers();
  }
}

loadHistory().then(connect);
animate();
