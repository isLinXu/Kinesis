/**
 * Multi-Terrain & Real-World Embodied 3D Environments for Kinesis Studio.
 *
 * All heightfield formulas match `rua/terrains.py` verbatim so Unitree Go2's
 * 4 rubber paws and Microduck's yellow soles contact every step, 15-deg ramp,
 * rocky ridge, speed bump, and park stone with millimeter precision!
 */

import * as THREE from '/vendor/three.module.min.js';

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function smoothstep(e0, e1, x) {
  const t = clamp((x - e0) / Math.max(1e-6, e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

// Identical constants to rua/terrains.py
const ROUGH_ROCK_MOUNDS = [
  [0.65, 0.35, 0.145, 0.42],
  [1.18, -0.58, 0.165, 0.48],
  [-0.22, -0.92, 0.125, 0.38],
  [0.15, 1.08, 0.135, 0.44],
  [1.55, 0.62, 0.155, 0.46],
];

const PARK_STEPPING_STONES = [
  [-0.85, -0.18, 0.22, 0.17],
  [-0.25, -0.05, 0.23, 0.18],
  [0.35, 0.12, 0.22, 0.18],
  [0.95, 0.22, 0.24, 0.18],
  [1.52, 0.15, 0.22, 0.17],
];

export function evalRoughHeight(x, y) {
  const r = Math.hypot(x, y);
  const fade = 1.0 - smoothstep(2.2, 2.9, r);
  let h =
    0.068 * Math.sin(1.25 * x + 0.35) * Math.cos(1.10 * y - 0.25) +
    0.036 * Math.sin(2.35 * x - 1.65 * y) +
    0.022 * Math.cos(3.0 * y + 0.7);
  for (const [cx, cy, mh, mr] of ROUGH_ROCK_MOUNDS) {
    const d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
    h += mh * Math.exp(-d2 / (mr * mr));
  }
  return Math.max(-0.02, h * fade);
}

export function evalParkHeight(x, y) {
  const r = Math.hypot(x, y);
  const fade = 1.0 - smoothstep(2.3, 3.0, r);
  return (
    (0.055 * Math.sin(0.85 * x + 0.2) * Math.cos(0.75 * y - 0.15) +
      0.022 * Math.cos(1.55 * x + 1.05 * y)) *
    fade
  );
}

export function evalTerrainHeight(envId, x, y, channel = 'quadruped') {
  if (envId === 'optical_lab' || envId === 'home_kitchen') {
    return channel === 'desktop_robot' ? 0.0 : -0.74;
  }
  if (envId === 'outdoor_stairs_ramp') {
    if (y >= -0.62 && y <= 0.62) {
      if (x >= 0.30 && x < 0.62) return 0.08;
      if (x >= 0.62 && x < 0.94) return 0.16;
      if (x >= 0.94 && x < 1.26) return 0.24;
      if (x >= 1.26 && x <= 2.12) return 0.32;
    }
    if (y >= -1.62 && y <= -0.68) {
      if (x >= 0.10 && x <= 1.26) return 0.32 * clamp((x - 0.10) / (1.26 - 0.10), 0, 1);
      if (x > 1.26 && x <= 2.12) return 0.32;
    }
    if (y >= -1.62 && y <= 0.62 && x >= 1.26 && x <= 2.12) return 0.32;
    return 0.0;
  }
  if (envId === 'rough_rocks_gravel') return evalRoughHeight(x, y);
  if (envId === 'warehouse_logistics') {
    if (Math.abs(x - 0.55) < 0.16 && Math.abs(y) < 1.35) {
      const u = Math.abs(x - 0.55) / 0.16;
      return 0.036 * (1.0 - u * u);
    }
    return 0.0;
  }
  if (envId === 'park_grass_lawn') {
    const h = evalParkHeight(x, y);
    for (const [cx, cy, rx, ry] of PARK_STEPPING_STONES) {
      if (((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0) return h + 0.024;
    }
    return h;
  }
  return 0.0;
}

// ------------------------------------------------------------------
// Procedural High-Res PBR Canvas Textures
// ------------------------------------------------------------------

function makeConcreteTexture() {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#8b929a';
  ctx.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 6500; i++) {
    const v = 115 + Math.floor(Math.random() * 55);
    ctx.fillStyle = `rgba(${v},${v + 2},${v + 5},0.16)`;
    ctx.fillRect(Math.random() * 512, Math.random() * 512, 2 + Math.random() * 3, 2 + Math.random() * 3);
  }
  // Expansion joint grid lines
  ctx.strokeStyle = 'rgba(45, 52, 62, 0.38)';
  ctx.lineWidth = 3;
  ctx.strokeRect(1.5, 1.5, 509, 509);
  ctx.beginPath();
  ctx.moveTo(256, 0); ctx.lineTo(256, 512);
  ctx.moveTo(0, 256); ctx.lineTo(512, 256);
  ctx.stroke();
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(6, 6);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeGravelRockTexture() {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#8d7a65';
  ctx.fillRect(0, 0, 512, 512);
  const cols = ['#75634e', '#a39179', '#625547', '#b5a288', '#524940'];
  for (let i = 0; i < 9000; i++) {
    ctx.fillStyle = cols[i % cols.length];
    ctx.globalAlpha = 0.25 + Math.random() * 0.45;
    const r = 1 + Math.random() * 3.8;
    ctx.beginPath();
    ctx.arc(Math.random() * 512, Math.random() * 512, r, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1.0;
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(7, 7);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeWarehouseFloorTexture() {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#3b434e';
  ctx.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 4000; i++) {
    const v = 48 + Math.floor(Math.random() * 32);
    ctx.fillStyle = `rgba(${v},${v + 5},${v + 12},0.18)`;
    ctx.fillRect(Math.random() * 512, Math.random() * 512, 3, 3);
  }
  // Subtle concrete tile seams
  ctx.strokeStyle = 'rgba(20, 26, 34, 0.35)';
  ctx.lineWidth = 2;
  ctx.strokeRect(1, 1, 510, 510);
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(6, 6);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeHazardStripeTexture() {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 64;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#eab308';
  ctx.fillRect(0, 0, 256, 64);
  ctx.fillStyle = '#18181b';
  for (let x = -64; x < 320; x += 36) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x + 18, 0);
    ctx.lineTo(x - 10, 64);
    ctx.lineTo(x - 28, 64);
    ctx.closePath();
    ctx.fill();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(8, 1);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeGrassTexture() {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#3f7d3a';
  ctx.fillRect(0, 0, 512, 512);
  const blades = ['#2f682c', '#4c8e42', '#5ea14c', '#366f32', '#6baa54'];
  for (let i = 0; i < 12000; i++) {
    ctx.strokeStyle = blades[i % blades.length];
    ctx.globalAlpha = 0.45;
    ctx.lineWidth = 1.3;
    const x = Math.random() * 512;
    const y = Math.random() * 512;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x + (Math.random() - 0.5) * 5, y - 4 - Math.random() * 7);
    ctx.stroke();
  }
  ctx.globalAlpha = 1.0;
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(8, 8);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeHardwoodTexture() {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#8b5e3c';
  ctx.fillRect(0, 0, 512, 512);
  for (let row = 0; row < 8; row++) {
    const y = row * 64;
    const shade = 128 + ((row * 17) % 28);
    ctx.fillStyle = `rgb(${shade + 12}, ${Math.floor(shade * 0.72)}, ${Math.floor(shade * 0.46)})`;
    ctx.fillRect(0, y, 512, 62);
    ctx.fillStyle = 'rgba(40, 22, 10, 0.35)';
    ctx.fillRect(0, y + 62, 512, 2);
    const seam = ((row * 173) % 420) + 40;
    ctx.fillRect(seam, y, 2, 64);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(5, 5);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

// ------------------------------------------------------------------
// Build All 6 Real-World 3D Environments (Native Z-up inside world!)
// ------------------------------------------------------------------

export function buildTerrainArenas(world) {
  const arenas = {};
  const concreteTex = makeConcreteTexture();
  const gravelTex = makeGravelRockTexture();
  const warehouseTex = makeWarehouseFloorTexture();
  const hazardTex = makeHazardStripeTexture();
  const grassTex = makeGrassTexture();
  const hardwoodTex = makeHardwoodTexture();

  // ── 1. Outdoor Concrete Stairs & 15-deg Ramp Parkour ──────────────
  const stairsGroup = new THREE.Group();
  stairsGroup.visible = false;

  const courtMat = new THREE.MeshStandardMaterial({ map: concreteTex, roughness: 0.84, metalness: 0.04 });
  const court = new THREE.Mesh(new THREE.PlaneGeometry(16, 16), courtMat);
  court.receiveShadow = true;
  stairsGroup.add(court);

  const stepMat = new THREE.MeshStandardMaterial({ color: 0xa0a8b0, roughness: 0.78, metalness: 0.06 });
  const noseMat = new THREE.MeshStandardMaterial({ map: hazardTex, roughness: 0.55, metalness: 0.08 });

  // Exact 4 steps matching rua/terrains.py: y in [-0.62, 0.62]
  const steps = [
    [0.30, 0.62, 0.08],
    [0.62, 0.94, 0.16],
    [0.94, 1.26, 0.24],
    [1.26, 2.12, 0.32],
  ];
  for (const [x0, x1, h] of steps) {
    const w = x1 - x0;
    const box = new THREE.Mesh(new THREE.BoxGeometry(w, 1.24, h), stepMat);
    box.position.set((x0 + x1) * 0.5, 0.0, h * 0.5);
    box.castShadow = true;
    box.receiveShadow = true;
    stairsGroup.add(box);
    // Yellow/black safety tread edge strip along riser front
    const nose = new THREE.Mesh(new THREE.BoxGeometry(0.028, 1.242, 0.008), noseMat);
    nose.position.set(x0 + 0.015, 0.0, h + 0.001);
    stairsGroup.add(nose);
  }

  // Upper deck bridge connecting stairs (y=[-0.62,0.62]) to ramp (y=[-1.62,-0.68])
  const bridge = new THREE.Mesh(new THREE.BoxGeometry(0.86, 1.00, 0.32), stepMat);
  bridge.position.set(1.69, -1.12, 0.16);
  bridge.castShadow = true;
  bridge.receiveShadow = true;
  stairsGroup.add(bridge);

  // Exact 15-deg concrete wedge ramp: x in [0.10, 1.26], y in [-1.62, -0.68], h: 0 -> 0.32m
  const rampShape = new THREE.Shape();
  rampShape.moveTo(0.10, 0.0);
  rampShape.lineTo(1.26, 0.0);
  rampShape.lineTo(1.26, 0.32);
  rampShape.closePath();
  const rampGeo = new THREE.ExtrudeGeometry(rampShape, { depth: 0.94, bevelEnabled: false });
  // ExtrudeGeometry extrudes along +Z from XY shape; rotate X=+90deg so shape(x,y)->(x,z) and extrude->-Y
  rampGeo.rotateX(Math.PI / 2);
  const rampMat = new THREE.MeshStandardMaterial({ color: 0x949da6, roughness: 0.72, metalness: 0.08 });
  const rampMesh = new THREE.Mesh(rampGeo, rampMat);
  rampMesh.position.set(0, -0.68, 0);
  rampMesh.castShadow = true;
  rampMesh.receiveShadow = true;
  stairsGroup.add(rampMesh);

  // Brushed stainless steel safety guardrails around the upper deck back/side
  const railMat = new THREE.MeshStandardMaterial({ color: 0xcbd5e1, roughness: 0.28, metalness: 0.82 });
  for (const [px, py] of [[2.08, 0.56], [2.08, -0.50], [2.08, -1.56], [1.30, 0.56]]) {
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.015, 0.55, 12), railMat);
    post.rotation.x = Math.PI / 2;
    post.position.set(px, py, 0.32 + 0.275);
    post.castShadow = true;
    stairsGroup.add(post);
  }
  const backBar = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.014, 2.16, 12), railMat);
  backBar.position.set(2.08, -0.50, 0.85);
  stairsGroup.add(backBar);
  const sideBar = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.014, 0.82, 12), railMat);
  sideBar.rotation.z = Math.PI / 2;
  sideBar.position.set(1.69, 0.56, 0.85);
  stairsGroup.add(sideBar);

  // Orange traffic cones marking test track boundaries
  const coneMat = new THREE.MeshStandardMaterial({ color: 0xf97316, roughness: 0.42 });
  const coneBaseMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.7 });
  for (const [cx, cy] of [[-1.6, 1.5], [1.8, 1.5], [-1.6, -1.85], [0.0, -1.85]]) {
    const base = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.18, 0.025), coneBaseMat);
    base.position.set(cx, cy, 0.012);
    const cone = new THREE.Mesh(new THREE.ConeGeometry(0.068, 0.28, 16), coneMat);
    cone.rotation.x = Math.PI / 2;
    cone.position.set(cx, cy, 0.155);
    cone.castShadow = true;
    stairsGroup.add(base, cone);
  }

  world.add(stairsGroup);
  arenas.outdoor_stairs_ramp = stairsGroup;

  // ── 2. Off-Road Rough Rocks & Gravel Heightfield ──────────────────
  const roughGroup = new THREE.Group();
  roughGroup.visible = false;

  const roughGeo = new THREE.PlaneGeometry(7.2, 7.2, 110, 110);
  const rPos = roughGeo.attributes.position;
  const rCols = new Float32Array(rPos.count * 3);
  for (let i = 0; i < rPos.count; i++) {
    const vx = rPos.getX(i);
    const vy = rPos.getY(i);
    const vz = evalRoughHeight(vx, vy);
    rPos.setZ(i, vz);
    // Subtle height-based tonal variation (darker gravel valleys, warm sandy rock peaks)
    const shade = clamp(0.76 + vz * 1.45, 0.62, 1.08);
    rCols[i * 3 + 0] = shade * 1.04;
    rCols[i * 3 + 1] = shade * 0.99;
    rCols[i * 3 + 2] = shade * 0.92;
  }
  roughGeo.setAttribute('color', new THREE.BufferAttribute(rCols, 3));
  roughGeo.computeVertexNormals();
  const roughMesh = new THREE.Mesh(
    roughGeo,
    new THREE.MeshStandardMaterial({
      map: gravelTex,
      vertexColors: true,
      roughness: 0.92,
      metalness: 0.03,
    })
  );
  roughMesh.receiveShadow = true;
  roughMesh.castShadow = true;
  roughGroup.add(roughMesh);

  // Outer flat desert ground skirt
  const skirt = new THREE.Mesh(
    new THREE.PlaneGeometry(22, 22),
    new THREE.MeshStandardMaterial({ color: 0x7c6c58, roughness: 0.95 })
  );
  skirt.position.z = -0.025;
  skirt.receiveShadow = true;
  roughGroup.add(skirt);

  // Decorative perimeter boulders outside the walking bounds
  const rockMat = new THREE.MeshStandardMaterial({ color: 0x6f6860, roughness: 0.88, flatShading: true });
  const outerRocks = [
    [-2.5, 1.9, 0.34], [2.45, 1.85, 0.42], [2.6, -1.75, 0.38], [-2.55, -1.6, 0.30],
    [0.4, 2.55, 0.36], [-1.2, 2.45, 0.28], [0.8, -2.5, 0.35],
  ];
  for (const [rx, ry, rad] of outerRocks) {
    const b = new THREE.Mesh(new THREE.DodecahedronGeometry(rad, 1), rockMat);
    b.scale.set(1.25, 1.0, 0.62);
    b.position.set(rx, ry, rad * 0.32);
    b.rotation.set(rx, ry, rx + ry);
    b.castShadow = true;
    b.receiveShadow = true;
    roughGroup.add(b);
  }

  world.add(roughGroup);
  arenas.rough_rocks_gravel = roughGroup;

  // ── 3. Industrial Logistics Warehouse ─────────────────────────────
  const whGroup = new THREE.Group();
  whGroup.visible = false;

  const whFloor = new THREE.Mesh(
    new THREE.PlaneGeometry(18, 18),
    new THREE.MeshStandardMaterial({ map: warehouseTex, roughness: 0.44, metalness: 0.16 })
  );
  whFloor.receiveShadow = true;
  whGroup.add(whFloor);

  // Painted yellow safety inspection lane lines
  const lineMat = new THREE.MeshStandardMaterial({ color: 0xfacc15, roughness: 0.55 });
  for (const ly of [-1.28, 1.28]) {
    const lane = new THREE.Mesh(new THREE.PlaneGeometry(5.2, 0.075), lineMat);
    lane.position.set(0.0, ly, 0.002);
    whGroup.add(lane);
  }

  // Real molded rubber cable speed bump at x=0.55 matching rua/terrains.py!
  const bumpGeo = new THREE.BoxGeometry(0.32, 2.65, 0.036, 12, 1, 1);
  const bPos = bumpGeo.attributes.position;
  for (let i = 0; i < bPos.count; i++) {
    if (bPos.getZ(i) > 0) {
      const u = Math.abs(bPos.getX(i)) / 0.16;
      bPos.setZ(i, 0.036 * (1.0 - u * u) - 0.018);
    }
  }
  bumpGeo.computeVertexNormals();
  const bump = new THREE.Mesh(bumpGeo, new THREE.MeshStandardMaterial({ map: hazardTex, roughness: 0.62 }));
  bump.position.set(0.55, 0.0, 0.018);
  bump.castShadow = true;
  bump.receiveShadow = true;
  whGroup.add(bump);

  // Heavy-duty Industrial Steel Pallet Racks + Cardboard Cargo Cartons
  const rackBlue = new THREE.MeshStandardMaterial({ color: 0x1d4ed8, roughness: 0.42, metalness: 0.68 });
  const beamOrange = new THREE.MeshStandardMaterial({ color: 0xea580c, roughness: 0.38, metalness: 0.48 });
  const cartonMat = new THREE.MeshStandardMaterial({ color: 0xc2935e, roughness: 0.82 });
  const palletMat = new THREE.MeshStandardMaterial({ color: 0x9c7244, roughness: 0.88 });

  const buildPalletRack = (cx, cy) => {
    const g = new THREE.Group();
    g.position.set(cx, cy, 0);
    for (const ux of [-0.68, 0.68]) {
      for (const uy of [-0.32, 0.32]) {
        const up = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.06, 1.95), rackBlue);
        up.position.set(ux, uy, 0.975);
        up.castShadow = true;
        g.add(up);
      }
    }
    for (const bz of [0.12, 0.92, 1.72]) {
      for (const by of [-0.32, 0.32]) {
        const bm = new THREE.Mesh(new THREE.BoxGeometry(1.42, 0.05, 0.08), beamOrange);
        bm.position.set(0, by, bz);
        bm.castShadow = true;
        g.add(bm);
      }
      // Pallet + cargo boxes on lower 2 shelves
      if (bz < 1.5) {
        const pal = new THREE.Mesh(new THREE.BoxGeometry(1.25, 0.62, 0.06), palletMat);
        pal.position.set(0, 0, bz + 0.05);
        pal.castShadow = true;
        pal.receiveShadow = true;
        g.add(pal);
        const box1 = new THREE.Mesh(new THREE.BoxGeometry(0.48, 0.46, 0.44), cartonMat);
        box1.position.set(-0.32, 0, bz + 0.30);
        box1.castShadow = true;
        const box2 = new THREE.Mesh(new THREE.BoxGeometry(0.52, 0.48, 0.54), cartonMat);
        box2.position.set(0.28, 0.02, bz + 0.35);
        box2.castShadow = true;
        g.add(box1, box2);
      }
    }
    whGroup.add(g);
  };
  buildPalletRack(0.95, 1.72);
  buildPalletRack(-0.85, 1.72);

  // Stacked cargo pallet dock on south side
  const dockPal = new THREE.Mesh(new THREE.BoxGeometry(0.95, 0.78, 0.08), palletMat);
  dockPal.position.set(1.35, -1.62, 0.04);
  dockPal.castShadow = true;
  const crate1 = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.42, 0.42), cartonMat);
  crate1.position.set(1.18, -1.60, 0.29);
  crate1.castShadow = true;
  const crate2 = new THREE.Mesh(new THREE.BoxGeometry(0.38, 0.38, 0.36), cartonMat);
  crate2.position.set(1.56, -1.58, 0.26);
  crate2.castShadow = true;
  whGroup.add(dockPal, crate1, crate2);

  world.add(whGroup);
  arenas.warehouse_logistics = whGroup;

  // ── 4. Sunlit Urban Park Grass Lawn & Stepping Stones ─────────────
  const parkGroup = new THREE.Group();
  parkGroup.visible = false;

  const parkGeo = new THREE.PlaneGeometry(7.6, 7.6, 100, 100);
  const pPos = parkGeo.attributes.position;
  for (let i = 0; i < pPos.count; i++) {
    pPos.setZ(i, evalParkHeight(pPos.getX(i), pPos.getY(i)));
  }
  parkGeo.computeVertexNormals();
  const parkMesh = new THREE.Mesh(
    parkGeo,
    new THREE.MeshStandardMaterial({ map: grassTex, roughness: 0.90, metalness: 0.0 })
  );
  parkMesh.receiveShadow = true;
  parkGroup.add(parkMesh);

  const grassSkirt = new THREE.Mesh(
    new THREE.PlaneGeometry(24, 24),
    new THREE.MeshStandardMaterial({ color: 0x3b7635, roughness: 0.94 })
  );
  grassSkirt.position.z = -0.025;
  grassSkirt.receiveShadow = true;
  parkGroup.add(grassSkirt);

  // Natural flat slate stepping stones matching PARK_STEPPING_STONES!
  const stoneMat = new THREE.MeshStandardMaterial({ color: 0x9ca3af, roughness: 0.78, metalness: 0.05 });
  for (const [sx, sy, rx, ry] of PARK_STEPPING_STONES) {
    const gz = evalParkHeight(sx, sy);
    const slab = new THREE.Mesh(new THREE.CylinderGeometry(1.0, 1.05, 0.044, 18), stoneMat);
    slab.rotation.x = Math.PI / 2;
    slab.scale.set(rx, 1.0, ry);
    slab.position.set(sx, sy, gz + 0.003);
    slab.castShadow = true;
    slab.receiveShadow = true;
    parkGroup.add(slab);
  }

  // Timber Park Bench & Trail Bollards off to the side
  const timberMat = new THREE.MeshStandardMaterial({ color: 0x8d5b34, roughness: 0.78 });
  const ironMat = new THREE.MeshStandardMaterial({ color: 0x27272a, roughness: 0.5, metalness: 0.7 });
  const bench = new THREE.Group();
  const bz = evalParkHeight(0.3, 1.88);
  bench.position.set(0.3, 1.88, bz);
  const seat = new THREE.Mesh(new THREE.BoxGeometry(1.35, 0.42, 0.055), timberMat);
  seat.position.set(0, 0, 0.42);
  seat.castShadow = true;
  const back = new THREE.Mesh(new THREE.BoxGeometry(1.35, 0.05, 0.34), timberMat);
  back.position.set(0, 0.19, 0.66);
  back.rotation.x = -0.18;
  back.castShadow = true;
  for (const lx of [-0.55, 0.55]) {
    const leg = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.38, 0.42), ironMat);
    leg.position.set(lx, 0, 0.21);
    leg.castShadow = true;
    bench.add(leg);
  }
  bench.add(seat, back);
  parkGroup.add(bench);

  world.add(parkGroup);
  arenas.park_grass_lawn = parkGroup;

  // ── 5. Home Kitchen / Living Room Rug + Hardwood Floor Add-on ─────
  const homeAddon = new THREE.Group();
  homeAddon.visible = false;
  const rug = new THREE.Mesh(
    new THREE.BoxGeometry(1.45, 1.65, 0.008),
    new THREE.MeshStandardMaterial({ color: 0x6b7280, roughness: 0.95 })
  );
  rug.position.set(1.06, -0.22, -0.736);
  rug.receiveShadow = true;
  const rugBorder = new THREE.Mesh(
    new THREE.BoxGeometry(1.32, 1.52, 0.010),
    new THREE.MeshStandardMaterial({ color: 0xd6cfc2, roughness: 0.92 })
  );
  rugBorder.position.set(1.06, -0.22, -0.735);
  rugBorder.receiveShadow = true;
  homeAddon.add(rug, rugBorder);
  world.add(homeAddon);
  arenas.home_kitchen_addon = homeAddon;

  return { arenas, textures: { hardwoodTex, concreteTex, warehouseTex } };
}
