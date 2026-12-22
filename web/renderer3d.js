/**
 * Kinesis Photorealistic WebGL2 PBR Renderer
 * - Loads official 7-DOF Franka Emika Panda CAD meshes (134,888 triangles) from mujoco_menagerie
 * - Exact panda.xml kinematic hierarchy synchronized with backend 7-DOF IK
 * - True Sim2Real Synchronized Dual-View Cameras:
 *     CAM-0: Exo / Third-Person ZED 2i (DROID / LIBERO AgentView)
 *     CAM-1: Wrist / Eye-in-Hand RealSense D435i bolted directly to Franka Hand flange
 * - Live Sim2Real Visual Modality switcher: RGB / GPU Depth Map / JEPA Attention + Sensor Noise
 * - Live Sim2Real Domain Randomization: Optical Breadboard Lab / Warm Oak Kitchen / Industrial Steel
 * - Interactive 3D Raycast object dragging (live physical disturbance) + Volumetric JEPA CEM Rollouts
 */

import * as THREE from '/vendor/three.module.min.js';
import { OrbitControls } from '/vendor/OrbitControls.js';
import { RoomEnvironment } from '/vendor/RoomEnvironment.js';
import { RGBELoader } from '/vendor/RGBELoader.js';
import { buildTerrainArenas, evalTerrainHeight } from '/terrains3d.js';

// Exact panda.xml static joint chain transforms (pos, quat [w, x, y, z])
const FRANKA_CHAIN = [
  { name: 'link1', pos: [0, 0, 0.333], quat: [1, 0, 0, 0] },
  { name: 'link2', pos: [0, 0, 0], quat: [1, -1, 0, 0] },
  { name: 'link3', pos: [0, -0.316, 0], quat: [1, 1, 0, 0] },
  { name: 'link4', pos: [0.0825, 0, 0], quat: [1, 1, 0, 0] },
  { name: 'link5', pos: [-0.0825, 0.384, 0], quat: [1, -1, 0, 0] },
  { name: 'link6', pos: [0, 0, 0], quat: [1, 1, 0, 0] },
  { name: 'link7', pos: [0.088, 0, 0], quat: [1, 1, 0, 0] },
];

function setQuatWXYZ(obj, w, x, y, z) {
  obj.quaternion.set(x, y, z, w).normalize();
}

// ------------------------------------------------------------------
// Procedural High-Res PBR Textures (zero external image files!)
// ------------------------------------------------------------------
function createOpticalBreadboardTextures() {
  const size = 1024;
  const colCanvas = document.createElement('canvas');
  colCanvas.width = size;
  colCanvas.height = size;
  const cctx = colCanvas.getContext('2d');

  // Dark anodized brushed aluminum base
  cctx.fillStyle = '#232830';
  cctx.fillRect(0, 0, size, size);

  // Subtle horizontal metallic brushing lines
  for (let y = 0; y < size; y += 2) {
    const v = 33 + Math.floor(Math.random() * 7);
    cctx.fillStyle = `rgb(${v},${v + 4},${v + 10})`;
    cctx.fillRect(0, y, size, 1);
  }

  // Roughness map canvas
  const rghCanvas = document.createElement('canvas');
  rghCanvas.width = size;
  rghCanvas.height = size;
  const rctx = rghCanvas.getContext('2d');
  rctx.fillStyle = '#666666';
  rctx.fillRect(0, 0, size, size);

  // Thorlabs M6 25mm tapped hole grid
  const step = 32;
  for (let gx = step / 2; gx < size; gx += step) {
    for (let gy = step / 2; gy < size; gy += step) {
      // Chamfered steel ring
      cctx.fillStyle = '#3d4552';
      cctx.beginPath();
      cctx.arc(gx, gy, 4.3, 0, Math.PI * 2);
      cctx.fill();
      // Dark tapped inner bore
      cctx.fillStyle = '#0d1015';
      cctx.beginPath();
      cctx.arc(gx, gy, 2.8, 0, Math.PI * 2);
      cctx.fill();

      rctx.fillStyle = '#e0e0e0';
      rctx.beginPath();
      rctx.arc(gx, gy, 3.0, 0, Math.PI * 2);
      rctx.fill();
    }
  }

  // Fine metric calibration lines every 4 holes (10cm)
  cctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
  cctx.lineWidth = 1.5;
  for (let g = 0; g <= size; g += step * 4) {
    cctx.beginPath(); cctx.moveTo(g, 0); cctx.lineTo(g, size); cctx.stroke();
    cctx.beginPath(); cctx.moveTo(0, g); cctx.lineTo(size, g); cctx.stroke();
  }

  const map = new THREE.CanvasTexture(colCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(2, 1.4);
  map.anisotropy = 8;

  const roughnessMap = new THREE.CanvasTexture(rghCanvas);
  roughnessMap.wrapS = roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.repeat.set(2, 1.4);
  return { map, roughnessMap };
}

function createOakWoodTexture() {
  const size = 1024;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');

  ctx.fillStyle = '#b98d5e';
  ctx.fillRect(0, 0, size, size);

  // Butcher-block oak planks with realistic grain streaks
  const planks = 8;
  const ph = size / planks;
  for (let p = 0; p < planks; p++) {
    const y0 = p * ph;
    const toneShift = (p % 3 - 1) * 10;
    ctx.fillStyle = `rgb(${178 + toneShift}, ${134 + toneShift}, ${92 + Math.floor(toneShift * 0.7)})`;
    ctx.fillRect(0, y0, size, ph);

    for (let i = 0; i < 65; i++) {
      const gy = y0 + Math.random() * ph;
      const alpha = 0.05 + Math.random() * 0.11;
      ctx.strokeStyle = Math.random() > 0.4 ? `rgba(92,56,28,${alpha})` : `rgba(232,200,158,${alpha * 0.7})`;
      ctx.lineWidth = 1 + Math.random() * 2.4;
      ctx.beginPath();
      ctx.moveTo(0, gy);
      for (let x = 0; x <= size; x += 64) {
        ctx.lineTo(x, gy + Math.sin(x * 0.012 + i) * 3.5);
      }
      ctx.stroke();
    }
    // Plank seam
    ctx.fillStyle = 'rgba(72,44,20,0.35)';
    ctx.fillRect(0, y0, size, 1.5);
  }

  const map = new THREE.CanvasTexture(c);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.anisotropy = 8;
  return map;
}

function createBrushedSteelTexture() {
  const size = 512;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#8b949e';
  ctx.fillRect(0, 0, size, size);
  for (let y = 0; y < size; y++) {
    const v = 132 + Math.floor(Math.random() * 22);
    ctx.fillStyle = `rgb(${v},${v + 3},${v + 7})`;
    ctx.fillRect(0, y, size, 1);
  }
  // Caution border markings
  const map = new THREE.CanvasTexture(c);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(2, 1.5);
  return map;
}

function createAprilTagTexture() {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#1e40af';
  ctx.fillRect(0, 0, 128, 128);
  ctx.fillStyle = '#f8fafc';
  ctx.fillRect(14, 14, 100, 100);
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(22, 22, 84, 84);
  // 4x4 fiducial tag pattern (Tag36h11 style)
  const pat = [
    [1, 0, 1, 1],
    [0, 1, 0, 1],
    [1, 1, 0, 0],
    [0, 1, 1, 0],
  ];
  ctx.fillStyle = '#f8fafc';
  for (let r = 0; r < 4; r++) {
    for (let col = 0; col < 4; col++) {
      if (pat[r][col]) ctx.fillRect(30 + col * 17, 30 + r * 17, 17, 17);
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createAppleSkinTexture() {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext('2d');
  const grad = ctx.createLinearGradient(0, 0, 0, 256);
  grad.addColorStop(0, '#c2410c');
  grad.addColorStop(0.35, '#ea580c');
  grad.addColorStop(0.75, '#dc2626');
  grad.addColorStop(1, '#991b1b');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 256, 256);
  for (let i = 0; i < 420; i++) {
    ctx.fillStyle = Math.random() > 0.45 ? 'rgba(254,215,170,0.22)' : 'rgba(124,45,18,0.18)';
    ctx.beginPath();
    ctx.arc(Math.random() * 256, Math.random() * 256, 1 + Math.random() * 2.2, 0, Math.PI * 2);
    ctx.fill();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createZoneLabelTexture(title, subtitle, accentHex) {
  const c = document.createElement('canvas');
  c.width = 320;
  c.height = 96;
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, 320, 96);
  ctx.fillStyle = 'rgba(10, 15, 28, 0.78)';
  ctx.fillRect(6, 6, 308, 84);
  ctx.strokeStyle = accentHex;
  ctx.lineWidth = 4;
  ctx.strokeRect(6, 6, 308, 84);
  ctx.fillStyle = '#f8fafc';
  ctx.font = '700 32px -apple-system, PingFang SC, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(title, 160, 48);
  ctx.fillStyle = accentHex;
  ctx.font = '600 18px ui-monospace, Menlo, monospace';
  ctx.fillText(subtitle, 160, 76);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

// ------------------------------------------------------------------
// Main Photorealistic 3D WebGL2 + Sim2Real Dual-View Engine
// ------------------------------------------------------------------
export class PhotorealEmbodiedRenderer {
  constructor(mainCanvas, exoCanvas, wristCanvas, onObjectDrag, reviewOnly = false) {
    this.mainCanvas = mainCanvas;
    this.exoCanvas = exoCanvas;
    this.wristCanvas = wristCanvas;
    this.onObjectDrag = onObjectDrag;

    this.state = null;
    this.domainProfile = 'optical_lab'; // 'optical_lab' | 'oak_kitchen' | 'industrial_cell'
    this.sim2realMode = 'rgb';          // 'rgb' | 'depth' | 'jepa_attn'
    this.sensorNoise = false;
    this.showFrustum = false;
    this.frankaLoaded = false;
    this.microduckLoaded = false;
    this.microduckColorway = 'classic';
    this.go2Loaded = false;
    this.activeEnvId = 'optical_lab';

    // Real physical video elements (Browser WebRTC webcam or backend OpenCV/RealSense MJPEG)
    this.externalMedia = { exo: null, wrist: null };
    this.realHeatmaps = { exo: null, wrist: null };
    this.realDetections = { exo: [], wrist: [] };

    this.teachMode = 'orbit'; // 'orbit' | 'sketch' | 'keyframe'
    this.teachPlane = 'xy';   // 'xy' (horizontal @ teachHeightZ) | 'xz' (vertical air-writing @ y=0.04)
    this.teachHeightZ = 0.24;
    this.teachDepthY = 0.04;
    this.teachWaypoints = [];
    this.selectedTeachIdx = -1;
    this.onTeachChange = null;
    this._sketchActive = false;
    this._sketchRawPts = [];
    this._draggingKfIdx = -1;
    this._dragMoved = false;
    this._dragPlane = new THREE.Plane();
    this._dragShiftVertical = false;
    this._teachPickMeshes = [];

    this._initRendererAndScene();
    if (!reviewOnly) this._loadStudioHDRIs();
    this._buildLabEnvironment();
    this._buildZones();
    this._buildProps();
    this._buildObstacleHand();
    this._buildJEPARolloutGroup();
    this._buildTeachGroup();
    this._buildCameras();
    this._initFrankaHierarchy();
    this._buildDexterousHand();
    this._initMicroduckHierarchy();
    if (reviewOnly) {
      // The Inspector owns redraws. Do not bind live object dragging or camera streams.
      this.controls.enableDamping = false;
      this.renderer.shadowMap.enabled = false;
      this.reviewReady = Promise.all([this._loadFrankaMeshes(), this._loadMicroduckMeshes()]);
      return;
    }
    this._initUnitreeGo2Hierarchy();
    this._loadFrankaMeshes();
    this._loadMicroduckMeshes();
    this._loadUnitreeGo2Meshes();

    this._bindInteractions();

    window.addEventListener('resize', () => this._resize());
    this._resize();
  }

  _initRendererAndScene() {
    this.renderer = new THREE.WebGLRenderer({
      canvas: this.mainCanvas,
      antialias: true,
      alpha: false,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#131924');
    this.scene.fog = new THREE.Fog('#131924', 3.6, 9.0);

    // Studio IBL fallback via RoomEnvironment, upgraded asynchronously by real CC0 HDRI maps!
    this.pmrem = new THREE.PMREMGenerator(this.renderer);
    this.pmrem.compileEquirectangularShader();
    this.envTexMain = this.pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.hdrEnvs = { lab: null, warm: null };
    this.scene.environment = this.envTexMain;
    this.scene.environmentIntensity = 0.85;
    this.scene.backgroundBlurriness = 0.42;
    this.scene.backgroundIntensity = 0.48;

    // Depth material override for Sim2Real RGB-D mode
    this.depthMaterial = new THREE.MeshDepthMaterial();

    // Z-up world container so ALL physics/panda.xml coords plug in 1:1 verbatim!
    // world(x, y, z) -> Three.js(x, z, -y)
    this.world = new THREE.Group();
    this.world.rotation.x = -Math.PI / 2;
    this.scene.add(this.world);

    // Lighting rig (calibrated physical lab softbox lighting)
    this.hemiLight = new THREE.HemisphereLight(0xeef6ff, 0x26211d, 0.48);
    this.scene.add(this.hemiLight);

    this.keyLight = new THREE.DirectionalLight(0xfff7ec, 2.35);
    this.keyLight.position.set(1.2, 2.35, -1.45);
    this.keyLight.castShadow = true;
    this.keyLight.shadow.mapSize.set(2048, 2048);
    this.keyLight.shadow.camera.near = 0.4;
    this.keyLight.shadow.camera.far = 6.0;
    this.keyLight.shadow.camera.left = -1.1;
    this.keyLight.shadow.camera.right = 1.1;
    this.keyLight.shadow.camera.top = 1.1;
    this.keyLight.shadow.camera.bottom = -1.1;
    this.keyLight.shadow.bias = -0.00035;
    this.keyLight.shadow.normalBias = 0.012;
    this.keyLight.shadow.radius = 3.2;
    this.scene.add(this.keyLight);

    this.fillLight = new THREE.DirectionalLight(0xc8deff, 0.75);
    this.fillLight.position.set(-1.5, 1.5, -0.9);
    this.scene.add(this.fillLight);

    this.rimLight = new THREE.DirectionalLight(0x93c5fd, 0.65);
    this.rimLight.position.set(0.0, 1.5, 1.6);
    this.scene.add(this.rimLight);
  }

  _loadStudioHDRIs() {
    const loader = new RGBELoader();
    loader.load('/assets/env/lab_studio.hdr', (hdrTex) => {
      hdrTex.mapping = THREE.EquirectangularReflectionMapping;
      const rt = this.pmrem.fromEquirectangular(hdrTex);
      hdrTex.dispose();
      this.hdrEnvs.lab = rt.texture;
      if (this.domainProfile !== 'oak_kitchen') {
        this.scene.environment = this.hdrEnvs.lab;
        this.scene.background = this.hdrEnvs.lab;
        this.scene.backgroundBlurriness = 0.36;
        this.scene.backgroundIntensity = 0.32;
        this.scene.environmentIntensity = 0.92;
      }
    });
    loader.load('/assets/env/warm_room.hdr', (hdrTex) => {
      hdrTex.mapping = THREE.EquirectangularReflectionMapping;
      const rt = this.pmrem.fromEquirectangular(hdrTex);
      hdrTex.dispose();
      this.hdrEnvs.warm = rt.texture;
      if (this.domainProfile === 'oak_kitchen') {
        this.scene.environment = this.hdrEnvs.warm;
        this.scene.background = this.hdrEnvs.warm;
      }
    });
  }

  _buildLabEnvironment() {
    this.tabletopLabGroup = new THREE.Group();
    this.world.add(this.tabletopLabGroup);

    this.texOptical = createOpticalBreadboardTextures();
    this.texOak = createOakWoodTexture();
    this.texSteel = createBrushedSteelTexture();

    // Main Workbench Top (1.28m x 1.04m x 0.055m), top face exactly at z = 0
    this.tableTopMat = new THREE.MeshStandardMaterial({
      map: this.texOptical.map,
      roughnessMap: this.texOptical.roughnessMap,
      roughness: 0.68,
      metalness: 0.28,
    });
    const tableGeo = new THREE.BoxGeometry(1.30, 1.06, 0.056);
    this.tableMesh = new THREE.Mesh(tableGeo, this.tableTopMat);
    this.tableMesh.position.set(0, -0.06, -0.028);
    this.tableMesh.receiveShadow = true;
    this.tableMesh.castShadow = true;
    this.tabletopLabGroup.add(this.tableMesh);

    // Extruded Aluminum Frame Trim around Workbench (80/20 T-slot profile feel)
    const frameMat = new THREE.MeshStandardMaterial({ color: 0x94a3b8, roughness: 0.35, metalness: 0.78 });
    const trimFront = new THREE.Mesh(new THREE.BoxGeometry(1.32, 0.018, 0.064), frameMat);
    trimFront.position.set(0, 0.475, -0.028);
    const trimBack = trimFront.clone();
    trimBack.position.set(0, -0.595, -0.028);
    const trimLeft = new THREE.Mesh(new THREE.BoxGeometry(0.018, 1.09, 0.064), frameMat);
    trimLeft.position.set(-0.655, -0.06, -0.028);
    const trimRight = trimLeft.clone();
    trimRight.position.set(0.655, -0.06, -0.028);
    this.tabletopLabGroup.add(trimFront, trimBack, trimLeft, trimRight);

    // Heavy Workbench Legs resting cleanly on z = -0.74 floor
    const legMat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.5, metalness: 0.65 });
    for (const lx of [-0.58, 0.58]) {
      for (const ly of [-0.52, 0.40]) {
        const leg = new THREE.Mesh(new THREE.BoxGeometry(0.055, 0.055, 0.685), legMat);
        leg.position.set(lx, ly, -0.398);
        leg.castShadow = true;
        this.tabletopLabGroup.add(leg);
      }
    }

    // Steel Franka Mounting Pedestal Plate with 4 M8 bolts at (0, -0.44, 0)
    const plateMat = new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.32, metalness: 0.85 });
    const plate = new THREE.Mesh(new THREE.CylinderGeometry(0.115, 0.125, 0.014, 36), plateMat);
    plate.rotation.x = Math.PI / 2;
    plate.position.set(0, -0.44, 0.005);
    plate.receiveShadow = true;
    plate.castShadow = true;
    this.tabletopLabGroup.add(plate);

    // Lab Studio Floor at exact z = -0.74 so Unitree Go2 walks flush beside the workbench!
    this.labFloorMat = new THREE.MeshStandardMaterial({ color: 0x161c26, roughness: 0.82, metalness: 0.08 });
    this.floorMesh = new THREE.Mesh(new THREE.PlaneGeometry(16, 16), this.labFloorMat);
    this.floorMesh.position.set(0, 0, -0.74);
    this.floorMesh.receiveShadow = true;
    this.tabletopLabGroup.add(this.floorMesh);

    const wallMat = new THREE.MeshStandardMaterial({ color: 0x1b2230, roughness: 0.90, metalness: 0.04 });
    this.backWall = new THREE.Mesh(new THREE.PlaneGeometry(12, 5), wallMat);
    this.backWall.rotation.x = -Math.PI / 2;
    this.backWall.position.set(0, -1.55, 1.3);
    this.backWall.receiveShadow = true;
    this.tabletopLabGroup.add(this.backWall);

    // Subtle 80/20 Aluminum Lab Safety Gantry Frame + Realistic Industrial E-Stop & Umbilical Cable!
    const gantryMat = new THREE.MeshStandardMaterial({ color: 0x64748b, roughness: 0.38, metalness: 0.78 });
    const postL = new THREE.Mesh(new THREE.BoxGeometry(0.045, 0.045, 1.78), gantryMat);
    postL.position.set(-0.74, -0.64, 0.15);
    const postR = postL.clone();
    postR.position.x = 0.74;
    const crossBar = new THREE.Mesh(new THREE.BoxGeometry(1.54, 0.045, 0.045), gantryMat);
    crossBar.position.set(0, -0.64, 1.04);
    this.tabletopLabGroup.add(postL, postR, crossBar);

    // Physical Franka Control Box & Industrial Yellow/Red Mushroom E-Stop Switch on Rear-Left Bench
    const ctrlBox = new THREE.Mesh(
      new THREE.BoxGeometry(0.18, 0.14, 0.072),
      new THREE.MeshStandardMaterial({ color: 0x1e242d, roughness: 0.45, metalness: 0.55 })
    );
    ctrlBox.position.set(-0.46, -0.45, 0.036);
    ctrlBox.castShadow = true;
    ctrlBox.receiveShadow = true;
    this.tabletopLabGroup.add(ctrlBox);

    const estopBox = new THREE.Mesh(
      new THREE.BoxGeometry(0.068, 0.068, 0.050),
      new THREE.MeshStandardMaterial({ color: 0xeab308, roughness: 0.35, metalness: 0.15 })
    );
    estopBox.position.set(-0.54, -0.28, 0.025);
    estopBox.castShadow = true;
    const estopStem = new THREE.Mesh(
      new THREE.CylinderGeometry(0.011, 0.011, 0.018, 16),
      new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.4, metalness: 0.6 })
    );
    estopStem.rotation.x = Math.PI / 2;
    estopStem.position.set(-0.54, -0.28, 0.056);
    this.estopMushroom = new THREE.Mesh(
      new THREE.CylinderGeometry(0.022, 0.019, 0.016, 24),
      new THREE.MeshPhysicalMaterial({ color: 0xdc2626, roughness: 0.22, clearcoat: 0.7 })
    );
    this.estopMushroom.rotation.x = Math.PI / 2;
    this.estopMushroom.position.set(-0.54, -0.28, 0.068);
    this.estopMushroom.castShadow = true;
    this.tabletopLabGroup.add(estopBox, estopStem, this.estopMushroom);

    // Smooth Curved Black Umbilical Power/Ethernet Cable from Franka Base -> Control Box
    const cableCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-0.08, -0.46, 0.055),
      new THREE.Vector3(-0.18, -0.53, 0.032),
      new THREE.Vector3(-0.29, -0.51, 0.016),
      new THREE.Vector3(-0.37, -0.46, 0.034),
    ]);
    const cableMesh = new THREE.Mesh(
      new THREE.TubeGeometry(cableCurve, 24, 0.011, 12, false),
      new THREE.MeshStandardMaterial({ color: 0x16191f, roughness: 0.62, metalness: 0.12 })
    );
    cableMesh.castShadow = true;
    this.tabletopLabGroup.add(cableMesh);

    // Build all 5 additional Multi-Terrain Real-World Arenas (Stairs/Ramp, Rocks, Warehouse, Park, Home Rug)
    const built = buildTerrainArenas(this.world);
    this.terrainArenas = built.arenas;
    this.terrainTextures = built.textures;

    // Hide solid backWall when real Studio HDRI background is active so natural studio reflections shine
    this.backWall.visible = false;

    // Physical Exo-Cam ZED 2i on Lab Tripod Mount (visible in Main view!)
    this.exoRigGroup = new THREE.Group();
    const tripodMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.45, metalness: 0.7 });
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.011, 0.014, 0.68, 16), tripodMat);
    pole.rotation.x = Math.PI / 2;
    pole.position.set(-0.72, 0.68, 0.28);
    this.exoRigGroup.add(pole);

    this.zedBody = new THREE.Group();
    this.zedBody.position.set(-0.72, 0.68, 0.64);
    const zedHousing = new THREE.Mesh(
      new THREE.BoxGeometry(0.145, 0.034, 0.032),
      new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.28, metalness: 0.55 })
    );
    const zedFace = new THREE.Mesh(
      new THREE.BoxGeometry(0.136, 0.026, 0.004),
      new THREE.MeshStandardMaterial({ color: 0x090d14, roughness: 0.12, metalness: 0.2 })
    );
    zedFace.position.set(0, 0, 0.017);
    const lensMat = new THREE.MeshStandardMaterial({ color: 0x0ea5e9, roughness: 0.05, metalness: 0.9, emissive: 0x0369a1, emissiveIntensity: 0.45 });
    const lensL = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, 0.006, 16), lensMat);
    lensL.rotation.x = Math.PI / 2;
    lensL.position.set(-0.045, 0, 0.019);
    const lensR = lensL.clone();
    lensR.position.set(0.045, 0, 0.019);
    this.zedBody.add(zedHousing, zedFace, lensL, lensR);
    this.exoRigGroup.add(this.zedBody);
    this.tabletopLabGroup.add(this.exoRigGroup);
  }

  _buildZones() {
    this.zoneGroup = new THREE.Group();
    this.tabletopLabGroup.add(this.zoneGroup);

    // 1. Tray A (0.33, 0.14) — Machined aluminum recessed tray with sky-blue trim
    const trayGroup = new THREE.Group();
    trayGroup.position.set(0.33, 0.14, 0);
    const trayBase = new THREE.Mesh(
      new THREE.BoxGeometry(0.21, 0.18, 0.006),
      new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.42, metalness: 0.45 })
    );
    trayBase.position.z = 0.003;
    trayBase.receiveShadow = true;
    const trayRimMat = new THREE.MeshStandardMaterial({ color: 0x38bdf8, roughness: 0.3, metalness: 0.5 });
    const rimN = new THREE.Mesh(new THREE.BoxGeometry(0.214, 0.008, 0.016), trayRimMat);
    rimN.position.set(0, 0.09, 0.008);
    const rimS = rimN.clone(); rimS.position.y = -0.09;
    const rimE = new THREE.Mesh(new THREE.BoxGeometry(0.008, 0.184, 0.016), trayRimMat);
    rimE.position.set(0.105, 0, 0.008);
    const rimW = rimE.clone(); rimW.position.x = -0.105;
    const traySign = new THREE.Mesh(
      new THREE.PlaneGeometry(0.11, 0.033),
      new THREE.MeshBasicMaterial({ map: createZoneLabelTexture('A区托盘', 'TRAY-A', '#38bdf8'), transparent: true })
    );
    traySign.position.set(0, 0.115, 0.003);
    traySign.rotation.z = Math.PI;
    trayGroup.add(trayBase, rimN, rimS, rimE, rimW, traySign);
    this.zoneGroup.add(trayGroup);

    // 2. Coaster B (0.33, -0.11) — Cork & brushed violet silicone beverage coaster
    const coasterGroup = new THREE.Group();
    coasterGroup.position.set(0.33, -0.11, 0);
    const cork = new THREE.Mesh(
      new THREE.CylinderGeometry(0.088, 0.092, 0.007, 48),
      new THREE.MeshStandardMaterial({ color: 0x9c7a54, roughness: 0.86, metalness: 0.04 })
    );
    cork.rotation.x = Math.PI / 2;
    cork.position.z = 0.0035;
    cork.receiveShadow = true;
    const coasterRing = new THREE.Mesh(
      new THREE.TorusGeometry(0.089, 0.0055, 16, 48),
      new THREE.MeshStandardMaterial({ color: 0xa855f7, roughness: 0.32, metalness: 0.35 })
    );
    coasterRing.position.z = 0.008;
    const coasterSign = new THREE.Mesh(
      new THREE.PlaneGeometry(0.11, 0.033),
      new THREE.MeshBasicMaterial({ map: createZoneLabelTexture('B区杯垫', 'COASTER-B', '#a855f7'), transparent: true })
    );
    coasterSign.position.set(0, -0.115, 0.003);
    coasterSign.rotation.z = Math.PI;
    coasterGroup.add(cork, coasterRing, coasterSign);
    this.zoneGroup.add(coasterGroup);

    // 3. Recycle Bin C (-0.35, -0.14) — Open-top green-rimmed receptacle
    const binGroup = new THREE.Group();
    binGroup.position.set(-0.35, -0.14, 0);
    const binWallMat = new THREE.MeshStandardMaterial({ color: 0x1b2b27, roughness: 0.5, metalness: 0.3 });
    const binRimMat = new THREE.MeshStandardMaterial({ color: 0x10b981, roughness: 0.32, metalness: 0.4 });
    const binBase = new THREE.Mesh(new THREE.BoxGeometry(0.185, 0.165, 0.007), binWallMat);
    binBase.position.z = 0.0035;
    binBase.receiveShadow = true;
    const bw1 = new THREE.Mesh(new THREE.BoxGeometry(0.19, 0.008, 0.038), binWallMat);
    bw1.position.set(0, 0.082, 0.019);
    const bw2 = bw1.clone(); bw2.position.y = -0.082;
    const bw3 = new THREE.Mesh(new THREE.BoxGeometry(0.008, 0.17, 0.038), binWallMat);
    bw3.position.set(0.092, 0, 0.019);
    const bw4 = bw3.clone(); bw4.position.x = -0.092;
    const br1 = new THREE.Mesh(new THREE.BoxGeometry(0.194, 0.01, 0.006), binRimMat);
    br1.position.set(0, 0.082, 0.04);
    const br2 = br1.clone(); br2.position.y = -0.082;
    const br3 = new THREE.Mesh(new THREE.BoxGeometry(0.01, 0.174, 0.006), binRimMat);
    br3.position.set(0.092, 0, 0.04);
    const br4 = br3.clone(); br4.position.x = -0.092;
    const binSign = new THREE.Mesh(
      new THREE.PlaneGeometry(0.115, 0.034),
      new THREE.MeshBasicMaterial({ map: createZoneLabelTexture('C区回收盒', 'RECYCLE-C', '#10b981'), transparent: true })
    );
    binSign.position.set(0, -0.115, 0.003);
    binSign.rotation.z = Math.PI;
    binGroup.add(binBase, bw1, bw2, bw3, bw4, br1, br2, br3, br4, binSign);
    this.zoneGroup.add(binGroup);
  }

  _buildProps() {
    this.objectMeshes = {};
    this.pickableMeshes = [];

    const registerProp = (oid, group) => {
      group.userData.objId = oid;
      group.traverse((child) => {
        if (child.isMesh) {
          child.castShadow = true;
          child.receiveShadow = true;
          child.userData.objId = oid;
          this.pickableMeshes.push(child);
        }
      });
      this.tabletopLabGroup.add(group);
      this.objectMeshes[oid] = group;
    };

    // 1. Red Glazed Ceramic Mug (hollow interior + dark coffee + C-handle)
    const mugGroup = new THREE.Group();
    const mugPts = [
      new THREE.Vector2(0.001, -0.044),
      new THREE.Vector2(0.036, -0.044),
      new THREE.Vector2(0.039, -0.038),
      new THREE.Vector2(0.040, 0.041),
      new THREE.Vector2(0.038, 0.044),
      new THREE.Vector2(0.034, 0.044),
      new THREE.Vector2(0.033, -0.034),
      new THREE.Vector2(0.001, -0.034),
    ];
    const mugMat = new THREE.MeshPhysicalMaterial({
      color: 0xdc2626,
      roughness: 0.16,
      metalness: 0.04,
      clearcoat: 0.92,
      clearcoatRoughness: 0.08,
    });
    const mugBody = new THREE.Mesh(new THREE.LatheGeometry(mugPts, 36), mugMat);
    mugBody.rotation.x = Math.PI / 2;
    const handle = new THREE.Mesh(new THREE.TorusGeometry(0.022, 0.0052, 14, 28, Math.PI * 1.15), mugMat);
    handle.position.set(0.038, 0, 0.002);
    handle.rotation.x = Math.PI / 2;
    handle.rotation.z = -Math.PI * 0.57;
    const coffee = new THREE.Mesh(
      new THREE.CylinderGeometry(0.0335, 0.0335, 0.004, 28),
      new THREE.MeshPhysicalMaterial({ color: 0x2b170b, roughness: 0.06, clearcoat: 1.0 })
    );
    coffee.rotation.x = Math.PI / 2;
    coffee.position.z = 0.026;
    mugGroup.add(mugBody, handle, coffee);
    registerProp('red_mug', mugGroup);

    // 2. Anodized Blue Aluminum Calibration Cube with AprilTag on Top
    const cubeGroup = new THREE.Group();
    const sideMat = new THREE.MeshStandardMaterial({ color: 0x2563eb, roughness: 0.28, metalness: 0.55 });
    const topMat = new THREE.MeshStandardMaterial({ map: createAprilTagTexture(), roughness: 0.35, metalness: 0.2 });
    const cubeMesh = new THREE.Mesh(
      new THREE.BoxGeometry(0.064, 0.064, 0.064),
      [sideMat, sideMat, sideMat, sideMat, topMat, sideMat]
    );
    cubeGroup.add(cubeMesh);
    registerProp('blue_cube', cubeGroup);

    // 3. Green Translucent Beverage Bottle (Lathe profile + liquid + label + ribbed cap)
    const bottleGroup = new THREE.Group();
    const bPts = [
      new THREE.Vector2(0.001, -0.058),
      new THREE.Vector2(0.029, -0.058),
      new THREE.Vector2(0.032, -0.052),
      new THREE.Vector2(0.032, 0.012),
      new THREE.Vector2(0.025, 0.028),
      new THREE.Vector2(0.012, 0.044),
      new THREE.Vector2(0.012, 0.056),
      new THREE.Vector2(0.001, 0.056),
    ];
    const bottleMat = new THREE.MeshPhysicalMaterial({
      color: 0x16a34a,
      roughness: 0.12,
      metalness: 0.02,
      transmission: 0.55,
      transparent: true,
      opacity: 0.86,
      ior: 1.48,
      clearcoat: 1.0,
      thickness: 0.01,
    });
    const bottleMesh = new THREE.Mesh(new THREE.LatheGeometry(bPts, 36), bottleMat);
    bottleMesh.rotation.x = Math.PI / 2;
    const liquid = new THREE.Mesh(
      new THREE.CylinderGeometry(0.027, 0.027, 0.062, 24),
      new THREE.MeshStandardMaterial({ color: 0x22c55e, roughness: 0.2, transparent: true, opacity: 0.65 })
    );
    liquid.rotation.x = Math.PI / 2;
    liquid.position.z = -0.02;
    const labelBand = new THREE.Mesh(
      new THREE.CylinderGeometry(0.0326, 0.0326, 0.028, 32, 1, true),
      new THREE.MeshStandardMaterial({ color: 0xf1f5f9, roughness: 0.45 })
    );
    labelBand.rotation.x = Math.PI / 2;
    labelBand.position.z = -0.014;
    const cap = new THREE.Mesh(
      new THREE.CylinderGeometry(0.0138, 0.0138, 0.013, 24),
      new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.35 })
    );
    cap.rotation.x = Math.PI / 2;
    cap.position.z = 0.058;
    bottleGroup.add(bottleMesh, liquid, labelBand, cap);
    registerProp('green_bottle', bottleGroup);

    // 4. Amber Translucent Drinking Glass
    const glassGroup = new THREE.Group();
    const gPts = [
      new THREE.Vector2(0.001, -0.046),
      new THREE.Vector2(0.028, -0.046),
      new THREE.Vector2(0.035, 0.045),
      new THREE.Vector2(0.032, 0.046),
      new THREE.Vector2(0.025, -0.035),
      new THREE.Vector2(0.001, -0.035),
    ];
    const glassMat = new THREE.MeshPhysicalMaterial({
      color: 0xf59e0b,
      roughness: 0.08,
      metalness: 0.0,
      transmission: 0.68,
      transparent: true,
      opacity: 0.80,
      ior: 1.52,
      clearcoat: 1.0,
    });
    const glassBody = new THREE.Mesh(new THREE.LatheGeometry(gPts, 36), glassMat);
    glassBody.rotation.x = Math.PI / 2;
    glassGroup.add(glassBody);
    registerProp('yellow_glass', glassGroup);

    // 5. Realistic Sculpted Orange-Red Apple with Stem & Leaf
    const appleGroup = new THREE.Group();
    const appleGeo = new THREE.SphereGeometry(0.034, 28, 22);
    const posAttr = appleGeo.attributes.position;
    for (let i = 0; i < posAttr.count; i++) {
      let vx = posAttr.getX(i), vy = posAttr.getY(i), vz = posAttr.getZ(i);
      const r = Math.hypot(vx, vz);
      // Indent top & bottom around stem axis (Y in SphereGeo before rotating to Z-up)
      if (vy > 0.018) vy -= 0.007 * Math.exp(-(r * r) / 0.00025);
      if (vy < -0.018) vy += 0.005 * Math.exp(-(r * r) / 0.00025);
      posAttr.setXYZ(i, vx * 1.03, vy * 0.94, vz * 1.03);
    }
    appleGeo.computeVertexNormals();
    const appleMesh = new THREE.Mesh(
      appleGeo,
      new THREE.MeshPhysicalMaterial({
        map: createAppleSkinTexture(),
        roughness: 0.34,
        clearcoat: 0.42,
        clearcoatRoughness: 0.25,
      })
    );
    appleMesh.rotation.x = Math.PI / 2;
    const stem = new THREE.Mesh(
      new THREE.CylinderGeometry(0.002, 0.003, 0.016, 8),
      new THREE.MeshStandardMaterial({ color: 0x5c3a21, roughness: 0.9 })
    );
    stem.rotation.x = Math.PI / 2 + 0.2;
    stem.position.set(0.002, 0, 0.032);
    const leaf = new THREE.Mesh(
      new THREE.SphereGeometry(0.011, 10, 8),
      new THREE.MeshStandardMaterial({ color: 0x22c55e, roughness: 0.5 })
    );
    leaf.scale.set(1.4, 0.55, 0.2);
    leaf.position.set(0.013, 0.003, 0.035);
    leaf.rotation.y = -0.35;
    appleGroup.add(appleMesh, stem, leaf);
    registerProp('orange_apple', appleGroup);

    // Subtle pouring liquid stream (hidden unless wrist_tilt > 0.35)
    this.pourStream = new THREE.Mesh(
      new THREE.CylinderGeometry(0.004, 0.006, 0.15, 12),
      new THREE.MeshPhysicalMaterial({
        color: 0x38bdf8,
        roughness: 0.05,
        transmission: 0.7,
        transparent: true,
        opacity: 0.85,
      })
    );
    this.pourStream.rotation.x = Math.PI / 2;
    this.pourStream.visible = false;
    this.world.add(this.pourStream);

    // Hover ring highlight for interactive dragging
    this.hoverRing = new THREE.Mesh(
      new THREE.RingGeometry(0.044, 0.052, 36),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, side: THREE.DoubleSide, transparent: true, opacity: 0.85 })
    );
    this.hoverRing.visible = false;
    this.world.add(this.hoverRing);
  }

  _buildObstacleHand() {
    // Articulated 3D Human Hand Intruder + LiDAR Red Safety Dome!
    this.obstacleGroup = new THREE.Group();
    const skinMat = new THREE.MeshStandardMaterial({ color: 0xdcb49a, roughness: 0.62, metalness: 0.04 });

    // Palm
    const palm = new THREE.Mesh(new THREE.BoxGeometry(0.068, 0.075, 0.024), skinMat);
    palm.castShadow = true;
    this.obstacleGroup.add(palm);

    // Wrist sleeve
    const sleeve = new THREE.Mesh(
      new THREE.CylinderGeometry(0.026, 0.030, 0.09, 16),
      new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.75 })
    );
    sleeve.position.set(0, 0.082, 0.006);
    sleeve.rotation.x = 0.15;
    sleeve.castShadow = true;
    this.obstacleGroup.add(sleeve);

    // 4 Fingers + Thumb
    for (let i = 0; i < 4; i++) {
      const fx = -0.024 + i * 0.016;
      const flen = i === 1 || i === 2 ? 0.058 : 0.048;
      const finger = new THREE.Mesh(new THREE.CapsuleGeometry(0.0065, flen, 6, 10), skinMat);
      finger.position.set(fx, -0.055, -0.008);
      finger.rotation.x = 0.25;
      finger.castShadow = true;
      this.obstacleGroup.add(finger);
    }
    const thumb = new THREE.Mesh(new THREE.CapsuleGeometry(0.0075, 0.038, 6, 10), skinMat);
    thumb.position.set(0.042, -0.018, -0.006);
    thumb.rotation.z = -0.6;
    thumb.castShadow = true;
    this.obstacleGroup.add(thumb);

    // Translucent Red Safety Hazard Bubble + Wireframe
    this.safetyBubble = new THREE.Mesh(
      new THREE.SphereGeometry(0.095, 24, 18),
      new THREE.MeshBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0.14, depthWrite: false })
    );
    this.safetyWire = new THREE.Mesh(
      new THREE.SphereGeometry(0.098, 16, 12),
      new THREE.MeshBasicMaterial({ color: 0xf87171, wireframe: true, transparent: true, opacity: 0.35 })
    );
    this.obstacleGroup.add(this.safetyBubble, this.safetyWire);
    this.obstacleGroup.visible = false;
    this.world.add(this.obstacleGroup);
  }

  _buildJEPARolloutGroup() {
    this.jepaGroup = new THREE.Group();
    this.world.add(this.jepaGroup);

    // Goal holographic reticle
    this.goalReticle = new THREE.Mesh(
      new THREE.TorusGeometry(0.024, 0.0028, 12, 32),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.9 })
    );
    this.goalReticle.visible = false;
    this.world.add(this.goalReticle);
  }

  _buildCameras() {
    this.world.updateMatrixWorld(true);

    // 1. Main Interactive Orbit Camera (hero robotics lab framing with full Franka headroom!)
    // Remember: world Z-up (x, y, z) -> Three.js Y-up (x, z, -y)
    this.mainCamera = new THREE.PerspectiveCamera(40, 1.5, 0.04, 25);
    this.mainCamera.position.set(0.84, 0.78, -0.98);
    this.controls = new OrbitControls(this.mainCamera, this.mainCanvas);
    this.controls.target.set(0.0, 0.22, -0.02);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 0.42;
    this.controls.maxDistance = 7.2;
    this.controls.maxPolarAngle = Math.PI * 0.485;
    this.controls.update();

    // 2. Sim2Real CAM-0: Calibrated Exo / Third-Person ZED 2i Camera (DROID AgentView framing!)
    const exoWorldPos = this.world.localToWorld(new THREE.Vector3(-0.72, 0.68, 0.64));
    const exoWorldTarget = this.world.localToWorld(new THREE.Vector3(0.0, -0.08, 0.16));
    this.exoCamera = new THREE.PerspectiveCamera(45, 480 / 220, 0.05, 8.0);
    this.exoCamera.position.copy(exoWorldPos);
    this.exoCamera.lookAt(exoWorldTarget);
    this.scene.add(this.exoCamera);

    // Aim visible ZED camera housing toward workspace center
    this.zedBody.lookAt(exoWorldTarget);

    // Subtle visual camera frustum lines for Exo-Cam (Sim2Real spatial calibration visual)
    this.exoHelper = new THREE.CameraHelper(this.exoCamera);
    this.exoHelper.visible = false;
    this.scene.add(this.exoHelper);

    // 3. Sim2Real CAM-1: Wrist Eye-in-Hand RealSense D435i (parented to Franka Hand in _initFrankaHierarchy!)
    this.wristCamera = new THREE.PerspectiveCamera(68, 480 / 220, 0.025, 4.0);
  }

  _initFrankaHierarchy() {
    // Build exact panda.xml body transform tree inside Z-up world
    this.frankaBase = new THREE.Group();
    this.frankaBase.position.set(0, -0.44, 0);
    this.frankaBase.rotation.z = Math.PI * 0.5;
    this.world.add(this.frankaBase);

    this.linkMeshContainers = { link0: new THREE.Group() };
    this.frankaBase.add(this.linkMeshContainers.link0);

    this.jointNodes = [];
    let parent = this.frankaBase;

    for (const def of FRANKA_CHAIN) {
      const mount = new THREE.Group();
      mount.position.set(...def.pos);
      setQuatWXYZ(mount, ...def.quat);
      parent.add(mount);

      const jNode = new THREE.Group();
      mount.add(jNode);
      this.jointNodes.push(jNode);
      this.linkMeshContainers[def.name] = jNode;
      parent = jNode;
    }

    // Franka Hand attached to link7
    this.handMount = new THREE.Group();
    this.handMount.position.set(0, 0, 0.107);
    setQuatWXYZ(this.handMount, 0.9238795, 0, 0, -0.3826834);
    parent.add(this.handMount);

    // Dedicated container for the Franka parallel-jaw housing so it hides cleanly when Dexterous Hand is mounted!
    this.frankaHandHousing = new THREE.Group();
    this.handMount.add(this.frankaHandHousing);
    this.linkMeshContainers.hand = this.frankaHandHousing;

    // Left & Right sliding fingers
    this.leftFingerBase = new THREE.Group();
    this.leftFingerBase.position.set(0, 0, 0.0584);
    this.handMount.add(this.leftFingerBase);
    this.leftFingerSlide = new THREE.Group();
    this.leftFingerBase.add(this.leftFingerSlide);
    this.linkMeshContainers.left_finger = this.leftFingerSlide;

    this.rightFingerBase = new THREE.Group();
    this.rightFingerBase.position.set(0, 0, 0.0584);
    setQuatWXYZ(this.rightFingerBase, 0, 0, 0, 1); // 180 deg about Z matching panda.xml
    this.handMount.add(this.rightFingerBase);
    this.rightFingerSlide = new THREE.Group();
    this.rightFingerBase.add(this.rightFingerSlide);
    this.linkMeshContainers.right_finger = this.rightFingerSlide;

    // Physically model Intel RealSense D435i Wrist Camera bolted onto Franka Hand!
    const rsGroup = new THREE.Group();
    rsGroup.position.set(0.052, 0, 0.032);
    const rsBracket = new THREE.Mesh(
      new THREE.BoxGeometry(0.036, 0.034, 0.012),
      new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.4, metalness: 0.7 })
    );
    rsBracket.position.set(-0.014, 0, -0.008);
    const rsBody = new THREE.Mesh(
      new THREE.BoxGeometry(0.025, 0.088, 0.025),
      new THREE.MeshStandardMaterial({ color: 0xcbd5e1, roughness: 0.25, metalness: 0.72 })
    );
    const rsGlass = new THREE.Mesh(
      new THREE.BoxGeometry(0.020, 0.082, 0.003),
      new THREE.MeshStandardMaterial({ color: 0x05080f, roughness: 0.08, metalness: 0.3 })
    );
    rsGlass.position.set(0, 0, 0.013);
    const rsLed = new THREE.Mesh(
      new THREE.SphereGeometry(0.0026, 8, 8),
      new THREE.MeshBasicMaterial({ color: 0x22c55e })
    );
    rsLed.position.set(0, 0.034, 0.014);
    rsGroup.add(rsBracket, rsBody, rsGlass, rsLed);
    this.rsGroup = rsGroup;
    this.rsBracket = rsBracket;
    this.handMount.add(rsGroup);

    // Mount live WebGL Wrist Camera right inside the RealSense D435i looking down (+Z of hand)
    // with Franka left & right fingers symmetrically framing the left & right edges!
    this.wristCamera.position.set(0.056, 0, 0.030);
    this._wristCamBaseQuat = new THREE.Quaternion().setFromRotationMatrix(
      new THREE.Matrix4().makeBasis(
        new THREE.Vector3(0, 1, 0),   // cam +X = hand +Y (finger opening axis)
        new THREE.Vector3(1, 0, 0),   // cam +Y = hand +X
        new THREE.Vector3(0, 0, -1)   // cam -Z (look dir) = hand +Z (toward fingertips!)
      )
    );
    this.wristCamera.quaternion.copy(this._wristCamBaseQuat);
    this.wristCamera.rotateX(-0.34); // Aim center straight at fingertip TCP
    this.handMount.add(this.wristCamera);
  }

  _buildDexterousHand() {
    // Precision non-intersecting 5-finger 3-phalanx bionic dexterous hand (Inspire RH56 / LEAP / Dex3)
    // Mounted flush on Franka link7 ISO-9409 flange (z = 0.0) when frankaHandHousing is hidden!
    // Total reach matches Franka TCP (~0.103-0.120 m) so fingers NEVER clip the tabletop or palm.
    this.dexHandGroup = new THREE.Group();
    this.dexHandGroup.position.set(0, 0, 0.0);
    this.dexHandGroup.visible = false;

    const palmMat = new THREE.MeshPhysicalMaterial({
      color: 0xe6ebf2,
      roughness: 0.22,
      metalness: 0.50,
      clearcoat: 0.42,
      clearcoatRoughness: 0.16,
    });
    const darkMetal = new THREE.MeshStandardMaterial({
      color: 0x1e293b,
      roughness: 0.36,
      metalness: 0.74,
    });
    const jointRingMat = new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      roughness: 0.28,
      metalness: 0.55,
    });
    const gripPadMat = new THREE.MeshStandardMaterial({
      color: 0x334155,
      roughness: 0.82,
      metalness: 0.08,
    });

    // 1. ISO-9409-1-50-4-M6 Wrist Flange Adapter (z = 0.000 .. 0.020)
    // Smoothly bridges coaxial Franka link7 flange (x=0) to ergonomic offset palm (x=-0.022)
    // so the curled grasp pocket centers directly on Franka TCP (0, 0, 0.103)!
    const palmX = -0.022;
    const flange = new THREE.Mesh(new THREE.CylinderGeometry(0.031, 0.033, 0.010, 28), darkMetal);
    flange.rotation.x = Math.PI / 2;
    flange.position.set(0, 0, 0.005);
    const wristBridge = new THREE.Mesh(new THREE.BoxGeometry(0.042, 0.044, 0.012), darkMetal);
    wristBridge.position.set(-0.010, 0, 0.014);
    const wristNeck = new THREE.Mesh(new THREE.BoxGeometry(0.022, 0.052, 0.010), palmMat);
    wristNeck.position.set(palmX, 0, 0.021);

    // 2. Sculpted Bionic Palm (z = 0.022 .. 0.064, x in [palmX-0.010, palmX+0.010], y in [-0.031, +0.031])
    const palm = new THREE.Mesh(new THREE.BoxGeometry(0.020, 0.062, 0.044), palmMat);
    palm.position.set(palmX, 0, 0.042);
    palm.castShadow = true;
    palm.receiveShadow = true;

    // Front tactile silicone palm pad (+X face, proud by 1.5mm -> zero Z-fighting)
    const palmPad = new THREE.Mesh(new THREE.BoxGeometry(0.003, 0.048, 0.030), gripPadMat);
    palmPad.position.set(palmX + 0.011, 0, 0.044);

    // Dorsal LED status strip (-X back of hand, proud by 1.5mm -> zero Z-fighting)
    this.dexPalmLed = new THREE.Mesh(
      new THREE.BoxGeometry(0.003, 0.030, 0.005),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8 })
    );
    this.dexPalmLed.position.set(palmX - 0.011, 0, 0.042);

    // Knuckle bridge bar across top of palm (z = 0.064)
    const knuckleBar = new THREE.Mesh(new THREE.CylinderGeometry(0.0085, 0.0085, 0.060, 16), darkMetal);
    knuckleBar.position.set(palmX, 0, 0.064);

    // Flush thumb thenar bolster seamlessly joined to radial edge of palm (zero floating gap!)
    const thenar = new THREE.Mesh(new THREE.BoxGeometry(0.018, 0.016, 0.020), darkMetal);
    thenar.position.set(palmX + 0.005, 0.029, 0.045);

    this.dexHandGroup.add(flange, wristBridge, wristNeck, palm, palmPad, this.dexPalmLed, knuckleBar, thenar);

    // 3. Four 3-Phalanx Articulated Fingers: pinky (0), ring (1), middle (2), index (3)
    // Using exact non-overlapping cylinder lengths between spherical joints (zero interpenetration!)
    this.dexFingers = [];
    const yOffsets = [-0.023, -0.008, 0.008, 0.023];
    const pLens = [0.020, 0.024, 0.026, 0.024]; // MCP -> PIP
    const mLens = [0.014, 0.017, 0.018, 0.017]; // PIP -> DIP
    const dLens = [0.011, 0.013, 0.014, 0.013]; // DIP -> Tip

    for (let i = 0; i < 4; i++) {
      const mcp = new THREE.Group();
      mcp.position.set(palmX, yOffsets[i], 0.066);

      const knuckle = new THREE.Mesh(new THREE.SphereGeometry(0.0058, 12, 10), darkMetal);
      const proxBodyLen = Math.max(0.006, pLens[i] - 0.009);
      const prox = new THREE.Mesh(new THREE.CylinderGeometry(0.0048, 0.0054, proxBodyLen, 12), palmMat);
      prox.rotation.x = Math.PI / 2;
      prox.position.set(0, 0, pLens[i] * 0.5);
      prox.castShadow = true;

      const pip = new THREE.Group();
      pip.position.set(0, 0, pLens[i]);
      const pipJoint = new THREE.Mesh(new THREE.SphereGeometry(0.0050, 10, 8), jointRingMat);
      const midBodyLen = Math.max(0.004, mLens[i] - 0.007);
      const mid = new THREE.Mesh(new THREE.CylinderGeometry(0.0043, 0.0047, midBodyLen, 12), palmMat);
      mid.rotation.x = Math.PI / 2;
      mid.position.set(0, 0, mLens[i] * 0.5);
      mid.castShadow = true;

      const dip = new THREE.Group();
      dip.position.set(0, 0, mLens[i]);
      const dipJoint = new THREE.Mesh(new THREE.SphereGeometry(0.0044, 10, 8), darkMetal);
      const distBodyLen = Math.max(0.003, dLens[i] - 0.005);
      const dist = new THREE.Mesh(new THREE.CylinderGeometry(0.0038, 0.0042, distBodyLen, 10), darkMetal);
      dist.rotation.x = Math.PI / 2;
      dist.position.set(0, 0, dLens[i] * 0.5);
      dist.castShadow = true;

      const tipMat = new THREE.MeshStandardMaterial({
        color: 0x38bdf8,
        roughness: 0.32,
        metalness: 0.18,
        emissive: 0x0ea5e9,
        emissiveIntensity: 0.18,
      });
      const tip = new THREE.Mesh(new THREE.SphereGeometry(0.0044, 10, 8), tipMat);
      tip.position.set(0, 0, dLens[i]);

      dip.add(dipJoint, dist, tip);
      pip.add(pipJoint, mid, dip);
      mcp.add(knuckle, prox, pip);
      this.dexHandGroup.add(mcp);
      this.dexFingers.push({ mcp, pip, dip, tipMat });
    }

    // 4. Anatomically Opposable 2-DOF Thumb mounted flush on radial thenar edge!
    // Splays wide outward (+Y) when open, and cleanly opposes index tip (+X) for OK/pinch/grasp.
    this.dexThumbCmc = new THREE.Group();
    this.dexThumbCmc.position.set(palmX + 0.012, 0.032, 0.046);
    const thumbBase = new THREE.Mesh(new THREE.SphereGeometry(0.0066, 12, 10), darkMetal);

    this.dexThumbAbd = new THREE.Group();
    const tProxLen = 0.024;
    const tProx = new THREE.Mesh(new THREE.CylinderGeometry(0.0052, 0.0058, tProxLen - 0.009, 12), palmMat);
    tProx.rotation.x = Math.PI / 2;
    tProx.position.set(0, 0, tProxLen * 0.5);
    tProx.castShadow = true;

    this.dexThumbIp = new THREE.Group();
    this.dexThumbIp.position.set(0, 0, tProxLen);
    const tIpJoint = new THREE.Mesh(new THREE.SphereGeometry(0.0052, 10, 8), jointRingMat);
    const tDistLen = 0.021;
    const tDist = new THREE.Mesh(new THREE.CylinderGeometry(0.0044, 0.0050, tDistLen - 0.007, 10), darkMetal);
    tDist.rotation.x = Math.PI / 2;
    tDist.position.set(0, 0, tDistLen * 0.5);
    tDist.castShadow = true;

    const thumbTipMat = new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      roughness: 0.32,
      emissive: 0x0ea5e9,
      emissiveIntensity: 0.18,
    });
    const tTip = new THREE.Mesh(new THREE.SphereGeometry(0.0048, 10, 8), thumbTipMat);
    tTip.position.set(0, 0, tDistLen);

    this.dexThumbIp.add(tIpJoint, tDist, tTip);
    this.dexThumbAbd.add(tProx, this.dexThumbIp);
    this.dexThumbCmc.add(thumbBase, this.dexThumbAbd);
    this.dexHandGroup.add(this.dexThumbCmc);
    this.dexThumbTipMat = thumbTipMat;

    this.handMount.add(this.dexHandGroup);
  }

  _initMicroduckHierarchy() {
    // Official Pollen Robotics / Hugging Face x NVIDIA GTC Microduck (15-DOF, 25cm, Apache-2.0 CAD)
    // Native MJCF Z-up frame (+X forward, +Y left, +Z up) inside this.world!
    this.duckRoot = new THREE.Group();
    this.duckRoot.position.set(-0.36, 0.14, 0.0);
    this.duckRoot.rotation.z = -0.35;

    // Anchor tilted by body_roll/body_pitch and auto-planted so stance sole rests flush on tabletop z=0
    this.duckRigAnchor = new THREE.Group();
    this.duckRoot.add(this.duckRigAnchor);

    this.duckBodies = new Map();
    this.duckJoints = new Map();
    this.duckMeshes = [];
    this.duckSoleProbes = []; // { body, localPts: Vector3[] } for instant ground pinning
    this.duckJawPivot = null;
    this.duckJawAxis = new THREE.Vector3(0, 1, 0);
    this.duckJawMaxOpen = 0.32;
    this.duckMatCache = new Map();
    this.duckHeadRef = null;
    this._tmpQuat = new THREE.Quaternion();
    this._tmpVec = new THREE.Vector3();

    this.world.add(this.duckRoot);

    // Subtle gaze line from Microduck's central camera eye when tracking a tabletop object
    const gazeGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0.1, 0, 0),
    ]);
    this.duckGazeLine = new THREE.Line(
      gazeGeo,
      new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.68 })
    );
    this.duckGazeLine.visible = false;
    this.world.add(this.duckGazeLine);
  }

  _getMicroduckColorSpecs(variantKey) {
    // Official Pollen Robotics / Hugging Face Microduck colourways (Apache-2.0, validated against real units)
    const AMBER_YELLOW  = { color: [1.0, 0.413, 0.007], roughness: 0.38, metalness: 0.0 };
    const BRIGHT_ORANGE = { color: [1.0, 0.144, 0.008], roughness: 0.42, metalness: 0.0 };
    const CLEAN_YELLOW  = { color: [1.0, 0.608, 0.021], roughness: 0.38, metalness: 0.0 };
    const CREAM         = { color: [0.888, 0.86, 0.798], roughness: 0.34, metalness: 0.0 };
    const DARK          = { color: [0.014, 0.014, 0.017], roughness: 0.52, metalness: 0.28 };
    const GRAY          = { color: [0.256, 0.256, 0.279], roughness: 0.48, metalness: 0.32 };
    const LENS          = { color: [0.01, 0.012, 0.022], roughness: 0.05, metalness: 0.05, clearcoat: 0.95 };
    const WARM_GRAY     = { color: [0.328, 0.312, 0.283], roughness: 0.35, metalness: 0.0 };
    const CHARCOAL      = { color: [0.032, 0.032, 0.038], roughness: 0.46, metalness: 0.04 };
    const CHARCOAL_BODY = { color: [0.022, 0.022, 0.026], roughness: 0.48, metalness: 0.04 };
    const PURPLE_RING   = { color: [0.443, 0.308, 0.663], roughness: 0.38, metalness: 0.0 };
    const PURPLE_SOLE   = { color: [0.221, 0.134, 0.465], roughness: 0.44, metalness: 0.0 };
    const LAVENDER      = { color: [0.462, 0.367, 0.688], roughness: 0.34, metalness: 0.0 };
    const SOFT_PURPLE   = { color: [0.36, 0.23, 0.48], roughness: 0.44, metalness: 0.0 };
    const PALE_BLUE     = { color: [0.441, 0.613, 0.723], roughness: 0.34, metalness: 0.0 };

    const VARIANTS = {
      classic: {
        headDome: CREAM, facePlate: WARM_GRAY, trim: BRIGHT_ORANGE,
        beakUpper: AMBER_YELLOW, beakLower: BRIGHT_ORANGE, tongue: AMBER_YELLOW,
        eyeRing: AMBER_YELLOW, lens: LENS, bodyShell: CREAM, sideShells: CREAM,
        legShells: CREAM, feet: BRIGHT_ORANGE, soles: CLEAN_YELLOW,
        hips: GRAY, mechDark: DARK, mechGray: GRAY,
      },
      charcoal: {
        headDome: CHARCOAL, facePlate: WARM_GRAY, trim: CLEAN_YELLOW,
        beakUpper: SOFT_PURPLE, beakLower: CLEAN_YELLOW, tongue: SOFT_PURPLE,
        eyeRing: PURPLE_RING, lens: LENS, bodyShell: CHARCOAL_BODY, sideShells: CHARCOAL_BODY,
        legShells: CHARCOAL_BODY, feet: CLEAN_YELLOW, soles: PURPLE_SOLE,
        hips: GRAY, mechDark: DARK, mechGray: GRAY,
      },
      purple: {
        headDome: LAVENDER, facePlate: WARM_GRAY, trim: CLEAN_YELLOW,
        beakUpper: SOFT_PURPLE, beakLower: CLEAN_YELLOW, tongue: SOFT_PURPLE,
        eyeRing: PALE_BLUE, lens: LENS, bodyShell: LAVENDER, sideShells: LAVENDER,
        legShells: LAVENDER, feet: CLEAN_YELLOW, soles: PURPLE_SOLE,
        hips: GRAY, mechDark: DARK, mechGray: GRAY,
      },
      blue: {
        headDome: PALE_BLUE, facePlate: WARM_GRAY, trim: BRIGHT_ORANGE,
        beakUpper: AMBER_YELLOW, beakLower: BRIGHT_ORANGE, tongue: AMBER_YELLOW,
        eyeRing: AMBER_YELLOW, lens: LENS, bodyShell: PALE_BLUE, sideShells: PALE_BLUE,
        legShells: PALE_BLUE, feet: BRIGHT_ORANGE, soles: CLEAN_YELLOW,
        hips: GRAY, mechDark: DARK, mechGray: GRAY,
      },
    };
    const aliases = { cream: 'classic', graphite: 'charcoal', lavender: 'purple', sky: 'blue' };
    const key = aliases[variantKey] || (VARIANTS[variantKey] ? variantKey : 'classic');
    const v = VARIANTS[key];
    return {
      key,
      fallback: v.mechGray,
      slots: {
        'top_head_shell.stl': v.headDome,
        'bottom_head_shell.stl': v.trim,
        'face_part.stl': v.facePlate,
        'noenoeil.stl': v.eyeRing,
        'lens.stl': v.lens,
        'm12_lens_holder.stl': v.mechDark,
        'soft_mouth_top.stl': v.beakUpper,
        'jaw.stl': v.beakLower,
        'jaw_soft.stl': v.tongue,
        'trunk_base.stl': v.bodyShell,
        'left_shell.stl': v.sideShells,
        'right_shell.stl': v.sideShells,
        'upper_leg_left.stl': v.legShells,
        'upper_leg_right.stl': v.legShells,
        'hip_l.stl': v.hips,
        'foot_left.stl': v.feet,
        'foot_right.stl': v.feet,
        'ankle_left.stl': v.feet,
        'ankle_right.stl': v.feet,
        'sole_left.stl': v.soles,
        'sole_right.stl': v.soles,
        'xl330.stl': v.mechDark,
        'leg.stl': v.mechGray,
        'seeed_bearing__configuration_default.stl': v.mechDark,
        'yaw2roll.stl': v.mechDark,
        'bearing_roll.stl': v.mechDark,
        'neck.stl': v.mechGray,
        'np_f970.stl': v.mechDark,
        'pcb__raspberry_pi_zero_2_w.stl': v.mechDark,
        'elec_rpi_robot_hat_pcb.stl': v.mechDark,
        'banana_pcb_locker.stl': v.mechDark,
        'speaker.stl': v.mechDark,
        'upper_leg_rigidity_plate.stl': v.mechGray,
        'yaw_roll_motion.stl': v.mechGray,
        'neck_pitch.stl': v.mechGray,
        'motor_support.stl': v.mechGray,
        'power_support.stl': v.mechGray,
        'seeed_bearing__configuration__22x16x4.stl': v.mechGray,
      },
    };
  }

  _duckMatFor(spec) {
    const key = `${spec.color.join(',')}|${spec.roughness}|${spec.metalness}|${spec.clearcoat || 0}`;
    let m = this.duckMatCache.get(key);
    if (!m) {
      m = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(spec.color[0], spec.color[1], spec.color[2]),
        roughness: spec.roughness ?? 0.42,
        metalness: spec.metalness ?? 0.0,
        clearcoat: spec.clearcoat ?? 0.14,
        clearcoatRoughness: 0.35,
      });
      this.duckMatCache.set(key, m);
    }
    return m;
  }

  setMicroduckColorway(variantKey) {
    const cfg = this._getMicroduckColorSpecs(variantKey);
    this.microduckColorway = cfg.key;
    for (const mesh of this.duckMeshes) {
      const spec = cfg.slots[mesh.userData.meshName] || cfg.fallback;
      mesh.material = this._duckMatFor(spec);
    }
  }

  _setMicroduckJoint(name, angle) {
    const j = this.duckJoints.get(name);
    if (!j) return;
    let a = angle;
    if (j.range) a = Math.min(j.range[1], Math.max(j.range[0], a));
    this._tmpQuat.setFromAxisAngle(j.axis, a);
    j.body.quaternion.copy(j.baseQuat).multiply(this._tmpQuat);
  }

  _groundMicroduckToTable() {
    if (!this.duckSoleProbes.length || !this.duckRigAnchor) return;
    this.duckRigAnchor.position.z = 0;
    this.duckRoot.updateMatrixWorld(true);
    let minZ = Infinity;
    const invRoot = this.duckRoot.matrixWorld.clone().invert();
    for (const probe of this.duckSoleProbes) {
      const toDuckRoot = new THREE.Matrix4().multiplyMatrices(invRoot, probe.body.matrixWorld);
      for (const lp of probe.localPts) {
        this._tmpVec.copy(lp).applyMatrix4(toDuckRoot);
        if (this._tmpVec.z < minZ) minZ = this._tmpVec.z;
      }
    }
    if (Number.isFinite(minZ)) {
      this.duckRigAnchor.position.z = -minZ;
    }
  }

  async _loadMicroduckMeshes() {
    try {
      const [manResp, binResp] = await Promise.all([
        fetch('/assets/microduck/microduck_manifest.json'),
        fetch('/assets/microduck/microduck_meshes.bin'),
      ]);
      const manifest = await manResp.json();
      const arrayBuf = await binResp.arrayBuffer();

      // Build shared BufferGeometry cache for all 38 unique CAD meshes
      const geoCache = new Map();
      for (const [mname, info] of Object.entries(manifest.meshes)) {
        const pos = new Float32Array(arrayBuf, info.pos_offset, info.vertex_count * 3);
        const nrm = new Float32Array(arrayBuf, info.norm_offset, info.vertex_count * 3);
        const geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
        geo.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
        geo.computeBoundingBox();
        geoCache.set(mname, geo);
      }

      // 1. Create exact MJCF body hierarchy (native Z-up!)
      for (const b of manifest.bodies) {
        const g = new THREE.Group();
        g.name = b.name;
        g.position.set(b.pos[0], b.pos[1], b.pos[2]);
        setQuatWXYZ(g, b.quat[0], b.quat[1], b.quat[2], b.quat[3]);
        this.duckBodies.set(b.name, g);
      }
      for (const b of manifest.bodies) {
        const g = this.duckBodies.get(b.name);
        if (b.parent && this.duckBodies.has(b.parent)) {
          this.duckBodies.get(b.parent).add(g);
        } else {
          this.duckRigAnchor.add(g);
        }
      }
      for (const b of manifest.bodies) {
        if (!b.joint || (b.joint.type && b.joint.type !== 'hinge')) continue;
        const g = this.duckBodies.get(b.name);
        this.duckJoints.set(b.joint.name, {
          body: g,
          axis: new THREE.Vector3(...b.joint.axis).normalize(),
          baseQuat: g.quaternion.clone(),
          range: b.joint.range || null,
        });
      }

      // 2. Attach all 38 CAD meshes with official colorway materials
      const colorCfg = this._getMicroduckColorSpecs(this.microduckColorway);
      const jawMeshes = [];
      for (const b of manifest.bodies) {
        const g = this.duckBodies.get(b.name);
        if (!g) continue;
        for (const geom of b.geoms) {
          const geo = geoCache.get(geom.mesh);
          if (!geo) continue;
          const spec = colorCfg.slots[geom.mesh] || colorCfg.fallback;
          const mesh = new THREE.Mesh(geo, this._duckMatFor(spec));
          mesh.userData.meshName = geom.mesh;
          mesh.position.set(geom.pos[0], geom.pos[1], geom.pos[2]);
          setQuatWXYZ(mesh, geom.quat[0], geom.quat[1], geom.quat[2], geom.quat[3]);
          mesh.castShadow = true;
          mesh.receiveShadow = true;
          g.add(mesh);
          this.duckMeshes.push(mesh);
          if (geom.mesh === 'jaw.stl' || geom.mesh === 'jaw_soft.stl') {
            jawMeshes.push(mesh);
          }
          // Precompute 8 sole bounding-box corners in body-local space for <0.01ms floor pinning
          if (geom.mesh === 'sole_left.stl' || geom.mesh === 'sole_right.stl') {
            const bb = geo.boundingBox;
            const localPts = [];
            const matGeom = new THREE.Matrix4().compose(mesh.position, mesh.quaternion, mesh.scale);
            for (const bx of [bb.min.x, bb.max.x]) {
              for (const by of [bb.min.y, bb.max.y]) {
                for (const bz of [bb.min.z, bb.max.z]) {
                  localPts.push(new THREE.Vector3(bx, by, bz).applyMatrix4(matGeom));
                }
              }
            }
            this.duckSoleProbes.push({ body: g, localPts });
          }
        }
      }

      // 3. Apply official Microduck standing keyframe BEFORE fitting jaw hinge pivot
      const STAND = {
        left_hip_yaw: 0, left_hip_roll: -0.087266, left_hip_pitch: -0.457924, left_knee: -0.00494, left_ankle: 0.452984,
        neck_pitch: 0.349066, head_pitch: 0.349066, head_yaw: 0, head_roll: 0,
        right_hip_yaw: 0, right_hip_roll: 0.087266, right_hip_pitch: 0.457924, right_knee: 0.00494, right_ankle: -0.452984,
      };
      for (const [jn, ang] of Object.entries(STAND)) this._setMicroduckJoint(jn, ang);
      this.duckHeadRef = this.duckBodies.get('jaw_soft') || null;

      // 4. Re-create official RANSAC-fitted physical jaw hinge pivot (Pollen Robotics duck.js)
      if (jawMeshes.length > 0) {
        const headBody = jawMeshes[0].parent;
        this.duckRoot.updateMatrixWorld(true);
        const jawMesh = jawMeshes.find((m) => m.userData.meshName === 'jaw.stl') || jawMeshes[0];
        const hingeLocal = new THREE.Vector3(...(manifest.jaw_hinge_local || [0, 0.00004, 0.0075]));
        const hingeWorld = jawMesh.localToWorld(hingeLocal.clone());
        const hingeInBody = headBody.worldToLocal(hingeWorld.clone());
        // In duckRoot Z-up frame: +X forward, +Y left, +Z up -> +angle around +Y swings beak tip down (-Z)
        const duckQuat = this.duckRoot.getWorldQuaternion(new THREE.Quaternion());
        const axisWorld = new THREE.Vector3(0, 1, 0).applyQuaternion(duckQuat).normalize();
        const bodyQuatInv = headBody.getWorldQuaternion(new THREE.Quaternion()).invert();
        this.duckJawAxis = axisWorld.applyQuaternion(bodyQuatInv).normalize();
        this.duckJawMaxOpen = manifest.jaw_max_open_rad || 0.32;
        const pivot = new THREE.Group();
        pivot.name = 'jaw_pivot';
        pivot.position.copy(hingeInBody);
        headBody.add(pivot);
        for (const m of jawMeshes) {
          m.position.sub(hingeInBody);
          pivot.add(m);
        }
        this.duckJawPivot = pivot;
      }

      this._groundMicroduckToTable();
      this.microduckLoaded = true;
    } catch (err) {
      console.error('Failed to load official Microduck CAD meshes:', err);
    }
  }

  // ------------------------------------------------------------------
  // Channel 4: Official Unitree Go2 12-DOF CAD Quadruped (BSD-3-Clause)
  // ------------------------------------------------------------------
  _initUnitreeGo2Hierarchy() {
    this.go2Root = new THREE.Group();
    this.go2Root.position.set(1.02, 0.14, -0.74);
    this.go2Root.rotation.z = 2.72;

    this.go2RigAnchor = new THREE.Group();
    this.go2RigAnchor.position.set(0, 0, 0.315);
    this.go2Root.add(this.go2RigAnchor);

    this.go2Bodies = new Map();
    this.go2Joints = new Map();
    this.go2FootCalves = []; // [FL_calf, FR_calf, RL_calf, RR_calf] for exact paw-to-terrain contact pinning
    this.go2JointNames = [
      'FL_hip_joint', 'FL_thigh_joint', 'FL_calf_joint',
      'FR_hip_joint', 'FR_thigh_joint', 'FR_calf_joint',
      'RL_hip_joint', 'RL_thigh_joint', 'RL_calf_joint',
      'RR_hip_joint', 'RR_thigh_joint', 'RR_calf_joint',
    ];
    this.go2LidarLed = null;
    this.world.add(this.go2Root);
  }

  async _loadUnitreeGo2Meshes() {
    const mats = {
      gray: new THREE.MeshPhysicalMaterial({
        color: 0xbac2d0,
        roughness: 0.28,
        metalness: 0.42,
        clearcoat: 0.38,
        clearcoatRoughness: 0.22,
      }),
      metal: new THREE.MeshStandardMaterial({
        color: 0xdce3ec,
        roughness: 0.22,
        metalness: 0.72,
      }),
      white: new THREE.MeshStandardMaterial({
        color: 0xf8fafc,
        roughness: 0.24,
        metalness: 0.12,
        emissive: 0x38bdf8,
        emissiveIntensity: 0.10,
      }),
      black: new THREE.MeshStandardMaterial({
        color: 0x171a22,
        roughness: 0.45,
        metalness: 0.32,
      }),
    };

    try {
      const [manResp, binResp] = await Promise.all([
        fetch('/assets/unitree_go2/go2_manifest.json'),
        fetch('/assets/unitree_go2/go2_meshes.bin'),
      ]);
      const manifest = await manResp.json();
      const arrayBuf = await binResp.arrayBuffer();

      const geoCache = new Map();
      for (const [mname, info] of Object.entries(manifest.meshes)) {
        const pos = new Float32Array(arrayBuf, info.pos_offset, info.vertex_count * 3);
        const nrm = new Float32Array(arrayBuf, info.norm_offset, info.vertex_count * 3);
        const idx = new Uint32Array(arrayBuf, info.idx_offset, info.index_count);
        const geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
        geo.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
        geo.setIndex(new THREE.BufferAttribute(idx, 1));
        geoCache.set(mname, geo);
      }

      for (const b of manifest.bodies) {
        const g = new THREE.Group();
        g.name = b.name;
        // Root `base` sits at local (0,0,0) inside go2RigAnchor so go2RigAnchor.position.z == exact hip elevation!
        if (b.parent === null) {
          g.position.set(0, 0, 0);
        } else {
          g.position.set(b.pos[0], b.pos[1], b.pos[2]);
        }
        setQuatWXYZ(g, b.quat[0], b.quat[1], b.quat[2], b.quat[3]);
        this.go2Bodies.set(b.name, g);
      }
      for (const b of manifest.bodies) {
        const g = this.go2Bodies.get(b.name);
        if (b.parent && this.go2Bodies.has(b.parent)) {
          this.go2Bodies.get(b.parent).add(g);
        } else {
          this.go2RigAnchor.add(g);
        }
      }
      for (const b of manifest.bodies) {
        if (!b.joint) continue;
        const g = this.go2Bodies.get(b.name);
        this.go2Joints.set(b.joint.name, {
          body: g,
          axis: new THREE.Vector3(...b.joint.axis).normalize(),
          baseQuat: g.quaternion.clone(),
          range: b.joint.range || null,
        });
      }
      for (const b of manifest.bodies) {
        const g = this.go2Bodies.get(b.name);
        if (!g) continue;
        for (const geom of b.geoms) {
          const geo = geoCache.get(geom.mesh);
          if (!geo) continue;
          const m = new THREE.Mesh(geo, mats[geom.material] || mats.gray);
          m.position.set(geom.pos[0], geom.pos[1], geom.pos[2]);
          setQuatWXYZ(m, geom.quat[0], geom.quat[1], geom.quat[2], geom.quat[3]);
          m.castShadow = true;
          m.receiveShadow = true;
          g.add(m);
        }
      }

      // Signature cyan front status LED bar on Unitree Go2 nose + subtle 4D LiDAR L1 glow ring
      const baseNode = this.go2Bodies.get('base');
      if (baseNode) {
        const ledMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
        this.go2LidarLed = ledMat;
        const headBar = new THREE.Mesh(new THREE.BoxGeometry(0.008, 0.044, 0.008), ledMat);
        headBar.position.set(0.328, 0.0, 0.036);
        const lidarRing = new THREE.Mesh(
          new THREE.TorusGeometry(0.041, 0.0025, 10, 28),
          new THREE.MeshBasicMaterial({ color: 0x0ea5e9, transparent: true, opacity: 0.72 })
        );
        lidarRing.position.set(0.289, 0.0, -0.036);
        baseNode.add(headBar, lidarRing);
      }

      // Apply clean standing keyframe immediately
      const home = manifest.home_pose || {};
      for (const [jn, ang] of Object.entries(home)) this._setGo2Joint(jn, ang);
      this.go2FootCalves = ['FL_calf', 'FR_calf', 'RL_calf', 'RR_calf']
        .map((n) => this.go2Bodies.get(n))
        .filter(Boolean);
      this.go2Loaded = true;
    } catch (err) {
      console.error('Failed to load official Unitree Go2 CAD meshes:', err);
    }
  }

  _setGo2Joint(name, angle) {
    const j = this.go2Joints.get(name);
    if (!j) return;
    let a = angle;
    if (j.range) a = Math.min(j.range[1], Math.max(j.range[0], a));
    this._tmpQuat.setFromAxisAngle(j.axis, a);
    j.body.quaternion.copy(j.baseQuat).multiply(this._tmpQuat);
  }

  // ------------------------------------------------------------------
  // 6 Real-World Embodied Simulation Environments & Camera Focus
  // ------------------------------------------------------------------
  setEnvironment(envId, moveCamera = true) {
    const aliases = { oak_kitchen: 'home_kitchen', industrial_cell: 'warehouse_logistics' };
    const id = aliases[envId] || envId || 'optical_lab';
    this.activeEnvId = id;
    const isTabletop = id === 'optical_lab' || id === 'home_kitchen';

    if (this.tabletopLabGroup) this.tabletopLabGroup.visible = isTabletop;
    if (this.frankaBase) this.frankaBase.visible = isTabletop;
    if (this.jepaGroup) this.jepaGroup.visible = isTabletop;

    // Toggle open terrain arenas
    if (this.terrainArenas) {
      for (const [k, grp] of Object.entries(this.terrainArenas)) {
        grp.visible = k === id || (id === 'home_kitchen' && k === 'home_kitchen_addon');
      }
    }

    // Configure lighting, shadows, floor/tabletop textures, and sky/HDRI per environment!
    if (isTabletop) {
      this.keyLight.position.set(1.4, 2.55, -1.55);
      this.keyLight.shadow.camera.left = -2.2;
      this.keyLight.shadow.camera.right = 2.2;
      this.keyLight.shadow.camera.top = 2.2;
      this.keyLight.shadow.camera.bottom = -2.2;
      this.keyLight.shadow.camera.far = 8.0;
      this.keyLight.shadow.camera.updateProjectionMatrix();
      this.scene.fog = new THREE.Fog(id === 'home_kitchen' ? '#25201b' : '#131924', 4.5, 11.5);

      if (id === 'home_kitchen') {
        this.domainProfile = 'oak_kitchen';
        this.tableTopMat.map = this.texOak;
        this.tableTopMat.roughnessMap = null;
        this.tableTopMat.bumpMap = this.texOak;
        this.tableTopMat.roughness = 0.54;
        this.tableTopMat.metalness = 0.04;
        this.labFloorMat.map = this.terrainTextures.hardwoodTex;
        this.labFloorMat.color.setHex(0xffffff);
        this.labFloorMat.roughness = 0.58;
        this.labFloorMat.needsUpdate = true;
        if (this.hdrEnvs.warm) {
          this.scene.environment = this.hdrEnvs.warm;
          this.scene.background = this.hdrEnvs.warm;
          this.scene.backgroundBlurriness = 0.25;
          this.scene.backgroundIntensity = 0.62;
          this.scene.environmentIntensity = 1.05;
        }
        this.keyLight.color.setHex(0xffedd5);
        this.keyLight.intensity = 2.55;
        this.hemiLight.color.setHex(0xfef3c7);
        this.hemiLight.intensity = 0.72;
      } else {
        this.domainProfile = 'optical_lab';
        this.tableTopMat.map = this.texOptical.map;
        this.tableTopMat.roughnessMap = this.texOptical.roughnessMap;
        this.tableTopMat.bumpMap = this.texOptical.roughnessMap;
        this.tableTopMat.roughness = 0.66;
        this.tableTopMat.metalness = 0.30;
        this.labFloorMat.map = null;
        this.labFloorMat.color.setHex(0x1b2230);
        this.labFloorMat.roughness = 0.80;
        this.labFloorMat.needsUpdate = true;
        if (this.hdrEnvs.lab) {
          this.scene.environment = this.hdrEnvs.lab;
          this.scene.background = this.hdrEnvs.lab;
          this.scene.backgroundBlurriness = 0.36;
          this.scene.backgroundIntensity = 0.34;
          this.scene.environmentIntensity = 0.95;
        }
        this.keyLight.color.setHex(0xfff7ec);
        this.keyLight.intensity = 2.40;
        this.hemiLight.color.setHex(0xeef6ff);
        this.hemiLight.intensity = 0.52;
      }
      this.tableTopMat.needsUpdate = true;
    } else {
      // Open Multi-Terrain Locomotion Arena lighting & wide 6m shadow frustum!
      this.keyLight.position.set(2.6, 4.4, -2.4);
      this.keyLight.shadow.camera.left = -3.4;
      this.keyLight.shadow.camera.right = 3.4;
      this.keyLight.shadow.camera.top = 3.4;
      this.keyLight.shadow.camera.bottom = -3.4;
      this.keyLight.shadow.camera.far = 13.0;
      this.keyLight.shadow.camera.updateProjectionMatrix();

      if (id === 'outdoor_stairs_ramp') {
        this.scene.background = new THREE.Color('#b9d6f2');
        this.scene.fog = new THREE.Fog('#c8dff5', 7.5, 19.0);
        this.scene.environment = this.hdrEnvs.lab || this.envTexMain;
        this.scene.environmentIntensity = 0.95;
        this.keyLight.color.setHex(0xfffbeb);
        this.keyLight.intensity = 2.65;
        this.hemiLight.color.setHex(0xe0f2fe);
        this.hemiLight.intensity = 0.85;
      } else if (id === 'rough_rocks_gravel') {
        this.scene.background = new THREE.Color('#d9cbb6');
        this.scene.fog = new THREE.Fog('#d9cbb6', 7.0, 18.0);
        this.scene.environment = this.hdrEnvs.warm || this.envTexMain;
        this.scene.environmentIntensity = 0.90;
        this.keyLight.color.setHex(0xffe9c7);
        this.keyLight.intensity = 2.85;
        this.hemiLight.color.setHex(0xfef3c7);
        this.hemiLight.intensity = 0.78;
      } else if (id === 'warehouse_logistics') {
        this.scene.background = new THREE.Color('#1c2430');
        this.scene.fog = new THREE.Fog('#1c2430', 6.5, 16.0);
        this.scene.environment = this.hdrEnvs.lab || this.envTexMain;
        this.scene.environmentIntensity = 1.02;
        this.keyLight.color.setHex(0xf0f9ff);
        this.keyLight.intensity = 2.55;
        this.hemiLight.color.setHex(0xcbd5e1);
        this.hemiLight.intensity = 0.70;
      } else if (id === 'park_grass_lawn') {
        this.scene.background = new THREE.Color('#a8d8f8');
        this.scene.fog = new THREE.Fog('#c3e4fa', 7.5, 19.0);
        this.scene.environment = this.hdrEnvs.warm || this.envTexMain;
        this.scene.environmentIntensity = 0.96;
        this.keyLight.color.setHex(0xfffce8);
        this.keyLight.intensity = 2.75;
        this.hemiLight.color.setHex(0xdcfce7);
        this.hemiLight.intensity = 0.88;
      }
    }

    if (moveCamera) {
      this.focusCamera('overview');
    }
  }

  focusCamera(targetKey) {
    // Remember world Z-up (x, y, z) -> Three.js Y-up (x, z, -y)!
    const isTabletop = this.activeEnvId === 'optical_lab' || this.activeEnvId === 'home_kitchen';
    if (targetKey === 'go2' && this.go2Root) {
      const p = this.go2Root.position;
      const yaw = this.go2Root.rotation.z;
      const fx = Math.cos(yaw), fy = Math.sin(yaw);
      const camX = p.x + fx * 0.95 - fy * 0.72;
      const camY = p.y + fy * 0.95 + fx * 0.72;
      this.mainCamera.position.set(camX, p.z + 0.62, -camY);
      this.controls.target.set(p.x, p.z + 0.24, -p.y);
      this.controls.update();
      return;
    }
    if (targetKey === 'microduck' && this.duckRoot) {
      const p = this.duckRoot.position;
      this.mainCamera.position.set(p.x + 0.36, p.z + 0.26, -(p.y + 0.22));
      this.controls.target.set(p.x, p.z + 0.14, -p.y);
      this.controls.update();
      return;
    }
    if (targetKey === 'arm') {
      this.mainCamera.position.set(0.84, 0.78, -0.98);
      this.controls.target.set(0.0, 0.22, -0.02);
      this.controls.update();
      return;
    }
    // Overview framing per active environment!
    if (isTabletop) {
      this.mainCamera.position.set(1.42, 0.92, -1.68);
      this.controls.target.set(0.18, -0.10, 0.04);
    } else if (this.activeEnvId === 'outdoor_stairs_ramp') {
      this.mainCamera.position.set(-1.35, 1.38, 2.25);
      this.controls.target.set(0.45, 0.18, 0.15);
    } else if (this.activeEnvId === 'rough_rocks_gravel') {
      this.mainCamera.position.set(-1.65, 1.28, 1.92);
      this.controls.target.set(0.20, 0.16, -0.05);
    } else if (this.activeEnvId === 'warehouse_logistics') {
      this.mainCamera.position.set(-1.95, 1.48, 1.72);
      this.controls.target.set(0.25, 0.28, -0.10);
    } else if (this.activeEnvId === 'park_grass_lawn') {
      this.mainCamera.position.set(-1.55, 1.24, 1.85);
      this.controls.target.set(0.20, 0.16, -0.05);
    }
    this.controls.update();
  }

  async _loadFrankaMeshes() {
    // Authentic photorealistic Franka Emika Panda PBR materials
    this.frankaMaterials = {
      white: new THREE.MeshPhysicalMaterial({
        color: 0xf4f6f8,
        roughness: 0.24,
        metalness: 0.08,
        clearcoat: 0.42,
        clearcoatRoughness: 0.18,
      }),
      off_white: new THREE.MeshStandardMaterial({
        color: 0xd9dfe6,
        roughness: 0.34,
        metalness: 0.24,
      }),
      black: new THREE.MeshStandardMaterial({
        color: 0x22272f,
        roughness: 0.44,
        metalness: 0.36,
      }),
      light_blue: new THREE.MeshStandardMaterial({
        color: 0x0ea5e9,
        roughness: 0.22,
        metalness: 0.2,
        emissive: 0x0284c7,
        emissiveIntensity: 0.85,
      }),
      green: new THREE.MeshStandardMaterial({
        color: 0x22c55e,
        roughness: 0.2,
        emissive: 0x16a34a,
        emissiveIntensity: 1.1,
      }),
    };

    try {
      const [manResp, binResp] = await Promise.all([
        fetch('/assets/franka/franka_manifest.json'),
        fetch('/assets/franka/franka_panda.bin'),
      ]);
      const manifest = await manResp.json();
      const arrayBuf = await binResp.arrayBuffer();

      for (const [bodyName, parts] of Object.entries(manifest.bodies)) {
        const container = this.linkMeshContainers[bodyName];
        if (!container) continue;
        for (const part of parts) {
          const pos = new Float32Array(arrayBuf, part.pos_offset, part.vertex_count * 3);
          const nrm = new Float32Array(arrayBuf, part.norm_offset, part.vertex_count * 3);
          const geo = new THREE.BufferGeometry();
          geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
          geo.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
          const mat = this.frankaMaterials[part.material] || this.frankaMaterials.white;
          const mesh = new THREE.Mesh(geo, mat);
          mesh.castShadow = true;
          mesh.receiveShadow = true;
          container.add(mesh);
        }
      }
      this.frankaLoaded = true;
    } catch (err) {
      console.error('Failed to load Franka Panda binary meshes:', err);
    }
  }

  // ------------------------------------------------------------------
  // Sim2Real Domain Randomization & Visual Mode Controls
  // ------------------------------------------------------------------
  setDomainProfile(profile) {
    this.domainProfile = profile;
    if (profile === 'optical_lab') {
      this.tableTopMat.map = this.texOptical.map;
      this.tableTopMat.roughnessMap = this.texOptical.roughnessMap;
      this.tableTopMat.bumpMap = this.texOptical.roughnessMap;
      this.tableTopMat.bumpScale = 0.0025;
      this.tableTopMat.roughness = 0.66;
      this.tableTopMat.metalness = 0.30;
      this.tableTopMat.color.setHex(0xffffff);
      if (this.hdrEnvs.lab) {
        this.scene.environment = this.hdrEnvs.lab;
        this.scene.background = this.hdrEnvs.lab;
        this.scene.backgroundBlurriness = 0.36;
        this.scene.backgroundIntensity = 0.32;
        this.scene.environmentIntensity = 0.92;
      } else {
        this.scene.background = new THREE.Color('#131924');
      }
      this.keyLight.color.setHex(0xfff7ec);
      this.keyLight.intensity = 2.35;
      this.hemiLight.color.setHex(0xeef6ff);
      this.hemiLight.intensity = 0.48;
    } else if (profile === 'oak_kitchen') {
      this.tableTopMat.map = this.texOak;
      this.tableTopMat.roughnessMap = null;
      this.tableTopMat.bumpMap = this.texOak;
      this.tableTopMat.bumpScale = 0.0022;
      this.tableTopMat.roughness = 0.56;
      this.tableTopMat.metalness = 0.04;
      this.tableTopMat.color.setHex(0xffffff);
      if (this.hdrEnvs.warm) {
        this.scene.environment = this.hdrEnvs.warm;
        this.scene.background = this.hdrEnvs.warm;
        this.scene.backgroundBlurriness = 0.28;
        this.scene.backgroundIntensity = 0.58;
        this.scene.environmentIntensity = 1.05;
      } else {
        this.scene.background = new THREE.Color('#221f1c');
      }
      this.keyLight.color.setHex(0xffedd5);
      this.keyLight.intensity = 2.45;
      this.hemiLight.color.setHex(0xfef3c7);
      this.hemiLight.intensity = 0.65;
    } else if (profile === 'industrial_cell') {
      this.tableTopMat.map = this.texSteel;
      this.tableTopMat.roughnessMap = null;
      this.tableTopMat.bumpMap = this.texSteel;
      this.tableTopMat.bumpScale = 0.0018;
      this.tableTopMat.roughness = 0.36;
      this.tableTopMat.metalness = 0.76;
      this.tableTopMat.color.setHex(0xdce3ec);
      if (this.hdrEnvs.lab) {
        this.scene.environment = this.hdrEnvs.lab;
        this.scene.background = this.hdrEnvs.lab;
        this.scene.backgroundBlurriness = 0.45;
        this.scene.backgroundIntensity = 0.24;
        this.scene.environmentIntensity = 0.98;
      } else {
        this.scene.background = new THREE.Color('#0e141e');
      }
      this.keyLight.color.setHex(0xe0f2fe);
      this.keyLight.intensity = 2.35;
      this.hemiLight.color.setHex(0xbae6fd);
      this.hemiLight.intensity = 0.45;
    }
    this.tableTopMat.needsUpdate = true;
  }

  setExternalMedia(camId, mediaElement) {
    this.externalMedia[camId] = mediaElement || null;
  }

  setRealVisionOutputs(modelsSnapshot) {
    if (!modelsSnapshot) return;
    if (modelsSnapshot.heatmaps) {
      if (modelsSnapshot.heatmaps.exo) this.realHeatmaps.exo = modelsSnapshot.heatmaps.exo;
      if (modelsSnapshot.heatmaps.wrist) this.realHeatmaps.wrist = modelsSnapshot.heatmaps.wrist;
    }
    if (modelsSnapshot.detections) {
      if (modelsSnapshot.detections.exo) this.realDetections.exo = modelsSnapshot.detections.exo;
      if (modelsSnapshot.detections.wrist) this.realDetections.wrist = modelsSnapshot.detections.wrist;
    }
  }

  captureCameraJpeg(camId, quality = 0.72) {
    const src = camId === 'wrist' ? this.wristCanvas : this.exoCanvas;
    if (!src) return null;
    if (!this._capCanvas) {
      this._capCanvas = document.createElement('canvas');
      this._capCanvas.width = 256;
      this._capCanvas.height = 176;
      this._capCtx = this._capCanvas.getContext('2d');
    }
    this._capCtx.drawImage(src, 0, 0, this._capCanvas.width, this._capCanvas.height);
    return this._capCanvas.toDataURL('image/jpeg', quality);
  }

  setSim2RealMode(mode) {
    this.sim2realMode = mode; // 'rgb' | 'depth' | 'jepa_attn'
  }

  setSensorNoise(enabled) {
    this.sensorNoise = Boolean(enabled);
  }

  setShowFrustum(show) {
    this.showFrustum = Boolean(show);
    if (this.exoHelper) this.exoHelper.visible = this.showFrustum;
  }

  randomizeDomainLighting() {
    const hues = [0xfff5e6, 0xe8f4ff, 0xfef3c7, 0xf1f5f9, 0xffe4e6];
    this.keyLight.color.setHex(hues[Math.floor(Math.random() * hues.length)]);
    this.keyLight.intensity = 1.65 + Math.random() * 1.1;
    this.keyLight.position.set(
      (Math.random() - 0.5) * 2.8,
      1.7 + Math.random() * 1.1,
      -0.7 - Math.random() * 1.2
    );
    this.renderer.toneMappingExposure = 0.98 + Math.random() * 0.34;
  }

  // ------------------------------------------------------------------
  // Interactive 3D Canvas Freehand Sketching & Draggable Keyframe Teaching
  // ------------------------------------------------------------------
  _buildTeachGroup() {
    this.teachGroup = new THREE.Group();
    this.world.add(this.teachGroup);

    // Translucent guide plane (XY horizontal or XZ vertical air-writing canvas)
    const planeGeo = new THREE.PlaneGeometry(0.92, 0.52, 10, 6);
    const planeFillMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.08,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const planeWireMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      wireframe: true,
      transparent: true,
      opacity: 0.28,
      depthWrite: false,
    });
    this.teachGuidePlane = new THREE.Group();
    this.teachGuidePlane.add(new THREE.Mesh(planeGeo, planeFillMat));
    this.teachGuidePlane.add(new THREE.Mesh(planeGeo, planeWireMat));
    this.teachGuidePlane.visible = false;
    this.teachGroup.add(this.teachGuidePlane);

    this.teachRibbonGroup = new THREE.Group();
    this.teachGroup.add(this.teachRibbonGroup);

    this.teachMarkerGroup = new THREE.Group();
    this.teachGroup.add(this.teachMarkerGroup);

    this._syncTeachGuidePlane();
  }

  _syncTeachGuidePlane() {
    if (!this.teachGuidePlane) return;
    const show = this.teachMode === 'sketch' || this.teachMode === 'keyframe';
    this.teachGuidePlane.visible = show;
    if (this.teachPlane === 'xz') {
      // Vertical air-writing plane in world Z-up: X in [-0.46,0.46], Z in [0.06,0.46], Y = teachDepthY
      this.teachGuidePlane.rotation.set(Math.PI / 2, 0, 0);
      this.teachGuidePlane.scale.set(1.0, 0.78, 1.0);
      this.teachGuidePlane.position.set(0.0, this.teachDepthY, 0.26);
    } else {
      // Horizontal plane at world Z = teachHeightZ
      this.teachGuidePlane.rotation.set(0, 0, 0);
      this.teachGuidePlane.scale.set(1.0, 1.0, 1.0);
      this.teachGuidePlane.position.set(0.0, 0.0, this.teachHeightZ);
    }
  }

  setTeachMode(mode) {
    this.teachMode = (mode === 'sketch' || mode === 'keyframe') ? mode : 'orbit';
    this._sketchActive = false;
    this._draggingKfIdx = -1;
    if (this.controls) {
      this.controls.enabled = true;
      this.controls.mouseButtons = this.teachMode === 'orbit'
        ? { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN }
        : { LEFT: null, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.ROTATE };
    }
    this._syncTeachGuidePlane();
    if (this.mainCanvas) {
      this.mainCanvas.style.cursor = this.teachMode === 'sketch' ? 'crosshair' : (this.teachMode === 'keyframe' ? 'cell' : 'grab');
    }
    this._notifyTeachChange();
  }

  setTeachPlane(plane) {
    this.teachPlane = plane === 'xz' ? 'xz' : 'xy';
    this._syncTeachGuidePlane();
    this._notifyTeachChange();
  }

  setTeachHeight(zVal) {
    this.teachHeightZ = Math.max(0.06, Math.min(0.46, Number(zVal) || 0.24));
    this._syncTeachGuidePlane();
    this._notifyTeachChange();
  }

  getTeachWaypoints() {
    return this.teachWaypoints.map((w) => ({
      pos: [Number(w.pos[0].toFixed(4)), Number(w.pos[1].toFixed(4)), Number(w.pos[2].toFixed(4))],
      gripper: Number((w.gripper ?? 1.0).toFixed(2)),
      tilt: Number((w.tilt ?? 0.0).toFixed(2)),
      hold_s: Number((w.hold_s ?? 0.08).toFixed(2)),
      speed: Number((w.speed ?? 0.90).toFixed(2)),
      push_contact: Boolean(w.push_contact),
    }));
  }

  setTeachWaypoints(wps) {
    this.teachWaypoints = (wps || []).map((w) => ({
      pos: [
        Math.max(-0.45, Math.min(0.45, Number(w.pos[0]))),
        Math.max(-0.25, Math.min(0.25, Number(w.pos[1]))),
        Math.max(0.06, Math.min(0.46, Number(w.pos[2]))),
      ],
      gripper: w.gripper !== undefined ? Number(w.gripper) : 1.0,
      tilt: w.tilt !== undefined ? Number(w.tilt) : 0.0,
      hold_s: w.hold_s !== undefined ? Number(w.hold_s) : 0.08,
      speed: w.speed !== undefined ? Number(w.speed) : 0.90,
      push_contact: Boolean(w.push_contact),
    }));
    if (this.selectedTeachIdx >= this.teachWaypoints.length) {
      this.selectedTeachIdx = this.teachWaypoints.length - 1;
    }
    this._rebuildTeachVisuals();
    this._notifyTeachChange();
  }

  addCurrentEEKeyframe() {
    const rob = this.state?.embodiment?.robot;
    if (!rob || !Array.isArray(rob.ee_pos)) return false;
    this.teachWaypoints.push({
      pos: [
        Math.max(-0.45, Math.min(0.45, Number(rob.ee_pos[0]))),
        Math.max(-0.25, Math.min(0.25, Number(rob.ee_pos[1]))),
        Math.max(0.06, Math.min(0.46, Number(rob.ee_pos[2]))),
      ],
      gripper: rob.gripper !== undefined ? Number(rob.gripper) : 1.0,
      tilt: Number(rob.wrist_tilt || 0.0),
      hold_s: 0.15,
      speed: 0.88,
      push_contact: false,
    });
    this.selectedTeachIdx = this.teachWaypoints.length - 1;
    this._rebuildTeachVisuals();
    this._notifyTeachChange();
    return true;
  }

  updateSelectedKeyframe(patch) {
    if (this.selectedTeachIdx < 0 || this.selectedTeachIdx >= this.teachWaypoints.length) return false;
    const kf = this.teachWaypoints[this.selectedTeachIdx];
    if (patch.gripper !== undefined) kf.gripper = Math.max(0.0, Math.min(1.0, Number(patch.gripper)));
    if (patch.tilt !== undefined) kf.tilt = Math.max(-1.1, Math.min(1.1, Number(patch.tilt)));
    if (patch.push_contact !== undefined) kf.push_contact = Boolean(patch.push_contact);
    if (patch.hold_s !== undefined) kf.hold_s = Math.max(0.0, Math.min(2.5, Number(patch.hold_s)));
    if (Array.isArray(patch.pos) && patch.pos.length >= 3) {
      kf.pos = [
        Math.max(-0.45, Math.min(0.45, Number(patch.pos[0]))),
        Math.max(-0.25, Math.min(0.25, Number(patch.pos[1]))),
        Math.max(0.06, Math.min(0.46, Number(patch.pos[2]))),
      ];
    }
    this._rebuildTeachVisuals();
    this._notifyTeachChange();
    return true;
  }

  deleteSelectedKeyframe() {
    if (this.selectedTeachIdx < 0 || this.selectedTeachIdx >= this.teachWaypoints.length) return false;
    this.teachWaypoints.splice(this.selectedTeachIdx, 1);
    this.selectedTeachIdx = Math.min(this.selectedTeachIdx, this.teachWaypoints.length - 1);
    this._rebuildTeachVisuals();
    this._notifyTeachChange();
    return true;
  }

  clearTeachPath() {
    this.teachWaypoints = [];
    this.selectedTeachIdx = -1;
    this._sketchRawPts = [];
    this._rebuildTeachVisuals();
    this._notifyTeachChange();
  }

  _notifyTeachChange() {
    if (typeof this.onTeachChange === 'function') {
      this.onTeachChange({
        mode: this.teachMode,
        plane: this.teachPlane,
        heightZ: this.teachHeightZ,
        selectedIdx: this.selectedTeachIdx,
        selected: (this.selectedTeachIdx >= 0 && this.selectedTeachIdx < this.teachWaypoints.length)
          ? this.teachWaypoints[this.selectedTeachIdx]
          : null,
        waypoints: this.getTeachWaypoints(),
      });
    }
  }

  _intersectTeachPlane() {
    // Intersect current raycaster with active XY or XZ teaching plane in Three.js scene coords
    const plane = this.teachPlane === 'xz'
      ? new THREE.Plane(new THREE.Vector3(0, 0, 1), this.teachDepthY)
      : new THREE.Plane(new THREE.Vector3(0, 1, 0), -this.teachHeightZ);
    const pt3 = new THREE.Vector3();
    if (!this.raycaster.ray.intersectPlane(plane, pt3)) return null;
    // Scene (x, y, z) -> World Z-up (x, -z, y)
    return [
      Math.max(-0.45, Math.min(0.45, pt3.x)),
      Math.max(-0.25, Math.min(0.25, this.teachPlane === 'xz' ? this.teachDepthY : -pt3.z)),
      Math.max(0.06, Math.min(0.46, this.teachPlane === 'xz' ? pt3.y : this.teachHeightZ)),
    ];
  }

  _simplifySketchPoints(rawPts, maxPts = 28) {
    if (!rawPts || rawPts.length <= 2) return rawPts || [];
    // Arc-length + turning-angle resampling for smooth robot-executable waypoints
    const kept = [rawPts[0]];
    for (let i = 1; i < rawPts.length - 1; i++) {
      const prev = kept[kept.length - 1];
      const cur = rawPts[i];
      const nxt = rawPts[i + 1];
      const d = Math.hypot(cur[0] - prev[0], cur[1] - prev[1], cur[2] - prev[2]);
      if (d < 0.024) continue;
      // Preserve sharp corners even at smaller spacing
      const v1x = cur[0] - prev[0], v1y = cur[1] - prev[1], v1z = cur[2] - prev[2];
      const v2x = nxt[0] - cur[0], v2y = nxt[1] - cur[1], v2z = nxt[2] - cur[2];
      const n1 = Math.hypot(v1x, v1y, v1z) || 1e-6;
      const n2 = Math.hypot(v2x, v2y, v2z) || 1e-6;
      const cosA = (v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2);
      if (d >= 0.036 || cosA < 0.88) {
        kept.push(cur);
      }
    }
    kept.push(rawPts[rawPts.length - 1]);
    if (kept.length <= maxPts) return kept;
    const out = [];
    for (let k = 0; k < maxPts; k++) {
      const idx = Math.round((k * (kept.length - 1)) / (maxPts - 1));
      out.push(kept[idx]);
    }
    return out;
  }

  _rebuildTeachVisuals() {
    if (!this.teachRibbonGroup || !this.teachMarkerGroup) return;
    const disposeChildren = (grp) => {
      while (grp.children.length > 0) {
        const ch = grp.children.pop();
        if (ch.geometry) ch.geometry.dispose();
        if (ch.material) ch.material.dispose();
      }
    };
    disposeChildren(this.teachRibbonGroup);
    disposeChildren(this.teachMarkerGroup);
    this._teachPickMeshes = [];

    const ptsSrc = this._sketchActive && this._sketchRawPts.length > 0
      ? this._sketchRawPts.map((p) => ({ pos: p, gripper: 1.0, push_contact: false }))
      : this.teachWaypoints;

    if (!ptsSrc.length) return;

    const vecs = ptsSrc.map((w) => new THREE.Vector3(w.pos[0], w.pos[1], w.pos[2]));
    if (vecs.length >= 2) {
      const curve = new THREE.CatmullRomCurve3(vecs);
      const segs = Math.max(12, Math.min(96, vecs.length * 4));
      const tubeGeo = new THREE.TubeGeometry(curve, segs, 0.0048, 8, false);
      const tubeMat = new THREE.MeshBasicMaterial({
        color: this._sketchActive ? 0xf59e0b : 0x38bdf8,
        transparent: true,
        opacity: 0.92,
      });
      this.teachRibbonGroup.add(new THREE.Mesh(tubeGeo, tubeMat));
    }

    // Draw interactive 3D keyframe beads + vertical tabletop drop stems
    const beadGeo = new THREE.SphereGeometry(0.0155, 16, 12);
    const stemMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.35 });
    for (let i = 0; i < ptsSrc.length; i++) {
      const w = ptsSrc[i];
      const isSel = !this._sketchActive && i === this.selectedTeachIdx;
      const col = w.push_contact
        ? 0xf59e0b
        : ((w.gripper ?? 1.0) < 0.4 ? 0xfb7185 : (i === 0 ? 0x34d399 : 0x38bdf8));
      const mat = new THREE.MeshStandardMaterial({
        color: col,
        emissive: col,
        emissiveIntensity: isSel ? 0.85 : 0.35,
        roughness: 0.25,
        metalness: 0.1,
      });
      const bead = new THREE.Mesh(beadGeo.clone(), mat);
      bead.position.set(w.pos[0], w.pos[1], w.pos[2]);
      if (isSel) bead.scale.setScalar(1.38);
      bead.userData.teachIdx = i;
      this.teachMarkerGroup.add(bead);
      if (!this._sketchActive) {
        this._teachPickMeshes.push(bead);
      }

      // Vertical drop stem to tabletop z=0 for crisp 3D depth perception
      if (!this._sketchActive || i % 3 === 0 || i === ptsSrc.length - 1) {
        const stemGeo = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(w.pos[0], w.pos[1], w.pos[2]),
          new THREE.Vector3(w.pos[0], w.pos[1], 0.004),
        ]);
        this.teachRibbonGroup.add(new THREE.Line(stemGeo, stemMat.clone()));
      }
    }
    beadGeo.dispose();
    stemMat.dispose();
  }

  // ------------------------------------------------------------------
  // 3D Raycasting Object Dragging + 3D Path Sketching + Keyframe Dragging
  // ------------------------------------------------------------------
  _bindInteractions() {
    this.raycaster = new THREE.Raycaster();
    this.mouseNDC = new THREE.Vector2();
    this.tablePlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -0.04); // Y=0.04 in Three.js == Z=0.04 in world!
    this.draggingObjId = null;
    this.lastDragSendTs = 0;

    const getNDC = (e) => {
      const rect = this.mainCanvas.getBoundingClientRect();
      this.mouseNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      this.mouseNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    };

    this.mainCanvas.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      getNDC(e);
      this.raycaster.setFromCamera(this.mouseNDC, this.mainCamera);

      // Mode 1: Freehand 3D Path Sketching
      if (this.teachMode === 'sketch') {
        const p = this._intersectTeachPlane();
        if (p) {
          this._sketchActive = true;
          this._sketchRawPts = [p];
          this._rebuildTeachVisuals();
        }
        return;
      }

      // Mode 2: Interactive 3D Keyframe Drop & Drag
      if (this.teachMode === 'keyframe') {
        const kfHits = this.raycaster.intersectObjects(this._teachPickMeshes, false);
        if (kfHits.length > 0) {
          const idx = kfHits[0].object.userData.teachIdx;
          this.selectedTeachIdx = idx;
          this._draggingKfIdx = idx;
          this._dragMoved = false;
          this._dragShiftVertical = Boolean(e.shiftKey);
          const kf = this.teachWaypoints[idx];
          // Build drag plane: vertical camera-facing plane if Shift held (for Z elevation), else horizontal @ kf.z (or XZ plane)
          const scenePos = new THREE.Vector3(kf.pos[0], kf.pos[2], -kf.pos[1]);
          if (this._dragShiftVertical) {
            const camDir = new THREE.Vector3();
            this.mainCamera.getWorldDirection(camDir);
            camDir.y = 0;
            if (camDir.lengthSq() < 1e-4) camDir.set(0, 0, -1);
            camDir.normalize();
            this._dragPlane.setFromNormalAndCoplanarPoint(camDir, scenePos);
          } else if (this.teachPlane === 'xz') {
            this._dragPlane.set(new THREE.Vector3(0, 0, 1), kf.pos[1]);
          } else {
            this._dragPlane.set(new THREE.Vector3(0, 1, 0), -kf.pos[2]);
          }
          this.mainCanvas.style.cursor = 'grabbing';
          this._rebuildTeachVisuals();
          this._notifyTeachChange();
          return;
        }
        // Empty space click -> drop a new 3D keyframe directly on the active guide plane!
        const p = this._intersectTeachPlane();
        if (p) {
          const prevGrip = this.teachWaypoints.length > 0
            ? this.teachWaypoints[this.teachWaypoints.length - 1].gripper
            : 1.0;
          this.teachWaypoints.push({
            pos: p,
            gripper: prevGrip,
            tilt: 0.0,
            hold_s: 0.12,
            speed: 0.90,
            push_contact: false,
          });
          this.selectedTeachIdx = this.teachWaypoints.length - 1;
          this._rebuildTeachVisuals();
          this._notifyTeachChange();
        }
        return;
      }

      // Mode 0 (Default Orbit): Direct 3D object dragging disturbance
      const hits = this.raycaster.intersectObjects(this.pickableMeshes, false);
      if (hits.length > 0) {
        this.draggingObjId = hits[0].object.userData.objId;
        this.controls.enabled = false;
        this.mainCanvas.style.cursor = 'grabbing';
      }
    });

    window.addEventListener('pointermove', (e) => {
      getNDC(e);

      // Active Freehand 3D Sketching
      if (this._sketchActive) {
        this.raycaster.setFromCamera(this.mouseNDC, this.mainCamera);
        const p = this._intersectTeachPlane();
        if (p) {
          const last = this._sketchRawPts[this._sketchRawPts.length - 1];
          if (!last || Math.hypot(p[0] - last[0], p[1] - last[1], p[2] - last[2]) >= 0.018) {
            this._sketchRawPts.push(p);
            this._rebuildTeachVisuals();
          }
        }
        return;
      }

      // Active 3D Keyframe Dragging
      if (this._draggingKfIdx >= 0 && this._draggingKfIdx < this.teachWaypoints.length) {
        this.raycaster.setFromCamera(this.mouseNDC, this.mainCamera);
        const pt3 = new THREE.Vector3();
        if (this.raycaster.ray.intersectPlane(this._dragPlane, pt3)) {
          const kf = this.teachWaypoints[this._draggingKfIdx];
          if (this._dragShiftVertical) {
            kf.pos[2] = Math.max(0.06, Math.min(0.46, pt3.y));
          } else if (this.teachPlane === 'xz') {
            kf.pos[0] = Math.max(-0.45, Math.min(0.45, pt3.x));
            kf.pos[2] = Math.max(0.06, Math.min(0.46, pt3.y));
          } else {
            kf.pos[0] = Math.max(-0.45, Math.min(0.45, pt3.x));
            kf.pos[1] = Math.max(-0.25, Math.min(0.25, -pt3.z));
          }
          this._dragMoved = true;
          this._rebuildTeachVisuals();
          this._notifyTeachChange();
        }
        return;
      }

      if (this.draggingObjId) {
        const now = performance.now();
        if (now - this.lastDragSendTs > 40) {
          this.raycaster.setFromCamera(this.mouseNDC, this.mainCamera);
          const pt3 = new THREE.Vector3();
          if (this.raycaster.ray.intersectPlane(this.tablePlane, pt3)) {
            // Convert Three.js Y-up (x, y, z) -> World Z-up (x, -z, y)
            const wx = Math.max(-0.47, Math.min(0.47, pt3.x));
            const wy = Math.max(-0.27, Math.min(0.27, -pt3.z));
            if (this.onObjectDrag) this.onObjectDrag(this.draggingObjId, wx, wy);
          }
          this.lastDragSendTs = now;
        }
        return;
      }

      const rect = this.mainCanvas.getBoundingClientRect();
      if (e.clientX >= rect.left && e.clientX <= rect.right && e.clientY >= rect.top && e.clientY <= rect.bottom) {
        if (this.teachMode === 'sketch') {
          this.hoverRing.visible = false;
          this.mainCanvas.style.cursor = 'crosshair';
          return;
        }
        if (this.teachMode === 'keyframe') {
          this.hoverRing.visible = false;
          this.raycaster.setFromCamera(this.mouseNDC, this.mainCamera);
          const kfHits = this.raycaster.intersectObjects(this._teachPickMeshes, false);
          this.mainCanvas.style.cursor = kfHits.length > 0 ? 'move' : 'cell';
          return;
        }
        this.raycaster.setFromCamera(this.mouseNDC, this.mainCamera);
        const hits = this.raycaster.intersectObjects(this.pickableMeshes, false);
        if (hits.length > 0) {
          const oid = hits[0].object.userData.objId;
          const mesh = this.objectMeshes[oid];
          if (mesh) {
            this.hoverRing.position.set(mesh.position.x, mesh.position.y, 0.005);
            this.hoverRing.visible = true;
          }
          this.mainCanvas.style.cursor = 'move';
        } else {
          this.hoverRing.visible = false;
          this.mainCanvas.style.cursor = 'grab';
        }
      }
    });

    window.addEventListener('pointerup', () => {
      if (this._sketchActive) {
        this._sketchActive = false;
        const simplified = this._simplifySketchPoints(this._sketchRawPts, 28);
        this.teachWaypoints = simplified.map((p) => ({
          pos: p,
          gripper: 1.0,
          tilt: 0.0,
          hold_s: 0.05,
          speed: 0.92,
          push_contact: false,
        }));
        this.selectedTeachIdx = this.teachWaypoints.length > 0 ? this.teachWaypoints.length - 1 : -1;
        this._sketchRawPts = [];
        this._rebuildTeachVisuals();
        this._notifyTeachChange();
      }
      if (this._draggingKfIdx >= 0) {
        this._draggingKfIdx = -1;
        this.mainCanvas.style.cursor = 'cell';
      }
      if (this.draggingObjId) {
        this.draggingObjId = null;
        this.controls.enabled = true;
        this.mainCanvas.style.cursor = 'grab';
      }
    });
  }

  _resize() {
    const rect = this.mainCanvas.getBoundingClientRect();
    this.mainCssW = Math.max(300, Math.floor(rect.width));
    this.mainCssH = Math.max(150, Math.floor(rect.height));
    this.renderer.setSize(this.mainCssW, this.mainCssH, false);
    this.mainCamera.aspect = this.mainCssW / this.mainCssH;
    this.mainCamera.updateProjectionMatrix();
  }

  setState(frame) {
    this.state = frame;
    this._syncSceneFromState(frame);
  }

  _syncSceneFromState(frame) {
    const emb = frame.embodiment;
    if (!emb) return;
    const robot = emb.robot;

    // 1. Update exact 7-DOF Franka Emika Panda joint angles!
    const q = robot.joint_angles || [];
    for (let i = 0; i < Math.min(7, q.length); i++) {
      if (this.jointNodes[i]) this.jointNodes[i].rotation.z = q[i];
    }
    const fSlide = robot.finger_slide !== undefined ? robot.finger_slide : 0.036;
    if (this.leftFingerSlide) this.leftFingerSlide.position.y = fSlide;
    if (this.rightFingerSlide) this.rightFingerSlide.position.y = fSlide;

    // Update Franka status LED ring color (Blue=normal, Green=grasping, Red=E-Stop)
    if (this.frankaMaterials && this.frankaMaterials.light_blue) {
      const led = this.frankaMaterials.light_blue;
      if (robot.estop) {
        led.color.setHex(0xef4444);
        led.emissive.setHex(0xdc2626);
      } else if (robot.held_object) {
        led.color.setHex(0x10b981);
        led.emissive.setHex(0x059669);
      } else {
        led.color.setHex(0x0ea5e9);
        led.emissive.setHex(0x0284c7);
      }
    }

    // 2. Sync 3D props positions & pouring tilt
    for (const [oid, odata] of Object.entries(emb.objects)) {
      const mesh = this.objectMeshes[oid];
      if (!mesh) continue;
      mesh.position.set(odata.pos[0], odata.pos[1], odata.pos[2]);
      if (odata.grasped && robot.wrist_tilt) {
        mesh.rotation.y = robot.wrist_tilt;
      } else {
        mesh.rotation.y = 0;
      }
    }

    // Pouring liquid animation
    if (robot.wrist_tilt > 0.35 && robot.held_object) {
      const ee = robot.ee_pos;
      this.pourStream.visible = true;
      this.pourStream.position.set(ee[0] + 0.055, ee[1], Math.max(0.08, ee[2] - 0.085));
      this.pourStream.rotation.y = 0.22;
    } else {
      this.pourStream.visible = false;
    }

    // 3. Sync dynamic human hand obstacle
    const obs = emb.obstacle;
    if (obs && obs.active) {
      this.obstacleGroup.visible = true;
      this.obstacleGroup.position.set(obs.pos[0], obs.pos[1], obs.pos[2]);
      const pulse = 1.0 + 0.04 * Math.sin(performance.now() * 0.008);
      this.safetyWire.scale.setScalar(pulse);
    } else {
      this.obstacleGroup.visible = false;
    }

    // 4. Sync volumetric 3D JEPA CEM Rollout Fan
    this._rebuildJEPARollouts(frame.jepa);

    // 5. Sync 5-Finger Articulated Dexterous Hand on Franka wrist flange (zero mesh clipping!)
    const dh = emb.dexhand;
    if (dh && this.dexHandGroup) {
      const mounted = Boolean(dh.mounted_on_arm);
      this.dexHandGroup.visible = mounted;
      if (this.frankaHandHousing) this.frankaHandHousing.visible = !mounted;
      if (this.leftFingerBase) this.leftFingerBase.visible = !mounted;
      if (this.rightFingerBase) this.rightFingerBase.visible = !mounted;
      // Keep RealSense D435i wrist camera cleanly bolted on dorsal wrist collar when DexHand mounted
      if (this.rsGroup && this.rsBracket && this._wristCamBaseQuat) {
        if (mounted) {
          this.rsGroup.position.set(-0.052, 0, 0.026);
          this.rsBracket.position.set(0.016, 0, -0.006);
          this.wristCamera.position.set(-0.058, 0, 0.048);
          this.wristCamera.quaternion.copy(this._wristCamBaseQuat);
          this.wristCamera.rotateX(0.22);
        } else {
          this.rsGroup.position.set(0.052, 0, 0.032);
          this.rsBracket.position.set(-0.014, 0, -0.008);
          this.wristCamera.position.set(0.056, 0, 0.030);
          this.wristCamera.quaternion.copy(this._wristCamBaseQuat);
          this.wristCamera.rotateX(-0.34);
        }
      }
      if (mounted) {
        const j = dh.joints_6dof || [0, 0, 0, 0, 0, 0.25];
        const forces = dh.finger_forces_n || [0, 0, 0, 0, 0];
        // When holding a physical tabletop object, stop finger curl right on the object's outer surface!
        const holdScale = robot.held_object ? 0.62 : 1.0;
        for (let i = 0; i < 4; i++) {
          const f = this.dexFingers[i];
          if (!f) continue;
          const flex = Math.max(0, Math.min(1, (j[i] || 0) * holdScale));
          // Smooth non-self-intersecting 3-phalanx C-arch curl toward +X
          f.mcp.rotation.y = flex * 0.94;
          f.pip.rotation.y = flex * 0.94;
          if (f.dip) f.dip.rotation.y = flex * 0.66;
          const forceGlow = Math.min(1.6, 0.18 + (forces[i] || 0) * 0.25);
          f.tipMat.emissiveIntensity = forceGlow;
          f.tipMat.emissive.setHex((forces[i] || 0) > 0.35 ? 0x10b981 : 0x0ea5e9);
        }
        if (this.dexThumbCmc && this.dexThumbAbd && this.dexThumbIp) {
          const tFlex = Math.max(0, Math.min(1, (j[4] || 0) * (robot.held_object ? 0.58 : 1.0)));
          const tAbd = Math.max(0, Math.min(1, j[5] ?? 0.25));
          // Wide natural lateral splay when open; clean non-penetrating opposition for OK/pinch/grasp!
          this.dexThumbCmc.rotation.y = 0.14 + 0.78 * tAbd;
          this.dexThumbAbd.rotation.x = -0.92 + 0.78 * tAbd + 0.24 * tFlex;
          this.dexThumbIp.rotation.x = 0.45 * tFlex;
          const tf = forces[4] || 0;
          this.dexThumbTipMat.emissiveIntensity = Math.min(1.6, 0.18 + tf * 0.25);
          this.dexThumbTipMat.emissive.setHex(tf > 0.35 ? 0x10b981 : 0x0ea5e9);
        }
        if (this.dexPalmLed) {
          this.dexPalmLed.material.color.setHex(dh.estop ? 0xef4444 : dh.total_force_n > 0.4 ? 0x10b981 : 0x38bdf8);
        }
      }
    }

    // 6. Sync Official 15-DOF Pollen Robotics / NVIDIA Microduck CAD Desktop Robot!
    const dr = emb.desktop_robot;
    if (dr && this.duckRoot) {
      this.duckRoot.visible = dr.visible !== false;
      const p = dr.pos || [-0.36, 0.14, 0];
      this.duckRoot.position.set(p[0], p[1], p[2] || 0);
      this.duckRoot.rotation.z = dr.yaw || 0;

      if (dr.colorway && dr.colorway !== this.microduckColorway && this.microduckLoaded) {
        this.setMicroduckColorway(dr.colorway);
      }

      if (this.microduckLoaded) {
        if (this.duckRigAnchor) {
          this.duckRigAnchor.rotation.x = (dr.body_roll || 0) * 0.85;
          this.duckRigAnchor.rotation.y = (dr.body_pitch || 0) * 0.85;
        }

        // Map backend gait/behavior deltas onto official MJCF STAND pose with verified world-axis signs!
        const lj = dr.leg_joints || [0, 0, -0.24, 0.48, -0.24, 0, 0, -0.24, 0.48, -0.24];
        const lHipYaw   = -(lj[0] || 0);
        const lHipRoll  = -0.087266 + (lj[1] || 0);
        const lHipPitch = -0.457924 + ((lj[2] ?? -0.24) + 0.24) * 0.85;
        const lKnee     = -0.004940 + ((lj[3] ??  0.48) - 0.48) * 0.90;
        const lAnkle    =  0.452984 + ((lj[4] ?? -0.24) + 0.24) * 0.85;

        const rHipYaw   = -(lj[5] || 0);
        const rHipRoll  =  0.087266 + (lj[6] || 0);
        const rHipPitch =  0.457924 - ((lj[7] ?? -0.24) + 0.24) * 0.85;
        const rKnee     =  0.004940 - ((lj[8] ??  0.48) - 0.48) * 0.90;
        const rAnkle    = -0.452984 - ((lj[9] ?? -0.24) + 0.24) * 0.85;

        this._setMicroduckJoint('left_hip_yaw', lHipYaw);
        this._setMicroduckJoint('left_hip_roll', lHipRoll);
        this._setMicroduckJoint('left_hip_pitch', lHipPitch);
        this._setMicroduckJoint('left_knee', lKnee);
        this._setMicroduckJoint('left_ankle', lAnkle);
        this._setMicroduckJoint('right_hip_yaw', rHipYaw);
        this._setMicroduckJoint('right_hip_roll', rHipRoll);
        this._setMicroduckJoint('right_hip_pitch', rHipPitch);
        this._setMicroduckJoint('right_knee', rKnee);
        this._setMicroduckJoint('right_ankle', rAnkle);

        const hj = dr.head_joints || [0, 0, 0, 0];
        this._setMicroduckJoint('neck_pitch', 0.349066 - (hj[0] || 0));
        this._setMicroduckJoint('head_pitch', 0.349066 + (hj[1] || 0));
        this._setMicroduckJoint('head_yaw', hj[2] || 0);
        this._setMicroduckJoint('head_roll', -(hj[3] || 0));

        // Articulated 1-DOF grasping lower jaw around physical RANSAC-fitted axle boss!
        if (this.duckJawPivot) {
          const beakOpen = Math.max(0, Math.min(1, dr.beak || 0));
          this.duckJawPivot.quaternion.setFromAxisAngle(this.duckJawAxis, this.duckJawMaxOpen * beakOpen);
        }

        // Auto-plant lowest stance sole flush on the optical table (z = 0.000)
        this._groundMicroduckToTable();
      }

      // Live gaze sightline from central camera eye when tracking a tabletop object
      if (this.duckGazeLine) {
        if (dr.active_behavior === 'look_at' && dr.look_at_pos) {
          let headPos = new THREE.Vector3(p[0], p[1], (p[2] || 0) + 0.235);
          if (this.duckHeadRef) {
            this.duckRoot.updateMatrixWorld(true);
            const hw = this.duckHeadRef.getWorldPosition(new THREE.Vector3());
            headPos = this.world.worldToLocal(hw);
          }
          const tgtPos = new THREE.Vector3(dr.look_at_pos[0], dr.look_at_pos[1], dr.look_at_pos[2]);
          this.duckGazeLine.geometry.setFromPoints([headPos, tgtPos]);
          this.duckGazeLine.visible = true;
        } else {
          this.duckGazeLine.visible = false;
        }
      }
    }

    // 7. Sync Active Multi-Terrain Environment (if switched via Voice / REST API)
    const envObj = emb.environment;
    if (envObj && envObj.active_env && envObj.active_env !== this.activeEnvId) {
      this.setEnvironment(envObj.active_env, true);
    }

    // 8. Sync Channel 4: Official 12-DOF Unitree Go2 / B2 Quadruped CAD!
    const qd = emb.quadruped;
    if (qd && this.go2Root) {
      this.go2Root.visible = qd.visible !== false;
      const qp = qd.pos || [1.02, 0.14, -0.74];
      this.go2Root.position.set(qp[0], qp[1], qp[2]);
      this.go2Root.rotation.z = qd.yaw || 0;

      if (this.go2RigAnchor) {
        const sc = qd.chassis_scale || 1.0;
        this.go2RigAnchor.scale.setScalar(sc);
        this.go2RigAnchor.position.z = (qd.body_height || 0.315) * sc;
        this.go2RigAnchor.rotation.x = qd.body_roll || 0;
        this.go2RigAnchor.rotation.y = qd.body_pitch || 0;
      }

      if (this.go2Loaded && Array.isArray(qd.joints_12) && qd.joints_12.length >= 12) {
        for (let i = 0; i < 12; i++) {
          this._setGo2Joint(this.go2JointNames[i], qd.joints_12[i]);
        }
        // Exact paw-to-terrain grounding so lowest stance rubber paw hugs stairs/ramps/rocks/floors with 0mm gap!
        const airborne = qd.gait_mode === 'jump' && !(qd.foot_contacts?.FL || qd.foot_contacts?.FR || qd.foot_contacts?.RL || qd.foot_contacts?.RR);
        if (!airborne && this.go2FootCalves.length === 4 && this.go2RigAnchor) {
          this.go2Root.updateMatrixWorld(true);
          const probes = [new THREE.Vector3(0, 0, -0.235), new THREE.Vector3(0, 0, -0.025)];
          let minClearance = Infinity;
          for (const calfNode of this.go2FootCalves) {
            for (const lp of probes) {
              const pwScene = lp.clone().applyMatrix4(calfNode.matrixWorld);
              const pwWorld = this.world.worldToLocal(pwScene);
              const gz = evalTerrainHeight(this.activeEnvId, pwWorld.x, pwWorld.y, 'quadruped');
              const clearance = pwWorld.z - gz;
              if (clearance < minClearance) minClearance = clearance;
            }
          }
          if (Number.isFinite(minClearance) && Math.abs(minClearance) < 0.28) {
            this.go2RigAnchor.position.z -= minClearance;
          }
        }
      }

      if (this.go2LidarLed) {
        this.go2LidarLed.color.setHex(
          qd.estop ? 0xef4444 : qd.gait_mode === 'trot' || qd.gait_mode === 'walk' ? 0x10b981 : 0x38bdf8
        );
      }
    }
  }

  _rebuildJEPARollouts(jepa) {
    while (this.jepaGroup.children.length > 0) {
      const ch = this.jepaGroup.children.pop();
      if (ch.geometry) ch.geometry.dispose();
      if (ch.material) ch.material.dispose();
    }
    this.goalReticle.visible = false;
    if (!jepa || !jepa.candidate_3d_paths) return;

    for (const cand of jepa.candidate_3d_paths) {
      const pts = (cand.path || []).map((p) => new THREE.Vector3(p[0], p[1], p[2]));
      if (pts.length < 2) continue;

      if (cand.elite) {
        const curve = new THREE.CatmullRomCurve3(pts);
        const tubeGeo = new THREE.TubeGeometry(curve, 18, 0.0042, 8, false);
        const tubeMat = new THREE.MeshBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.92 });
        this.jepaGroup.add(new THREE.Mesh(tubeGeo, tubeMat));

        const endPt = pts[pts.length - 1];
        this.goalReticle.position.copy(endPt);
        this.goalReticle.visible = true;
      } else {
        const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
        const color = cand.collision ? 0xef4444 : 0xa855f7;
        const opacity = cand.collision ? 0.65 : 0.28;
        const lineMat = new THREE.LineBasicMaterial({ color, transparent: true, opacity });
        this.jepaGroup.add(new THREE.Line(lineGeo, lineMat));
      }
    }
  }

  // Render synchronized Dual-View Sim2Real Cameras using the SAME WebGL2 context
  // (guarantees 100% shared PBR RoomEnvironment IBL, shadows, and textures with zero overhead!)
  _renderDualSim2RealViews() {
    if (!this.exoCanvas || !this.wristCanvas || !this.mainCssW || !this.mainCssH) return;

    const dpr = this.renderer.getPixelRatio();
    const aspect = this.exoCanvas.width / Math.max(1, this.exoCanvas.height);
    const subCssW = Math.min(this.mainCssW, 380);
    const subCssH = Math.min(this.mainCssH, Math.max(100, Math.round(subCssW / aspect)));
    const subPxW = Math.max(64, Math.floor(subCssW * dpr));
    const subPxH = Math.max(40, Math.floor(subCssH * dpr));
    const srcY = Math.max(0, this.mainCanvas.height - subPxH);

    this.exoCamera.aspect = subCssW / subCssH;
    this.exoCamera.updateProjectionMatrix();
    this.wristCamera.aspect = subCssW / subCssH;
    this.wristCamera.updateProjectionMatrix();

    // Hide calibration helper & raw JEPA ribbons unless JEPA-Attention mode is selected
    const prevJepaVis = this.jepaGroup.visible;
    const prevReticleVis = this.goalReticle.visible;
    const prevExoRigVis = this.exoRigGroup.visible;
    const prevHelperVis = this.exoHelper.visible;
    const prevTeachVis = this.teachGroup ? this.teachGroup.visible : false;
    const prevBg = this.scene.background;

    this.exoHelper.visible = false;
    this.exoRigGroup.visible = false;
    if (this.teachGroup) this.teachGroup.visible = false;
    this.jepaGroup.visible = this.sim2realMode === 'jepa_attn';
    this.goalReticle.visible = this.sim2realMode === 'jepa_attn' && prevReticleVis;

    if (this.sim2realMode === 'depth') {
      this.scene.overrideMaterial = this.depthMaterial;
      this.scene.background = new THREE.Color('#020409');
    }

    this.renderer.setScissorTest(true);
    this.renderer.setViewport(0, 0, subCssW, subCssH);
    this.renderer.setScissor(0, 0, subCssW, subCssH);

    // 1. Render Exo-Cam (real physical webcam/OpenCV video if attached, else WebGL2 PBR ZED 2i!)
    if (this.externalMedia.exo) {
      this._blitExternalMediaWithPostFX(this.exoCanvas, 'exo', this.externalMedia.exo);
    } else {
      this.renderer.render(this.scene, this.exoCamera);
      this._blitCameraWithPostFX(this.exoCanvas, 'exo', this.exoCamera, 0, srcY, subPxW, subPxH);
    }

    // 2. Render Wrist-Cam (real physical webcam/RealSense if attached, else WebGL2 PBR D435i!)
    if (this.externalMedia.wrist) {
      this._blitExternalMediaWithPostFX(this.wristCanvas, 'wrist', this.externalMedia.wrist);
    } else {
      this.renderer.render(this.scene, this.wristCamera);
      this._blitCameraWithPostFX(this.wristCanvas, 'wrist', this.wristCamera, 0, srcY, subPxW, subPxH);
    }

    this.renderedControlSeq = this.state?.control_seq;
    // Restore full viewport & main scene state
    this.scene.overrideMaterial = null;
    this.scene.background = prevBg;
    this.jepaGroup.visible = prevJepaVis;
    this.goalReticle.visible = prevReticleVis;
    this.exoRigGroup.visible = prevExoRigVis;
    this.exoHelper.visible = prevHelperVis;
    if (this.teachGroup) this.teachGroup.visible = prevTeachVis;
    this.renderer.setScissorTest(false);
    this.renderer.setViewport(0, 0, this.mainCssW, this.mainCssH);
  }

  _blitExternalMediaWithPostFX(targetCanvas, camTag, mediaEl) {
    const ctx = targetCanvas.getContext('2d');
    const w = targetCanvas.width;
    const h = targetCanvas.height;
    try {
      ctx.drawImage(mediaEl, 0, 0, w, h);
    } catch (_) {
      ctx.fillStyle = '#090f1d';
      ctx.fillRect(0, 0, w, h);
    }
    this._drawNeuralOverlaysAndHud(ctx, w, h, camTag, null, true);
  }

  _blitCameraWithPostFX(targetCanvas, camTag, camera, sx, sy, sw, sh) {
    const ctx = targetCanvas.getContext('2d');
    const w = targetCanvas.width;
    const h = targetCanvas.height;
    ctx.drawImage(this.mainCanvas, sx, sy, sw, sh, 0, 0, w, h);

    // Optional Turbo Depth False-Color tint for RGB-D Depth view
    if (this.sim2realMode === 'depth') {
      ctx.save();
      ctx.globalCompositeOperation = 'color';
      const grad = ctx.createLinearGradient(0, 0, w, h);
      grad.addColorStop(0, '#0ea5e9');
      grad.addColorStop(0.5, '#10b981');
      grad.addColorStop(1, '#f59e0b');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, w, h);
      ctx.restore();
    }

    this._drawNeuralOverlaysAndHud(ctx, w, h, camTag, camera, false);
  }

  _drawNeuralOverlaysAndHud(ctx, w, h, camTag, camera, isRealCam) {
    // 1. REAL DINOv2-small 16x16 ViT Saliency Heatmap (computed on Apple M3 Max MPS!)
    if (this.sim2realMode === 'jepa_attn') {
      const hmap = this.realHeatmaps[camTag];
      if (hmap && hmap.length === 16) {
        const cw = w / 16;
        const ch = h / 16;
        ctx.save();
        for (let r = 0; r < 16; r++) {
          for (let c = 0; c < 16; c++) {
            const val = hmap[r][c];
            if (val < 0.35) continue;
            const alpha = Math.min(0.52, (val - 0.30) * 0.72);
            const red = Math.round(Math.min(255, val * 300));
            const green = Math.round(val > 0.65 ? (1.0 - val) * 420 : val * 260);
            const blue = Math.round(Math.max(0, (0.7 - val) * 280));
            ctx.fillStyle = `rgba(${red},${green},${blue},${alpha.toFixed(2)})`;
            ctx.fillRect(c * cw, r * ch, cw + 0.5, ch + 0.5);
          }
        }
        ctx.restore();
      } else if (camera && this.state && this.state.embodiment) {
        this._drawJEPAAttentionOverlay(ctx, w, h, camera);
      }
    }

    // 2. REAL Grounding-DINO Open-Vocabulary 2D Detection Bounding Boxes!
    const dets = this.realDetections[camTag] || [];
    if (dets.length > 0) {
      ctx.save();
      for (const d of dets) {
        const [x1, y1, x2, y2] = d.box_norm;
        const bx = x1 * w, by = y1 * h, bw = (x2 - x1) * w, bh = (y2 - y1) * h;
        ctx.strokeStyle = '#22c55e';
        ctx.lineWidth = 1.8;
        ctx.strokeRect(bx, by, bw, bh);
        const tag = `${d.label} ${Math.round(d.score * 100)}%`;
        ctx.font = '700 10px ui-monospace, Menlo, monospace';
        const tw = ctx.measureText(tag).width + 8;
        ctx.fillStyle = 'rgba(16, 185, 129, 0.88)';
        ctx.fillRect(bx, Math.max(0, by - 14), tw, 14);
        ctx.fillStyle = '#04120c';
        ctx.fillText(tag, bx + 4, Math.max(10, by - 3));
      }
      ctx.restore();
    }

    // 3. Optional Sim2Real Real-World Camera Sensor Noise & Lens Vignette
    if (this.sensorNoise) {
      ctx.save();
      ctx.fillStyle = 'rgba(255,255,255,0.06)';
      for (let i = 0; i < 160; i++) {
        ctx.fillRect(Math.random() * w, Math.random() * h, 1.5, 1.5);
      }
      const vig = ctx.createRadialGradient(w / 2, h / 2, w * 0.28, w / 2, h / 2, w * 0.68);
      vig.addColorStop(0, 'rgba(0,0,0,0)');
      vig.addColorStop(1, 'rgba(0,0,0,0.42)');
      ctx.fillStyle = vig;
      ctx.fillRect(0, 0, w, h);
      ctx.restore();
    }

    // 4. Optical Calibration Reticle & Sim2Real / Real-Cam Frame Telemetry
    ctx.save();
    ctx.strokeStyle = 'rgba(56,189,248,0.42)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(w / 2 - 9, h / 2); ctx.lineTo(w / 2 + 9, h / 2);
    ctx.moveTo(w / 2, h / 2 - 9); ctx.lineTo(w / 2, h / 2 + 9);
    ctx.stroke();

    ctx.fillStyle = 'rgba(5, 10, 20, 0.72)';
    ctx.fillRect(6, h - 20, w - 12, 15);
    ctx.fillStyle = isRealCam ? '#34d399' : '#94a3b8';
    ctx.font = '600 9.5px ui-monospace, Menlo, monospace';
    const tStr = this.state ? `t=${this.state.embodiment.sim_time.toFixed(1)}s` : 't=0.0s';
    const modeTag = isRealCam ? 'REAL-CAM LIVE' : this.sim2realMode.toUpperCase();
    const noiseTag = this.sensorNoise ? '+DR' : '';
    const extra = this.realHeatmaps[camTag] ? 'DINOv2-MPS' : (camTag === 'wrist' ? 'D435i' : 'ZED2i');
    ctx.fillText(`${modeTag}${noiseTag} | ${extra} | ${tStr}`, 11, h - 9);
    ctx.restore();
  }

  _drawJEPAAttentionOverlay(ctx, w, h, camera) {
    // Draw faint ViT-g 14x10 patch grid + highlight active object & obstacle attention patches
    ctx.save();
    ctx.strokeStyle = 'rgba(56,189,248,0.14)';
    ctx.lineWidth = 0.8;
    const cols = 12, rows = 8;
    const pw = w / cols, ph = h / rows;
    for (let c = 1; c < cols; c++) {
      ctx.beginPath(); ctx.moveTo(c * pw, 0); ctx.lineTo(c * pw, h); ctx.stroke();
    }
    for (let r = 1; r < rows; r++) {
      ctx.beginPath(); ctx.moveTo(0, r * ph); ctx.lineTo(w, r * ph); ctx.stroke();
    }

    const projectWorldPt = (arr) => {
      const v = this.world.localToWorld(new THREE.Vector3(arr[0], arr[1], arr[2]));
      v.project(camera);
      if (v.z > 1) return null;
      return [(v.x * 0.5 + 0.5) * w, (-v.y * 0.5 + 0.5) * h];
    };

    const emb = this.state.embodiment;
    for (const [oid, obj] of Object.entries(emb.objects)) {
      const pt = projectWorldPt(obj.pos);
      if (!pt) continue;
      const [sx, sy] = pt;
      if (sx < 0 || sx > w || sy < 0 || sy > h) continue;
      const gx = Math.floor(sx / pw) * pw;
      const gy = Math.floor(sy / ph) * ph;
      ctx.fillStyle = obj.grasped ? 'rgba(16,185,129,0.28)' : 'rgba(56,189,248,0.22)';
      ctx.fillRect(gx, gy, pw, ph);
      ctx.strokeStyle = obj.grasped ? '#10b981' : '#38bdf8';
      ctx.lineWidth = 1.3;
      ctx.strokeRect(sx - 16, sy - 16, 32, 32);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '600 9px monospace';
      ctx.fillText(oid, sx - 15, sy - 19);
    }

    if (emb.obstacle && emb.obstacle.active) {
      const pt = projectWorldPt(emb.obstacle.pos);
      if (pt) {
        ctx.strokeStyle = '#ef4444';
        ctx.lineWidth = 2;
        ctx.strokeRect(pt[0] - 24, pt[1] - 24, 48, 48);
        ctx.fillStyle = 'rgba(239,68,68,0.26)';
        ctx.fillRect(pt[0] - 24, pt[1] - 24, 48, 48);
      }
    }
    ctx.restore();
  }

  render() {
    this.controls.update();
    this.world.updateMatrixWorld(true);
    if (this.exoHelper.visible) this.exoHelper.update();
    // Render Sim2Real Dual-View offscreen passes FIRST, then full Main Viewport on top
    this._renderDualSim2RealViews();
    this.renderer.render(this.scene, this.mainCamera);
  }
}
