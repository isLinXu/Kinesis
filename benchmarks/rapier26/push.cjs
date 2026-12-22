// Independent rigid body contact benchmark. Only the pusher is commanded.
let R;
const fs = require('node:fs');

function trial(seed, feedback, disturbed) {
  let state = Math.imul(seed, 2654435761);
  const random = () => ((state = (Math.imul(1664525, state) + 1013904223) >>> 0) / 2**32);
  const world = new R.World({x:0, y:-9.81, z:0});
  world.timestep = 1/120;
  const half = .020 + .01*random(), yaw = random()*Math.PI;
  const friction = .25+.45*random(), side = seed%2 ? 1 : -1;
  const pose = (x,z) => ({x,y:half,z});
  world.createCollider(R.ColliderDesc.cuboid(.8,.02,.8).setTranslation(0,-.02,0).setFriction(friction));
  const box = world.createRigidBody(R.RigidBodyDesc.dynamic().setTranslation(0,half+.001,0)
    .setRotation({x:0,y:Math.sin(yaw/2),z:0,w:Math.cos(yaw/2)}).setLinearDamping(.8));
  world.createCollider(R.ColliderDesc.cuboid(half,half,half).setDensity(600).setFriction(friction),box);
  const tip = world.createRigidBody(R.RigidBodyDesc.kinematicPositionBased().setTranslation(-.08,half,0));
  world.createCollider(R.ColliderDesc.ball(.016).setFriction(.25),tip);
  const goal = .24;
  let travel = 0;
  function move(x,z) {
    const p = tip.translation(), n = Math.max(1,Math.ceil(Math.hypot(x-p.x,z-p.z)/.002));
    travel += Math.hypot(x-p.x,z-p.z);
    for(let i=1;i<=n;i++){
      tip.setNextKinematicTranslation(pose(p.x+(x-p.x)*i/n,p.z+(z-p.z)*i/n));
      world.step();
    }
  }
  const rest = () => {for(let i=0;i<48;i++) world.step();};
  rest();
  move(.065,0);
  move(.015,0);
  if (disturbed) box.applyImpulse({x:0,y:0,z:side*box.mass()*(.55+random()*.25)},true);
  rest();
  const displaced = box.translation();
  let attempts = 0;
  if (!feedback) move(goal-half-.016,0);
  else for(let i=0;i<4;i++) {
    const p = box.translation(), dist = Math.hypot(goal-p.x,p.z);
    if(dist<.025) break;
    const dx = (goal-p.x)/dist, dz = -p.z/dist;
    // Move around the object on a clearance arc, then push along the new bearing.
    const t = tip.translation(), a = Math.atan2(t.z-p.z,t.x-p.x);
    const turn = Math.atan2(-dz,-dx)-a;
    const angle = Math.atan2(Math.sin(turn),Math.cos(turn));
    for(let j=0;j<=14;j++) move(p.x+.083*Math.cos(a+angle*j/14),p.z+.083*Math.sin(a+angle*j/14));
    const advance = Math.min(.065,dist)-half-.016;
    move(p.x+advance*dx,p.z+advance*dz);
    rest();
    attempts++;
  }
  rest();
  const end = box.translation(), velocity = box.linvel();
  const mm = 1000*Math.hypot(goal-end.x,end.z,end.y-half);
  const success = mm<=30 && Math.hypot(velocity.x,velocity.y,velocity.z)<.01;
  world.free();
  if(!Number.isFinite(mm)) throw Error('unstable simulation');
  return {seed,feedback,disturbed,half,yaw,friction,displaced,end,mm,attempts,travel,success};
}

(async()=>{
  R = await import('@dimforge/rapier3d-compat/rapier.es.js');
  await R.init();
  const rows = [];
  for(let seed=264000;seed<264128;seed++) for(const disturbed of [false,true])
    for(const feedback of [false,true]) rows.push(trial(seed,feedback,disturbed));
  fs.writeFileSync(process.argv[2],JSON.stringify({engine:R.version(),rows},null,2));
})();
