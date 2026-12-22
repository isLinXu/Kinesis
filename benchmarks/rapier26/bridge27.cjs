// Accept only batched kinematic tip positions and a single scripted perturbation.
const readline = require('node:readline');
(async()=>{
  const R = await import('@dimforge/rapier3d-compat/rapier.es.js');
  await R.init();
  let sims = [];
  for await (const line of readline.createInterface({input:process.stdin})) {
    const msg = JSON.parse(line);
    if(msg.reset){
      for(const s of sims) s.world.free();
      sims = msg.reset.map(([h,yaw,f])=>{
        const world = new R.World({x:0,y:0,z:-9.81});
        world.timestep = 1/120;
        world.createCollider(R.ColliderDesc.cuboid(.8,.8,.02).setTranslation(0,0,-.02).setFriction(f));
        const box = world.createRigidBody(R.RigidBodyDesc.dynamic().setTranslation(0,0,h+.001)
          .setRotation({x:0,y:0,z:Math.sin(yaw/2),w:Math.cos(yaw/2)}));
        world.createCollider(R.ColliderDesc.cuboid(h,h,h).setMass(.1).setFriction(f),box);
        const tip = world.createRigidBody(R.RigidBodyDesc.kinematicPositionBased().setTranslation(-.08,0,h));
        world.createCollider(R.ColliderDesc.ball(.016).setFriction(.25),tip);
        return {world,box,tip,h};
      });
    }
    const obs = sims.map(({world,box,tip,h},i)=>{
      if(msg.kick) box.applyImpulse({x:0,y:.1*msg.kick[i],z:0},true);
      for(const poses of msg.path || []){
        const [x,y] = poses[i];
        tip.setNextKinematicTranslation({x,y,z:h});
        world.step();
      }
      const p = box.translation(),v = box.linvel();
      return [p.x,p.y,p.z,Math.hypot(v.x,v.y,v.z)];
    });
    process.stdout.write(JSON.stringify(obs)+'\n');
  }
  for(const s of sims) s.world.free();
})();
