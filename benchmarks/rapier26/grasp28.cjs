const readline = require('node:readline');
(async()=>{
  const R = await import('@dimforge/rapier3d-compat/rapier.es.js');
  await R.init();
  const q = ([x,y,z,w]) => ({x,y,z,w});
  let sims = [];
  for await(const line of readline.createInterface({input:process.stdin})){
    const msg = JSON.parse(line);
    if(msg.scene){
      for(const s of sims) s.world.free();
      sims = msg.scene.map(({pos,parts})=>{
        const world = new R.World({x:0,y:0,z:-9.81});
        world.timestep = 1/240;
        world.createCollider(R.ColliderDesc.cuboid(.5,.5,.02).setTranslation(0,0,-.02).setFriction(.6));
        const box = world.createRigidBody(R.RigidBodyDesc.dynamic().setTranslation(...pos));
        for(const [size,offset,rot,mass] of parts)
          world.createCollider(R.ColliderDesc.cuboid(...size).setTranslation(...offset)
            .setRotation(q(rot)).setMass(mass).setFriction(.6),box);
        const tips = [-1,1].map(sign=>{
          const body = world.createRigidBody(R.RigidBodyDesc.kinematicPositionBased().setTranslation(sign*.051,0,.16));
          world.createCollider(R.ColliderDesc.cuboid(.005,.013,.006).setFriction(.7),body);
          return body;
        });
        return {world,box,tips};
      });
    }
    const obs = sims.map(({world,box,tips},i)=>{
      if(msg.kick) box.applyImpulse({x:0,y:.10*msg.kick[i],z:0},true);
      for(const step of msg.path || []){
        const p = step[i];
        tips.forEach((tip,k)=>{
          const [x,y,z] = p.slice(3*k,3*k+3);
          tip.setNextKinematicTranslation({x,y,z});
          tip.setNextKinematicRotation(q(p.slice(6)));
        });
        world.step();
      }
      const p = box.translation(),r = box.rotation(),v = box.linvel();
      return [p.x,p.y,p.z,r.x,r.y,r.z,r.w,Math.hypot(v.x,v.y,v.z)];
    });
    process.stdout.write(JSON.stringify(obs)+'\n');
  }
  for(const s of sims) s.world.free();
})();
