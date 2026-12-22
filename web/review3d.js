// Read-only adapter for the Studio CAD scene. No command socket or simulation clock.
import * as T from '/vendor/three.module.min.js';
import {PhotorealEmbodiedRenderer} from './renderer3d.js';

export async function createReview(canvas) {
  const studio=new PhotorealEmbodiedRenderer(canvas,null,null,null,true);
  await studio.reviewReady;
  if(!studio.frankaLoaded || !studio.microduckLoaded) throw Error('三维模型载入失败');
  const render=()=>studio.renderer.render(studio.scene,studio.mainCamera);
  studio.controls.addEventListener('change',render);
  studio.controls.saveState();
  function trail(color){
    const line=new T.Line(new T.BufferGeometry(),new T.LineBasicMaterial({
      color,depthTest:false,transparent:true,opacity:.9,toneMapped:false
    }));
    line.renderOrder=5;
    studio.world.add(line);
    return line;
  }
  const actual=trail(0x59dbea),pred=trail(0xffc46b),altered=trail(0xc49bff);
  const future=trail(0xa7fc68);
  const balls=Array.from({length:6},()=>{
    const sphere=new T.Mesh(new T.SphereGeometry(1,16,10),
      new T.MeshBasicMaterial({color:0x56e9ff,transparent:true,opacity:.4,depthTest:false}));
    sphere.renderOrder=6;
    studio.world.add(sphere);
    return sphere;
  });
  const marker=new T.Mesh(new T.SphereGeometry(.012,16,12),
    new T.MeshBasicMaterial({color:0xc49bff,toneMapped:false}));
  studio.world.add(marker);
  const parts=['body_0','body_1','body_2','body_3','body_4','body_5','pad_body_0','pad_body_1'].map(id=>{
    const mesh=new T.Mesh(new T.BoxGeometry(1,1,1),new T.MeshStandardMaterial());
    studio.world.add(mesh);
    return {mesh,id};
  });
  let frames, fork;
  function setPath(line,points){
    line.geometry.dispose();
    line.geometry=new T.BufferGeometry().setFromPoints(points.map(p=>new T.Vector3(...p)));
  }
  function draw(steps,index,branch){
    if(frames!==steps){
      frames=steps;
      setPath(actual,steps.map(e=>e.state.ee));
      pred.visible=steps.every(e=>e.world?.prediction?.ee);
      if(pred.visible)setPath(pred,steps.map(e=>e.world.prediction.ee));
    }
    if(fork!==branch){
      fork=branch;
      if(branch)setPath(altered,branch.positions);
    }
    actual.geometry.setDrawRange(0,index+1);
    pred.geometry.setDrawRange(0,index+1);
    marker.visible=altered.visible=!!branch && index>=branch.disturbance.tick;
    if(marker.visible){
      const start=branch.disturbance.tick;
      altered.geometry.setDrawRange(start,index-start+1);
      marker.position.fromArray(branch.positions[index]);
    }
    const {state:s,scene,world}=steps[index];
    const forecast=world?.prediction?.objects?.[4];
    balls.forEach((sphere,i)=>{
      const pt=forecast?.[i];
      sphere.visible=Array.isArray(pt)&&pt.length===4&&pt.every(Number.isFinite)&&pt[3]>0&&pt[3]<1;
      if(sphere.visible){sphere.position.fromArray(pt);sphere.scale.setScalar(pt[3]);}
    });
    const horizon=world?.prediction?.path;
    future.visible=!!horizon;
    if(horizon)setPath(future,[index?steps[index-1].state.ee:s.ee,...horizon]);
    for(const {mesh,id} of parts){
      const part=scene.boxes?.[id];
      mesh.visible=!!(part && (s.objects[id]||part.pos));
      if(!mesh.visible)continue;
      const partsKey=JSON.stringify(part.pieces);
      if(partsKey!==mesh.userData.partsKey){
        for(const child of [...mesh.children]){mesh.remove(child);child.geometry.dispose();child.material.dispose();}
        mesh.material.visible=!part.pieces;
        if(part.pieces){
          if(!Array.isArray(part.pieces)||part.pieces.length>48)throw Error('无效复合几何');
          for(const block of part.pieces){
            if(!Array.isArray(block)||![4,6].includes(block.length)||!block.every(Number.isFinite))throw Error('无效复合几何');
            const [x,y,z,w,h,d]=block.length===6?block:[block[0],block[1],0,block[2],block[3],1];
            const child=new T.Mesh(new T.BoxGeometry(w,h,d),new T.MeshStandardMaterial({color:part.color}));
            child.position.set(x,y,z);
            mesh.add(child);
          }
        }
        mesh.userData.partsKey=partsKey;
      }
      const cylinder=part.shape==='cylinder';
      const outline=part.outline;
      const key=JSON.stringify(outline);
      if(outline && key!==mesh.userData.outline){
        if(!Array.isArray(outline)||outline.length<3||outline.length>128||
           !outline.every(p=>Array.isArray(p)&&p.length===2&&p.every(Number.isFinite)))throw Error('无效轮廓');
        const shape=new T.Shape(outline.map(([x,y])=>new T.Vector2(x,y)));
        mesh.geometry.dispose();
        mesh.geometry=new T.ExtrudeGeometry(shape,{depth:1,bevelEnabled:false}).translate(0,0,-.5);
        mesh.userData.outline=key;
      }else if(!outline&&(mesh.userData.outline||cylinder!==!!mesh.userData.cylinder)){
        delete mesh.userData.outline;
        mesh.geometry.dispose();
        mesh.geometry=cylinder?new T.CylinderGeometry(.5,.5,1,32).rotateX(Math.PI/2):new T.BoxGeometry(1,1,1);
        mesh.userData.cylinder=cylinder;
      }
      mesh.material.color.set(part.color);
      mesh.position.fromArray(s.objects[id]||part.pos);
      mesh.scale.fromArray(part.size);
      const [w,x,y,z]=part.quat;
      mesh.quaternion.set(x,y,z,w);
    }
    const objects=Object.create(null);
    for(const [id,mesh] of Object.entries(studio.objectMeshes)){
      mesh.visible=Object.hasOwn(s.objects,id);
      if(mesh.visible)objects[id]={pos:s.objects[id],grasped:s.held===id};
    }
    const duck=world?.devices?.desktop_robot;
    studio.setState({embodiment:{
      objects,obstacle:scene.obstacle,desktop_robot:duck||{visible:false},
      robot:{joint_angles:scene.q,finger_slide:scene.slide,ee_pos:s.ee,held_object:s.held,
             wrist_tilt:s.tilt,estop:s.estop}
    }});
    if(studio.mainCssW!==canvas.clientWidth || studio.mainCssH!==canvas.clientHeight)studio._resize();
    render();
  }
  return {draw,home:()=>studio.controls.reset()};
}
