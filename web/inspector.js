// Review only. No connection to the command socket or hardware APIs.
const $ = id => document.getElementById(id);
const text = (id, value) => { $(id).textContent = value; };
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const colors = {blue_cube:'#6aa5ff', red_mug:'#ff777b', green_bottle:'#49dca5', yellow_glass:'#ffd480', orange_apple:'#ffa35e'};
const labels = {compound_grasp:'连续非凸抓取',multitask_grasp:'多任务异形抓取',foundation_grasp:'多视角斜面抓取',vla_grasp:'VLA 旋转抓取',track:"接近中跟踪",body_0:'物块 1',body_1:'物块 2',body_2:'物块 3',body_3:'物块 4',body_4:'物块 5',body_5:'物块 6',stack_retrieval:'堆叠取件',hold_check:'夹持复核',handoff:'中转',settle:'观测',visual_pick:'视觉抓放',visual_result:'视觉复核',
  approach:'接近',lower:'下降',close:'夹持',lift:'起提',carry:'搬运',place:'放置',release:'释放',retreat:'撤离',
  reopen:'松开复查',withdraw:'退回观测位',reacquire:'重新观测',clear_view:'让出视野',confirm:'确认目标',blue_cube:'蓝块',red_mug:'红杯',green_bottle:'绿瓶',yellow_glass:'黄杯',orange_apple:'苹果',
  push_object:'推动',pick_and_place:'抓放',stack_object:'堆叠',pick_object:'抓取',place_held:'放置',
  push_above:'接近',push_descend:'下降',push_sweep:'推动',push_retreat:'撤离',init:'准备',idle:'待命',
  mission:'任务',move_object:'移动物体',recovery:'恢复',push_retract:'抬升重定位',failure:'失败',verify:'校验',disturbance:'扰动',stop:'停止',resume:'恢复',phase:'阶段'};
const label = s => Object.hasOwn(labels,s) ? labels[s] : s;
const vec = v => Array.isArray(v) && v.length===3 && v.every(Number.isFinite);
const message = (s, bad=false) => {text('message',s); $('message').classList.toggle('bad',bad);};
let data, steps=[], events=[], errors=[], times=[], index=0, selected, timer, branch, version=0, request=0;
let view, scene, loading, comparison;
function hasScene(e){
  const s=e.scene,duck=e.world?.devices?.desktop_robot;
  return Array.isArray(s?.q) && s.q.length===7 && s.q.every(Number.isFinite)
    && Number.isFinite(s.slide) && Number.isFinite(e.state.tilt)
    && (!s.obstacle?.active || vec(s.obstacle.pos)) && (!duck || vec(duck.pos));
}
async function spatial(enabled){
  $('map').hidden=enabled;
  $('stage').hidden=$('home').hidden=!enabled;
  $('plan').classList.toggle('primary',!enabled);
  $('spatial').classList.toggle('primary',enabled);
  if(enabled && !scene){
    try{
      text('spatial','正在载入…');
      loading??=import('./review3d.js').then(m=>m.createReview($('stage')));
      scene=await loading;
      text('spatial','三维场景');
    }catch{
      text('spatial','三维不可用');
      $('spatial').disabled=true;
      message('WebGL 或模型不可用，已切换到俯视轨迹',true);
      return spatial(false);
    }
  }
  redraw();
}
$('spatial').onclick=()=>spatial(true);
$('plan').onclick=()=>spatial(false);
$('home').onclick=()=>scene?.home();
function validate(d) {
  if(d?.schema!==1 || !Array.isArray(d.events) || d.events.length>8192 || d.events.some(e=>!e || !Number.isInteger(e.tick))) throw Error('无法识别的回合格式');
  const frames=d.events.filter(e=>e.kind==='step');
  if(!frames.length || frames.some(e=> !vec(e.state?.ee) || !Number.isFinite(e.state.grip) || !Number.isFinite(e.dt) || e.dt<=0 ||
    (e.world?.prediction?.path && (!Array.isArray(e.world.prediction.path) || e.world.prediction.path.length!==([12,13].includes(d.physics_version)?1:5) || !e.world.prediction.path.every(vec))) ||
    !e.state.objects || !Object.values(e.state.objects).every(vec) || (e.world?.prediction?.ee && !vec(e.world.prediction.ee)))) throw Error('缺少有效的状态帧');
  return frames;
}
function load(d,name,keep=false) {
  const frames=validate(d);
  pause(); version++; branch=null; data=d; index=0; steps=frames; events=[]; times=[]; selected=null;
  let phase='', elapsed=0;
  for(const e of d.events) {
    if(e.kind==='step'){
      elapsed+=e.dt;times.push(elapsed);
      const key=[e.skill_id,e.skill,e.phase].join('/');
      if(key!==phase && e.skill) events.push({kind:'phase',tick:e.tick,skill:e.skill,phase:e.phase});
      phase=key;
    } else if(e.kind!=='revision') events.push(e);
  }
  errors=steps.map(e=>{const pred=e.world?.prediction?.ee;
    return vec(pred)?1000*Math.hypot(...pred.map((v,k)=>v-e.state.ee[k])):null;});
  const peak=Math.max(...errors.filter(Number.isFinite));
  text('peak',Number.isFinite(peak)?'峰值 '+peak.toFixed(1):'该记录无空间预测');
  text('name',name);
  text('info',steps.length+' 步 · '+elapsed.toFixed(2)+' s · '+(d.simulation?'桌面仿真':'含设备反馈'));
  const ok=d.simulation===true && !d.dropped && d.count===d.events.length && d.ticks===steps.length;
  if(!keep){comparison=null;$('switch').hidden=true;}
  for(const id of ['tick','x','y','object','use','clear'])$(id).disabled=false;
  $('spatial').disabled=!frames.every(hasScene);
  $('spatial').title=$('spatial').disabled?'记录缺少关节或场景数据':'拖动旋转，滚轮缩放';
  for(const id of ['branch','audit','loop']) $(id).disabled=!ok;
  if([4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21].includes(d.physics_version)){$('branch').disabled=true;$('loop').disabled=true;}
  $('download').disabled=false;
  $('jump').disabled=!events.some(abnormal);
  $('time').max=steps.length-1;
  $('tick').max=steps.at(-1).tick;
  $('object').replaceChildren(...Object.keys(steps[0].state.objects).map(k=>new Option(label(k),k)));
  if(steps[0].state.objects.blue_cube) $('object').value='blue_cube';
  $('tick').value=steps[Math.floor(steps.length*.32)].tick;
  $('x').value='.16'; $('y').value='.04';
  text('comparison','');
  text('summary',ok?'按原始步长重放并逐步校验。持续成功需再保持 10 步。':'只读记录。硬件或不完整回合无法进行仿真复核。');
  message(ok?'快照已载入 · 不影响实时工作台':'仅查看轨迹',!ok);
  const list=$('events'); list.replaceChildren();
  for(const e of events){
    const btn=document.createElement('button');
    const title=[label(e.goal?.name||e.skill||e.action||e.kind),label(e.goal?.obj_id||e.phase||'')].join(' ');
    for(const [tag,content] of [['span','#'+e.tick],['b',title],['em',e.status||label(e.kind)]]){
      const item=document.createElement(tag);item.textContent=content;
      if(tag==='em')item.className=e.status||'';
      btn.append(item);
    }
    btn.onclick=()=>{pause();seek(e.tick-steps[0].tick,e);};
    list.append(btn);
  }
  if(!events.length)list.textContent='尚无任务事件';
  spatial(!$('spatial').disabled && (!keep || $('map').hidden));
  const first=events.find(abnormal)||events.find(e=>e.kind==='verify')||events[0];
  seek(first?first.tick-steps[0].tick:0,first);
}
function abnormal(e){return ['FAIL','UNKNOWN'].includes(e.status)||e.kind==='failure';}
function pause(){clearTimeout(timer);timer=null;text('play','播放');}
function play(){
  if(!steps.length)return;
  if(timer){pause();return;}
  if(index===steps.length-1)seek(0);
  text('play','暂停');
  function advance(){
    if(index===steps.length-1){pause();return;}
    timer=setTimeout(()=>{seek(index+1);advance();},steps[index].dt*1000/Number($('speed').value));
  }
  advance();
}
function seek(i, event){
  if(!steps.length)return;
  index=clamp(Math.round(i),0,steps.length-1);$('time').value=index;
  const e=steps[index],w=e.world||{};
  const marker=event || events.findLast(x=>x.tick===e.tick && (x.status || x.kind==='recovery')) || events.findLast(x=>x.tick<=e.tick);
  if(marker!==selected){
    selected=marker;
    const list=$('events');
    list.querySelector('.selected')?.classList.remove('selected');
    const button=list.children[events.indexOf(marker)];
    if(button){button.classList.add('selected');list.scrollTop=button.offsetTop-list.firstElementChild.offsetTop-list.clientHeight/2;}
  }
  const reason=marker?.detail;
  const help={GOAL_INVALIDATED:'前置目标已变化，重新安排工作。',STABLE_GOALS:'全部目标连续达标。',REPLAN_AFTER_FAILURE:'校验未通过，重新检查目标。',REGRASP_AFTER_SLIP:'检测到滑脱，减速重抓。',PUSH_RELOCALIZED:'已确认移位，按原目标重算接近点。',VERIFY_RETRY:'后置验证未通过，重新尝试。',PUSH_REPLAN_LIMIT:'连续移位超过恢复上限。',PUSH_GOAL_OUT_OF_REACH:'偏移超出可恢复距离。',PUSH_APPROACH_BLOCKED:'接近点落在避障区域，未执行扫动。',PUSH_OBSERVATION_LOST:'目标观测丢失，已停止推动。',contents_not_observed:'缺少液体转移证据。'};
  text('reason',marker?'#'+marker.tick+' · '+(help[reason]||'')+(reason||label(marker.phase||marker.action||marker.kind)):'当前没有事件');
  text('evidence',JSON.stringify({tick:e.tick,world:w,command:e.command,event:marker},null,2));
  text('ee',e.state.ee.map(n=>n.toFixed(3)).join('  '));
  text('error',errors[index]==null?'—':errors[index].toFixed(1)+' mm');
  text('grip',(100*e.state.grip).toFixed(0)+'%');
  text('source',e.source||'—');
  text('clock',times[index].toFixed(2)+' s');
  const contact=w.prediction?.interaction;
  const measured=e.pads?.length===2 && e.pads.every(p=>Array.isArray(p)&&p.length===2&&p.every(Number.isFinite));
  const load=measured?'指垫法向力 '+e.pads.map(p=>p[0].toFixed(1)).join(' / ')+' N':'';
  const forecast=Number.isFinite(contact?.force)&&Number.isFinite(contact?.relative_z)?
    '预测总力 '+contact.force.toFixed(1)+' N · 相对位移 '+(contact.relative_z*1000).toFixed(2)+' mm':'';
  const stability=Number.isFinite(contact?.separation)&&Number.isFinite(contact?.forces?.[4])?
    '五步失抓评分 '+(100*contact.separation).toFixed(1)+'% · 第五步 '+contact.forces[4].toFixed(1)+' N':'';
  text('phase',[label(e.skill||'idle'),label(e.phase||''),e.command?.source,load,forecast,stability].filter(Boolean).join('  /  '));
  text('step','#'+e.tick+' / '+steps.at(-1).tick);
  redraw();
}
function canvas(id){
  const c=$(id),w=c.clientWidth,h=c.clientHeight,d=window.devicePixelRatio||1;
  if(c.width!==Math.round(w*d)||c.height!==Math.round(h*d)){c.width=Math.round(w*d);c.height=Math.round(h*d);}
  const ctx=c.getContext('2d');ctx.setTransform(d,0,0,d,0,0);ctx.clearRect(0,0,w,h);ctx.font='12px system-ui';
  return [ctx,w,h];
}
function line(c,pts,color,width=1,dash=[]){
  c.beginPath();let move=true;
  for(const p of pts){if(!p){move=true;continue;}if(move)c.moveTo(...p);else c.lineTo(...p);move=false;}
  c.strokeStyle=color;c.lineWidth=width;c.setLineDash(dash);c.stroke();c.setLineDash([]);
}
function dot(c,p,r,color){
  c.beginPath();c.arc(...p,r,0,Math.PI*2);c.fillStyle=color;c.fill();
}
function redraw(){
  if(!steps.length)return;
  const e=steps[index],st=e.state;
  if($('map').hidden){
    scene?.draw(steps,index,branch);
  }else{
    drawMap(e,st);
  }
  drawChart();
}
function drawMap(e,st){
  const [c,w,h]=canvas('map'),s=Math.min((w-66)/1.04,(h-36)/.64);
  const xy=p=>[w/2+p[0]*s,h/2-p[1]*s];
  view={w,h,s};
  c.fillStyle='#738ca7';
  for(let i=-5;i<=5;i++){
    const x=i/10;
    line(c,[xy([x,-.32]),xy([x,.32])],i?'#192d41':'#35516c');
    if(i%2===0)c.fillText(x.toFixed(1),xy([x,0])[0]-9,xy([0,-.32])[1]+14);
  }
  for(let i=-3;i<=3;i++){
    const y=i/10;
    line(c,[xy([-.52,y]),xy([.52,y])],i?'#192d41':'#35516c');
    if(i%2===0)c.fillText(y.toFixed(1),xy([-.52,y])[0]-30,xy([0,y])[1]+4);
  }
  const duck=e.world?.devices?.desktop_robot;
  if(vec(duck?.pos) && Number.isFinite(duck.safety_radius) && duck.safety_radius>0){
    const [x,y]=xy(duck.pos);
    dot(c,[x,y],duck.safety_radius*s,'#ff899422');
    c.fillStyle='#ffadb4';c.fillText('Microduck',x-30,y-10);
  }
  const actual=steps.map(v=>xy(v.state.ee));
  line(c,actual,'#274959',2);
  line(c,actual.slice(0,index+1),'#59dbea',2.6);
  line(c,steps.slice(0,index+1).map(v=>v.world?.prediction?.ee?xy(v.world.prediction.ee):null),'#ffc46b',1.7,[5,4]);
  for(const [name,p] of Object.entries(st.objects)){
    const color=colors[name]||'#90aacf', [x,y]=xy(p);
    line(c,steps.slice(0,index+1).map(v=>v.state.objects[name]?xy(v.state.objects[name]):null),color,1.6);
    dot(c,[x,y],7,color);c.fillStyle='#d9e7fa';c.fillText(label(name),x+(name==='blue_cube'?-34:10),y+(name==='green_bottle'?17:-9));
  }
  if(branch){
    const pts=branch.positions.slice(branch.disturbance.tick).map(xy);
    line(c,pts,'#c49bff',3,[4,2]);dot(c,xy(branch.positions[index]),6,'#c49bff');
  }
  if(e.world?.prediction?.ee)dot(c,xy(e.world.prediction.ee),5,'#ffc46b');
  dot(c,xy(st.ee),8,'#59dbea');dot(c,xy(st.ee),4,'#092236');
}
function drawChart(){
  const [g,W,H]=canvas('chart'),x=i=>2+(W-4)*i/Math.max(1,steps.length-1);
  const peak=Math.max(1,...errors);
  line(g,errors.map((v,i)=>v==null?null:[x(i),H-6-v*(H-15)/peak]),'#59dbea',1.5);
  for(const event of events){
    const xx=x(event.tick-steps[0].tick);
    line(g,[[xx,4],[xx,H]],abnormal(event)?'#ff8994':event.status==='PASS'?'#53dfb2':'#45617b',event.status?2:1);
  }
  line(g,[[x(index),0],[x(index),H]],'#fff',1.5);
}
async function fetchData(example){
  const id=++request;
  try{
    const r=await fetch(example?'/inspector-example.json':'/v1/episode',{cache:'no-store'});
    if(!r.ok)throw Error('读取失败');
    const d=await r.json();
    if(id===request)load(d,example?'示例 · 蓝块推动与红杯受阻':'工作台快照');
  }catch(e){if(id===request)message(e.message,true);}
}
function resetBranch(){
  branch=null;version++;text('comparison','');
  if(comparison && data===comparison.original){comparison=null;$('switch').hidden=true;}
  redraw();
}
async function audit(edit,loop=false){
  if(!data)return;
  pause();
  const payload={episode:data}, id=++version;
  if(edit){
    if(['tick','x','y'].some(k=>!$(k).value || !$(k).checkValidity())){message('请检查步号与坐标范围',true);return;}
    payload.closed_loop=loop;
    payload.disturbance={tick:+$('tick').value,obj_id:$('object').value,x:+$('x').value,y:+$('y').value};
  }
  message('正在隔离仿真中复核…');
  try{
    const res=await fetch('/v1/episode/replay',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    const r=await res.json();if(id!==version)return;
    if(!res.ok)throw Error(r.error);
    const m=r.metrics;
    const ratio=(n,d)=>d?n+'/'+d:'—';
    text('summary','终止技能 '+m.terminal+'　持续成功 '+ratio(m.stable,m.complete_windows)+'　误报 '+ratio(m.false_successes,m.audited_claims));
    if(r.visual)text('summary','视觉证据 '+r.visual.frames+' 帧 · '+(r.visual.verified?'放置已确认':'未确认成功')+' · 物理落位'+(r.visual.settled?'稳定':'未达标'));
    if(r.missions?.length){
      $('summary').textContent+='　任务持续达标 '+r.missions.filter(x=>x.stable&&x.status==='succeeded').length+'/'+r.missions.length;
    }
    if(r.closed_loop){
      const b=r.closed_loop;
      const result=v=>v?'持续达标':'未持续达标';
      const note='所选技能 · 固定命令 '+result(b.fixed_stable)+' → 闭环 '+result(b.stable)+
        ' · 恢复 '+b.recoveries.length+' 次 · #'+b.outcome.tick+' '+b.outcome.status;
      const moved=Math.max(0,...Object.values(b.other_displacement_mm));
      comparison={original:data,name:$('name').textContent,b,note:note+' · 其他物体最大净位移 '+moved+' mm',disturbance:payload.disturbance};
      showFork(true);
    }else if(r.branch){
      comparison=null;$('switch').hidden=true;
      branch=r.branch;
      const b=branch.metrics;
      text('comparison','固定命令 · 持续成功 '+m.stable+' → '+b.stable+'　扰动后未达标的原成功声明 '+b.false_successes+' 次');
      seek(payload.disturbance.tick);
    }
    if(!r.closed_loop)message('已核对原始轨迹 · '+r.ticks+' 步');
  }catch(e){if(id===version)message('复核失败 · '+e.message,true);}
}
$('time').oninput=e=>{pause();seek(+e.target.value);};
$('chart').onclick=e=>{pause();seek(e.offsetX/$('chart').clientWidth*(steps.length-1));};
$('map').onclick=e=>{
  if(!view || $('x').disabled)return;
  $('x').value=clamp((e.offsetX-view.w/2)/view.s,-.47,.47).toFixed(2);
  $('y').value=clamp((view.h/2-e.offsetY)/view.s,-.27,.27).toFixed(2);
  resetBranch();
};
$('play').onclick=play;
$('prev').onclick=()=>{pause();seek(index-1);};
$('next').onclick=()=>{pause();seek(index+1);};
$('jump').onclick=()=>{pause();const f=events.find(e=>abnormal(e)&&e.tick>steps[index].tick)||events.find(abnormal);if(f)seek(f.tick-steps[0].tick,f);};
$('live').onclick=()=>fetchData(false);
$('demo').onclick=()=>fetchData(true);
$('open').onclick=()=>$('file').click();
$('file').onchange=async e=>{
  const file=e.target.files[0];if(!file)return;
  const id=++request;
  try{if(file.size>32000000)throw Error('文件过大');const d=JSON.parse(await file.text());if(id===request)load(d,file.name);}
  catch{message('请打开有效的 Kinesis 回合 JSON（最多 32 MB）',true);}
  e.target.value='';
};
$('download').onclick=()=>{
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:'application/json'}));
  a.download='episode-'+data.episode_id+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000);
};
function showFork(on){
  const {original,name,b,note,disturbance:d}=comparison;
  load(on?b.episode:original,on?'闭环分支 · '+label(b.outcome.skill):name,true);
  for(const k of ['tick','x','y'])$(k).value=d[k];
  $('object').value=d.obj_id;
  for(const id of ['branch','loop','tick','x','y','object','use','clear'])$(id).disabled=on;
  $('switch').hidden=false;
  text('switch',on?'返回原始回合':'查看闭环回合');
  text('comparison',note);
  message(on?'独立仿真 · 干预步 #'+b.fork_tick+' · 保存可导出分支':'原始回合');
  const marker=on?events.find(e=>e.kind==='recovery' && e.tick>=b.fork_tick):null;
  seek(marker?.tick??b.fork_tick,marker);
}
$('switch').onclick=()=>showFork(data===comparison.original);
$('loop').onclick=()=>audit(true,true);
$('audit').onclick=()=>audit(false);
$('branch').onclick=()=>audit(true);
$('use').onclick=()=>{$('tick').value=steps[index].tick;resetBranch();};
$('clear').onclick=resetBranch;
for(const k of ['tick','object','x','y'])$(k).oninput=resetBranch;
window.onresize=redraw;
window.onkeydown=e=>{
  if(['INPUT','SELECT','BUTTON','SUMMARY'].includes(e.target.tagName))return;
  if(e.key===' ')play();else if(e.key==='ArrowLeft')$('prev').click();else if(e.key==='ArrowRight')$('next').click();else return;
  e.preventDefault();
};
fetchData(new URLSearchParams(location.search).has('example'));
