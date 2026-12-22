const $=id=>document.getElementById(id);
const text=(id,s)=>$(id).textContent=s;
const names={blue_cube:'蓝块',red_mug:'红杯',green_bottle:'绿瓶',yellow_glass:'黄杯',orange_apple:'苹果'};
const zones={tray_a:'A 托盘',coaster_b:'B 杯垫',recycle_c:'C 回收盒'};
const words={...names,...zones,would_clamp:'驱动限幅',workspace:'工作区越界',stop:'停止',
  simulation_contact:'仿真推动接触',unverified_skill:'技能未验证',inspect_object:'巡检',pick_and_place:'抓放',place_held:'放置',
  idle:'待命',running:'执行中',cancelled:'已取消',succeeded:'已完成',failed:'失败',unknown:'证据不足',
  missing_reference:'缺少参考标记',observed:'已定位',reference_error:'校验误差过大',disabled:'未启用',
  stale:'画面过期',waiting:'等待画面',no_bridge:'未连接',simulation:'仿真',hil:'模拟桥',physical_declared:'自报实体桥',
  nonphysical_or_unknown_peer:'未确认实体桥',no_table_session:'缺少桌面坐标会话',no_fresh_arm_feedback:'无新鲜机械臂反馈',
  no_camera_profile:'无实拍内参',device_mismatch:'相机不匹配',resolution_mismatch:'分辨率不匹配',
  pose_rejected:'相机位姿校验失败',stationary:'静态核对',tracking:'只读跟踪',aligned:'平面对齐',blocked:'已阻断',
  no_backend_camera:'无后端相机',no_stable_markers:'无稳定物体标记',unpaired_feedback:'相机与反馈未配对',
  missing_goal_markers:'缺少目标物体标记',scene_divergence:'场景偏差超过 25 mm',hold:'已停止',
  STABLE_GOALS:'所有目标连续达标',DISPATCH:'执行当前步骤',GOAL_INVALIDATED:'目标已改变',CANCELLED:'任务已取消',
  REPLAN_AFTER_FAILURE:'等待重新规划',RETRY_LIMIT:'达到重试上限',INTERRUPTED:'已被其他指令中断'};
const label=k=>Object.hasOwn(words,k)?words[k]:k;
const fields=[];
let current,feedback,episode;
for(const [oid,name] of Object.entries(names)){
  const row=document.createElement('div');row.className='goal';
  const zone=document.createElement('select'),after=document.createElement('select'),inspect=document.createElement('input');
  zone.setAttribute('aria-label',name+'目的地');after.setAttribute('aria-label',name+'等待完成');inspect.setAttribute('aria-label',name+'先巡检');
  inspect.type='checkbox';
  zone.add(new Option('跳过',''));after.add(new Option('无',''));
  for(const [k,v] of Object.entries(zones))zone.add(new Option(v,k));
  for(const [k,v] of Object.entries(names))if(k!==oid)after.add(new Option(v,k));
  if(oid==='blue_cube'){zone.value='tray_a';inspect.checked=true;}
  if(oid==='red_mug'){zone.value='coaster_b';after.value='blue_cube';}
  row.append(name,zone,after,inspect);$('goals').append(row);
  fields.push({oid,zone,after,inspect});
}
const goals=()=>({goals:fields.filter(f=>f.zone.value).map(f=>({obj_id:f.oid,zone_id:f.zone.value,
  inspect:f.inspect.checked,after:f.after.value?[f.after.value]:[]}))});
async function api(path,data){
  const response=await fetch('/v1/'+path,data?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}:{cache:'no-store'});
  const result=await response.json();
  if(!response.ok)throw Error(result.error||response.status);
  return result;
}
function note(s,bad=false){text('message',s);$('message').classList.toggle('bad',bad);}
function step(s){return [label(s.name),label(s.args.obj_id),label(s.args.zone_id)].filter(Boolean).join(' · ');}
function draw(objects){
  const svg=$('scene');svg.replaceChildren();
  function add(kind,props,name=''){
    const el=document.createElementNS('http://www.w3.org/2000/svg',kind);
    for(const [k,v] of Object.entries(props))el.setAttribute(k,v);
    el.textContent=name;svg.append(el);
  }
  for(let i=-4;i<=4;i++)add('path',{d:'M'+(270+i*50)+' 10v310',stroke:'#16293c'});
  for(let i=-3;i<=3;i++)add('path',{d:'M10 '+(165-i*50)+'h520',stroke:'#16293c'});
  for(const [name,x,y,w,h] of [['A',.33,.14,.21,.18],['B',.33,-.11,.18,.17],['C',-.35,-.14,.19,.17]]){
    add('rect',{x:270+(x-w/2)*500,y:165-(y+h/2)*500,width:w*500,height:h*500,fill:'none',stroke:'#678eaf','stroke-dasharray':'4 4'});
    add('text',{x:270+(x-w/2)*500+6,y:165-(y+h/2)*500+18,fill:'#8db4d5'},name);
  }
  for(const [k,[x,y]] of Object.entries(objects)){
    add('circle',{cx:270+x*500,cy:165-y*500,r:6,fill:'#59dbea'});
    add('text',{x:270+x*500,y:150-y*500,fill:'white','text-anchor':'middle'},label(k));
  }
  if(!Object.keys(objects).length)add('text',{x:270,y:169,fill:'#9bb3cb','text-anchor':'middle'},'等待稳定标记');
}
async function update(){
  const m=await api('mission');
  current=m;
  const active=m.status==='running';
  $('cancel').disabled=!active;
  $('run').disabled=active;
  text('status',label(m.status));text('reason',label(m.reason));
  text('done',m.satisfied.length+' / '+Object.keys(m.goals).length);
  text('stable',m.stable+' / 10');text('repairs',m.replans);
  $('steps').replaceChildren(...m.remaining.map(s=>{const item=document.createElement('li');item.textContent=step(s);return item;}));
  const f=await api('transfer',goals().goals.length?goals():undefined);
  feedback=f;
  const panda=f.physics==='mujoco';
  text('backend',panda?'MuJoCo · Panda 7 轴':'轻量桌面');
  const loads=Object.entries(f.contacts||{}).map(([id,n])=>label(id)+' '+n.toFixed(2)+' N');
  text('tactile',panda?('夹指接触力 · '+(loads.join(' / ')||'无接触')+' · '+
    (Object.keys(f.lift_thresholds||{}).length?'已加载候选起提条件':'默认起提条件')):'');
  text('run',panda?'启动 MuJoCo 任务':'启动仿真任务');
  $('run').disabled=active||f.arm!=='simulation'||f.blockers.includes('hold');
  text('arm',label(f.arm));text('peer',label(f.peer));text('flags',f.blockers.map(label).join(' · ')||'未发现上述缺项，仍需人工检查');
  const v=f.table,n=Object.keys(v.objects).length;
  draw(v.objects);
  const trial=f.observation, observing=['stationary','tracking'].includes(trial.phase);
  text('cameraInfo',(f.camera_id||'未选定后端相机')+' · '+(v.calibration?
    '留出验证 '+v.calibration.validation_px.toFixed(3)+' px':'未载入内参'));
  $('capture').hidden=!f.camera_id;
  $('loadRig').disabled=observing||f.reference_guard;
  $('observe').disabled=observing||!v.calibration||!v.fresh||!v.tool_xy||f.arm!=='franka_feedback';
  $('endTrial').disabled=!observing;
  $('saveTrial').disabled=trial.phase==='idle';
  text('trialState',trial.phase==='idle'?'等待静态观测':label(trial.phase)+' · '+trial.samples+
    ' 帧 · 最大工具偏差 '+trial.worst_tool_error_mm+' mm '+trial.reason);
  $('vision').replaceChildren(...[label(v.status),n+' / 5 物体',v.age_ms==null?'—':Math.round(v.age_ms)+' ms',
    v.error_mm==null?'—':'校验 '+v.error_mm+' mm'].map(s=>{const el=document.createElement('span');el.textContent=s;return el;}));
  $('enable').disabled=f.reference_guard;
  text('enable',v.enabled?'关闭平面观测':'启用默认标定');
  $('rehearse').disabled=n!==5||running;
  text('notes',Object.entries(v.objects).map(([k,p])=>label(k)+' ('+p.join(', ')+')').join(' · '));
  text('shadow',f.visual_plan?.steps.length?'视觉建议 · '+step(f.visual_plan.steps[0]):f.visual_plan?.status==='satisfied'?'目标标记均在区域内':'');
}
let running=false;
async function poll(){
  try{await update();}catch(e){note(e.message,true);}
  setTimeout(poll,650);
}
function action(id,fn){
  $(id).onclick=async()=>{
    try{await fn();await update();}catch(e){note(e.message,true);}
  };
}
action('run',async()=>{current=await api('mission',goals());note('已启动仿真任务');});
action('cancel',async()=>{await api('mission/cancel',{id:current.id});note('任务已取消');});
action('enable',async()=>{await api('vision/table',{enabled:!feedback.table.enabled});note('已更新标记观测');});
function timing(a){
  const t=a.tcp_timing;
  return t.status==='offline_only'?'末端路径离线重计时 '+t.original_s+' → '+t.duration_s+' s · 峰值 '+t.peak_mps+' m/s':'无法重计时 · '+t.status;
}
action('audit',async()=>{
  text('auditResult','复核中…');
  const a=await api('transfer/audit',{episode:await api('episode')});
  text('auditResult',timing(a)+'。 原始 '+a.steps+' 步 · 峰值指令 '+a.peak_command_mps+' m/s · '+(Object.entries(a.violations).map(([k,v])=>label(k)+' × '+v.count+'（首步 #'+v.first_tick+'）').join(' · ')||'未发现上述限制，未授权实机动作'));
});
action('rehearse',async()=>{
  running=true;$('rehearse').disabled=true;$('save').hidden=true;text('report','正在独立仿真中重建桌面…');
  try{
    const r=await api('transfer/rehearse',goals());
    episode=r.episode;$('save').hidden=false;
    text('report',label(r.mission.status)+' · '+r.audit.steps+' 步 · '+label(r.mission.reason)+'。'+timing(r.audit));
  }catch(e){text('report',e.message);throw e;}finally{running=false;}
});
$('save').onclick=()=>{
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(episode)],{type:'application/json'}));
  a.download='rehearsal-'+episode.episode_id+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000);
};
note('仿真执行与相机预演相互独立');poll();

for(const [oid,name] of Object.entries(names))$('trialTarget').add(new Option(name,oid));
$('loadRig').onclick=()=>$('rig').click();
$('rig').onchange=async e=>{
  const file=e.target.files[0];if(!file)return;
  try{
    if(file.size>64000)throw Error('标定文件过大');
    const raw=JSON.parse(await file.text());
    const payload=raw.profile?raw:{profile:raw};
    await api('vision/table',{...payload,enabled:true});
    note('标定已载入，等待新图像核对');await update();
  }catch(err){note(err.message,true);}finally{e.target.value='';}
};
action('observe',async()=>{
  await api('transfer/observe',{action:'start',target:$('trialTarget').value});
  note('只读观测中');
});
action('endTrial',async()=>{await api('transfer/observe',{action:'stop'});note('已结束观测');});
action('saveTrial',async()=>{
  const data=await api('transfer/observe');
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  a.download='kinesis-observation.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000);
});

async function reviewExamples(){
  const cases=await (await fetch('/servo-example.json')).json();
  function show(which){
    const r=cases[which], rows=r.trace, slider=$('trialFrame'), svg=$('servoPlot');
    slider.max=rows.length-1;slider.value=slider.max;
    for(const k of ['shift','occlusion'])$(k).classList.toggle('primary',k===r.case);
    text('trialEnd',r.phase==='aligned'?'连续 5 帧对齐':'目标丢失 · 已停止');
    text('caseInfo',which?'曲线止于遮挡前的最后有效样本。模拟桥已确认停止。':
      '前 10 帧核对静态位置。黄色区间暂停修正，重新确认目标。拖动滑块查看误差。');
    svg.replaceChildren();
    function draw(tag,attrs,value=''){
      const el=document.createElementNS('http://www.w3.org/2000/svg',tag);
      for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v);
      el.textContent=value;svg.append(el);return el;
    }
    const x=i=>44+i*475/(rows.length-1),y=v=>137-v*2.7;
    for(const n of [0,10,20,30,40]){
      draw('line',{x1:44,x2:520,y1:y(n),y2:y(n),stroke:'#203951'});
      draw('text',{x:14,y:y(n)+4,fill:'#8aa5bd','font-size':12},n);
    }
    let path='',gap=true;
    rows.forEach((v,i)=>{
      if(v.error_mm==null){
        draw('rect',{x:x(i)-6,y:20,width:12,height:117,fill:'#eab65755'});gap=true;
      }else{path+=(gap?'M':'L')+x(i)+' '+y(v.error_mm);gap=false;}
    });
    draw('path',{d:path,stroke:'#59dbea','stroke-width':2.5,fill:'none'});
    const cursor=draw('line',{y1:15,y2:143,stroke:'white'});
    slider.oninput=()=>{
      const i=+slider.value,s=rows[i];
      cursor.setAttribute('x1',x(i));cursor.setAttribute('x2',x(i));
      text('frameNo',(i+1)+' / '+rows.length);
      text('xyError',s.error_mm==null?'重定位':s.error_mm.toFixed(2)+' mm');
      text('delta',s.delta_xy.map(v=>(v*1000).toFixed(2)).join(' / '));
    };
    slider.oninput();
  }
  $('shift').onclick=()=>show(0);$('occlusion').onclick=()=>show(1);show(0);
}
reviewExamples().catch(()=>text('caseInfo','未能读取示例记录'));

action('rgbd',async()=>{
  const r=await api('vision/rgbd');
  const reasons={no_rgbd:'请先选择 RealSense 外部相机',unavailable:'等待配准深度或受支持的镜头模型',
    source_changed:'相机已切换',missing:'未检测到蓝色目标',clipped:'目标超出画面',ambiguous:'存在多个候选',
    depth_dropout:'深度缺失',nonplanar:'未找到可靠平面',occluded:'轮廓不完整',unsupported_shape:'尺寸或长宽比不符'};
  if(r.status!=='observed'){text('rgbdState',reasons[r.status]||label(r.status));return;}
  const rows=r.camera_from_face.slice(0,3);
  text('rgbdState','XYZ (mm) '+rows.map(a=>(a[3]*1000).toFixed(1)).join(' / ')+
    ' · 长轴 '+rows.map(a=>a[0].toFixed(3)).join(' / ')+' · 平面内点 '+r.inliers);
});

async function reviewContact(){
  const data=await (await fetch('/contact-example.json')).json();
  function render(reversed){
    const split=reversed?'reversed_mass':'heldout', m=data[split], example=data.examples[split];
    $('normalSet').classList.toggle('primary',!reversed);
    $('reverseSet').classList.toggle('primary',reversed);
    for(const [id,r] of [['fixedLow',m.low],['fixedHigh',m.high],['retrieved',m.reuse]])
      text(id,r.placed+' / '+r.count);
    text('efforts','放置成功数 / 场景数。每次尝试单指平均设定力 '+[m.low,m.high,m.reuse].map(v=>v.mean_force_n.toFixed(2)).join(' / ')+
      ' N。经验策略共尝试 '+m.reuse.attempts+' 次，含 '+(m.reuse.attempts-m.reuse.count)+' 次重抓。');
    const svg=$('contactPlot');
    svg.replaceChildren();
    if(!example.before){text('diagnosis','本组没有恢复成功的配对样本');return;}
    const add=(tag,attrs,value='')=>{
      const el=document.createElementNS(svg.namespaceURI,tag);
      for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v);
      el.textContent=value;svg.append(el);
    };
    const a=example.before,b=example.after, end=Math.ceil(b.trace.at(-1).t);
    const x=t=>45+t*447/end,y=z=>128-z*850;
    for(const mm of [0,50,100]){
      add('line',{x1:45,x2:492,y1:y(mm/1000),y2:y(mm/1000),stroke:'#263951'});
      add('text',{x:10,y:y(mm/1000)+4,fill:'#9cb0c9','font-size':12},mm);
    }
    for(let i=0;i<=end;i++)add('text',{x:x(i)-4,y:146,fill:'#9cb0c9','font-size':12},i+'s');
    for(const [r,color,left,title] of [[b,'#59dbea',180,'经验复用'],[a,'#ffc46b',305,'固定低力']]){
      add('text',{x:left,y:17,fill:color,'font-size':12},title);
      add('polyline',{points:r.trace.map(v=>[x(v.t),y(v.block[2])].join(',')).join(' '),fill:'none',stroke:color,'stroke-width':2.5});
    }
    add('text',{x:10,y:17,fill:'#9cb0c9','font-size':12},'物块中心高度 · mm');
    text('diagnosis','场景 '+b.seed+' · '+(b.retries?'首次滑落，重新观测后重抓成功。':
      '检索到 '+b.evidence.recovered+' 个增加夹持力后成功的相似案例，首次抓放成功。'));
  }
  $('normalSet').onclick=()=>render(false);
  $('reverseSet').onclick=()=>render(true);
  render(false);
}
reviewContact().catch(()=>text('diagnosis','未能读取物理仿真记录'));

let scanGeneration=0;
function stopScanning(){
  scanGeneration++;
  text('scan','开始观测');
  $('scan').classList.remove('primary');
  $('proposals').style.display='none';
  $('tracks').replaceChildren();
}
async function scanInstances(generation){
  try{
    const r=await api('vision/instances');
    if(generation!==scanGeneration)return;
    const svg=$('proposals'), tags=$('tracks');
    svg.replaceChildren();tags.replaceChildren();
    svg.style.display='none';
    if(r.status==='no_rgbd'){
      stopScanning();text('scanInfo','请选择 RealSense 或用 MuJoCo 后端启动 Studio');return;
    }
    const errors={stale:'画面过期',empty:'未找到独立物体',no_depth:'深度不足',no_support:'未找到桌面',
      out_of_order:'等待新画面',unavailable:'等待配准画面',source_changed:'相机已切换'};
    if(r.status!=='observed')text('scanInfo',errors[r.status]||r.status);
    else{
      svg.style.display='block';svg.removeAttribute('hidden');
      const [w,h]=r.size;svg.setAttribute('viewBox','0 0 '+w+' '+h);
      text('scanInfo',(r.source==='panda_overhead'?'MuJoCo 顶视图':'RealSense')+
        ' · '+r.instances.length+' 个候选 · 编号仅表示轨迹');
      for(const obj of r.instances){
        const [x,y,width,height]=obj.bbox;
        const color='rgb('+obj.rgb.join(',')+')',id=obj.track?'#'+obj.track:'?';
        const box=document.createElementNS(svg.namespaceURI,'rect');
        for(const [k,v] of Object.entries({x,y,width,height,fill:color,'fill-opacity':.42,stroke:color,rx:2}))
          box.setAttribute(k,v);
        const name=document.createElementNS(svg.namespaceURI,'text');
        name.setAttribute('x',x);name.setAttribute('y',Math.max(h*.06,y-3));
        name.setAttribute('font-size',h*.06);name.setAttribute('fill','white');name.textContent=id;
        svg.append(box,name);
        const tag=document.createElement('span');
        tag.textContent=id+' · '+(obj.track?Math.round(obj.height_m*1000)+' mm':'匹配不确定');
        tags.append(tag);
      }
    }
    setTimeout(()=>{if(generation===scanGeneration)scanInstances(generation);},250);
  }catch(e){if(generation===scanGeneration){stopScanning();text('scanInfo',e.message);}}
}
$('scan').onclick=()=>{
  if($('scan').classList.contains('primary')){stopScanning();text('scanInfo','已停止观测');return;}
  $('scan').classList.add('primary');text('scan','结束观测');scanInstances(++scanGeneration);
};
$('queryObjects').onclick=async()=>{
  const prompt=$('vocabulary').value.trim();
  if(!prompt){text('labels','请输入要查找的物体');return;}
  stopScanning();
  $('queryObjects').disabled=true;
  $('scan').disabled=true;
  text('scanInfo','单帧查询 · 不更新实时位姿');text('labels','正在匹配深度与语义…');
  try{
    const r=await api('vision/instances?prompt='+encodeURIComponent(prompt));
    const matches=r.instances.map(o=>(o.track?'#'+o.track:'?')+' '+(o.label==='unknown'?'未知':o.label+' '+Math.round(o.score*100)+'%'));
    text('labels',r.grounding==='unavailable'?'模型尚未就绪，可继续几何跟踪':matches.join(' · ')||'未获取有效候选');
  }catch(e){text('labels',e.message);}
  finally{$('queryObjects').disabled=false;$('scan').disabled=false;}
};

let pickSeed=null, pickIndex=null, pickData=null;
function clearPickResult(){
  $('pickSave').hidden=$('pickStats').hidden=true;
  $('pickAfter').style.display='none';pickData=null;
}
function invalidatePick(){
  pickSeed=pickIndex=null;
  $('pickRun').disabled=$('pickFrames').hidden=true;
  clearPickResult();
}
function choosePick(i){
  pickIndex=i;
  $('pickInput').querySelectorAll('button').forEach((el,j)=>el.classList.toggle('chosen',i===j));
  $('pickRun').disabled=false;
  clearPickResult();
  if($('pickLayout').value==='stack'){text('pickResult','已选'+(i?'右':'左')+'侧堆叠 · 先移走上层，再取出底层');return;}
  text('pickResult','已选中'+('第 '+(i+1)+' 个')+'物块 · 仅驱动独立仿真');
}
async function pickRequest(preview,prompt=''){
  const consensus=$('pickLayout').value==='consensus',shift=consensus||$('pickLayout').value==='shift',detail=shift||$('pickLayout').value==='detail',aligned=detail||$('pickLayout').value==='aligned',unified=aligned||$('pickLayout').value==='unified',volume=unified||$('pickLayout').value==='volume',direct=volume||$('pickLayout').value==='direct',sequence=direct||$('pickLayout').value==='sequence',multitask=$('pickLayout').value==='multitask',foundation=$('pickLayout').value==='foundation',vla=sequence||multitask||foundation||$('pickLayout').value==='vla',semantic=$('pickLayout').value==='semantic',spatial=$('pickLayout').value==='spatial',graph=$('pickLayout').value==='graph',stack=vla||semantic||spatial||graph||$('pickLayout').value==='stack';
  const seed=$('pickSeed').valueAsNumber,dense=$('pickLayout').value==='dense',clutter=dense||$('pickLayout').value==='clutter';
  if(!Number.isInteger(seed)||seed<0||seed>999999){text('pickResult','请输入有效场景编号');return;}
  if(vla)prompt=$(sequence?'sequenceGoal':'vlaGoal').value.trim();
  if(semantic)prompt=$('semanticGoal').value.trim();
  if(!preview&&(pickSeed!==seed||pickIndex===null))return;
  if(preview)invalidatePick();else clearPickResult();
  const controls=[...$('pickPanel').querySelectorAll('button,input,select')];
  controls.forEach(c=>c.disabled=true);
  text('pickResult',preview?'正在读取相机图像…':'正在独立仿真中抓放并复核落点…');
  try{
    const data=await api('vision/pick',preview?{action:'preview',seed,prompt,clutter,dense,graph,spatial,semantic,vla,foundation,multitask,sequence,direct,volume,unified,aligned,detail,shift,consensus,stack:stack&&!vla&&!graph&&!spatial&&!semantic}:
      {action:'run',seed,prompt,clutter,dense,graph,spatial,semantic,vla,foundation,multitask,sequence,direct,volume,unified,aligned,detail,shift,consensus,stack:stack&&!vla&&!graph&&!spatial&&!semantic,selection:pickIndex,mode:$('pickPolicy').value,fault:$(sequence?'sequenceFault':vla?'vlaFault':semantic?'semanticFault':spatial?'spatialFault':stack?'stackFault':'pickFault').value||null});
    if(preview){
      pickSeed=seed;
      $('earlyOpen').disabled=!dense;
      if(!dense && $('pickFault').value==='early_open')$('pickFault').value='';
      $('contactPolicy').disabled=!data.contact_ready;
      if(!data.contact_ready && $('pickPolicy').value==='contact')$('pickPolicy').value='jepa';
      $('riskPolicy').disabled=!data.risk_ready;
      if(!data.risk_ready && $('pickPolicy').value==='risk')$('pickPolicy').value='jepa';
      $('mpcPolicy').disabled=$('calibrated').disabled=!data.calibrated;
      $('pickFrames').hidden=false;
      $('pickBefore').src=data.image;
      $('pickInput').querySelectorAll('button').forEach(b=>b.remove());
      if(!sequence&&!multitask&&data.objects.length!==(dense?6:clutter?4:2)){text('pickResult','未完整检测所有物块，请更换场景');return;}
      if(vla){
        pickIndex=data.spec.index;
        const obj=data.objects[pickIndex];
        const label={red:'红',blue:'蓝',green:'绿',yellow:'黄'}[obj.color];
        if(sequence){
          text('pickResult','已识别 '+data.spec.count+' 项任务 · 首件'+label+'色 · 开口 '+(1000*obj.pose.aperture).toFixed(1)+' mm');
          return;
        }
        if(multitask){
          const task={left:'左区',right:'右区',near_left:'左近区',near_right:'右近区',inspect:'提起检查并归位'}[data.spec.task];
          text('pickResult','已识别'+label+'色物体 → '+task+' · '+data.objects.length+' 个候选 · 开口 '+(1000*obj.pose.aperture).toFixed(1)+' mm');
          return;
        }
        text('pickResult','已识别'+label+'色长条 → '+(data.spec.site?'右区':'左区')+' · '+obj.pose.points+' 个点'+(foundation?' · '+obj.views+' 视角 · Qwen '+Math.round(100*Math.max(...data.spec.vl))+'%':'')+' · 开口 '+(1000*obj.pose.aperture).toFixed(1)+' mm');
        return;
      }
      if(semantic){
        pickIndex=0;
        $('pickRun').disabled=false;
        text('pickResult','已识别'+data.spec.labels.join('、')+' · '+data.spec.goals.length+' 项空间约束');
        return;
      }
      data.objects.forEach(({bbox:[x,y,w,h]},i)=>{
        const b=document.createElement('button');
        b.setAttribute('aria-label','选择第 '+(i+1)+' 个物块');
        b.style.left=((x+w/2)*100/304)+'%';b.style.top=((y+h/2)*100/192)+'%';
        b.onclick=()=>choosePick(i);$('pickInput').append(b);
      });
      if(Number.isInteger(data.selection)){
        choosePick(data.selection);
        if(dense&&!prompt)text('pickResult','已按邻物间隙推荐第 '+(data.selection+1)+' 个物块，可点选更换');
      }
      else text('pickResult',spatial?'点选需要排在左侧的一组物块':prompt?'描述未唯一匹配，请点选物块':'请选择一个物块');
    }else{
      pickData=data.episode;
      $('pickStats').hidden=false;
      $('pickSave').hidden=!data.steps;
      if(data.after&&data.steps){
        $('pickAfter').src=data.after;$('pickAfter').hidden=false;$('pickAfter').style.display='block';
      }
      text('pickSteps',data.steps);text('pickError',data.predicted_mm.toFixed(2)+' mm');text('pickRelock',data.relocks);
      if(vla){
        if(sequence){
          text('pickResult',(data.success?'连续操作成功':'已停止 · '+data.reason)+' · 已完成 '+data.completed+' 项 · 重试 '+data.relocks+' 次'+(detail?' · 点云复核 '+data.checks+' 次 · 补扫 '+data.resurveys+' 次':''));
          return;
        }
        const detour=data.plan.some(e=>e.task==='overpass');
        text('pickResult',data.success?'抓放成功 · '+data.views.length+' 帧视觉反馈'+(detour?' · 已绕行移动障碍物':''):
          '已停止 · '+({vision_lost:'视觉中断',route_blocked:'路径被阻挡',stale_target:'目标观测过期'}[data.reason]||data.reason));
        return;
      }
      if(semantic){
        text('pickRelock',data.corrections);
        text('pickResult',data.success?'双支座复核通过 · 轨迹修正 '+data.corrections+' 次 · 语义重排成功':
          '已停止 · '+(data.reason==='vision_lost'?'跟踪画面缺失':data.reason));
        return;
      }
      if(spatial){
        const names={L1:'左上',L0:'左下',R1:'右上',R0:'右下'};
        const steps=data.plan.filter(e=>e.task==='place').map(e=>names[e.name]+(e.changed?.length?'（检测到移位）':''));
        text('pickRelock',data.replans);
        text('pickResult',steps.join(' → ')+(data.success?' · 四物重排成功':' · 已停止 · '+(data.reason==='incomplete_view'?'观测不足':data.reason)));
        return;
      }
      if(stack){
        const tasks={uncover:'移走上层',retrieve:'取底层',resume_retrieval:'重新定位并续取',verified:graph?'全部落点确认成功':'双落点确认成功'};
        const stopped={checkpoint_lost:'暂存位置异常',retry_budget:'已达重试上限',incomplete_view:'观测不足',neighbor_changed:'邻物移动',lost_grip:'失去夹持',unstable_target:'目标不稳定'};
        text('pickRelock',data.plan.filter(e=>e.task==='resume_retrieval').length);
        text('pickResult',data.plan.map(e=>tasks[e.task]+(graph&&e.task==='uncover'?'第 '+e.remaining.length+' 层':'')).join(' → ')+(data.success?'':' · 已停止 · '+(stopped[data.reason]||data.reason)));
        return;
      }
      const reason={verified:'连续三帧确认放置成功',approach_lost:'接近时目标丢失，已停止',lost_grip:'失去夹持，已停止',moved_too_far:'目标移动超限，已停止',
        placement_unverified:'缺少可靠落位证据',missing_instance:'目标不完整',neighbor_changed:'相邻物体变化',unstable_target:'目标不稳定',
        unsafe_horizon:'预测轨迹均不满足约束，已停止',no_contact:'未形成双侧接触',unreachable:'未到达目标',collision:'碰撞阻断'};
      text('pickResult',(reason[data.reason]||data.reason)+' · '+data.changed+' 步调整动作 · '+data.fallback+' 步回退'+
        (clutter?' · '+data.views.length+' 帧 · 恢复跟踪 '+data.recovered+' 次 · 主动观测 '+data.explorations.length+' 次':'')+
        (['risk','contact'].includes(data.mode)?' · 侧视 '+data.side_views+' 帧 · 补回 '+data.side_recoveries+' 个检测 · 风险调整 '+data.risk_changes+' 步':'')+
        (data.lift_choice?' · 起提上限 '+Math.round(data.lift_choice.limit*1000)+' mm/步 · 近邻失败率估计（常速 / 低速）'+
          [data.lift_choice.normal,data.lift_choice.gentle].map(x=>(x*100).toFixed(1)+'%').join(' / '):'')+
        (data.retry?' · 参考 '+data.retry.witnesses.length+' 条恢复记录重新抓取':''));
    }
  }catch(e){text('pickResult',e.message);}
  finally{
    controls.forEach(c=>c.disabled=false);
    $('pickRun').disabled=pickIndex===null;
  }
}
$('pickLayout').onchange=()=>{
  invalidatePick();
  const consensus=$('pickLayout').value==='consensus',shift=consensus||$('pickLayout').value==='shift',detail=shift||$('pickLayout').value==='detail',aligned=detail||$('pickLayout').value==='aligned',unified=aligned||$('pickLayout').value==='unified',volume=unified||$('pickLayout').value==='volume',direct=volume||$('pickLayout').value==='direct',sequence=direct||$('pickLayout').value==='sequence',multitask=$('pickLayout').value==='multitask',foundation=$('pickLayout').value==='foundation',vla=sequence||multitask||foundation||$('pickLayout').value==='vla',semantic=$('pickLayout').value==='semantic',spatial=$('pickLayout').value==='spatial',graph=$('pickLayout').value==='graph',stack=vla||semantic||spatial||graph||$('pickLayout').value==='stack';
  for(const id of ['pickPrompt','pickFind','pickPolicy','pickFault'])$(id).hidden=stack;
  $('pickAfter').parentElement.querySelector('figcaption').textContent=volume?'放置后 · 多视角融合':'放置后';
  $('pickInput').querySelector('figcaption').textContent=volume?'正面相机':semantic||vla?'初始场景':'点选物块';
  for(const option of $('vlaFault').options)option.disabled=(multitask||foundation)&&['shift','combined'].includes(option.value);
  if($('vlaFault').selectedOptions[0]?.disabled)$('vlaFault').value='';
  $('vlaGoal').hidden=$('vlaFault').hidden=!vla||sequence;
  $('sequenceGoal').hidden=$('sequenceFault').hidden=!sequence;
  $('semanticGoal').hidden=$('semanticFault').hidden=!semantic;
  $('spatialFault').hidden=!spatial;
  $('stackFault').hidden=!stack||spatial||semantic||vla;
  $('doubleDrop').hidden=!graph;
  if(!graph&&$('stackFault').value==='double_drop')$('stackFault').value='';
  text('pickRun',semantic||vla?'执行指令':spatial?'执行四物重排':stack?'移障并取底层':'抓放到 B 区');
  $('alignedTurn').hidden=!aligned;
  $('detailDrop').hidden=$('detailCombo').hidden=!detail;
  if(!detail&&['combo','reacquire'].includes($('sequenceFault').value))$('sequenceFault').value='';
  if(!aligned&&$('sequenceFault').value==='turn')$('sequenceFault').value='';
  text('pickResult',consensus?'接近时核对连续深度帧，读数不稳时暂停重测':shift?'位置随机排列，连续两轮视野丢失后暂停并重新定位':detail?'多视角点云核对夹爪方向和表面法线，视野中断时暂停重扫':aligned?'接近时复查目标姿态，转动后重建并纠偏':unified?'融合多视角深度与共享动作预测，在倾斜支座上抓取':volume?'遮挡下切换视角，支持三维组合物体与多目标任务':direct?'分号分组，组内用 + 自动排序，最多十二项':sequence?'用分号分隔一至六项动作，支持红、蓝、绿三色':multitask?'输入颜色与落区，例如“把红色放到左近区”或“检查蓝色物体”':vla?'输入物体颜色与目标落区，读取场景后确认':semantic?'输入指令并读取场景，确认识别结果后执行':spatial?'点选需要排在左侧的一组物块':stack?'五步接触预测 · 读取场景并点选一组堆叠':'读取场景后，点选目标或输入描述');
};
$('sequenceGoal').oninput=invalidatePick;
$('vlaGoal').oninput=invalidatePick;
$('semanticGoal').oninput=invalidatePick;
$('pickSeed').oninput=invalidatePick;
$('pickPreview').onclick=()=>pickRequest(true);
$('pickNext').onclick=()=>{$('pickSeed').value=Math.floor(Math.random()*1000000);pickRequest(true);};
$('pickFind').onclick=()=>pickRequest(true,$('pickPrompt').value.trim());
$('pickRun').onclick=()=>pickRequest(false);
$('pickSave').onclick=()=>{
  if(!pickData)return;
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(pickData)],{type:'application/json'}));
  a.download='visual-'+pickData.episode_id+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000);
};
