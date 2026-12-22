"""Render the validated experiment as a self-contained local comparison viewer."""
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from jepa_lab.protocol_v33 import digest
from jepa_lab.protocol_v45 import OUT,ARMS

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>JEPA v4.5 · LIBERO 40</title>
<style>
*{box-sizing:border-box}body{background:#f4f6fa;color:#14293d;margin:0;font:15px/1.6 system-ui,sans-serif}
main{max-width:1250px;margin:auto;padding:30px 4%}h1{font-size:clamp(24px,4vw,38px);margin:6px 0}
small,.muted{color:#536983}section{background:white;margin:18px 0;padding:16px;border-radius:12px}
input,select,button{font:inherit;color:inherit;background:white;border:1px solid #b9cad6;padding:6px;border-radius:6px}
select,input{max-width:100%;margin:5px}button{cursor:pointer;width:100%;font-size:13px}
button:hover,button:focus{outline:2px solid #3273ce}.s2{background:#daf5e7;color:#10593a}.s1{background:#ffebbf;color:#744700}
.s0{background:#f5e8eb;color:#902441}table{width:100%;border-collapse:collapse;text-align:left}
td,th{padding:9px 5px;border-bottom:1px solid #e2ebf1}td:first-child{min-width:210px}td:not(:first-child){min-width:80px}
#grid{overflow:auto;max-height:65vh}th{position:sticky;top:0;background:#fff}#detail{display:none}
#detail span{display:inline-block;margin:3px;padding:4px 7px;border-radius:6px;background:#e8f1fc}
#stats{font-size:17px;font-weight:600}a{color:#175c90}
</style><main>
<small>KINESIS　 /　 MUJOCO　 /　 LIBERO 40</small><h1>JEPA v4.5　闭环任务对照</h1>
<p>共 4,320 回合，八组独立起点均配对比较 v4.5、v4.1 至 v4.4 及冻结组合。消融与扰动在 510、511 流执行。点击任意结果可查看阶段轨迹。</p>
<section>
<label>随机流<select id="stream"><option>510</option><option>511</option><option>512</option><option>513</option><option>514</option><option>515</option><option>516</option><option>517</option></select></label>
<label>对照<select id="base"><option value="v41">v4.1</option><option value="v42">v4.2</option><option value="v43">v4.3</option><option value="v44">v4.4</option><option value="combo">验证＋放置</option></select></label>
<label>范围<select id="group"><option value="">全部套件</option></select></label>
<label>筛选<select id="filter"><option value="all">全部任务</option><option value="new">无专用模板</option>
<option value="gain">相对所选版本 改善</option><option value="loss">相对所选版本 回退</option>
<option value="unstable">完整策略短暂成功</option><option value="delay">延迟后回退</option></select></label>
<input id="search" type="search" aria-label="搜索指令" placeholder="搜索英文指令">
<p id="stats"></p><small>同起点比较按持续成功、短暂成功、失败排序。短暂成功指首次触发成功，但开爪检查未连续通过十步。</small>
</section>
<section id="detail" aria-live="polite"></section>
<section id="grid"><table><thead><tr id="head"></tr></thead><tbody id="rows"></tbody></table></section>
<p class="muted">阶段标签显示控制器的转换记录，机构专用动作可能没有独立阶段标记。运动误差仅统计活动物体移动超过 30 mm 的窗口。阶段记录不能直接证明物体已被抓起或放稳。</p>
<a href="decisions45.csv">干预收益 CSV</a>　<a href="collisions.csv">碰撞规划 CSV</a>　<a href="lifecycle.csv">生命周期 CSV</a>　<a href="interventions.csv">开爪与 v4.3 干预 CSV</a>　<a href="drops.csv">脱抓记录 CSV</a>　<a href="tasks.csv">任务矩阵 CSV</a>　<a href="summary.json">汇总 JSON</a></main>
<script>
const data=RECORDS,el=id=>document.getElementById(id);
const columns=ARM_KEYS;
const names=['v4.5','v4.1','v4.2','v4.3','v4.4','验证＋放置','仅验证','旧恢复','无夹持门控','无物理验证','无收益门控','无精细放置','无酒瓶调节','无书本调节','无新释放','无碰撞规划','延迟','延迟 v4.1','延迟 v4.2','延迟 v4.3','延迟 v4.4','延迟组合','开爪','开爪 v4.1','开爪 v4.2','开爪 v4.3','开爪 v4.4','开爪组合','开爪无收益门控','低摩擦','低摩擦 v4.1','低摩擦 v4.2','低摩擦 v4.3','低摩擦 v4.4','低摩擦组合','低摩擦旧恢复'];
const levels=['失败','短暂','持续'],rank=r=>Number(r.success)+Number(r.stable);
function add(parent,tag,str){const n=document.createElement(tag);n.textContent=str;parent.append(n);return n}
const all=new Map();
for(const r of data){
 if(!all.has(r.task))all.set(r.task,{});
 const streams=all.get(r.task);(streams[r.init]??={})[r.arm]=r
}
for(const s of new Set(data.map(r=>r.task.split(':')[0])))add(el('group'),'option',s).value=s;

function detail(r,i){
 const box=el('detail');box.replaceChildren();box.style.display='block';
 add(box,'b',r.task+'　'+names[i]+'　起点种子 '+r.seed+'　'+levels[rank(r)]);
 add(box,'p',r.instruction);
 const mm=r.error?r.error[0].toFixed(2):'—';
 add(box,'p','步数 '+r.steps+'　运动误差 '+mm+' mm　重试 '+r.retries+'　阶段回访 '+(r.counts.stage_return||0)+'　学习型等待 '+(r.counts.risk_hold||0)+'　十步检查 '+(r.post.map(x=>x?'✓':'×').join(' ')||'未触发'));
 add(box,'p','强制开爪 '+r.forced+' 步　主动重抓 '+(r.counts.active||0)+'　多帧一致 '+(r.counts.consensus||0)+'　预算阻止重试 '+(r.counts.blocked||0));
 add(box,'p',(r.specialized?'专项技能':'通用控制')+'　低层规划 '+(r.counts.mpc_calls||0)+' 次　阶段规划 '+(r.counts.macro_calls||0)+' 次　阶段门控拒绝 '+r.counts.macro_rejected+' 次');
 const c=r.counts;
 if(c.grant45!==undefined){
   add(box,'p','初抓重试 '+c.acquire44+' 次　重抓 '+c.grant45+' 次　否决 '+c.deny45+' 次　碰撞规划 '+c.plan45+' 步　全部候选受阻 '+c.blocked45+' 步　精细放置 '+(c.book45+c.bottle45)+' 步');
   for(const [t,j,phase,p,v,w,b] of r.decisions45)add(box,'div',t+' 步 · '+phase+' · 夹持概率 '+p.toFixed(3)+' · 收益 '+v.toFixed(3)+(b?' 重抓':' 继续'));
 }else if(c.held44!==undefined){
   add(box,'p','初抓重试 '+c.acquire44+' 次　渐进制动 '+c.brake44+' 步　主动重抓 '+c.grant44+' 次　收益否决 '+c.deny44+' 次　入腔规划 '+c.insert44+' 步　放置调节 '+c.release44+' 步');
   for(const [t,j,p,k] of r.states44)add(box,'span',t+' · '+(j+1)+' · '+p+' · '+k);
   for(const [t,j,p,x,v,s,m,b] of r.events44)add(box,'div',t+' 步 · 收益 '+v.toFixed(3)+' · 不确定度 '+s.toFixed(3)+(b?' 重抓':' 继续'));
 }
 for(const [t,j,p,u] of r.history44)add(box,'div','独立审计 · 第 '+t+' 步 · '+p+' 阶段脱抓 · '+(u===null?'未重获':'第 '+u+' 步重获'));
 if(c.warn43!==undefined&&c.held44===undefined)add(box,'p','预警 '+c.warn43+' 步　确认 '+c.confirmed43+' 步　重抓 '+c.restart43+' 次　入腔 '+c.insert43+' 步　放置调节 '+c.release43+' 步');
 add(box,'p','滑移 '+r.slide.length+' 步　首次主动开爪 '+(r.openings[0]?.[0]??'无'));
 for(const [t,j,k,risk,confirmed,gain,sigma,grant] of r.actions43.filter(a=>a[7]||a[2]!=='recover'||a[4]).slice(0,12))
   add(box,'div','第 '+t+' 步 · '+({recover:'恢复',skill:'放置',insert:'入腔'})[k]+' · 收益 '+gain.toFixed(3)+' ± '+sigma.toFixed(3)+(grant?' 执行':' 未执行'));
 if(c.rl_applied!==undefined)add(box,'p','增益提议 '+c.rl_proposed+' 次　拒绝 '+c.rl_rejected+' 次　执行 '+c.rl_applied+' 次　入腔修正 '+c.correction+' 步　指尖调节 '+c.tip_adjust+' 步　释放等待 '+c.settle42+' 步');
 r.drops.forEach(([t,k],j)=>{if(t!==null)add(box,'div','目标 '+(j+1)+' · 第 '+t+' 步跨阶段分离记录 · '+(k===null?'未确认重新抓起':'第 '+k+' 步再次抓起'))});
 r.evidence.forEach(([name,d,start,signal])=>{if(d)add(box,'div','横向、深度、高度余量（毫米） '+d.map(x=>Math.round(1000*x)).join(' / '));if(signal!==null)add(box,'div','炉面红色占比 '+start.toFixed(3)+' → '+signal.toFixed(3))});
 add(box,'p','低层提议 '+c.proposed+' 次　拒绝 '+c.rejected+' 次　执行 '+c.mpc_change+' 次　轴约束 '+c.axis+' 步　复检 '+c.scans+' 次');
 if(c.force_limit!==undefined)add(box,'p','轴更新 '+c.axis_fit+' 步　力调节 '+c.force_limit+' 步　策略调整 '+c.rl_changes+' 步　释放调节 '+c.settle40+' 步　前置拦截 '+c.denied+' 次');
 if(c.rl41!==undefined&&c.rl_applied===undefined)add(box,'p','局部力调节 '+c.wrench41+' 步　增益调整 '+c.rl41+' 步　延后开爪 '+c.settle41+' 步　视觉复检 '+c.review41+' 次');
 r.reviews.forEach(([name,s,t,v,d])=>add(box,'div',name+' · 完成分 '+s.toFixed(3)+' · 阈值 '+t.toFixed(2)+' · 外观相似度 '+(v===null?'未复检':v.toFixed(2))+' · 目标距离 '+(1000*d).toFixed(1)+' mm'));
 if(r.wrenches.length){
  const err=k=>r.wrenches.reduce((sum,[p,y])=>sum+Math.hypot(...p.slice(k,k+3).map((x,i)=>x-y[i+k])),0)/r.wrenches.length;
  add(box,'p','局部力平均向量误差 '+err(0).toFixed(2)+' N　力矩 '+err(3).toFixed(3)+' N·m')
 }
 r.preconditions.forEach(([step,j,v,p,d,near,pass],i)=>{
  const y=r.required_truth[i];
  add(box,'div','第 '+(step+9)+' 步 · 前置目标 '+(j+1)+(pass?' 放行':' 拦截')+' · 环境判定 '+(y===null?'未知':y?'通过':'失败')+' · 完成分 '+v.toFixed(2)+' · 辅助预测 '+p.toFixed(2)+' · 行程 '+(1000*d).toFixed(1)+' mm');
 });
 if(r.forces.length)add(box,'p','v4.0 总载荷模型抽查 '+r.forces.length+' 次　平均绝对误差 '+(r.forces.reduce((s,[p,y])=>s+Math.abs(p-y),0)/r.forces.length).toFixed(2)+' N');
 const terms={progress:'执行中',missed_grasp:'空抓',lost_load:'失去抓持',misplaced:'放置偏差',mechanism:'机构操作异常',complete:'完成'};
 for(const [step,slot,left,prob,kind] of r.decisions){
   add(box,'div','动作步 '+step+' · 目标 '+(slot+1)+' · 阶段预算 '+left+' 步 · 完成分 '+prob.toFixed(3)+' · 预测为'+terms[kind])
 }
 for(const [step,slot,type,left,score] of r.events){
  const name={check:'完成检查',repeat:'阶段重做',regrasp:'重抓'}[type];
  add(box,'div','动作步 '+step+' · 目标 '+(slot+1)+' · '+name+' · 剩余 '+left+' 步 · '+(type==='regrasp'?'接触分 ':'完成分 ')+score.toFixed(3));
 }
 add(box,'p','终局子任务谓词　'+r.final.map(y=>y===null?'未标注':y?'满足':'未满足').join(' / '));
 for(const [tick,slot,phase] of r.trace)add(box,'span',tick+' · '+(slot+1)+' · '+phase);
 box.scrollIntoView({block:'nearest'})
}
function render(){
 el('detail').style.display='none';el('rows').replaceChildren();
 const counts=[0,0,0,0];let n=0;
 const stream=el('stream').value,cols=Number(stream)<=511?columns:columns.slice(0,6);
 el('head').replaceChildren();
 for(const text of ['任务',...names.slice(0,cols.length)])add(el('head'),'th',text);
 el('filter').querySelector('[value=delay]').disabled=cols.length===6;
 if(cols.length===6&&el('filter').value==='delay')el('filter').value='all';
 for(const [task,streams] of all){
  const a=streams[stream];
  const f=a.full,b=a[el('base').value],mode=el('filter').value;
  if(!task.startsWith(el('group').value)||!f.instruction.includes(el('search').value.toLowerCase()))continue;
  if((mode==='new'&&f.known)||(mode==='gain'&&rank(f)<=rank(b))||(mode==='loss'&&rank(f)>=rank(b))||
     (mode==='unstable'&&rank(f)!==1)||(mode==='delay'&&rank(f)<=rank(a.delay)))continue;
  n++;[f.success,f.stable,b.success,b.stable].forEach((v,i)=>counts[i]+=Number(v));
  const tr=add(el('rows'),'tr',''),first=add(tr,'td','');
  add(first,'small',task+(f.known?'':' · 留出'));add(first,'div',f.instruction);
  cols.forEach((col,i)=>{const r=a[col],k=rank(r),btn=add(add(tr,'td',''),'button',levels[k]);
   btn.className='s'+k;btn.onclick=()=>detail(r,i);btn.setAttribute('aria-label',task+names[i]+levels[k])})
 }
 el('stats').textContent=n+' 项　首次 / 持续成功次数　完整策略　'+counts[0]+' / '+counts[1]+'　　'+el('base').selectedOptions[0].text+'　'+counts[2]+' / '+counts[3]
}
for(const id of ['base','group','filter','search','stream'])el(id).oninput=render;
render()
</script></html>"""


def main():
    summary = json.loads((OUT/"summary.json").read_text())
    rows = []
    keys = "task instruction init arm known success stable steps trace counts error post retries events forced final seed decisions specialized drops evidence reviews wrenches preconditions required_truth forces actions43 openings slide states44 events44 history44 decisions45 plans45".split()
    for suite,expected in summary["files"].items():
        path = OUT/f"{suite}.json"
        if digest(path)!=expected:
            raise ValueError("Revalidate suite before rendering")
        for row in json.loads(path.read_text())["episodes"]:
            rows.append({k:row[k] for k in keys})
    payload = json.dumps(rows,separators=(",",":")).replace("<",r"\u003c")
    (OUT/"index.html").write_text(PAGE.replace("ARM_KEYS",json.dumps(ARMS)).replace("RECORDS",payload))


if __name__=="__main__":
    main()
