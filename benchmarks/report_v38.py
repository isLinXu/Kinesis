"""Render the validated experiment as a self-contained local comparison viewer."""
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from jepa_lab.protocol_v33 import digest
from jepa_lab.protocol_v38 import OUT

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>JEPA v3.8 · LIBERO 40</title>
<style>
*{box-sizing:border-box}body{background:#f4f6fa;color:#14293d;margin:0;font:15px/1.6 system-ui,sans-serif}
main{max-width:1250px;margin:auto;padding:30px 4%}h1{font-size:clamp(24px,4vw,38px);margin:6px 0}
small,.muted{color:#536983}section{background:white;margin:18px 0;padding:16px;border-radius:12px}
input,select,button{font:inherit;color:inherit;background:white;border:1px solid #b9cad6;padding:6px;border-radius:6px}
select,input{max-width:100%;margin:5px}button{cursor:pointer;width:100%;font-size:13px}
button:hover,button:focus{outline:2px solid #3273ce}.s2{background:#daf5e7;color:#10593a}.s1{background:#ffebbf;color:#744500}
.s0{background:#f5e8eb;color:#902441}table{width:100%;border-collapse:collapse;text-align:left}
td,th{padding:9px 5px;border-bottom:1px solid #e2ebf1}td:first-child{min-width:210px}td:not(:first-child){min-width:80px}
#grid{overflow:auto;max-height:65vh}th{position:sticky;top:0;background:#fff}#detail{display:none}
#detail span{display:inline-block;margin:3px;padding:4px 7px;border-radius:6px;background:#e8f1fc}
#stats{font-size:17px;font-weight:600}a{color:#175c90}
</style><main>
<small>KINESIS　 /　 MUJOCO　 /　 LIBERO 40</small><h1>JEPA v3.8　闭环任务对照</h1>
<p>共 440 回合。前十列使用随机流 A，末列为独立随机流 B。点击任意结果可查看阶段轨迹。</p>
<section>
<label>范围<select id="group"><option value="">全部套件</option></select></label>
<label>筛选<select id="filter"><option value="all">全部任务</option><option value="new">无专用模板</option>
<option value="gain">相对 v3.7 改善</option><option value="loss">相对 v3.7 回退</option>
<option value="unstable">完整策略短暂成功</option><option value="delay">延迟后回退</option></select></label>
<input id="search" type="search" aria-label="搜索指令" placeholder="搜索英文指令">
<p id="stats"></p><small>同起点比较按持续成功、短暂成功、失败排序。短暂成功指首次触发成功，但开爪检查未连续通过十步。</small>
</section>
<section id="detail" aria-live="polite"></section>
<section id="grid"><table><thead><tr id="head"></tr></thead><tbody id="rows"></tbody></table></section>
<p class="muted">阶段标签显示控制器的转换记录，机构专用动作可能没有独立阶段标记。运动误差仅统计活动物体移动超过 30 mm 的窗口。阶段记录不能直接证明物体已被抓起或放稳。</p>
<a href="tasks.csv">任务矩阵 CSV</a>　<a href="summary.json">汇总 JSON</a></main>
<script>
const data=RECORDS,el=id=>document.getElementById(id);
const cols=['full','v37','no_guard','no_verifier','no_mpc','no_budget','no_skill','delay','slip','slip_no_guard','second'];
const names=['完整','v3.7','原脱抓规则','无验证器','无新增 MPC','固定预算','无专项技能','延迟','强制开爪','开爪原规则','完整 B'];
const levels=['失败','短暂','持续'],rank=r=>Number(r.success)+Number(r.stable);
function add(parent,tag,str){const n=document.createElement(tag);n.textContent=str;parent.append(n);return n}
const all=new Map();
for(const r of data){
 if(!all.has(r.task))all.set(r.task,{});
 all.get(r.task)[r.init===389?'second':r.arm]=r
}
for(const s of new Set(data.map(r=>r.task.split(':')[0])))add(el('group'),'option',s).value=s;
for(const text of ['任务',...names])add(el('head'),'th',text);
function detail(r,i){
 const box=el('detail');box.replaceChildren();box.style.display='block';
 add(box,'b',r.task+'　'+names[i]+'　起点种子 '+r.seed+'　'+levels[rank(r)]);
 add(box,'p',r.instruction);
 const mm=r.error?r.error[0].toFixed(2):'—';
 add(box,'p','步数 '+r.steps+'　运动误差 '+mm+' mm　重试 '+r.retries+'　阶段回访 '+(r.counts.revisit||0)+'　学习型等待 '+(r.counts.risk_hold||0)+'　十步检查 '+(r.post.map(x=>x?'✓':'×').join(' ')||'未触发'));
 add(box,'p','强制开爪 '+r.forced+' 步　主动重抓 '+(r.counts.active||0)+'　搜索命中 '+(r.counts.pickup_match||0)+'　预算阻止重试 '+(r.counts.blocked||0));
 add(box,'p',(r.specialized?'专项技能':'通用控制')+'　低层规划 '+(r.counts.mpc_calls||0)+' 次　阶段规划 '+(r.counts.macro_calls||0)+' 次　干预被拦截 '+(r.counts.veto||0)+' 次');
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
 for(const [task,a] of all){
  const f=a.full,b=a.v37,mode=el('filter').value;
  if(!task.startsWith(el('group').value)||!f.instruction.includes(el('search').value.toLowerCase()))continue;
  if((mode==='new'&&f.known)||(mode==='gain'&&rank(f)<=rank(b))||(mode==='loss'&&rank(f)>=rank(b))||
     (mode==='unstable'&&rank(f)!==1&&rank(a.second)!==1)||(mode==='delay'&&rank(f)<=rank(a.delay)))continue;
  n++;[f.success,f.stable,b.success,b.stable].forEach((v,i)=>counts[i]+=Number(v));
  const tr=add(el('rows'),'tr',''),first=add(tr,'td','');
  add(first,'small',task+(f.known?'':' · 留出'));add(first,'div',f.instruction);
  cols.forEach((col,i)=>{const r=a[col],k=rank(r),btn=add(add(tr,'td',''),'button',levels[k]);
   btn.className='s'+k;btn.onclick=()=>detail(r,i);btn.setAttribute('aria-label',task+names[i]+levels[k])})
 }
 el('stats').textContent=n+' 项　随机流 A 的首次 / 持续成功次数　v3.8　'+counts[0]+' / '+counts[1]+'　　v3.7　'+counts[2]+' / '+counts[3]
}
for(const id of ['group','filter','search'])el(id).oninput=render;
render()
</script></html>"""


def main():
    summary = json.loads((OUT/"summary.json").read_text())
    rows = []
    keys = "task instruction init arm known success stable steps trace counts error post retries events forced final seed decisions specialized".split()
    for suite,expected in summary["files"].items():
        path = OUT/f"{suite}.json"
        if digest(path)!=expected:
            raise ValueError("Revalidate suite before rendering")
        for row in json.loads(path.read_text())["episodes"]:
            rows.append({k:row[k] for k in keys})
    payload = json.dumps(rows,separators=(",",":")).replace("<",r"\u003c")
    (OUT/"index.html").write_text(PAGE.replace("RECORDS",payload))


if __name__=="__main__":
    main()
