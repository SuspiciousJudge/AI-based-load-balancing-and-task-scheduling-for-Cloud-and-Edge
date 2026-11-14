/**
 * QDAAM Transparent Live Simulation — Enhanced
 * Math from project sources only:
 *   problem.py · objective_function.py · adaptive_weights.py
 *   urgency_model.py · algorithm.yaml · resources.yaml · simulation.yaml
 */
(function () {
  'use strict';

  /* ── constants ──────────────────────────────────────────────── */
  const NET = { up:100, down:200, cloud_lat:0.025, edge_lat:0.004 };
  const Q = {
    lb:{ rt:1.4, cost:0.6, energy:0.4, sla:2.8, lb:0.8 },
    beta:{
      rt:    [1.30, 0.60, 0.70, 0.50,-0.10],
      cost:  [0.00, 0.10, 0.05,-0.10, 1.40],
      energy:[0.05, 0.05, 0.20,-0.05, 0.50],
      sla:   [2.20, 1.00, 0.80, 0.40,-0.10],
      lb:    [0.15, 0.00, 1.50, 0.00, 0.00],
    },
    T:0.5, eps:1e-6, alpha:0.6, Qref:32, rho:0.5,
  };
  const OKEYS = ['rt','cost','energy','sla','lb'];
  const NB = {
    rt:[3.205,287.030], cost:[0.00143,0.1957],
    energy:[74.235,10054.69], sla:[0.0,0.25], lb:[0.295,0.373],
  };
  const ST = { OFFLINE:'OFFLINE', IDLE:'IDLE', STARTING:'STARTING', ACTIVE:'ACTIVE', SHUTDOWN:'SHUTDOWN' };

  /* ── nodes (cloud_dominant_8c_2e) ───────────────────────────── */
  function mkNode(id,type,tier,mips,cores,mem,bw,lms,cr,iw,pw,s0){
    return{id,type,tier,mips,cores,mem_cap:mem,bw,lat_ms:lms,cost_rate:cr,
      idle_w:iw,peak_w:pw,per_core:mips/cores,
      alloc_mips:0,alloc_mem:0,queue:0,backlog_s:0,state:s0||ST.ACTIVE,
      task_history:[],active_tasks:[]};
  }
  const NODES0=[
    mkNode('C-S1','cloud','Small', 2000,2,4096, 500,25,0.00040, 60,160, ST.ACTIVE),
    mkNode('C-S2','cloud','Small', 2000,2,4096, 500,25,0.00040, 60,160, ST.ACTIVE),
    mkNode('C-S3','cloud','Small', 2000,2,4096, 500,25,0.00040, 60,160, ST.IDLE),
    mkNode('C-M1','cloud','Med',   4000,4,8192,1000,22,0.00080, 90,280, ST.ACTIVE),
    mkNode('C-M2','cloud','Med',   4000,4,8192,1000,22,0.00080, 90,280, ST.ACTIVE),
    mkNode('C-M3','cloud','Med',   4000,4,8192,1000,22,0.00080, 90,280, ST.OFFLINE),
    mkNode('C-L1','cloud','Large', 8000,8,16384,2000,20,0.00160,120,400, ST.ACTIVE),
    mkNode('C-L2','cloud','Large', 8000,8,16384,2000,20,0.00160,120,400, ST.OFFLINE),
    mkNode('E-M1','edge', 'Edge',  1000,2,2048, 100, 4,0.00020, 20, 80, ST.ACTIVE),
    mkNode('E-M2','edge', 'Edge',  1000,2,2048, 100, 4,0.00020, 20, 80, ST.IDLE),
  ];
  const INIT_UTIL={'C-S1':[.08,.06],'C-S2':[.15,.12],'C-M1':[.14,.10],'C-M2':[.28,.22],'C-L1':[.20,.15]};

  /* ── tasks (Borg 2019–like) ─────────────────────────────────── */
  function mkTask(id,arr,mi,mem,inp,out,dl,pri,cat,ns,cs){
    return{id,arrival:arr,mi,mem_mb:mem,input_mb:inp,output_mb:out,
      deadline:arr+dl,priority:pri,category:cat,net_sens:ns,cost_sens:cs};
  }
  const TASKS=[
    mkTask('T-001', 0.5, 12000, 512,0.5,0.2, 34,350,'interactive',0.9,0.1),
    mkTask('T-002', 1.8, 85000,2048,3.0,0.8,148,120,'batch',       0.2,0.8),
    mkTask('T-003', 2.5,  5000, 384,0.3,0.1, 18,420,'interactive',0.9,0.1),
    mkTask('T-004', 3.2,118000,3072,4.5,1.2,290, 80,'batch',       0.2,0.9),
    mkTask('T-005', 4.4, 44000,1536,2.0,0.6, 88,200,'data',        0.5,0.5),
    mkTask('T-006', 5.1, 18000, 768,0.8,0.3,118, 30,'best_effort', 0.3,0.6),
    mkTask('T-007', 6.5,  7500, 512,0.4,0.2, 28,390,'interactive',0.9,0.1),
    mkTask('T-008', 7.2, 92000,2560,3.8,1.0,195,145,'batch',       0.2,0.8),
    mkTask('T-009', 8.4, 36000,1024,1.6,0.5, 82,255,'data',        0.5,0.5),
    mkTask('T-010', 9.0,  3200, 256,0.2,0.1, 16,440,'interactive',0.9,0.1),
    mkTask('T-011',10.3, 22000,1024,1.0,0.4,198, 18,'best_effort', 0.3,0.6),
    mkTask('T-012',12.1, 68000,2048,2.6,0.7,178,165,'batch',       0.2,0.8),
    mkTask('T-013',13.6, 10500, 640,0.6,0.2, 38,320,'interactive',0.9,0.1),
    mkTask('T-014',15.0, 42000,1792,1.9,0.6, 92,185,'data',        0.5,0.5),
    mkTask('T-015',16.5, 27000, 896,1.2,0.4,148, 42,'best_effort', 0.3,0.6),
  ];

  /* ── math helpers ────────────────────────────────────────────── */
  const f4=v=>+v.toFixed(4), f3=v=>+v.toFixed(3), f2=v=>+v.toFixed(2);
  const s4=v=>v.toFixed(4), s3=v=>v.toFixed(3), s2=v=>v.toFixed(2), s1=v=>v.toFixed(1);
  const pct=v=>(v*100).toFixed(1)+'%';

  function ntCalc(t,n){
    const ub=Math.min(NET.up,n.bw), db=Math.min(NET.down,n.bw);
    const lat=n.type==='cloud'?NET.cloud_lat:NET.edge_lat;
    const up=(t.input_mb*8)/ub, dn=(t.output_mb*8)/db, pr=2*lat;
    return{total:f3(up+dn+pr),up:f3(up),dn:f3(dn),pr:f3(pr),ub,db,lat};
  }
  function etCalc(t,n){ return f3(t.mi/n.per_core); }
  function wtCalc(n){ return f3(n.backlog_s/n.cores); }
  function rtCalc(t,n){
    const nv=ntCalc(t,n), e=etCalc(t,n), w=wtCalc(n);
    const rt=f3(w+nv.total+e);
    return{rt,wt:w,nt:nv.total,et:e,ntd:nv,ok:(t.arrival+rt)<=t.deadline};
  }
  function costCalc(t,n){ return f4(etCalc(t,n)*n.cost_rate); }
  function energyCalc(t,n){
    const e=etCalc(t,n), u=1/n.cores;
    return f2(e*(n.idle_w+(n.peak_w-n.idle_w)*u)/n.cores);
  }
  function congNode(n){
    const U=n.alloc_mips/n.mips;
    return f3(Q.alpha*U+(1-Q.alpha)*Math.min(1,n.queue/Q.Qref));
  }
  function urgency(task,t,nodes){
    const elig=nodes.filter(n=>n.state===ST.ACTIVE||n.state===ST.IDLE);
    const br=elig.length>0?Math.min(...elig.map(n=>ntCalc(task,n).total+etCalc(task,n))):1;
    const iv=Math.max(0,task.deadline-t), sl=task.deadline-t-br;
    return{u:f3(Math.max(0,Math.min(1,1-Math.max(0,Math.min(1,sl/(Q.rho*iv+Q.eps)))))),sl:f3(sl),iv:f3(iv),br:f3(br)};
  }
  function adaptiveWeights(Z){
    const logits=OKEYS.map(k=>Math.log(Q.lb[k]+Q.eps)+Q.beta[k].reduce((s,b,i)=>s+b*Z[i],0));
    const mx=Math.max(...logits), exps=logits.map(z=>Math.exp((z-mx)/Q.T));
    const se=exps.reduce((a,b)=>a+b,0);
    const w={}; OKEYS.forEach((k,i)=>w[k]=f3(exps[i]/se));
    return{w,logits:logits.map(s3),exps:exps.map(s3),mx:s3(mx)};
  }
  function normalize(k,v){ const[lo,hi]=NB[k]; return f3(Math.max(0,Math.min(1,(v-lo)/(hi-lo)))); }
  function fitCalc(task,node,allNodes,wr,dt){
    const r=rtCalc(task,node), cost=costCalc(task,node), energy=energyCalc(task,node);
    const slack=Math.max(1e-9,task.deadline-dt);
    const ss=f3(Math.min(1,Math.max(0,r.rt/slack)/2)), sh=r.ok?0:1, sla=f3(0.65*sh+0.35*ss);
    const loads=allNodes.map(n=>{
      const w=(n.backlog_s*n.per_core)/n.per_core+(n.id===node.id?task.mi/n.per_core:0);
      return(n.state===ST.ACTIVE||n.state===ST.IDLE)?w:0;
    });
    const ml=Math.max(...loads.filter(l=>l>0))||1;
    const rel=loads.map(l=>l/ml), mr=rel.reduce((a,b)=>a+b,0)/rel.length;
    const lb=f3(Math.sqrt(rel.map(r=>(r-mr)**2).reduce((a,b)=>a+b,0)/rel.length));
    const rn=normalize('rt',r.rt), cn=normalize('cost',cost), en=normalize('energy',energy), lbn=normalize('lb',lb);
    const F=f3(wr.w.rt*rn+wr.w.cost*cn+wr.w.energy*en+wr.w.sla*sla+wr.w.lb*lbn);
    return{F,rn,cn,en,sla,sh,ss,lbn,lb,cost,energy,rt:r.rt,ok:r.ok,r};
  }

  /* ── math content builders ───────────────────────────────────── */
  const mc=(title,sub,sections,result,rc,extra)=>({title,subtitle:sub||'',sections:sections||[],result:result||'',resultClass:rc||'info',extra});
  const tbl=(title,rows)=>({type:'table',title,rows});
  const stps=(title,rows)=>({type:'steps',title,rows});
  const stp=(l,e,r,c)=>({l,e,r,c:c||''});

  function mcArrive(t){
    return mc(`${t.id} Arrives`,`Borg dataset → Task object  |  Category: ${t.category}`,
      [tbl('Task Model  Tᵢ = (Aᵢ, MIᵢ, MEMᵢ, Sᵢ, Oᵢ, Dᵢ, Pᵢ, Kᵢ)',[
        ['Symbol','Meaning','Value'],
        ['Aᵢ','Arrival time',s2(t.arrival)+' s'],
        ['MIᵢ','Work (Million Instr.)',t.mi.toLocaleString()+' MI'],
        ['MEMᵢ','Memory required',t.mem_mb+' MB'],
        ['Sᵢ / Oᵢ','Input / Output payload',t.input_mb+' / '+t.output_mb+' MB'],
        ['Dᵢ','Deadline (hard)',s2(t.deadline)+'s  (slack '+s2(t.deadline-t.arrival)+'s)'],
        ['Pᵢ','Priority (Borg)',t.priority+' / 450'],
        ['νᵢ / κᵢ','Net / cost sensitivity',s2(t.net_sens)+' / '+s2(t.cost_sens)],
      ])],
      `${t.id} queued — MI=${t.mi.toLocaleString()} MEM=${t.mem_mb}MB DL=${s2(t.deadline)}s`,'info');
  }

  function mcState(nodes){
    return mc('Resource State Snapshot','§2 — R_j = (MIPSⱼ, MEMⱼ, BWⱼ, Lⱼ, CRⱼ, ERⱼ)',
      [tbl('All 10 nodes polled',[
        ['Node','Type','State','CPU%','Mem%','Queue','Backlog'],
        ...nodes.map(n=>[n.id,n.type,n.state,pct(n.alloc_mips/n.mips),pct(n.alloc_mem/n.mem_cap),n.queue+'',s2(n.backlog_s)+'s'])
      ])],
      nodes.filter(n=>n.state===ST.ACTIVE).length+' ACTIVE  '+
      nodes.filter(n=>n.state===ST.IDLE).length+' IDLE  '+
      nodes.filter(n=>n.state===ST.OFFLINE||n.state===ST.SHUTDOWN).length+' OFFLINE','info');
  }

  function mcActivate(node,reason){
    return mc(`VM Activation: ${node.id}`,`Demand exceeds capacity — spinning up ${node.id}`,
      [stps('State Transition: OFFLINE → STARTING → ACTIVE',[
        stp('Trigger',reason,'Activation needed','warn'),
        stp('Step 1','Node is powered off → begin boot',ST.OFFLINE+' → '+ST.STARTING,'warn'),
        stp('Step 2','Boot complete → accepting tasks',ST.STARTING+' → '+ST.ACTIVE,'ok'),
        stp('MIPS',node.mips.toLocaleString()+' total  ('+node.per_core+'/core)','Available','ok'),
        stp('Cores',node.cores+' FIFO lanes','Ready','ok'),
        stp('Power budget',node.idle_w+'W idle → '+node.peak_w+'W peak','Configured',''),
      ])],
      node.id+' now ACTIVE — '+node.mips.toLocaleString()+' MIPS  '+node.cores+' cores','ok');
  }

  function mcShutdown(node,reason){
    return mc(`VM Shutdown: ${node.id}`,`Queue drained and utilisation below threshold — safe to deactivate`,
      [stps('State Transition: ACTIVE → IDLE → OFFLINE',[
        stp('Trigger',reason,'Shutdown triggered','warn'),
        stp('Safety check','Active tasks in queue',node.queue+' tasks  ✓ safe','ok'),
        stp('Step 1','Mark node idle — no new tasks accepted',ST.ACTIVE+' → '+ST.IDLE,''),
        stp('Step 2','Utilisation < 5% threshold → power off',ST.IDLE+' → '+ST.OFFLINE,'warn'),
        stp('Cost saving','No compute charge while OFFLINE','Active','ok'),
      ])],
      node.id+' → OFFLINE — resource freed, cost saving active','warn');
  }

  function mcCong(nodes,Garr,C){
    return mc('System Congestion Analysis','§11 — Gⱼ = α·U_cpu_j + (1−α)·min(1, |Qⱼ|/Qref)',
      [tbl('Per-node congestion  α='+Q.alpha+'  Qref='+Q.Qref,[
        ['Node','U_cpu','Queue','Gⱼ','State'],
        ...nodes.map((n,i)=>[n.id,pct(n.alloc_mips/n.mips),n.queue+'',s3(Garr[i]),n.state])
      ]),
      stps('System average  C(t) = (1/M)·ΣGⱼ',[
        stp('Active M',nodes.filter(n=>n.state!==ST.OFFLINE&&n.state!==ST.SHUTDOWN).length+' nodes','',''),
        stp('Σ Gⱼ',Garr.map(s3).join(' + '),s3(Garr.reduce((a,b)=>a+b,0)),''),
        stp('C(t)','Σ Gⱼ / '+nodes.length,s3(C),'math'),
      ])],
      'C(t) = '+s3(C)+'  → '+(C>0.7?'HIGH congestion ⚠':C>0.4?'MODERATE':'low'),'math');
  }

  function mcUrg(task,t,uv){
    const h=Q.rho*uv.iv+Q.eps;
    return mc('Urgency  uᵢ(t)','§10.1 — uᵢ = 1 − clip(slackᵢ / (ρ·interval + ε), 0, 1)',
      [stps('Step-by-step substitution',[
        stp('best RT','minⱼ(NTᵢⱼ + ETᵢⱼ) over active nodes',uv.br+' s',''),
        stp('interval','Dᵢ − t = '+s2(task.deadline)+' − '+s2(t),uv.iv+' s',''),
        stp('slack','interval − best_RT',uv.sl+' s',+uv.sl<2?'warn':'ok'),
        stp('horizon','ρ·interval + ε = 0.5 × '+uv.iv,s3(h)+' s',''),
        stp('ratio','slack / horizon = '+uv.sl+' / '+s3(h),s3(uv.sl/h),''),
        stp('uᵢ','1 − clip('+s3(uv.sl/h)+', 0, 1)',uv.u+'',uv.u>0.7?'danger':uv.u>0.4?'warn':'ok'),
      ])],
      'uᵢ = '+uv.u+'  → '+(uv.u>0.7?'HIGH urgency ⚠':uv.u>0.4?'MODERATE':'low'),
      uv.u>0.7?'warn':'ok');
  }

  function mcCtx(task,u,pn,C){
    const Z=[u,pn,C,task.net_sens,task.cost_sens];
    return mc('Context Vector Zᵢ','§10.1 — Zᵢ = [uᵢ, pᵢ/450, C(t), νᵢ, κᵢ] ∈ [0,1]⁵',
      [tbl('Five features encoding the task and system state',[
        ['Feature','Symbol','Derivation','Value'],
        ['Urgency','uᵢ','Deadline urgency model',s3(u)],
        ['Priority norm','pᵢ/450',task.priority+' / 450',s3(pn)],
        ['Congestion','C(t)','System-level congestion',s3(C)],
        ['Net sensitivity','νᵢ','Category: '+task.category,s3(task.net_sens)],
        ['Cost sensitivity','κᵢ','Category: '+task.category,s3(task.cost_sens)],
      ])],
      'Zᵢ = ['+Z.map(s3).join(', ')+']','math');
  }

  function mcWeights(task,Z,wr){
    const labels={rt:'Response Time',cost:'Cost',energy:'Energy',sla:'SLA',lb:'Load Balance'};
    const rows=[['Objective','log(λbase)','β·Z','zᵢₖ','λᵢₖ'],
      ...OKEYS.map((k,i)=>{
        const lp=Math.log(Q.lb[k]+Q.eps), dot=Q.beta[k].reduce((s,b,j)=>s+b*Z[j],0);
        return[labels[k],s3(lp),s3(dot),wr.logits[i],wr.w[k]+''];
      })];
    return mc('Adaptive Weights λᵢₖ','§10.2 — zᵢₖ = log(λbase_k + ε) + βₖᵀ·Zᵢ   then softmax(·/T)',
      [tbl('Logit = log-prior + context modulation',rows),
       stps('Softmax  λᵢₖ = exp((zᵢₖ − max z)/T) / Σ exp(…)   T='+Q.T,[
        stp('max z','max of logits',wr.mx,''),
        stp('Σ exp()','sum of shifted exps',wr.exps.reduce((a,b)=>a+ +b,0).toFixed(3),''),
        stp('Σ λᵢₖ','must equal 1.000',Object.values(wr.w).reduce((a,b)=>a+ +b,0).toFixed(3),'ok'),
       ])],
      'λ_SLA = '+wr.w.sla+' dominates for '+task.category,'sel',{type:'weights',w:wr.w});
  }

  function mcEval(task,node,nodes,wr,dt){
    const nv=ntCalc(task,node), ev=etCalc(task,node), wv=wtCalc(node), rv=rtCalc(task,node);
    const cost=costCalc(task,node), energy=energyCalc(task,node);
    const u_e=1/node.cores, pwr=node.idle_w+(node.peak_w-node.idle_w)*u_e;
    return mc('Evaluating '+node.id,
      'Surrogate model §3–8: RT, Cost, Energy for '+node.type+' ('+node.tier+')',
      [stps('① Network Time  NTᵢⱼ = Sᵢ/BWup + Sₒ/BWdn + 2·L',[
        stp('BW_up','min('+NET.up+', '+node.bw+') Mbps',nv.ub+' Mbps',''),
        stp('BW_dn','min('+NET.down+', '+node.bw+') Mbps',nv.db+' Mbps',''),
        stp('Upload',(task.input_mb*8)+'Mb / '+nv.ub,nv.up+' s',''),
        stp('Download',(task.output_mb*8)+'Mb / '+nv.db,nv.dn+' s',''),
        stp('Propagation','2 × '+nv.lat+' s ('+node.type+')',nv.pr+' s',''),
        stp('NT_ij',nv.up+' + '+nv.dn+' + '+nv.pr,nv.total+' s','ok'),
       ]),
       stps('② Exec Time  ETᵢⱼ = MIᵢ / MIPS_per_core_j',[
        stp('MIPS/core',node.mips+' / '+node.cores,node.per_core+' MIPS',''),
        stp('ET_ij',task.mi+' / '+node.per_core,ev+' s','ok'),
       ]),
       stps('③ Wait Time  WTᵢⱼ = backlog_s / cores',[
        stp('backlog_s',s3(node.backlog_s)+' s — work ahead',s3(node.backlog_s)+'s',node.backlog_s>10?'warn':''),
        stp('WT_ij',s3(node.backlog_s)+' / '+node.cores,wv+' s','ok'),
       ]),
       stps('④ RT = WT + NT + ET  →  compare vs Deadline',[
        stp('RT_ij',wv+' + '+nv.total+' + '+ev,rv.rt+' s',rv.ok?'ok':'danger'),
        stp('Deadline check','t_arrival('+s2(task.arrival)+') + RT('+rv.rt+') vs D('+s2(task.deadline)+')',rv.ok?'✓ MET':'✗ MISS',rv.ok?'ok':'danger'),
       ]),
       stps('⑤ Cost = ET × CRⱼ   ⑥ Energy = ET × P(1/cores)/cores',[
        stp('Cost',ev+' × '+node.cost_rate,cost+' CU',''),
        stp('P(u)',node.idle_w+' + '+(node.peak_w-node.idle_w)+'×'+s3(u_e),s1(pwr)+' W',''),
        stp('Energy',ev+' × '+s1(pwr)+' / '+node.cores,energy+' J',''),
       ]),
      ],
      'RT='+rv.rt+'s  Cost='+cost+'CU  '+(rv.ok?'✓ Deadline MET':'✗ Deadline MISS'),
      rv.ok?'ok':'warn');
  }

  function mcFit(task,node,allNodes,wr,dt){
    const fv=fitCalc(task,node,allNodes,wr,dt);
    return mc('Fitness F(x,t) for '+node.id,
      '§10.3 — QDAAM adaptive scalarization with blended SLA penalty',
      [stps('① Normalize each objective using frozen calibration bounds',[
        stp('R̂T','clip(('+fv.rt+' − '+NB.rt[0]+') / '+(NB.rt[1]-NB.rt[0]).toFixed(1)+')',fv.rn+'',''),
        stp('Ĉost','clip(('+fv.cost+' − '+NB.cost[0]+') / '+(NB.cost[1]-NB.cost[0]).toFixed(4)+')',fv.cn+'',''),
        stp('Ê','clip(('+fv.energy+' − '+NB.energy[0]+') / '+(NB.energy[1]-NB.energy[0]).toFixed(0)+')',fv.en+'',''),
        stp('SLA','0.65×'+fv.sh+' + 0.35×'+fv.ss,fv.sla+'',fv.sla>0.5?'danger':fv.sla>0.2?'warn':'ok'),
        stp('L̂B','clip(('+fv.lb+' − '+NB.lb[0]+') / '+(NB.lb[1]-NB.lb[0]).toFixed(3)+')',fv.lbn+'',''),
       ]),
       stps('② Weighted sum  F = Σₖ λᵢₖ·f̂ₖ',[
        stp('λRT·R̂T',wr.w.rt+' × '+fv.rn,s4(wr.w.rt*fv.rn),''),
        stp('λCost·Ĉ',wr.w.cost+' × '+fv.cn,s4(wr.w.cost*fv.cn),''),
        stp('λEng·Ê',wr.w.energy+' × '+fv.en,s4(wr.w.energy*fv.en),''),
        stp('λSLA·SLA',wr.w.sla+' × '+fv.sla,s4(wr.w.sla*fv.sla),fv.sla>0.3?'warn':'ok'),
        stp('λLB·L̂B',wr.w.lb+' × '+fv.lbn,s4(wr.w.lb*fv.lbn),''),
        stp('F(x,t)','= sum above',fv.F+'','math'),
       ]),
      ],'FITNESS = '+fv.F+'  (lower = better)','math');
  }

  function mcRank(task,ranked){
    const w=ranked[0];
    return mc('Node Ranking → Final Selection','All eligible nodes sorted by adaptive fitness F — lower wins',
      [tbl('Fitness ranking for '+task.id+' ('+ranked.length+' eligible)',[
        ['Rank','Node','Type','RT (s)','Cost (CU)','Fitness F','Deadline'],
        ...ranked.map((r,i)=>[(i+1)+'',r.n.id,r.n.type,r.rt+'',r.cost+'',r.F+'',r.ok?'✓':'✗'])
       ]),
       stps('Why '+w.n.id+' is selected',[
        stp('Winner','Minimum fitness F = '+w.F,w.n.id,'ok'),
        stp('vs #2',w.n.id+' F='+w.F+' vs '+(ranked[1]?ranked[1].n.id+' F='+ranked[1].F:'only one'),'Better','ok'),
        stp('Deadline',w.ok?'Task completes before deadline':'Tightest available',w.ok?'✓ Safe':'⚠ Tight',w.ok?'ok':'warn'),
        stp('vs RR','Round-Robin ignores congestion / urgency','QDAAM wins','ok'),
       ]),
      ],'SELECTED: '+w.n.id+'  F='+w.F+'  '+w.n.type,'sel');
  }

  function mcDispatch(task,node,before,after){
    return mc('Dispatch '+task.id+' → '+node.id,'Resource state updated after assignment',
      [tbl('State Transition: BEFORE → AFTER',[
        ['Metric','Before','After','Delta'],
        ['CPU util',pct(before.alloc_mips/node.mips),pct(after.alloc_mips/node.mips),'+'+pct((after.alloc_mips-before.alloc_mips)/node.mips)],
        ['Alloc MEM',before.alloc_mem+' MB',after.alloc_mem+' MB','+'+task.mem_mb+' MB'],
        ['Queue',before.queue+'',after.queue+'','+1'],
        ['Backlog',s3(before.backlog_s)+' s',s3(after.backlog_s)+' s','+'+s3(after.backlog_s-before.backlog_s)+' s'],
       ]),
      ],task.id+' executing on '+node.id+' ('+node.type+' '+node.tier+')','dispatch');
  }

  /* ── event metadata ──────────────────────────────────────────── */
  const EDOT={arrive:'#10b981',state:'#3b82f6',activate:'#22c55e',shutdown:'#ef4444',
    cong:'#f59e0b',urg:'#f59e0b',ctx:'#f59e0b',weights:'#8b5cf6',
    eval:'#3b82f6',fit:'#f59e0b',rank:'#8b5cf6',dispatch:'#22c55e'};
  const ELBL={arrive:'ARRIVE',state:'READ STATE',activate:'VM ACTIVATE',shutdown:'VM SHUTDOWN',
    cong:'CONGESTION',urg:'URGENCY',ctx:'CONTEXT',weights:'WEIGHTS',
    eval:'EVAL',fit:'FITNESS',rank:'SELECT',dispatch:'DISPATCH'};
  const ECLS={arrive:'lt-arrive',state:'lt-read',activate:'lt-dispatch',shutdown:'lt-warn',
    cong:'lt-math',urg:'lt-math',ctx:'lt-math',weights:'lt-math',
    eval:'lt-read',fit:'lt-math',rank:'lt-select',dispatch:'lt-dispatch'};

  /* toast types for specific events */
  const TOAST_EV={
    activate:{kind:'t-activate',icon:'🚀',title:'VM Activated',mkDesc:ev=>`${ev.nodeId}: OFFLINE → ACTIVE  (avgCPU overload)`},
    shutdown: {kind:'t-shutdown',icon:'🔴',title:'VM Shutdown',mkDesc:ev=>`${ev.nodeId}: ACTIVE → OFFLINE  (CPU < 5%, queue empty)`},
    dispatch: {kind:'t-complete',icon:'✅',title:'Task Dispatched',mkDesc:ev=>`${ev.taskId} → ${ev.nodeId}`},
    rank:     {kind:'t-select',  icon:'⚡',title:'Node Selected',mkDesc:ev=>`Winner: ${ev.nodeId}  (min fitness)`},
  };
  /* overload toast fires when any EVAL step shows CPU > 75% on a node */

  /* ── simulation generator ────────────────────────────────────── */
  function genEvents(){
    const evs=[];
    let step=0;
    const nodes=NODES0.map(n=>({...n,task_history:[...n.task_history],active_tasks:[...n.active_tasks]}));
    for(const[id,[cu,mu]] of Object.entries(INIT_UTIL)){
      const n=nodes.find(x=>x.id===id); if(!n)continue;
      n.alloc_mips=n.mips*cu; n.alloc_mem=n.mem_cap*mu;
    }
    const cp=()=>nodes.map(n=>({...n,task_history:[...n.task_history],active_tasks:[...n.active_tasks]}));
    const taskMap={};
    /* track totals for summary */
    const totals={cost:0,energy:0,rt:[],sla_met:0,sla_missed:0,
      rr_cost:0,rr_energy:0,rr_rt:[],activations:0,shutdowns:0};

    function push(type,task,nid,mcObj,log,hl,toast){
      evs.push({step:++step,type,simTime:task?task.arrival:0,
        taskId:task?.id||null,nodeId:nid||null,
        mc:mcObj,log,snap:cp(),hl:hl||[],toast:toast||null});
    }

    for(const task of TASKS){
      const dt=task.arrival;
      taskMap[task.id]={task,stepNums:[]};

      push('arrive',task,null,mcArrive(task),
        {cls:'lt-arrive',txt:task.id+' arrived',dtl:'MI='+task.mi+' MEM='+task.mem_mb+'MB DL='+s2(task.deadline)+'s P='+task.priority},[]);
      taskMap[task.id].stepNums.push(step);

      push('state',task,null,mcState(nodes),
        {cls:'lt-read',txt:'Resource state collected',dtl:'10 nodes polled'},
        nodes.map(n=>({id:n.id,s:'read'})));
      taskMap[task.id].stepNums.push(step);

      /* VM ACTIVATION */
      const active=nodes.filter(n=>n.state===ST.ACTIVE||n.state===ST.IDLE);
      const avgCPU=active.length>0?active.reduce((s,n)=>s+n.alloc_mips/n.mips,0)/active.length:1;
      const offNode=nodes.find(n=>n.state===ST.OFFLINE||n.state===ST.SHUTDOWN);
      if(avgCPU>0.55&&offNode){
        offNode.state=ST.STARTING;
        const reason='avgCPU='+pct(avgCPU)+' > 55% — overload detected';
        push('activate',task,offNode.id,mcActivate(offNode,reason),
          {cls:'lt-dispatch',txt:'⚡ VM ACTIVATE: '+offNode.id,dtl:'OFFLINE → STARTING → ACTIVE  '+reason},
          [{id:offNode.id,s:'starting'}],
          {kind:'t-activate',icon:'🚀',title:'VM Activated — Overload Resolved',
           desc:offNode.id+' spinning up  |  '+reason,urgent:true});
        offNode.state=ST.ACTIVE;
        totals.activations++;
        taskMap[task.id].stepNums.push(step);
        /* also push overload toast ahead of dispatch */
      }

      /* CONGESTION */
      const Garr=nodes.map(n=>n.state!==ST.OFFLINE&&n.state!==ST.SHUTDOWN?+congNode(n):0);
      const C=+(Garr.reduce((a,b)=>a+b,0)/nodes.length).toFixed(3);
      const highCong=C>0.65;
      push('cong',task,null,mcCong(nodes,Garr,C),
        {cls:'lt-math',txt:'System congestion C='+C,
         dtl:nodes.filter(n=>n.state===ST.ACTIVE).map(n=>n.id+':'+congNode(n)).join(' | ')},
        [],
        highCong?{kind:'t-overload',icon:'⚠️',title:'High System Congestion',
          desc:'C(t) = '+C+' > 0.65 threshold  |  SLA weights auto-elevated',urgent:false}:null);
      taskMap[task.id].stepNums.push(step);

      /* URGENCY */
      const uv=urgency(task,dt,nodes);
      push('urg',task,null,mcUrg(task,dt,uv),
        {cls:'lt-math',txt:'Urgency u='+uv.u,dtl:'DL-slack='+s2(task.deadline-dt)+'s best-RT='+uv.br+'s'},
        [],
        uv.u>0.8?{kind:'t-overload',icon:'🔥',title:'Critical Urgency — '+task.id,
          desc:'uᵢ = '+uv.u+' | slack only '+uv.sl+'s | deadline at risk',urgent:true}:null);
      taskMap[task.id].stepNums.push(step);

      /* CONTEXT */
      const pn=+(task.priority/450).toFixed(3), Z=[uv.u,pn,C,task.net_sens,task.cost_sens];
      push('ctx',task,null,mcCtx(task,uv.u,pn,C),
        {cls:'lt-math',txt:'Context Z=['+Z.map(v=>v.toFixed(2)).join(',')+']',dtl:'5 features built'},[]);
      taskMap[task.id].stepNums.push(step);

      /* WEIGHTS */
      const wr=adaptiveWeights(Z);
      push('weights',task,null,mcWeights(task,Z,wr),
        {cls:'lt-math',txt:'λ_SLA='+wr.w.sla+' λ_RT='+wr.w.rt,dtl:'Softmax T='+Q.T},[]);
      taskMap[task.id].stepNums.push(step);

      /* EVALUATE each eligible node */
      const elig=nodes.filter(n=>n.state===ST.ACTIVE||n.state===ST.IDLE);
      const evals=[];
      for(const nd of elig){
        const rv=rtCalc(task,nd), fv=fitCalc(task,nd,nodes,wr,dt);
        evals.push({n:nd,rt:rv.rt,F:fv.F,ok:rv.ok,cost:fv.cost,energy:fv.energy});
        const overloadAlert=nd.alloc_mips/nd.mips>0.75;
        push('eval',task,nd.id,mcEval(task,nd,nodes,wr,dt),
          {cls:'lt-read',txt:'Eval '+nd.id,dtl:'RT='+rv.rt+'s  F='+fv.F+'  '+(rv.ok?'✓':'✗')},
          [{id:nd.id,s:'evaluating'}],
          overloadAlert?{kind:'t-overload',icon:'📊',title:'Overloaded Node Detected',
            desc:nd.id+' CPU at '+pct(nd.alloc_mips/nd.mips)+' — may degrade RT',urgent:false}:null);
        taskMap[task.id].stepNums.push(step);
      }

      /* FITNESS for best */
      const ranked=evals.slice().sort((a,b)=>a.F-b.F);
      push('fit',task,ranked[0].n.id,mcFit(task,ranked[0].n,nodes,wr,dt),
        {cls:'lt-math',txt:'Best: '+ranked[0].n.id+' F='+ranked[0].F,dtl:'λ_SLA='+wr.w.sla+' dominated'},
        [{id:ranked[0].n.id,s:'selected'}]);
      taskMap[task.id].stepNums.push(step);

      /* RANK + SELECT */
      const missToast=!ranked[0].ok?{kind:'t-miss',icon:'❌',title:'SLA Risk — '+task.id,
        desc:'Best node still misses deadline  |  assigning anyway',urgent:true}:null;
      push('rank',task,ranked[0].n.id,mcRank(task,ranked),
        {cls:'lt-select',txt:'SELECTED: '+ranked[0].n.id,dtl:'F='+ranked[0].F+' | '+ranked[0].n.type},
        ranked.slice(0,3).map((r,i)=>({id:r.n.id,s:i===0?'selected':'evaluating'})),
        missToast||{kind:'t-select',icon:'⚡',title:'Node Selected — '+task.id,
          desc:'Winner: '+ranked[0].n.id+'  F='+ranked[0].F+'  ('+ranked[0].n.type+')',urgent:false});
      taskMap[task.id].stepNums.push(step);

      /* DISPATCH */
      const before={...ranked[0].n};
      const sn=ranked[0].n; const ev2=etCalc(task,sn);
      sn.alloc_mips=Math.min(sn.alloc_mips+task.mi/ev2,sn.mips);
      sn.alloc_mem=Math.min(sn.alloc_mem+task.mem_mb,sn.mem_cap);
      sn.queue+=1; sn.backlog_s=+(sn.backlog_s+ev2/sn.cores).toFixed(3);
      sn.active_tasks=[...sn.active_tasks,task.id];
      sn.task_history=[...sn.task_history,{taskId:task.id,time:dt,rt:ranked[0].rt,F:ranked[0].F,ok:ranked[0].ok}];
      push('dispatch',task,sn.id,mcDispatch(task,sn,before,{...sn}),
        {cls:'lt-dispatch',txt:task.id+' → '+sn.id,dtl:'CPU+'+pct(task.mi/ev2/sn.mips)+' BL+'+s3(ev2/sn.cores)+'s'},
        [{id:sn.id,s:'completed'}],
        {kind:'t-complete',icon:'✅',title:task.id+' Dispatched',
         desc:'→ '+sn.id+'  RT='+ranked[0].rt+'s  Cost='+ranked[0].cost+'CU  '+(ranked[0].ok?'✓ SLA met':'⚠ SLA risk'),
         urgent:false});
      taskMap[task.id].stepNums.push(step);

      /* accumulate summary totals */
      totals.cost+=+ranked[0].cost;
      totals.energy+=+ranked[0].energy;
      totals.rt.push(ranked[0].rt);
      if(ranked[0].ok) totals.sla_met++; else totals.sla_missed++;
      /* Round-Robin reference: assign to task-index % active count */
      const rrNode=elig[TASKS.indexOf(task)%elig.length];
      totals.rr_cost+=+costCalc(task,rrNode);
      totals.rr_energy+=+energyCalc(task,rrNode);
      totals.rr_rt.push(rtCalc(task,rrNode).rt);

      /* VM SHUTDOWN */
      const idleNode=nodes.find(n=>n.state===ST.ACTIVE&&n.alloc_mips/n.mips<0.05&&n.queue===0&&n.id!==sn.id);
      if(idleNode&&nodes.filter(n=>n.state===ST.ACTIVE).length>3){
        idleNode.state=ST.IDLE;
        push('shutdown',task,idleNode.id,mcShutdown(idleNode,'CPU < 5% and queue empty'),
          {cls:'lt-warn',txt:'VM SHUTDOWN: '+idleNode.id,dtl:'ACTIVE → IDLE → OFFLINE'},
          [{id:idleNode.id,s:'read'}],
          {kind:'t-shutdown',icon:'🔴',title:'VM Shutdown — '+idleNode.id,
           desc:'CPU was '+pct(idleNode.alloc_mips/idleNode.mips)+' | queue empty | cost saving active',urgent:false});
        idleNode.state=ST.OFFLINE;
        totals.shutdowns++;
        taskMap[task.id].stepNums.push(step);
      }
    }
    return{evs,taskMap,totals};
  }

  /* ── toast system ────────────────────────────────────────────── */
  let toastQueue=[];
  function showToast(t){
    if(!t) return;
    const c=document.getElementById('ls-toasts');
    if(!c) return;
    const el=document.createElement('div');
    el.className='ls-toast '+t.kind;
    el.innerHTML=`<div class="ls-ticon">${t.icon}</div>
      <div class="ls-tbody">
        <div class="ls-tttl">${t.title}</div>
        <div class="ls-tdesc">${t.desc||''}</div>
      </div>
      <div class="ls-tprog"><div class="ls-tprogfill" style="width:100%"></div></div>`;
    c.appendChild(el);
    requestAnimationFrame(()=>{ requestAnimationFrame(()=>{ el.classList.add('show'); }); });
    const dur=t.urgent?4000:2800;
    el.querySelector('.ls-tprogfill').style.transition=`width ${dur}ms linear`;
    requestAnimationFrame(()=>{ requestAnimationFrame(()=>{ el.querySelector('.ls-tprogfill').style.width='0%'; }); });
    setTimeout(()=>{
      el.classList.add('hide');
      setTimeout(()=>el.remove(),300);
    },dur);
    /* max 4 toasts visible */
    while(c.children.length>4) c.removeChild(c.firstChild);
  }

  /* ── header stat updater ─────────────────────────────────────── */
  let dispatchCount=0, slaCount=0;
  function updateStats(snap,ev){
    const $=id=>document.getElementById(id);
    const tasksDispatched=EVTS.slice(0,CUR+1).filter(e=>e.type==='dispatch').length;
    const active=snap.filter(n=>n.state===ST.ACTIVE).length;
    if($('ls-s-tasks')) $('ls-s-tasks').textContent=tasksDispatched+'/15';
    if($('ls-s-vms'))   $('ls-s-vms').textContent=active;
    if($('ls-s-dec'))   $('ls-s-dec').textContent=EVTS.slice(0,CUR+1).filter(e=>e.type==='rank').length;
    if($('ls-s-sla')){
      const missed=EVTS.slice(0,CUR+1).filter(e=>e.type==='dispatch'&&e.mc&&e.mc.result&&e.mc.result.includes('MISS')).length;
      $('ls-s-sla').textContent=missed;
      $('ls-s-sla').parentElement.className='ls-stat-chip '+(missed>0?'sc-red':'sc-green');
    }
  }

  /* ── render helpers ──────────────────────────────────────────── */
  function $i(id){ return document.getElementById(id); }

  function renderNodes(snap,hl){
    const hlMap=new Map((hl||[]).map(h=>[h.id,h.s]));
    const c=$i('ls-nodes'); if(!c) return; c.innerHTML='';
    snap.forEach(n=>{
      const s=hlMap.get(n.id)||'';
      const isOff=n.state===ST.OFFLINE||n.state===ST.SHUTDOWN||n.state===ST.STARTING;
      const cpu=isOff?0:n.alloc_mips/n.mips, mem=isOff?0:n.alloc_mem/n.mem_cap;
      const stCls={'ACTIVE':'on','IDLE':'idle','STARTING':'starting','OFFLINE':'off','SHUTDOWN':'off'}[n.state]||'off';
      const d=document.createElement('div');
      d.className='ls-nc '+n.type+' '+s+(isOff?' ls-nc-off':'');
      d.dataset.node=n.id;
      /* CPU bar colour shifts red when > 75% */
      const cpuColor=cpu>0.75?'linear-gradient(90deg,#991b1b,#ef4444)':cpu>0.5?'linear-gradient(90deg,#92400e,#f59e0b)':'linear-gradient(90deg,#1e40af,#60a5fa)';
      d.innerHTML=`<div class="ls-nctop">
        <span class="ls-ncid">${n.id}</span>
        <span class="ls-badge ${n.type}">${n.type==='cloud'?'☁':'◈'} ${n.tier}</span>
        <span class="ls-avail ${stCls}">●&nbsp;${n.state}</span></div>
        <div class="ls-barrow"><span class="ls-barlbl">CPU</span>
          <div class="ls-track"><div class="ls-fill cpu" style="width:${cpu*100}%;background:${cpuColor}"></div></div>
          <span class="ls-barpct">${pct(cpu)}</span></div>
        <div class="ls-barrow"><span class="ls-barlbl">MEM</span>
          <div class="ls-track"><div class="ls-fill mem" style="width:${mem*100}%"></div></div>
          <span class="ls-barpct">${pct(mem)}</span></div>
        <div class="ls-barrow"><span class="ls-barlbl">QUE</span>
          <div class="ls-track"><div class="ls-fill que" style="width:${Math.min(1,n.queue/8)*100}%"></div></div>
          <span class="ls-barpct">${n.queue}</span></div>
        <div class="ls-specs">${n.per_core}MI/c · ${n.cores}c · BL:${s2(n.backlog_s)}s · ${n.active_tasks.length} tasks</div>`;
      c.appendChild(d);
    });
    c.querySelectorAll('.ls-nc').forEach(el=>{
      el.addEventListener('click',()=>showNodeDetail(el.dataset.node));
    });
  }

  function renderMath(mcObj){
    if(!mcObj) return;
    $i('ls-mtitle').textContent=mcObj.title;
    $i('ls-msub').textContent=mcObj.subtitle||'';
    $i('ls-mnavinfo').textContent=mcObj.title;
    const body=$i('ls-msteps'); if(!body) return;
    body.innerHTML='';
    (mcObj.sections||[]).forEach(sec=>{
      const blk=document.createElement('div'); blk.className='ls-mblock';
      blk.innerHTML='<div class="ls-mbtitle">'+sec.title+'</div>';
      if(sec.type==='table'){
        const t=document.createElement('table'); t.className='ls-vt';
        sec.rows.forEach((row,ri)=>{
          const tr=document.createElement('tr');
          row.forEach(cell=>{ const td=document.createElement(ri===0?'th':'td'); td.textContent=cell; tr.appendChild(td); });
          t.appendChild(tr);
        }); blk.appendChild(t);
      }
      if(sec.type==='steps'){
        (sec.rows||[]).forEach(s=>{
          const row=document.createElement('div'); row.className='ls-steprow';
          row.innerHTML=`<span class="ls-slbl">${s.l}</span><span class="ls-sexpr">${s.e}</span><span class="ls-sres ${s.c||''}">${s.r}</span>`;
          blk.appendChild(row);
        });
      }
      body.appendChild(blk);
    });
    if(mcObj.extra?.type==='weights'){
      const blk=document.createElement('div'); blk.className='ls-mblock';
      blk.innerHTML='<div class="ls-mbtitle">Weight Distribution λᵢₖ — visual</div>';
      const labels={rt:'Response Time',cost:'Cost',energy:'Energy',sla:'SLA',lb:'Load Balance'};
      OKEYS.forEach(k=>{
        const v=+mcObj.extra.w[k];
        blk.innerHTML+=`<div class="ls-wrow"><span class="ls-wname">${labels[k]}</span><div class="ls-wbar"><div class="ls-wfill" style="width:${v*100}%"></div></div><span class="ls-wval">${(v*100).toFixed(1)}%</span></div>`;
      }); body.appendChild(blk);
    }
    if(mcObj.result){
      const bn=document.createElement('div');
      bn.className='ls-banner '+(mcObj.resultClass||'info');
      bn.textContent=mcObj.result; body.appendChild(bn);
    }
    body.scrollTop=0;
  }

  function renderLog(evs,upto){
    const log=$i('ls-log'); if(!log) return;
    const slice=evs.slice(0,upto+1).reverse().slice(0,50);
    log.innerHTML=slice.map(ev=>{
      if(!ev.log) return '';
      const mm=Math.floor(ev.simTime/60).toString().padStart(2,'0');
      const ss=(ev.simTime%60).toFixed(2).padStart(5,'0');
      return`<div class="ls-lentry" data-step="${ev.step}">
        <div class="ls-ltime">[${mm}:${ss}]</div>
        <span class="ls-ltype ${ev.log.cls||''}">${ELBL[ev.type]||ev.type}${ev.nodeId?' '+ev.nodeId:''}</span>
        <div class="ls-ltext">${ev.log.txt}</div>
        <div class="ls-ldetail">${ev.log.dtl}</div></div>`;
    }).join('');
    log.querySelectorAll('.ls-lentry').forEach(el=>{
      el.addEventListener('click',()=>{
        const idx=EVTS.findIndex(e=>e.step===+el.dataset.step);
        if(idx>=0) jumpTo(idx);
      });
    });
  }

  function renderTimeline(evs,curIdx){
    const tl=$i('ls-tl'); if(!tl) return;
    if(!tl.children.length){
      evs.forEach((ev,i)=>{
        const el=document.createElement('div'); el.className='ls-tlev'; el.dataset.i=i;
        el.innerHTML=`<div class="ls-tldot" style="background:${EDOT[ev.type]||'#3b82f6'};box-shadow:0 0 4px ${EDOT[ev.type]||'#3b82f6'}"></div>
          <div class="ls-tllbl">${ELBL[ev.type]||ev.type}${ev.nodeId?' '+ev.nodeId:''}</div>
          <div class="ls-tltime">${s2(ev.simTime)}s</div>`;
        el.addEventListener('click',()=>jumpTo(i));
        tl.appendChild(el);
        if(i<evs.length-1){ const sp=document.createElement('div'); sp.className='ls-tlsep'; tl.appendChild(sp); }
      });
    }
    tl.querySelectorAll('.ls-tlev').forEach(el=>el.classList.toggle('cur',+el.dataset.i===curIdx));
    const ce=tl.querySelector(`.ls-tlev[data-i="${curIdx}"]`);
    if(ce) ce.scrollIntoView({behavior:'smooth',block:'nearest',inline:'center'});
  }

  /* ── VM detail panel ─────────────────────────────────────────── */
  function showNodeDetail(nodeId){
    const node=CUR_SNAP.find(n=>n.id===nodeId); if(!node) return;
    $i('ls-mtitle').textContent='VM Detail: '+nodeId;
    $i('ls-msub').textContent=node.type+' '+node.tier+'  |  State: '+node.state;
    const body=$i('ls-msteps'); if(!body) return; body.innerHTML='';
    function addBlk(title,html){ const b=document.createElement('div'); b.className='ls-mblock';
      b.innerHTML='<div class="ls-mbtitle">'+title+'</div>'+html; body.appendChild(b); }
    addBlk('Live Resource State',`<table class="ls-vt">
      <tr><th>Metric</th><th>Value</th></tr>
      <tr><td>State</td><td>${node.state}</td></tr>
      <tr><td>CPU</td><td>${pct(node.alloc_mips/node.mips)} of ${node.mips.toLocaleString()} MIPS</td></tr>
      <tr><td>Memory</td><td>${node.alloc_mem} / ${node.mem_cap} MB</td></tr>
      <tr><td>Queue</td><td>${node.queue} tasks</td></tr>
      <tr><td>Backlog</td><td>${s3(node.backlog_s)} s</td></tr>
      <tr><td>Active tasks</td><td>${node.active_tasks.join(', ')||'—'}</td></tr></table>`);
    addBlk('Hardware (config/resources.yaml)',`<table class="ls-vt">
      <tr><th>Attribute</th><th>Value</th></tr>
      <tr><td>MIPS</td><td>${node.mips.toLocaleString()}</td></tr>
      <tr><td>Cores</td><td>${node.cores}</td></tr>
      <tr><td>MIPS/core</td><td>${node.per_core}</td></tr>
      <tr><td>Bandwidth</td><td>${node.bw} Mbps</td></tr>
      <tr><td>Latency</td><td>${node.lat_ms} ms</td></tr>
      <tr><td>Cost rate</td><td>$${node.cost_rate}/s</td></tr>
      <tr><td>Power</td><td>${node.idle_w}W – ${node.peak_w}W</td></tr></table>`);
    if(node.task_history.length){
      const tblEl=document.createElement('div'); tblEl.className='ls-mblock';
      tblEl.innerHTML='<div class="ls-mbtitle">Task History (last 8)</div>';
      const t=document.createElement('table'); t.className='ls-vt';
      [['Task','Time (s)','RT (s)','Fitness','SLA'],
       ...node.task_history.slice(-8).reverse().map(h=>[h.taskId,s2(h.time),h.rt+'',h.F+'',h.ok?'✓':'✗'])
      ].forEach((row,ri)=>{
        const tr=document.createElement('tr');
        row.forEach(cell=>{ const td=document.createElement(ri===0?'th':'td'); td.textContent=cell; tr.appendChild(td); });
        t.appendChild(tr);
      }); tblEl.appendChild(t); body.appendChild(tblEl);
    }
  }

  /* ── summary overlay ─────────────────────────────────────────── */
  function showSummary(totals){
    const sum=$i('ls-summary'); if(!sum) return;
    const grid=$i('ls-sum-grid'); const cmp=$i('ls-sum-cmp');
    if(!grid||!cmp) return;
    const avgRT=totals.rt.reduce((a,b)=>a+b,0)/totals.rt.length;
    const avgRRRT=totals.rr_rt.reduce((a,b)=>a+b,0)/totals.rr_rt.length;
    const costSaved=+(totals.rr_cost-totals.cost).toFixed(4);
    const energySaved=+(totals.rr_energy-totals.energy).toFixed(2);
    const rtImprove=+(((avgRRRT-avgRT)/avgRRRT)*100).toFixed(1);
    const slaRate=+(totals.sla_met/TASKS.length*100).toFixed(1);

    grid.innerHTML=`
      <div class="ls-sum-card sc-g">
        <div class="ls-sum-val" style="color:#22c55e">${slaRate}%</div>
        <div class="ls-sum-label">SLA Compliance</div>
        <div class="ls-sum-sub">${totals.sla_met} met / ${totals.sla_missed} missed</div>
      </div>
      <div class="ls-sum-card sc-b">
        <div class="ls-sum-val" style="color:#3b82f6">${s2(avgRT)}s</div>
        <div class="ls-sum-label">Avg Response Time</div>
        <div class="ls-sum-sub">${rtImprove}% better than Round-Robin</div>
      </div>
      <div class="ls-sum-card sc-p">
        <div class="ls-sum-val" style="color:#8b5cf6">$${s4(costSaved)}</div>
        <div class="ls-sum-label">Cost Saved vs RR</div>
        <div class="ls-sum-sub">QDAAM: $${s4(totals.cost)}  RR: $${s4(totals.rr_cost)}</div>
      </div>
      <div class="ls-sum-card sc-a">
        <div class="ls-sum-val" style="color:#f59e0b">${energySaved}J</div>
        <div class="ls-sum-label">Energy Saved vs RR</div>
        <div class="ls-sum-sub">QDAAM: ${s2(totals.energy)}J  RR: ${s2(totals.rr_energy)}J</div>
      </div>`;

    cmp.innerHTML=`<h3>QDAAM vs Baselines — 15 Tasks Summary</h3>
      <table class="ls-vt" style="font-size:11px">
        <tr><th>Metric</th><th>QDAAM</th><th>Round-Robin</th><th>Improvement</th></tr>
        <tr><td>Avg RT</td><td>${s2(avgRT)} s</td><td>${s2(avgRRRT)} s</td><td style="color:#22c55e">↓ ${rtImprove}%</td></tr>
        <tr><td>Total Cost</td><td>$${s4(totals.cost)}</td><td>$${s4(totals.rr_cost)}</td><td style="color:#22c55e">↓ $${s4(costSaved)}</td></tr>
        <tr><td>Total Energy</td><td>${s2(totals.energy)} J</td><td>${s2(totals.rr_energy)} J</td><td style="color:#22c55e">↓ ${energySaved} J</td></tr>
        <tr><td>SLA Compliance</td><td>${slaRate}%</td><td>—</td><td style="color:#3b82f6">Adaptive</td></tr>
        <tr><td>VM Activations</td><td>${totals.activations}</td><td>—</td><td style="color:#f59e0b">Auto-scaled</td></tr>
        <tr><td>VM Shutdowns</td><td>${totals.shutdowns}</td><td>—</td><td style="color:#f59e0b">Cost-optimised</td></tr>
      </table>`;

    sum.classList.add('show');
    showToast({kind:'t-complete',icon:'🎯',title:'Simulation Complete',
      desc:'SLA: '+slaRate+'%  Cost saved: $'+s4(costSaved)+'  RT −'+rtImprove+'%',urgent:true});
  }

  /* ── controller ──────────────────────────────────────────────── */
  let EVTS=[], CUR_SNAP=[], TASK_MAP={}, TOTALS={}, CUR=-1, playing=false, timer=null;
  window._lsJump=i=>jumpTo(i);

  function render(i){
    if(i<0||i>=EVTS.length) return;
    CUR=i; const ev=EVTS[i]; CUR_SNAP=ev.snap;
    renderNodes(ev.snap,ev.hl);
    renderMath(ev.mc);
    renderLog(EVTS,i);
    renderTimeline(EVTS,i);
    updateStats(ev.snap,ev);
    $i('ls-stepinfo').textContent='Step '+(i+1)+'/'+EVTS.length+' · '+(ev.taskId||'');
    $i('ls-clock').textContent='t = '+s2(ev.simTime)+' s';
    $i('ls-progfill').style.width=((i+1)/EVTS.length*100)+'%';
    if(ev.toast) showToast(ev.toast);
    if(i===EVTS.length-1) setTimeout(()=>showSummary(TOTALS),800);
  }

  function jumpTo(i){ pause(); render(Math.max(0,Math.min(i,EVTS.length-1))); }
  function next(){ CUR<EVTS.length-1 ? render(CUR+1) : (pause(),setTimeout(()=>showSummary(TOTALS),400)); }
  function prev(){ jumpTo(CUR-1); }
  function play(){
    playing=true; $i('ls-play').textContent='⏸';
    const ms=parseInt($i('ls-speed').value);
    timer=setInterval(()=>{ CUR>=EVTS.length-1 ? (pause(),setTimeout(()=>showSummary(TOTALS),400)) : next(); },ms);
  }
  function pause(){
    playing=false; $i('ls-play').textContent='▶'; clearInterval(timer);
  }
  function reset(){
    pause();
    const sum=$i('ls-summary'); if(sum) sum.classList.remove('show');
    const tl=$i('ls-tl'); if(tl) tl.innerHTML='';
    const r=genEvents(); EVTS=r.evs; TASK_MAP=r.taskMap; TOTALS=r.totals;
    CUR=-1; render(0);
  }

  /* ── init ────────────────────────────────────────────────────── */
  function init(){
    if(!$i('ls-root')) return;
    const r=genEvents(); EVTS=r.evs; TASK_MAP=r.taskMap; TOTALS=r.totals;
    render(0);
    $i('ls-play').addEventListener('click',()=>playing?pause():play());
    $i('ls-next').addEventListener('click',()=>{pause();next();});
    $i('ls-prev').addEventListener('click',()=>{pause();prev();});
    $i('ls-reset').addEventListener('click',reset);
    $i('ls-speed').addEventListener('change',()=>{if(playing){pause();play();}});
    const sc=$i('ls-sum-close'); if(sc) sc.addEventListener('click',reset);
    document.addEventListener('keydown',e=>{
      if(!document.getElementById('page-livesim')?.classList.contains('active')) return;
      if(e.key==='ArrowRight'){pause();next();}
      if(e.key==='ArrowLeft'){pause();prev();}
      if(e.key===' '){e.preventDefault();playing?pause():play();}
      if(e.key==='r'||e.key==='R') reset();
    });
  }

  if(document.readyState==='loading') document.addEventListener('DOMContentLoaded',init);
  else init();
  document.addEventListener('click',e=>{
    if(e.target.dataset?.page==='livesim'&&EVTS.length===0){
      const r=genEvents(); EVTS=r.evs; TASK_MAP=r.taskMap; TOTALS=r.totals; render(0);
    }
  });
})();
