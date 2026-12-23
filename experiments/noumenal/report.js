'use strict';
const $=id=>document.getElementById(id);
const {records,measurements:d}=JSON.parse($('evidence').textContent);
const ink='#163452',teal='#00727a',purple='#5a41b9',rust='#b54425',muted='#546b81';
const abs=Math.abs, mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
const f=(x,n=2)=>Number(x).toFixed(n), pct=(x,n=1)=>f(x*100,n)+'%', ex=x=>x.toExponential(2).replace('e-','e−');
const box=(text,value)=>`<div>${text}<strong>${value}</strong></div>`;
const stats=(...rows)=>'<div class="stats">'+rows.map(r=>box(...r)).join('')+'</div>';
const table=(head,rows)=>`<table><thead><tr>${head.map(x=>`<th>${x}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map((x,i)=>i?`<td>${x}</td>`:`<th scope="row">${x}</th>`).join('')}</tr>`).join('')}</tbody></table>`;
const caption=s=>`<figcaption>${s}</figcaption>`;
const note=(title,s)=>`<div class="slab"><strong>${title}</strong>${s}</div>`;
const W=360;
const svg=(body,h,title)=>`<svg viewBox="0 0 ${W} ${h}" role="img" aria-label="${title}">${body}</svg>`;
const text=(x,y,s,color=ink,anchor='middle',size=14)=>`<text font-size="${size}" font-weight="550" x="${x}" y="${y}" text-anchor="${anchor}" fill="${color}">${s}</text>`;
const line=(x,y,u,v,c=muted,w=1,dash='')=>`<line x1="${x}" y1="${y}" x2="${u}" y2="${v}" stroke="${c}" stroke-width="${w}" stroke-dasharray="${dash}"/>`;
const circle=(x,y,r,c)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${c}"/>`;
const rect=(x,y,w,h,c,r=4)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}" rx="${r}"/>`;
const path=(a,c,w=2.5)=>`<polyline points="${a.map(p=>p.join(',')).join(' ')}" fill="none" stroke="${c}" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round"/>`;
const controls=(id,label,max,start=0,min=0)=>`<div class="controls"><div class="line"><label for="${id}">${label}</label><output id="${id}V"></output></div><input type="range" id="${id}" min="${min}" max="${max}" value="${start}"></div>`;
const scrub=(id,fmt,render)=>{const el=$(id);el.oninput=()=>{$(id+'V').value=fmt(+el.value);render(+el.value)};el.oninput()};
function animate(id,button){
  let timer;
  const stop=()=>{clearInterval(timer);timer=null;$(button).textContent='Play replay'};
  $(button).onclick=()=>{if(timer)return stop();const el=$(id);el.value=el.min;el.oninput();$(button).textContent='Pause';
    timer=setInterval(()=>{el.value=+el.value+1;el.oninput();if(el.value===el.max)stop()},800)};
  $(id).addEventListener('pointerdown',stop);
}
const titles=['Rescue','Camera','Current','Boat','Rover','Robot'];
for(const [i,r] of records.entries()){
 $('jump').add(new Option(titles[i],r.id));
 $('overview').innerHTML+=`<a href="#${r.id}"><span class="tag">0${i+1} / ${titles[i]}</span>${r.title}</a>`;
 const facts=[['Hidden state',r.hidden],['Available evidence',r.observes],['Action space',r.acts]];
 $('stories').insertAdjacentHTML('beforeend',`<section id="${r.id}"><div class="eyebrow">0${i+1} &nbsp; / &nbsp; ${r.scope}</div><h2>${r.title}</h2><p class="lead">${r.story}</p><div class="facts">${facts.map(([k,v])=>`<dl><dt>${k}</dt><dd>${v}</dd></dl>`).join('')}</div><div id="${r.id}Fig"></div><p class="notes">${r.interpretation}</p><div id="${r.id}Extra"></div></section>`)
}
$('jump').add(new Option('What belongs in CFFG?','boundary'));$('jump').add(new Option('Downloads','data'));
$('jump').onchange=()=>{location.hash=$('jump').value;$('jump').value=''};
function rescue(){
 const a=d.rescue, h=d.holdout;
 const names={mixed:'Four histories',early:'Merge to two',naive:'Reuse prior',fixed:'No trim',hit:'Catch probability'};
 const metrics=(s,k)=>{const r=s.runs[k];return [s===h&&k==='mixed'?'Smooth target':names[k],pct(r.within,2),f(r.mae,3),pct(r.gate,2)]};
 $('rescueFig').innerHTML=`<figure><h3>One late fix, two decisions</h3><div class="btns"><button id="help">Memory helps</button><button id="hurt">Memory hurts</button></div>${controls('trial','Rescue trial',1999,307)}<div id="throw"></div>${caption('The diagram reveals the true float only for scoring. The aiming bands show the allowed trim. The two buttons pick contrasting cases from the same 2,000 trials.')}</figure>
 <h3>What happened over 2,000 throws?</h3>${table(['Controller','Caught','Miss · m','Gate right'],['mixed','early','naive','fixed'].map(k=>metrics(a,k)))}
 <p>All arms received the same camera and radio readings. The current has two possible directions. Four slots keep west and east histories under each. Two slots merge the gates within each current before the fix. The naive arm uses the classifier posterior as fresh evidence. No trim always aims at the selected gate’s centre.</p>
 ${note('338 catches gained, 303 lost','Keeping four histories cut mean miss by 12.1 cm, with a paired 95% interval of 8.7 to 15.5 cm. The net gain of 1.75 percentage points in catch rate has an interval of −0.70 to +4.20 points.')}`;
 scrub('trial',i=>'#'+(i+1),i=>{
  const X=x=>180+Math.max(-5,Math.min(5,x))*33;
  let plot='';
  for(const g of [-3,3]){
    plot+=rect(X(g-.9),34,59.4,155,'#e2f1eb')+text(X(g),21,g<0?'West · −3 m':'East · +3 m',teal);
  }
  const target=a.target[i];
  plot+=line(15,60,345,60)+line(X(target),36,X(target),193,rust,2,'4 3')+circle(X(target),60,6,rust);
  plot+=text(180,46,'Float',rust);
  for(const [j,k] of ['mixed','early'].entries()){
    const b=a.runs[k], y=111+64*j, x=X(b.aim[i]), c=j?purple:teal;
    plot+=line(15,y,345,y,muted)+rect(x-15,y-6,30,12,c,5)+circle(x,y,3,'white')+text(180,y-20,(j?'Two':'Four')+'  ·  '+(b.success[i]?'catch':'miss'),c);
  }
  plot+=text(15,211,'−5 m',muted,'start')+text(180,211,'0')+text(345,211,'+5 m',muted,'end');
  $('throw').innerHTML=stats(['Camera P(east)',pct(a.corrected[i])],['Radio fix',f(a.fix[i])],['True final',f(target)])+svg(plot,222,'Gate choices and actual target in metres')+
   table(['Memory','Aim · m','Miss · m'],['mixed','early'].map(k=>[names[k],f(a.runs[k].aim[i]),f(a.runs[k].miss[i])]))+
   caption('Camera belief includes the live prior. The radio fix arrives afterward. The red line is the float and each coloured bar spans the 90 cm catch window. Positions beyond ±5 m are clamped for display.');
 });
 for(const [button,i] of [['help',307],['hurt',195]])$(button).onclick=()=>{$('trial').value=i;$('trial').oninput()};
 $('rescueExtra').innerHTML=`<article><h3>What if we score an actual catch?</h3><p>The first rule preferred a target near the aim point with a smooth Gaussian tolerance. After seeing those results, I tried maximizing the probability of falling inside the 45 cm radius. This follow-up uses 2,000 fresh throws.</p>
 ${table(['Objective','Caught','Miss · m','Gate right'],['hit','mixed','fixed'].map(k=>metrics(h,k)))}
 <p>The interval rule caught 56 more floats than the smooth rule. Its mean miss increased by ${f((h.runs.hit.mae-h.runs.mixed.mae)*100,1)} cm. Which score to choose depends on what happens when the line falls short.</p>
 ${caption('Follow-up gain +2.80 percentage points, paired 95% interval +0.30 to +5.25. Both samples fix the east fraction at 10%. Intervals resample paired trials within each gate 2,000 times. They exclude uncertainty about the simulator and trained sensor.')}</article>`
}
function sensors(){
 const a=d.sensors;
 $('sensorsFig').innerHTML=`<figure><h3>What did the camera actually see?</h3>${controls('posterior','Camera posterior for east',99,90,1)}<div id="camera"></div>${caption('Illustrative Bayes calculation. Training prevalence is 90% east. Live prevalence is 10%. A camera matching its training frequency supplies no new odds.')}</figure>
 <h3>Fresh data after the prior swap</h3>${table(['Belief','Log loss','Brier','Calibration'],['corrected','naive','prior','oracle'].map(k=>[({corrected:'Corrected',naive:'Reuse prior',prior:'Map only',oracle:'Known sensor'})[k],...['nll','brier','ece'].map(m=>f(a.classes[k][m],3))]))}
 ${caption('Lower is better. The last column is mean absolute calibration gap over ten probability bins. Map only can be well calibrated without using a single image.')}`;
 scrub('posterior',v=>v+'%',v=>{
   const odds=v/(100-v),lr=odds/9;
   const bars=[['Live map',.1,ink],['Naive product',odds/(9+odds),rust],['Prior removed',lr/(9+lr),teal]];
   $('camera').innerHTML=svg(bars.map(([name,p,c],i)=>text(5,27+i*48,name,c,'start')+rect(125,13+i*48,165,17,'#e6ebf1')+rect(125,13+i*48,165*p,17,c)+text(355,27+i*48,pct(p),c,'end')).join(''),140,'Three ways of combining a map and camera')+note('New likelihood ratio '+f(lr)+' to 1',v===90?'The image leaves the map unchanged.':v>90?'The image favors east, relative to training.':'The image favors west, relative to training.');
 });
 $('sensorsExtra').innerHTML=`<h3>Continuous position head</h3>${stats(['Prior removed',f(a.rmse.corrected,3)],['Reuse prior',f(a.rmse.naive,3)],['Known noise',f(a.rmse.oracle,3)])}
 <p>Position RMSE after the map mean shifted from 0 to 1.25. Subtract the old Gaussian precision and information vector before forming a pseudo-measurement. A negative precision difference cannot be used as observation noise.</p>
 ${caption('Each network uses 32 frozen random tanh features, fitted output weights, 12,000 training samples, 4,000 calibration samples and 4,000 test samples. Vectorized updates were audited on 16 CFFG graphs per head. The rescue radio is a separate sensor.') }`
}
function banks(){
 const a=d.banks,rows=a.rows;
 const warm=r=>r.warm_s.slice().sort((a,b)=>a-b)[3]*1000;
 $('banksFig').innerHTML=`<figure><h3>Accuracy and compute at every K</h3>${controls('slots','Total Gaussian slots',16,4,2)}<div id="bankPlot"></div>${caption('Vertical axes are logarithmic. Position error is mean absolute disagreement with exact enumeration across 192 fixes. Time is the median of seven synchronized batches of all 16 tapes on CPU, after compilation and warmup.')}</figure><details><summary>All capacities and compile costs</summary>${table(['K','P(east) MAE','Position','ms','Build s'],rows.map(r=>[r.k,ex(r.mae[0]),ex(r.mae[1]),f(warm(r),3),f(r.compile_s,2)]))}</details>`;
 scrub('slots',k=>'K = '+k,k=>{
    let g='',r=rows[k-2];
    for(const [i,title,color,low,hi,fn] of [[0,'Position discrepancy',teal,-16,-4,r=>r.mae[1]],[1,'Milliseconds per batch',purple,-1,2,warm]]){
      const y=38+156*i,X=i=>68+i*19.5,Y=v=>y+91*(hi-Math.log10(v))/(hi-low);
      g+=text(0,y-19,title,color,'start')+text(355,y-19,i?f(fn(r),3)+' ms':ex(fn(r)),color,'end');
      for(const t of [low,hi])g+=line(68,Y(10**t),341,Y(10**t),'#d5dee6')+text(59,Y(10**t)+4,'10^'+t,muted,'end',13);
      const a=rows.map((row,j)=>[X(j),Y(fn(row))]);
      g+=line(X(k-2),y,X(k-2),y+91,muted,1,'3 3')+path(a,color)+a.map(([x,y],j)=>circle(x,y,j===k-2?6:2.8,color)).join('');
    }
    for(let t=2;t<=16;t+=2)g+=text(68+(t-2)*19.5,308,t);
    $('bankPlot').innerHTML=svg(g,315,'Position error and elapsed time for K from two to sixteen')+caption('At K = '+k+' the worst position discrepancy was '+ex(r.worst[1])+'. Beyond the numerical floor small differences are uninformative.')
 });
 $('banksExtra').innerHTML=note('The cost is real', 'The simple reducer recomputes all eligible pairs after every merge. The curve measures this standalone JAX implementation. It does not measure an optimized native engine or a speed comparison with hybrid-aif.');
}
function boat(){
 const a=d.boat, runs=a.runs;
 const metrics=['mixed','coarse','off'].map((k,i)=>[['Fine thrust','Three settings','Disabled'][i],f(mean(runs[k].map(r=>r.miss)),3),f(mean(runs[k].map(r=>r.fuel)),2)]);
 $('boatFig').innerHTML=`<figure><h3>Follow a diversion</h3>${controls('trip','Paired trial',31,1)}${controls('tick','Movement',8,5,1)}<div id="water"></div><button id="play">Play replay</button>
 ${caption('Paths show true position after each move. The pilot only sees a noisy fix before moving. Every controller receives the same disturbances. The vertical dashed line marks the tide change.')}</figure>${table(['Pilot','Mean miss','Effort'],metrics)}${caption('32 paired diversions. Squared thrust excludes maneuver costs. Coarse uses three values. Fine checks 21 proposals per route over three rounds.')}`;
 const plot=()=>{
    const j=+$('trip').value,t=+$('tick').value,s=runs.mixed[j].trace[t-1];
    const tracks=['mixed','coarse','off'].map(k=>[0,...runs[k][j].trace.map(r=>r.after)]);
    const low=Math.min(-1,...tracks.flat()),hi=Math.max(4,...tracks.flat()),Y=x=>162-112*(x-low)/(hi-low),X=i=>38+38*i;
    let g=text(3,19,'Fine',teal,'start')+text(176,19,'Three levels',purple)+text(355,19,'Off',rust,'end');
    g+=line(38,Y(3),343,Y(3),ink,1.3,'4 3')+text(32,Y(3)+4,'+3',ink,'end')+line(38,Y(0),343,Y(0),'#c2d6e1')+text(29,Y(0)+4,'0',ink,'end')+line(X(4),33,X(4),164,muted,1,'3 4');
    for(const i of [2,1,0]){
       const p=tracks[i].slice(0,t+1).map((v,n)=>[X(n),Y(v)]),c=[teal,purple,rust][i];
       g+=path(p,c,i===0?3:2)+circle(...p[t],4,c);
    }
    for(let n=0;n<=8;n++)g+=text(X(n),185,n,muted);
    $('water').innerHTML=svg(g,197,'Position by movement, with buoy at plus three')+stats(['Noisy fix',f(s.y)],['P(east)',pct(s.right,0)],['Thrust',f(s.thrust)])+
      caption('Fine pilot requests '+['anchor','drift','run'][s.u]+' with trim. The actual tide is '+(s.flow===1?'east':'west')+'. Position after the move is '+f(s.after)+'.')
 };
 scrub('trip',i=>'Seed '+(i+200),plot);scrub('tick',i=>i+' / 8',plot);animate('tick','play');
 $('boatExtra').innerHTML=note('Control · original station keeping','All 27 scores agreed to '+ex(Math.max(...a.controls.map(r=>r.max_error)))+' across both information settings and both reference capacities. The risk-only choice starts with anchor. Rewarding sensor information changes that first action to drift. This comparison starts from the shared initial belief.');
}
function rover(){
 const a=d.rover;
 const names=a.options;
 const describe=k=>k<4?'S'+(k+1):'C'+(k-3);
 const modes=['mixed','coarse','separate'],labels=['Fine search','Coarse search','Separate drive'];
 $('roverFig').innerHTML=`<figure><h3>Where should it drive?</h3>${controls('caseR','Starting conditions',11,11)}<div id="terrain"></div>${caption('Grid covers the 6 × 6 field. S marks sector sampling points and C marks chargers. The line is the requested straight approach. Each row uses the same 64 traction and noise draws.')}</figure>${table(['Approach','Within cell','Mean miss'],modes.map((k,i)=>[labels[i],pct(mean(a.cases.map(r=>r.runs[k].within)),2),f(mean(a.cases.map(r=>mean(r.runs[k].miss))),3)]))}${caption('12 snapshots × 64 paired approaches. Separate drive takes the scheduler’s first option and assumes full traction. Fine search uses 21 samples per route. Coarse uses three.') }`;
 scrub('caseR',i=>f(i+1,0)+' / 12',i=>{
   const b=a.cases[i],X=x=>58+(x+1)*40,Y=y=>258-(y+2)*40;
   let g=rect(58,18,240,240,'#f1ecdb');
   for(let j=0;j<=16;j++){
    const c=j===8?'#90a8ba':'#dbd7c8';
    g+=line(58,18+j*15,298,18+j*15,c)+line(58+j*15,18,58+j*15,258,c);
   }
   const xy=b.xy,[x,y]=a.targets[b.runs.mixed.option];
   g+=line(X(xy[0]),Y(xy[1]),X(x),Y(y),ink,3,'4 3');
   a.targets.forEach(([x,y],i)=>{g+=circle(X(x),Y(y),13,i<4?teal:purple)+text(X(x),Y(y)+4,describe(i),'white','middle',13)});
   g+=circle(X(xy[0]),Y(xy[1]),8,rust)+text(178,283,'Red dot = rover   ·   band '+b.band+' / 7');
   $('terrain').innerHTML=svg(g,293,'Rover grid, seven destinations and chosen first leg')+
     caption((b.known?'Local region previously sampled':'Uniform field knowledge')+' · original schedule '+b.route.map(describe).join(' → '))+
     table(['Control','Go to','Drive','Arrive'],modes.map((k,j)=>{const m=b.runs[k];return [labels[j],describe(m.option),f(m.drive),pct(m.within)]}))
 });
 const e=Math.max(...a.scores.flat().map((s,i)=>abs(s-a.native[Math.floor(i/343)][i%343])));
 $('roverExtra').innerHTML=note('Control · original solar scheduler','All 12 first options agreed across 4,116 policy scores. Maximum discrepancy '+ex(e)+'. This reproduces scheduler snapshots and does not test the complete 200-tick navigation stack.');
}
function robot(){
 const a=d.robot.rows;
 $('robotFig').innerHTML=`<figure><h3>Inspect a requested move</h3>${controls('pose','Learned snapshot',2,1)}${controls('target','New target',15,2)}<div id="motor"></div>${caption('Green dots are requested motor inputs. The same motor has a tighter limit on the second step. Gear multiplies the physical effect of the drive. The bounds apply to the electrical input.')}</figure>
 ${table(['Drive','Mean miss','Within 0.5'],['mixed','coarse','fixed'].map((k,i)=>{const t=a.flatMap(r=>r.gear_trials[k]);return [['Fine gears','Coarse gears','Unit gear'][i],f(mean(t.map(r=>r.miss)),3),pct(mean(t.map(r=>r.within)),2)]}))}
 ${caption('3 snapshots × 16 goals × 96 predictive draws. The same 96 worlds are reused for all goals at one snapshot. All methods see identical bounds.')}`;
 const plot=()=>{
    const b=a[+$('pose').value],j=+$('target').value, t=b.gear_trials.mixed[j],X=u=>180+200*u;
    let g=text(180,22,'Goal position '+f(t.goal));
    t.command.forEach((v,i)=>{
      const y=86+88*i,l=i?-.6:-.65,r=i?.35:.65;
      g+=text(180,y-22,'Drive '+(i+1)+'  ·  '+f(v)+' at '+f(t.gear[i],1)+'×')+line(50,y,310,y,'#dfddd8',9)+line(X(l),y,X(r),y,'#98cfbe',9)+line(180,y-9,180,y+9)+circle(X(v),y,8,teal)+text(X(l),y+25,l)+text(X(r),y+25,r)
    });
    $('motor').innerHTML=svg(g,209,'Two drive intervals and selected commands')+stats(['Forecast miss',f(t.miss)],['Within 0.5',pct(t.within,0)],['Goal',f(t.goal)])
 };
 scrub('pose',i=>(i+1)+' / 3',plot);scrub('target',i=>(i+1)+' / 16',plot);
 $('robotExtra').innerHTML=`<article><h3>Control · original adaptive robot</h3>
 ${table(['Goal','Native','Integral','Applied','Sensor'],a.map(r=>[r.goal,f(r.native[0],3),f(r.graph[0],3),r.applied,r.reading??'Missing']))}
 <p>The original rolling proposal uses a projection. Commands differ by up to ${f(Math.max(...a.map(r=>abs(r.native[0]-r.graph[0]))),4)}. The external integration agrees with independent direct propagation to within 10⁻⁸. An override updates the model using the applied drive. The missing reading skips motor learning.</p>
 <details><summary>See a signed CFFG ledger</summary><p>First snapshot, first start and calibration, test observation 2.75 standard deviations from the prediction. These rows explain one conditional calculation.</p>
 ${table(['Owner','Nats'],Object.entries(a[0].curves[0].rows).map(([k,v])=>[k,f(v,4)]))}${caption('Total '+f(Object.values(a[0].curves[0].rows).reduce((s,v)=>s+v,0),4)+' nats. The command search also includes separate gear and effort costs.')}</details></article>`
}
rescue();sensors();banks();boat();rover();robot();


function currents(){
 const a=d.banks;
 $('banksExtra').insertAdjacentHTML('beforeend',`<figure><h3>What did the current do?</h3>${controls('tide','Forced tide replay',15)}<div id="tides"></div>${caption('The stripe changes at the first fix after each group of four moves. It shows the hidden tide for the outgoing move. The filter sees only fixes and actions. Beneath the position traces is the full model’s eastward probability for the next movement. The dark blocks are anchor, drift and run commands. The final command has no subsequent reading.')}</figure>`);
 scrub('tide',i=>'Seed '+(i+20),i=>{
  const all=[a.y[i],a.truth[i],a.exact[i].map(r=>r[1])],X=j=>24+j*28,
    bot=Math.min(...all.flat()), high=Math.max(...all.flat()), Y=x=>145-(x-bot)/(high-bot)*88;
  let g=text(0,17,'Fix',rust,'start')+text(178,17,'Actual position',ink)+text(360,17,'Estimate',teal,'end');
  for(let n=0;n<3;n++){
    const start=X(4*n),end=n===2?349:X(4*n+4);
    g+=rect(start,28,end-start,22,n===1?'#efe1d0':'#dbe9f1',0)+text((start+end)/2,44,n===1?'West':'East');
    if(n>0)g+=line(start,50,start,150,muted,1,'3 4');
  }
  g+=line(12,Y(0),344,Y(0),'#cedbe2')+text(1,Y(0)+5,0,muted,'start',12);
  for(const j of [1,2,0]){
    const p=all[j].map((x,k)=>[X(k),Y(x)]);
    g+=j===0?p.map(r=>circle(...r,3,rust)).join(''):path(p,j===1?ink:teal,j===1?3:1.8)
  }
  g+=text(9,171,'P(east) after each observation',ink,'start');
  a.actions.forEach((u,j)=>{
    const p=a.exact[i][j][0],x=X(j);
    g+=rect(x-11,180,22,48,'#e9eef3',2)+rect(x-11,228-48*p,22,48*p,teal,2)+rect(x-11,234,22,22,ink,3)+text(x,250,['A','D','R'][u],'white');
  });
  $('tides').innerHTML=svg(g,267,'True and observed positions with inferred east probability');
 })
}
currents();
if(location.hash)document.getElementById(location.hash.slice(1))?.scrollIntoView();
