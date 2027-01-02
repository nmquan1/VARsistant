// Small helpers shared by every page.
const $=id=>document.getElementById(id),P=[];
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const fx=(x,n=2)=>(x<0?'−':'')+Math.abs(x).toFixed(n),num=x=>Math.round(x).toLocaleString('en-US'),pct=p=>p>.9995?'over 99.9%':p<.001?'under 0.1%':(p*100).toFixed(1)+'%';
const fr=(a,b)=>`<span class="fr"><span>${a}</span><span>${b}</span></span>`,eq=h=>`<div class="eq">${h}</div>`;
const two=(h,text,pic)=>`<section><div class="two"><div><h2>${h}</h2>${text}</div><div>${pic}</div></div></section>`;
const wide=(h,body)=>`<section><h2>${h}</h2>${body}</section>`;
const why=a=>`<ol class="why">${a.map(x=>`<li>${x}</li>`).join('')}</ol>`;
const check=a=>`<section><h2>Check yourself</h2>${a.map(([q,r])=>`<details><summary>${q}</summary><p>${r}</p></details>`).join('')}</section>`;
const rng=(id,label,min,max,val,step=1)=>`<label class="r" for="${id}"><span>${label}</span><output id="${id}-o"></output><input type="range" id="${id}" min="${min}" max="${max}" value="${val}" step="${step}"></label>`;
const btns=(id,a,on=0)=>`<div class="bs" id="${id}">${a.map((x,i)=>`<button class="b" data-i="${i}" aria-pressed="${i==on}">${x}</button>`).join('')}</div>`;
const row=(l,w,v,h)=>`<div class="row ${h?'h':''}"><span>${l}</span><div><i style="width:${Math.max(0,Math.min(100,w))}%"></i></div><span>${v}</span></div>`;
const svg=(w,h,label,body='',id='')=>`<div class="scroll"><svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${label}" ${id?`id="${id}"`:''}>${body}</svg></div>`;
// live(ids, draw): run draw(values) now and whenever one of the sliders moves.
const live=(ids,draw)=>{const f=()=>draw(...ids.map(i=>+$(i).value));ids.forEach(i=>$(i).addEventListener('input',f));f()};
const pick=(id,draw,on=0)=>{const b=[...$(id).children];$(id).onclick=e=>{const t=e.target.closest('button');if(!t)return;b.forEach(x=>x.setAttribute('aria-pressed',x==t));draw(+t.dataset.i)};draw(on)};
const out=(id,t)=>{$(id+'-o').textContent=t};
const softmax=z=>{const m=Math.max(...z),e=z.map(x=>Math.exp(x-m)),s=e.reduce((a,b)=>a+b);return e.map(x=>x/s)};
const rand=seed=>()=>{seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296};
const normal=r=>Math.sqrt(-2*Math.log(1-r()))*Math.cos(2*Math.PI*r());
const path=(f,x0,x1,n=300)=>'M'+Array.from({length:n+1},(_,i)=>{const[x,y]=f(x0+(x1-x0)*i/n);return x.toFixed(1)+' '+y.toFixed(1)}).join('L');
const line=(d,c='var(--ink)',w=3,x='')=>`<path d="${d}" fill="none" stroke="${c}" stroke-width="${w}" ${x}/>`;
const txt=(x,y,t,a='start',c='')=>`<text x="${x}" y="${y}" text-anchor="${a}" ${c?`class="${c}"`:''}>${t}</text>`;
const box=(x,y,w,h,f='var(--ink)')=>`<rect x="${x}" y="${y}" width="${Math.max(0,w)}" height="${h}" fill="${f}"/>`;
const inapp=(t,f)=>`<section><h2>Where this is in VARsistant</h2><p>${t}</p><p class="s">${f.map(x=>`<code>${x}</code>`).join(' · ')}</p></section>`;

// The roadmap: groups of topics in reading order, and which ones were read.
const MAP=[['The model',['tensors','training']],['The language model',['tokens','attention','layers','next','cache']],['The hardware',['gpu','quantization']],['The voice',['sound','listening','speaking']],['The program',['async','measuring','streaming']]];
const STOPS=MAP.flatMap(g=>g[1]),done=new Set();
try{JSON.parse(localStorage.getItem('read')||'[]').forEach(i=>STOPS.includes(i)&&done.add(i))}catch{}
const keep=()=>{try{localStorage.setItem('read',JSON.stringify([...done]))}catch{}};
const state=(i,now)=>(i==now?'now ':'')+(done.has(i)?'done':'');
const roadmap=now=>`<div class="map">${MAP.map(([n,a])=>`<div class="g"><div class="gn"><b>${n}</b></div>${a.map(i=>{const p=P.find(x=>x.id==i);return`<a class="st ${state(i,now)}" href="#${i}" ${i==now?'aria-current="page"':''}><i></i><b>${p.t}</b><span>${p.q}</span>${done.has(i)?'<small>Read</small>':''}</a>`}).join('')}</div>`).join('')}</div>`;
const drawTrack=now=>{$('track').innerHTML=MAP.map(([n,a])=>`<span>${a.map(i=>{const t=P.find(x=>x.id==i).t;return`<a class="${state(i,now)}" href="#${i}" title="${t}" aria-label="${t}${done.has(i)?', read':''}" ${i==now?'aria-current="page"':''}><i></i></a>`}).join('')}</span>`).join('');$('where').textContent=STOPS.includes(now)?P.find(x=>x.id==now).t:'Roadmap'};
