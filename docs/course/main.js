{
const order=P.map(p=>p.id),norm=s=>s.toLowerCase();
// Every glossary name, longest first, so that "KV cache" wins over "cache".
const names={};G.forEach((g,i)=>[g[0],...(g[2]||[])].forEach(n=>names[norm(n)]=i));
const re=new RegExp('(?<![\\w/.-])('+Object.keys(names).sort((a,b)=>b.length-a.length).map(n=>n.replace(/[.*+?^${}()|[\]\\\/]/g,'\\$&')).join('|')+')(?![\\w/-]|\\.\\w)','gi');
// These are also normal English words, so they are linked only on the pages where they have the technical meaning.
const llm='attention cache',voice='sound listening speaking',only={Query:llm,Key:llm,Value:llm,Head:llm+' layers',Block:'quantization async',Scale:'quantization',Shape:'tensors attention layers',Window:voice,Sample:voice,Cancel:'streaming',Gate:'layers',Frame:'speaking',Band:voice,Phase:'speaking',Blank:'listening',Model:'home tensors training'};
const addTerms=(root,skip=-1)=>{const seen=new Set([skip]),w=document.createTreeWalker(root,NodeFilter.SHOW_TEXT),all=[];
 while(w.nextNode())if(!w.currentNode.parentElement.closest('h1,h2,h3,a,button,svg,code,pre,.eq,.tk,output,summary,script,[id]:not(main):not(#pop)'))all.push(w.currentNode);
 for(const n of all){const t=n.nodeValue;let last=0,f=null;for(const m of t.matchAll(re)){const i=names[norm(m[0])];const o=only[G[i][0]];if(seen.has(i)||o&&!o.split(' ').includes(location.hash.slice(1)||'home'))continue;seen.add(i);f??=document.createDocumentFragment();f.append(t.slice(last,m.index));const b=document.createElement('button');b.className='term';b.dataset.g=i;b.textContent=m[0];f.append(b);last=m.index+m[0].length}
  if(f){f.append(t.slice(last));n.replaceWith(f)}}};
const pop=$('pop');let from=null;
const define=i=>{const[n,d,,pg]=G[i],p=P.find(x=>x.id==pg);pop.innerHTML=`<button class="b x" aria-label="Close">×</button><b>${esc(n)}</b><p>${d}</p>${p&&location.hash!='#'+pg?`<p style="margin-top:8px"><a href="#${pg}">Full page: ${esc(p.t)}</a></p>`:''}`;pop.hidden=false;addTerms(pop.querySelector('p'),i)};
const close=()=>{if(!pop.hidden){pop.hidden=true;from?.focus?.({preventScroll:true})}};
document.addEventListener('click',e=>{const t=e.target.closest('.term');if(t){if(!pop.contains(t))from=t;define(+t.dataset.g);return}if(e.target.closest('#pop .x')||!e.target.closest('#pop'))close()});
document.addEventListener('keydown',e=>{if(e.key=='Escape')close()});
const road=$('road');$('where').onclick=()=>{$('rm').innerHTML=roadmap(location.hash.slice(1));road.showModal();road.querySelector('[aria-current]')?.scrollIntoView({block:'center'})};
$('rx').onclick=()=>road.close();road.onclick=e=>{if(e.target==road||e.target.closest('a'))road.close()};
// A topic is read when its end comes into view after scrolling.
let cur=null;addEventListener('scroll',()=>{if(scrollY>200&&STOPS.includes(cur)&&!done.has(cur)&&$('main').querySelector('footer').getBoundingClientRect().top<innerHeight){done.add(cur);keep();drawTrack(cur)}},{passive:true});
let stop=null;
const show=()=>{stop?.();stop=null;pop.hidden=true;const id=location.hash.slice(1),k=Math.max(0,order.indexOf(id)),p=P[k],a=P[k-1],b=P[k+1];
 $('main').innerHTML=`<header><h1>${p.h||p.t}</h1><p class="lead">${p.lead}</p>${p.hero||''}</header>${p.body}<footer style="border-top:1px solid var(--line)"><div class="pn">${a?`<a href="#${a.id}">← ${a.t}</a>`:'<span></span>'}${b?`<a href="#${b.id}">${b.t} →</a>`:''}</div></footer>`;
 stop=p.init?.()||null;addTerms($('main'));cur=p.id;drawTrack(p.id);if(road.open)road.close();
 $('prev').href='#'+(a||p).id;$('next').href='#'+(b||p).id;document.title=k?p.t+' | Inside VARsistant':'Inside VARsistant';scrollTo(0,0)};
addEventListener('hashchange',show);show();
}
