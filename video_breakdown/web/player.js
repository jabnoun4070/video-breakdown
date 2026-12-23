'use strict';
const D=JSON.parse(document.getElementById('data').textContent),S=D.sentences,T=D.tracks,X=D.sounds||[],U=D.music||[],L=D.video.duration;
const C=D.scenes||[],F=D.faces_of||[],O=D.objects||{labels:[],frames:[]},K=D.chapters||[],Z=D.translations||{},R=D.text||[],CUTS=D.cuts||[];
const $=id=>document.getElementById(id),video=$('video'),css=getComputedStyle(document.documentElement);
const ORDER=['Surprise','Happiness','Neutral','Sadness','Disgust','Fear','Anger','Uncertain'],KEYS=['Neutral','Happiness','Surprise','Sadness','Fear','Disgust','Anger'];
const color=e=>css.getPropertyValue('--'+e).trim()||'#8f98ad';
const el=(t,c,x)=>{const e=document.createElement(t);if(c)e.className=c;if(x!=null)e.textContent=x;return e};
const clock=s=>{s=Math.max(0,Math.floor(s));const h=Math.floor(s/3600),m=Math.floor(s/60)%60,r=String(s%60).padStart(2,'0');return h?`${h}:${String(m).padStart(2,'0')}:${r}`:`${m}:${r}`};
const pct=x=>Math.round(x*100)+'%',pretty=t=>t[0]+t.slice(1).toLowerCase(),sum=a=>a.reduce((x,y)=>x+y,0);
const key=e=>{const k=el('i','key '+e);if(e!=='Uncertain')k.style.background=color(e);return k};
const speakers=D.speakers.map(p=>p.speaker),byId=new Map(F.map(p=>[p.id,p])),personOf=v=>F.find(p=>p.speaker===v);
const profile=v=>D.speakers.find(p=>p.speaker===v)||{};
let now=0,view=[0,Math.min(L,L>240?120:L)],layers={faces:true,objects:false,info:true,place:false},follow=true,shown=S,current=-1,scene=-1,thing='',tab='lines';

/* ---------- Your corrections, kept in this browser and in the tool when it runs ---------- */
const JOB=(location.pathname.match(/^\/files\/([0-9a-f]{32})\//)||[])[1],STORE=`video-breakdown:${D.title}:${Math.round(L*10)}`;
const blank=()=>({lines:{},names:{},people:{}});let edits=blank(),saveTimer;
try{edits={...edits,...JSON.parse(localStorage.getItem(STORE)||'{}')}}catch{}
function save(){try{localStorage.setItem(STORE,JSON.stringify(edits))}catch{}
  if(JOB){clearTimeout(saveTimer);saveTimer=setTimeout(()=>fetch(`/api/jobs/${JOB}/corrections`,{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify(edits)}).catch(()=>{}),600)}}
const edit=s=>edits.lines[s.id]||{},change=(s,v)=>{edits.lines[s.id]={...edit(s),...v,checked:true};save()};
const who=s=>edit(s).speaker||s.speaker,said=s=>edit(s).text??s.text;
const nameOf=v=>edits.names[v]||(D.names||{})[v]||v;
const personName=p=>p.speaker?(edits.names[p.speaker]||(D.names||{})[p.speaker]||p.name||p.speaker):edits.people[p.id]||p.name||`Person ${p.id}`;
const about=v=>{const p=profile(v);return[p.age!=null&&`about ${p.age}`,p.gender&&p.gender!=='unclear'&&p.gender].filter(Boolean).join(', ')};

/* ---------- Emotions: any model of the list, any weights ---------- */
const M=D.models||{text:[],audio:[],face:[]},W={text:0,audio:0,face:0,w:{text:D.weights.text_weight,audio:D.weights.voice_weight,face:D.weights.face_weight},below:D.weights.uncertain_below,margin:D.weights.uncertain_margin};
const START=JSON.stringify(W),hasEmotion=S.some(s=>s.emotion);
function scoresOf(kind,s,n=W[kind]){const e=s.emotion;if(!e)return null;const all=e.models&&e.models[kind];
  if(all){const v=all[n];return v?Object.fromEntries(KEYS.map((k,i)=>[k,v[i]])):null}return e[kind]||null}
function mix(s){if(!s.emotion)return;let total=0;const out=Object.fromEntries(KEYS.map(k=>[k,0]));
  for(const kind of['text','audio','face']){const v=scoresOf(kind,s),w=W.w[kind];if(!v||!w)continue;total+=w;for(const k of KEYS)out[k]+=v[k]*w}
  if(!total){s.mix={scores:null,best:'',final:'Uncertain',confidence:0};return}
  for(const k of KEYS)out[k]/=total;const rank=[...KEYS].sort((a,b)=>out[b]-out[a]),[a,b]=rank,sure=out[a]>=W.below&&out[a]-out[b]>=W.margin&&!(s.emotion.thin&&a!=='Neutral');
  s.mix={scores:out,best:a,final:sure?a:'Uncertain',confidence:out[a]}}
S.forEach(mix);
const feel=s=>edit(s).emotion||(s.mix?s.mix.final:'');

document.title=D.title;$('title').textContent=D.title;
$('facts').textContent=[clock(L),S.length&&`${speakers.length} speaker${speakers.length>1?'s':''}`,S.length&&`${S.length} sentences`,C.length&&`${C.length} scene${C.length>1?'s':''}`,F.length&&`${F.length} ${F.length>1?'people':'person'} on screen`,O.labels.length&&`${D.object_table.length} kinds of objects`].filter(Boolean).join(', ');
if(D.notes.length){$('notes').hidden=false;$('notes').textContent=D.notes.join(' ')}
for(const[f,n,ok]of[['sentences.csv','Sentences (CSV)',S.length],['speakers.csv','Speakers (CSV)',S.length],['people.csv','People on screen (CSV)',F.length],['scenes.csv','Scenes (CSV)',C.length],['objects.csv','Objects (CSV)',(D.object_table||[]).length],['text_on_screen.csv','Text on screen (CSV)',R.length],['sounds.csv','Sounds (CSV)',1],['faces.csv','Faces (CSV)',T.length],['subtitles/original.srt','Subtitles (SRT)',S.length],...Object.keys(Z).map(z=>[`subtitles/${z.toLowerCase()}.srt`,`Subtitles in ${z} (SRT)`,1]),['elan.eaf','Annotations for ELAN (EAF)',S.length],['result.json','Everything (JSON)',1]])if(ok){const a=el('a','',n);a.href=f;a.download='';$('fileList').append(a)}
document.addEventListener('click',e=>{if(!$('files').contains(e.target))$('files').open=false});
video.src=D.video.file;video.onerror=()=>$('missing').hidden=false;
$('local').onchange=e=>{const f=e.target.files[0];if(f){video.src=URL.createObjectURL(f);$('missing').hidden=true}};
if(D.home){$('home').hidden=false;$('home').href=D.home.url;$('home').textContent=D.home.text}
let toastTimer;const toast=t=>{$('toast').textContent=t;$('toast').hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').hidden=true,2600)};

/* ---------- Canvas helpers ---------- */
function fit(c,h){const w=c.clientWidth,r=devicePixelRatio||1;if(h)c.style.height=h+'px';else h=c.clientHeight;
  if(c.width!==Math.round(w*r)||c.height!==Math.round(h*r)){c.width=Math.round(w*r);c.height=Math.round(h*r)}
  const g=c.getContext('2d');g.setTransform(r,0,0,r,0,0);g.clearRect(0,0,w,h);return[g,w,h]}
let hatch;
function paint(g,e){if(e&&e!=='Uncertain'){g.fillStyle=color(e);return}
  if(!hatch){const c=document.createElement('canvas');c.width=c.height=6;const k=c.getContext('2d');k.fillStyle='#3b445f';k.fillRect(0,0,6,6);k.strokeStyle='#aab3ca';k.lineWidth=1.3;k.beginPath();for(const d of[-6,0,6]){k.moveTo(d,6);k.lineTo(d+6,0)}k.stroke();hatch=c}
  g.fillStyle=e?g.createPattern(hatch,'repeat'):'#8f98ad'}
const last=(list,t,get)=>{let a=0,b=list.length-1,r=-1;while(a<=b){const m=a+b>>1;if(get(list[m])<=t){r=m;a=m+1}else b=m-1}return r};
function at(t){const r=last(S,t,s=>s.start);for(let i=r;i>=0&&i>r-4;i--)if(S[i].end>=t)return i;return -1}
function box(k,t){const p=k.points;if(t<k.start-.1||t>k.end+.1)return null;const a=Math.max(0,last(p,t,q=>q[0])),u=p[a],v=p[a+1];
  if(!v)return u.slice(1);const f=Math.min(1,Math.max(0,(t-u[0])/(v[0]-u[0])));return[1,2,3,4].map(i=>u[i]+(v[i]-u[i])*f)}
const talking=(k,t)=>{const q=k.talk;if(!q||!q.length)return false;const i=last(q,t+.1,r=>r[0]);return i>=0&&t-q[i][0]<.35&&q[i][1]>.5};
const moodOf=(k,t)=>{const name=M.face[W.face],q=name&&k.moods&&k.moods[name];if(!q||!q.length)return null;const i=Math.max(0,last(q,t+.5,r=>r[0]));return Math.abs(q[i][0]-t)<1.2&&q[i][2]>=.7?KEYS[q[i][1]]:null};

/* Objects between two looks: the same kind of thing, close to where it was, moves smoothly */
const cutBetween=(a,b)=>{const i=last(CUTS,b,x=>x);return i>=0&&CUTS[i]>a};
function objectsAt(t){const Q=O.frames,i=last(Q,t,f=>f[0]);if(i<0)return[];const a=Q[i],b=Q[i+1];if(t-a[0]>1.2||cutBetween(a[0],t))return b&&b[0]-t<.4&&!cutBetween(t,b[0])?b[1]:[];
  if(!b||b[0]-a[0]>1.5||cutBetween(a[0],b[0]))return a[1];const f=(t-a[0])/(b[0]-a[0]),used=new Set();
  return a[1].map(o=>{let best=-1,d=160;b[1].forEach((n,j)=>{if(n[0]!==o[0]||used.has(j))return;const q=Math.abs(n[2]+n[4]/2-o[2]-o[4]/2)+Math.abs(n[3]+n[5]/2-o[3]-o[5]/2);if(q<d){d=q;best=j}});
    if(best<0)return f<.5?o:null;used.add(best);const n=b[1][best];return[o[0],o[1],...[2,3,4,5].map(z=>o[z]+(n[z]-o[z])*f)]}).filter(Boolean)}

function drawBoxes(){const[g,w,h]=fit($('boxes'));const r=Math.min(w/D.video.width,h/D.video.height),vw=D.video.width*r,vh=D.video.height*r,ox=(w-vw)/2,oy=(h-vh)/2;
  g.textBaseline='middle';const taken=[];
  const label=(text,x,y,strong,below)=>{g.font=(strong?'600 13px':'12px')+' system-ui,sans-serif';const tw=g.measureText(text).width+12,h=strong?21:17;x=Math.min(Math.max(ox,x),ox+vw-tw);y=Math.min(Math.max(oy,y),oy+vh-h);
    for(let n=0;n<4&&taken.some(q=>x<q[0]+q[2]&&x+tw>q[0]&&y<q[1]+q[3]&&y+h>q[1]);n++)y+=below?h+1:-(h+1);taken.push([x,y,tw,h]);
    g.fillStyle=strong==='talk'?'#cfe0ff':'#171b2ad9';g.beginPath();g.roundRect(x,y,tw,h,3);g.fill();g.fillStyle=strong==='talk'?'#171b2a':strong?'#fff':'#cfe0ff';g.fillText(text,x+6,y+h/2+.5)};
  if(layers.faces)for(const k of T){const b=box(k,now);if(!b)continue;const x=ox+b[0]*vw,y=oy+b[1]*vh,bw=b[2]*vw,bh=b[3]*vh,c=Math.min(18,bw*.28),on=talking(k,now),p=byId.get(k.person);
    g.beginPath();for(const[px,py,sx,sy]of[[x,y,1,1],[x+bw,y,-1,1],[x,y+bh,1,-1],[x+bw,y+bh,-1,-1]]){g.moveTo(px+sx*c,py);g.lineTo(px,py);g.lineTo(px,py+sy*c)}
    g.lineWidth=on?6:4;g.strokeStyle='#171b2a99';g.stroke();g.lineWidth=on?3.5:2;g.strokeStyle='#cfe0ff';g.stroke();
    const mood=layers.info?moodOf(k,now):null;label((p?personName(p):`Face ${k.id}`)+(on?' speaks':mood&&mood!=='Neutral'?`, ${mood.toLowerCase()}`:''),x,y+bh+6,on?'talk':true,true)}
  if(layers.objects||thing){const seen={};let n=0;for(const o of objectsAt(now)){const name=O.labels[o[0]];if(thing?name!==thing:(name==='Person'&&layers.faces&&T.length))continue;seen[name]=(seen[name]||0)+1;if(!thing&&(seen[name]>3||++n>14))continue;
      const x=ox+o[2]/1000*vw,y=oy+o[3]/1000*vh,bw=o[4]/1000*vw,bh=o[5]/1000*vh;g.lineWidth=thing?3:1;g.strokeStyle=thing?'#ffd479':'#cfe0ffb0';g.beginPath();g.roundRect(x,y,bw,bh,4);g.stroke();label(name,x+3,y+3,thing?true:false,true)}}}

/* ---------- Captions and the two cards on the video ---------- */
function parts(s){const e=edit(s);if(e.text!=null&&e.text!==s.text){const w=e.text.split(/\s+/),d=(s.end-s.start)/w.length;return w.map((x,i)=>[x,s.start+i*d,false])}
  const out=[],q=[...(s.sounds||[])].sort((a,b)=>a.after-b.after||a.start-b.start);s.words.forEach((w,i)=>{while(q.length&&q[0].after<=i){const x=q.shift();out.push([`[${x.tag}]`,x.start,true])}out.push([w[0],w[1],false])});for(const x of q)out.push([`[${x.tag}]`,x.start,true]);return out}
/* The card goes to the side where it hides no face */
let right=false,sideAt=-9;function sides(){if(Math.abs(now-sideAt)<.4)return;sideAt=now;const q=T.map(k=>box(k,now)).filter(b=>b&&b[1]<.45),l=q.some(b=>b[0]<.27),r=q.some(b=>b[0]+b[2]>.73);$('hud').classList.toggle('slim',l&&r);const next=l&&!r?true:r&&!l?false:right;if(next!==right){right=next;$('hud').classList.toggle('right',right);$('place').classList.toggle('left',right)}}
let hudAt='',heardAt=null,capParts=[];
function drawInfo(i){const s=S[i],sound=s?null:X.find(x=>x.start<=now&&Math.max(x.end,x.start+.8)>=now)||null,mode=$('subs').value,own=mode==='original'||mode.startsWith('+'),z=mode.replace('+',''),stamp=[i,mode,s&&feel(s),s&&who(s),s&&said(s),s&&nameOf(who(s))].join();
  if(stamp!==hudAt||sound!==heardAt){hudAt=stamp;heardAt=sound;$('line1').replaceChildren();$('line2').textContent=s&&Z[z]?Z[z][i]||'':'';
    capParts=s?own?parts(s):[]:sound&&mode?[[`[${sound.tag}]`,sound.start,true]]:[];for(const w of capParts)$('line1').append(el('span',w[2]?'tagged':'',w[0]),' ');
    if(s){const v=who(s),e=feel(s),p=personOf(v);$('hudWho').textContent=nameOf(v);$('hudAge').textContent=about(v);$('hudFace').hidden=!(p&&p.cover);if(p&&p.cover)$('hudFace').src='faces/'+p.cover;
      $('hudFeel').textContent=e;$('hudKey').className='key '+e;$('hudKey').style.background=e&&e!=='Uncertain'?color(e):'';$('hudKey').hidden=!e;
      const m=$('meter');m.replaceChildren();if(s.mix&&s.mix.scores)Object.entries(s.mix.scores).sort((a,b)=>b[1]-a[1]).slice(0,3).forEach(([n,v])=>{const i=el('i'),f=el('s');f.style.width=pct(v);f.style.background=color(n);i.append(f);m.append(el('span','',n),i)})}}
  $('hud').hidden=!s||!layers.info;sides();$('caption').hidden=!$('line1').childNodes.length&&!$('line2').textContent;
  [...$('line1').children].forEach((c,j)=>{if(!capParts[j])return;if(capParts[j][2])c.style.opacity=capParts[j][1]<=now?1:.45;else c.className=capParts[j][1]<=now?'said':''});
  const c=C[scene];$('place').hidden=!layers.place||!c;if(c&&layers.place){$('placeTitle').textContent=c.title||`Scene ${c.id}`;$('placeAbout').textContent=c.place||c.objects.slice(0,5).join(', ')}}

/* ---------- Timeline ---------- */
const LANE=28,TOP=22,GAP=17,SHOW=C.length?30+GAP:0,HEARD=X.length||U.length?LANE+GAP:0,FACE=F.length||T.length?12+GAP:0;
const lanesTop=()=>TOP+SHOW;
function drawOverview(){const[g,w,h]=fit($('overview'));g.fillStyle='#20263a';g.fillRect(0,0,w,h);
  for(const s of S){paint(g,feel(s));g.fillRect(s.start/L*w,5,Math.max(1,(s.end-s.start)/L*w),h-10)}
  const a=view[0]/L*w,b=view[1]/L*w;g.fillStyle='#171b2aa6';g.fillRect(0,0,a,h);g.fillRect(b,0,w-b,h);
  g.fillStyle='#cfe0ff';for(const c of K)if(c.start>0)g.fillRect(c.start/L*w,0,1.5,h);
  g.strokeStyle='#cfe0ff';g.lineWidth=2;g.strokeRect(a+1,1,Math.max(4,b-a-2),h-2);g.fillStyle='#fff';g.fillRect(now/L*w-1,0,2,h)}
const clip=(g,t,w)=>{if(g.measureText(t).width<=w)return t;while(t&&g.measureText(t+'…').width>w)t=t.slice(0,-1);return t.length>2?t.trimEnd()+'…':''};
const pictures={};const picture=n=>{if(!pictures[n]){const i=pictures[n]=new Image();i.src='scenes/'+n;i.onload=()=>drawLanes()}return pictures[n]};
function drawLanes(){const n=speakers.length,h=lanesTop()+n*(LANE+GAP)+HEARD+FACE+(thing?12+GAP:0)+2,[g,w]=fit($('lanes'),h),x=t=>(t-view[0])/(view[1]-view[0])*w;
  g.font='12px system-ui,sans-serif';g.textBaseline='middle';
  const step=[.5,1,2,5,10,15,30,60,120,300,600,900,1800,3600].find(s=>s/(view[1]-view[0])*w>72)||7200;
  for(let t=Math.ceil(view[0]/step)*step;t<=view[1];t+=step){g.fillStyle='#3b445f';g.fillRect(x(t),TOP-4,1,h-TOP);const name=clock(t)+(step<1&&t%1?'.5':'');g.fillStyle='#aab3ca';if(x(t)+3+g.measureText(name).width<=w)g.fillText(name,x(t)+3,9)}
  const lane=(name,y,size)=>{g.fillStyle='#aab3ca';g.fillText(name,0,y+6);g.fillStyle='#20263a';g.fillRect(0,y+14,w,size)};
  if(SHOW){lane('Scenes',TOP,30);for(const c of C){if(c.end<view[0]||c.start>view[1])continue;const a=x(c.start),b=x(c.end)-a,l=Math.max(0,a),r=Math.min(w,a+b);g.fillStyle=c===C[scene]?'#3b476b':'#2a3149';g.fillRect(l,TOP+14,Math.max(1,r-l-1.5),30);let left=l;
      if(r-l>46&&c.pictures.length){const i=picture(c.pictures[Math.min(1,c.pictures.length-1)]);if(i.complete&&i.naturalWidth)g.drawImage(i,l,TOP+14,30*i.naturalWidth/i.naturalHeight>r-l-2?r-l-2:30*i.naturalWidth/i.naturalHeight,30);left=l+Math.min(r-l-2,54)}
      g.fillStyle='#eef1f8';const t=clip(g,c.title||c.objects.slice(0,3).join(', ')||`Scene ${c.id}`,r-left-12);if(t)g.fillText(t,left+7,TOP+29.5)}}
  const top=lanesTop();speakers.forEach((p,i)=>lane(nameOf(p),top+i*(LANE+GAP),LANE));
  const dim=new Set(shown),all=shown.length===S.length;
  for(const s of S){if(s.end<view[0]||s.start>view[1])continue;const y=top+speakers.indexOf(who(s))*(LANE+GAP)+14,a=x(s.start),bw=Math.max(2,x(s.end)-a-2);
    g.globalAlpha=all||dim.has(s)?1:.2;const e=feel(s);paint(g,e);g.beginPath();g.roundRect(a,y,bw,LANE,Math.min(4,bw/2));g.fill();
    if(s===S[current]){g.strokeStyle='#fff';g.lineWidth=2;g.stroke()}
    if(e){g.font='600 12px system-ui,sans-serif';const tw=g.measureText(e).width;if(bw>tw+12&&a>-4){if(e==='Uncertain'){g.fillStyle='#3b445f';g.fillRect(a+4,y+5,tw+6,18);g.fillStyle='#fff'}else g.fillStyle='#10131f';g.fillText(e,a+7,y+LANE/2+.5)}g.font='12px system-ui,sans-serif'}
    g.globalAlpha=1}
  let y=top+n*(LANE+GAP);
  if(HEARD){lane('Sounds and music',y,LANE);
    for(const m of U){if(m.end<view[0]||m.start>view[1])continue;const a=Math.max(0,x(m.start)),b=Math.min(w,x(m.end));g.fillStyle='#4a5a86';g.fillRect(a,y+14,Math.max(1,b-a),LANE);if(b-a>50){g.fillStyle='#eef1f8';g.fillText('Music',a+6,y+14+LANE/2)}}
    let free=-1;for(const e of X){if(e.end<view[0]||e.start>view[1])continue;const a=x(e.start),b=Math.max(3,x(e.end)-a),on=!$('bySound').value||$('bySound').value===e.tag;g.globalAlpha=on?1:.25;g.fillStyle='#cfe0ff';g.beginPath();g.roundRect(a,y+16,b,LANE-4,Math.min(4,b/2));g.fill();
      const t=pretty(e.tag),tw=g.measureText(t).width;if(b>tw+10){g.fillStyle='#171b2a';g.fillText(t,a+5,y+14+LANE/2)}else if(a>free&&a+b+4+tw<w&&!X.some(o=>o!==e&&x(o.start)>a&&x(o.start)<a+b+8+tw)){g.fillStyle='#eef1f8';g.fillText(t,a+b+4,y+14+LANE/2);free=a+b+8+tw}}g.globalAlpha=1;y+=HEARD}
  if(FACE){lane('On screen',y,12);g.fillStyle='#cfe0ff';g.globalAlpha=.42;for(const k of T)if(k.end>view[0]&&k.start<view[1])g.fillRect(x(k.start),y+14,Math.max(1,x(k.end)-x(k.start)),12);g.globalAlpha=1;y+=FACE}
  if(thing){lane(thing,y,12);g.fillStyle='#ffd479';for(const[a,b]of(D.object_table.find(o=>o.name===thing)||{ranges:[]}).ranges)if(b>view[0]&&a<view[1])g.fillRect(x(a),y+14,Math.max(2,x(b)-x(a)),12)}
  g.fillStyle='#fff';g.fillRect(x(now)-1,TOP-6,2,h)}
function setView(a,b){let d=Math.min(L,Math.max(Math.min(L,4),b-a));a=Math.max(0,Math.min(L-d,a));view=[a,a+d];drawOverview();drawLanes()}
function zoom(f,c=now>=view[0]&&now<=view[1]?now:(view[0]+view[1])/2){const d=(view[1]-view[0])*f;setView(c-(c-view[0])*f,c-(c-view[0])*f+d)}
$('in').onclick=()=>zoom(.5);$('out').onclick=()=>zoom(2);$('fit').onclick=()=>setView(0,L);
$('follow').onclick=e=>{follow=!follow;e.currentTarget.setAttribute('aria-pressed',follow);update()};
const pos=(c,e)=>{const r=c.getBoundingClientRect();return Math.min(1,Math.max(0,(e.clientX-r.left)/r.width))};
{const c=$('overview');let drag=false;const go=e=>{const t=pos(c,e)*L,d=view[1]-view[0];setView(t-d/2,t+d/2)};
 c.onpointerdown=e=>{drag=true;c.setPointerCapture(e.pointerId);go(e)};c.onpointermove=e=>{if(drag)go(e);else{const t=pos(c,e)*L,k=K[last(K,t,q=>q.start)];tip(e,clock(t)+(k?'\n'+k.title:''))}};c.onpointerup=e=>{drag=false;seek(pos(c,e)*L)};c.onpointercancel=()=>drag=false;c.onpointerleave=()=>tip()}
const lanes=$('lanes');
function under(e){const t=view[0]+pos(lanes,e)*(view[1]-view[0]),y=e.clientY-lanes.getBoundingClientRect().top,m=(view[1]-view[0])/lanes.clientWidth*4;
  if(y<TOP)return{t};if(y<lanesTop())return{t,c:C.find(c=>c.start<=t&&c.end>t)};const i=Math.floor((y-lanesTop())/(LANE+GAP));
  if(i<speakers.length)return{t,s:S.find(s=>s.start-m/4<=t&&s.end+m/4>=t&&speakers.indexOf(who(s))===i)};
  if(HEARD&&y<lanesTop()+speakers.length*(LANE+GAP)+HEARD)return{t,x:X.find(x=>x.start-m<=t&&x.end+m>=t)||U.find(x=>x.start<=t&&x.end>=t)};return{t}}
lanes.onclick=e=>{const u=under(e);seek(u.s?u.s.start:u.x?u.x.start:u.c&&!u.s?u.t:u.t)};
lanes.onpointermove=e=>{const{s,x,c}=under(e);tip(e,s?`${nameOf(who(s))}, ${clock(s.start)}${s.mix?`\n${feel(s)==='Uncertain'?'Uncertain, best guess '+(s.mix.best||'none'):feel(s)} (${pct(s.mix.confidence)})`:''}\n${said(s)}`:x?`${x.tag?pretty(x.tag):'Music'}, ${clock(x.start)} to ${clock(x.end)}${x.speaker?'\nProbably '+nameOf(x.speaker):''}`:c?`${c.title||'Scene '+c.id}, ${clock(c.start)}\n${c.description||c.objects.join(', ')}`:'')};
lanes.onpointerleave=()=>tip();
lanes.addEventListener('wheel',e=>{if(!e.ctrlKey&&!e.metaKey&&Math.abs(e.deltaX)<Math.abs(e.deltaY))return;e.preventDefault();const d=view[1]-view[0];
  if(e.ctrlKey||e.metaKey)zoom(Math.exp(e.deltaY*.003),view[0]+pos(lanes,e)*d);else setView(view[0]+e.deltaX/lanes.clientWidth*d,view[1]+e.deltaX/lanes.clientWidth*d)},{passive:false});
function tip(e,text){const t=$('tip');t.hidden=!text;if(!text)return;t.textContent=text;t.style.whiteSpace='pre-line';t.style.left=Math.max(6,Math.min(innerWidth-t.offsetWidth-8,e.clientX+14))+'px';t.style.top=(e.clientY+18+t.offsetHeight>innerHeight?e.clientY-t.offsetHeight-12:e.clientY+18)+'px'}

/* ---------- What to play ---------- */
const mode=$('mode');let ranges=null;
function fillModes(){const v=mode.value;mode.replaceChildren(new Option('Play everything',''));if(S.length){mode.add(new Option('Skip the silence','speech'));mode.add(new Option('Only the lines in the list','list'))}
  if((D.moments||[]).length)mode.add(new Option('Key moments','moments'));speakers.forEach(p=>mode.add(new Option('Only '+nameOf(p),'who:'+p)));
  F.filter(p=>!p.speaker&&p.seconds>4).slice(0,8).forEach(p=>mode.add(new Option(`When ${personName(p)} is on screen`,'seen:'+p.id)));if(thing)mode.add(new Option(`When ${thing.toLowerCase()} is on screen`,'thing'));
  mode.value=[...mode.options].some(o=>o.value===v)?v:'';mode.hidden=mode.options.length<2}
function plan(){const v=mode.value;let q=null;if(v==='speech')q=S.map(s=>[s.start-.3,s.end+.35]);else if(v==='list')q=shown.map(s=>[s.start-.25,s.end+.3]);else if(v==='moments')q=D.moments.map(m=>[m.start,m.end]);
  else if(v.startsWith('who:'))q=S.filter(s=>who(s)===v.slice(4)).map(s=>[s.start-.25,s.end+.3]);else if(v.startsWith('seen:'))q=T.filter(k=>k.person===+v.slice(5)).map(k=>[k.start,k.end]);else if(v==='thing')q=(D.object_table.find(o=>o.name===thing)||{ranges:[]}).ranges;
  if(!q){ranges=null;return}q=q.map(r=>[...r]).sort((a,b)=>a[0]-b[0]);ranges=[];for(const r of q){const p=ranges[ranges.length-1];if(p&&r[0]<=p[1]+.25)p[1]=Math.max(p[1],r[1]);else ranges.push(r)}}
mode.onchange=()=>{plan();if(ranges){const t=sum(ranges.map(r=>r[1]-r[0]));toast(`${clock(t)} of ${clock(L)} will play`)}};
function keepToPlan(){if(!ranges||video.paused)return false;const r=ranges.find(r=>r[1]>now);if(!r){video.pause();return true}if(now<r[0]-.05){video.currentTime=now=Math.max(0,r[0]);return true}return false}

/* ---------- Tabs ---------- */
const TABS=[['lines','Transcript',S.length||X.length],['scenes','Scenes',C.length],['cast','People',F.length||S.length],['things','Objects',(D.object_table||[]).length||R.length],['models','Models',hasEmotion],['ask','Ask',JOB]].filter(t=>t[2]);
function open(id){tab=id;for(const[i]of TABS)$(i).hidden=i!==id||!$('found').hidden;for(const b of $('tabs').children){b.setAttribute('aria-selected',b.dataset.tab===id);b.tabIndex=b.dataset.tab===id?0:-1}if(id==='lines')reveal(true);drawStrips()}
for(const[id,name]of TABS){const b=el('button','',name);b.setAttribute('role','tab');b.dataset.tab=id;b.setAttribute('aria-controls',id);b.onclick=()=>{$('search').value='';find();open(id)};$('tabs').append(b)}
$('tabs').onkeydown=e=>{const d=e.key==='ArrowRight'?1:e.key==='ArrowLeft'?-1:0;if(!d)return;e.stopPropagation();const i=TABS.findIndex(t=>t[0]===tab),n=TABS[(i+d+TABS.length)%TABS.length][0];open(n);$('tabs').querySelector(`[data-tab=${n}]`).focus()};

/* ---------- Transcript and corrections ---------- */
let correcting=false;
const para=s=>{const p=el('p');for(const w of parts(s))p.append(w[2]?el('span','tagged',w[0]):w[0],' ');return p};
const alone=X.filter(x=>x.sentence==null).map(x=>{const b=el('button','row alone'),p=el('span','');p.append(el('span','tagged',`[${x.tag}]`),x.speaker?` probably ${nameOf(x.speaker)}`:'');b.append(el('time','soft small',clock(x.start)),p);b.onclick=()=>seek(x.start);return[x,b]});
const rows=S.map(()=>{const b=el('div','row');b.tabIndex=0;b.setAttribute('role','button');return b});
function drawRow(i){const s=S[i],b=rows[i],e=edit(s),z=$('subs').value.replace('+','');b.replaceChildren(el('time','soft small',clock(s.start)),el('span','who',nameOf(who(s))),para(s));b.classList.toggle('checked',!!e.checked);
  if(Z[z]){const o=el('p','other',Z[z][i]);o.dir='auto';b.append(o)}
  if(correcting){const f=el('div','fix'),t=el('input'),v=el('select'),m=el('select'),ok=el('button','',e.checked?'Right ✓':'Right');t.value=said(s);t.setAttribute('aria-label','Text');v.setAttribute('aria-label','Speaker');m.setAttribute('aria-label','Emotion');
    speakers.forEach(p=>v.add(new Option(nameOf(p),p)));v.value=who(s);[...KEYS,'Uncertain'].forEach((k,n)=>m.add(new Option(n<7?`${n+1} ${k}`:k,k)));m.value=feel(s)||'Neutral';
    t.onchange=()=>{change(s,{text:t.value.trim()||s.text});redraw(i)};v.onchange=()=>{change(s,{speaker:v.value});redraw(i)};m.onchange=()=>{change(s,{emotion:m.value});redraw(i)};
    ok.onclick=()=>{if(e.checked){delete edits.lines[s.id];save()}else change(s,{emotion:feel(s)||undefined});redraw(i)};f.onclick=q=>q.stopPropagation();f.append(t,v,m,ok);b.append(f)}
  else if(s.emotion||e.emotion){const g=el('span','tag small soft'),n=feel(s);g.append(key(n),e.emotion?`${n}, corrected`:n==='Uncertain'&&s.mix.best?`Uncertain, maybe ${s.mix.best.toLowerCase()}`:`${n} ${pct(s.mix.confidence)}`);b.append(g)}
  b.onclick=()=>seek(s.start);b.onkeydown=q=>{if(q.target===b&&q.key==='Enter'&&!correcting){seek(s.start)}}}
function redraw(i){drawRow(i);hudAt='';filter();progress();update()}
function progress(){if(!correcting)return;const n=S.filter(s=>edit(s).checked);$('done').style.width=pct(S.length?n.length/S.length:0);$('doneText').textContent=`${n.length} of ${S.length} lines checked`;agreement(n)}
function agreement(n){const box=$('agreement');box.replaceChildren();const marked=n.filter(s=>edit(s).emotion&&edit(s).emotion!=='Uncertain'&&s.emotion);if(marked.length<5){box.append(el('p','small soft',hasEmotion?`Check ${5-marked.length} more line${marked.length===4?'':'s'} to see how often each model agrees with you.`:''));return}
  const table=el('table'),head=el('tr');['Model','Agrees with you','Macro F1'].forEach(h=>head.append(el('th','soft',h)));table.append(head);const add=(name,guess)=>{const q=marked.map(s=>[edit(s).emotion,guess(s)]).filter(p=>p[1]);if(!q.length)return;const hit=q.filter(p=>p[0]===p[1]).length,used=KEYS.filter(k=>q.some(p=>p[0]===k)),f=used.map(k=>{const tp=q.filter(p=>p[0]===k&&p[1]===k).length,all=q.filter(p=>p[0]===k).length+q.filter(p=>p[1]===k).length;return all?2*tp/all:0});
    const r=el('tr');r.append(el('td','',name),el('td','',`${hit} of ${q.length}`),el('td','',(sum(f)/f.length).toFixed(2)));table.append(r)};
  const best=v=>v&&KEYS.reduce((a,b)=>v[b]>v[a]?b:a);add('All together, as set now',s=>s.mix.best);for(const[kind,label]of[['text','Words'],['audio','Voice'],['face','Face']])(M[kind]||[]).forEach((m,i)=>add(`${label}: ${D.nice[m]||m}`,s=>best(scoresOf(kind,s,i))));
  box.append(table,el('p','small soft','Only lines you checked count. Marking a line right after seeing the answer pulls you towards the tool, so choose before you look when you need a fair test.'))}
$('correct').onclick=e=>{correcting=!correcting;e.currentTarget.setAttribute('aria-pressed',correcting);$('fixing').hidden=!correcting;S.forEach((_,i)=>drawRow(i));progress();reveal(true)};
const give=(name,text,type)=>{const a=el('a');a.href=URL.createObjectURL(new Blob([text],{type}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),4000)};
const cell=v=>{v=String(v??'');return/[",\n]/.test(v)?`"${v.replace(/"/g,'""')}"`:v},when=(s,m)=>{const q=Math.round(s*1000);return[q/36e5,q/6e4%60,q/1e3%60].map(x=>String(Math.floor(x)).padStart(2,'0')).join(':')+m+String(q%1000).padStart(3,'0')};
document.querySelectorAll('[data-save]').forEach(b=>b.onclick=()=>{const k=b.dataset.save;
  if(k==='json')give(`${D.title} corrections.json`,JSON.stringify(edits,null,1),'application/json');
  if(k==='srt')give(`${D.title}.srt`,S.map((s,i)=>`${i+1}\n${when(s.start,',')} --> ${when(s.end,',')}\n${said(s)}\n`).join('\n'),'text/plain');
  if(k==='csv')give(`${D.title} corrected.csv`,'\ufeff'+[['sentence_id','start','end','speaker','name','text','emotion','emotion_of_the_tool','checked'],...S.map(s=>[s.id,s.start,s.end,who(s),nameOf(who(s)),said(s),feel(s),s.mix?s.mix.final:'',edit(s).checked?'yes':''])].map(r=>r.map(cell).join(',')).join('\n'),'text/csv')});
$('load').onchange=async e=>{try{const v=JSON.parse(await e.target.files[0].text());if(!v.lines)throw 0;edits={...blank(),...v};save();S.forEach((_,i)=>drawRow(i));refreshNames();toast('Corrections loaded')}catch{toast('This file does not hold corrections')}e.target.value=''};

$('rows').append(...[...rows.map((r,i)=>[S[i].start,r]),...alone.map(([x,b])=>[x.start,b])].sort((a,b)=>a[0]-b[0]).map(r=>r[1]));
const counts={};X.forEach(x=>counts[x.tag]=(counts[x.tag]||0)+1);const kinds=Object.keys(counts).sort((a,b)=>counts[b]-counts[a]||a.localeCompare(b));$('bySound').hidden=!kinds.length;$('heardBox').hidden=!kinds.length;
function fillFilters(){const p=$('bySpeaker').value,e=$('byEmotion').value;$('bySpeaker').replaceChildren(new Option('All speakers',''),...speakers.map(v=>new Option(nameOf(v),v)));$('bySpeaker').value=p;
  const have=ORDER.filter(k=>S.some(s=>feel(s)===k));$('byEmotion').replaceChildren(new Option('All emotions',''),...have.map(k=>new Option(k,k)));$('byEmotion').value=have.includes(e)?e:'';$('byEmotion').hidden=!hasEmotion;$('bySpeaker').hidden=!S.length;$('correct').hidden=!S.length}
for(const k of kinds){$('bySound').add(new Option(`With ${pretty(k).toLowerCase()} (${counts[k]})`,k));const b=el('button','',`${pretty(k)} ${counts[k]}`);b.setAttribute('aria-pressed','false');b.dataset.sound=k;b.onclick=()=>{$('bySound').value=$('bySound').value===k?'':k;open('lines');filter();$('side').scrollIntoView({block:'nearest'})};$('heard').append(b)}
function filter(){const p=$('bySpeaker').value,e=$('byEmotion').value,z=$('bySound').value;
  shown=S.filter((s,i)=>{const ok=(!p||who(s)===p)&&(!e||feel(s)===e)&&(!z||(s.sounds||[]).some(x=>x.tag===z));rows[i].hidden=!ok;return ok});
  for(const[x,b]of alone)b.hidden=!!(p&&x.speaker!==p||e||z&&x.tag!==z);document.querySelectorAll('[data-sound]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.sound===z));
  $('count').textContent=shown.length===S.length?`${S.length} sentences`:`${shown.length} of ${S.length} sentences`;plan();drawLanes();drawMood()}
$('bySpeaker').onchange=$('byEmotion').onchange=$('bySound').onchange=filter;
function reveal(force){const r=rows[current];if(!r||r.hidden||!follow||tab!=='lines'||$('rows').contains(document.activeElement)&&/INPUT|SELECT/.test(document.activeElement.tagName))return;const b=$('rows'),a=r.getBoundingClientRect(),q=b.getBoundingClientRect();if(force||a.top<q.top||a.bottom>q.bottom-60)b.scrollTop+=a.top-q.top-b.clientHeight/3}

/* ---------- Search everything ---------- */
const jump=(t,text,cls)=>{const b=el('button',cls||'jump',text??clock(t));b.onclick=()=>seek(t);return b};
function marked(text,q){const p=el('p'),low=text.toLowerCase();let i=0;for(let n=low.indexOf(q);n>=0&&q;n=low.indexOf(q,i)){p.append(text.slice(i,n),el('mark','',text.slice(n,n+q.length)));i=n+q.length}p.append(text.slice(i));return p}
function find(){const q=$('search').value.trim().toLowerCase(),box=$('found');box.hidden=!q;for(const[i]of TABS)$(i).hidden=!!q||i!==tab;if(!q)return;box.replaceChildren();
  const hit=t=>t&&t.toLowerCase().includes(q),group=(name,list)=>{if(!list.length)return;box.append(el('h3','',`${name} (${list.length})`));list.slice(0,40).forEach(([t,label,text])=>{const b=el('button','row');b.append(el('time','soft small',clock(t)),el('span','who',label),marked(text,q));b.onclick=()=>seek(t);box.append(b)})};
  group('Said',S.flatMap((s,i)=>{const z=Object.keys(Z).find(k=>hit(Z[k][i]));return hit(said(s))?[[s.start,nameOf(who(s)),said(s)]]:z?[[s.start,`${nameOf(who(s))}, ${z}`,Z[z][i]]]:[]}));
  group('Scenes',C.flatMap(c=>{const t=[c.title,c.description,c.place,c.action,c.mood].filter(Boolean).join('. ');return hit(t)?[[c.start,c.title||`Scene ${c.id}`,[c.description,c.place,c.action].filter(Boolean).join('. ')]]:[]}));
  group('Objects',(D.object_table||[]).filter(o=>hit(o.name)).flatMap(o=>o.ranges.map(([a,b])=>[a,o.name,`On screen until ${clock(b)}`])));
  group('Text on screen',R.filter(r=>hit(r.text)).map(r=>[r.start,'On screen',r.text]));group('Sounds',X.filter(x=>hit(x.tag)).map(x=>[x.start,'Sound',pretty(x.tag)]));
  if(!box.children.length)box.append(el('p','soft','Nothing found. Try a shorter word, or an object such as chair or car.'))}
$('search').oninput=find;

/* ---------- Scenes ---------- */
const cards=[];
if(C.length){const box=$('scenes');if(D.summary){const s=el('div','summary');s.append(el('h3','','Summary'),el('p','',D.summary));
    if((D.moments||[]).length){const m=el('div','moments');m.append(el('h3','','Key moments'));D.moments.forEach(k=>{const b=el('button');b.append(el('time','soft small',clock(k.start)),el('span','',k.why||C[k.scene-1].title));b.onclick=()=>seek(k.start);m.append(b)});s.append(m)}
    s.append(el('p','soft small','Written by a language model. It can be wrong.'));box.append(s)}
  let k=0;C.forEach((c,i)=>{while(k<K.length&&K[k].start<=c.start+.01)box.append(el('div','chapter',K[k++].title));
    const b=el('button','scene');if(c.pictures.length){const p=el('img');p.src='scenes/'+c.pictures[Math.min(1,c.pictures.length-1)];p.alt='';p.loading='lazy';b.append(p)}else b.append(el('span'));
    const d=el('div');d.append(el('time','soft small',`${clock(c.start)} to ${clock(c.end)}`),el('br'),el('strong','',c.title||`Scene ${c.id}`));b.append(d,el('p','',c.description||c.objects.slice(0,8).join(', ')));
    const more=[c.place,c.mood].filter(Boolean).join(', ');b.append(el('p','soft small',c.description?[more,c.objects.slice(0,5).join(', ')].filter(Boolean).join('. Seen: '):`${c.shots} shot${c.shots>1?'s':''}`));b.onclick=()=>seek(c.start);cards.push(b);box.append(b)})}

/* ---------- People ---------- */
function strip(list,tint,label){const c=el('canvas','strip');c.setAttribute('role','img');c.setAttribute('aria-label',label);c.draw=()=>{const[g,w,h]=fit(c);g.fillStyle='#20263a';g.fillRect(0,0,w,h);g.fillStyle=tint;for(const[a,b]of list)g.fillRect(a/L*w,0,Math.max(1.5,(b-a)/L*w),h)};c.onclick=e=>{const t=pos(c,e)*L,r=list.find(r=>r[1]>=t)||list[list.length-1];seek(r&&t<r[0]?r[0]:t)};return c}
const drawStrips=()=>document.querySelectorAll('canvas.strip').forEach(c=>c.offsetParent&&c.draw());
function drawCast(){const box=$('cast');box.replaceChildren();const voices=speakers.filter(v=>!personOf(v));
  if(F.length)box.append(el('p','soft small','The same face is recognised after each camera cut. A voice is linked to a face when the lips move with it. Click a name to change it.'));
  const add=(p,v)=>{const c=el('div','card'),i=el('input'),q=v?profile(v):{};if(p&&p.cover){const m=el('img');m.src='faces/'+p.cover;m.alt='';m.loading='lazy';c.append(m)}else c.append(el('div','none'));
    i.value=p?personName(p):nameOf(v);i.setAttribute('aria-label','Name');i.onchange=()=>{const n=i.value.trim();if(v)n?edits.names[v]=n:delete edits.names[v];else n?edits.people[p.id]=n:delete edits.people[p.id];save();refreshNames()};c.append(i);
    if(p&&p.role)c.append(el('p','small soft',p.role));if(v&&about(v))c.append(el('p','small',`${about(v)[0].toUpperCase()+about(v).slice(1)}, estimated from the voice`));
    c.append(el('p','small soft',[p&&`On screen ${clock(p.seconds)}`,v&&`speaks ${clock(q.seconds)}`,p&&p.name&&p.name_from&&!edits.names[v]&&`name from ${p.name_from}`,!p&&'not seen on screen'].filter(Boolean).join(', ')));
    const list=v?S.filter(s=>who(s)===v).map(s=>[s.start,s.end]):T.filter(k=>k.person===p.id).map(k=>[k.start,k.end]);const line=el('div');line.append(strip(list,'#cfe0ff',`When ${p?personName(p):nameOf(v)} ${v?'speaks':'is on screen'}`));
    const b=el('button','chip','Play only '+(v?'their lines':'when on screen'));b.style.marginTop='8px';b.onclick=()=>{fillModes();mode.value=v?'who:'+v:'seen:'+p.id;if(!mode.value){mode.add(new Option(personName(p),'seen:'+p.id));mode.value='seen:'+p.id}plan();now=0;video.currentTime=ranges&&ranges[0]?Math.max(0,ranges[0][0]):0;video.play().catch(()=>{})};line.append(b);c.append(line);box.append(c)};
  F.filter(p=>p.speaker||p.seconds>=Math.min(3,L*.02)).forEach(p=>add(p,p.speaker));voices.forEach(v=>add(null,v));drawStrips()}
function refreshNames(){fillFilters();fillModes();drawCast();S.forEach((_,i)=>drawRow(i));hudAt='';stats();filter();progress();update()}

/* ---------- Objects and text on screen ---------- */
if((D.object_table||[]).length||R.length){const box=$('things');if(D.object_table.length)box.append(el('p','soft small','Choose one to follow it on the video and on the timeline.'));
  for(const o of D.object_table){const b=el('button','thing');b.append(el('span','',o.most>1?`${o.name} (up to ${o.most})`:o.name),strip(o.ranges,'#ffd479',`When ${o.name} is visible`),el('span','soft small',clock(o.seconds)));b.setAttribute('aria-pressed','false');
    b.onclick=e=>{const bar=e.target.tagName==='CANVAS';thing=thing===o.name&&!bar?'':o.name;box.querySelectorAll('.thing').forEach(x=>x.setAttribute('aria-pressed',x===b&&!!thing));fillModes();if(thing&&!bar&&!o.ranges.some(r=>r[0]<=now&&r[1]>=now))seek(o.clearest);else update()};box.append(b)}
  if(R.length){const h=el('h3','','Text on screen');h.style.marginTop='20px';box.append(h);R.forEach(r=>{const b=el('button','row');b.append(el('time','soft small',clock(r.start)),el('p','',r.text));b.onclick=()=>seek(r.start);box.append(b)})}}

/* ---------- Models ---------- */
if(hasEmotion){const box=$('models'),m=el('div','mix');box.append(m);const out=el('p','small');m.append(el('p','soft small','Change the models or their weights: every label on this page follows at once. Nothing runs again.'));
  const again=()=>{S.forEach(mix);S.forEach((_,i)=>drawRow(i));hudAt='';fillFilters();stats();filter();progress();update();const n=S.filter(s=>s.mix&&s.mix.final!==s.emotion.final).length,u=S.filter(s=>feel(s)==='Uncertain').length;out.textContent=`${n} of ${S.length} labels differ from the first result. ${u} uncertain.`};
  const inputs=[];const slide=(label,get,set,max=1)=>{const l=el('label'),d=el('div','duo'),i=el('input'),v=el('span','small');i.type='range';i.min=0;i.max=max;i.step=.05;const show=()=>{i.value=get();v.textContent=(+get()).toFixed(2)};i.oninput=()=>{set(+i.value);show();again()};show();inputs.push(show);l.append(label);d.append(i,v);l.append(d);return l};
  for(const[kind,label]of[['text','Words'],['audio','Voice'],['face','Face of the speaker']]){const names=M[kind]||[];if(!names.length||kind==='face'&&!S.some(s=>scoresOf('face',s)))continue;const l=el('label'),q=el('select');names.forEach((n,i)=>q.add(new Option(D.nice[n]||n,i)));q.onchange=()=>{W[kind]=+q.value;again()};inputs.push(()=>q.value=W[kind]);l.append(`Emotion from: ${label.toLowerCase()}`,q);
    m.append(l,slide(`Weight of the ${kind==='text'?'words':kind==='audio'?'voice':'face'}`,()=>W.w[kind],v=>W.w[kind]=v))}
  m.append(slide('Uncertain when the best emotion is below',()=>W.below,v=>W.below=v),slide('Uncertain when the first two are closer than',()=>W.margin,v=>W.margin=v,.5));
  const r=el('button','','Back to the first result');r.onclick=()=>{Object.assign(W,JSON.parse(START));inputs.forEach(f=>f());again()};m.append(out,r,el('p','soft small','To compare more models, add them to the lists when you analyse the video. Correct at least 5 lines in the transcript to see which one agrees with you most.'))}

/* ---------- Ask ---------- */
if(JOB){const note=$('askNote');let ready=false;fetch(`/api/jobs/${JOB}/assistant`).then(r=>r.json()).then(r=>{ready=r.ready;note.textContent=r.ready?'Answers come from what was found in the video, and from the picture you are looking at. The first one takes a minute, to load the model. They can be wrong.':r.reason;$('askForm').hidden=!r.ready}).catch(()=>{note.textContent='Questions work while the tool is running.';$('askForm').hidden=true});
  fetch(`/api/jobs/${JOB}/corrections`).then(r=>r.ok?r.json():null).then(v=>{if(v&&v.lines&&!Object.keys(edits.lines).length&&!Object.keys(edits.names).length){edits={...blank(),...v};refreshNames()}}).catch(()=>{});
  const add=(text,me)=>{const d=el('div','say'+(me?' me':''));if(me)d.textContent=text;else{let i=0;for(const m of text.matchAll(/\[?\b(?:(\d+):)?(\d{1,2}):(\d{2})\b\]?/g)){d.append(text.slice(i,m.index),jump((+m[1]||0)*3600+ +m[2]*60+ +m[3],m[0].replace(/[[\]]/g,'')));i=m.index+m[0].length}d.append(text.slice(i))}$('talk').append(d);d.scrollIntoView({block:'nearest'});return d};
  $('question').onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();$('askForm').requestSubmit()}};
  $('askForm').onsubmit=async e=>{e.preventDefault();const q=$('question').value.trim();if(!q||!ready||$('askGo').disabled)return;$('question').value='';add(q,true);const w=add('Thinking…');$('askGo').disabled=true;
    try{const r=await fetch(`/api/jobs/${JOB}/ask`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q,now:$('askHere').checked?now:null})}),v=await r.json();w.remove();add(r.ok?v.answer:v.detail||'It did not work. Try again.')}catch{w.remove();add('The tool does not answer. Check that it is still running.')}$('askGo').disabled=false}}

/* ---------- Playback ---------- */
function seek(t){now=Math.min(L,Math.max(0,t+.001));video.currentTime=now;update(true)}
function update(jumped){const i=at(now),c=last(C,now,x=>x.start);if(c!==scene){if(cards[scene])cards[scene].removeAttribute('aria-current');scene=c;if(cards[c])cards[c].setAttribute('aria-current','true')}
  drawBoxes();drawInfo(i);$('clock').textContent=`${clock(now)} / ${clock(L)}`;
  if(i!==current){if(rows[current])rows[current].removeAttribute('aria-current');current=i;if(rows[i]){rows[i].setAttribute('aria-current','true');reveal()}}
  if((follow||jumped)&&(now<view[0]||now>view[1])){const d=view[1]-view[0];setView(now-d*.1,now+d*.9)}else{drawOverview();drawLanes()}}
const tick=()=>{if(video.paused)return;now=video.currentTime;keepToPlan();update();requestAnimationFrame(tick)};
const toggle=()=>video.paused?video.play().catch(()=>{}):video.pause();
video.onplay=()=>{if(ranges&&ranges.length&&now>=ranges[ranges.length-1][1]-.1)video.currentTime=now=Math.max(0,ranges[0][0]);$('play').textContent='Pause';tick()};video.onpause=()=>{$('play').textContent='Play';now=video.currentTime;update()};
video.onseeked=()=>{if(video.paused){now=video.currentTime;update()}};video.onloadeddata=()=>update();
$('play').onclick=video.onclick=toggle;$('speed').onchange=e=>video.playbackRate=+e.target.value;
$('full').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('stage').requestFullscreen?$('stage').requestFullscreen():video.webkitEnterFullscreen&&video.webkitEnterFullscreen();
document.querySelectorAll('[data-layer]').forEach(b=>{b.onclick=()=>{const k=b.dataset.layer;layers[k]=!layers[k];b.setAttribute('aria-pressed',layers[k]);update()};
  b.hidden={faces:!T.length,objects:!O.frames.length,info:!hasEmotion&&!S.length,place:!C.length}[b.dataset.layer]});
{const s=$('subs');s.add(new Option('No subtitles',''));if(S.length||X.length)s.add(new Option('Subtitles','original'));for(const z of Object.keys(Z)){s.add(new Option(z,z));s.add(new Option(`${z} and original`,'+'+z))}s.value=S.length||X.length?'original':'';s.hidden=s.options.length<2;s.onchange=()=>{hudAt='';S.forEach((_,i)=>drawRow(i));update()}}
addEventListener('keydown',e=>{if(/INPUT|SELECT|TEXTAREA/.test(e.target.tagName)||e.ctrlKey||e.metaKey||e.altKey)return;const s=S[current];
  if(e.key===' '&&e.target.tagName!=='BUTTON'){e.preventDefault();toggle()}else if(e.key==='ArrowRight')seek(now+5);else if(e.key==='ArrowLeft')seek(now-5);else if(e.key==='ArrowDown'&&S.length){e.preventDefault();seek(S[Math.min(S.length-1,last(S,now,x=>x.start)+1)].start)}else if(e.key==='ArrowUp'&&S.length){e.preventDefault();seek(S[Math.max(0,last(S,now-.01,x=>x.start)-1)].start)}
  else if(correcting&&s&&/^[1-7]$/.test(e.key)){change(s,{emotion:KEYS[e.key-1]});redraw(current)}else if(correcting&&s&&e.key==='Enter'){e.preventDefault();change(s,{emotion:feel(s)||undefined});redraw(current);if(current<S.length-1)seek(S[current+1].start)}});

/* ---------- Statistics ---------- */
if(hasEmotion)$('legend').append(...ORDER.filter(e=>e!=='Uncertain'||1).map(e=>{const s=el('span');s.append(key(e),e);return s}));
const guessed=D.speakers.some(p=>p.age!=null||p.gender);$('guess').hidden=!guessed;document.querySelectorAll('[data-guess]').forEach(h=>h.hidden=!guessed);
function stats(){$('people').replaceChildren();$('table').replaceChildren();for(const p of D.speakers){const own=S.filter(s=>who(s)===p.speaker),time=sum(own.map(s=>s.end-s.start))||1e-6,share={};own.forEach(s=>share[feel(s)]=(share[feel(s)]||0)+(s.end-s.start)/time);
  const d=el('div','person'),h=el('div'),b=el('div','stack'),list=ORDER.filter(e=>share[e]>0),best=[...list].sort((a,b)=>share[b]-share[a]).slice(0,3);
  h.append(el('strong','',nameOf(p.speaker)),el('span','soft small',best.map(e=>`${e} ${pct(share[e])}`).join(', ')));
  for(const e of list){const i=el('i',e==='Uncertain'?'Uncertain':'');i.style.width=share[e]*100+'%';if(e!=='Uncertain')i.style.background=color(e);i.onpointermove=v=>tip(v,`${nameOf(p.speaker)}\n${e}: ${pct(share[e])}`);i.onpointerleave=()=>tip();b.append(i)}
  d.append(h,b);$('people').append(d);const r=el('tr'),w=sum(own.map(s=>s.words.length)),all=sum(S.map(s=>s.end-s.start))||1;
  [nameOf(p.speaker),...(guessed?[p.age==null?'too little speech':`about ${p.age} (${p.age_range[0]} to ${p.age_range[1]})`,p.gender||'too little speech']:[]),clock(time),pct(time/all),new Set(own.map(s=>s.turn)).size,own.length,Math.round(w/time*60)||'',hasEmotion?pct(share.Uncertain||0):''].forEach((v,i)=>r.append(el(i?'td':'th','',v)));$('table').append(r)}}
let bins=[];
function drawMood(){if(!hasEmotion)return;const[g,w,h]=fit($('mood')),n=Math.max(1,Math.min(Math.floor(w/9),Math.ceil(L/2),60)),size=L/n,base=h-20,area=base-4;bins=Array.from({length:n},()=>({}));
  for(const s of shown)for(let i=Math.floor(s.start/size);i<n&&i*size<s.end;i++){const d=Math.min(s.end,(i+1)*size)-Math.max(s.start,i*size);if(d>0)bins[i][feel(s)]=(bins[i][feel(s)]||0)+d}
  const most=Math.max(size,...bins.map(b=>sum(Object.values(b))));
  bins.forEach((b,i)=>{let y=base;for(const e of ORDER){if(!b[e])continue;const d=b[e]/most*area;y-=d;paint(g,e);g.fillRect(i*w/n,y,w/n-2,Math.max(1,d-(d>4?2:0)))}});
  g.fillStyle='#3b445f';g.fillRect(0,base,w,1);g.fillStyle='#aab3ca';g.font='12px system-ui,sans-serif';g.textAlign='left';g.fillText(clock(0),0,h-4);g.textAlign='center';g.fillText(clock(L/2),w/2,h-4);g.textAlign='right';g.fillText(clock(L),w,h-4);g.textAlign='left';
  $('moodNote').textContent=`Speaking time in each ${size<60?Math.round(size)+' seconds':(size/60).toFixed(1)+' minutes'}. Gaps are silence.`;
  const t={};shown.forEach(s=>t[feel(s)]=(t[feel(s)]||0)+s.end-s.start);$('mood').setAttribute('aria-label','Speaking time by emotion: '+Object.entries(t).map(([e,v])=>`${e} ${clock(v)}`).join(', '))}
$('mood').onpointermove=e=>{const i=Math.min(bins.length-1,Math.floor(pos($('mood'),e)*bins.length)),b=bins[i],k=ORDER.filter(x=>b[x]);tip(e,`${clock(i*L/bins.length)}\n`+(k.length?k.map(x=>`${x}: ${b[x].toFixed(1)} s`).join('\n'):'No speech'))};
$('mood').onpointerleave=()=>tip();$('mood').onclick=e=>seek(pos($('mood'),e)*L);
if(!hasEmotion)[...$('stats').children].slice(0,2).forEach(x=>x.hidden=true);if(!S.length)$('stats').children[2].hidden=true;
if(!T.length)$('facesBox').hidden=true;else{const big=[...T].sort((a,b)=>b.end-b.start-(a.end-a.start)).slice(0,36);
  $('facesNote').textContent=(T.length>36?`The 36 longest of ${T.length} tracks. `:'')+'A track is one face in one shot. The People tab joins the tracks of one person.';
  for(const k of big){const b=el('button');if(k.cover){const i=el('img');i.src='faces/'+k.cover;i.alt='';i.loading='lazy';b.append(i)}b.append(el('span','',`Face ${k.id}, ${clock(k.start)}`));b.onclick=()=>{seek(k.start);$('stage').scrollIntoView({block:'nearest'})};$('gallery').append(b)}}
if(!TABS.length)$('side').hidden=true;
if(location.hash==='#stage'){document.documentElement.classList.add('bare');layers.objects=true;video.muted=true;const again=()=>{video.currentTime=now=D.poster||0;video.play().catch(()=>{})};video.addEventListener('ended',again);video.removeAttribute('preload');const calm=matchMedia('(prefers-reduced-motion:reduce)').matches;
  video.addEventListener('loadedmetadata',()=>{video.currentTime=now=D.poster||0;if(!calm)video.play().catch(()=>{})},{once:true})}
addEventListener('resize',()=>{update();drawMood();drawStrips()});refreshNames();if(TABS.length)open(TABS[0][0]);
new ResizeObserver(drawBoxes).observe($('stage'));
