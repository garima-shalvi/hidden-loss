const fs=require('fs');const h=fs.readFileSync('index.html','utf8');const src=h.split('<script id="model">')[1].split('</script>')[0];
eval(src+';Object.assign(globalThis,{person,damage,exam,mean})');
const sc=R=>R.filter(x=>x.ok).length;let good=[],base=[],hurt=[],a0=0;
for(let s=100;s<200;s++){const p=person(s,90),W=damage(p,.45,.6);const h0=exam(p,p.W,'faint',60),h1=exam(p,W,'faint',60);
 base.push(mean(h0));hurt.push(mean(h1));const t=sc(exam(p,W,'strong',+process.argv[2]));a0+=t;
 if(t===12&&sc(h1)===12)good.push([s,+(mean(h1)/mean(h0)).toFixed(2)])}
const avg=x=>x.reduce((a,b)=>a+b)/x.length;console.log('JS healthy',avg(base).toFixed(3),'k.6 d.45',avg(hurt).toFixed(3),'acc',a0/100,good.length);
