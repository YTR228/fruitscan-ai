"use strict";
(() => {
  const kinds = {
    apple: ["Яблоки", 52, 0.26, 0.17, 13.81],
    banana: ["Бананы", 89, 1.09, 0.33, 22.84],
    pear: ["Груши", 57, 0.36, 0.14, 15.23],
    orange: ["Апельсины", 47, 0.94, 0.12, 11.75]
  };
  const el = (tag, content, cls) => {
    const node = document.createElement(tag);
    if (content !== undefined) node.textContent = content;
    if (cls) node.className = cls;
    return node;
  };
  const num = n => Number(n).toLocaleString('ru-RU', {maximumFractionDigits: 2});
  const table = (headers, rows) => {
    const wrap = el('div', undefined, 'table-scroll');
    const t = el('table'); const h = el('thead'); const tr = el('tr');
    headers.forEach(v => tr.append(el('th', v))); h.append(tr); t.append(h);
    const body = el('tbody');
    rows.forEach(row => {const r = el('tr'); row.forEach(v => r.append(v instanceof Node ? v : el('td', v))); body.append(r);});
    t.append(body); wrap.append(t); return wrap;
  };
  const nutrition = el('section', undefined, 'panel fs-extra');
  nutrition.id = 'nutrition-panel'; nutrition.hidden = true;
  const objectsPanel = document.querySelector('.objects-panel');
  objectsPanel.before(nutrition);
  function renderNutrition(r) {
    nutrition.hidden = !r || !Object.keys(kinds).some(k => Number(r.counts?.[k]) > 0);
    nutrition.replaceChildren();
    if (nutrition.hidden) return;
    const title = el('h2','Пищевая ценность и состав сцены');
    const total = Object.keys(kinds).reduce((a,k)=>a+Number(r.counts[k] || 0),0);
    const rows = Object.entries(kinds).filter(([k])=>Number(r.counts[k])>0).map(([k,v])=>{
      const n = Number(r.counts[k]);
      const share = el('td'); const bar = el('progress'); bar.max=total; bar.value=n;
      bar.setAttribute('aria-label',`Доля: ${v[0]}`);
      share.className='fs-share'; share.append(bar,el('span',`${num(n/total*100)}%`));
      return [v[0],n,share,v[1],num(v[2]),num(v[3]),num(v[4])];
    });
    const source = el('a','USDA FoodData Central'); source.href='https://fdc.nal.usda.gov/';
    source.target='_blank'; source.rel='noopener noreferrer';
    const note = el('p',undefined,'muted');
    note.append('Справочные КБЖУ на 100 г съедобной части сырых фруктов. Доли рассчитаны по количеству, не по массе. Вес и калорийность всей сцены не измеряются. Источник: ',source,'.');
    nutrition.append(title,table(['Фрукт','Шт.','Доля','ккал / 100 г','Б, г','Ж, г','У, г'],rows),note);
  }
  const compare = el('section',undefined,'panel fs-extra'); compare.id='comparison-panel';
  document.getElementById('history-page').querySelector('.history-stats').after(compare);
  const date = s => new Date(s.created_at).toLocaleString('ru-RU');
  const delta = d => { const td=el('td',d>0?`+${d}`:String(d),d>0?'fs-positive':d<0?'fs-negative':''); return td; };
  function renderComparison() {
    compare.replaceChildren(el('h2','Сравнение сцен'));
    const pair=scenes.filter(s=>selected.has(s.id));
    if(pair.length!==2){compare.append(el('p','Отметьте ровно две записи в таблице истории, чтобы увидеть изменение количества фруктов.','muted'));return;}
    pair.sort((a,b)=>(new Date(a.created_at)-new Date(b.created_at)) || Number(a.id)-Number(b.id));
    const [before,after]=pair;
    const previews=el('div',undefined,'fs-previews');
    for (const [label,s] of [['До',before],['После',after]]) {
      const block=el('div'); const img=el('img'); img.src=s.annotated_image; img.alt=`${label}: сцена №${s.id}`; img.loading='lazy';
      block.append(el('strong',`${label} · сцена №${s.id}`),el('p',date(s),'muted'),img);previews.append(block);
    }
    let added=0,removed=0;
    const rows=Object.entries(kinds).map(([k,v])=>{
      const a=Number(before.counts[k] || 0),b=Number(after.counts[k] || 0),d=b-a;
      added+=Math.max(d,0);removed+=Math.max(-d,0);
      return [v[0],a,b,delta(d)];
    });
    const a=Number(before.total),b=Number(after.total);
    rows.push(['Всего',a,b,delta(b-a)]);
    const summary=el('p',`Прирост по классам: ${added} шт. · Уменьшение по классам: ${removed} шт.`, 'fs-summary');
    compare.append(previews,summary,table(['Класс','До','После','Разница'],rows),el('p','Сравниваются результаты детекции, а не физическая идентичность фруктов. Для учёта снимайте одну зону с сопоставимого ракурса; ошибки распознавания могут влиять на разницу.','muted'));
  }
  const originalShow=showResult;
  showResult=function(r){originalShow(r);renderNutrition(r);};
  const originalRefresh=refreshSelection;
  refreshSelection=function(){originalRefresh();renderComparison();};
  renderNutrition(result);
  renderComparison();
})();
