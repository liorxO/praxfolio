/* Presentation only: named form controls remain the saved source of truth. */
(() => {
  const read = (root, suffix, fallback='') => root.querySelector(`[name$="[${suffix}]"]`)?.value ?? fallback;
  const list = value => value.split(',').map(s=>s.trim().toUpperCase()).filter(Boolean);
  function describeGate(gate) {
    const kind=read(gate,'kind','single');
    if(kind==='compare')return `${read(gate,'compare_window','10')}-bar return: ${list(read(gate,'compare_a')).join(', ')||'Basket A'} > ${list(read(gate,'compare_b')).join(', ')||'Basket B'}`;
    const indicator=read(gate,'indicator','rsi'), period=read(gate,'indicator_period','14');
    const asset=kind==='breadth'?`Basket average (${list(read(gate,'symbols')).join(', ')||'choose assets'})`:read(gate,'symbol')||'Choose asset';
    const metric=kind==='macro'?'Margin debt · year-over-year change':`${asset} · ${indicator==='drawdown'?'drawdown from all-time high':indicator.toUpperCase()+period+(indicator==='sma'?' price distance':'')}`;
    const clauses=[...gate.querySelectorAll('select[name$="[condition]"]')].map(select=>{
      const row=select.closest('.repeat-row');
      if(!row.querySelector('[name$="[enabled]"]')?.checked)return null;
      const c=select.value;const slope=c.includes('slope');
      let value=slope?(c==='positive-slope'?'rising':'falling'):`${({'above':'>','below':'<','cross-above':'crosses above','cross-below':'crosses below'})[c]||c} ${read(row,'value')||'…'}${kind==='macro'||indicator==='sma'||indicator==='drawdown'?'%':''}`;
      const bars=read(row,'confirm_bars','1');if(Number(bars)>1)value+=` for ${bars} consecutive bars`;
      const prior=read(row,'prior_confirm_bars','0');if(Number(prior)>0)value+=` after ${prior} bars on the opposite side`;
      if(row.querySelector('[name$="[sustained]"]')?.checked)value+=' · sustained';
      return value;
    }).filter(Boolean);
    return `${metric}: ${clauses.join(' AND ')||'no enabled conditions — review this gate'}`;
  }
  function node(tag, cls, text){const el=document.createElement(tag);el.className=cls;if(text!==undefined)el.textContent=text;return el;}
  function mount(row){
    if(row.dataset.railReady)return;row.dataset.railReady='true';
    const details=node('details','rail-edit');const summary=node('summary','','Edit rule');const fields=node('div','state-content');
    while(row.firstChild)fields.append(row.firstChild);details.append(summary,fields);
    const overview=node('div','rail-overview');const condition=node('div','rail-condition');condition.append(node('div','rail-rank'),node('h3','rail-title'),node('div','rail-gates'));
    const branch=node('div','rail-branch','Yes →');const outcome=node('div','rail-outcome');outcome.append(node('strong','rail-assets'),node('span','rail-selection'));
    overview.append(condition,branch,outcome);row.append(overview,node('p','rail-warning'),details,node('div','rail-continue','↓ No — continue'));
    if(!read(row,'name'))details.open=true;
  }
  function render(){
    const rail=document.querySelector('[data-decision-rail]');if(!rail)return;
    const rows=[...rail.querySelectorAll('#states > .repeat-row')];rows.forEach(mount);
    const h=rail.querySelector('[data-hibernation-toggle]');
    const maxCount=Math.max(1,...rows.map(row=>Number(read(row,'count','1'))||1));
    const buffer=Number(rail.querySelector('[name=cash_buffer_percent]')?.value)||0;
    const allocation=(100-buffer)/maxCount;
    let fallbackSeen=false;
    rows.forEach((row,index)=>{
      const gates=[...row.querySelectorAll('[id$="-gates"] > .repeat-row')];const fallback=gates.length===0;
      row.querySelector('.rail-rank').textContent=String(index+1+(h?.checked?1:0)).padStart(2,'0')+(fallback?' · DEFAULT':' · IF');
      row.querySelector('.rail-title').textContent=(read(row,'name')||'New allocation rule').replace(/[_-]/g,' ');
      const descriptions=row.querySelector('.rail-gates');descriptions.replaceChildren();
      if(!gates.length)descriptions.append(node('p','','No earlier rule matches.'));
      gates.forEach((gate,i)=>{if(i)descriptions.append(node('span','rail-and','AND'));descriptions.append(node('p','',describeGate(gate)));});
      const assets=list(read(row,'candidates'));row.querySelector('.rail-assets').textContent=assets.join(' / ')||'Choose assets';
      const cash=assets.length===1&&assets[0]==='CASH';row.querySelector('.rail-outcome').classList.toggle('is-cash',cash);
      const count=read(row,'count','1');
      row.querySelector('.rail-selection').textContent=cash?'100% cash':assets.length>1?`Select ${count} ${read(row,'direction','strongest')} by ${read(row,'window','10')}-bar return · ${Number(allocation.toFixed(2))}% per selected asset`:`${Number(allocation.toFixed(2))}% allocation`;
      row.querySelector('.rail-branch').textContent=fallback?'→':'Yes →';
      const warning=row.querySelector('.rail-warning');warning.hidden=!fallbackSeen;warning.textContent=fallbackSeen?'An earlier unconditional rule matches first. This rule cannot be reached.':'';
      row.querySelector('.rail-continue').hidden=fallback||index===rows.length-1;
      fallbackSeen ||= fallback;
    });
    const end=rail.querySelector('[data-rail-fallback]');end.hidden=fallbackSeen;end.textContent='↓ No rule matches → Hold cash';
    const hold=rail.querySelector('[data-overheat-summary]');if(hold){
      rail.querySelector('.rail-overheat .rail-rank').textContent=h.checked?'01 · IF':'OPTIONAL · OFF';
      const val=name=>rail.querySelector(`[name="${name}"]`)?.value;
      hold.textContent=h.checked?`${val('hibernation_symbol')||'QQQ'} > SMA${val('hibernation_window')} +${val('hibernation_threshold_percent')}%, or still waiting for release`:'Overheating exit is off';
      rail.querySelector('[data-overheat-release]').hidden=!h.checked;
      rail.querySelector('[data-overheat-outcome]').hidden=!h.checked;
    }
  }
  function init(){render();document.addEventListener('input',render);document.addEventListener('change',render);document.addEventListener('strategy:changed',render);document.addEventListener('htmx:afterSwap',render);}
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',init);else init();
})();
