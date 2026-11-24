/* Shared UI enhancements leave the server's named controls as the form's source of truth. */
function nextIndex(containerId) {
  const el = document.getElementById(containerId);
  const current = parseInt(el.dataset.nextIndex || '0', 10);
  el.dataset.nextIndex = String(current + 1);
  return current;
}
function removeRow(button) { const row = button.closest('.repeat-row'); if (row) { row.remove(); document.dispatchEvent(new Event('strategy:changed')); } }
(() => {
  const paths = {
    sun:'M12 3v2m0 14v2M3 12h2m14 0h2M5.6 5.6 7 7m10 10 1.4 1.4M5.6 18.4 7 17M17 7l1.4-1.4M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0',
    moon:'M20.5 13A8.5 8.5 0 0 1 11 3.5 8.5 8.5 0 1 0 20.5 13',
    sliders:'M4 7h7m4 0h5M4 17h3m4 0h9M11 4v6M7 14v6',
    shield:'M12 3 4 6v6c0 5 8 9 8 9s8-4 8-9V6z',
    flask:'M9 3h6m-5 0v6l-6 10a1 1 0 0 0 1 2h14a1 1 0 0 0 1-2L14 9V3M8 14h8',
    chart:'M4 4v16h16M7 15l4-5 4 2 5-7',
    wallet:'M20 8H5a2 2 0 0 1 0-4h13v4m2 0v12H5a2 2 0 0 1-2-2V6m17 6h-5v4h5',
    check:'m5 12 4 4L19 6',
    plus:'M12 5v14M5 12h14',
    play:'m8 4 12 8-12 8z',
    pencil:'m15 4 5 5M4 20l5-1L20 8l-5-5L4 14z',
    'chevron-right':'m9 5 7 7-7 7', 'chevron-up':'m5 15 7-7 7 7', 'chevron-down':'m5 9 7 7 7-7',
    'trending-up':'m4 17 6-6 4 3 6-10m-6 0h6v6',
    off:'M4 4l16 16M21 12a9 9 0 1 1-9-9 9 9 0 0 1 9 9',
    trash:'M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7M14 10v7',
    receipt:'M5 3v18l3-2 4 2 4-2 3 2V3l-3 2-4-2-4 2zM8 9h8M8 13h6',
    layers:'m3 7 9-4 9 4-9 4zM3 12l9 4 9-4M3 17l9 4 9-4',
    clock:'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 7v5l3 2'
  };
  function icon(name) {
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg'); svg.setAttribute('viewBox','0 0 24 24');svg.setAttribute('class','icon');svg.setAttribute('aria-hidden','true');
    const path=document.createElementNS(svg.namespaceURI,'path');path.setAttribute('d',paths[name]||paths.sliders);svg.append(path);return svg;
  }
  function assetMark(symbol) {
    const mark = document.createElement('span');
    mark.className = 'asset-mark';
    mark.dataset.ticker = symbol.toUpperCase();
    mark.setAttribute('aria-hidden', 'true');
    mark.textContent = symbol === 'CASH' ? '$' : symbol.match(/[A-Z0-9]/)?.[0] || '•';
    return mark;
  }
  function assetBadge(symbol) {
    const badge = document.createElement('span');
    const cash = symbol === 'CASH';
    badge.className = cash ? 'asset-badge asset-badge-cash' : 'asset-badge';
    badge.append(assetMark(symbol), document.createTextNode(cash ? 'Cash' : symbol));
    return badge;
  }
  window.praxfolioUI = { icon, assetMark, assetBadge };
  function icons(root=document) { root.querySelectorAll('[data-icon]').forEach(el=>el.replaceWith(icon(el.dataset.icon))); }
  let uid=0;
  function fieldLabel(control) {
    let field=control.closest('.field');
    if(field && field.tagName==='LABEL') {
      const div=document.createElement('div');for(const attr of field.attributes)div.setAttribute(attr.name,attr.value);
      while(field.firstChild)div.append(field.firstChild);field.replaceWith(div);field=div;
    }
    const caption=field?.querySelector(':scope > span:first-child');
    if(caption) { if(!caption.id)caption.id='field-label-'+(++uid);control.setAttribute('aria-labelledby',caption.id); }
    return {field,caption};
  }
  function button(label,kind='segment',glyph) {const b=document.createElement('button');b.type='button';b.className=kind;if(glyph)b.append(icon(glyph));b.append(document.createTextNode(label));return b;}
  function change(input) { input.dispatchEvent(new Event('input',{bubbles:true}));input.dispatchEvent(new Event('change',{bubbles:true})); }
  function setTheme(value){document.documentElement.dataset.theme=value;try{localStorage.setItem('praxfolio-theme',value)}catch(e){}document.querySelectorAll('[data-theme]').forEach(b=>{if(b.tagName==='BUTTON')b.setAttribute('aria-pressed',String(b.dataset.theme===value));});}
  function number(input){
    if(input.closest('.number-control')||input.dataset.plainNumber)return;
    fieldLabel(input);
    const wrap=document.createElement('span');wrap.className='number-control';input.before(wrap);wrap.append(input);
    const arrows=document.createElement('span');arrows.className='steppers';const label=input.getAttribute('aria-label')||input.closest('.field')?.querySelector('span')?.textContent||'value';
    [1,-1].forEach(direction=>{const b=button('','',direction===1?'chevron-up':'chevron-down');b.setAttribute('aria-label',(direction===1?'Increase ':'Decrease ')+label);b.addEventListener('click',()=>{try{if(direction===1)input.stepUp();else input.stepDown();change(input)}catch(e){input.focus()}});arrows.append(b)});wrap.append(arrows);
  }
  function segments(select) {
    if(select.dataset.enhanced)return;select.dataset.enhanced='true';const {caption}=fieldLabel(select);const group=document.createElement('div');group.className='segments';group.setAttribute('role','group');if(caption)group.setAttribute('aria-labelledby',caption.id);
    select.classList.add('enhanced-select');const glyphs={close:'moon',next_open:'sun',zero:'off',alpaca:'shield','ibkr-fixed':'receipt','ibkr-tiered':'layers','':'off',percent:'shield',atr:'chart'};
    [...select.options].forEach(option=>{const label={'1d':'Daily','1h':'1 hour',close:'Daily close',next_open:'Next open',zero:'Zero commission',alpaca:'Alpaca','ibkr-fixed':'IBKR fixed','ibkr-tiered':'IBKR tiered','per-share':'Per share',percentage:'Percentage'}[option.value]||option.text;
      const b=button(label,'segment',glyphs[option.value]||'sliders');b.dataset.value=option.value;b.setAttribute('aria-pressed',String(option.selected));b.disabled=option.disabled;b.addEventListener('click',()=>{select.value=option.value;change(select)});group.append(b);
    });
    select.after(group);select.addEventListener('change',()=>group.querySelectorAll('.segment').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.value===select.value))));
  }
  function presets(input){
    if(input.dataset.presetsReady)return;input.dataset.presetsReady='true';const {caption}=fieldLabel(input);const group=document.createElement('div');group.className='preset-options';group.setAttribute('role','group');if(caption)group.setAttribute('aria-labelledby',caption.id);
    const unit=input.dataset.unit||'';const presets=input.dataset.presets.split(',');const initial=input.value;let isCustom=initial===''||!presets.some(v=>Number(v)===Number(initial));
    input.before(group);input.dataset.plainNumber='true';const custom=button('Custom','preset','pencil');const shell=document.createElement('span');shell.className='attached-control';const entry=document.createElement('span');entry.className='attached-value custom-amount';entry.append(input);if(unit){const suffix=document.createElement('span');suffix.textContent=unit;entry.append(suffix)}shell.append(custom,entry);
    const options=presets.map(value=>{const label=unit==='USD'?'$'+(Number(value)/1000)+'k':unit==='% / year'?value+'%':value;const b=button(label,'preset');b.dataset.value=value;b.addEventListener('click',()=>{isCustom=false;input.value=value;change(input);render()});group.append(b);return b});
    function render(){entry.hidden=!isCustom;custom.setAttribute('aria-pressed',String(isCustom));options.forEach(b=>b.setAttribute('aria-pressed',String(!isCustom&&input.value!==''&&Number(input.value)===Number(b.dataset.value))))}
    custom.addEventListener('click',()=>{isCustom=true;render();input.focus();input.select()});input.addEventListener('input',()=>{if(input.value===''||!presets.some(v=>Number(v)===Number(input.value)))isCustom=true;render()});group.append(shell);render();
  }
  function symbolPicker(input){
    if(input.dataset.pickerReady)return;input.dataset.pickerReady='true';const {caption}=fieldLabel(input);const group=document.createElement('div');group.className='asset-options';group.setAttribute('role','group');if(caption)group.setAttribute('aria-labelledby',caption.id);input.before(group);
    const presets=['QQQ','SPY','AAPL','TQQQ'];let custom=!presets.includes(input.value);const shell=document.createElement('span');shell.className='attached-control';const b=button('Custom','segment','pencil');const entry=document.createElement('span');entry.className='attached-value custom-symbol';entry.append(input);shell.append(b,entry);
    const buttons=presets.map(symbol=>{const option=button(symbol,'asset-option');option.prepend(assetMark(symbol));option.addEventListener('click',()=>{custom=false;input.value=symbol;change(input);render()});group.append(option);return option});
    function render(){entry.hidden=!custom;b.setAttribute('aria-pressed',String(custom));buttons.forEach((b,i)=>b.setAttribute('aria-pressed',String(!custom&&input.value===presets[i])))}
    b.addEventListener('click',()=>{custom=true;render();input.focus();input.select()});input.addEventListener('input',()=>{custom=true;render()});input.addEventListener('blur',()=>{input.value=input.value.toUpperCase();change(input)});group.append(shell);render();
  }
  function optionalNumber(field){
    if(field.dataset.optionalReady)return;field.dataset.optionalReady='true';const input=field.querySelector('input');fieldLabel(input);number(input);const control=input.closest('.number-control');const group=document.createElement('div');group.className='segments';group.setAttribute('role','group');group.setAttribute('aria-label','Additional stop loss');
    const off=button(input.dataset.offLabel,'segment','off'),on=button(input.dataset.onLabel,'segment','shield');const shell=document.createElement('span');shell.className='attached-control';const value=document.createElement('span');value.className='attached-value';const suffix=document.createElement('span');suffix.textContent=input.dataset.unit;value.append(control,suffix);shell.append(on,value);group.append(off,shell);field.append(group);
    let enabled=input.value!=='';
    function render(){input.disabled=!enabled;value.hidden=!enabled;off.setAttribute('aria-pressed',String(!enabled));on.setAttribute('aria-pressed',String(enabled))}
    off.addEventListener('click',()=>{enabled=false;render();change(input)});on.addEventListener('click',()=>{enabled=true;if(!input.value)input.value=input.dataset.default;render();change(input);input.focus()});render();
  }
  function enhance(root=document){
    root.querySelectorAll('input[data-presets]').forEach(presets);
    root.querySelectorAll('[data-symbol-picker]').forEach(symbolPicker);
    root.querySelectorAll('[data-optional-number]').forEach(optionalNumber);
    root.querySelectorAll('select[data-segment]').forEach(segments);
    root.querySelectorAll('input[type=number]').forEach(number);
    root.querySelectorAll('table').forEach(table=>{if(table.closest('.table-wrap'))return;const wrap=document.createElement('div');wrap.className='table-wrap';wrap.setAttribute('role','region');wrap.setAttribute('aria-label',document.querySelector('h1')?.textContent.trim()||'Records');wrap.tabIndex=0;table.before(wrap);wrap.append(table);table.querySelectorAll('td:has(.inline-form)').forEach(td=>{const actions=document.createElement('div');actions.className='table-actions';while(td.firstChild)actions.append(td.firstChild);td.append(actions)})});
    root.querySelectorAll('[data-asset-code]').forEach((label) => {
      label.replaceWith(assetBadge(label.dataset.assetCode));
    });
    icons(root);updateConditionals();updateSummary();
  }
  function updateConditionals(){
    const select=document.querySelector('[name=trailing_stop_mode]');if(select){const mode=select.value;const distance=document.querySelector('[name=trailing_stop_percent]');if(distance){distance.required=mode==='percent';distance.min='0.1';distance.max='100';if(mode==='percent'&&distance.value==='')distance.value='10';}document.querySelectorAll('[data-trailing]').forEach(f=>f.hidden=f.dataset.trailing!==mode);
      const field=document.querySelector('[name=trailing_stop_percent]')?.closest('[data-trailing]');const group=select.parentElement.querySelector('.segments');
      if(field&&group&&!field.dataset.attached){field.dataset.attached='true';const on=group.querySelector('[data-value=percent]');const shell=document.createElement('span');shell.className='attached-control';on.before(shell);const value=document.createElement('span');value.className='attached-value';const control=field.querySelector('.number-control');const input=control.querySelector('input');input.setAttribute('aria-label','Trailing stop distance percent');value.append(control);const unit=document.createElement('span');unit.textContent='%';value.append(unit);field.replaceChildren(value);field.style.display='contents';shell.append(on,field)}
    }
    const commission=document.querySelector('[name=commission_preset]');if(commission){const custom=['per-share','percentage'].includes(commission.value);['commission_rate','commission_minimum','commission_max_percent_of_trade'].forEach(name=>{const field=document.querySelector('[name='+name+']')?.closest('.field');if(field)field.hidden=!custom})}
  }
  function updateSummary(){
    const form=document.querySelector('[data-editor]');if(!form)return;const val=(name,fallback='')=>{const el=form.querySelector('[name='+name+']');return el&&!el.disabled&&el.value!==''?el.value:fallback};const text=(selector,value)=>{const el=form.querySelector(selector);if(el)el.textContent=value};
    const type=form.querySelector('[name=strategy_type]');if(type)text('[data-summary-title]',type.selectedOptions[0]?.textContent||'Your strategy');
    const summaryAssets = form.querySelector('[data-summary-symbols]');
    if (summaryAssets) {
      const tickers = val('symbols').split(',').map((s) => s.trim().toUpperCase()).filter(Boolean);
      summaryAssets.replaceChildren(...(tickers.length ? tickers.map(assetBadge) : ['Select an asset']));
    }
    text('[data-summary-timing]',val('fill_timing')==='next_open'?'Next open':'Daily close');text('[data-summary-capital]',Number(val('capital',100000)).toLocaleString('en-US',{style:'currency',currency:'USD',maximumFractionDigits:0}));text('[data-summary-yield]',val('cash_yield_percent',0)+'% / year');text('[data-summary-stop]',val('stop_loss_percent')?val('stop_loss_percent')+'% below entry':'Strategy exits only');
    const sma=form.querySelector('[data-sma-summary]');if(sma){sma.hidden=!form.querySelector('[name=window]');if(!sma.hidden){text('[data-summary-sma]',val('window')+'-day SMA');text('[data-summary-entry]','Buy: '+val('buy_threshold_percent',0)+'% above · '+val('buy_confirm_days',1)+' day(s)');text('[data-summary-exit]','Sell: '+val('sell_threshold_percent',0)+'% below · '+val('sell_confirm_days',1)+' day(s)')}}
  }
  function initEditor(){
    const form=document.querySelector('[data-editor]');if(!form)return;const tabs=[...form.querySelectorAll('[role=tab]')],panels=[...form.querySelectorAll('[role=tabpanel]')];
    function show(tab){tabs.forEach(t=>{t.setAttribute('aria-selected',String(t===tab));t.tabIndex=t===tab?0:-1});panels.forEach(p=>p.hidden=p.id!==tab.getAttribute('aria-controls'))}
    tabs.forEach((tab,i)=>{tab.addEventListener('click',()=>show(tab));tab.addEventListener('keydown',e=>{if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return;e.preventDefault();let n=e.key==='Home'?0:e.key==='End'?tabs.length-1:(i+(e.key==='ArrowRight'?1:tabs.length-1))%tabs.length;show(tabs[n]);tabs[n].focus()})});show(tabs[0]);
    form.addEventListener('invalid',event=>{const panel=event.target.closest('[role=tabpanel]');if(panel){const tab=tabs.find(t=>t.getAttribute('aria-controls')===panel.id);if(tab)show(tab)}let parent=event.target.closest('details');while(parent){parent.open=true;parent=parent.parentElement.closest('details')}const entry=event.target.closest('.attached-value');if(entry)entry.hidden=false;},true);
    const dirty=()=>{const status=form.querySelector('[data-save-status]');status.textContent='Unsaved changes';updateSummary()};form.addEventListener('input',dirty);form.addEventListener('change',dirty);document.addEventListener('strategy:changed',dirty);
    form.addEventListener('submit',()=>{form.querySelector('[data-save-status]').textContent='Saving strategy…'});
  }
  function init(){
    icons();setTheme(document.documentElement.dataset.theme||'light');document.querySelectorAll('button[data-theme]').forEach(b=>b.addEventListener('click',()=>setTheme(b.dataset.theme)));enhance();initEditor();
    document.addEventListener('change',()=>{updateConditionals();updateSummary()});
    document.addEventListener('htmx:afterSwap',event=>{enhance(event.detail.target);document.dispatchEvent(new Event('strategy:changed'))});
    document.querySelectorAll('form').forEach(form=>{if(form.matches('.inline-form,.logout-form,.auth-card,.editor-form'))return;form.addEventListener('submit',()=>{const submit=form.querySelector('button[type=submit]');if(submit){submit.disabled=true;submit.dataset.originalText=submit.textContent;submit.textContent='Working…'}})});
    window.addEventListener('pageshow',()=>document.querySelectorAll('[data-original-text]').forEach(b=>{b.disabled=false;b.textContent=b.dataset.originalText}));
  }
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',init);else init();
})();
