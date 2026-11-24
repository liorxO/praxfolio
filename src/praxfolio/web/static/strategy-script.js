/* The named fields rendered by the server are the form's source of truth. */
(() => {
  const field = (root, key) => root.querySelector(`[name$="[${key}]"]`);
  const value = (root, key, fallback = '') => field(root, key)?.value ?? fallback;
  const symbols = (raw) => raw.split(',').map((symbol) => symbol.trim().toUpperCase()).filter(Boolean);
  const assetBadge = (symbol) => window.praxfolioUI.assetBadge(symbol);
  const assets = ['QQQ', 'SPY', 'VT', 'VTI', 'TQQQ', 'AAPL', 'MSFT', 'NVDA'];
  const operators = {
    above: 'is above', below: 'is below', 'cross-above': 'crosses above',
    'cross-below': 'crosses below', 'positive-slope': 'is rising', 'negative-slope': 'is falling',
  };
  const indicators = { sma: 'SMA', rsi: 'RSI', drawdown: 'Drawdown' };
  const kinds = {
    single: 'Single asset', breadth: 'Basket average', macro: 'Macro series', compare: 'Compare baskets',
  };
  const thresholdSettings = {
    sma: { unit: '%', picks: [0, 10, 20, 40], hint: '0% means price is at its moving average.' },
    rsi: { unit: '', picks: [30, 50, 70], hint: 'RSI uses a scale from 0 to 100.' },
    basketSma: { unit: '', picks: [], hint: 'This uses the average of the assets’ SMA values.' },
    drawdown: { unit: '%', picks: [-40, -20, -10, 0], hint: '0% means price is at its running high.' },
    macro: { unit: '%', picks: [10, 20, 30, 50], hint: 'Thresholds use year-over-year percentage change.' },
  };

  function node(tag, className, text) {
    const element = document.createElement(tag);
    element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  }

  function button(text, className, action) {
    const element = node('button', className, text);
    element.type = 'button';
    element.addEventListener('click', action);
    return element;
  }

  let editor;
  let editorCount = 0;

  function closeEditor(restoreFocus = true) {
    if (!editor) return;
    const { panel, trigger, tools = [], observer, inline, message } = editor;
    editor = null;
    observer?.disconnect();
    message?.remove();
    panel.remove();
    if (inline) trigger.hidden = false;
    for (const tool of tools) tool.classList.remove('is-current');
    trigger.setAttribute('aria-expanded', 'false');
    trigger.removeAttribute('aria-controls');
    if (restoreFocus) trigger.focus({ preventScroll: true });
  }

  function positionPicker(event) {
    if (!editor || editor.inline || event?.target === editor.content) return;
    const { panel, trigger, content, footer } = editor;
    if (!panel.isConnected || !trigger.getClientRects().length) return;
    const box = trigger.getBoundingClientRect();
    const viewport = window.visualViewport;
    const minX = viewport?.offsetLeft ?? 0;
    const minY = viewport?.offsetTop ?? 0;
    const right = minX + (viewport?.width ?? document.documentElement.clientWidth);
    const bottom = minY + (viewport?.height ?? window.innerHeight);
    const margin = 12;
    const gap = 9;
    const fullHeight = bottom - minY - 2 * margin;
    panel.style.maxWidth = `${right - minX - 2 * margin}px`;
    const below = bottom - Math.max(box.bottom, minY) - gap - margin;
    const above = Math.min(box.top, bottom) - minY - gap - margin;
    const wanted = content.scrollHeight + footer.offsetHeight + 2;
    const useBelow = below >= wanted || below >= above;
    const available = useBelow ? below : above;
    const fitsBesideTrigger = available >= footer.offsetHeight + 64;
    panel.style.maxHeight = `${fitsBesideTrigger ? available : fullHeight}px`;

    const center = box.left + box.width / 2;
    const x = Math.max(minX + margin, Math.min(center - 32, right - panel.offsetWidth - margin));
    const y = useBelow ? box.bottom + gap : box.top - gap - panel.offsetHeight;
    panel.style.left = `${x}px`;
    panel.style.top = `${Math.max(minY + margin, Math.min(y, bottom - panel.offsetHeight - margin))}px`;
    panel.style.setProperty('--picker-tip-x', `${Math.max(14, Math.min(center - x, panel.offsetWidth - 14))}px`);
    // When the viewport is too short, keep the controls reachable and omit the pointer.
    panel.dataset.placement = fitsBesideTrigger ? (useBelow ? 'below' : 'above') : 'overlap';
  }

  function focusPickerField(part) {
    if (!part) return;
    part.focus();
    const { content } = editor;
    const viewport = content.getBoundingClientRect();
    const row = part.row.getBoundingClientRect();
    if (row.top < viewport.top) content.scrollTop += row.top - viewport.top;
    else if (row.bottom > viewport.bottom) content.scrollTop += row.bottom - viewport.bottom;
  }

  function editStateName(trigger, source) {
    closeEditor(false);
    const panel = node('div', 'script-name-editor');
    const input = node('input', 'script-name-input');
    input.type = 'text';
    input.value = source.value;
    input.placeholder = 'State name';
    input.setAttribute('aria-label', 'State name');
    const apply = () => {
      const name = input.value.trim();
      closeEditor();
      updateSources([[source, name]]);
    };
    const actions = node('div', 'script-name-actions script-picker-actions');
    actions.append(button('Apply', 'btn btn-primary btn-small', apply),
      button('Cancel', 'btn btn-ghost btn-small', () => closeEditor()));
    panel.append(input, actions);
    trigger.after(panel);
    trigger.hidden = true;
    editor = { panel, trigger, inline: true };
    panel.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' || (event.key === 'Enter' && event.target === input)) {
        event.preventDefault();
        if (event.key === 'Escape') closeEditor();
        else apply();
      }
    });
    input.focus({ preventScroll: true });
    input.select();
  }

  function updateSources(updates) {
    // Set every value before firing events so HTMX and readers see one complete edit.
    for (const [source, next] of updates) {
      if (source.type === 'checkbox') source.checked = next;
      else source.value = next;
    }
    for (const [source] of updates) source.dispatchEvent(new Event('change', { bubbles: true }));
  }

  function pickerField(panel, spec, key) {
    const { source, label, picks = [], format = String, multi = false, normalize = String } = spec;
    const row = node('div', 'script-picker-field');
    row.dataset.editorField = key;
    const id = `${panel.id}-${key}`;
    const caption = node('label', 'script-picker-label', label);
    caption.htmlFor = id;
    caption.id = `${id}-label`;
    row.append(caption);

    const isChoice = source.tagName === 'SELECT';
    const isToggle = source.type === 'checkbox';
    const input = source.cloneNode(isChoice);
    input.removeAttribute('name');
    // Draft controls validate on Apply and never participate in the main form.
    input.setAttribute('form', `${panel.id}-draft`);
    input.removeAttribute('aria-labelledby');
    input.removeAttribute('aria-describedby');
    for (const attribute of [...input.attributes]) {
      if (attribute.name.startsWith('hx-')) input.removeAttribute(attribute.name);
    }
    input.id = id;
    if (isToggle) input.checked = source.checked;
    else input.value = source.value;
    if (spec.min !== undefined) input.min = spec.min;
    if (spec.required) input.required = true;
    if (input.type === 'number' && spec.step) input.step = spec.step;
    if (isToggle) {
      caption.classList.add('script-toggle');
      caption.prepend(input);
      return { row, input, source, focus: () => input.focus({ preventScroll: true }), read: () => input.checked };
    }

    const options = isChoice
      ? [...input.options].map((option) => [option.value, spec.labels?.[option.value] || option.text, option.disabled])
      : picks.map((pick) => [String(pick), format(pick), false]);
    const group = node('div', 'script-choices');
    group.setAttribute('role', 'group');
    group.setAttribute('aria-labelledby', caption.id);
    const choices = [];
    let pencil;
    function selected(choice) {
      if (multi) return symbols(input.value).includes(choice);
      if (input.type === 'number') return input.value !== '' && Number(input.value) === Number(choice);
      return input.value === choice;
    }
    const sync = () => {
      for (const choice of choices) choice.setAttribute('aria-pressed', String(selected(choice.dataset.value)));
      pencil?.setAttribute('aria-expanded', String(!input.hidden));
    };

    for (const [optionValue, labelText, disabled] of options) {
      const choice = button(labelText, 'script-pill', () => {
        if (multi) {
          let current = symbols(input.value);
          if (optionValue === 'CASH') current = current.includes('CASH') ? [] : ['CASH'];
          else if (current.includes(optionValue)) current = current.filter((item) => item !== optionValue);
          else current = [...current.filter((item) => item !== 'CASH'), optionValue];
          input.value = current.join(', ');
        } else {
          input.value = optionValue;
        }
        if (!isChoice && !multi) input.hidden = true;
        sync();
        choice.focus();
        input.dispatchEvent(new Event('change', { bubbles: true }));
      });
      if (spec.assetChoices) {
        choice.classList.add('script-asset-choice');
        choice.classList.toggle('asset-badge-cash', optionValue === 'CASH');
        choice.prepend(window.praxfolioUI.assetMark(optionValue));
      }
      choice.dataset.value = optionValue;
      choice.disabled = disabled;
      choices.push(choice);
      group.append(choice);
    }

    if (!isChoice && choices.length) {
      pencil = button('', 'script-pill script-pencil', () => {
        input.hidden = false;
        sync();
        input.focus();
        input.select();
      });
      pencil.append(window.praxfolioUI?.icon('pencil') ?? document.createTextNode('✎'));
      pencil.setAttribute('aria-label', `Enter custom value for ${label}`);
      pencil.setAttribute('aria-controls', id);
      group.append(pencil);
      input.addEventListener('input', sync);
    }
    const known = multi ? symbols(input.value).every((item) => picks.includes(item)) : choices.some((choice) => selected(choice.dataset.value));
    input.hidden = isChoice || (choices.length > 0 && known);
    if (choices.length) row.append(group);
    row.append(input);
    sync();

    return {
      row, input, source,
      focus: () => {
        const target = input.hidden ? choices.find((choice) => choice.getAttribute('aria-pressed') === 'true') || choices[0] : input;
        target?.focus({ preventScroll: true });
      },
      read: () => normalize(input.value),
    };
  }

  function highlight(active, key) {
    for (const trigger of active.tools) {
      const selected = trigger.dataset.editorFocus === key;
      trigger.classList.toggle('is-current', selected);
    }
  }

  function openEditor(trigger, group, key) {
    if (editor?.trigger === trigger) {
      closeEditor();
      return;
    }
    if (editor?.group === group) {
      editor.trigger.setAttribute('aria-expanded', 'false');
      editor.trigger.removeAttribute('aria-controls');
      editor.trigger = trigger;
      trigger.setAttribute('aria-expanded', 'true');
      trigger.setAttribute('aria-controls', editor.panel.id);
      highlight(editor, key);
      positionPicker();
      focusPickerField(editor.parts[key]);
      return;
    }
    closeEditor(false);
    const panel = node('section', 'script-picker');
    panel.id = `strategy-picker-${++editorCount}`;
    panel.setAttribute('role', 'dialog');
    const content = node('div', 'script-picker-content');
    const compact = Object.keys(group.fields).length === 1;
    if (compact) {
      panel.classList.add('script-picker-compact');
      panel.setAttribute('aria-label', group.title);
    } else {
      const title = node('h4', 'script-picker-head', group.title);
      title.id = `${panel.id}-title`;
      panel.setAttribute('aria-labelledby', title.id);
      content.append(title);
    }
    const parts = Object.fromEntries(Object.entries(group.fields).map(([name, spec]) => [name, pickerField(panel, spec, name)]));
    for (const part of Object.values(parts)) content.append(part.row);
    if (group.hint) content.append(node('p', 'field-hint', group.hint));
    const footer = node('div', 'script-picker-footer');
    const actions = node('div', 'script-picker-actions');
    const apply = () => {
      for (const part of Object.values(parts)) {
        if (!part.row.hidden && !part.input.checkValidity()) {
          part.input.hidden = false;
          part.input.reportValidity();
          return;
        }
      }
      const updates = group.updates ? group.updates(parts) :
        Object.values(parts).map((part) => [part.source, part.read()]);
      closeEditor();
      updateSources(updates);
    };
    actions.append(button('Cancel', 'btn btn-ghost btn-small', () => closeEditor()),
      button('Apply', 'btn btn-primary btn-small', apply));
    footer.append(actions);
    panel.append(content, footer);
    panel.addEventListener('focusin', (event) => {
      const key = event.target.closest('[data-editor-field]')?.dataset.editorField;
      if (key) highlight(editor, key);
    });
    panel.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        closeEditor();
      } else if (event.key === 'Enter' && event.target.tagName === 'INPUT' && event.target.type !== 'checkbox') {
        event.preventDefault();
        apply();
      }
    });
    panel.addEventListener('change', () => {
      group.refresh?.(parts, panel);
      positionPicker();
    });
    group.refresh?.(parts, panel);
    const anchor = trigger.closest('.script-line, .script-state-head');
    anchor.after(panel);
    const tools = [...anchor.querySelectorAll('[data-editor-focus]')].filter((tool) => tool.editorGroup === group);
    const observer = new ResizeObserver(positionPicker);
    editor = { panel, trigger, group, parts, tools, observer, content, footer };
    observer.observe(panel);
    trigger.setAttribute('aria-expanded', 'true');
    trigger.setAttribute('aria-controls', panel.id);
    highlight(editor, key);
    positionPicker();
    focusPickerField(parts[key]);
  }

  function editText(text, group, key, className = '') {
    const trigger = button(text, `script-token ${className}`, () => openEditor(trigger, group, key));
    trigger.dataset.editorFocus = key;
    trigger.editorGroup = group;
    trigger.dataset.controlName = group.fields[key].source.name;
    trigger.setAttribute('aria-label', `Edit ${group.fields[key].label}: ${text}`);
    trigger.setAttribute('aria-expanded', 'false');
    return trigger;
  }

  function singleEdit(control, label, text, options = {}, className) {
    return editText(text, { title: label, fields: { value: { source: control, label, ...options } } }, 'value', className);
  }

  function addLine(parent, label) {
    const line = node('div', 'script-line');
    line.append(node('span', 'script-keyword', label));
    parent.append(line);
    return line;
  }

  function actionCopy(original, label) {
    return button(label, 'script-add', () => original.click());
  }

  function changed() {
    document.dispatchEvent(new Event('strategy:changed'));
  }

  function mount(row) {
    if (row.dataset.scriptReady) return;
    row.dataset.scriptReady = 'true';
    const source = node('div', 'script-source');
    source.hidden = true;
    while (row.firstChild) source.append(row.firstChild);
    row.append(node('div', 'script-view'), source);
    row.classList.add('script-state');
  }

  function indicatorEditor(gate, indicator) {
    const group = {
      title: 'Indicator settings',
      fields: {
        indicator: { source: field(gate, 'indicator'), label: 'Indicator', labels: indicators },
        period: {
          source: field(gate, 'indicator_period'), label: indicator === 'rsi' ? 'RSI period (bars)' : 'Lookback (bars)',
          picks: indicator === 'rsi' ? [7, 14, 21, 28] : [20, 50, 100, 200], min: 1, required: true,
        },
      },
      refresh(parts, panel) {
        const type = parts.indicator.input.value;
        if (current === undefined) {
          current = type;
          parts.period.row.hidden = type === 'drawdown';
          return;
        }
        if (type === current) return;
        if (current !== 'drawdown') draftPeriods.set(current, parts.period.input.value);
        current = type;
        if (type === 'drawdown') {
          parts.period.row.hidden = true;
          return;
        }
        const spec = group.fields.period;
        const draft = spec.source.cloneNode();
        draft.value = draftPeriods.get(type) ?? (type === 'rsi' ? '14' : '200');
        const next = pickerField(panel, {
          ...spec, source: draft, label: type === 'rsi' ? 'RSI period (bars)' : 'Lookback (bars)',
          picks: type === 'rsi' ? [7, 14, 21, 28] : [20, 50, 100, 200],
        }, 'period');
        parts.period.row.replaceWith(next.row);
        parts.period = { ...next, source: spec.source };
      },
      updates(parts) {
        const updates = [[parts.indicator.source, parts.indicator.read()]];
        if (!parts.period.row.hidden) updates.push([parts.period.source, parts.period.read()]);
        return updates;
      },
    };
    const draftPeriods = new Map();
    let current;
    const period = value(gate, 'indicator_period');
    const text = indicator === 'drawdown' ? 'Drawdown from peak' : `${indicators[indicator] || indicator} · ${period || 'Set period'} bars`;
    return editText(text, group, 'indicator');
  }

  function comparison(row, operator, measure) {
    const settings = thresholdSettings[measure] || thresholdSettings.rsi;
    const group = {
      title: 'Comparison',
      hint: settings.hint,
      fields: {
        operator: { source: operator, label: 'Operator', labels: operators },
        threshold: { source: field(row, 'value'), label: settings.unit ? 'Threshold (%)' : 'Threshold', picks: settings.picks, format: (number) => number + settings.unit, step: 'any', required: true },
        confirmation: { source: field(row, 'confirm_bars'), label: 'Confirmation bars', picks: [1, 2, 3, 5], min: 1, required: true },
        prior: { source: field(row, 'prior_confirm_bars'), label: 'Prior bars on the opposite side', picks: [0, 1, 2, 3, 5], min: 0 },
        sustained: { source: field(row, 'sustained'), label: 'Keep matching while the condition holds' },
        enabled: { source: field(row, 'enabled'), label: 'Enabled' },
      },
      refresh(parts) {
        const condition = parts.operator.input.value;
        parts.threshold.row.hidden = condition.endsWith('-slope');
        parts.prior.row.hidden = !condition.startsWith('cross-');
        parts.sustained.row.hidden = condition !== 'above' && condition !== 'below';
      },
      updates(parts) {
        return Object.entries(parts).map(([name, part]) => {
          if (part.row.hidden && name === 'prior') return [part.source, '0'];
          if (part.row.hidden && name === 'sustained') return [part.source, false];
          return [part.source, part.read()];
        });
      },
    };
    const condition = operator.value;
    const bars = Number(value(row, 'confirm_bars', '1'));
    const threshold = value(row, 'value');
    const text = threshold === '' ? 'Set threshold' :
      `${measure === 'sma' && Number(threshold) > 0 ? '+' : ''}${Number(threshold)}${settings.unit}`;
    const tokens = node('span', 'script-comparison');
    tokens.append(editText(operators[condition] || condition, group, 'operator'));
    if (!condition.endsWith('-slope')) tokens.append(editText(text, group, 'threshold', 'script-threshold'));
    tokens.append(editText(bars > 1 ? `for ${bars} bars` : '1 bar', group, 'confirmation', 'script-muted'));
    if (Number(value(row, 'prior_confirm_bars')) > 0) {
      tokens.append(editText(`${value(row, 'prior_confirm_bars')} prior bars`, group, 'prior', 'script-muted'));
    }
    if (field(row, 'sustained').checked) tokens.append(editText('Sustained', group, 'sustained', 'script-muted'));
    if (!field(row, 'enabled').checked) tokens.append(editText('Disabled', group, 'enabled', 'script-muted'));
    return tokens;
  }

  function assetEditor(gate, key, label, fallback, multi = false, picks = assets) {
    const tickers = symbols(value(gate, key));
    const trigger = singleEdit(field(gate, key), label, tickers.join(', ') || fallback, {
      picks, multi, assetChoices: true,
      format: (asset) => asset === 'CASH' ? 'Cash' : asset,
      normalize: (raw) => symbols(raw).join(', '),
    });
    if (tickers.length) {
      trigger.classList.add('script-asset-trigger');
      trigger.replaceChildren(...tickers.map(assetBadge));
    }
    return trigger;
  }

  function describeGate(gate, parent, index, release = false) {
    const kind = value(gate, 'kind', 'single');
    const indicator = kind === 'macro' ? 'macro' : value(gate, 'indicator', 'rsi');
    const group = node('div', 'script-gate');
    parent.append(group);
    const top = addLine(group, release ? (index ? 'Then' : 'First') : (index ? 'And' : 'When'));
    const add = gate.querySelector('[hx-get$="/condition-row"]');

    if (kind === 'compare') {
      top.append(assetEditor(gate, 'compare_a', 'Basket A', 'Choose basket A', true),
        node('span', '', 'return is above'), assetEditor(gate, 'compare_b', 'Basket B', 'Choose basket B', true),
        node('span', '', 'over'), singleEdit(field(gate, 'compare_window'), 'Window (bars)', `${value(gate, 'compare_window')} bars`,
          { picks: [5, 10, 20, 50], min: 1, required: true }));
    } else {
      const isBasket = kind === 'breadth';
      const measure = isBasket && indicator === 'sma' ? 'basketSma' : indicator;
      const clauses = [...gate.querySelectorAll('select[name$="[condition]"]')];
      const appendSignal = (line, condition) => {
        if (kind === 'macro') {
          line.append(node('span', '', 'FINRA margin debt growth (YoY)'));
          return;
        }
        const asset = assetEditor(gate, isBasket ? 'symbols' : 'symbol', isBasket ? 'Basket assets' : 'Signal asset',
          isBasket ? 'Choose assets' : 'Choose asset', isBasket);
        const indicatorToken = indicatorEditor(gate, indicator);
        if (isBasket) {
          line.append(node('span', '', 'Average'), indicatorToken, node('span', '', 'across'), asset);
        } else {
          line.append(asset);
          if (indicator === 'sma' && !condition.endsWith('-slope')) {
            line.append(node('span', '', 'price relative to'));
          }
          line.append(indicatorToken);
        }
      };

      clauses.forEach((operator, i) => {
        const row = operator.closest('.repeat-row');
        const line = i ? addLine(group, 'And') : top;
        appendSignal(line, operator.value);
        line.classList.toggle('script-disabled', !field(row, 'enabled').checked);
        line.append(comparison(row, operator, measure));
        if (clauses.length > 1) {
          const remove = button('×', 'script-icon', () => { row.remove(); changed(); });
          remove.setAttribute('aria-label', `Remove comparison ${i + 1}`);
          line.append(remove);
        }
      });
      if (!clauses.length) appendSignal(top, '');
      if (add) {
        const compare = actionCopy(add, '+ Add comparison');
        compare.title = clauses.length ? 'Add another requirement for this same signal. All comparisons must pass.' :
          'Choose how this signal should be compared.';
        if (clauses.length) {
          const actions = node('div', 'script-line script-gate-actions');
          actions.append(compare);
          group.append(actions);
        } else {
          compare.classList.add('script-add-comparison-inline');
          top.append(compare);
        }
      }
    }

    const mode = singleEdit(field(gate, 'kind'), 'Signal type', kinds[kind] || kind, { labels: kinds }, 'script-gate-mode');
    mode.title = `Signal type: ${kinds[kind] || kind}`;
    mode.replaceChildren(window.praxfolioUI?.icon('sliders') ?? document.createTextNode('⚙'));
    const remove = button('×', 'script-icon script-gate-remove', () => { gate.remove(); changed(); });
    const label = release ? 'Remove release step' : 'Remove condition';
    remove.setAttribute('aria-label', label);
    remove.title = label;
    const tools = node('div', 'script-gate-tools');
    tools.append(mode, remove);
    top.classList.add('script-gate-line');
    top.append(tools);
  }

  function joinReview(parts, separator) {
    return parts.flatMap((part, index) => index ? [separator, ...part] : part);
  }

  function gateSummary(gate) {
    const lines = [...gate.children]
      .filter((line) => line.matches('.script-line:not(.script-gate-actions)') && !line.classList.contains('script-disabled'))
      .map((line) => {
        const phrases = [...line.children]
          .filter((item) => !item.matches('.script-keyword, .script-gate-tools, .script-icon, .script-add'))
          .flatMap((item) => item.matches('.script-comparison') ? [...item.children] : [item])
          .filter((item) => !(item.dataset.editorFocus === 'confirmation' && item.textContent === '1 bar'))
          .map((item) => item.matches('.script-asset-trigger')
            ? [...item.querySelectorAll('.asset-badge')].map((badge) => badge.cloneNode(true))
            : [item.textContent.trim()])
          .filter((phrase) => phrase[0]);
        if (line.querySelector('.script-add-comparison-inline')) phrases.push(['· comparison needed']);
        return joinReview(phrases, ' ');
      });
    return lines.length ? joinReview(lines, ' and ') : ['No enabled comparisons'];
  }

  function releaseIcon() {
    const icon = window.praxfolioUI?.icon('clock') ?? node('span', '', '◷');
    icon.classList.add('script-release-icon');
    icon.setAttribute('aria-hidden', 'true');
    return icon;
  }

  function reviewLine(summary, label, text, isRelease = false) {
    const line = node('div', 'script-review-line');
    const caption = node('span', 'script-review-label', label);
    if (isRelease) caption.prepend(releaseIcon());
    const detail = node('span', 'script-review-detail');
    detail.append(...(Array.isArray(text) ? text : [text]));
    line.append(caption, detail);
    summary.append(line);
  }

  function setStateExpanded(row, expanded) {
    if (!expanded && row.contains(editor?.trigger)) closeEditor(false);
    row.dataset.scriptExpanded = String(expanded);
    const toggle = row.querySelector('.script-state-toggle');
    if (!toggle) return;
    toggle.setAttribute('aria-expanded', String(expanded));
    toggle.setAttribute('aria-label', `${expanded ? 'Collapse' : 'Expand'} ${toggle.dataset.stateName}`);
    toggle.classList.toggle('is-expanded', expanded);
    row.querySelector('.script-state-name').hidden = !expanded || Boolean(editor?.inline && row.contains(editor.trigger));
    for (const selector of ['.script-state-actions', '.script-state-body']) {
      row.querySelector(selector).hidden = !expanded;
    }
    for (const selector of ['.script-review-title', '.script-review-outcome', '.script-state-review']) {
      row.querySelector(selector).hidden = expanded;
    }
  }

  function syncReviewActions(rail, rows) {
    let controls = rail.querySelector('.script-review-actions');
    if (!controls) {
      controls = node('div', 'script-review-actions');
      controls.setAttribute('role', 'group');
      controls.setAttribute('aria-label', 'State visibility');
      for (const expanded of [true, false]) {
        const action = button(expanded ? 'Expand all' : 'Collapse all', 'script-add', () => {
          if (action.getAttribute('aria-disabled') === 'true') return;
          const states = [...rail.querySelectorAll('#states > .repeat-row')];
          states.forEach((row) => setStateExpanded(row, expanded));
          syncReviewActions(rail, states);
        });
        action.dataset.expandStates = String(expanded);
        controls.append(action);
      }
      rail.querySelector('#states').before(controls);
    }
    controls.hidden = !rows.length;
    for (const action of controls.children) {
      // Use aria-disabled so the control retains focus after affecting every card.
      const alreadySet = rows.every((row) => row.dataset.scriptExpanded === action.dataset.expandStates);
      action.setAttribute('aria-disabled', String(alreadySet));
    }
  }

  function render() {
    const rail = document.querySelector('[data-decision-rail]');
    if (!rail) {
      closeEditor(false);
      return;
    }
    if (editor && !editor.panel.isConnected) closeEditor(false);
    else if (editor) return;
    const focused = document.activeElement?.dataset.controlName;
    const meta = document.querySelector('#panel-assets > .card.form-section');
    if (meta && !meta.closest('.script-metadata')) {
      const details = node('details', 'script-metadata');
      details.append(node('summary', '', 'Strategy details · Name, assets and description'));
      meta.before(details);
      details.append(meta);
    }
    rail.classList.add('script-editor');
    const rows = [...rail.querySelectorAll('#states > .repeat-row')];
    for (const row of rows) {
      if (!row.dataset.scriptReady) {
        // Saved strategies open in review mode. Fresh cards and unnamed states open for editing.
        row.dataset.scriptExpanded = String(Boolean(rail.dataset.reviewReady) || !value(row, 'name'));
        mount(row);
      }
    }
    rail.dataset.reviewReady = 'true';
    let order = rail.querySelector('[name=state_order]');
    if (!order) {
      order = node('input', '');
      order.type = 'hidden';
      order.name = 'state_order';
      rail.append(order);
    }
    order.value = rows.map((row) => row.id.replace('state-', '')).join(',');
    const slots = Math.max(1, ...rows.map((row) => Number(value(row, 'count', '1')) || 1));
    const allocation = (100 - (Number(rail.querySelector('[name=cash_buffer_percent]')?.value) || 0)) / slots;
    let fallbackSeen = false;

    rows.forEach((row, index) => {
      const view = row.querySelector('.script-view');
      view.replaceChildren();
      const head = node('div', 'script-state-head');
      const name = field(row, 'name');
      const nameTrigger = button(name.value || 'Name this state', 'script-token script-state-name',
        () => editStateName(nameTrigger, name));
      nameTrigger.dataset.controlName = name.name;
      nameTrigger.setAttribute('aria-label', `Edit State name: ${nameTrigger.textContent}`);
      const toggle = button('', 'script-state-toggle', () => {
        setStateExpanded(row, row.dataset.scriptExpanded !== 'true');
        syncReviewActions(rail, rows);
      });
      toggle.dataset.stateName = nameTrigger.textContent;
      toggle.setAttribute('aria-controls', `${row.id}-editor`);
      const chevron = window.praxfolioUI?.icon('chevron-right') ?? node('span', '', '›');
      chevron.classList.add('script-state-chevron');
      chevron.setAttribute('aria-hidden', 'true');
      const reviewTitle = node('span', 'script-review-title', nameTrigger.textContent);
      const reviewOutcome = node('span', 'script-review-outcome');
      toggle.append(chevron, node('span', 'script-number', String(index + 1).padStart(2, '0')), reviewTitle, reviewOutcome);
      head.append(toggle, nameTrigger);
      const actions = node('div', 'script-state-actions');
      for (const direction of [-1, 1]) {
        const icon = direction < 0 ? 'chevron-up' : 'chevron-down';
        const move = button('', 'script-icon', () => {
          if (direction < 0) rows[index - 1].before(row);
          else rows[index + 1].after(row);
          changed();
          row.querySelector('.script-state-name')?.focus();
        });
        move.append(window.praxfolioUI?.icon(icon) ?? document.createTextNode(direction < 0 ? '↑' : '↓'));
        move.disabled = direction < 0 ? index === 0 : index === rows.length - 1;
        move.setAttribute('aria-label', direction < 0 ? 'Move state up' : 'Move state down');
        actions.append(move);
      }
      actions.append(button('Remove', 'script-icon', () => { row.remove(); changed(); }));
      head.append(actions);
      view.append(head);

      const summary = node('div', 'script-state-review');
      const body = node('div', 'script-state-body');
      body.id = `${row.id}-editor`;
      view.append(summary, body);
      const gates = [...row.querySelectorAll(`#${row.id}-gates > .repeat-row`)];
      if (gates.length) gates.forEach((gate, i) => describeGate(gate, body, i));
      else addLine(body, 'When').append(node('span', '', 'No earlier state matches'));
      const add = row.querySelector('[hx-get$="/gate-row"]:not([data-add-release])');
      if (add) {
        const addCondition = actionCopy(add, gates.length ? '+ Add separate condition' : '+ Add condition');
        addCondition.title = 'Add a condition with its own signal or asset. Entry conditions must all pass.';
        body.append(addCondition);
      }

      const outcome = node('div', 'script-line script-allocation script-state-band');
      outcome.setAttribute('role', 'group');
      outcome.setAttribute('aria-label', 'Allocation');
      const arrow = node('span', 'script-allocation-arrow', '→');
      arrow.setAttribute('aria-hidden', 'true');
      const lead = node('span', 'script-allocation-lead');
      lead.append(arrow, document.createTextNode('Then'));
      const holding = node('div', 'script-allocation-holding');
      outcome.append(lead, holding);
      body.append(outcome);
      const candidates = symbols(value(row, 'candidates'));
      const cash = candidates.length === 1 && candidates[0] === 'CASH';
      if (candidates.length === 1) holding.append(node('span', '', 'Hold'));
      holding.append(assetEditor(row, 'candidates', 'Allocation', 'Choose assets', true, ['CASH', ...assets]));
      if (!cash && candidates.length) {
        if (candidates.length > 1) {
          holding.append(node('span', '', 'Select'),
            singleEdit(field(row, 'count'), 'Selection count', value(row, 'count'), { picks: [1, 2, 3, 5], min: 1, required: true }),
            singleEdit(field(row, 'direction'), 'Rank direction', value(row, 'direction')),
            node('span', '', 'by return over'),
            singleEdit(field(row, 'window'), 'Momentum window (bars)', `${value(row, 'window')} bars`, { picks: [5, 10, 20, 50], min: 1, required: true }));
        }
      }
      if (candidates.length) {
        const size = cash ? '100%' : `${Number(allocation.toFixed(2))}%`;
        const amount = node('span', 'script-allocation-amount', size);
        if (candidates.length > 1) amount.append(node('small', '', 'per selected asset'));
        outcome.append(amount);
      }
      const releaseGates = [...row.querySelectorAll(`#${row.id}-release > .repeat-row`)];
      const release = node('div', 'script-release');
      body.append(release);
      if (releaseGates.length) {
        release.classList.add('script-release-active');
        const releaseHeading = node('h3', 'script-release-heading script-state-band', 'Remain in this state until');
        releaseHeading.prepend(releaseIcon());
        release.append(releaseHeading);
        releaseGates.forEach((gate, i) => describeGate(gate, release, i, true));
        release.append(node('p', 'script-hint', 'Steps complete in order, on separate bars. A new entry restarts the sequence.'));
      }
      const addRelease = row.querySelector('[data-add-release]');
      if (addRelease) release.append(actionCopy(addRelease, '+ Add release step'));
      const percent = Number(allocation.toFixed(2)) + '%';
      if (candidates.length === 1) {
        reviewOutcome.append('Hold ', assetBadge(candidates[0]));
        if (!cash) reviewOutcome.append(` · ${percent}`);
      } else {
        reviewOutcome.textContent = candidates.length > 1 ? `Select ${value(row, 'count')} · ${percent} each` : 'Choose assets';
      }
      const conditionCards = [...body.querySelectorAll(':scope > .script-gate')];
      reviewLine(summary, 'When', conditionCards.length ? joinReview(conditionCards.map(gateSummary), ' and ') : 'No earlier state matches');
      if (candidates.length > 1) reviewLine(summary, 'From',
        [...joinReview(candidates.map((symbol) => [assetBadge(symbol)]), ' '),
          ` · ${value(row, 'direction')} by ${value(row, 'window')}-bar return`]);
      if (releaseGates.length) {
        const steps = joinReview([...release.querySelectorAll(':scope > .script-gate')].map(gateSummary), ' → ');
        reviewLine(summary, 'Until', steps, true);
      }
      if (fallbackSeen) {
        const warning = 'An earlier unconditional state matches first. Move this state above it to make it reachable.';
        body.append(node('p', 'script-warning', warning));
        summary.append(node('p', 'script-warning', warning));
      }
      setStateExpanded(row, row.dataset.scriptExpanded === 'true');
      fallbackSeen ||= gates.length === 0;
    });

    syncReviewActions(rail, rows);
    const end = rail.querySelector('[data-rail-fallback]');
    end.hidden = fallbackSeen;
    end.replaceChildren('Hold ', assetBadge('CASH'), ' when no state matches');
    if (focused) rail.querySelector(`[data-control-name="${CSS.escape(focused)}"]`)?.focus({ preventScroll: true });
  }

  function init() {
    render();
    document.querySelector('[data-editor]')?.addEventListener('submit', (event) => {
      if (!editor) return;
      event.preventDefault();
      event.stopImmediatePropagation();
      const { panel } = editor;
      if (panel.closest('[role=tabpanel]')?.hidden) document.querySelector('#tab-assets').click();
      let message = editor.message;
      if (!message) {
        message = node('p', 'script-edit-message field-hint', 'Apply or cancel this edit before saving the strategy.');
        message.setAttribute('role', 'alert');
        editor.message = message;
        if (editor.inline) panel.closest('.script-state-head').after(message);
        else panel.querySelector('.script-picker-actions').before(message);
      }
      panel.querySelector('.btn-primary').focus();
    }, true);
    document.addEventListener('pointerdown', (event) => {
      if (!editor || editor.inline || editor.panel.contains(event.target)) return;
      if (event.target.closest('.script-token, button[type="submit"], [role="tab"]')) return;
      closeEditor(false);
    });
    window.addEventListener('resize', positionPicker);
    window.addEventListener('scroll', positionPicker, true);
    window.visualViewport?.addEventListener('resize', positionPicker);
    window.visualViewport?.addEventListener('scroll', positionPicker);
    document.addEventListener('change', (event) => {
      if (!event.target.closest('.script-picker') && !event.target.matches('[name$="[kind]"][hx-get]')) render();
    });
    document.addEventListener('input', (event) => {
      if (event.target.name === 'cash_buffer_percent') render();
    });
    for (const event of ['strategy:changed', 'htmx:afterSwap']) {
      document.addEventListener(event, () => { closeEditor(false); render(); });
    }
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
