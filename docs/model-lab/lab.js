'use strict';

const $ = (id) => document.getElementById(id);
const {symbols, features} = window.MODEL_LAB_DATA;
const windowSize = 60;
const stages = ['Обучение', 'Подбор', 'Проверка'];
const stageNotes = [
  'Пример из тренировочного периода. На этих данных модели учились, поэтому прогноз здесь не измеряет качество.',
  'Пример из периода подбора. Эти окна использовались, чтобы выбрать настройки LSTM.',
  'Пример из итогового периода. Эти свечи не участвовали в обучении или подборе настроек.'
];
const featureNames = {
  open: 'Открытие', high: 'Максимум', low: 'Минимум', close: 'Закрытие', volume: 'Объём',
  rsi: 'RSI (14)', ema20: 'EMA (20)', macd: 'MACD', macd_signal: 'Сигнальная MACD',
  bollinger_hband: 'Верхняя полоса Боллинджера', bollinger_lband: 'Нижняя полоса Боллинджера',
  stoch: 'Stochastic %K', vwap: 'VWAP (14)', atr: 'ATR (14)', ichimoku_a: 'Ишимоку A',
  ichimoku_b: 'Ишимоку B', ichimoku_base_line: 'Базовая линия Ишимоку',
  ichimoku_conversion_line: 'Линия конверсии Ишимоку'
};
const primary = ['close', 'volume', 'rsi', 'macd'];
const rowIndex = {open: 1, high: 2, low: 3, close: 4, volume: 5, scaled: 19, lstm: 20, rf: 21};
const state = {asset: 'BTCUSDT', stage: 2, end: 98, timer: null, plot: null, hover: null};
const chart = $('chart');
const ctx = chart.getContext('2d');
const lossChart = $('loss-chart');
const lossContext = lossChart.getContext('2d');
const date = new Intl.DateTimeFormat('ru-RU', {timeZone: 'Asia/Yekaterinburg', day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit'});
const time = new Intl.DateTimeFormat('ru-RU', {timeZone: 'Asia/Yekaterinburg', hour: '2-digit', minute: '2-digit'});
const decimal = (n, digits = 3) => new Intl.NumberFormat('ru-RU', {maximumFractionDigits: digits}).format(n);
const price = (n) => decimal(n, n >= 10 ? 2 : 5);
const formatDate = (row) => date.format(row[0] * 1000);
const candles = () => symbols[state.asset][state.stage];

function choices(target, items, callback) {
  items.forEach(([id, label]) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label;
    button.dataset.id = id;
    button.setAttribute('aria-pressed', 'false');
    button.addEventListener('click', () => callback(id));
    $(target).append(button);
  });
}

function markChoices(target, selected) {
  for (const control of $(target).children) {
    control.setAttribute('aria-pressed', String(control.dataset.id === String(selected)));
  }
}

function updateFeatureTable(target, names, candle) {
  const rows = names.map((name) => {
    const feature = features.indexOf(name);
    const tr = document.createElement('tr');
    for (const value of [featureNames[name], decimal(candle[feature + 1], 6), decimal(candle[rowIndex.scaled][feature], 4)]) {
      const td = document.createElement('td');
      td.textContent = value;
      tr.append(td);
    }
    return tr;
  });
  $(target).replaceChildren(...rows);
}

function updateLoss() {
  const data = candles();
  const label = Number(data[state.end + 1][rowIndex.close] > data[state.end][rowIndex.close]);
  const p = Number($('probability').value);
  const pt = label ? p : 1 - p;
  const alpha = label ? .25 : .75;
  const loss = -alpha * (1 - pt) ** 2 * Math.log(pt);
  $('loss-label').textContent = String(label);
  $('loss-value').textContent = decimal(loss, 6);
  $('probability-value').textContent = decimal(p, 3);
  $('loss-inputs').textContent = `αₜ = ${decimal(alpha, 2)} · pₜ = ${decimal(pt, 3)}`;
  drawLoss(label, p);
}

function drawLoss(label, selected) {
  if (!lossContext) return;
  const {width, height} = lossChart.getBoundingClientRect();
  if (!width || !height) return;
  const scale = window.devicePixelRatio || 1;
  lossChart.width = Math.round(width * scale);
  lossChart.height = Math.round(height * scale);
  const pen = lossContext;
  pen.setTransform(scale, 0, 0, scale, 0, 0);
  const objective = (p) => {
    const pt = label ? p : 1 - p;
    return -(label ? .25 : .75) * (1 - pt) ** 2 * Math.log(pt);
  };
  const max = objective(label ? .01 : .99);
  const x = (p) => 21 + (width - 38) * p;
  const y = (p) => height - 21 - (height - 34) * objective(p) / max;
  pen.strokeStyle = '#3b4b57';
  pen.beginPath(); pen.moveTo(x(0), 10); pen.lineTo(x(0), height - 20); pen.lineTo(x(1), height - 20); pen.stroke();
  pen.strokeStyle = '#61dfc6'; pen.lineWidth = 1.7;
  pen.beginPath();
  for (let i = 1; i <= 99; i++) {
    const p = i / 100;
    if (i === 1) pen.moveTo(x(p), y(p));
    else pen.lineTo(x(p), y(p));
  }
  pen.stroke();
  pen.fillStyle = '#ffc876'; pen.beginPath(); pen.arc(x(selected), y(selected), 4, 0, 2 * Math.PI); pen.fill();
  pen.fillStyle = '#a1b0bb'; pen.font = '10px ui-monospace, monospace'; pen.textAlign = 'center';
  for (const [p, value] of [[0, '0 · нет роста'], [.5, '0,5'], [1, '1 · рост']]) {
    pen.textAlign = p === 0 ? 'left' : p === 1 ? 'right' : 'center';
    pen.fillText(value, x(p), height - 5);
  }
}

function render() {
  const data = candles();
  const first = data[state.end - windowSize + 1];
  const current = data[state.end];
  const next = data[state.end + 1];
  const close = current[rowIndex.close];
  const nextClose = next[rowIndex.close];
  const rise = nextClose > close;
  const flat = nextClose === close;
  const prob = current[rowIndex.lstm];
  const rf = current[rowIndex.rf];
  const signal = (prob > .5 ? 1 : 0) === rf ? rf : 2;
  markChoices('assets', state.asset);
  markChoices('stages', state.stage);
  for (const [i, node] of Array.from($('split').children).entries()) node.classList.toggle('active', i === state.stage);
  $('instrument').textContent = state.asset;
  $('window-date').textContent = `${formatDate(first)} → ${formatDate(current)} · UTC+5`;
  $('position').max = String(data.length - 2);
  $('position').value = String(state.end);
  $('position').setAttribute('aria-valuetext', `Свеча 60 закрывается в ${time.format((current[0] + 900) * 1000)}`);
  $('window-index').textContent = `${state.end - windowSize + 2} / ${data.length - windowSize}`;
  $('prev').disabled = state.end <= windowSize - 1;
  $('next').disabled = state.end >= data.length - 2;
  $('last-close').textContent = price(close);
  $('next-close').textContent = price(nextClose);
  $('actual-label').textContent = rise ? 'Цена выросла' : flat ? 'Цена не изменилась' : 'Цена снизилась';
  $('actual-tag').textContent = `Метка ${Number(rise)}`;
  $('actual-tag').className = `pill ${rise ? 'up' : flat ? '' : 'down'}`;
  const change = (nextClose / close - 1) * 100;
  $('price-change').textContent = `${change > 0 ? '+' : ''}${decimal(change, 4)}% между закрытиями`;
  $('lstm').textContent = decimal(prob, 4);
  $('rf').textContent = rf ? '↑ Рост' : '↓ Нет роста';
  $('ensemble').textContent = ['SELL · продажа', 'BUY · покупка', 'HOLD · пропуск'][signal];
  $('ensemble').className = signal === 0 ? 'down' : signal === 1 ? 'up' : '';
  $('stage-note').textContent = stageNotes[state.stage];
  $('chart-summary').textContent = `60 входных свечей с ${formatDate(first)}. Последняя закрылась по ${price(close)}. Следующая закрылась по ${price(nextClose)}. Правильная метка ${Number(rise)}.`;
  updateFeatureTable('feature-rows', primary, current);
  updateFeatureTable('extra-features', features.filter((entry) => !primary.includes(entry)), current);
  $('probability').value = String(prob);
  updateLoss();
  state.hover = null;
  $('tooltip').hidden = true;
  draw();
}

function draw() {
  if (!ctx) return;
  const {width: w, height: h} = chart.getBoundingClientRect();
  if (!w || !h) return;
  const scale = window.devicePixelRatio || 1;
  chart.width = Math.round(w * scale);
  chart.height = Math.round(h * scale);
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  const compact = w < 515;
  const left = 10, right = w - (compact ? 51 : 76);
  const top = 34, priceBottom = h - 71, volumeBottom = h - 29;
  const start = state.end - windowSize + 1;
  const data = candles();
  const context = compact ? 5 : 11;
  const visibleStart = start - context;
  const slots = context + windowSize + 1 + (compact ? 3 : 6);
  const dx = (right - left) / slots;
  const x = (i) => left + (i - visibleStart + .5) * dx;
  const known = data.slice(Math.max(0, visibleStart), state.end + 2);
  const emaIndex = features.indexOf('ema20') + 1;
  const showEma = $('ema').checked;
  const low = Math.min(...known.map((bar) => showEma ? Math.min(bar[rowIndex.low], bar[emaIndex]) : bar[rowIndex.low]));
  const high = Math.max(...known.map((bar) => showEma ? Math.max(bar[rowIndex.high], bar[emaIndex]) : bar[rowIndex.high]));
  const gap = (high - low || high * .001) * .085;
  const max = high + gap, min = low - gap;
  const y = (n) => priceBottom - (n - min) / (max - min) * (priceBottom - top);
  const peakVolume = Math.max(1, ...known.map((row) => row[rowIndex.volume]));
  const windowX = x(start) - dx / 2;
  const targetX = x(state.end + 1) - dx / 2;
  ctx.fillStyle = '#10171e'; ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = '#122924'; ctx.fillRect(windowX, 24, targetX - windowX, volumeBottom - 24);
  ctx.fillStyle = '#392e22'; ctx.fillRect(targetX, 24, dx, volumeBottom - 24);
  ctx.font = '10px ui-monospace, monospace';
  ctx.textBaseline = 'middle';
  const line = (x1, y1, x2, y2, color, dash = []) => {
    ctx.beginPath(); ctx.setLineDash(dash); ctx.strokeStyle = color;
    ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke(); ctx.setLineDash([]);
  };
  for (let i = 0; i <= 4; i++) {
    const yy = top + (priceBottom - top) * i / 4;
    line(left, yy, right, yy, '#293842');
    ctx.fillStyle = '#a1b0bb'; ctx.fillText(price(max - (max - min) * i / 4), right + 5, yy);
  }
  line(left, volumeBottom, right, volumeBottom, '#33424f');
  line(windowX, 24, windowX, volumeBottom, '#5fbba9', [4, 4]);
  line(targetX, 24, targetX, volumeBottom, '#efb668', [4, 4]);
  ctx.fillStyle = '#80dfca'; ctx.fillText(compact ? '60 свечей' : 'Входное окно · 60 свечей', windowX + 5, 13);
  ctx.fillStyle = '#ffc876'; ctx.textAlign = 'right'; ctx.fillText(compact ? 't+1' : 'Следующая свеча →', targetX - 3, 13); ctx.textAlign = 'left';
  for (let i = Math.max(0, visibleStart); i <= state.end + 1; i++) {
    const bar = data[i];
    const center = x(i), body = Math.max(1.4, dx * .60);
    const [open, high, low, close] = bar.slice(1, 5);
    const color = i === state.end + 1 ? '#ffc876' : close >= open ? '#61dfc6' : '#f68d98';
    ctx.globalAlpha = i < start ? .35 : 1;
    line(center, y(high), center, y(low), color);
    ctx.fillStyle = color;
    ctx.fillRect(center - body / 2, Math.min(y(open), y(close)), body, Math.max(1, Math.abs(y(close) - y(open))));
    ctx.globalAlpha *= .34;
    const volume = bar[rowIndex.volume] / peakVolume * 29;
    ctx.fillRect(center - body / 2, volumeBottom - volume, body, volume);
    ctx.globalAlpha = 1;
  }
  if (showEma) {
    ctx.strokeStyle = '#9ea9fb'; ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = start; i <= state.end; i++) {
      if (i === start) ctx.moveTo(x(i), y(data[i][emaIndex]));
      else ctx.lineTo(x(i), y(data[i][emaIndex]));
    }
    ctx.stroke();
    ctx.lineWidth = 1;
  }
  const marks = compact ? [start, start + 30, state.end + 1] : [start, start + 15, start + 30, start + 45, state.end + 1];
  for (const i of marks) {
    ctx.fillStyle = i === state.end + 1 ? '#ffc876' : '#a1b0bb';
    ctx.textAlign = 'center'; ctx.fillText(time.format(data[i][0] * 1000), x(i), h - 13);
  }
  ctx.textAlign = 'left';
  if (state.hover != null) line(x(state.hover), top, x(state.hover), volumeBottom, '#93a4ac', [3, 3]);
  state.plot = {visibleStart, left, dx, right};
}

function stopPlaying() {
  if (state.timer !== null) window.clearInterval(state.timer);
  state.timer = null;
  $('play').textContent = '▶';
  $('play').setAttribute('aria-label', 'Воспроизвести');
  $('play').title = 'Воспроизвести';
}

function move(next) {
  state.end = Math.max(windowSize - 1, Math.min(candles().length - 2, next));
  render();
  if (state.end === candles().length - 2) stopPlaying();
}

choices('assets', Object.keys(symbols).map((sym) => [sym, sym.replace('USDT', '')]), (value) => {
  stopPlaying(); state.asset = value; move(state.end);
});
choices('stages', stages.map((name, index) => [index, name]), (value) => {
  stopPlaying(); state.stage = value; move(state.end);
});
$('position').addEventListener('input', (e) => { stopPlaying(); move(Number(e.currentTarget.value)); });
$('probability').addEventListener('input', updateLoss);
$('ema').addEventListener('change', draw);
$('prev').addEventListener('click', () => { stopPlaying(); move(state.end - 1); });
$('next').addEventListener('click', () => { stopPlaying(); move(state.end + 1); });
$('play').addEventListener('click', () => {
  if (state.timer !== null) { stopPlaying(); return; }
  if (state.end === candles().length - 2) move(windowSize - 1);
  state.timer = window.setInterval(() => move(state.end + 1), 650);
  $('play').textContent = 'Ⅱ';
  $('play').setAttribute('aria-label', 'Пауза');
  $('play').title = 'Пауза';
});
document.addEventListener('visibilitychange', () => { if (document.hidden) stopPlaying(); });
chart.addEventListener('pointermove', (event) => {
  const plot = state.plot;
  if (!plot) return;
  const bounds = chart.getBoundingClientRect();
  const mouseX = event.clientX - bounds.left;
  const mouseY = event.clientY - bounds.top;
  const index = plot.visibleStart + Math.floor((mouseX - plot.left) / plot.dx);
  const row = candles()[index];
  if (!row || index > state.end + 1 || mouseX < plot.left || mouseX > plot.right) {
    if (state.hover != null) { state.hover = null; draw(); }
    $('tooltip').hidden = true;
    return;
  }
  if (state.hover !== index) { state.hover = index; draw(); }
  const role = index === state.end + 1 ? 'Следующая свеча · метка' : index > state.end - windowSize ? `Входная свеча №${index - state.end + windowSize}` : 'Свеча до окна';
  const tooltip = $('tooltip');
  tooltip.textContent = `${role}\n${formatDate(row)}\nОткр. ${price(row[1])} · Макс. ${price(row[2])}\nМин. ${price(row[3])} · Закр. ${price(row[4])}`;
  tooltip.hidden = false;
  tooltip.style.left = `${Math.max(4, Math.min(bounds.width - tooltip.offsetWidth - 5, mouseX + 10))}px`;
  tooltip.style.top = `${Math.max(3, Math.min(bounds.height - tooltip.offsetHeight - 5, mouseY + 10))}px`;
});
chart.addEventListener('pointerleave', () => { state.hover = null; $('tooltip').hidden = true; draw(); });
new ResizeObserver(draw).observe($('chart-wrap'));
new ResizeObserver(updateLoss).observe(lossChart);
render();
