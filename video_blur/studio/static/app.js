import { api, download, saveAs, upload } from './api.js';
import { RealtimeView } from './realtime.js';

const $ = id => document.getElementById(id);
const icon = id => '<svg aria-hidden="true"><use href="#' + id + '"/></svg>';
const video = $('video');
const still = $('exactFrame');
const fields = [...document.querySelectorAll('[data-setting]')];
const defaults = Object.fromEntries(fields.map(field => [
  field.dataset.setting, field.type === 'checkbox' ? field.checked : field.value,
]));
const state = {
  project: null, page: 'people', people: [], regions: [], nextRegion: 1,
  time: 0, zoom: 1, playing: false, overlays: true, processed: false,
  exact: false, playbackFailed: false, outputProxy: null,
  busy: false, job: null, drawing: false, drawingTime: 0,
};
let toastTimer, exactTimer, modalHandler, draft;

function settings() {
  return Object.fromEntries(fields.map(field => [
    field.dataset.setting,
    field.type === 'checkbox' ? field.checked : ['range', 'number'].includes(field.type)
      ? field.valueAsNumber : field.value,
  ]));
}

function validSettings() {
  for (const field of fields) {
    if (!field.checkValidity()) {
      const detail = field.closest('details');
      if (detail) detail.open = true;
      field.reportValidity();
      return false;
    }
  }
  return true;
}

function timecode(seconds, milliseconds = true) {
  const n = Math.max(0, Math.round(seconds * 1000));
  const minutes = String(Math.floor(n / 60000)).padStart(2, '0');
  const whole = String(Math.floor(n / 1000) % 60).padStart(2, '0');
  return minutes + ':' + whole + (milliseconds ? '.' + String(n % 1000).padStart(3, '0') : '');
}

function escape(text) {
  const node = document.createElement('span');
  node.textContent = text;
  return node.innerHTML;
}

function toast(message) {
  $('toast').textContent = message;
  $('toast').hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $('toast').hidden = true; }, 4500);
}

function status(message, busy = false) {
  $('statusText').textContent = message;
  $('statusDot').classList.toggle('busy', busy);
}

const duration = () => state.project?.duration || 0;
const fps = () => state.project?.fps || 1;
const frameNumber = () => Math.max(0, Math.min(
  (state.project?.total_frames || 1) - 1, Math.floor(state.time * fps() + 1e-5),
));
const endTime = region => region.end ?? duration();

function renderSide() {
  $('navCount').textContent = state.people.length;
  document.querySelectorAll('[data-page]').forEach(button => {
    const active = button.dataset.page === state.page;
    button.classList.toggle('active', active);
    if (active) button.setAttribute('aria-current', 'page');
    else button.removeAttribute('aria-current');
  });

  const side = $('sideContent');
  if (state.page === 'realtime') {
    realtime.render(side, icon);
    return;
  }

  if (state.page === 'people') {
    const selected = state.people.filter(person => person.selected).length;
    side.innerHTML = '<div class="side-heading"><div class="section-label">PESSOAS DETECTADAS</div>' +
      '<span class="tiny-count">' + state.people.length + '</span></div>';
    if (!state.people.length) {
      side.innerHTML += '<div class="empty-state">' + icon('users') +
        (state.project ? 'Use Analisar vídeo para encontrar pessoas.' : 'Abra um vídeo para detectar pessoas.') + '</div>';
    } else {
      side.innerHTML += state.people.map(person =>
        '<button class="person-card ' + (person.selected ? 'selected' : '') + '" data-person="' + person.id +
        '" aria-pressed="' + person.selected + '"><img class="person-thumb" alt="" loading="lazy" src="' +
        person.thumbnail + '"><span class="person-copy"><strong>Pessoa ' + person.id + '</strong><small>' +
        person.count + ' detecções</small></span><span class="check-square">' + icon('check') + '</span></button>'
      ).join('') + '<div class="selection-tools"><button class="text-btn" data-select="all">Marcar todos</button>' +
      '<button class="text-btn" data-select="none">Limpar</button></div><div class="side-hint">' +
      selected + ' de ' + state.people.length + ' pessoas selecionadas.</div>';
    }
  } else if (state.page === 'overview') {
    const info = state.project;
    side.innerHTML = '<div class="side-heading"><div class="section-label">INFORMAÇÕES</div></div>' +
      (info ? '<div class="side-box"><strong>Duração</strong>' + timecode(info.duration) +
        '</div><div class="side-box"><strong>Resolução</strong>' + info.width + ' × ' + info.height +
        '</div><div class="side-box"><strong>Seleção</strong>' +
        state.people.filter(person => person.selected).length + ' pessoas · ' + state.regions.length + ' regiões</div>' :
        '<div class="empty-state">' + icon('film') + 'Nenhum vídeo aberto.</div>');
    if (info?.output) {
      side.innerHTML += '<div class="side-box"><strong>Vídeo exportado</strong><div class="report-links">' +
        '<button class="btn small" data-action="review">Ver resultado</button><a class="btn small" href="media/' +
        info.id + '/download" download>Salvar MP4</a>' +
        (typeof window.showSaveFilePicker === 'function' ?
          '<button class="btn small" data-action="save-as">Salvar como…</button>' : '') + '</div></div>';
    }
  } else if (state.page === 'regions') {
    side.innerHTML = '<div class="side-heading"><div class="section-label">REGIÕES MANUAIS</div>' +
      '<span class="tiny-count">' + state.regions.length + '</span></div>' +
      (state.regions.length ? state.regions.map(region =>
        '<div class="side-box region-card"><span class="region-mark"></span><div><strong>Região ' +
        region.id + '</strong>' + timecode(region.start) + ' – ' +
        (region.end === null ? 'fim' : timecode(region.end)) + '</div>' +
        '<button class="icon-btn" data-edit-region="' + region.id + '" aria-label="Editar região">' + icon('clock') + '</button>' +
        '<button class="icon-btn" data-delete="' + region.id + '" aria-label="Excluir região">' + icon('trash') + '</button></div>'
      ).join('') : '<div class="empty-state">' + icon('box') + 'Desenhe uma caixa e defina o intervalo.</div>') +
      '<button class="btn small full" data-action="draw" ' + (state.project ? '' : 'disabled') + '>' +
      icon('plus') + 'Adicionar região</button>';
  } else {
    const report = state.project?.report;
    side.innerHTML = '<div class="side-heading"><div class="section-label">AUDITORIA</div></div>' +
      (report ? '<div class="side-box"><strong>' + report.count + ' suspeita(s)</strong>' +
        '<div class="report-links"><a class="btn small" target="_blank" rel="noopener" href="' + report.html +
        '">Abrir HTML</a><a class="btn small" href="' + report.csv + '" download>CSV</a>' +
        '<a class="btn small" href="' + report.zip + '" download>ZIP</a></div></div>' :
        '<div class="empty-state">' + icon('shield') +
        (state.project?.output ? 'Revise possíveis falhas de desfoque no resultado.' : 'Exporte um vídeo para gerar o relatório.') +
        '</div>') + '<button class="btn small full" data-action="audit" ' +
        (state.project?.output && !state.busy ? '' : 'disabled') + '>' + icon('scan') + 'Auditar saída</button>';
  }
}

function renderOverlay() {
  const layer = $('overlay');
  if (state.drawing) return;
  layer.replaceChildren();
  if (!state.project || !state.overlays || state.processed || state.page === 'realtime') return;
  const opts = settings();
  const frame = frameNumber();
  const boxes = state.people.filter(person =>
    opts.auto_detect && (!opts.selective || person.selected) && person.frame === frame
  ).map(person => ({ box: person.box, label: 'Pessoa ' + person.id }));
  for (const region of state.regions) {
    if (state.time >= region.start && state.time <= endTime(region)) {
      boxes.push({ box: region.box, label: 'Região ' + region.id, manual: true });
    }
  }
  for (const item of boxes) {
    const box = document.createElement('div');
    box.className = 'face-box' + (item.manual ? ' manual' : '');
    positionBox(box, item.box);
    const label = document.createElement('span');
    label.className = 'face-label';
    label.textContent = item.label;
    box.append(label);
    layer.append(box);
  }
}

function positionBox(element, [x, y, w, h]) {
  Object.assign(element.style, { left: x + '%', top: y + '%', width: w + '%', height: h + '%' });
}

function renderTimeline() {
  const length = duration();
  const safe = Math.max(length, .001);
  const step = Math.max(length > 60 ? 15 : length > 15 ? 5 : length > 5 ? 1 : .5, Math.ceil(length / 120));
  $('timelineInner').style.width = state.zoom * 100 + '%';
  $('zoomLabel').textContent = Math.round(state.zoom * 100) + '%';
  $('trackArea').style.setProperty('--grid-step', Math.min(100, step / safe * 100) + '%');

  const ticks = [];
  for (let t = 0; t < length && (t === 0 || t / length < .96); t += step) {
    ticks.push('<span class="tick" style="left:' + t / safe * 100 + '%">' + timecode(t, false) + '</span>');
  }
  $('ruler').innerHTML = ticks.join('');

  const select = settings().selective;
  const tracks = state.people.map(person => ({
    label: 'Pessoa ' + person.id, icon: 'users',
    clips: person.spans.map(([start, end]) => ({
      start, end, label: 'Pessoa ' + person.id, inactive: select && !person.selected,
    })),
  }));
  if (state.regions.length) tracks.unshift({
    label: 'Regiões manuais', icon: 'box',
    clips: state.regions.map(region => ({
      ...region, end: endTime(region), label: 'Região ' + region.id, manual: true,
    })),
  });

  $('trackLabels').innerHTML = '<div class="ruler-label">TEMPO</div>' + tracks.map(track =>
    '<div class="track-name">' + icon(track.icon) + track.label + '</div>'
  ).join('');
  $('tracks').innerHTML = tracks.map(track => '<div class="track-row">' + track.clips.map(clip =>
    '<button class="clip ' + (clip.manual ? 'manual ' : '') + (clip.inactive ? 'inactive' : '') +
    '" data-seek="' + clip.start + '" ' + (clip.manual ? 'data-region="' + clip.id + '"' : '') +
    ' title="' + clip.label + ' · ' + timecode(clip.start) + ' – ' + timecode(clip.end) +
    '" style="left:' + clip.start / safe * 100 + '%;width:' + (clip.end - clip.start) / safe * 100 +
    '%">' + clip.label + '</button>').join('') + '</div>').join('');
  $('trackSummary').textContent = tracks.length + (tracks.length === 1 ? ' faixa' : ' faixas');
  renderTime();
}

function renderTime() {
  $('timeNow').textContent = timecode(state.time);
  $('timeTotal').textContent = timecode(duration());
  $('frameCounter').textContent = 'Frame ' + (state.project ? frameNumber() : '—');
  $('playhead').style.left = (duration() ? state.time / duration() * 100 : 0) + '%';
  renderOverlay();
}

function resizePreview() {
  const live = state.page === 'realtime';
  const width = live ? realtime.state.width : state.project?.width;
  const height = live ? realtime.state.height : state.project?.height;
  const ratio = width && height ? width / height : 16 / 9;
  const wrap = $('previewWrap').getBoundingClientRect();
  const fitted = Math.max(0, Math.min(wrap.width - 24, (wrap.height - 24) * ratio));
  $('stage').style.width = fitted + 'px';
  $('stage').style.height = fitted / ratio + 'px';
}

function renderStage() {
  const live = state.page === 'realtime';
  const hasMedia = live ? realtime.running : Boolean(state.project);
  $('workspace').classList.toggle('realtime', live);
  $('timelinePanel').hidden = live;
  $('transport').hidden = live;
  $('videoSettings').hidden = live;
  $('liveSettings').hidden = !live;
  $('inspectorTitle').textContent = live ? 'Configurações da câmera' : 'Configurações';
  $('resetSettings').hidden = live;
  $('analyzeBtn').hidden = live;
  $('sideHint').hidden = live;
  video.hidden = live || !hasMedia || state.exact;
  still.hidden = live || !hasMedia || !state.exact;
  $('liveFrame').hidden = !live || !hasMedia;
  $('emptyStage').hidden = hasMedia;
  $('emptyTitle').textContent = live ? 'Câmera em tempo real' : 'Abra um vídeo para começar';
  $('emptyHint').textContent = live ? 'Veja a captura com desfoque e grave a saída.' :
    'Analise rostos, marque regiões e exporte o vídeo com desfoque.';
  $('emptyAction').textContent = live ? 'Iniciar câmera' : 'Abrir vídeo';
  $('emptyAction').disabled = (live && realtime.active) || state.busy;
  $('stageTag').hidden = !hasMedia;
  $('stageTag').lastChild.textContent = live ? ' AO VIVO' : state.processed ? ' RESULTADO' : ' ORIGINAL';
  $('modeTag').hidden = !hasMedia || live || state.processed;
  $('toggleOverlay').hidden = live;
  $('modeTag').textContent = state.playbackFailed ? 'Prévia por quadros' : 'Marcadores de desfoque';
  $('previewSubtitle').textContent = live ? 'Câmera · desfoque aplicado' :
    state.processed ? 'Vídeo exportado com desfoque' : 'Vídeo original · regiões selecionadas';
  $('reviewOutput').hidden = live || !state.project?.output;
  $('reviewOutput').textContent = state.processed ? 'Ver original' : 'Ver resultado';
  $('proxyBtn').hidden = live || !state.playbackFailed;
  const width = live ? realtime.state.width : state.project?.width;
  const height = live ? realtime.state.height : state.project?.height;
  $('mediaInfo').textContent = width && height
    ? width + ' × ' + height + (live ? '' : ' · ' + Number(fps().toFixed(2)) + ' FPS') : '—';
  resizePreview();
}

function controls() {
  const unavailable = !state.project || state.busy;
  for (const id of ['analyzeBtn', 'exportBtn', 'drawRegion', 'addRegion', 'proxyBtn', 'reviewOutput']) {
    $(id).disabled = unavailable;
  }
  for (const id of ['prevFrame', 'nextFrame', 'jumpBtn', 'playBtn']) $(id).disabled = !state.project;
  $('openFile').disabled = state.busy;
  for (const field of fields) field.disabled = state.busy;
}

function renderAll() {
  renderSide();
  renderTimeline();
  renderStage();
  controls();
}

const realtime = new RealtimeView(() => {
  renderStage();
  renderSide();
  if (!state.busy && !state.drawing) {
    status(realtime.state.message || (realtime.running ? 'Câmera em execução.' : 'Tempo real'));
  }
}, error => toast(error.message));

function selectPage(page) {
  if (state.page !== page) {
    setPlaying(false);
    stopDraw();
  }
  state.page = page;
  realtime.setVisible(page === 'realtime');
  renderAll();
}

async function showExact() {
  if (!state.project || state.page === 'realtime') return;
  const url = 'media/' + state.project.id + '/frame?n=' + frameNumber() + (state.processed ? '&processed=1' : '');
  state.exact = true;
  still.src = url;
  renderStage();
  await still.decode();
}

function seek(seconds, exact = false) {
  if (!state.project || !Number.isFinite(seconds)) return;
  state.time = Math.min(duration(), Math.max(0, seconds));
  if (video.readyState) {
    video.currentTime = Math.min(video.duration || duration(), state.time);
  }
  clearTimeout(exactTimer);
  if (exact || state.playbackFailed || state.exact) {
    exactTimer = setTimeout(() => showExact().catch(() => {}), exact ? 0 : 85);
  }
  renderTime();
}

function setPlaying(on) {
  if (on && (!state.project || state.page === 'realtime')) return;
  if (on && state.playbackFailed) {
    toast('Prepare a reprodução deste formato ou navegue quadro a quadro.');
    return;
  }
  state.playing = on;
  $('playIcon').setAttribute('href', on ? '#pause' : '#play');
  $('playBtn').setAttribute('aria-label', on ? 'Pausar' : 'Reproduzir');
  if (on) {
    if (state.time >= duration()) seek(0);
    clearTimeout(exactTimer);
    state.exact = false;
    renderStage();
    video.play().catch(() => {
      setPlaying(false);
      toast('Não foi possível reproduzir o vídeo.');
    });
  } else {
    video.pause();
  }
}

function loadMedia() {
  setPlaying(false);
  clearTimeout(exactTimer);
  state.playbackFailed = false;
  state.exact = false;
  const info = state.project;
  const url = state.processed
    ? (state.outputProxy || info?.output)
    : (info?.preview || info?.source);
  if (url) video.src = url;
  else video.removeAttribute('src');
  video.load();
  renderStage();
}

function review(processed) {
  if (!state.project?.output || state.busy) return;
  state.processed = processed;
  loadMedia();
  renderTime();
}

video.addEventListener('loadedmetadata', () => seek(state.time));
video.addEventListener('timeupdate', () => {
  if (!state.playing) return;
  state.time = Math.min(duration(), video.currentTime);
  renderTime();
});
video.addEventListener('ended', () => {
  state.time = duration();
  setPlaying(false);
  renderTime();
});
video.addEventListener('error', () => {
  if (!state.project || !video.getAttribute('src')) return;
  state.playbackFailed = true;
  setPlaying(false);
  status('Use “Preparar reprodução” ou navegue pelos quadros.');
  showExact().catch(() => toast('Não foi possível mostrar o quadro.'));
});

function openModal(title, html, label, handler) {
  $('modalTitle').textContent = title;
  $('modalBody').innerHTML = html;
  $('modalConfirm').textContent = label;
  modalHandler = handler;
  $('modal').showModal();
}

$('modalForm').addEventListener('submit', event => {
  if (event.submitter?.value !== 'confirm') return;
  event.preventDefault();
  if (!$('modalForm').reportValidity()) return;
  try {
    if (modalHandler?.() !== false) $('modal').close('confirm');
  } catch (error) {
    toast(error.message);
  }
});
$('modal').addEventListener('close', () => { modalHandler = null; });

async function startDraw(manualFrame = null) {
  if (state.busy) return;
  if (state.page === 'realtime') {
    if (!realtime.running) return;
  } else {
    if (!state.project) return;
    setPlaying(false);
    if (state.processed) review(false);
    if (manualFrame !== null) {
      seek(Math.min(state.project.total_frames - 1, Math.max(0, manualFrame)) / fps());
    }
    clearTimeout(exactTimer);
    try {
      await showExact();
    } catch {
      toast('Não foi possível abrir o quadro para desenhar.');
      return;
    }
  }
  state.drawingTime = frameNumber() / fps();
  state.drawing = true;
  $('overlay').classList.add('draw');
  $('overlay').replaceChildren();
  status('Arraste para desenhar uma região · Esc para cancelar');
}

function stopDraw() {
  if (!state.drawing) return;
  state.drawing = false;
  draft = null;
  $('overlay').classList.remove('draw');
  renderOverlay();
}

function point(event) {
  const rect = $('overlay').getBoundingClientRect();
  return [
    Math.max(0, Math.min(100, (event.clientX - rect.left) / rect.width * 100)),
    Math.max(0, Math.min(100, (event.clientY - rect.top) / rect.height * 100)),
  ];
}

$('overlay').addEventListener('pointerdown', event => {
  if (!state.drawing || event.button !== 0) return;
  const element = document.createElement('div');
  element.className = 'face-box manual';
  $('overlay').replaceChildren(element);
  draft = { start: point(event), box: null, element };
  $('overlay').setPointerCapture(event.pointerId);
});
$('overlay').addEventListener('pointermove', event => {
  if (!draft) return;
  const [a, b] = draft.start;
  const [x, y] = point(event);
  draft.box = [Math.min(a, x), Math.min(b, y), Math.abs(x - a), Math.abs(y - b)];
  positionBox(draft.element, draft.box);
});
$('overlay').addEventListener('pointercancel', stopDraw);
$('overlay').addEventListener('pointerup', () => {
  const box = draft?.box;
  if (!box || box[2] < 1 || box[3] < 1) {
    draft = null;
    if (state.drawing) $('overlay').replaceChildren();
    return;
  }
  stopDraw();
  if (state.page === 'realtime') {
    realtime.region(box);
    status('Região enviada para o rastreador.');
  } else {
    regionModal(box);
  }
});

function regionModal(box, existing = null) {
  const start = existing?.start ?? state.drawingTime;
  const end = existing?.end ?? Math.min(duration(), start + 10);
  const maximum = duration();
  openModal(existing ? 'Editar intervalo' : 'Adicionar região manual',
    '<p class="modal-note">O rastreador inicia na caixa desenhada no primeiro quadro do intervalo.</p>' +
    '<div class="modal-row"><label class="field">Início (s)<input id="regionStart" type="number" min="0" max="' +
    maximum + '" value="' + start + '" step="any" required></label>' +
    '<label class="field">Fim (s)<input id="regionEnd" type="number" min="0" max="' + maximum +
    '" value="' + end + '" step="any"></label></div>' +
    '<label class="switch-row">Rastrear até o fim do vídeo<input id="regionUnbounded" type="checkbox" ' +
    (existing?.end === null ? 'checked' : '') + '><span class="switch"></span></label>',
    'Salvar região', () => {
      const a = $('regionStart').valueAsNumber;
      const b = $('regionUnbounded').checked ? null : $('regionEnd').valueAsNumber;
      if (b !== null && (!Number.isFinite(b) || b < a)) {
        toast('Escolha um fim igual ou posterior ao início.');
        return false;
      }
      if (existing) Object.assign(existing, { start: a, end: b });
      else state.regions.push({ id: state.nextRegion++, start: a, end: b, box });
      state.page = 'regions';
      seek(a, true);
      renderAll();
      status('Região manual atualizada.');
    });
  const toggle = () => { $('regionEnd').disabled = $('regionUnbounded').checked; };
  $('regionUnbounded').onchange = toggle;
  toggle();
}

function setBusy(busy, cancellable = true) {
  state.busy = busy;
  $('jobProgress').hidden = !busy;
  $('cancelJob').hidden = !cancellable;
  $('cancelJob').disabled = !state.job;
  controls();
  renderSide();
}

function adoptProject(project) {
  state.project = project;
  state.people = project?.people || [];
  state.regions = [];
  state.nextRegion = 1;
  state.zoom = 1;
  state.time = 0;
  state.processed = false;
  state.outputProxy = null;
  $('projectName').textContent = project?.name || 'Sem vídeo aberto';
  loadMedia();
  renderAll();
}

const verbs = { analyze: 'Analisando', export: 'Exportando', audit: 'Auditando', preview: 'Preparando reprodução' };

async function watch(job, save = false) {
  state.job = job;
  while (job.state === 'running' || job.state === 'cancelling') {
    $('cancelJob').disabled = job.state === 'cancelling';
    $('progressBar').value = job.progress;
    status(job.state === 'cancelling' ? 'Interrompendo…' :
      (job.message || verbs[job.kind]) + ' · ' + Math.round(job.progress) + '%', true);
    await new Promise(resolve => setTimeout(resolve, 200));
    job = await api('api/jobs/' + job.id);
    state.job = job;
  }
  if (job.state === 'cancelled') {
    status(job.message);
    return;
  }
  if (job.state === 'error') throw new Error(job.message);
  const result = job.result;
  if (job.kind === 'analyze') {
    state.people = result.people;
    if (state.page !== 'realtime') state.page = 'people';
    status(result.people.length + ' pessoa(s) encontrada(s)' + (result.complete ? '.' : ' · limite de detecções atingido.'));
  } else if (job.kind === 'export') {
    Object.assign(state.project, result, { report: null });
    state.outputProxy = null;
    state.processed = true;
    loadMedia();
    status('Exportação concluída. Você está vendo o resultado.');
    if (save) download('media/' + state.project.id + '/download', result.output_name);
  } else if (job.kind === 'audit') {
    state.project.report = result;
    if (state.page !== 'realtime') state.page = 'audit';
    status('Auditoria concluída · ' + result.count + ' suspeita(s).');
  } else {
    if (state.processed) state.outputProxy = result.url;
    else state.project.preview = result.url;
    loadMedia();
    status('Prévia pronta.');
  }
  renderAll();
}

async function runJob(kind, options = {}) {
  if (!state.project || state.busy) return;
  setPlaying(false);
  stopDraw();
  setBusy(true);
  $('progressBar').value = 0;
  status(verbs[kind] + '…', true);
  try {
    const job = await api('api/jobs', { project: state.project.id, kind, options });
    await watch(job, kind === 'export');
  } catch (error) {
    status(error.message);
    toast(error.message);
  } finally {
    state.job = null;
    setBusy(false);
  }
}

function exportModal() {
  if (!state.project || state.busy || !validSettings()) return;
  const config = settings();
  const stem = state.project.name.replace(/\.[^.]+$/, '');
  openModal('Exportar vídeo',
    '<div class="side-box"><strong>Encoder: ' + escape(config.encoder) + '</strong>Preset: ' +
    escape(config.encoder_preset) + ' · CRF ' + config.crf + ' · ' +
    (config.chunked ? 'Processamento em partes' : 'Processamento sequencial') + '</div>' +
    '<label class="field">Nome de saída<input id="outputName" maxlength="160" required></label>',
    'Exportar e salvar', () => runJob('export', {
      settings: config, name: $('outputName').value, regions: state.regions,
      people: state.people.filter(person => person.selected).map(person => person.id),
    }));
  $('outputName').value = stem.slice(0, 140) + '_anonimizado.mp4';
}

function auditModal() {
  if (!state.project?.output || state.busy) return;
  openModal('Auditar vídeo exportado',
    '<label class="field">Modo<select id="auditMode"><option value="pair">Comparar original e resultado</option>' +
    '<option value="processed">Procurar rostos no resultado</option></select></label>' +
    '<div class="modal-row"><label class="field">Analisar a cada N frames<input id="auditEvery" type="number" min="1" max="1000" value="1" required></label>' +
    '<label class="field">Lado máximo (px)<input id="auditSide" type="number" min="64" max="4096" value="960" required></label></div>' +
    '<div class="modal-row"><label class="field">Confiança<input id="auditConfidence" type="number" min=".01" max=".99" step=".01" value=".25" required></label>' +
    '<label class="field">Limite de suspeitas<input id="auditMax" type="number" min="1" max="2000" value="300" required></label></div>',
    'Auditar', () => runJob('audit', {
      processed_only: $('auditMode').value === 'processed', every: $('auditEvery').valueAsNumber,
      detect_max_side: $('auditSide').valueAsNumber, confidence: $('auditConfidence').valueAsNumber,
      max_findings: $('auditMax').valueAsNumber,
    }));
}

$('sideContent').addEventListener('click', async event => {
  const button = event.target.closest('button');
  if (!button) return;
  const data = button.dataset;
  if (data.action === 'camera-start') realtime.start();
  else if (data.action === 'camera-stop') realtime.stop();
  else if (data.action === 'camera-clear') realtime.region(null);
  else if (state.busy) return;
  else if (data.person) {
    const person = state.people.find(item => item.id === Number(data.person));
    person.selected = !person.selected;
    seek(person.frame / fps(), true);
    renderAll();
  } else if (data.select) {
    for (const person of state.people) person.selected = data.select === 'all';
    renderAll();
  } else if (data.delete) {
    state.regions = state.regions.filter(region => region.id !== Number(data.delete));
    renderAll();
  } else if (data.editRegion) {
    const region = state.regions.find(item => item.id === Number(data.editRegion));
    regionModal(region.box, region);
  } else if (data.action === 'draw') startDraw();
  else if (data.action === 'audit') auditModal();
  else if (data.action === 'review') review(true);
  else if (data.action === 'save-as') {
    try {
      await saveAs('media/' + state.project.id + '/download', state.project.output_name);
      toast('MP4 salvo.');
    } catch (error) {
      if (error.name !== 'AbortError') toast(error.message);
    }
  }
});

document.querySelectorAll('[data-page]').forEach(element => {
  element.onclick = () => selectPage(element.dataset.page);
});

let draggingTimeline = false;
function timelineSeek(event) {
  const rect = $('trackArea').getBoundingClientRect();
  seek((event.clientX - rect.left) / rect.width * duration());
}
$('trackArea').addEventListener('pointerdown', event => {
  if (event.target.closest('button') || event.button !== 0) return;
  setPlaying(false);
  draggingTimeline = true;
  $('trackArea').setPointerCapture(event.pointerId);
  timelineSeek(event);
});
$('trackArea').addEventListener('pointermove', event => { if (draggingTimeline) timelineSeek(event); });
for (const type of ['pointerup', 'pointercancel']) {
  $('trackArea').addEventListener(type, () => { draggingTimeline = false; });
}
$('tracks').addEventListener('click', event => {
  const button = event.target.closest('[data-seek]');
  if (!button) return;
  setPlaying(false);
  seek(Number(button.dataset.seek));
  if (button.dataset.region && !state.busy) {
    const region = state.regions.find(item => item.id === Number(button.dataset.region));
    regionModal(region.box, region);
  }
});
$('zoomIn').onclick = () => { state.zoom = Math.min(4, state.zoom + .25); renderTimeline(); };
$('zoomOut').onclick = () => { state.zoom = Math.max(1, state.zoom - .25); renderTimeline(); };

$('playBtn').onclick = () => setPlaying(!state.playing);
function stepFrame(delta) {
  setPlaying(false);
  seek(Math.max(0, Math.min(state.project.total_frames - 1, frameNumber() + delta)) / fps(), true);
}
$('prevFrame').onclick = () => stepFrame(-1);
$('nextFrame').onclick = () => stepFrame(1);
$('jumpBtn').onclick = () => openModal('Ir para tempo',
  '<label class="field">Tempo em segundos<input id="jumpTime" type="number" min="0" max="' +
  duration() + '" step="any" value="' + state.time.toFixed(3) + '" required></label>',
  'Ir', () => { setPlaying(false); seek($('jumpTime').valueAsNumber, true); });
$('toggleOverlay').onclick = () => {
  state.overlays = !state.overlays;
  $('toggleOverlay').classList.toggle('active', state.overlays);
  $('toggleOverlay').setAttribute('aria-pressed', String(state.overlays));
  renderOverlay();
};
$('fullscreen').onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await $('previewWrap').requestFullscreen();
  } catch {
    toast('Tela cheia indisponível.');
  }
};
$('addRegion').onclick = () => startDraw();
$('drawRegion').onclick = () => {
  const input = fields.find(field => field.dataset.setting === 'manual_frame');
  if (input.reportValidity()) startDraw(input.valueAsNumber);
};
$('openFile').onclick = () => $('fileInput').click();
$('emptyAction').onclick = () => state.page === 'realtime' ? realtime.start() : $('fileInput').click();
$('reviewOutput').onclick = () => review(!state.processed);
$('proxyBtn').onclick = () => runJob('preview', { processed: state.processed });
$('analyzeBtn').onclick = () => { if (validSettings()) runJob('analyze', settings()); };
$('exportBtn').onclick = exportModal;
$('cancelJob').onclick = async () => {
  if (!state.job) return;
  $('cancelJob').disabled = true;
  try {
    await api('api/jobs/cancel', { id: state.job.id });
  } catch (error) {
    toast(error.message);
  }
};
$('fileInput').onchange = async () => {
  const file = $('fileInput').files[0];
  $('fileInput').value = '';
  if (!file || state.busy) return;
  setPlaying(false);
  stopDraw();
  setBusy(true, false);
  $('progressBar').value = 0;
  status('Abrindo vídeo…', true);
  try {
    const project = await upload(file, value => { $('progressBar').value = value; });
    selectPage('people');
    adoptProject(project);
    status('Vídeo aberto.');
  } catch (error) {
    status(error.message);
    toast(error.message);
  } finally {
    setBusy(false);
  }
};

function renderInputs() {
  const value = Number($('confidence').value);
  $('confidenceOut').textContent = value.toFixed(2);
  $('confidence').style.setProperty('--range-fill', value * 100 + '%');
}
for (const field of fields) field.oninput = () => { renderInputs(); renderTimeline(); };
$('resetSettings').onclick = () => {
  for (const field of fields) {
    const value = defaults[field.dataset.setting];
    if (field.type === 'checkbox') field.checked = value;
    else field.value = value;
  }
  renderInputs();
  renderAll();
};
$('shutdownBtn').onclick = () => openModal('Encerrar Obscurava',
  '<p class="modal-note">Salve os vídeos e relatórios que quiser guardar antes de encerrar a sessão.</p>',
  'Encerrar', async () => {
    try {
      await api('api/shutdown', {});
      setPlaying(false);
      realtime.setVisible(false);
      setBusy(true, false);
      status('Obscurava encerrado. Você pode fechar esta aba.');
    } catch (error) {
      toast(error.message);
    }
  });

function splitter(id, side) {
  const element = $(id);
  const panel = document.querySelector(side === 'left' ? '.sidebar' : '.inspector');
  const clamp = value => Math.min(390, Math.max(170, value));
  const set = width => document.documentElement.style.setProperty('--' + side, clamp(width) + 'px');
  let start = null;
  element.addEventListener('pointerdown', event => {
    if (event.button !== 0) return;
    start = { x: event.clientX, width: panel.getBoundingClientRect().width };
    element.classList.add('dragging');
    element.setPointerCapture(event.pointerId);
  });
  element.addEventListener('pointermove', event => {
    if (start) set(start.width + (event.clientX - start.x) * (side === 'left' ? 1 : -1));
  });
  for (const type of ['pointerup', 'pointercancel']) {
    element.addEventListener(type, () => { start = null; element.classList.remove('dragging'); });
  }
  element.addEventListener('keydown', event => {
    if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
    event.preventDefault();
    const direction = (event.key === 'ArrowRight' ? 1 : -1) * (side === 'left' ? 1 : -1);
    set(panel.getBoundingClientRect().width + direction * 10);
  });
}

document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && state.drawing) { stopDraw(); status('Pronto'); return; }
  if (event.target.closest('button,input,select,textarea,summary,dialog,[contenteditable]') || $('modal').open) return;
  if (state.page === 'realtime') {
    if (event.key.toLowerCase() === 's') startDraw();
    if (event.key.toLowerCase() === 'c') realtime.region(null);
    if (event.key.toLowerCase() === 'q') realtime.stop();
  } else if (state.project) {
    if (event.code === 'Space') { event.preventDefault(); setPlaying(!state.playing); }
    if (event.key === 'ArrowLeft') stepFrame(-1);
    if (event.key === 'ArrowRight') stepFrame(1);
  }
});

splitter('leftSplitter', 'left');
splitter('rightSplitter', 'right');
new ResizeObserver(resizePreview).observe($('previewWrap'));
renderInputs();
renderAll();
try {
  const meta = await api('api/state');
  if (meta.similarity) {
    defaults.identity_threshold = meta.similarity;
    fields.find(field => field.dataset.setting === 'identity_threshold').value = meta.similarity;
  }
  if (meta.project) adoptProject(meta.project);
  if (meta.job) {
    setBusy(true);
    try { await watch(meta.job); } finally { state.job = null; setBusy(false); }
  }
} catch (error) {
  status(error.message);
}
