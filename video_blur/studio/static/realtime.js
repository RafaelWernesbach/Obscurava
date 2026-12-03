import { api } from './api.js';

const activeStates = ['starting', 'running', 'stopping'];
const labels = {
  starting: 'Abrindo câmera…', running: 'Câmera em execução',
  stopping: 'Encerrando captura…', stopped: 'Câmera desligada', error: 'Falha durante a captura',
};

export class RealtimeView {
  constructor(onChange, onError) {
    this.onChange = onChange;
    this.onError = onError;
    this.state = { state: 'stopped' };
    this.visible = false;
    this.timer = null;
    this.revision = 0;
    this.image = document.getElementById('liveFrame');
    this.fields = [...document.querySelectorAll('[data-camera]')];
  }

  get active() { return activeStates.includes(this.state.state) || this.state.recording?.state === 'validating'; }
  get running() { return this.state.state === 'running'; }

  setVisible(visible) {
    this.visible = visible;
    this.revision++;
    if (!visible) {
      clearTimeout(this.timer);
      this.image.removeAttribute('src');
      this.image.hidden = true;
    } else {
      this.poll();
    }
  }

  update(state) {
    const changed = JSON.stringify(this.state) !== JSON.stringify(state);
    this.state = state;
    for (const field of this.fields) field.disabled = this.active;
    if (!this.visible) return;
    if (this.running && !this.image.getAttribute('src')) {
      this.image.src = 'api/live/stream?t=' + Date.now();
    }
    if (!this.running) this.image.removeAttribute('src');
    this.image.hidden = !this.running;
    if (changed) this.onChange();
  }

  async poll() {
    clearTimeout(this.timer);
    if (!this.visible) return;
    const revision = ++this.revision;
    try {
      const state = await api('api/live');
      if (revision === this.revision) this.update(state);
    } catch (error) {
      if (revision === this.revision) this.onError(error);
    } finally {
      if (revision === this.revision && this.visible && this.active) this.timer = setTimeout(() => this.poll(), 350);
    }
  }

  async start() {
    if (this.active || this.fields.some(field => !field.reportValidity())) return;
    const options = Object.fromEntries(this.fields.map(field => [
      field.dataset.camera,
      field.type === 'checkbox' ? field.checked : field.type === 'number' ? field.valueAsNumber : field.value,
    ]));
    clearTimeout(this.timer);
    const revision = ++this.revision;
    this.update({ ...this.state, state: 'starting', message: '', phase: 'initialization', recording: undefined });
    try {
      const state = await api('api/live/start', options);
      if (revision === this.revision) {
        this.update(state);
        this.poll();
      }
    } catch (error) {
      if (revision === this.revision) {
        this.onError(error);
        this.poll();
      }
    }
  }

  async stop() {
    if (!this.active) return;
    clearTimeout(this.timer);
    const revision = ++this.revision;
    try {
      await api('api/live/stop', {});
      if (revision === this.revision) this.poll();
    } catch (error) {
      if (revision === this.revision) {
        this.onError(error);
        this.poll();
      }
    }
  }

  async region(box) {
    if (!this.running) return;
    try {
      await api('api/live/region', { box });
    } catch (error) {
      this.onError(error);
    }
  }

  render(container, icon) {
    const { state, recording, recordings = [], message, phase } = this.state;
    const label = state === 'error' && phase !== 'capture' ? 'Falha ao iniciar a câmera' : labels[state];
    const validating = recording?.state === 'validating';
    const recordingLabels = {
      pending: 'Aguardando gravação', recording: 'Gravação em andamento',
      finalized: 'Finalizando gravação', validating: 'Validando gravação…',
      complete: 'Gravação concluída', partial: 'Gravação parcial recuperada',
      invalid: 'Gravação inválida ou sem quadros', error: 'Falha ao finalizar a gravação',
      unavailable: 'Gravação não iniciada',
    };
    container.innerHTML = `
      <div class="side-heading"><div class="section-label">CÂMERA</div></div>
      <div class="camera-actions">
        <div class="side-box"><strong>${label}</strong><p class="camera-status"></p></div>
        <button class="btn primary" data-action="${this.active ? 'camera-stop' : 'camera-start'}"
          ${state === 'stopping' || validating ? 'disabled' : ''}>${icon(this.active ? 'close' : 'play')}
          ${validating ? 'Validando gravação…' : this.active ? 'Parar câmera' : 'Iniciar câmera'}</button>
        <button class="btn" data-action="draw" ${this.running ? '' : 'disabled'}>${icon('box')}Região manual</button>
        <button class="btn" data-action="camera-clear" ${this.running ? '' : 'disabled'}>${icon('trash')}Limpar região</button>
        ${recordingLabels[recording?.state] ? `<p class="recording-status"></p>` : ''}
        ${recordings.map((item, index) => `<a class="btn" href="${item.download}" download>${icon('export')}Salvar gravação ${index + 1} (${item.state === 'partial' ? 'parcial' : 'concluída'})</a>`).join('')}
        ${recordings.length ? '<p>As gravações ficam disponíveis até fechar o Studio. Salve os arquivos para mantê-los.</p>' : ''}
      </div>`;
    container.querySelector('.camera-status').textContent = message || (this.running ? 'Prévia com desfoque' : 'Escolha o índice e as opções de captura.');
    const recordingStatus = container.querySelector('.recording-status');
    if (recordingStatus) recordingStatus.textContent = recording.message || recordingLabels[recording.state];
  }
}
