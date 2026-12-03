import { api } from './api.js';

const activeStates = ['starting', 'running', 'stopping'];
const labels = {
  starting: 'Abrindo câmera…', running: 'Câmera em execução',
  stopping: 'Encerrando captura…', stopped: 'Câmera desligada', error: 'Falha ao abrir a câmera',
};

export class RealtimeView {
  constructor(onChange, onError) {
    this.onChange = onChange;
    this.onError = onError;
    this.state = { state: 'stopped' };
    this.visible = false;
    this.timer = null;
    this.image = document.getElementById('liveFrame');
    this.fields = [...document.querySelectorAll('[data-camera]')];
  }

  get active() { return activeStates.includes(this.state.state); }
  get running() { return this.state.state === 'running'; }

  setVisible(visible) {
    this.visible = visible;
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
    try {
      this.update(await api('api/live'));
    } catch (error) {
      this.onError(error);
    } finally {
      if (this.visible && this.active) this.timer = setTimeout(() => this.poll(), 350);
    }
  }

  async start() {
    if (this.active || this.fields.some(field => !field.reportValidity())) return;
    const options = Object.fromEntries(this.fields.map(field => [
      field.dataset.camera,
      field.type === 'checkbox' ? field.checked : field.type === 'number' ? field.valueAsNumber : field.value,
    ]));
    this.update({ state: 'starting' });
    try {
      this.update(await api('api/live/start', options));
      this.poll();
    } catch (error) {
      this.update({ state: 'error', message: error.message });
    }
  }

  async stop() {
    if (!this.active) return;
    try {
      await api('api/live/stop', {});
      this.poll();
    } catch (error) {
      this.onError(error);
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
    const { state, download, message, phase } = this.state;
    const label = state === 'error' && phase === 'initialization' ? 'Falha ao iniciar a c?mera' : labels[state];
    container.innerHTML = `
      <div class="side-heading"><div class="section-label">CÂMERA</div></div>
      <div class="camera-actions">
        <div class="side-box"><strong>${label}</strong><p class="camera-status"></p></div>
        <button class="btn primary" data-action="${this.active ? 'camera-stop' : 'camera-start'}"
          ${state === 'stopping' ? 'disabled' : ''}>${icon(this.active ? 'close' : 'play')}
          ${this.active ? 'Parar câmera' : 'Iniciar câmera'}</button>
        <button class="btn" data-action="draw" ${this.running ? '' : 'disabled'}>${icon('box')}Região manual</button>
        <button class="btn" data-action="camera-clear" ${this.running ? '' : 'disabled'}>${icon('trash')}Limpar região</button>
        ${download ? `<a class="btn" href="${download}" download>${icon('export')}Salvar gravação</a>` : ''}
      </div>`;
    container.querySelector('.camera-status').textContent = message || (this.running ? 'Prévia com desfoque' : 'Escolha o índice e as opções de captura.');
  }
}
