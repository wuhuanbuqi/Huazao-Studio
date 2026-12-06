(() => {
  const actions = {
    current: { label:'停止当前任务', icon:'<rect width="18" height="18" x="3" y="3" rx="2"/>' }, // Lucide Square
    remaining: { label:'停止后续任务', icon:'<path d="M11 5h9M11 9h9M11 13h9M3 17l4 4m0-4-4 4"/>' } // Lucide List X
  };
  const jobs = new Map();
  const buttons = new Map();
  const active = () => jobs.get('generation') || jobs.get('upscale') || jobs.get('training');
  function mount(container, kind, modes = ['current', 'remaining']) {
    const group = document.createElement('span');
    group.className = 'task-actions';
    for (const mode of modes) {
      const {label, icon} = actions[mode];
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'task-action task-' + mode;
      button.setAttribute('aria-label', label);
      button.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icon}</svg>`;
      button.onclick = async () => {
        const job = kind ? jobs.get(kind) : active();
        if (!job || button.disabled) return;
        job.pending = true;
        render();
        try { const result = await job.stop(mode); job.notice = result.message; }
        catch (error) { job.notice = error.message; window.alert(error.message); }
        finally { job.pending = false; render(); }
      };
      group.append(button);
      buttons.set(button, {kind, mode});
    }
    container.append(group);
    render();
  }
  function render() {
    for (const [button, {kind, mode}] of buttons) {
      const job = kind ? jobs.get(kind) : active();
      button.disabled = !job || !!job.pending || !!job.stopping || (mode === 'remaining' && !job.remaining);
      button.title = actions[mode].label + (mode === 'remaining' && !job?.remaining ? '（无后续任务）' : '');
    }
    const status = document.getElementById('backendStatusText');
    const job = active(), text = job?.phase || status?.dataset.backend;
    if (status && text && status.textContent !== text) status.textContent = text;
    if (status) status.title = job?.notice || '';
  }
  function update(kind, info) {
    if (info) {
      const job = jobs.get(kind) || {};
      if (job.phase !== info.phase || job.remaining !== info.remaining || job.stopping !== info.stopping) job.notice = '';
      jobs.set(kind, Object.assign(job, info));
    } else jobs.delete(kind);
    render();
  }
  async function stop(url, body = {}) {
    const response = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
    const data = await response.json();
    if (!data.success) throw Error(data.error || data.message || '停止失败');
    return data;
  }
  const phase = text => { document.getElementById('backendStatusText').dataset.backend = text; render(); };
  window.studioTasks = {mount, update, stop, phase};
  document.addEventListener('DOMContentLoaded', () => {
    mount(document.querySelector('.system-actions'), null);
    mount(document.getElementById('generationActions'), 'generation');
    async function monitorTraining() {
      try {
        const response = await fetch('/api/train/status', {cache:'no-store'});
        const {success, data} = await response.json();
        if (success) {
          const running = ['training', 'paused', 'stopping'].includes(data.state);
          update('training', running ? {
            phase: data.state === 'stopping' ? '正在停止训练…' : `${data.state === 'paused' ? '训练暂停' : '正在训练'}${data.current_task_name ? ' · ' + data.current_task_name : ''}`,
            stopping: data.state === 'stopping',
            remaining: !data.stop_remaining && data.queue_total > Math.max(1, data.queue_current),
            stop: mode => stop('/api/train/' + (mode === 'remaining' ? 'stop-remaining' : 'stop'))
          } : null);
        }
      } catch {} finally { setTimeout(monitorTraining, 1500); }
    }
    monitorTraining();
  });
})();
