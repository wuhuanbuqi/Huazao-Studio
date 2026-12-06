(() => {
  const nav = document.createElement('button');
  nav.type = 'button';
  nav.className = 'nav';
  nav.dataset.view = 'upscale';
  nav.setAttribute('aria-label', '放大');
  nav.innerHTML = '<span aria-hidden="true">◇</span><b>放大</b>';
  document.querySelector('[data-view="create"]').after(nav);

  const page = document.createElement('section');
  page.className = 'upscale-page content';
  page.hidden = true;
  page.innerHTML = `
    <form id="upForm" class="workspace">
      <section class="panel" aria-labelledby="upSettingsHeading">
        <div class="panel-inner">
          <div class="section-head">
            <h2 class="section-title" id="upSettingsHeading"><span class="section-icon" aria-hidden="true">☷</span> 放大参数</h2>
            <button type="button" class="outline" id="upRefresh">重新检测</button>
          </div>
          <fieldset class="parameter-list" id="upControls" aria-labelledby="upSettingsHeading">
            <div class="parameter-row">
              <div class="upscale-field-head"><label for="upFile">原图</label><span class="hint" id="upInputSize"></span></div>
              <div class="edit-upload" id="upStage">
                <img id="upInputImage" alt="原图预览" hidden>
                <label class="upscale-upload" for="upFile" title="选择或拖入图片"><span class="edit-upload-icon" aria-hidden="true">＋</span><span id="upFileLabel">点击选择图片</span></label>
                <input id="upFile" type="file" accept="image/png,image/jpeg,image/webp" aria-label="选择原图">
              </div>
            </div>
            <div class="parameter-row">
              <div class="upscale-label" id="upMethodLabel">放大方式</div>
              <div class="upscale-modes" aria-labelledby="upMethodLabel" role="radiogroup">
                <label><input type="radio" name="upMethod" value="ttp"><span class="size-btn">TTP 高清放大</span></label>
                <label><input type="radio" name="upMethod" value="model" checked><span class="size-btn active">模型放大</span></label>
                <label><input type="radio" name="upMethod" value="seedvr2"><span class="size-btn">SeedVR2.5 放大</span></label>
                <label><input type="radio" name="upMethod" value="ttp_qwen"><span class="size-btn">Qwen2.1 image放大</span></label>
              </div>
            </div>
            <div class="parameter-row"><label for="upModel">放大模型</label><select id="upModel" disabled><option value="">正在检测模型…</option></select></div>
            <div class="parameter-row"><label for="upResolution">输出尺寸</label><select id="upResolution" aria-describedby="upResolutionHint"><option value="2048">2K（长边 2048 px）</option><option value="4096">4K（长边 4096 px）</option></select><span id="upResolutionHint" class="hint" hidden>原图长边已达到或超过 4K。</span></div>
            <div class="parameter-list" id="upQwenControls" hidden>
              <div class="parameter-row"><label for="upPixels">输出长边（像素）</label><input id="upPixels" type="number" min="64" max="8192" step="1" value="2048"></div>
              <div class="upscale-choices">
                <div class="parameter-row"><label for="upTilesX">横向分块</label><input id="upTilesX" type="number" min="1" max="10" step="1" value="3"></div>
                <div class="parameter-row"><label for="upTilesY">纵向分块</label><input id="upTilesY" type="number" min="1" max="10" step="1" value="3"></div>
              </div>
              <div class="parameter-row"><div class="field-head"><label for="upPrompt">提示词</label><button type="button" class="prompt-icon" id="upOptimize">优化</button></div><textarea class="textarea" id="upPrompt" rows="4"></textarea></div>
            </div>
            <div class="parameter-list" id="upTtpControls" hidden>
              <div class="upscale-choices">
                <div class="parameter-row"><label for="upSampler">采样器</label><select id="upSampler" disabled></select></div>
                <div class="parameter-row"><label for="upScheduler">调度器</label><select id="upScheduler" disabled></select></div>
              </div>
              <div class="parameter-row">
                <div class="parameter-label"><label for="upDenoise">重绘幅度</label><output id="upDenoiseValue" for="upDenoise">0.40</output></div>
                <input id="upDenoise" type="range" min="0" max="1" step="0.01" value="0.40" disabled>
              </div>
            </div>
          </fieldset>
        </div>
      </section>
      <div class="stack upscale-result">
        <section class="panel preview-panel" aria-labelledby="upOutputHeading">
          <div class="preview-header"><h2 class="section-title" id="upOutputHeading"><span class="section-icon" aria-hidden="true">▧</span> 画面预览</h2></div>
          <div class="preview upscale-preview">
            <div id="upEmpty"><div class="preview-art" aria-hidden="true">✧</div><strong>暂无放大结果</strong></div>
            <div id="upCompare" class="upscale-compare" hidden>
              <img id="upCompareOriginal" alt="原图" draggable="false">
              <div id="upCompareResult" class="upscale-compare-result" hidden><img id="upOutput" alt="放大结果" draggable="false"></div>
              <div id="upCompareLine" class="upscale-compare-line" aria-hidden="true" hidden></div>
              <input id="upCompareSlider" type="range" min="0" max="100" value="50" aria-label="原图与放大结果的分割位置" hidden>
            </div>
          </div>
          <div class="preview-foot"><span class="hint" id="upOutputSize"></span><a id="upDownload" class="outline" hidden>保存 PNG</a></div>
        </section>
        <div><div class="task-run-row" id="upRun"><button class="generate" id="upStart" disabled>✦ &nbsp;开始放大</button></div><p id="upStatus" role="status"></p></div>
      </div>
    </form>`;
  document.querySelector('#training').before(page);
  const el = id => page.querySelector('#' + id);
  studioTasks.mount(el('upRun'), 'upscale', ['current']);
  const method = () => page.querySelector('[name="upMethod"]:checked').value;
  const prefs = {};
  const retryDelays = [3000, 8000, 15000];
  let options, detectionError = '', retryTimer, checking = false, busy = false, file, sourceURL, sourceEdge = 0, imageVersion = 0;

  function status(text, error = false) {
    el('upStatus').textContent = text;
    el('upStatus').classList.toggle('upscale-error', error);
  }
  function updateStart() {
    const entry = options?.[method()];
    const size = Number(el(method() === 'ttp_qwen' ? 'upPixels' : 'upResolution').value);
    el('upStart').disabled = busy || checking || !file || !entry || !!entry.error || !el('upModel').value || sourceEdge >= size || size > 8192 || !Number.isInteger(size);
  }
  function updateResolution() {
    const select = el('upResolution');
    for (const choice of select.options) choice.disabled = sourceEdge >= Number(choice.value);
    if (select.selectedOptions[0]?.disabled && sourceEdge < 4096) select.value = '4096';
    el('upResolutionHint').hidden = sourceEdge < 4096;
    updateStart();
  }
  function updateTtpControls(controls) {
    for (const [key, id] of [['sampler', 'upSampler'], ['scheduler', 'upScheduler']]) {
      const select = el(id), previous = select.value, choices = controls?.[key]?.choices || [];
      select.replaceChildren(...(choices.length ? choices.map(value => new Option(value, value)) : [new Option('暂无可选项', '')]));
      select.disabled = !choices.length;
      if (choices.length) select.value = choices.includes(previous) ? previous : controls[key].default;
    }
    const denoise = el('upDenoise');
    denoise.disabled = !controls;
    if (controls && !denoise.dataset.initialized) {
      denoise.value = controls.denoise;
      denoise.dataset.initialized = 'true';
      el('upDenoiseValue').value = Number(denoise.value).toFixed(2);
    }
  }
  function updateMethod() {
    const current = method(), entry = options?.[current];
    const models = entry && !entry.error ? entry.models : [];
    const placeholder = !options ? (checking ? '正在检测模型…' : '未连接放大服务') : entry?.error ? '模型不可用' : '未检测到模型';
    el('upModel').replaceChildren(...(models.length ? models.map(m => new Option(m, m)) : [new Option(placeholder, '')]));
    el('upModel').disabled = !models.length;
    const preferred = prefs[current] || entry?.default;
    if (models.includes(preferred)) el('upModel').value = preferred;
    el('upModel').title = el('upModel').value;
    page.querySelectorAll('[name="upMethod"]').forEach(input => input.nextElementSibling.classList.toggle('active', input.checked));
    el('upTtpControls').hidden = current !== 'ttp';
    el('upQwenControls').hidden = current !== 'ttp_qwen';
    el('upQwenControls').querySelectorAll('input, textarea, button').forEach(control => { control.disabled = current !== 'ttp_qwen'; });
    el('upResolution').parentElement.hidden = current === 'ttp_qwen';
    if (current === 'ttp_qwen' && entry?.prompt && !el('upPrompt').dataset.initialized) {
      el('upPrompt').value = entry.prompt;
      el('upPrompt').dataset.initialized = 'true';
    }
    if (checking) status('正在检测 ComfyUI 节点和本地模型…');
    else if (detectionError) status(detectionError, true);
    else if (entry) status(entry.error || '', !!entry.error);
    else if (options) status('当前工作台后端尚未提供此放大方式，请重启工作台。', true);
    updateStart();
  }
  async function api(path, init) {
    const reply = await fetch('/api/upscale/' + path, {cache:'no-store', ...init});
    if (reply.status === 404 && !reply.headers.get('Content-Type')?.includes('json')) {
      throw Object.assign(Error('当前工作台尚未加载放大功能，请在训练结束后重启工作台。'), {permanent: true});
    }
    const data = await reply.json();
    if (!reply.ok || !data.success) throw Error(data.error || '放大服务暂不可用');
    return data;
  }
  async function refresh(attempt = 0) {
    if (checking || busy) return;
    clearTimeout(retryTimer);
    checking = true;
    detectionError = '';
    el('upRefresh').disabled = true;
    updateMethod();
    try {
      const data = await api('options', {signal: AbortSignal.timeout(25000)});
      if (!data.resolutions) {
        throw Object.assign(Error('当前工作台尚未加载 2K / 4K 和 TTP 参数，请在训练结束后重启工作台。'), {permanent: true});
      }
      options = data.methods;
    } catch (error) {
      options = null;
      detectionError = error.name === 'TimeoutError' ? '模型检测超时' : error.message || '模型检测失败';
      if (!error.permanent && attempt < retryDelays.length) {
        detectionError += '，稍后自动重试。';
        retryTimer = setTimeout(() => refresh(attempt + 1), retryDelays[attempt]);
      }
    } finally {
      checking = false;
      el('upRefresh').disabled = false;
      updateTtpControls(options?.ttp?.controls);
      updateMethod();
    }
  }
  nav.addEventListener('click', () => {
    document.querySelectorAll('.nav[data-view]').forEach(button => button.classList.toggle('active', button === nav));
    document.querySelector('#app').style.display = 'none';
    document.querySelector('#training').style.display = 'none';
    document.querySelector('#crumb').textContent = '图片放大';
    page.hidden = false;
  });
  document.querySelectorAll('.nav[data-view]:not([data-view="upscale"])').forEach(button => {
    button.addEventListener('click', () => { page.hidden = true; });
  });
  el('upRefresh').addEventListener('click', () => refresh());
  page.querySelector('.upscale-modes').addEventListener('change', updateMethod);
  el('upModel').addEventListener('change', () => { el('upModel').title = prefs[method()] = el('upModel').value; updateStart(); });
  el('upResolution').addEventListener('change', updateResolution);
  el('upPixels').addEventListener('input', updateStart);
  el('upOptimize').addEventListener('click', async () => {
    const button = el('upOptimize'), text = el('upPrompt').value.trim();
    if (!text) { status('请输入提示词', true); return; }
    button.disabled = true;
    button.textContent = '优化中…';
    try {
      const response = await fetch('/api/glm/optimize', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({text, model:'qwen_edit', variation:Number(document.querySelector('#optimizationVariation').value)})});
      const data = await response.json();
      if (!response.ok || !data.success) throw Error(data.error || '优化失败');
      el('upPrompt').value = parseOptimizedPrompt(data.text);
      status('提示词优化完成');
    } catch (error) { status(error.message, true); }
    finally { button.disabled = false; button.textContent = '优化'; }
  });
  el('upDenoise').addEventListener('input', event => { el('upDenoiseValue').value = Number(event.target.value).toFixed(2); });

  const compare = el('upCompare'), compareSlider = el('upCompareSlider');
  const compareAfter = [el('upCompareResult'), el('upCompareLine'), compareSlider];
  const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
  let zoom = 1, zoomX = 0, zoomY = 0, pan;
  function renderZoom() {
    compare.style.setProperty('--zoom', zoom);
    compare.style.setProperty('--zoom-x', `${zoomX * 100}%`);
    compare.style.setProperty('--zoom-y', `${zoomY * 100}%`);
    compare.classList.toggle('is-zoomed', zoom > 1);
  }
  compare.addEventListener('wheel', event => {
    if (!event.deltaY || event.ctrlKey || event.metaKey || !event.cancelable) return;
    if (zoom === 1 && event.deltaY > 0) return;
    const {left, top, width, height} = compare.getBoundingClientRect();
    if (!width || !height) return;
    event.preventDefault();
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? height : 1;
    const next = clamp(zoom * Math.exp(-event.deltaY * unit * 0.002), 1, 8);
    const ratio = next / zoom;
    const x = clamp((event.clientX - left) / width, 0, 1);
    const y = clamp((event.clientY - top) / height, 0, 1);
    zoomX = clamp(x - (x - zoomX) * ratio, 1 - next, 0);
    zoomY = clamp(y - (y - zoomY) * ratio, 1 - next, 0);
    zoom = next;
    renderZoom();
  }, {passive: false});
  function updateSplit() {
    compare.style.setProperty('--split', `${compareSlider.value}%`);
    compareSlider.setAttribute('aria-valuetext', `原图 ${compareSlider.value}%，放大结果 ${100 - compareSlider.value}%`);
  }
  compareSlider.addEventListener('input', updateSplit);
  function followPointer(event) {
    if (pan || compareSlider.hidden || event.pointerType !== 'mouse') return;
    const {left, width} = compare.getBoundingClientRect();
    if (!width) return;
    compareSlider.value = Math.round(Math.min(100, Math.max(0, (event.clientX - left) / width * 100)));
    updateSplit();
  }
  compare.addEventListener('pointerenter', followPointer);
  function endPan(event) {
    if (pan?.id !== event.pointerId) return;
    const {id} = pan;
    pan = null;
    compare.classList.remove('is-panning');
    if (compare.hasPointerCapture(id)) compare.releasePointerCapture(id);
  }
  compare.addEventListener('pointerdown', event => {
    if (event.pointerType !== 'mouse' || event.button !== 1) return;
    event.preventDefault();
    if (zoom <= 1) return;
    compare.setPointerCapture(event.pointerId);
    pan = {id: event.pointerId, x: event.clientX, y: event.clientY};
    compare.classList.add('is-panning');
  });
  compare.addEventListener('auxclick', event => {
    if (event.button === 1) event.preventDefault();
  });
  compare.addEventListener('pointermove', event => {
    if (pan?.id !== event.pointerId) {
      followPointer(event);
      return;
    }
    if (!(event.buttons & 4)) {
      endPan(event);
      followPointer(event);
      return;
    }
    const {width, height} = compare.getBoundingClientRect();
    if (width && height) {
      zoomX = clamp(zoomX + (event.clientX - pan.x) / width, 1 - zoom, 0);
      zoomY = clamp(zoomY + (event.clientY - pan.y) / height, 1 - zoom, 0);
      renderZoom();
    }
    pan.x = event.clientX;
    pan.y = event.clientY;
  });
  for (const event of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    compare.addEventListener(event, endPan);
  }

  function clearResult() {
    for (const item of compareAfter) item.hidden = true;
    el('upDownload').hidden = true;
    el('upOutput').removeAttribute('src');
    el('upOutputSize').textContent = '';
    compareSlider.value = 50;
    updateSplit();
  }
  async function pick(chosen) {
    if (busy || !chosen) return;
    const version = ++imageVersion;
    if (!/\.(png|jpe?g|webp)$/i.test(chosen.name) || chosen.size > 20 * 1024 * 1024) {
      status('请选择不超过 20 MB 的 PNG、JPEG 或 WebP 图片', true);
      return;
    }
    const url = URL.createObjectURL(chosen), probe = new Image();
    probe.src = url;
    try { await probe.decode(); }
    catch { URL.revokeObjectURL(url); if (version === imageVersion) status('无法读取这张图片', true); return; }
    if (version !== imageVersion || busy) { URL.revokeObjectURL(url); return; }
    if (sourceURL) URL.revokeObjectURL(sourceURL);
    sourceURL = url;
    file = chosen;
    sourceEdge = Math.max(probe.naturalWidth, probe.naturalHeight);
    updateResolution();
    el('upInputImage').src = url;
    el('upInputImage').hidden = false;
    el('upStage').classList.add('has-image');
    el('upInputSize').textContent = `${probe.naturalWidth} × ${probe.naturalHeight}`;
    el('upFileLabel').textContent = '更换图片';
    clearResult();
    zoom = 1;
    zoomX = zoomY = 0;
    renderZoom();
    compare.style.setProperty('--image-ratio', probe.naturalWidth / probe.naturalHeight);
    el('upCompareOriginal').src = url;
    compare.hidden = false;
    el('upEmpty').hidden = true;
    updateMethod();
  }
  el('upFile').addEventListener('change', event => { pick(event.target.files[0]); event.target.value = ''; });
  el('upStage').addEventListener('dragover', event => event.preventDefault());
  el('upStage').addEventListener('drop', event => { event.preventDefault(); pick(event.dataTransfer.files[0]); });
  function encode(image) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result.split(',')[1]);
      reader.onerror = () => reject(Error('无法读取这张图片'));
      reader.readAsDataURL(image);
    });
  }
  el('upForm').addEventListener('submit', async event => {
    event.preventDefault();
    if (el('upStart').disabled) return;
    const selected = method(), model = el('upModel').value;
    const size = Number(el(selected === 'ttp_qwen' ? 'upPixels' : 'upResolution').value);
    const ttp = selected === 'ttp' ? {sampler:el('upSampler').value, scheduler:el('upScheduler').value, denoise:Number(el('upDenoise').value)} : {};
    const qwen = selected === 'ttp_qwen' ? {tiles_x:Number(el('upTilesX').value), tiles_y:Number(el('upTilesY').value), prompt:el('upPrompt').value} : {};
    if (!el('upForm').reportValidity()) return;
    busy = true;
    el('upControls').disabled = el('upFile').disabled = el('upRefresh').disabled = true;
    updateStart();
    clearResult();
    status('正在提交放大任务…');
    try {
      const image = await encode(file);
      const {prompt_id: id} = await api('start', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({method:selected, model, size, image, ...ttp, ...qwen})});
      const stop = () => studioTasks.stop('/api/upscale/cancel', {id});
      studioTasks.update('upscale', {phase: '等待 ComfyUI 执行', stop});
      for (;;) {
        const data = await api('status?id=' + encodeURIComponent(id));
        if (data.state === 'cancelled') { status('放大已停止'); break; }
        if (data.state === 'complete') {
          el('upDownload').href = '/api/upscale/download?id=' + encodeURIComponent(id);
          el('upDownload').hidden = false;
          const output = el('upOutput');
          output.src = data.url;
          try { await output.decode(); }
          catch { status('放大完成，但预览无法载入，仍可保存 PNG。', true); break; }
          el('upOutputSize').textContent = `${output.naturalWidth} × ${output.naturalHeight}`;
          for (const item of compareAfter) item.hidden = false;
          status('放大完成');
          break;
        }
        const phase = data.phase || (data.state === 'queued' ? '放大任务正在排队…' : 'ComfyUI 正在放大…');
        status(phase);
        studioTasks.update('upscale', {phase, stopping: phase.startsWith('正在停止'), stop});
        await new Promise(resolve => setTimeout(resolve, 650));
      }
    } catch (error) { status(error.message, true); }
    finally {
      studioTasks.update('upscale', null);
      busy = false;
      el('upControls').disabled = el('upFile').disabled = el('upRefresh').disabled = false;
      updateStart();
    }
  });
  window.addEventListener('comfy-path-connected', () => refresh());
  refresh();
})();
