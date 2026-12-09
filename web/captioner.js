(() => {
  const nav = document.createElement('button');
  nav.type = 'button';
  nav.className = 'nav';
  nav.dataset.view = 'captioner';
  nav.setAttribute('aria-label', '自动打标');
  nav.innerHTML = '<span aria-hidden="true">◇</span><b>自动打标</b>';
  const libNav = document.querySelector('[data-view="library"]');
  if (libNav) libNav.after(nav);
  else document.querySelector('[data-view="training"]').before(nav);

  const page = document.createElement('section');
  page.className = 'captioner-page content';
  page.hidden = true;
  page.innerHTML = `
    <div class="captioner-layout">
      <aside class="panel cap-sidebar-panel" aria-labelledby="capConfigHeading">
        <div class="panel-inner">
          <div class="section-head">
            <h2 class="section-title" id="capConfigHeading"><span class="section-icon" aria-hidden="true">✦</span> 自动打标配置</h2>
            <div class="cap-header-actions">
              <button type="button" class="cap-brand-btn" id="capOpenRegistry" title="查看各品牌已有车辆数量与顺延编号">
                <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" aria-hidden="true">
                  <path d="M2.5 13.5h11M4 11V7M8 11V3.5M12 11V5.5"/>
                </svg>
                <span>品牌统计</span>
                <span class="cap-brand-pill" id="capBrandCountBadge">--</span>
              </button>
              <button type="button" class="outline" id="capRefreshInfo">刷新状态</button>
            </div>
          </div>

          <div class="cap-section">
            <div class="field-head"><label for="capFolder">1. 素材文件夹</label></div>
            <div class="cap-path-row">
              <input id="capFolder" type="text" placeholder="选择或输入图片目录路径" autocomplete="off" spellcheck="false">
              <button type="button" class="outline" id="capBrowseFolder" title="浏览文件夹">浏览</button>
              <button type="button" class="outline" id="capRescan" title="重新扫描">扫描</button>
            </div>
            <div class="cap-quick-row">
              <select id="capQuickFolder" aria-label="快捷选择 input 子文件夹">
                <option value="">快捷选择 input/ 下子文件夹…</option>
              </select>
            </div>
          </div>

          <div class="cap-section">
            <div class="field-head">
              <label>2. 确认触发词（自动顺延）</label>
              <div><button type="button" class="text-btn" id="capManagePrefixes" title="管理自定义前缀" aria-label="管理自定义前缀">⚙</button> <button type="button" class="text-btn" id="capClearBrand">清空品牌</button></div>
            </div>
            <div class="cap-field" style="margin-top:0">
              <label>车型前缀</label>
              <div class="cap-seg" id="capVehicleTypes">
                <button type="button" class="size-btn active" data-vtype="J">J 轿车/跑车</button>
                <button type="button" class="size-btn" data-vtype="S">S SUV</button>
                <button type="button" class="size-btn" data-vtype="M">M MPV</button>
                <button type="button" class="size-btn" data-vtype="K">K 卡车</button>
                <button type="button" class="size-btn" data-vtype="CUSTOM">自定义</button>
              </div>
              <div class="cap-custom-prefix-row" id="capCustomPrefixWrap" hidden>
                <input id="capCustomPrefix" type="text" maxlength="8" placeholder="字母前缀如 EV" autocomplete="off" spellcheck="false">
                <input id="capCustomPrefixLabel" type="text" maxlength="20" placeholder="可选车型说明（如：超跑 / 概念车）" autocomplete="off">
              </div>
            </div>
            <div class="cap-grid-2">
              <div>
                <label for="capBrandInput">品牌名称</label>
                <input id="capBrandInput" list="capBrandList" placeholder="如：法拉利 / 奥迪" autocomplete="off">
                <datalist id="capBrandList"></datalist>
              </div>
              <div>
                <label for="capPinyinInput">品牌拼音首字母</label>
                <input id="capPinyinInput" placeholder="如：FLL / AD" maxlength="10" autocomplete="off" spellcheck="false">
              </div>
            </div>
            <div class="cap-trigger-preview" id="capTriggerPreview" data-state="idle">
              <div class="cap-trigger-input-row">
                <span class="cap-trigger-label">最终触发词</span>
                <input id="capTriggerInput" type="text" placeholder="选品牌自动顺延，或直接输入如 JFLL04" autocomplete="off" spellcheck="false">
              </div>
              <div class="cap-trigger-hint" id="capTriggerHint">选择或输入品牌后，将按登记表自动顺延下一编号；也可直接修改。</div>
            </div>
            <div id="capGroupTriggers" class="cap-group-triggers" hidden></div>
          </div>

          <div class="cap-section">
            <div class="field-head"><label>3. 打标引擎（特征隔离）</label></div>
            <div class="cap-seg" id="capEngineModes">
              <button type="button" class="size-btn active" data-engine="api">API调用</button>
              <button type="button" class="size-btn" data-engine="local">本地模型</button>
            </div>

            <div id="capApiBox" class="cap-engine-box">
              <div class="cap-status-row">
                <span><span class="cap-dot" id="capApiDot"></span><span id="capApiState">正在检测 API 配置…</span></span>
                <button type="button" class="outline" id="capOpenApiSettings" style="padding:4px 9px;font-size:11px">设置 API</button>
              </div>
              <div class="cap-field">
                <label for="capVisionModel">视觉模型名称（默认复用设置中的模型）</label>
                <input id="capVisionModel" type="text" placeholder="如：glm-4v-flash / gpt-4o / qwen-vl-max" autocomplete="off" spellcheck="false">
              </div>
              <label class="cap-check" style="margin-top:8px">
                <input type="checkbox" id="capUseVision" checked>
                <span>开启视觉看图（直接把图片传给 API；取消则先本地看图再文本隔离）</span>
              </label>
            </div>

            <div id="capLocalBox" class="cap-engine-box" hidden>
              <div class="cap-status-row">
                <span><span class="cap-dot" id="capLocalDot"></span><span id="capLocalState">正在检测本地模型…</span></span>
              </div>
              <p class="hint" id="capLocalNote" style="margin:6px 0 0;line-height:1.5"></p>
            </div>

            <div class="cap-checks">
              <label class="cap-check"><input type="checkbox" id="capSkipExisting" checked><span>跳过已有非空 .txt 的图片</span></label>
              <label class="cap-check"><input type="checkbox" id="capAutoSave"><span>每生成一张即自动写入同名 .txt</span></label>
              <label class="cap-check"><input type="checkbox" id="capUpdateRegistry" checked><span>保存全部时同步记录到触发词登记表</span></label>
            </div>
            <div class="cap-field" id="capDatasetNameWrap">
              <label for="capDatasetName">登记表车型 / 素材备注名</label>
              <input id="capDatasetName" type="text" placeholder="默认取素材文件夹名" autocomplete="off">
            </div>
          </div>

          <div class="cap-actions">
            <button type="button" class="generate" id="capStartBtn">✦ &nbsp;开始批量打标</button>
            <button type="button" class="cap-stop" id="capStopBtn" hidden>停止</button>
          </div>
          <div class="cap-progress-wrap" id="capProgressWrap" hidden>
            <div class="cap-progress-head">
              <span id="capProgressPhase">准备中…</span>
              <span id="capProgressCount">0 / 0</span>
            </div>
            <div class="cap-progress-track"><div class="cap-progress-fill" id="capProgressFill"></div></div>
          </div>
          <p class="cap-status-text" id="capStatusText" role="status"></p>
        </div>
      </aside>

      <section class="panel" aria-labelledby="capWorkspaceHeading">
        <div class="panel-inner">
          <div class="cap-workspace-head">
            <div>
              <h2 class="section-title" id="capWorkspaceHeading"><span class="section-icon" aria-hidden="true">▤</span> 图片标签审校</h2>
              <div class="cap-stat-pills" style="margin-top:8px">
                <span class="pill" id="capStatTotal">共 0 张</span>
                <span class="pill" id="capStatReady">已有标签 0 张</span>
                <span class="pill" id="capStatDirty" hidden>待保存修改 0 张</span>
              </div>
            </div>
            <div class="cap-workspace-right">
              <div class="cap-workspace-actions">
                <button type="button" class="outline cap-icon-btn" id="capImportInputBtn" title="将当前图片与标签复制到 input/ 目录供训练使用" disabled>
                  <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                    <path d="M2 4.5a1 1 0 0 1 1-1h3.2l1.2 1.3H13a1 1 0 0 1 1 1v6.2a1 1 0 0 1-1 1H3a1 1 0 0 1-1-1V4.5z"/>
                    <path d="M8 7v4m0 0-1.6-1.6M8 11l1.6-1.6"/>
                  </svg>
                  <span>存入 input</span>
                </button>
                <button type="button" class="outline" id="capCopyAllBtn" disabled>复制全部标签</button>
                <button type="button" class="primary-small" id="capSaveAllBtn" disabled>保存全部 .txt</button>
                <button type="button" class="outline" id="capGoTrainingBtn">前往模型训练 →</button>
              </div>
              <div class="cap-workspace-notice" id="capWorkspaceNotice" role="status" hidden></div>
            </div>
          </div>
          <div id="capList" class="cap-list">
            <div class="cap-empty">请在左侧选择或输入素材文件夹，然后点击「扫描」。</div>
          </div>
        </div>
      </section>
    </div>

    <dialog id="capRegistryDialog" class="dialog cap-registry-dialog" aria-labelledby="capRegistryTitle">
      <div class="dialog-content">
        <div class="section-head">
          <h2 id="capRegistryTitle">各品牌车辆统计与触发词登记表</h2>
          <button type="button" class="text-btn" id="capCloseRegistry" aria-label="关闭">✕</button>
        </div>
        <p id="capRegistryMeta" style="margin:6px 0 0">规则：&lt;J/M/S/K&gt;&lt;品牌拼音首字母&gt;&lt;两位序号&gt;，序号按品牌累计不复用。</p>
        <div class="cap-registry-toolbar">
          <input id="capRegistrySearch" type="search" placeholder="搜索品牌、拼音或备注（如：奥迪 / AD / 法拉利）">
          <span class="pill" id="capRegistrySummary">共 0 个品牌 · 累计 0 辆</span>
        </div>
        <div class="cap-registry-table-wrap">
          <table class="cap-registry-table">
            <thead><tr><th>品牌</th><th>拼音</th><th>已有数量</th><th>已用编号</th><th>下一编号</th><th>已分配车型 / 备注</th><th>操作</th></tr></thead>
            <tbody id="capRegistryBody"></tbody>
          </table>
        </div>
        <div class="settings-actions">
          <button type="button" class="primary-small" id="capDoneRegistry">关闭</button>
        </div>
      </div>
    </dialog>`;

  document.querySelector('#training').before(page);

  const el = id => page.querySelector('#' + id);
  const escapeHtml = s => String(s || '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

  let infoData = null;
  let currentFolder = '';
  let images = [];
  let triggerEditedManually = false;
  let vehicleType = 'J';
  let engine = localStorage.getItem('captioner.engine') || 'api';
  let currentTrigger = '';
  let triggerConflict = false;
  let suggestedInfo = null;
  let activeJobId = '';
  let pollTimer = null;
  let busy = false;
  let suggestionVersion = 0;
  let customPrefixes = [];
  let groupSettings = new Map();
  try { customPrefixes = JSON.parse(localStorage.getItem('captioner.prefixes') || '[]'); if (!Array.isArray(customPrefixes)) customPrefixes = []; } catch { customPrefixes = []; }

  function renderPrefixes() {
    el('capVehicleTypes').querySelectorAll('[data-saved-prefix]').forEach(node => node.remove());
    for (const item of customPrefixes) {
      const button = document.createElement('button');
      button.type = 'button'; button.className = 'size-btn'; button.dataset.savedPrefix = item.prefix;
      button.textContent = item.prefix + (item.label ? ' ' + item.label : '');
      button.addEventListener('click', () => {
        vehicleType = 'CUSTOM'; el('capCustomPrefix').value = item.prefix; el('capCustomPrefixLabel').value = item.label || '';
        el('capVehicleTypes').querySelectorAll('[data-vtype]').forEach(b => b.classList.toggle('active', b.dataset.vtype === 'CUSTOM'));
        el('capCustomPrefixWrap').hidden = false; triggerEditedManually = false; refreshTriggerSuggestion();
      });
      el('capVehicleTypes').insertBefore(button, el('capVehicleTypes').querySelector('[data-vtype="CUSTOM"]'));
    }
  }
  function rememberPrefix() {
    if (vehicleType !== 'CUSTOM') return;
    const prefix = activeVehicleType(), label = activeVehicleLabel();
    if (!/^[A-Z]{1,8}$/.test(prefix)) return;
    customPrefixes = customPrefixes.filter(item => item.prefix !== prefix);
    customPrefixes.push({prefix, label});
    localStorage.setItem('captioner.prefixes', JSON.stringify(customPrefixes));
    renderPrefixes();
  }

  const savedVisionModel = localStorage.getItem('captioner.visionModel');
  if (savedVisionModel) el('capVisionModel').value = savedVisionModel;
  el('capVisionModel').addEventListener('change', () => {
    localStorage.setItem('captioner.visionModel', el('capVisionModel').value.trim());
  });
  const savedCustomPrefix = localStorage.getItem('captioner.customPrefix');
  if (savedCustomPrefix) el('capCustomPrefix').value = savedCustomPrefix;
  const savedCustomLabel = localStorage.getItem('captioner.customPrefixLabel');
  if (savedCustomLabel) el('capCustomPrefixLabel').value = savedCustomLabel;

  const activeVehicleType = () => (
    vehicleType === 'CUSTOM'
      ? el('capCustomPrefix').value.trim().toUpperCase()
      : vehicleType
  );
  const activeVehicleLabel = () => (
    vehicleType === 'CUSTOM'
      ? el('capCustomPrefixLabel').value.trim()
      : ''
  );

  async function api(url, init) {
    const res = await fetch(url, {cache: 'no-store', ...init});
    if (!res.headers.get('Content-Type')?.includes('json')) {
      throw new Error('当前后台服务尚未重启加载「自动打标」接口，请关闭旧的画造启动窗口后重新双击 start_web_ui.bat。');
    }
    const data = await res.json();
    if (!res.ok || !data.success) throw new Error(data.error || '请求失败');
    return data;
  }

  function setStatus(text, isError = false) {
    const node = el('capStatusText');
    node.textContent = text || '';
    node.classList.toggle('is-error', isError);
  }

  function showWorkspaceNotice(text, mode = 'ok') {
    const node = el('capWorkspaceNotice');
    if (!text) {
      node.hidden = true;
      node.textContent = '';
      node.classList.remove('is-pending', 'is-error');
      return;
    }
    node.hidden = false;
    node.textContent = text;
    node.classList.toggle('is-pending', mode === 'pending');
    node.classList.toggle('is-error', mode === 'error');
  }

  function updateEngineUI() {
    el('capEngineModes').querySelectorAll('[data-engine]').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.engine === engine);
    });
    el('capApiBox').hidden = engine !== 'api';
    el('capLocalBox').hidden = engine !== 'local';
    localStorage.setItem('captioner.engine', engine);
    updateActionButtons();
  }

  function updateActionButtons() {
    el('capStartBtn').disabled = busy;
    el('capStopBtn').hidden = !busy;
    const savable = images.filter(img => (img.draft || '').trim());
    const dirtyCount = images.filter(img => img.dirty).length;
    el('capImportInputBtn').disabled = busy || images.length === 0;
    el('capSaveAllBtn').disabled = busy || savable.length === 0;
    el('capCopyAllBtn').disabled = busy || savable.length === 0;
    el('capStatTotal').textContent = `共 ${images.length} 张`;
    el('capStatReady').textContent = `有标签 ${savable.length} 张`;
    const dirtyEl = el('capStatDirty');
    dirtyEl.hidden = dirtyCount === 0;
    dirtyEl.textContent = `待保存 ${dirtyCount} 张`;
  }

  function renderRegistryTable() {
    const rows = infoData?.registry?.rows || [];
    const totalCars = infoData?.registry?.total_cars ?? rows.reduce((sum, r) => sum + (r.count ?? r.used_nums?.length ?? 0), 0);
    const brandCount = infoData?.registry?.brand_count ?? rows.length;
    el('capBrandCountBadge').textContent = `${brandCount}品牌 · ${totalCars}辆`;
    el('capRegistrySummary').textContent = `共 ${brandCount} 个品牌 · 累计 ${totalCars} 辆`;
    el('capRegistryMeta').textContent = `个人本地记录（runtime/lora_registry.md，一键更新不会覆盖）· 最后更新：${infoData?.registry?.updated || '尚未记录'} · 点击「选用」可自动顺延`;

    const query = (el('capRegistrySearch')?.value || '').trim().toLowerCase();
    const filtered = query
      ? rows.filter(r =>
          (r.brand || '').toLowerCase().includes(query) ||
          (r.pinyin || '').toLowerCase().includes(query) ||
          (r.notes || '').toLowerCase().includes(query))
      : rows;

    if (!filtered.length) {
      const emptyMsg = rows.length
        ? '没有匹配的品牌记录'
        : '暂无个人登记记录，完成首次打标并保存后将自动按品牌统计并顺延';
      el('capRegistryBody').innerHTML = `<tr><td colspan="7" style="text-align:center;color:var(--muted);padding:20px">${emptyMsg}</td></tr>`;
      return;
    }

    el('capRegistryBody').replaceChildren(...filtered.map(r => {
      const count = r.count ?? r.used_nums?.length ?? 0;
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td><strong>${escapeHtml(r.brand)}</strong></td>
        <td><code>${escapeHtml(r.pinyin)}</code></td>
        <td><span class="cap-count-pill">${count} 辆</span></td>
        <td>${escapeHtml(r.used)}</td>
        <td><code>${String(r.next_num).padStart(2, '0')}</code></td>
        <td>${escapeHtml(r.notes)}</td>
        <td><button type="button" class="outline cap-pick-btn">选用</button></td>`;
      tr.querySelector('.cap-pick-btn').addEventListener('click', async () => {
        el('capBrandInput').value = r.brand;
        el('capPinyinInput').value = r.pinyin;
        triggerEditedManually = false;
        el('capRegistryDialog').close();
        await refreshTriggerSuggestion();
        setStatus(`已选用品牌「${r.brand}」（已有 ${count} 辆，顺延为 ${currentTrigger || r.pinyin + String(r.next_num).padStart(2, '0')}）`);
      });
      return tr;
    }));
  }

  function renderInfo() {
    if (!infoData) return;
    const online = infoData.online || {};
    const local = infoData.local || {};
    const apiOk = Boolean(online.key_configured);
    el('capApiDot').className = 'cap-dot ' + (apiOk ? 'ready' : 'error');
    el('capApiState').textContent = apiOk ? `API Key 已就绪（${online.api_url || ''}）` : '尚未配置 API Key（点右侧设置）';
    if (!el('capVisionModel').value.trim()) {
      el('capVisionModel').value = online.default_vision_model || 'glm-4v-flash';
    }

    el('capLocalDot').className = 'cap-dot ' + (local.ready ? 'ready' : 'error');
    el('capLocalState').textContent = local.ready ? '已就绪' : '未就绪';
    el('capLocalNote').textContent = local.ready ? '' : (local.note || '');
    el('capLocalNote').hidden = Boolean(local.ready);

    const quick = el('capQuickFolder');
    const prevQuick = quick.value;
    quick.replaceChildren(new Option('快捷选择 input/ 下子文件夹…', ''));
    if (infoData.input_dir) quick.append(new Option('input/ 全部素材', infoData.input_dir));
    for (const sub of infoData.input_subfolders || []) {
      quick.append(new Option(sub.name, sub.path));
    }
    if (prevQuick) quick.value = prevQuick;

    const rows = infoData.registry?.rows || [];
    el('capBrandList').replaceChildren(...rows.map(r => {
      const opt = document.createElement('option');
      opt.value = r.brand;
      return opt;
    }));
    renderRegistryTable();
  }

  async function refreshInfo() {
    try {
      infoData = await api('/api/caption/info');
      renderInfo();
      if (!currentFolder && infoData.input_dir) {
        const first = infoData.input_dir;
        el('capFolder').value = first;
        el('capQuickFolder').value = first;
        await scanCurrentFolder(first);
      }
      await refreshTriggerSuggestion();
    } catch (err) {
      setStatus('读取打标环境失败：' + err.message, true);
    }
  }

  async function refreshTriggerSuggestion() {
    const version = ++suggestionVersion;
    const preview = el('capTriggerPreview');
    const trigInput = el('capTriggerInput');
    const hint = el('capTriggerHint');
    try {
      const brand = el('capBrandInput').value.trim();
      const pinyin = el('capPinyinInput').value.trim();
      const vtype = activeVehicleType();
      const res = await api('/api/caption/suggest-trigger', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({vehicle_type: vtype, brand, pinyin}),
      });
      if (version !== suggestionVersion) return;
      if (res.pinyin && !el('capPinyinInput').matches(':focus') && (!pinyin || (res.matched_brand && !res.is_new_brand))) {
        el('capPinyinInput').value = res.pinyin;
      }
      if (!triggerEditedManually) {
        currentTrigger = res.trigger || '';
        trigInput.value = currentTrigger;
        triggerConflict = Boolean(res.conflict);
        suggestedInfo = res.trigger ? {
          brand: res.matched_brand || brand || res.pinyin,
          pinyin: res.pinyin,
          number: res.number,
          vehicle_type: res.vehicle_type || vtype,
          vehicle_label: activeVehicleLabel(),
        } : null;
        hint.textContent = res.message || '选择品牌或输入拼音后自动顺延；也可直接修改触发词。';
        preview.dataset.state = triggerConflict ? 'conflict' : (currentTrigger ? 'ok' : 'idle');
      }
    } catch (err) {
      if (version !== suggestionVersion) return;
      if (!triggerEditedManually) {
        currentTrigger = '';
        triggerConflict = false;
        hint.textContent = err.message;
        preview.dataset.state = 'conflict';
      }
    }
    updateActionButtons();
  }

  async function checkManualTriggerInput() {
    const preview = el('capTriggerPreview');
    const hint = el('capTriggerHint');
    const val = el('capTriggerInput').value.trim();
    triggerEditedManually = Boolean(val);
    if (!val) {
      await refreshTriggerSuggestion();
      return;
    }
    try {
      const res = await api('/api/caption/suggest-trigger', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({manual: true, trigger: val}),
      });
      currentTrigger = res.valid ? val : '';
      triggerConflict = Boolean(res.conflict);
      const brandFallback = el('capBrandInput').value.trim();
      suggestedInfo = res.parsed ? {
        ...res.parsed,
        brand: res.parsed.brand || brandFallback || res.parsed.pinyin,
        vehicle_label: activeVehicleLabel(),
      } : null;
      hint.textContent = res.message || '';
      preview.dataset.state = triggerConflict ? 'conflict' : (currentTrigger ? 'ok' : 'idle');
    } catch (err) {
      currentTrigger = '';
      triggerConflict = false;
      hint.textContent = err.message;
      preview.dataset.state = 'conflict';
    }
    updateActionButtons();
  }

  function renderCards() {
    const list = el('capList');
    if (!images.length) {
      list.innerHTML = '<div class="cap-empty">当前目录未找到 PNG / JPG / WebP 图片。</div>';
      updateActionButtons();
      return;
    }
    list.replaceChildren(...images.map((item, idx) => {
      const card = document.createElement('article');
      card.className = 'cap-card';
      card.dataset.dirty = String(Boolean(item.dirty));
      const thumbUrl = '/api/thumbnail?path=' + encodeURIComponent(item.path);
      const stateKey = item.running ? 'pending' : item.dirty ? 'pending' : (item.has_txt ? 'saved' : 'empty');
      const stateText = item.running ? '打标中…' : item.dirty ? '未保存' : (item.has_txt ? '已保存 .txt' : '未打标');
      card.innerHTML = `
        <button type="button" class="cap-thumb-btn" title="点击查看大图"><img src="${escapeHtml(thumbUrl)}" alt="${escapeHtml(item.filename)}" loading="lazy"></button>
        <div class="cap-card-body">
          <div class="cap-card-head">
            <div>
              <span class="cap-card-name">${escapeHtml(item.filename)}</span>
              <span class="cap-card-meta">${escapeHtml(item.group_name || '')}${item.width && item.height ? ` · ${item.width}×${item.height}` : ''} · ${escapeHtml(item.txt_name)}</span>
            </div>
            <div class="cap-card-btns">
              <span class="cap-badge" data-state="${stateKey}">${stateText}</span>
              <button type="button" class="outline cap-one-run" ${busy ? 'disabled' : ''}>打标</button>
              <button type="button" class="outline cap-one-save" ${busy || !(item.draft || '').trim() ? 'disabled' : ''}>保存</button>
            </div>
          </div>
          <textarea class="cap-textarea" placeholder="英文训练标签（单行，以触发词开头）">${escapeHtml(item.draft)}</textarea>
        </div>`;

      card.querySelector('.cap-thumb-btn').addEventListener('click', () => {
        const viewer = document.getElementById('imageViewer');
        const viewerImg = document.getElementById('viewerImage');
        if (viewer && viewerImg) {
          viewerImg.src = thumbUrl;
          viewer.showModal();
        }
      });
      const textarea = card.querySelector('.cap-textarea');
      const saveBtn = card.querySelector('.cap-one-save');
      const badge = card.querySelector('.cap-badge');
      textarea.addEventListener('input', () => {
        item.draft = textarea.value;
        item.dirty = item.draft.trim() !== (item.saved_text || '').trim();
        card.dataset.dirty = String(item.dirty);
        saveBtn.disabled = busy || !item.draft.trim();
        badge.dataset.state = item.dirty ? 'pending' : (item.has_txt ? 'saved' : 'empty');
        badge.textContent = item.dirty ? '未保存' : (item.has_txt ? '已保存 .txt' : '未打标');
        updateActionButtons();
      });
      card.querySelector('.cap-one-run').addEventListener('click', () => runCaption([item.path], false));
      saveBtn.addEventListener('click', () => saveSubset([item], false));
      return card;
    }));
    updateActionButtons();
  }

  async function scanCurrentFolder(folderOverride) {
    const folder = (folderOverride ?? el('capFolder').value).trim();
    if (!folder) { setStatus('请先输入或选择素材文件夹', true); return; }
    setStatus('正在扫描素材图片…');
    try {
      const data = await api('/api/caption/scan?folder=' + encodeURIComponent(folder));
      currentFolder = data.folder;
      el('capFolder').value = data.folder;
      if (!el('capDatasetName').value.trim()) el('capDatasetName').value = data.folder_name || '';
      images = (data.images || []).map(x => ({
        ...x,
        draft: x.caption || '',
        saved_text: x.caption || '',
        dirty: false,
        running: false,
      }));
      groupSettings = new Map();
      renderGroupTriggers();
      renderCards();
      setStatus(`已扫描 ${images.length} 张图片（${data.folder_name}）`);
    } catch (err) {
      setStatus('扫描失败：' + err.message, true);
    }
  }

  function renderGroupTriggers() {
    const container = el('capGroupTriggers');
    const groups = new Map();
    images.forEach(item => {
      if (!groups.has(item.group)) groups.set(item.group, {name:item.group_name, items:[]});
      groups.get(item.group).items.push(item);
    });
    container.hidden = groups.size <= 1;
    container.replaceChildren();
    if (groups.size <= 1) return;
    const note = document.createElement('p');
    note.className = 'cap-group-note';
    note.textContent = '为每个文件夹设置车型前缀和品牌，自动顺延触发词。';
    container.append(note);
    for (const [path, group] of groups) {
      const row = document.createElement('div');
      row.className = 'cap-group-row';
      const name = document.createElement('span');
      name.textContent = `${group.name} · ${group.items.length} 张`;
      const input = document.createElement('input');
      input.dataset.group = path;
      input.placeholder = '填写此文件夹的触发词';
      input.maxLength = 80;
      input.setAttribute('aria-label', group.name + ' 触发词');
      const existing = group.items.map(item => (item.caption || '').split(/[,，\n]/)[0].trim()).filter(Boolean);
      if (existing.length && existing.every(value => value === existing[0])) input.value = existing[0];
      const settings = document.createElement('details');
      settings.className = 'cap-group-settings';
      const summary = document.createElement('summary');
      summary.title = '设置前缀和品牌'; summary.setAttribute('aria-label', group.name + ' 设置前缀和品牌');
      summary.textContent = '⚙';
      const fields = document.createElement('div'); fields.className = 'cap-group-settings-fields';
      const prefix = document.createElement('select'); prefix.setAttribute('aria-label', group.name + ' 车型前缀');
      for (const [value, label] of [['J','J 轿车/跑车'], ['S','S SUV'], ['M','M MPV'], ['K','K 卡车'], ...customPrefixes.map(item => [item.prefix, item.prefix + ' ' + (item.label || '')])]) prefix.add(new Option(label, value));
      const brand = document.createElement('input'); brand.placeholder = '品牌名称'; brand.setAttribute('list', 'capBrandList');
      const initials = document.createElement('input'); initials.placeholder = '品牌拼音首字母（可选）';
      const generate = document.createElement('button'); generate.type = 'button'; generate.className = 'outline'; generate.textContent = '生成顺延词';
      generate.onclick = async () => {
        try {
          const result = await api('/api/caption/suggest-trigger', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({vehicle_type:prefix.value, brand:brand.value.trim(), pinyin:initials.value.trim()})});
          if (!result.trigger) throw Error(result.message || '请输入品牌');
          const used = new Set([...groupSettings.entries()].filter(([key, value]) => key !== path && value.pinyin === result.pinyin).map(([, value]) => value.number));
          let number = result.number; while (used.has(number)) number++;
          input.value = result.vehicle_type + result.pinyin + String(number).padStart(2, '0');
          groupSettings.set(path, {enabled:true, folder:path, brand:result.matched_brand || brand.value.trim() || result.pinyin, pinyin:result.pinyin, number, vehicle_type:result.vehicle_type, dataset_name:group.name});
          initials.value = result.pinyin; settings.open = false;
        } catch (error) { setStatus('无法生成触发词：' + error.message, true); }
      };
      prefix.addEventListener('change', () => { if (brand.value.trim() || initials.value.trim()) generate.click(); });
      brand.addEventListener('change', () => { if (brand.value.trim()) { initials.value = ''; generate.click(); } });
      initials.addEventListener('change', () => { if (initials.value.trim()) generate.click(); });
      input.addEventListener('input', () => groupSettings.delete(path));
      fields.append(prefix, brand, initials, generate); settings.append(summary, fields);
      const head = document.createElement('div'); head.className = 'cap-group-head'; head.append(name, settings);
      row.append(head, input);
      container.append(row);
    }
  }

  async function saveSubset(subset, updateReg) {
    if (!currentFolder) return;
    const payloadItems = subset
      .filter(x => (x.draft || '').trim())
      .map(x => ({path: x.path, caption: x.draft.trim()}));
    if (!payloadItems.length) { setStatus('没有非空标签可保存', true); return; }
    let registry_update = null;
    if (updateReg && el('capGroupTriggers').hidden && el('capUpdateRegistry').checked && suggestedInfo?.pinyin && suggestedInfo?.number) {
      registry_update = {
        enabled: true,
        brand: suggestedInfo.brand,
        pinyin: suggestedInfo.pinyin,
        number: suggestedInfo.number,
        vehicle_type: suggestedInfo.vehicle_type || activeVehicleType(),
        vehicle_label: suggestedInfo.vehicle_label || activeVehicleLabel(),
        dataset_name: el('capDatasetName').value.trim() || currentFolder.split(/[\\/]/).pop(),
      };
    }
    try {
      const res = await api('/api/caption/save', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({folder: currentFolder, items: payloadItems, registry_update, registry_updates: updateReg && el('capUpdateRegistry').checked ? [...groupSettings.entries()].filter(([path]) => subset.some(item => item.group === path && (item.draft || '').trim())).map(([, value]) => value) : []}),
      });
      rememberPrefix();
      for (const item of subset) {
        if ((item.draft || '').trim()) {
          item.saved_text = item.draft.trim();
          item.has_txt = true;
          item.dirty = false;
        }
      }
      if (res.registry && infoData) {
        infoData.registry = res.registry;
        renderInfo();
      }
      renderCards();
      const msg = `已保存 ${res.saved_count} 个 .txt 标签文件` + (res.registry ? '，并已更新个人登记表' : '');
      setStatus(msg);
      showWorkspaceNotice(`✓ ${msg}`, 'ok');
    } catch (err) {
      setStatus('保存失败：' + err.message, true);
      showWorkspaceNotice('保存失败：' + err.message, 'error');
    }
  }

  function applyJobSnapshot(job) {
    const pct = job.total ? Math.min(100, Math.round(100 * job.completed / job.total)) : 0;
    el('capProgressWrap').hidden = false;
    el('capProgressPhase').textContent = job.phase || '';
    el('capProgressCount').textContent = `${job.completed} / ${job.total}` + (job.current_file ? ` · ${job.current_file}` : '');
    const fill = el('capProgressFill');
    fill.style.width = `${pct}%`;
    fill.classList.toggle('is-done', job.state === 'complete');

    const results = job.results || {};
    const autoSaved = new Set(job.saved_paths || []);
    let changed = false;
    for (const item of images) {
      const next = results[item.path];
      if (typeof next === 'string' && next && next !== item.draft) {
        item.draft = next;
        if (autoSaved.has(item.path)) {
          item.saved_text = next;
          item.has_txt = true;
          item.dirty = false;
        } else {
          item.dirty = item.draft.trim() !== (item.saved_text || '').trim();
        }
        item.running = false;
        changed = true;
      }
    }
    if (changed) renderCards();
  }

  async function pollJob() {
    if (!activeJobId) return;
    try {
      const job = await api('/api/caption/status?id=' + encodeURIComponent(activeJobId));
      applyJobSnapshot(job);
      if (job.state === 'running') {
        pollTimer = setTimeout(pollJob, 700);
        return;
      }
      busy = false;
      activeJobId = '';
      images.forEach(x => { x.running = false; });
      renderCards();
      if (job.state === 'complete') {
        if (job.registry && infoData) {
          infoData.registry = job.registry;
          renderInfo();
        }
        const autoSavedNote = el('capAutoSave').checked
          ? ('，已自动写入 .txt' + (job.registry ? ' 并同步更新触发词登记表。' : '。'))
          : '，请审校后点击「保存全部 .txt」。';
        setStatus(`打标完成（共处理 ${job.completed} 张）` + autoSavedNote);
      } else if (job.state === 'cancelled') {
        setStatus('已停止打标');
      } else {
        setStatus('打标出错：' + (job.error || '未知错误'), true);
      }
    } catch (err) {
      busy = false;
      activeJobId = '';
      images.forEach(x => { x.running = false; });
      renderCards();
      setStatus('获取打标进度失败：' + err.message, true);
    }
  }

  async function runCaption(targetPaths, skipExisting) {
    if (busy) return;
    if (!currentFolder || !images.length) {
      setStatus('请先选择素材文件夹并扫描图片', true);
      el('capFolder').focus();
      return;
    }
    const groupInputs = [...el('capGroupTriggers').querySelectorAll('input')];
    const multiGroup = !el('capGroupTriggers').hidden;
    const targetGroups = new Set(images.filter(item => targetPaths.includes(item.path) && !(skipExisting && item.has_txt)).map(item => item.group));
    if (multiGroup) {
      const missing = groupInputs.find(input => targetGroups.has(input.dataset.group) && !input.value.trim());
      if (missing) { setStatus('请先确认各素材文件夹的触发词', true); missing.focus(); return; }
    }
    if (!multiGroup && !currentTrigger) {
      setStatus('请先输入品牌/拼音首字母以自动顺延触发词，或直接在「最终触发词」输入框填写', true);
      el('capBrandInput').focus();
      return;
    }
    if (!multiGroup && triggerConflict) {
      setStatus('当前触发词编号与登记表冲突，请修改触发词后再打标', true);
      el('capTriggerInput').focus();
      return;
    }
    const autoSave = el('capAutoSave').checked;
    let registry_update = null;
    if (!multiGroup && autoSave && el('capUpdateRegistry').checked && suggestedInfo?.pinyin && suggestedInfo?.number) {
      registry_update = {
        enabled: true,
        brand: suggestedInfo.brand,
        pinyin: suggestedInfo.pinyin,
        number: suggestedInfo.number,
        vehicle_type: suggestedInfo.vehicle_type || activeVehicleType(),
        vehicle_label: suggestedInfo.vehicle_label || activeVehicleLabel(),
        dataset_name: el('capDatasetName').value.trim() || currentFolder.split(/[\\/]/).pop(),
      };
    }
    const payload = {
      folder: currentFolder,
      trigger: currentTrigger,
      ...(multiGroup ? {group_triggers:Object.fromEntries(groupInputs.filter(input => targetGroups.has(input.dataset.group)).map(input => [input.dataset.group, input.value.trim()]))} : {}),
      engine,
      use_vision: el('capUseVision').checked,
      vision_model: el('capVisionModel').value.trim(),
      skip_existing: skipExisting,
      auto_save: autoSave,
      registry_update,
      registry_updates: multiGroup && autoSave && el('capUpdateRegistry').checked ? [...groupSettings.entries()].filter(([path]) => targetGroups.has(path)).map(([, value]) => value) : [],
      images: targetPaths,
    };
    setStatus('正在启动打标任务…');
    try {
      const res = await api('/api/caption/start', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload),
      });
      rememberPrefix();
      busy = true;
      activeJobId = res.job_id;
      const targetSet = new Set(targetPaths);
      images.forEach(x => {
        if (targetSet.has(x.path) && !(skipExisting && x.has_txt)) x.running = true;
      });
      renderCards();
      applyJobSnapshot({state: 'running', phase: '准备打标…', completed: 0, total: res.total, results: {}});
      pollTimer = setTimeout(pollJob, 500);
    } catch (err) {
      setStatus('无法开始打标：' + err.message, true);
    }
  }

  // Event wiring
  const prefixDialog = document.createElement('dialog');
  prefixDialog.className = 'dialog';
  prefixDialog.innerHTML = '<div class="dialog-content"><div class="section-head"><h2>管理自定义前缀</h2><button type="button" class="text-btn" aria-label="关闭">✕</button></div><div class="cap-prefix-list"></div></div>';
  document.body.append(prefixDialog);
  prefixDialog.querySelector('button').addEventListener('click', () => prefixDialog.close());
  function renderPrefixManager() {
    const list = prefixDialog.querySelector('.cap-prefix-list');
    list.replaceChildren();
    if (!customPrefixes.length) { list.textContent = '暂无已保存的前缀'; return; }
    customPrefixes.forEach(item => {
      const row = document.createElement('div'); row.className = 'cap-prefix-item';
      const name = document.createElement('span'); name.textContent = item.prefix + (item.label ? ' ' + item.label : '');
      const remove = document.createElement('button'); remove.type = 'button'; remove.className = 'text-btn'; remove.textContent = '删除';
      remove.addEventListener('click', () => {
        customPrefixes = customPrefixes.filter(entry => entry.prefix !== item.prefix);
        localStorage.setItem('captioner.prefixes', JSON.stringify(customPrefixes));
        if (activeVehicleType() === item.prefix && vehicleType === 'CUSTOM') {
          el('capCustomPrefix').value = ''; el('capCustomPrefixLabel').value = '';
          localStorage.removeItem('captioner.customPrefix'); localStorage.removeItem('captioner.customPrefixLabel');
          refreshTriggerSuggestion();
        }
        renderPrefixes(); renderPrefixManager();
      });
      row.append(name, remove); list.append(row);
    });
  }
  el('capManagePrefixes').addEventListener('click', () => { renderPrefixManager(); prefixDialog.showModal(); });
  renderPrefixes();
  nav.addEventListener('click', () => {
    document.querySelectorAll('.nav[data-view]').forEach(b => b.classList.toggle('active', b === nav));
    document.querySelector('#app').style.display = 'none';
    document.querySelector('#training').style.display = 'none';
    const up = document.querySelector('.upscale-page');
    if (up) up.hidden = true;
    document.querySelector('#crumb').textContent = '自动打标';
    page.hidden = false;
    if (!infoData) refreshInfo();
  });
  document.querySelectorAll('.nav[data-view]:not([data-view="captioner"])').forEach(btn => {
    btn.addEventListener('click', () => { page.hidden = true; });
  });

  el('capRefreshInfo').addEventListener('click', refreshInfo);
  el('capBrowseFolder').addEventListener('click', async () => {
    try {
      const res = await fetch('/api/select_folder', {cache: 'no-store'});
      const data = await res.json();
      if (data.success && data.path) {
        el('capFolder').value = data.path;
        el('capDatasetName').value = data.path.split(/[\\/]/).pop() || '';
        await scanCurrentFolder(data.path);
      }
    } catch (err) {
      setStatus('选择文件夹失败：' + err.message, true);
    }
  });
  el('capRescan').addEventListener('click', () => scanCurrentFolder());
  el('capQuickFolder').addEventListener('change', e => {
    if (e.target.value) {
      el('capFolder').value = e.target.value;
      el('capDatasetName').value = e.target.selectedOptions[0]?.textContent || '';
      scanCurrentFolder(e.target.value);
    }
  });

  el('capClearBrand').addEventListener('click', () => {
    el('capBrandInput').value = '';
    el('capPinyinInput').value = '';
    el('capTriggerInput').value = '';
    triggerEditedManually = false;
    refreshTriggerSuggestion();
  });
  el('capVehicleTypes').querySelectorAll('[data-vtype]').forEach(btn => {
    btn.addEventListener('click', () => {
      vehicleType = btn.dataset.vtype;
      el('capVehicleTypes').querySelectorAll('[data-vtype]').forEach(b => b.classList.toggle('active', b === btn));
      el('capCustomPrefixWrap').hidden = vehicleType !== 'CUSTOM';
      if (vehicleType === 'CUSTOM') el('capCustomPrefix').focus();
      triggerEditedManually = false;
      refreshTriggerSuggestion();
    });
  });
  el('capCustomPrefix').addEventListener('input', () => {
    localStorage.setItem('captioner.customPrefix', el('capCustomPrefix').value.trim().toUpperCase());
    triggerEditedManually = false;
    refreshTriggerSuggestion();
  });
  el('capCustomPrefixLabel').addEventListener('input', () => {
    localStorage.setItem('captioner.customPrefixLabel', el('capCustomPrefixLabel').value.trim());
    triggerEditedManually = false;
    refreshTriggerSuggestion();
  });
  el('capBrandInput').addEventListener('input', () => {
    el('capPinyinInput').value = '';
    triggerEditedManually = false;
    refreshTriggerSuggestion();
  });
  el('capPinyinInput').addEventListener('input', () => {
    triggerEditedManually = false;
    refreshTriggerSuggestion();
  });
  el('capTriggerInput').addEventListener('input', checkManualTriggerInput);

  el('capEngineModes').querySelectorAll('[data-engine]').forEach(btn => {
    btn.addEventListener('click', () => {
      engine = btn.dataset.engine;
      updateEngineUI();
    });
  });
  el('capOpenApiSettings').addEventListener('click', () => {
    document.querySelector('#openSettings')?.click();
  });
  document.querySelector('#settings')?.addEventListener('close', () => {
    if (!page.hidden) refreshInfo();
  });

  el('capUpdateRegistry').addEventListener('change', () => {
    el('capDatasetNameWrap').hidden = !el('capUpdateRegistry').checked;
  });

  el('capStartBtn').addEventListener('click', () => {
    runCaption(images.map(x => x.path), el('capSkipExisting').checked);
  });
  el('capStopBtn').addEventListener('click', async () => {
    if (!activeJobId) return;
    try {
      await api('/api/caption/cancel', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({id: activeJobId}),
      });
    } catch (err) {
      setStatus('停止失败：' + err.message, true);
    }
  });
  el('capImportInputBtn').addEventListener('click', async () => {
    if (!currentFolder || !images.length) {
      setStatus('请先扫描包含图片的素材目录', true);
      return;
    }
    const items = images
      .filter(x => (x.draft || '').trim())
      .map(x => ({path: x.path, caption: x.draft.trim()}));
    const targetName = el('capDatasetName').value.trim();
    setStatus('正在存入 input/ 目录…');
    showWorkspaceNotice('正在存入 input/ 目录…', 'pending');
    try {
      const res = await api('/api/caption/import-input', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({folder: currentFolder, target_name: targetName, items}),
      });
      if (infoData) {
        infoData.input_subfolders = res.input_subfolders || infoData.input_subfolders;
        renderInfo();
      }
      el('capQuickFolder').value = res.target_dir || '';
      if (res.already_in_input) {
        images.forEach(item => {
          if ((item.draft || '').trim()) {
            item.saved_text = item.draft.trim();
            item.has_txt = true;
            item.dirty = false;
          }
        });
        renderCards();
        const msg = `当前素材已在 input/${res.target_name}，已同步 ${res.caption_count} 个标签`;
        setStatus(msg);
        showWorkspaceNotice(`✓ ${msg}`, 'ok');
      } else {
        const msg = `已存入 input/${res.target_name}（共 ${res.image_count} 张图、${res.caption_count} 个标签）`;
        setStatus(msg);
        showWorkspaceNotice(`✓ ${msg}`, 'ok');
      }
    } catch (err) {
      setStatus('存入 input 失败：' + err.message, true);
      showWorkspaceNotice('存入 input 失败：' + err.message, 'error');
    }
  });
  el('capCopyAllBtn').addEventListener('click', async () => {
    const lines = images.map(x => (x.draft || '').trim()).filter(Boolean);
    if (!lines.length) {
      setStatus('当前没有可复制的标签结果', true);
      return;
    }
    const text = lines.join('\n');
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const tmp = document.createElement('textarea');
        tmp.value = text;
        document.body.append(tmp);
        tmp.select();
        document.execCommand('copy');
        tmp.remove();
      }
      const msg = `已复制 ${lines.length} 条英文训练标签到剪贴板`;
      setStatus(msg);
      showWorkspaceNotice(`✓ ${msg}`, 'ok');
    } catch (err) {
      setStatus('复制失败：' + err.message, true);
      showWorkspaceNotice('复制失败：' + err.message, 'error');
    }
  });
  el('capSaveAllBtn').addEventListener('click', () => saveSubset(images, true));
  el('capGoTrainingBtn').addEventListener('click', () => {
    document.querySelector('[data-view="training"]')?.click();
  });

  el('capOpenRegistry').addEventListener('click', () => {
    renderRegistryTable();
    el('capRegistryDialog').showModal();
  });
  el('capRegistrySearch').addEventListener('input', renderRegistryTable);
  el('capCloseRegistry').addEventListener('click', () => el('capRegistryDialog').close());
  el('capDoneRegistry').addEventListener('click', () => el('capRegistryDialog').close());

  updateEngineUI();
})();
