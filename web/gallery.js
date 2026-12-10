(() => {
  const byId = id => document.getElementById(id);
  const read = (key, fallback) => { try { return JSON.parse(localStorage.getItem(key)) || fallback; } catch { return fallback; } };
  const groupKey = 'studio.gallery.groups', favoriteKey = 'studio.gallery.favorites';
  let groups = read(groupKey, []), favorites = read(favoriteKey, {}), filter = 'all';
  const save = () => { localStorage.setItem(groupKey, JSON.stringify(groups)); localStorage.setItem(favoriteKey, JSON.stringify(favorites)); };
  const key = image => image.url;
  const panel = document.querySelector('.preview-panel');
  const right = document.createElement('div');
  right.className = 'gallery-right'; right.hidden = true;
  const detail = byId('galleryDetail');
  const oldAside = detail.closest('aside');
  right.append(detail); oldAside.remove(); panel.append(right);
  const toolbar = document.createElement('div'); toolbar.className = 'gallery-toolbar';
  toolbar.innerHTML = '<select aria-label="收藏分组"><option value="all">全部作品</option><option value="favorites">全部收藏</option></select><button type="button" title="新建收藏分组">新建分组</button><button type="button" title="删除当前分组">删除分组</button><button type="button" class="gallery-refresh" title="刷新图库" aria-label="刷新图库"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 7v5h-5M4 17v-5h5"/><path d="M5.5 9A7 7 0 0 1 17 6l3 3M4 15l3 3a7 7 0 0 0 11.5-3"/></svg></button>';
  byId('galleryGrid').before(toolbar);
  const select = toolbar.querySelector('select');
  function refreshGroups() {
    select.replaceChildren(new Option('全部作品', 'all'), new Option('全部收藏', 'favorites'), ...groups.map(name => new Option(name, name)));
    select.value = filter;
  }
  function applyFilter() {
    document.querySelectorAll('[data-gallery-index]').forEach(card => {
      const image = realGallery[Number(card.dataset.galleryIndex)], list = favorites[key(image)] || [];
      card.hidden = filter === 'all' ? false : filter === 'favorites' ? !list.length : !list.includes(filter);
    });
  }
  select.onchange = () => { filter = select.value; applyFilter(); };
  toolbar.children[1].onclick = () => {
    const name = window.prompt('输入分组名称')?.trim();
    if (!name) return;
    if (['all', 'favorites'].includes(name) || groups.includes(name)) { toast('分组名称已存在'); return; }
    groups.push(name); save(); refreshGroups();
  };
  toolbar.children[2].onclick = () => {
    if (!groups.includes(filter)) { toast('请先选择要删除的分组'); return; }
    if (!confirm('删除分组“' + filter + '”？图片不会被删除。')) return;
    groups = groups.filter(g => g !== filter);
    for (const id of Object.keys(favorites)) favorites[id] = favorites[id].filter(g => g !== filter);
    filter = 'all'; save(); refreshGroups(); applyFilter();
  };
  const originalTab = setWorkTab;
  setWorkTab = function(tab) {
    originalTab(tab);
    right.hidden = tab !== 'gallery';
    panel.querySelector('.preview').hidden = tab === 'gallery';
    panel.querySelector('.preview-foot').hidden = tab === 'gallery';
    panel.querySelector('.preview-header .section-title').lastChild.textContent = tab === 'gallery' ? ' 作品详情' : ' 画面预览';
  };
  const originalDetail = showGalleryDetail;
  showGalleryDetail = function(index) {
    originalDetail(index);
    const image = realGallery[index]; if (!image) return;
    if (image.has_parameters === false) {
      detail.querySelector('#reuseParameters').remove();
      detail.querySelectorAll('h3, .gallery-prompt, .detail-row').forEach(element => {
        if (!element.closest('.gallery-title-row')) element.remove();
      });
      const notice = document.createElement('p');
      notice.className = 'gallery-notice';
      notice.textContent = '这张图片没有可用的生成参数记录。';
      detail.append(notice);
    }
    const actions = document.createElement('div'); actions.className = 'gallery-actions';
    const download = document.createElement('button'); download.textContent = '下载';
    download.onclick = async () => {
      try { const response = await fetch('/api/generate/gallery/download?' + new URLSearchParams({url:image.url})); if (!response.ok) throw Error('图片读取失败'); const url = URL.createObjectURL(await response.blob()); const link = document.createElement('a'); link.href = url; link.download = image.name; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); } catch (error) { toast('下载失败：' + error.message); }
    };
    const remove = document.createElement('button'); remove.textContent = '删除';
    remove.onclick = async () => {
      if (!confirm('删除这张图片？此操作会删除 ComfyUI 输出目录中的文件。')) return;
      try { const response = await fetch('/api/generate/gallery/delete', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({url:image.url})}); const data = await response.json(); if (!data.success) throw Error(data.error); delete favorites[key(image)]; save(); await showGallery(); } catch (error) { toast('删除失败：' + error.message); }
    };
    const group = document.createElement('select'); group.setAttribute('aria-label', '选择收藏分组');
    group.append(new Option('选择收藏分组', ''), ...groups.map(name => new Option(name, name)));
    const favorite = document.createElement('button'); favorite.textContent = '收藏到分组';
    favorite.onclick = () => { if (!group.value) { toast('请先选择或新建分组'); return; } const list = favorites[key(image)] || []; if (!list.includes(group.value)) list.push(group.value); favorites[key(image)] = list; save(); applyFilter(); toast('已收藏到 ' + group.value); };
    const unstar = document.createElement('button'); unstar.textContent = '取消收藏';
    unstar.onclick = () => { if (group.value) favorites[key(image)] = (favorites[key(image)] || []).filter(g => g !== group.value); else delete favorites[key(image)]; save(); applyFilter(); toast('已取消收藏'); };
    actions.append(download, remove, group, favorite, unstar); detail.prepend(actions);
  };
  const originalGallery = showGallery;
  showGallery = async function() { await originalGallery(); refreshGroups(); applyFilter(); };
  toolbar.querySelector('.gallery-refresh').onclick = async event => {
    const button = event.currentTarget;
    button.disabled = true;
    try { await showGallery(); } finally { button.disabled = false; }
  };
  byId('galleryNav').onclick = showGallery; byId('historyBtn').onclick = showGallery;
  refreshGroups();
})();
