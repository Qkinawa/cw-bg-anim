// ==UserScript==
// @name         Живые локации CatWar
// @namespace    https://github.com/Qkinawa/cw-bg-anim
// @version      1.0.202612230725
// @description  Анимированные фоны локаций
// @author       Qkinawa
// @match        https://catwar.su/cw3*
// @match        https://catwar.net/cw3*
// @noframes
// @run-at       document-idle
// @grant        GM_getValue
// @grant        GM_setValue
// @grant        GM_addValueChangeListener
// @grant        GM_registerMenuCommand
// @grant        GM_unregisterMenuCommand
// @updateURL    https://cw.qkinawa.com/catwar-anim.user.js
// @downloadURL  https://cw.qkinawa.com/catwar-anim.user.js
// ==/UserScript==

(function () {
  'use strict';

  const BASE = 'https://cw.qkinawa.com/';

  let BG = null;

  async function loadVersions() {
    BG = {};
    try {
      const response = await fetch(BASE + 'versions.json', {
        cache: 'no-store', credentials: 'omit', referrerPolicy: 'no-referrer', redirect: 'error'
      });
      if (!response.ok) return;
      BG = await response.json() || {};
    } catch {
      return;
    }
    lastBg = null;
    update();
  }

  const canStore = typeof GM_getValue === 'function' && typeof GM_setValue === 'function';
  const canMenu = typeof GM_registerMenuCommand === 'function';
  const canUnregister = typeof GM_unregisterMenuCommand === 'function';
  const own = (obj, key) => Object.prototype.hasOwnProperty.call(obj, key);

  function getSetting(name, fallback) {
    return canStore ? GM_getValue(name, fallback) : fallback;
  }

  function setSetting(name, value) {
    if (canStore) GM_setValue(name, value);
  }

  function readOff() {
    const value = getSetting('off', []);
    return new Set(Array.isArray(value) ? value : []);
  }

  let off = readOff();
  let allOff = Boolean(getSetting('allOff', false));

  const ready = new Set();
  const broken = new Set();
  let pending = null;
  let shown = null;
  let queued = false;
  let lastBg = null;
  let lastKey = null;
  let menu = [];
  let menuState = null;

  const style = document.createElement('style');
  (document.head || document.documentElement).appendChild(style);

  function fileName(key) {
    return key.replace(/\.\w+$/, '').replace(/\W/g, '_') + '.webp';
  }

  function urlOf(key) {
    return BASE + 'bg/' + fileName(key) + '?v=' + encodeURIComponent(BG[key]);
  }

  function keyOf(bg) {
    const m = bg.match(/url\(["']?([^"')]+)["']?\)/);
    if (!m) return null;
    const path = m[1].split('?')[0].replace(/^https?:\/\/[^/]+/, '').replace(/^(?:\.?\/)?(?:cw3\/)?/, '');
    if (own(BG, path)) return path;
    const id = (path.match(/(\d+)\.\w+$/) || [])[1];
    return id && own(BG, id) ? id : null;
  }

  function show(key) {
    if (shown === key) return;
    shown = key;
    style.textContent = key ? `#cages_div { background-image: url("${urlOf(key)}") !important; }` : '';
  }

  function cancel() {
    if (!pending) return;
    pending.img.onload = pending.img.onerror = null;
    pending.img.src = '';
    pending = null;
  }

  function preload(key) {
    if (pending && pending.key === key) return;
    cancel();
    const img = new Image();
    pending = { key, img };
    img.onload = () => {
      const done = () => {
        if (pending && pending.img === img) pending = null;
        ready.add(key);
        update();
      };
      if (img.decode) img.decode().then(done, done);
      else done();
    };
    img.onerror = () => {
      if (pending && pending.img === img) pending = null;
      broken.add(key);
    };
    img.src = urlOf(key);
  }

  function update() {
    queued = false;
    if (BG === null) {
      updateMenu(null);
      if (!allOff) loadVersions();
      return;
    }
    const div = document.getElementById('cages_div');
    const bg = div ? div.style.backgroundImage : '';
    if (bg !== lastBg) {
      lastBg = bg;
      lastKey = bg ? keyOf(bg) : null;
    }
    const key = lastKey;
    updateMenu(key);

    if (!key || allOff || off.has(key) || broken.has(key)) {
      cancel();
      show(null);
      return;
    }
    if (ready.has(key)) {
      cancel();
      show(key);
      return;
    }
    show(null);
    preload(key);
  }

  function schedule() {
    if (queued) return;
    queued = true;
    requestAnimationFrame(update);
  }

  function toggle(key) {
    if (!key) return;
    off = readOff();
    if (off.has(key)) off.delete(key);
    else off.add(key);
    setSetting('off', [...off]);
    update();
  }

  function enableLocations() {
    off = new Set();
    setSetting('off', []);
    update();
  }

  function setAllOff(value) {
    allOff = value;
    setSetting('allOff', value);
    update();
  }

  function updateMenu(key) {
    if (!canMenu || !canUnregister) return;
    const state = [key, allOff, key && off.has(key), off.size].join('|');
    if (state === menuState) return;
    menuState = state;
    menu.forEach((id) => GM_unregisterMenuCommand(id));
    menu = [];
    const add = (label, fn) => menu.push(GM_registerMenuCommand(label, fn));

    if (allOff) {
      add('Включить анимацию везде', () => setAllOff(false));
      return;
    }
    if (key) {
      add(off.has(key) ? 'Включить анимацию на этой локации' : 'Выключить анимацию на этой локации', () => toggle(key));
    }
    add('Выключить анимацию везде', () => setAllOff(true));
    if (off.size) {
      add(`Включить выключенные локации (${off.size})`, enableLocations);
    }
  }

  if (canMenu && !canUnregister) {
    GM_registerMenuCommand('Выключить/включить анимацию на этой локации', () => toggle(lastKey));
    GM_registerMenuCommand('Выключить/включить анимацию везде', () => setAllOff(!allOff));
  }

  if (typeof GM_addValueChangeListener === 'function') {
    GM_addValueChangeListener('off', (name, oldValue, newValue, remote) => {
      if (!remote) return;
      off = new Set(Array.isArray(newValue) ? newValue : []);
      update();
    });
    GM_addValueChangeListener('allOff', (name, oldValue, newValue, remote) => {
      if (!remote) return;
      allOff = Boolean(newValue);
      update();
    });
  } else {
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) return;
      off = readOff();
      allOff = Boolean(getSetting('allOff', false));
      update();
    });
  }

  new MutationObserver(schedule).observe(document.documentElement, {
    subtree: true,
    childList: true,
    attributes: true,
    attributeFilter: ['style'],
  });

  update();
})();
