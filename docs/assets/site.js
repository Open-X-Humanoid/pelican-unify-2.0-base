'use strict';
(() => {
  const one = (selector, root = document) => root.querySelector(selector);
  const all = (selector, root = document) => Array.from(root.querySelectorAll(selector));
  const bind = (selector, event, fn) => all(selector).forEach(node => node.addEventListener(event, fn));
  let zh = new URLSearchParams(location.search).get('lang') === 'zh';
  // Share one step selector between the hero and its enlarged view.
  const transport = one('.concept .task-controls');
  for (const slot of all('[data-coffee-controls]')) slot.replaceWith(transport.cloneNode(true));
  const localized = all('[data-zh],[data-alt],[data-label]').map(node => ({
    node, text: node.textContent, label: node.getAttribute('aria-label'), alt: node.getAttribute('alt')
  }));
  const strings = (en, cn) => zh ? cn : en;
  const toUrl = link => {
    const url = new URL(link.href);
    if (zh) url.searchParams.set('lang', 'zh');
    else url.searchParams.delete('lang');
    return url;
  };
  function translate() {
    document.documentElement.lang = strings('en', 'zh-CN');
    for (const {node, text, label, alt} of localized) {
      if (node.hasAttribute('data-zh')) node.textContent = strings(text, node.dataset.zh);
      if (node.hasAttribute('data-label')) node.setAttribute('aria-label', strings(label, node.dataset.label));
      if (node.hasAttribute('data-alt')) node.alt = strings(alt, node.dataset.alt);
    }
    const lang = one('.lang span');
    lang.textContent = strings('中文', 'EN');
    lang.lang = strings('zh-CN', 'en');
    paintCoffee(true);
    controllers.forEach(render => render());
  }
  bind('.lang', 'click', () => {
    zh = !zh;
    translate();
    // A local file viewer may not allow changing the query, but still supports translations.
    try { history.replaceState(null, '', toUrl(location)); } catch {}
  });

  // Keep the current section and the mobile menu in sync.
  const menu = one('nav');
  if (menu) {
    const toggle = one('.nav-toggle');
    const links = all('a', menu);
    const sections = links.map(link => one(link.hash));
    function openMenu(open) {
      menu.classList.toggle('open', open);
      toggle.setAttribute('aria-expanded', String(open));
    }
    toggle.addEventListener('click', () => openMenu(!menu.classList.contains('open')));
    document.addEventListener('click', event => {
      if (!toggle.contains(event.target)) openMenu(false);
    });
    document.addEventListener('keydown', event => {
      if (event.key === 'Escape' && menu.classList.contains('open')) {
        openMenu(false);
        toggle.focus();
      }
    });
    document.addEventListener('focusin', e => {
      if (!e.target.closest('.site-header')) openMenu(false);
    });
    let last = -1;
    function highlight() {
      let i = Math.max(0, sections.findLastIndex(el => el.getBoundingClientRect().top <= 135));
      if (innerHeight + scrollY > document.documentElement.scrollHeight - 4) i = links.length - 1;
      if (i !== last) {
        if (last >= 0) links[last].removeAttribute('aria-current');
        links[i].setAttribute('aria-current', 'location');
        last = i;
      }
    }
    addEventListener('scroll', highlight, {passive:true});
    addEventListener('resize', highlight);
    addEventListener('load', highlight);
    highlight();
  }

  const controllers = [];
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const explain = one('.concept-dialog');
  const inline = all('main video[data-coffee]');
  const enlarged = one('video', explain);
  const toggleCoffee = one('.coffee-zoom');
  const chapters = [
    {
      tool:['Coffee scoop','量勺'],
      prompt:['Scoop the coffee grounds into the filter.','用量勺把咖啡粉舀进滤杯。']
    },
    {
      tool:['Copper kettle','铜制细口壶'],
      prompt:['Pour water over the grounds in a circle.','用细口壶绕圈向咖啡粉注水。']
    },
    {
      tool:['Glass carafe','玻璃分享壶'],
      prompt:['Pour the coffee into the blue cup.','把咖啡倒进蓝色杯子。']
    }
  ];
  const buttons = all('button[data-step]');
  const tools = all('[data-tool]');
  const caption = one('.modal-steps p');
  const timelines = all('.coffee-timeline input');
  const starts = [0, 5.6, 14, 22];
  const total = starts.at(-1);
  // A seek directly to the final frame can stall the browser's loop. Leave
  // one frame to decode after a jump, without shortening normal playback.
  const lastSeek = total - 2 * Number(timelines[0].step);
  const alignVideo = video => { video.currentTime = Math.min(cursor, lastSeek); };
  const visibility = new Map(inline.map(v => [v, 0]));
  let active = null, cursor = motion.matches ? .48 : 0, step = -1;
  let held = motion.matches, animation = 0, scrubbing = false;
  let meters = [], lastSecond = -1;
  const clock = seconds => '0:' + String(Math.floor(seconds)).padStart(2,'0');

  // Start at twelve o'clock and follow the exact outline of the translated label.
  function fitMeter(svg) {
    const {width:w,height:h} = svg.getBoundingClientRect();
    if (!w || !h) return;
    const r = h / 2;
    const d = 'M' + w/2 + ' 0H' + (w-r) + 'A' + r + ' ' + r + ' 0 0 1 ' + (w-r) + ' ' + h +
              'H' + r + 'A' + r + ' ' + r + ' 0 0 1 ' + r + ' 0Z';
    for (const path of all('path',svg)) path.setAttribute('d',d);
  }
  const sizeObserver = new ResizeObserver(entries => {
    for (const item of entries) fitMeter(item.target);
  });
  for (const meter of all('.step-meter')) sizeObserver.observe(meter);

  function paintCoffee(force = false) {
    const index = Math.max(0, starts.findLastIndex(t => cursor >= t));
    const next = Math.min(index, chapters.length - 1);
    const changed = force || next !== step;
    if (changed) {
      step = next;
      toggleCoffee.title = held ? strings('Play simulation','播放仿真') : strings('Pause simulation','暂停仿真');
      toggleCoffee.setAttribute('aria-label',toggleCoffee.title);
      const title = strings(...chapters[step].tool);
      for (const tool of tools) tool.textContent = title;
      caption.textContent = strings(...chapters[step].prompt);
      for (const b of buttons) {
        const selected = +b.dataset.step === step;
        b.setAttribute('aria-pressed', String(selected));
        const action = !selected ? strings('Jump to step','跳转到这一步')
          : held ? strings('Play','播放') : strings('Pause','暂停');
        b.title = one('span',b).textContent + ' · ' + action;
      }
      meters = all('.task-controls [aria-pressed=true] .elapsed');
    }
    const fraction = (cursor - starts[step]) / (starts[step+1] - starts[step]);
    for (const meter of meters) meter.style.strokeDashoffset = 100*(1-fraction);
    const second = Math.floor(cursor);
    for (const slider of timelines) {
      if (slider !== document.activeElement || !scrubbing) slider.value = cursor;
      slider.style.setProperty('--played', cursor / total * 100 + '%');
      if (force || second !== lastSecond) {
        const time = clock(cursor) + ' / ' + clock(total);
        slider.nextElementSibling.textContent = time;
        slider.setAttribute('aria-valuetext', time);
      }
    }
    lastSecond = second;
  }

  function tick() {
    if (!active || active.paused || held || scrubbing) return;
    if (active.readyState && !active.seeking) cursor = active.currentTime;
    paintCoffee();
    animation = requestAnimationFrame(tick);
  }
  function seek(t) {
    cursor = Math.max(0, Math.min(lastSeek, t));
    if (active?.readyState) alignVideo(active);
    paintCoffee();
  }
  function syncCoffee() {
    let next = null;
    if (!document.hidden && !one('dialog[open]:not(.concept-dialog)')) {
      if (explain.open) next = enlarged;
      else for (const v of inline) {
        if (visibility.get(v) > (visibility.get(next) || 0)) next = v;
      }
    }
    cancelAnimationFrame(animation);
    if (active !== next) {
      if (active) {
        if (active.readyState && !active.seeking && !scrubbing) cursor = active.currentTime;
        active.pause();
      }
      active = next;
      if (active) {
        active.muted = true;
        if (!active.readyState) active.preload = 'auto';
        else alignVideo(active);
      }
    }
    paintCoffee(true);
    if (!active) return;
    if (held || scrubbing) return active.pause();
    const video = active;
    video.play().catch(error => {
      if (video !== active || error.name === 'AbortError') return;
      held = true;
      paintCoffee(true);
    });
    animation = requestAnimationFrame(tick);
  }
  for (const v of [...inline, enlarged]) {
    v.addEventListener('loadedmetadata', () => {
      if (v === active) alignVideo(v);
    });
    v.addEventListener('playing', () => {
      if (held || scrubbing || v !== active) return v.pause();
      cancelAnimationFrame(animation);
      tick();
    });
  }
  function playStep(i) {
    held = false;
    seek(starts[i]);
    syncCoffee();
  }
  function togglePlayback() {
    held = !held;
    syncCoffee();
  }
  toggleCoffee.addEventListener('click', togglePlayback);
  for (const button of buttons) {
    button.addEventListener('click', () => {
      const i = +button.dataset.step;
      if (i !== step) return playStep(i);
      togglePlayback();
    });
  }
  for (const group of all('.task-controls')) {
    const items = all('button',group);
    group.addEventListener('keydown', e => {
      const i = items.indexOf(e.target);
      const keys = {ArrowLeft:i-1, ArrowUp:i-1, ArrowRight:i+1, ArrowDown:i+1, Home:0, End:items.length-1};
      if (i < 0 || !Object.hasOwn(keys,e.key)) return;
      e.preventDefault();
      const target = items[(keys[e.key] + items.length) % items.length];
      playStep(+target.dataset.step);
      target.focus({preventScroll:true});
    });
  }
  explain.addEventListener('keydown', event => {
    if (event.target.closest('input, [data-step]')) return;
    if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft') return;
    event.preventDefault();
    playStep((step + (event.key === 'ArrowLeft' ? -1 : 1) + chapters.length) % chapters.length);
  });
  for (const bar of timelines) {
    bar.addEventListener('pointerdown', e => {
      bar.setPointerCapture(e.pointerId);
      scrubbing = true;
      syncCoffee();
    });
    bar.addEventListener('input', () => seek(+bar.value));
    bar.addEventListener('lostpointercapture', () => {
      scrubbing = false;
      syncCoffee();
    });
  }
  bind('[data-coffee-expand]', 'click', () => explain.showModal());
  const inView = new IntersectionObserver(entries => {
    for (const e of entries) visibility.set(e.target,e.isIntersecting ? e.intersectionRatio : 0);
    syncCoffee();
  },{threshold:[0,.1,.5,1]});
  inline.forEach(v => inView.observe(v));
  for (const d of all('dialog')) {
    new MutationObserver(syncCoffee).observe(d,{attributes:true,attributeFilter:['open']});
  }
  document.addEventListener('visibilitychange',syncCoffee);
  motion.addEventListener('change', () => {
    held = motion.matches;
    syncCoffee();
  });

  // Align each label with its icon, always below the score panel.
  const scoreBand = one('.stat-band');
  const header = one('.site-header');
  let activeHelp, hideTimer;
  function positionHelp() {
    if (!activeHelp) return;
    const {button, tip} = activeHelp;
    const rect = button.getBoundingClientRect();
    if (rect.bottom <= header.getBoundingClientRect().bottom || rect.top >= innerHeight) return closeHelp();
    const center = rect.left + rect.width / 2;
    const left = Math.max(12, Math.min(center - tip.offsetWidth / 2, document.documentElement.clientWidth - tip.offsetWidth - 12));
    tip.style.left = left + 'px';
    tip.style.top = (scoreBand.getBoundingClientRect().bottom + 8) + 'px';
    tip.style.setProperty('--tip-x', (center - left - 1) + 'px');
  }
  function closeHelp() {
    clearTimeout(hideTimer);
    if (!activeHelp) return;
    activeHelp.tip.hidden = true;
    activeHelp.button.setAttribute('aria-expanded', 'false');
    activeHelp = null;
  }
  for (const root of all('.metric-help')) {
    const button = one('button', root);
    const tip = one('[role="tooltip"]', root);
    function show(reveal = false) {
      closeHelp();
      activeHelp = {root, button, tip};
      button.setAttribute('aria-expanded', 'true');
      tip.hidden = false;
      positionHelp();
      // Scroll only on explicit activation or keyboard focus, never on hover.
      if (reveal) {
        const excess = tip.getBoundingClientRect().bottom + 8 - innerHeight;
        if (excess > 0) window.scrollBy({top:excess, behavior:'instant'});
        positionHelp();
      }
    }
    root.addEventListener('pointerenter', e => {
      if (e.pointerType === 'mouse') show();
    });
    root.addEventListener('pointerleave', e => {
      // Allow a brief crossing from the icon to the label without blocking the score link.
      if (e.pointerType === 'mouse' && activeHelp?.root === root) hideTimer = setTimeout(closeHelp, 220);
    });
    button.addEventListener('focus', () => {
      if (button.matches(':focus-visible')) show(true);
    });
    button.addEventListener('blur', () => {
      if (activeHelp?.root === root) closeHelp();
    });
    button.addEventListener('click', e => {
      if (activeHelp?.root !== root || e.pointerType === 'mouse') show(true);
      else closeHelp();
    });
  }
  document.addEventListener('pointerdown', e => {
    if (activeHelp && !activeHelp.root.contains(e.target)) closeHelp();
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') closeHelp();
  });
  addEventListener('resize', positionHelp);
  addEventListener('scroll', positionHelp, {passive:true});

  // Draw once at startup and update the labels in place on language change.
  controllers.push(initBenchmarks(strings));

  controllers.push(setupReport(strings,motion));
  all('dialog').forEach(d => {
    one('.close',d).addEventListener('click', () => d.close());
    d.addEventListener('click',e => {
      const box = d.getBoundingClientRect();
      if (e.target === d && (e.clientX < box.left || e.clientX > box.right || e.clientY < box.top || e.clientY > box.bottom)) d.close();
    });
  });
  translate();
})();
