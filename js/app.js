(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const get = (obj, path) => path.split(".").reduce((o, k) => (o ? o[k] : undefined), obj);
  const esc = (s) => String(s).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));

  const qpLang = new URLSearchParams(location.search).get("lang");
  let lang = CONTENT[qpLang] ? qpLang
    : localStorage.getItem("lang") || (navigator.language.startsWith("zh") ? "zh" : "en");
  let T = CONTENT[lang];

  /* ---------- reveal on scroll ---------- */
  const revealObs = new IntersectionObserver(
    (entries) => entries.forEach((e) => {
      if (e.isIntersecting) {
        e.target.classList.add("in");
        revealObs.unobserve(e.target);
      }
    }),
    { threshold: 0.12 }
  );
  const observeReveals = () => $$(".reveal:not(.in)").forEach((el) => revealObs.observe(el));

  /* ---------- spotlight cards ---------- */
  document.addEventListener("pointermove", (e) => {
    const card = e.target.closest(".spot");
    if (!card) return;
    const r = card.getBoundingClientRect();
    card.style.setProperty("--mx", `${e.clientX - r.left}px`);
    card.style.setProperty("--my", `${e.clientY - r.top}px`);
  });

  /* ---------- counters ---------- */
  const countObs = new IntersectionObserver((entries) => entries.forEach((e) => {
    if (!e.isIntersecting) return;
    const el = e.target;
    const target = parseFloat(el.dataset.value);
    const dec = parseInt(el.dataset.decimals, 10);
    const start = performance.now();
    const dur = 1400;
    const step = (now) => {
      const p = Math.min(1, (now - start) / dur);
      const eased = 1 - Math.pow(1 - p, 4);
      el.textContent = (target * eased).toFixed(dec);
      if (p < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
    countObs.unobserve(el);
  }), { threshold: 0.5 });

  function renderStats() {
    const el = $("#stats");
    if (!el) return;
    el.innerHTML = T.stats.map((s) => `
      <div class="stat spot">
        <div class="stat-v mono"><span class="num" data-value="${s.value}" data-decimals="${s.decimals}">0</span><span class="suf">${s.suffix}</span></div>
        <div class="stat-l">${s.label}</div>
      </div>`).join("");
    $$("#stats .num").forEach((el) => countObs.observe(el));
  }

  /* ---------- GaussForge ---------- */
  function renderGF() {
    $("#gf-tags").innerHTML = T.gf.tags.map((t) => `<span class="tag mono">${t}</span>`).join("");

    $("#pillars").innerHTML = T.gf.pillars.map((p) => `
      <article class="pillar spot reveal">
        <span class="pillar-n mono">${p.n}</span>
        <h4>${p.t}</h4>
        <p>${p.d}</p>
        <span class="pillar-m mono">${p.m}</span>
      </article>`).join("");

    const nodes = T.gf.pipeline.map((n, i) => `
      <div class="node" style="--i:${i}">
        <b>${n.t}</b><small class="mono">${n.s}</small>
      </div>`).join(`<div class="link"><span></span></div>`);
    $("#pipeline").innerHTML = `<div class="flow">${nodes}</div>
      <div class="side mono"><span class="side-dot"></span>${T.gf.pipelineSide}</div>`;

    $("#compares").innerHTML = T.gf.compares.map((c) => `
      <figure class="compare reveal" style="--pos:50%">
        <div class="cmp-layer cmp-b"><img src="${c.ib}" alt="${esc(c.b)}"><span class="ph mono"><span>${c.b}</span><small>${T.gf.shotMissing}</small></span></div>
        <div class="cmp-layer cmp-a"><img src="${c.ia}" alt="${esc(c.a)}"><span class="ph mono"><span>${c.a}</span><small>${T.gf.shotMissing}</small></span></div>
        <div class="cmp-handle"><span></span></div>
        <span class="cmp-label l mono">${c.a}</span>
        <span class="cmp-label r mono">${c.b}</span>
        <input type="range" min="0" max="100" value="50" aria-label="${esc(c.a)} vs ${esc(c.b)}">
      </figure>`).join("");
    $$("#compares .compare").forEach((fig) => {
      const input = $("input", fig);
      input.addEventListener("input", () => fig.style.setProperty("--pos", `${input.value}%`));
      $$("img", fig).forEach((img) => {
        const mark = () => img.parentElement.classList.add("missing");
        img.addEventListener("error", mark);
        if (img.complete && img.naturalWidth === 0) mark();
      });
    });

    let active = $("#code-tabs .tab.active")?.dataset.id || T.gf.tabs[0].id;
    $("#code-tabs").innerHTML = T.gf.tabs.map((t) =>
      `<button class="tab mono${t.id === active ? " active" : ""}" data-id="${t.id}">${t.label}</button>`).join("");
    const show = (id) => {
      $$("#code-tabs .tab").forEach((b) => b.classList.toggle("active", b.dataset.id === id));
      $("#code-view").innerHTML = highlight(CODE[id]);
    };
    $$("#code-tabs .tab").forEach((b) => b.addEventListener("click", () => show(b.dataset.id)));
    show(active);
  }

  function highlight(src) {
    const KW = /\b(__global__|__device__|__host__|__shared__|__syncthreads|const|float|int|unsigned|bool|void|return|if|else|for|struct|constexpr)\b/g;
    return src.split("\n").map((line) => {
      const ci = line.indexOf("//");
      let code = ci >= 0 ? line.slice(0, ci) : line;
      const comment = ci >= 0 ? line.slice(ci) : "";
      code = esc(code)
        .replace(/\/\*.*?\*\//g, (m) => `<i class="c">${m}</i>`)
        .replace(KW, '<b class="k">$1</b>')
        .replace(/\b(\d+\.?\d*f?)\b/g, '<span class="n">$1</span>')
        .replace(/\b([a-zA-Z_]\w*)(?=\()/g, '<span class="f">$1</span>');
      return code + (comment ? `<i class="c">${esc(comment)}</i>` : "");
    }).join("\n");
  }

  /* ---------- benchmarks ---------- */
  const barObs = new IntersectionObserver((entries) => entries.forEach((e) => {
    if (!e.isIntersecting) return;
    $$(".bar-fill", e.target).forEach((b) => b.style.setProperty("--w", b.dataset.w));
    barObs.unobserve(e.target);
  }), { threshold: 0.3 });

  function renderBench() {
    $("#bench-grid").innerHTML = T.bench.groups.map((g) => {
      const max = Math.max(...g.rows.map((r) => r[1]));
      const min = Math.min(...g.rows.map((r) => r[1]));
      const ratio = max / min;
      const speed = g.ab ? "A/B" : `${ratio.toFixed(ratio >= 3 ? 1 : 2)}×`;
      const rows = g.rows.map(([label, v]) => `
        <div class="bar-row">
          <span class="bar-label">${label}</span>
          <div class="bar"><div class="bar-fill${v === min ? " best" : ""}" data-w="${Math.max(2, (v / max) * 100)}%"></div></div>
          <span class="bar-v mono">${v} ${g.unit}</span>
        </div>`).join("");
      return `<div class="bench spot reveal">
        <div class="bench-head"><h4>${g.t}</h4><span class="speed mono">${speed}</span></div>
        ${rows}
        <p class="bench-note">${g.note}</p>
      </div>`;
    }).join("");
    $$("#bench-grid .bench").forEach((el) => barObs.observe(el));
  }

  /* ---------- labs / about ---------- */
  function renderLabs() {
    $("#labs-grid").innerHTML = T.labs.items.map((l, i) => `
      <article class="lab spot reveal" style="--d:${i * 60}ms">
        <div class="lab-top mono"><span class="lab-k">${l.k}</span><span class="lab-tool">${l.tool}</span></div>
        <h4>${l.t}</h4>
        <div class="lab-m mono">${l.m}</div>
        <p>${l.d}</p>
      </article>`).join("");
  }

  function renderAbout() {
    $("#about-text").innerHTML = T.about.paras.map((p) => `<p>${p}</p>`).join("");
    $("#stack").innerHTML = T.about.stack.map((s) => `
      <div class="stack-row">
        <span class="stack-t mono">${s.t}</span>
        <div class="stack-items">${s.items.map((x) => `<span class="tag mono">${x}</span>`).join("")}</div>
      </div>`).join("");
    $("#more").innerHTML = T.about.more.map((m) => `
      <article class="more-card spot reveal">
        <h4>${esc(m.t)}</h4><p>${esc(m.d)}</p>
        ${m.links ? `<ul class="more-links">${m.links.map((l) => `<li><a href="${esc(l.href)}" target="_blank" rel="noopener">${esc(l.t)}</a><span>${esc(l.d)}</span></li>`).join("")}</ul>` : ""}
        <span class="tag mono">${esc(m.tag)}</span>
      </article>`).join("");
  }

  /* ---------- i18n ---------- */
  function applyLang() {
    T = CONTENT[lang];
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    $$("[data-i18n]").forEach((el) => { el.textContent = get(T, el.dataset.i18n) ?? ""; });
    $$("[data-i18n-html]").forEach((el) => { el.innerHTML = get(T, el.dataset.i18nHtml) ?? ""; });
    $("#lang-toggle").textContent = lang === "zh" ? "EN" : "中文";
    const resumeHref = lang === "zh" ? "assets/resume-zh.pdf?v=16" : "assets/resume.pdf?v=15";
    const resumeName = lang === "zh" ? "Mingxuan_Teng_Resume_zh.pdf" : "Mingxuan_Teng_Resume.pdf";
    $$(".resume-link").forEach((a) => {
      a.href = resumeHref;
      a.setAttribute("download", resumeName);
    });
    $("#palette-in").placeholder = T.palette.placeholder;
    renderStats();
    renderGF();
    renderBench();
    renderLabs();
    renderAbout();
    observeReveals();
    $$(".reveal").forEach((el) => {
      const r = el.getBoundingClientRect();
      if (r.top < innerHeight) el.classList.add("in");
    });
  }
  function toggleLang() {
    lang = lang === "en" ? "zh" : "en";
    localStorage.setItem("lang", lang);
    applyLang();
    termReset();
  }
  $("#lang-toggle").addEventListener("click", toggleLang);

  /* ---------- toast ---------- */
  let toastTimer;
  function toast(msg) {
    const el = $("#toast");
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 1600);
  }

  /* ---------- actions shared by terminal + palette ---------- */
  function go(hash) { document.querySelector(hash)?.scrollIntoView({ behavior: "smooth" }); }
  function toggleLod() {
    const on = window.SplatBG?.toggleLod();
    toast(on ? T.toast.lodOn : T.toast.lodOff);
    return on;
  }
  async function copyEmail() {
    try { await navigator.clipboard.writeText(SITE.email); } catch (_) {}
    toast(T.toast.copied);
  }

  /* ---------- terminal ---------- */
  const body = $("#term-body");
  const input = $("#term-in");
  const history = [];
  let hIdx = 0;

  function print(lines, cls = "") {
    (Array.isArray(lines) ? lines : [lines]).forEach((l) => {
      const div = document.createElement("div");
      div.className = `line ${cls}`;
      div.innerHTML = l;
      body.appendChild(div);
    });
    body.scrollTop = body.scrollHeight;
  }
  function termReset() {
    body.innerHTML = "";
    print(T.terminal.welcome, "dim");
  }

  const commands = {
    help: () => print(T.terminal.help),
    whoami: () => print(T.terminal.whoami),
    gaussforge: () => { print(T.terminal.gaussforge); setTimeout(() => go("#gaussforge"), 900); },
    bench: () => { print(T.terminal.bench.map(esc), "pre"); },
    labs: () => { print(T.terminal.labs); setTimeout(() => go("#labs"), 600); },
    stack: () => print(T.terminal.stack.map(esc), "pre"),
    lod: () => print(toggleLod() ? T.terminal.lodOn : T.terminal.lodOff, "accent"),
    "nvidia-smi": () => print(T.terminal.smi.map(esc), "pre"),
    contact: () => { print(T.terminal.contact); setTimeout(() => go("#contact"), 600); },
    hire: () => print(T.terminal.hire, "accent"),
    "sudo": () => print(T.terminal.hire, "accent"),
    clear: () => (body.innerHTML = ""),
    ls: () => print("gaussforge/  labs/  bench.md  resume.pdf  contact.txt"),
  };

  function runCommand(raw) {
    raw = (raw || "").trim();
    if (!raw) return;
    history.push(raw);
    hIdx = history.length;
    print(`<span class="prompt">alvein@rtx3070:~$</span> ${esc(raw)}`);
    const cmd = raw.split(/\s+/)[0].toLowerCase();
    (commands[cmd] || (() => print(T.terminal.notFound.replace("{cmd}", esc(cmd)), "err")))();
  }

  $("#term-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runCommand(input.value);
    input.value = "";
  });

  // Clickable suggestions: one click runs the command — no typing needed.
  $$(".term-chip").forEach((chip) => {
    chip.addEventListener("click", () => runCommand(chip.dataset.cmd));
  });
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowUp" && hIdx > 0) { input.value = history[--hIdx]; e.preventDefault(); }
    if (e.key === "ArrowDown") { hIdx = Math.min(history.length, hIdx + 1); input.value = history[hIdx] || ""; }
    if (e.key === "Tab") {
      e.preventDefault();
      const m = Object.keys(commands).find((c) => c.startsWith(input.value));
      if (m) input.value = m;
    }
  });
  $("#term").addEventListener("click", () => input.focus({ preventScroll: true }));

  /* ---------- command palette ---------- */
  const pal = $("#palette");
  const palIn = $("#palette-in");
  const palList = $("#palette-list");
  let palSel = 0;
  let palItems = [];

  function palRender() {
    const q = palIn.value.toLowerCase();
    palItems = T.palette.cmds.filter(([label]) => label.toLowerCase().includes(q));
    palSel = Math.min(palSel, Math.max(0, palItems.length - 1));
    palList.innerHTML = palItems.map(([label, act], i) =>
      `<li class="${i === palSel ? "sel" : ""}" data-i="${i}"><span>${label}</span><small>${act.startsWith("#") ? "↵ jump" : "↵ run"}</small></li>`).join("");
  }
  function palOpen() { pal.hidden = false; palIn.value = ""; palSel = 0; palRender(); palIn.focus(); }
  function palClose() { pal.hidden = true; }
  function palRun(i) {
    const item = palItems[i];
    if (!item) return;
    palClose();
    const act = item[1];
    if (act.startsWith("#")) go(act);
    else if (act === "@lod") toggleLod();
    else if (act === "@lang") toggleLang();
    else if (act === "@email") copyEmail();
    else if (act === "@github") open(SITE.github, "_blank", "noopener");
  }
  palIn.addEventListener("input", () => { palSel = 0; palRender(); });
  palIn.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { palSel = (palSel + 1) % Math.max(1, palItems.length); palRender(); e.preventDefault(); }
    if (e.key === "ArrowUp") { palSel = (palSel - 1 + palItems.length) % Math.max(1, palItems.length); palRender(); e.preventDefault(); }
    if (e.key === "Enter") palRun(palSel);
    if (e.key === "Escape") palClose();
  });
  palList.addEventListener("click", (e) => { const li = e.target.closest("li"); if (li) palRun(+li.dataset.i); });
  pal.addEventListener("click", (e) => { if (e.target === pal) palClose(); });
  $("#palette-open").addEventListener("click", palOpen);

  document.addEventListener("keydown", (e) => {
    const typing = e.target.matches("input, textarea");
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); pal.hidden ? palOpen() : palClose(); return; }
    if (typing) return;
    if (e.key === "l" || e.key === "L") toggleLod();
    if (e.key === "/") { e.preventDefault(); palOpen(); }
  });

  /* ---------- misc ---------- */
  const video = $("#demo-video");
  const markVideo = () => $("#demo-media").classList.add("missing");
  video.addEventListener("error", markVideo);
  video.addEventListener("loadeddata", () => $("#demo-media").classList.add("ready"));
  if (video.networkState === HTMLMediaElement.NETWORK_NO_SOURCE) markVideo();

  $$("a[href^='mailto:']").forEach((a) => { a.href = `mailto:${SITE.email}`; if (a.id === "email-btn") a.textContent = SITE.email; });
  $("#year").textContent = new Date().getFullYear();
  addEventListener("scroll", () => $("#nav").classList.toggle("scrolled", scrollY > 40), { passive: true });

  applyLang();
  termReset();
})();
