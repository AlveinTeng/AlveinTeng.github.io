// Tiny CPU Gaussian splat renderer for the hero background.
// Same pipeline as GaussForge: world Σ → view → Jacobian → screen Σ₂ → depth sort → α-blend.
(() => {
  const canvas = document.getElementById("splat-bg");
  const ctx = canvas.getContext("2d");
  const hud = document.getElementById("hud");
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

  const PALETTE = [
    [94, 234, 212],
    [56, 189, 248],
    [129, 140, 248],
    [192, 132, 252],
    [244, 114, 182],
    [251, 191, 36],
  ];

  // Pre-rendered unit Gaussian sprite per color; sprite half-size = 3σ.
  const SPRITE = 64;
  const sprites = PALETTE.map(([r, g, b]) => {
    const c = document.createElement("canvas");
    c.width = c.height = SPRITE;
    const s = c.getContext("2d");
    const grad = s.createRadialGradient(SPRITE / 2, SPRITE / 2, 0, SPRITE / 2, SPRITE / 2, SPRITE / 2);
    for (let i = 0; i <= 12; i++) {
      const t = i / 12;
      grad.addColorStop(t, `rgba(${r},${g},${b},${Math.exp(-0.5 * (3 * t) ** 2)})`);
    }
    s.fillStyle = grad;
    s.fillRect(0, 0, SPRITE, SPRITE);
    return c;
  });

  const rand = (a, b) => a + Math.random() * (b - a);
  const gauss = () => {
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  const norm = (v) => {
    const l = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / l, v[1] / l, v[2] / l];
  };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

  // Scene: Gaussians strung along a trefoil knot, elongated along the tangent.
  const knot = (t) => [
    Math.sin(t) + 2 * Math.sin(2 * t),
    Math.cos(t) - 2 * Math.cos(2 * t),
    -Math.sin(3 * t),
  ];
  const N = innerWidth < 700 ? 420 : 900;
  const splats = [];
  for (let i = 0; i < N; i++) {
    const t = (i / N) * Math.PI * 2 + rand(-0.01, 0.01);
    const p = knot(t);
    const q = knot(t + 0.01);
    const tangent = norm([q[0] - p[0], q[1] - p[1], q[2] - p[2]]);
    let side = norm(cross(tangent, [0.3, 1, 0.2]));
    const up = cross(tangent, side);
    const jitter = 0.32;
    const mean = [
      (p[0] + gauss() * jitter) * 0.42,
      (p[1] + gauss() * jitter) * 0.42,
      (p[2] + gauss() * jitter) * 0.42,
    ];
    const sAlong = rand(0.05, 0.16);
    const sSide = rand(0.015, 0.05);
    const sUp = rand(0.01, 0.04);
    const ci = (Math.floor((t / (Math.PI * 2)) * PALETTE.length * 2) % PALETTE.length + PALETTE.length) % PALETTE.length;
    splats.push({
      mean,
      axes: [
        tangent.map((x) => x * sAlong),
        side.map((x) => x * sSide),
        up.map((x) => x * sUp),
      ],
      iso: Math.max(sAlong, sSide, sUp),
      sprite: ci,
      opacity: rand(0.35, 0.85),
    });
  }

  const state = {
    yaw: 0.6,
    pitch: 0.25,
    targetYaw: 0.6,
    targetPitch: 0.25,
    dist: 5.9,
    lod: false,
    dragging: false,
    lastX: 0,
    lastY: 0,
    fade: 1,
    hover: 0, // smoothed 0..1 strength, fades in/out like yaw
    hoverTarget: 0,
    mx: -999,
    my: -999, // raw pointer, CSS px
    smx: -999,
    smy: -999, // smoothed pointer (same lerp idiom as yaw/pitch)
    hoverCount: 0, // splats inside the hover field this frame (HUD)
  };

  // Hover field: itself a Gaussian in screen space, centred on the cursor.
  // Beyond 3σ the weight is < 0.012, so those splats skip the exp() entirely
  // — same early-out idea as tile/frustum culling in the CUDA renderer.
  const HOVER_SIGMA = 90; // px
  const HOVER_CUTOFF = 3 * HOVER_SIGMA;
  const HOVER_PUSH = 0.45; // displacement ∝ δ·w (gradient-of-Gaussian shape)
  const HOVER_COV_BOOST = 0.9; // Σ₂ ← Σ₂·(1 + 0.9w)
  const HOVER_ALPHA_BOOST = 0.85; // α ← min(0.99, α·(1 + 0.85w))

  let W = 0, H = 0, dpr = 1;
  function resize() {
    dpr = Math.min(devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    W = rect.width || innerWidth;
    H = rect.height || innerHeight;
    canvas.width = Math.floor(W * dpr);
    canvas.height = Math.floor(H * dpr);
  }
  addEventListener("resize", resize);
  resize();

  const projected = new Array(N);
  let drawn = 0;
  let frameMs = 0;

  function render() {
    const t0 = performance.now();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // View rotation: yaw around Y then pitch around X (world → camera).
    const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
    const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
    const rot = (v) => {
      const x1 = cy * v[0] + sy * v[2];
      const z1 = -sy * v[0] + cy * v[2];
      const y2 = cp * v[1] - sp * z1;
      const z2 = sp * v[1] + cp * z1;
      return [x1, y2, z2];
    };

    const f = Math.min(W * 1.3, H) * 0.95;
    const cx = W * 0.5;
    const cyScreen = H * 0.48;
    const farDepth = state.dist + 0.35;
    let count = 0;
    let hoverCount = 0;
    const hoverEff = state.hover * state.fade;

    for (let i = 0; i < N; i++) {
      const g = splats[i];
      const pc = rot(g.mean);
      const z = state.dist - pc[2];
      if (z < 0.2) continue;

      // Σ₂ = Σ_k (J a_k)(J a_k)ᵀ, with J the perspective Jacobian at the mean.
      let a = 0.3, b = 0, c = 0.3;
      const far = state.lod && z > farDepth;
      if (far) {
        const s = (f * g.iso) / z;
        a += s * s;
        c += s * s;
      } else {
        for (let k = 0; k < 3; k++) {
          const ac = rot(g.axes[k]);
          const ju = (f / z) * ac[0] + ((f * pc[0]) / (z * z)) * ac[2];
          const jv = -((f / z) * ac[1] + ((f * pc[1]) / (z * z)) * ac[2]);
          a += ju * ju;
          b += ju * jv;
          c += jv * jv;
        }
      }

      const mid = 0.5 * (a + c);
      const det = Math.sqrt(Math.max(0, 0.25 * (a - c) * (a - c) + b * b));
      const l1 = mid + det;
      const l2 = Math.max(mid - det, 0.05);
      const r1 = 3 * Math.sqrt(l1);
      if (state.lod && r1 < 4.5) continue;

      let x = cx + (f * pc[0]) / z;
      let y = cyScreen - (f * pc[1]) / z;
      let s1 = Math.sqrt(l1);
      let s2 = Math.sqrt(l2);
      let alpha = g.opacity * (far ? 0.85 : 1);

      // Hover: perturb the *projected* splat (μ₂, Σ₂, α) only — z is
      // untouched, so the depth sort below stays valid. w is a Gaussian
      // centred on the smoothed cursor. Displacement ∝ δ·w has the
      // gradient-of-Gaussian shape: 0 at the cursor (no direction-flip
      // jitter), peak at d = σ, → 0 far away.
      if (hoverEff > 0.001) {
        const dx = x - state.smx;
        const dy = y - state.smy;
        const d2 = dx * dx + dy * dy;
        if (d2 < HOVER_CUTOFF * HOVER_CUTOFF) {
          const w = hoverEff * Math.exp(-d2 / (2 * HOVER_SIGMA * HOVER_SIGMA));
          const push = w * HOVER_PUSH;
          x += dx * push;
          y += dy * push;
          const sScale = Math.sqrt(1 + HOVER_COV_BOOST * w); // Σ₂×k ⇒ σ×√k
          s1 *= sScale;
          s2 *= sScale;
          alpha = Math.min(0.99, alpha * (1 + HOVER_ALPHA_BOOST * w));
          hoverCount++;
        }
      }
      const rr = 3 * s1;
      if (x < -rr || x > W + rr || y < -rr || y > H + rr) continue;

      projected[count++] = {
        x, y, z,
        s1,
        s2,
        theta: 0.5 * Math.atan2(2 * b, a - c),
        sprite: g.sprite,
        alpha,
      };
    }

    // Hover glow: the background term, drawn before any splat blends over
    // it. Reuses sprite[0] (teal Gaussian kernel) scaled to a 3σ_h radius.
    if (hoverEff > 0.01) {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.globalAlpha = 0.1 * hoverEff;
      ctx.drawImage(sprites[0], state.smx - HOVER_CUTOFF, state.smy - HOVER_CUTOFF, HOVER_CUTOFF * 2, HOVER_CUTOFF * 2);
      ctx.globalAlpha = 1;
    }

    // Painter's order: far → near so nearer splats blend on top.
    const list = projected.slice(0, count).sort((p, q) => q.z - p.z);
    const half = SPRITE / 2;
    for (const p of list) {
      const k1 = (3 * p.s1) / half;
      const k2 = (3 * p.s2) / half;
      const co = Math.cos(p.theta), si = Math.sin(p.theta);
      ctx.setTransform(co * k1 * dpr, si * k1 * dpr, -si * k2 * dpr, co * k2 * dpr, p.x * dpr, p.y * dpr);
      ctx.globalAlpha = p.alpha * state.fade;
      ctx.drawImage(sprites[p.sprite], -half, -half);
    }
    ctx.globalAlpha = 1;
    drawn = count;
    state.hoverCount = hoverCount;
    frameMs = frameMs * 0.9 + (performance.now() - t0) * 0.1;
  }

  function updateHud() {
    if (!hud) return;
    hud.innerHTML =
      `<span>splats</span> ${N}<br>` +
      `<span>drawn</span> ${drawn}<br>` +
      `<span>sort</span> depth ↓<br>` +
      `<span>lod</span> <b class="${state.lod ? "on" : ""}">${state.lod ? "ON" : "OFF"}</b><br>` +
      `<span>hover</span> ${state.hoverCount}<br>` +
      `<span>frame</span> ${frameMs.toFixed(2)} ms`;
  }

  let running = true;
  let hudTick = 0;
  function loop() {
    if (!running) return;
    if (!state.dragging) state.targetYaw += 0.0025;
    state.yaw += (state.targetYaw - state.yaw) * 0.08;
    state.pitch += (state.targetPitch - state.pitch) * 0.08;
    state.dist = 5.9 + 0.25 * Math.sin(performance.now() * 0.0011);
    // Smooth hover pointer (0.2, snappier) + strength (0.08, same as yaw).
    state.smx += (state.mx - state.smx) * 0.2;
    state.smy += (state.my - state.smy) * 0.2;
    state.hover += (state.hoverTarget - state.hover) * 0.08;
    render();
    if (++hudTick % 10 === 0) updateHud();
    requestAnimationFrame(loop);
  }

  // Interaction: drag anywhere on the hero to orbit.
  const hero = document.getElementById("hero");
  hero.addEventListener("pointerdown", (e) => {
    if (e.target.closest("a,button,input")) return;
    e.preventDefault();
    state.dragging = true;
    state.lastX = e.clientX;
    state.lastY = e.clientY;
    document.body.classList.add("is-dragging");
  });
  addEventListener("pointermove", (e) => {
    // Hover tracking: mouse/pen only, mapped into canvas-local coordinates
    // so it stays accurate as the hero scrolls.
    if (e.pointerType === "mouse" || e.pointerType === "pen" || !e.pointerType) {
      const rect = canvas.getBoundingClientRect();
      const lx = e.clientX - rect.left;
      const ly = e.clientY - rect.top;
      const inside = lx >= -HOVER_CUTOFF && lx <= rect.width + HOVER_CUTOFF
        && ly >= -HOVER_CUTOFF && ly <= rect.height + HOVER_CUTOFF;
      if (inside) {
        state.mx = lx;
        state.my = ly;
        if (state.smx < -900) {
          state.smx = lx;
          state.smy = ly;
        }
        state.hoverTarget = 1;
      } else {
        state.hoverTarget = 0;
      }
    }
    if (!state.dragging) return;
    state.targetYaw += (e.clientX - state.lastX) * 0.006;
    state.targetPitch = Math.max(-1.2, Math.min(1.2, state.targetPitch + (e.clientY - state.lastY) * 0.006));
    state.lastX = e.clientX;
    state.lastY = e.clientY;
  });
  addEventListener("pointerup", () => {
    state.dragging = false;
    document.body.classList.remove("is-dragging");
  });
  document.addEventListener("mouseleave", () => (state.hoverTarget = 0));
  addEventListener("blur", () => (state.hoverTarget = 0));

  document.addEventListener("visibilitychange", () => {
    running = !document.hidden;
    if (running && !reduceMotion) loop();
  });

  window.SplatBG = {
    toggleLod() {
      state.lod = !state.lod;
      updateHud();
      if (reduceMotion) render();
      return state.lod;
    },
    get lod() { return state.lod; },
  };

  if (reduceMotion) {
    render();
    updateHud();
  } else {
    loop();
  }
})();
