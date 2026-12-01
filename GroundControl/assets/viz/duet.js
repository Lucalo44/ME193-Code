// Choreography timeline (one robot: LEGS, WAIST, ARMS) + a front view of the robot. Plays the compiled timeline locally
// against the board's clock (offset from server_now), so no per-frame events
// are needed; measured keyframe errors arrive as dance.kf and are drawn as ticks.
const Duet = (() => {
  const MODES = ["unison", "mirror", "call_response", "canon", "solo_car", "solo_lego"];
  // The planner still writes car/lego: on the one robot they are the legs and the arms.
  const MODE_NAMES = { unison: "unison", mirror: "mirror", call_response: "call & response", canon: "canon",
                       solo_car: "legs solo", solo_lego: "arms solo" };
  let D = null;          // dance.timeline payload
  let kfs = [];          // dance.kf reports
  let offsetMs = 0;      // board clock - browser clock
  let done = null;
  const stage = { car: { x: 0, y: 0, yaw: 0, l: 0, r: 0 }, arms: { a: 0, b: 0, ta: 0, tb: 0, va: 0, vb: 0 },
                  waist: { ang: 0, tgt: 0, vel: 120 }, lastT: performance.now(), live: { l: 0, r: 0 } };

  function start(payload) {
    D = payload;
    kfs = [];
    done = null;
    offsetMs = payload.server_now * 1000 - Date.now();
    stage.car = { x: 0, y: 0, yaw: 0, l: 0, r: 0 };
    stage.arms = { a: 0, b: 0, ta: 0, tb: 0, va: 0, vb: 0 };
    stage.waist = { ang: 0, tgt: 0, vel: 120 };
  }
  function addKf(k) { kfs.push(k); }
  function finish(r) { done = r; }
  function setLive(d) { stage.live = { l: d.l, r: d.r }; }
  function now() { return (Date.now() + offsetMs) / 1000; }
  function elapsed() { return D ? now() - D.t_start : null; }
  function playing() { const e = elapsed(); return D && e !== null && e >= 0 && e <= D.seconds + 0.5; }

  // Current wheel speeds / arm targets from the compiled timeline at time e.
  function stateAt(e) {
    let wheels = null, pose = null, run = null, waist = null;
    for (const k of D.timelines.legs || []) {
      if (k.t > e) break;
      if (k.action === "wheels") wheels = k.params;
    }
    for (const k of D.timelines.waist || []) {
      if (k.t > e) break;
      if (k.action === "waist") waist = k.params;
    }
    for (const k of D.timelines.arms || []) {
      if (k.t > e) break;
      if (k.action === "pose") { pose = k.params; run = null; }
      else if (k.action === "run") run = k.params;
      else if (k.action === "stop") run = null;
      else if (k.action === "tank") run = { a: k.params.l, b: k.params.r };
    }
    return { wheels, pose, run, waist };
  }

  function drawTimeline(canvas) {
    // Drawn on a 150-px-tall design; a bigger (expanded) canvas scales it up uniformly.
    const fit = Draw.fit(canvas), ctx = fit.ctx;
    const k = Math.max(1, Math.min(3, fit.h / 150, fit.w / 700));
    ctx.scale(k, k);
    const w = fit.w / k;
    const oy = Math.max(0, (fit.h / k - 150) / 2);         // centre the 150-px design vertically
    ctx.translate(0, oy);
    const h = 150;
    ctx.clearRect(0, 0, w, h);
    const F = Draw.css("--cv-font");
    ctx.font = `12px ${F}`;
    if (!D) {
      ctx.fillStyle = Draw.css("--muted");
      ctx.fillText("Ask for a dance: the model writes a score, the compiler turns it into beats for the robot's legs, waist and arms.", 8, 24);
      return;
    }
    const b0 = -D.count_in, b1 = D.beats + 0.5;
    const left = 52, right = 10;
    const bx = (b) => left + ((b - b0) / (b1 - b0)) * (w - left - right);
    // car/lego are the planner's names for the legs and arms lanes
    const lanes = { car: [16, 46], legs: [16, 46], waist: [50, 74], lego: [78, 108], arms: [78, 108], figure: [78, 108] };
    // count-in
    ctx.fillStyle = Draw.css("--cv-shade");
    ctx.fillRect(bx(b0), 12, bx(0) - bx(b0), 100);
    ctx.fillStyle = Draw.css("--muted");
    for (let i = 0; i < D.count_in; i++) ctx.fillText(String(D.count_in - i), bx(-D.count_in + i) + 4, 30);
    // beat grid
    const M = D.meter || 4;                 // beats per bar (3 for a waltz)
    for (let b = Math.ceil(b0); b <= D.beats; b++) {
      ctx.strokeStyle = b % M === 0 ? Draw.css("--cv-grid-strong") : Draw.css("--cv-grid");
      ctx.lineWidth = b % M === 0 ? 1.5 : 1;
      ctx.beginPath(); ctx.moveTo(bx(b), 12); ctx.lineTo(bx(b), 112); ctx.stroke();
      if (b >= 0 && b % M === 0) { ctx.fillStyle = Draw.css("--muted"); ctx.fillText(`bar ${b / M + 1}`, bx(b) + 3, 10); }
    }
    // lane labels
    ctx.fillStyle = Draw.css("--cv-ink");
    ctx.font = `bold 12px ${F}`;
    ctx.fillText("LEGS", 6, 36);
    ctx.fillText("WAIST", 6, 66);
    ctx.fillText("ARMS", 6, 98);
    ctx.font = `12px ${F}`;
    // blocks
    for (const bl of D.blocks) {
      const [y0, y1] = lanes[bl.lane];
      const x0 = bx(bl.start), x1 = bx(bl.start + bl.beats);
      ctx.fillStyle = Draw.css(`--m-${bl.mode}`) + (bl.move === "freeze" ? "44" : "cc");
      ctx.fillRect(x0 + 1, y0, x1 - x0 - 2, y1 - y0);
      ctx.fillStyle = Draw.css("--cv-on-block");
      if (x1 - x0 > 34) ctx.fillText(bl.move, x0 + 5, y0 + 19);
    }
    // waist: the twist angle over time (-45..45 deg), drawn as a line through the lane
    const wl = (D.timelines.waist || []).filter((k) => k.action === "waist");
    if (wl.length) {
      const [y0, y1] = lanes.waist, ym = (y0 + y1) / 2, yk = (y1 - y0) / 2 / 45;
      ctx.strokeStyle = Draw.css("--cv-grid"); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(bx(0), ym); ctx.lineTo(bx(D.beats), ym); ctx.stroke();
      ctx.strokeStyle = Draw.css("--accent"); ctx.lineWidth = 2;
      ctx.beginPath();
      let prev = 0;
      ctx.moveTo(bx(0), ym);
      for (const k of wl) { ctx.lineTo(bx(k.beat), ym - prev * yk); ctx.lineTo(bx(k.beat), ym - k.params.angle * yk); prev = k.params.angle; }
      ctx.lineTo(bx(D.beats), ym - prev * yk);
      ctx.stroke();
    }
    // measured ticks + error strip
    const spb = D.spb;
    for (const k of kfs) {
      if (!k.motion || k.err_ms == null) continue;
      const lane = lanes[k.performer] || lanes.legs;
      const xc = bx(k.beat), xa = bx(k.beat + k.err_ms / 1000 / spb);
      const a = Math.abs(k.err_ms);
      const col = a < 40 ? Draw.css("--ok") : a < 80 ? Draw.css("--warn") : Draw.css("--bad");
      ctx.strokeStyle = Draw.css("--cv-tick"); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(xc, lane[1] - 6); ctx.lineTo(xc, lane[1]); ctx.stroke();
      ctx.strokeStyle = col; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(xa, lane[1] - 10); ctx.lineTo(xa, lane[1] + 2); ctx.stroke();
      // magnified strip: 0..150 ms -> 0..26 px
      const sh = Math.min(26, (a / 150) * 26);
      ctx.fillStyle = col;
      ctx.fillRect(xc - 1 + (k.performer === "arms" ? 2 : k.performer === "waist" ? 0 : -2), 140 - sh, 2, sh);
    }
    ctx.fillStyle = Draw.css("--muted");
    ctx.font = `10px ${F}`;
    ctx.fillText("sync error", 2, 128);
    ctx.fillText("(0-150 ms)", 2, 140);
    // playhead
    const e = elapsed();
    if (e !== null) {
      const beat = e / spb - D.count_in;
      if (beat >= b0 && beat <= b1) {
        ctx.strokeStyle = Draw.css("--cv-playhead");
        ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(bx(beat), 8); ctx.lineTo(bx(beat), 114); ctx.stroke();
      }
    }
  }

  function step(dt) {
    let l = stage.live.l, r = stage.live.r;
    if (playing() && D.where !== "matrix") {
      const st = stateAt(elapsed());
      if (st.wheels) { l = st.wheels.l; r = st.wheels.r; } else { l = r = 0; }
      if (st.pose) { stage.arms.ta = st.pose.a; stage.arms.tb = st.pose.b; stage.arms.va = st.pose.speed * 6; stage.arms.vb = st.pose.speed * 6; }
      stage.arms.run = st.run;
      if (st.waist) { stage.waist.tgt = st.waist.angle; stage.waist.vel = st.waist.speed * 4; }
    } else {
      stage.arms.run = null;
      stage.arms.ta = 0; stage.arms.tb = 0; stage.arms.va = stage.arms.vb = 240;
      stage.waist.tgt = 0; stage.waist.vel = 120;
    }
    { const W = stage.waist, d = W.tgt - W.ang, m = W.vel * dt; W.ang = Math.abs(d) <= m ? W.tgt : W.ang + Math.sign(d) * m; }
    // differential drive, same constants as hal/__init__.py
    const V = 0.4, TRACK = 0.12;
    const vl = (l / 255) * V, vr = (r / 255) * V;
    const v = (vl + vr) / 2, wz = (vr - vl) / TRACK;
    const c = stage.car;
    c.yaw += wz * dt;
    c.x += v * Math.cos(c.yaw) * dt;
    c.y += v * Math.sin(c.yaw) * dt;
    c.x = Math.max(-0.4, Math.min(0.4, c.x));
    c.y = Math.max(-0.22, Math.min(0.22, c.y));
    c.l = l; c.r = r;
    const A = stage.arms;
    if (A.run) {
      A.a += A.run.a * 6 * dt; A.b += A.run.b * 6 * dt;
    } else {
      const mv = (cur, tgt, vel) => { const d = tgt - cur, m = vel * dt; return Math.abs(d) <= m ? tgt : cur + Math.sign(d) * m; };
      A.a = mv(A.a, A.ta, A.va || 240); A.b = mv(A.b, A.tb, A.vb || 240);
    }
  }

  function drawStage(canvas) {
    const t = performance.now();
    const dt = Math.min(0.05, (t - stage.lastT) / 1000);
    stage.lastT = t;
    step(dt);
    const fit = Draw.fit(canvas), ctx = fit.ctx;
    const k = Math.max(1, Math.min(fit.w / 420, fit.h / 190));    // scale up when expanded
    ctx.scale(k, k);
    const w = fit.w / k, h = fit.h / k;
    const F = Draw.css("--cv-font");
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = Draw.css("--stage-bg");
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = Draw.css("--stage-grid");
    for (let x = 0; x < w; x += 24) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
    for (let y = 0; y < h; y += 24) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }
    // One robot, front view: wheels for legs, a waist that twists, two arms on the torso.
    // The robot slides with its wheels; a spin shows as the torso turning edge-on.
    const scale = 260, c = stage.car;
    const cx = w * 0.5 + Math.max(-1, Math.min(1, c.x / 0.4)) * w * 0.3, gy = h - 26;
    const face = Math.cos(c.yaw);                            // 1 = facing us, 0 = edge-on (mid-spin)
    const tw = (stage.waist.ang * Math.PI) / 180;            // waist twist
    const wheel = (x, s) => { ctx.fillStyle = s > 0 ? Draw.css("--wheel-fwd") : s < 0 ? Draw.css("--wheel-back") : Draw.css("--wheel-idle");
                              ctx.fillRect(x - 7, gy - 14, 14, 28); };
    ctx.save();
    ctx.translate(cx, 0);
    // legs: base + two wheels
    ctx.fillStyle = Draw.css("--car-body"); ctx.strokeStyle = Draw.css("--car-line"); ctx.lineWidth = 2;
    const bw = 64 * Math.max(0.35, Math.abs(face));
    ctx.fillRect(-bw / 2, gy - 22, bw, 14); ctx.strokeRect(-bw / 2, gy - 22, bw, 14);
    wheel(-bw / 2 - 4, c.l); wheel(bw / 2 + 4, c.r);
    // waist joint
    ctx.fillStyle = Draw.css("--car-line");
    ctx.beginPath(); ctx.arc(0, gy - 28, 6, 0, Math.PI * 2); ctx.fill();
    // torso: twists at the waist (shifts and narrows), carries the arms and the head
    const tx = Math.sin(tw) * 14, tW = 52 * Math.max(0.3, Math.abs(face * Math.cos(tw)));
    const ty = gy - 34, tH = 58;
    ctx.fillStyle = Draw.css("--lego-body"); ctx.strokeStyle = Draw.css("--lego-arm");
    ctx.fillRect(tx - tW / 2, ty - tH, tW, tH); ctx.strokeRect(tx - tW / 2, ty - tH, tW, tH);
    ctx.beginPath(); ctx.arc(tx, ty - tH - 12, 11, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    const arm = (side, ang) => {
      // 0 deg = hanging down; positive raises it outward (A = left, B = right)
      ctx.save(); ctx.translate(tx + side * (tW / 2 + 4), ty - tH + 8);
      ctx.rotate((side * ang * Math.PI) / 180);
      ctx.fillStyle = Draw.css("--lego-arm");
      ctx.fillRect(-4, 0, 8, 46);
      ctx.restore();
    };
    arm(-1, stage.arms.a);
    arm(1, stage.arms.b);
    ctx.restore();
    ctx.fillStyle = Draw.css("--cv-ink"); ctx.font = `11px ${F}`;
    const perf = (D && D.performers) || {};
    const sim = (n) => (perf[n] && perf[n].kind === "sim" ? " (sim)" : "");
    ctx.fillText(`legs: wheels${sim("legs")}`, 8, h - 34);
    ctx.fillText(`waist: ${Math.round(stage.waist.ang)}°${sim("waist")}`, 8, h - 20);
    ctx.fillText(`arms A/B: ${Math.round(stage.arms.a)}° / ${Math.round(stage.arms.b)}°${sim("arms")}`, 8, h - 6);
    if (D && D.quality) {
      ctx.textAlign = "right";
      ctx.fillText(`${D.quality} · size ${D.amplitude}`, w - 8, h - 6);
      ctx.textAlign = "left";
    }
    if (playing()) {
      const beat = elapsed() / D.spb - D.count_in;
      ctx.fillStyle = Draw.css("--cv-ink"); ctx.font = `bold 16px ${F}`;
      ctx.fillText(beat < 0 ? `count-in ${Math.ceil(-beat)}` : `beat ${Math.floor(beat) + 1} / ${D.beats}`, 8, 20);
      if (D.where === "matrix") { ctx.font = `13px ${F}`; ctx.fillText("dancing on the LED matrix: the robot stays still", 8, 40); }
      else if (D.where === "all") { ctx.font = `13px ${F}`; ctx.fillText("the robot + the stick figure on the LED matrix", 8, 40); }
    }
  }

  function readout() {
    if (!done && !D) return "–";
    if (!done) return playing() ? "playing…" : "–";
    const p = done.performers || {};
    const f = (x) => (x == null ? "–" : `${x} ms`);
    return `max err ${f(done.max_sync_error_ms)} · mean ${f(done.mean_sync_error_ms)} · legs↔arms gap ${f(done.max_gap_ms)}` +
      (done.completed ? "" : " · STOPPED");
  }

  return { start, addKf, finish, setLive, drawTimeline, drawStage, readout, MODES, MODE_NAMES, get: () => D };
})();
