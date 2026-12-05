// Canvas helpers shared by the dashboard: LED matrix, entropy sparkline, latency Gantt.
const Draw = (() => {
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

  function fit(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || canvas.width;
    const h = canvas.clientHeight || canvas.height;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function matrix(canvas, frame) {
    const { ctx, w, h } = fit(canvas);
    ctx.clearRect(0, 0, w, h);
    const cols = 13, rows = 8;
    ctx.fillStyle = css("--mx-bg");
    ctx.fillRect(0, 0, w, h);
    const cell = Math.min(w / cols, h / rows);
    const square = css("--mx-shape") === "square";
    const ox = (w - cell * cols) / 2, oy = (h - cell * rows) / 2;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const v = (frame && frame[r * cols + c]) || 0;
        ctx.beginPath();
        if (square) ctx.rect(ox + c * cell + cell * 0.14, oy + r * cell + cell * 0.14, cell * 0.72, cell * 0.72);
        else ctx.arc(ox + c * cell + cell / 2, oy + r * cell + cell / 2, cell * 0.36, 0, Math.PI * 2);
        if (v > 0) {
          const a = 0.25 + 0.75 * (v / 7);
          ctx.fillStyle = `rgba(${css("--mx-on")}, ${a})`;
          ctx.shadowColor = `rgba(${css("--mx-on")}, 0.9)`;
          ctx.shadowBlur = +css("--mx-glow") * (v / 7);
        } else {
          ctx.fillStyle = css("--mx-off");
          ctx.shadowBlur = 0;
        }
        ctx.fill();
      }
    }
    ctx.shadowBlur = 0;
  }

  function entropy(canvas, tokens) {
    const { ctx, w, h } = fit(canvas);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = css("--cv-bg");
    ctx.fillRect(0, 0, w, h);
    if (!tokens.length) return;
    const n = Math.max(tokens.length, 60);
    const bw = w / n;
    const maxH = 2.6;
    tokens.forEach((t, i) => {
      const e = t.entropy == null ? 0 : t.entropy;
      const bh = Math.max(1, (e / maxH) * (h - 6));
      ctx.fillStyle = t.decision ? css("--warn") : t.forced ? css("--bad") : e > 1 ? css("--ent-hi") : css("--ent-lo");
      ctx.fillRect(i * bw + 0.5, h - bh, Math.max(1, bw - 1), bh);
    });
  }

  const SEG_COLORS = { queue: "--cv-shade", prefill: "--seg-catalog", decode: "--accent", dance: "--m-canon" };

  // Readable text on any fill: parse the color the canvas actually uses and pick dark or light ink.
  const _probe = document.createElement("canvas").getContext("2d");
  function inkFor(col) {
    _probe.fillStyle = "#000"; _probe.fillStyle = col;          // normalizes any CSS color to #rrggbb / rgba()
    const c = _probe.fillStyle;
    let r, g, b;
    if (c[0] === "#") { r = parseInt(c.slice(1, 3), 16); g = parseInt(c.slice(3, 5), 16); b = parseInt(c.slice(5, 7), 16); }
    else { [r, g, b] = (c.match(/\d+(\.\d+)?/g) || [0, 0, 0]).map(Number); }
    const lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
    return lum > 0.55 ? "#111" : "#fff";
  }

  function gantt(canvas, jobs) {
    const { ctx, w, h } = fit(canvas);
    ctx.clearRect(0, 0, w, h);
    ctx.font = `11px ${css("--cv-font")}`;
    if (!jobs.length) {
      ctx.fillStyle = css("--muted");
      ctx.fillText("Finished jobs appear here: where the time went, and the KV cache effect.", 6, 20);
      return;
    }
    const rows = jobs.slice(-6);
    const tmax = Math.max(...rows.map((j) => j.total_ms / 1000), 5);
    const left = 130, right = 52, rh = Math.min(22, (h - 18) / rows.length);
    const sx = (t) => left + (t / tmax) * (w - left - right);
    // axis
    ctx.strokeStyle = css("--cv-grid");
    ctx.fillStyle = css("--muted");
    const span = w - left - right;
    const step = [1, 2, 5, 10, 20, 30, 60, 120, 300].find((s) => (s / tmax) * span >= 42) || 600;
    for (let t = 0; t <= tmax; t += step) {
      ctx.beginPath(); ctx.moveTo(sx(t), 0); ctx.lineTo(sx(t), h - 14); ctx.stroke();
      ctx.fillText(`${t}s`, sx(t) - 6, h - 2);
    }
    canvas._hits = [];                                         // hover targets, in CSS pixels
    rows.forEach((j, r) => {
      const y = r * rh + 2;
      ctx.fillStyle = css("--text");
      canvas._hits.push({ x0: 0, x1: left - 44, y0: y, y1: y + rh, job: j });   // the label: the whole job
      const label = (j.text || "").slice(0, 11) + ((j.text || "").length > 11 ? "…" : "");
      ctx.fillText(label, 4, y + rh * 0.65);
      (j.segments || []).forEach((s) => {
        let col = SEG_COLORS[s.name] || (s.name === "dance" ? "--m-canon" : "--ok");
        if (col.startsWith("--")) col = css(col);
        ctx.fillStyle = col;
        const x0 = sx(s.t0), x1 = Math.max(sx(s.t1), x0 + 2);
        ctx.fillRect(x0, y + 2, x1 - x0, rh - 6);
        canvas._hits.push({ x0, x1, y0: y + 2, y1: y + rh - 4, seg: s, job: j });
        if (x1 - x0 > 46) {
          ctx.fillStyle = inkFor(col);
          ctx.fillText(s.name, x0 + 3, y + rh * 0.62);
        }
      });
      ctx.fillStyle = css("--muted");
      ctx.fillText(`${(j.total_ms / 1000).toFixed(1)}s`, w - right + 4, y + rh * 0.65);
      if (j.cache_n) {
        ctx.fillStyle = css("--seg-catalog");
        ctx.fillText(`♻${j.cache_n}`, left - 40, y + rh * 0.65);
      }
    });
  }

  return { fit, matrix, entropy, gantt, css };
})();
