(() => {
  const $ = (id) => document.getElementById(id);
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

  // ---------- stream ----------
  let es = null;

  function setConn(state, text) {
    $("conn-dot").className = "dot " + state;
    $("conn-text").textContent = text;
  }

  function disconnect() {
    if (es) { es.close(); es = null; }
  }

  function connect() {
    disconnect();
    setConn("warn", "연결 중");
    es = new EventSource("/api/stream");
    es.onopen = () => setConn("ok", "연결됨");
    es.onmessage = (e) => {
      try {
        const d = JSON.parse(e.data);
        if (d.error) { setConn("warn", "서버 오류: " + d.error); return; }
        setConn("ok", "연결됨 " + new Date(d.ts * 1000).toLocaleTimeString());
        render(d);
      } catch (err) {
        console.error("render failed", err);
      }
    };
    es.onerror = () => {
      setConn("bad", es && es.readyState === EventSource.CONNECTING ? "재연결 중" : "끊김");
    };
  }

  window.addEventListener("beforeunload", disconnect);

  // ---------- helpers ----------
  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  };
  const fmt = (v) => {
    if (v === null || v === undefined) return "-";
    if (typeof v === "boolean") return v ? "true" : "false";
    if (typeof v === "number") {
      if (Number.isInteger(v)) return String(v);
      const a = Math.abs(v);
      return a !== 0 && (a < 0.001 || a >= 1e5) ? v.toExponential(2) : v.toFixed(a < 1 ? 4 : 2);
    }
    if (typeof v === "object") return JSON.stringify(v);
    return String(v);
  };
  const entries = (o) => Object.entries(o || {}).sort((a, b) => a[0].localeCompare(b[0], undefined, { numeric: true }));
  const empty = (box, msg) => { box.replaceChildren(el("span", "empty", msg)); };

  // ---------- system ----------
  function sysMetric(label, text, pct, level) {
    const m = el("div", "m");
    m.append(el("span", "k", label));
    if (pct != null) {
      const bar = el("div", "bar"), i = el("i");
      i.style.width = Math.min(100, pct) + "%";
      if (level) i.className = level;
      bar.append(i);
      m.append(bar);
    }
    m.append(el("span", "v" + (level ? " " + level : ""), text));
    return m;
  }
  const lvl = (p, w, b) => (p >= b ? "bad" : p >= w ? "warn" : "");

  function renderSystem(s) {
    const box = $("sys");
    if (!s) { empty(box, "데이터 없음"); $("sys-sum").textContent = ""; return; }
    const frag = document.createDocumentFragment();

    (s.gpus || []).forEach((g, i) => {
      const grp = el("div", "grp");
      const vp = (g.vram_used / g.vram_total) * 100;
      grp.append(
        el("b", "", `GPU${i} ${g.name}`),
        sysMetric("VRAM", `${g.vram_used.toFixed(1)}/${g.vram_total.toFixed(0)}G`, vp, lvl(vp, 85, 95)),
        sysMetric("Util", `${g.util}%`, g.util),
        sysMetric("Temp", g.temp == null ? "-" : `${g.temp}°C`, null, g.temp == null ? "" : lvl(g.temp, 75, 85)),
      );
      if (g.power != null) {
        grp.append(sysMetric("Pwr", `${g.power.toFixed(0)}/${g.power_limit.toFixed(0)}W`, (g.power / g.power_limit) * 100));
      }
      frag.append(grp);
    });

    const c = el("div", "grp");
    c.append(
      el("b", "", "CPU"),
      sysMetric("Util", `${s.cpu.util.toFixed(0)}%`, s.cpu.util, lvl(s.cpu.util, 85, 95)),
      sysMetric("RAM", `${s.ram.used.toFixed(1)}/${s.ram.total.toFixed(0)}G`, s.ram.percent, lvl(s.ram.percent, 85, 95)),
    );
    frag.append(c);

    box.replaceChildren(frag);
    $("sys-sum").textContent = `${(s.gpus || []).length} GPU / ${s.cpu.cores} cores`;
  }

  // ---------- panels ----------
  function renderThreads(th) {
    const box = $("threads");
    const list = entries(th);
    if (!list.length) { empty(box, "등록된 thread 없음"); $("threads-sum").textContent = ""; return; }
    const groups = new Map();
    for (const [name, ok] of list) {
      const g = name.replace(/_\d+$/, "");
      if (!groups.has(g)) groups.set(g, { alive: 0, total: 0, dead: [] });
      const o = groups.get(g);
      o.total++;
      if (ok) o.alive++; else o.dead.push(name);
    }
    const frag = document.createDocumentFragment();
    let bad = 0;
    for (const [g, o] of groups) {
      const allUp = o.alive === o.total;
      if (!allUp) bad++;
      const chip = el("span", "chip" + (allUp ? "" : " dead"));
      chip.title = allUp ? "all alive" : "dead: " + o.dead.join(", ");
      chip.append(
        el("span", "dot " + (allUp ? "ok" : o.alive ? "warn" : "bad")),
        document.createTextNode(o.total > 1 ? `${g}  ${o.alive}/${o.total}` : g)
      );
      frag.append(chip);
    }
    box.replaceChildren(frag);
    $("threads-sum").textContent = bad ? `${bad}개 그룹에 죽은 thread` : "모두 정상";
  }

  // ---------- queues ----------
  const qMax = {};

  // 경과 초 -> "3.2s" / "2m05s"
  function fmtAgo(s) {
    if (typeof s !== "number") return "-";
    if (s < 60) return s.toFixed(1) + "s";
    const m = Math.floor(s / 60), r = Math.floor(s % 60);
    return m + "m" + String(r).padStart(2, "0") + "s";
  }

  function qCell(v, max, kind, ago) {
    const c = el("div", "qcell");
    const bar = el("div", "bar");
    const i = el("i");
    const ratio = max > 0 ? v / max : 0;
    i.style.width = Math.min(100, ratio * 100) + "%";
    if (kind === "put" && max >= 4 && ratio > 0.9) i.className = "bad";
    else if (kind === "get" && v === 0) i.className = "warn";
    bar.append(i);

    const lv = typeof ago !== "number" ? "" : ago >= 120 ? " bad" : ago >= 30 ? " warn" : "";
    const agoEl = el("span", "ago" + lv, fmtAgo(ago));
    agoEl.title = kind === "get" ? "마지막 get 성공 후 경과" : "마지막 put 성공 후 경과";

    c.append(bar, el("span", "", v === undefined ? "-" : String(v)), agoEl);
    return c;
  }

  function renderQueues(g, p, lastGet, lastPut) {
    const names = [...new Set([...Object.keys(g || {}), ...Object.keys(p || {})])]
      .sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
    const box = $("queues");
    if (!names.length) { empty(box, "큐 데이터 없음"); return; }
    const frag = document.createDocumentFragment();
    for (const n of names) {
      const gv = (g || {})[n], pv = (p || {})[n];
      qMax[n] = Math.max(qMax[n] || 1, gv || 0, pv || 0);
      const row = el("div", "qrow");
      row.append(
        el("span", "k", n),
        qCell(gv, qMax[n], "get", (lastGet || {})[n]),
        qCell(pv, qMax[n], "put", (lastPut || {})[n]),
      );
      row.firstChild.style.cssText = "font-family:var(--mono);font-size:12px;overflow:hidden;text-overflow:ellipsis";
      frag.append(row);
    }
    box.replaceChildren(frag);
  }

  // 항상 표시할 기본 행 (이 순서 고정, 값이 아직 없으면 "-")
  const VRAM_KEYS = ["backward", "ema", "forward", "optimizer"];
  const TIMING_KEYS = ["backward", "ema", "forward", "optimizer", "external", "total", "run"];

  // 막대 기준값은 지금까지 본 최댓값으로 유지해서 줄어들지 않게 함 (화면 흔들림 방지)
  const barMax = {};
  function renderBars(id, obj, keys, decimals) {
    const box = $(id);
    const src = obj || {};
    const list = keys
      ? keys.map((k) => [k, typeof src[k] === "number" ? src[k] : null])
      : entries(src).filter(([, v]) => typeof v === "number");
    if (!list.length) { empty(box, "데이터 없음"); return; }
    const seen = Math.max(...list.map(([, v]) => v ?? 0), 1e-12);
    barMax[id] = Math.max(barMax[id] || 0, seen);
    const frag = document.createDocumentFragment();
    for (const [k, v] of list) {
      const row = el("div", "row");
      const bar = el("div", "bar");
      const i = el("i");
      i.style.width = v == null ? "0%" : (v / barMax[id]) * 100 + "%";
      bar.append(i);
      const text = v == null ? "-" : decimals != null ? v.toFixed(decimals) : fmt(v);
      row.append(el("span", "k", k), bar, el("span", "v", text));
      frag.append(row);
    }
    box.replaceChildren(frag);
  }

  // vram: { name: { peak_gb, delta_gb, extra_gb } } (숫자 단일값도 허용)
  const gb = (x) => (typeof x === "number" ? x.toFixed(2) + "G" : "-");
  function renderVram(id, obj, keys) {
    const box = $(id);
    const src = obj || {};
    const norm = (v) => {
      if (typeof v === "number") return { peak_gb: v };
      if (v && typeof v === "object" && typeof v.peak_gb === "number") return v;
      return null;
    };
    const list = keys
      ? keys.map((k) => [k, norm(src[k])])
      : entries(src).map(([k, v]) => [k, norm(v)]).filter(([, v]) => v);
    if (!list.length) { empty(box, "데이터 없음"); return; }
    const seen = Math.max(...list.map(([, v]) => (v ? v.peak_gb : 0)), 1e-12);
    barMax[id] = Math.max(barMax[id] || 0, seen);
    const frag = document.createDocumentFragment();
    for (const [k, v] of list) {
      const row = el("div", "row");
      const bar = el("div", "bar");
      const i = el("i");
      i.style.width = v ? (v.peak_gb / barMax[id]) * 100 + "%" : "0%";
      bar.append(i);
      let text = "-";
      if (v) {
        const extra = typeof v.extra_gb === "number" ? ` (+${v.extra_gb.toFixed(2)})` : "";
        text = `${v.peak_gb.toFixed(2)}G${extra}`;
        row.title = `peak ${gb(v.peak_gb)} | delta ${gb(v.delta_gb)} | extra ${gb(v.extra_gb)}`;
      }
      row.append(el("span", "k", k), bar, el("span", "v", text));
      frag.append(row);
    }
    box.replaceChildren(frag);
  }

  function renderKV(id, obj) {
    const box = $(id);
    const list = Object.entries(obj || {});
    if (!list.length) { empty(box, "데이터 없음"); return; }
    const frag = document.createDocumentFragment();
    for (const [k, v] of list) frag.append(el("span", "k", k), el("span", "v", fmt(v)));
    box.replaceChildren(frag);
  }

  // ---------- charts ----------
  const M = { l: 48, r: 10, t: 8, b: 24 };
  function prep(cv) {
    const dpr = window.devicePixelRatio || 1;
    const w = cv.clientWidth, h = cv.clientHeight;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
      cv.width = Math.round(w * dpr);
      cv.height = Math.round(h * dpr);
    }
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }
  function frame(ctx, w, h, x0, x1, y0, y1) {
    const pw = w - M.l - M.r, ph = h - M.t - M.b;
    ctx.lineWidth = 1;
    ctx.strokeStyle = css("--line");
    ctx.fillStyle = css("--muted");
    ctx.font = "11px ui-monospace, Menlo, Consolas, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 4; i++) {
      const y = M.t + (ph * i) / 4;
      ctx.beginPath(); ctx.moveTo(M.l, y); ctx.lineTo(w - M.r, y); ctx.stroke();
      ctx.fillText(fmt(+(y1 - ((y1 - y0) * i) / 4).toPrecision(3)), M.l - 6, y);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i <= 5; i++) {
      ctx.fillText(fmt(+(x0 + ((x1 - x0) * i) / 5).toPrecision(3)), M.l + (pw * i) / 5, h - M.b + 6);
    }
    return {
      sx: (v) => M.l + ((v - x0) / (x1 - x0 || 1)) * pw,
      sy: (v) => M.t + ph - ((v - y0) / (y1 - y0 || 1)) * ph,
      pw, ph,
    };
  }
  const noData = (ctx, w, h) => {
    ctx.fillStyle = css("--muted");
    ctx.font = "12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("데이터 없음", w / 2, h / 2);
  };

  function drawHist(values) {
    const { ctx, w, h } = prep($("cv-sigma-hist"));
    const v = (values || []).filter((x) => typeof x === "number");
    if (!v.length) { noData(ctx, w, h); $("sched-meta").textContent = ""; return; }
    let lo = Math.min(...v), hi = Math.max(...v);
    if (lo >= 0 && hi <= 1) { lo = 0; hi = 1; }
    if (hi === lo) hi = lo + 1;
    const N = 40, counts = new Array(N).fill(0);
    for (const x of v) counts[Math.min(N - 1, Math.floor(((x - lo) / (hi - lo)) * N))]++;
    const ymax = Math.max(...counts, 1);
    const f = frame(ctx, w, h, lo, hi, 0, ymax);
    ctx.fillStyle = css("--accent");
    const bw = f.pw / N;
    counts.forEach((c, i) => {
      const y = f.sy(c);
      ctx.fillRect(M.l + i * bw + 0.5, y, Math.max(1, bw - 1), f.sy(0) - y);
    });
    const mean = v.reduce((a, b) => a + b, 0) / v.length;
    $("sched-meta").textContent = `n=${v.length}  mean=${fmt(mean)}`;
  }

  // raw 원소가 [sigma, loss] / {sigma, loss} / loss(숫자) 어느 형태든 처리.
  // 숫자만 오면 sigma_schedule과 같은 인덱스끼리 짝지음
  // (두 deque가 항상 같이 append되고 maxlen이 같을 때만 정확함)
  function normPoints(raw, sigmas) {
    const pts = [];
    (raw || []).forEach((p, i) => {
      let s, l;
      if (Array.isArray(p)) { s = p[0]; l = p[1]; }
      else if (p && typeof p === "object") { s = p.sigma; l = p.loss; }
      else if (typeof p === "number") { s = sigmas ? sigmas[i] : undefined; l = p; }
      if (typeof s === "number" && typeof l === "number") pts.push([s, l]);
    });
    return pts.sort((a, b) => a[0] - b[0]);
  }

  function drawLoss(canvasId, metaId, raw, sigmas) {
    const { ctx, w, h } = prep($(canvasId));
    const pts = normPoints(raw, sigmas);
    if (!pts.length) { noData(ctx, w, h); $(metaId).textContent = ""; return; }
    const losses = pts.map((p) => p[1]).sort((a, b) => a - b);
    const q = (r) => losses[Math.min(losses.length - 1, Math.floor(r * losses.length))];
    const y0 = losses[0], y1 = Math.max(q(0.99), y0 + 1e-9);
    let x0 = pts[0][0], x1 = pts[pts.length - 1][0];
    if (x0 >= 0 && x1 <= 1) { x0 = 0; x1 = 1; }
    const f = frame(ctx, w, h, x0, x1, y0, y1);

    ctx.save();
    ctx.beginPath(); ctx.rect(M.l, M.t, f.pw, f.ph); ctx.clip();
    ctx.globalAlpha = 0.4;
    ctx.fillStyle = css("--accent");
    for (const [s, l] of pts) ctx.fillRect(f.sx(s) - 1, f.sy(l) - 1, 2.5, 2.5);
    ctx.globalAlpha = 1;

    const n = pts.length, win = Math.max(5, Math.floor(n / 30));
    const pre = [0];
    for (const p of pts) pre.push(pre[pre.length - 1] + p[1]);
    ctx.strokeStyle = css("--warn");
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const a = Math.max(0, i - (win >> 1)), b = Math.min(n, i + (win >> 1) + 1);
      const x = f.sx(pts[i][0]), y = f.sy((pre[b] - pre[a]) / (b - a));
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
    $(metaId).textContent = `n=${n}  window=${win}`;
  }

  // ---------- log ----------
  let lastLogKey = "";
  function logText(x) {
    if (typeof x === "string") return x;
    if (x && typeof x === "object") return [x.ts, x.level, x.msg].filter((s) => s !== undefined).join(" ");
    return String(x);
  }
  function renderLog(lines) {
    lines = lines || [];
    const key = lines.length + "|" + (lines.length ? logText(lines[lines.length - 1]) : "");
    if (key === lastLogKey) return;
    lastLogKey = key;
    const box = $("log");
    const stick = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
    const frag = document.createDocumentFragment();
    for (const x of lines) {
      const t = logText(x);
      const cls = /error|exception|traceback|fail/i.test(t) ? " err" : /warn/i.test(t) ? " warn" : "";
      frag.append(el("div", "ln" + cls, t));
    }
    box.replaceChildren(frag);
    if (stick) box.scrollTop = box.scrollHeight;
    $("log-meta").textContent = `${lines.length} lines`;
  }

  // ---------- control ----------
  let timerEnd = null; // epoch 초
  let lastRun = "idle";

  const RUN_LABEL = { idle: "대기", starting: "시작 중", running: "실행 중", stopping: "종료 중", stopped: "종료됨" };

  function paintRun(run) {
    lastRun = run;
    const on = run === "running";
    const locked = run === "starting" || run === "stopping" || run === "stopped";
    $("btn-start").disabled = on || locked;   // 실행 중/종료 중/종료됨이면 시작 불가
    $("btn-stop").disabled = !on;             // 실행 중일 때만 정지 가능
    $("timer-min").disabled = on || locked;
    const st = $("run-state");
    st.textContent = RUN_LABEL[run] || "-";
    st.className = on ? "running" : run === "stopped" ? "stopped" : "";
  }

  function renderControl(c) {
    if (!c) return;
    paintRun(c.run);
    timerEnd = c.timer_remaining == null ? null : Date.now() / 1000 + c.timer_remaining;
    tickTimer();
  }

  async function setRun(flag, minutes) {
    $("btn-start").disabled = $("btn-stop").disabled = true; // 응답 전 중복 클릭 방지
    let ok = false;
    try {
      const r = await fetch("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run: flag ? "start" : "stop", time: minutes }),
      });
      if (!r.ok) {
        let msg = r.status;
        try { msg = (await r.json()).detail || msg; } catch {}
        alert("요청 실패: " + msg);
      } else {
        ok = true;
      }
    } catch (err) {
      alert("요청 실패: " + err);
    } finally {
      // 성공하면 즉시 다음 상태, 실패하면 직전 서버 상태로 복원 (이후 스트림이 덮어씀)
      paintRun(ok ? (flag ? "starting" : "stopping") : lastRun);
    }
  }

  $("btn-start").addEventListener("click", () => {
    const raw = $("timer-min").value.trim();
    const m = raw === "" ? 0 : Number(raw);
    if (!Number.isInteger(m) || m < 0) { alert("종료 타이머는 0 이상의 정수(분)로 입력하세요"); return; }
    setRun(true, m);
  });

  $("btn-stop").addEventListener("click", () => {
    if (confirm("학습을 정지합니다. 계속할까요?")) setRun(false, 0);
  });

  function tickTimer() {
    const out = $("timer-remain");
    if (timerEnd === null) { out.textContent = "-"; out.className = ""; return; }
    const s = Math.max(0, Math.round(timerEnd - Date.now() / 1000));
    const hh = Math.floor(s / 3600), mm = Math.floor((s % 3600) / 60), ss = s % 60;
    const p = (n) => String(n).padStart(2, "0");
    out.textContent = (hh ? hh + ":" : "") + p(mm) + ":" + p(ss);
    out.className = "active";
  }
  setInterval(tickTimer, 1000);

  paintRun("idle"); // 첫 스트림 전 초기 표시

  // ---------- next save ----------
  let saveAt = null;       // 다음 저장 예정 시각 (서버 epoch 초)
  let saving = false;
  let clockOffset = 0;     // 서버 시각 - 브라우저 시각 (초)

  function clock(s) {
    const hh = Math.floor(s / 3600), mm = Math.floor((s % 3600) / 60), ss = s % 60;
    const p = (n) => String(n).padStart(2, "0");
    return (hh ? hh + ":" : "") + p(mm) + ":" + p(ss);
  }

  function tickSave() {
    const out = $("save-remain");
    if (saving) { out.textContent = "저장 중..."; out.className = "saving"; return; }
    if (saveAt == null) { out.textContent = "-"; out.className = "idle"; return; }
    const s = Math.max(0, Math.round(saveAt - (Date.now() / 1000 + clockOffset)));
    out.textContent = clock(s);
    out.className = "";
  }

  function renderSave(d) {
    if (typeof d.ts === "number") clockOffset = d.ts - Date.now() / 1000;
    if ("next_save_at" in d) {   // 스냅샷 실패 틱(키 없음)에는 이전 값 유지
      saveAt = d.next_save_at;
      saving = !!d.saving;

      const bar = $("save-bar");
      const fbar = $("file-bar");
      if (saving) {
        const pct = Math.round((d.save_progress || 0) * 100);
        bar.hidden = false;
        bar.firstElementChild.style.width = pct + "%";
        $("save-stage").textContent = `${d.save_stage || ""} (${pct}%)`;

        // 로컬 저장 중일 때만 파일 막대/용량 표시 (save_file이 비어 있으면 숨김)
        const mb = (d.save_bytes || 0) / 1e6;
        const tot = (d.save_bytes_total || 0) / 1e6;
        if (d.save_file) {
          const fp = tot > 0 ? Math.min(100, (mb / tot) * 100) : 0;
          fbar.hidden = false;
          fbar.firstElementChild.style.width = fp + "%";
          $("save-size").textContent =
            `${d.save_file} ${mb.toFixed(0)}MB` + (tot ? ` / ~${tot.toFixed(0)}MB (${fp.toFixed(0)}%)` : "");
        } else {
          fbar.hidden = true;
          $("save-size").textContent = "";
        }
      } else {
        bar.hidden = true;
        fbar.hidden = true;
        $("save-stage").textContent = "";
        $("save-size").textContent = "";
      }
    }
    tickSave();
  }

  setInterval(tickSave, 500);

  // ---------- main ----------
  function render(d) {
    renderSystem(d.system);
    renderThreads(d.threads);
    renderQueues(d.q_get_size, d.q_put_size, d.last_get_ago, d.last_put_ago);
    renderVram("vram", d.vram, VRAM_KEYS);
    renderBars("timings", d.timings, TIMING_KEYS, 3);
    renderKV("train-state", d.train_state);
    drawHist(d.sigma_schedule);
    drawLoss("cv-image-loss", "image-meta", d.image_loss, d.sigma_schedule);
    renderLog(d.log);
    renderControl(d.control);
    renderSave(d);
  }

  connect();
})();