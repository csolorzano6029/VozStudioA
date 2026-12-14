(() => {
  "use strict";

  let appState = null;
  let ws = null;
  let abPollTimer = null;
  let configDebounceTimer = null;

  const $ = (id) => document.getElementById(id);

  async function apiJson(url, method = "GET", body = null) {
    const opts = { method, headers: {} };
    if (body !== null) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    const res = await fetch(url, opts);
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(txt || `HTTP ${res.status}`);
    }
    return res.json();
  }

  function renderAll(state) {
    appState = state;
    renderHeader(state);
    renderRouting(state);
    renderPresets(state);
    renderModules(state.config);
    renderSettings(state);
    maybeShowStartupModal(state.startup);
  }

  function renderHeader(state) {
    const cfg = state.config;
    const eng = state.engine;
    const hw = eng.ai_hardware || {};
    $("hw-status-label").textContent =
      `Motor IA: ${hw.label || "CPU"} · Micrófono Virtual en Tiempo Real`;

    const dot = $("stream-dot");
    dot.classList.remove("ok", "err");
    if (eng.stream_active) {
      dot.classList.add("ok");
      $("stream-status-text").textContent = `Activo (${Math.round((eng.samplerate || 48000) / 1000)} kHz)`;
    } else {
      dot.classList.add("err");
      $("stream-status-text").textContent = "Detenido";
    }

    const masterBtn = $("btn-master-toggle");
    const masterOn = Boolean(cfg.processing_enabled);
    masterBtn.classList.toggle("active", masterOn);
    $("master-toggle-label").textContent = masterOn
      ? "Audio Mejorado ACTIVO"
      : "Original (Bypass)";
    $("bypass-indicator").textContent = masterOn
      ? "Procesamiento Activo"
      : "Modo Bypass (Original)";
    $("bypass-indicator").style.color = masterOn ? "var(--emerald)" : "var(--amber)";
    const abNotice = $("ab-bypass-notice");
    if (abNotice) {
      abNotice.classList.toggle("hidden", masterOn);
    }

    const stOn = Boolean(state.startup?.enabled);
    $("header-startup-dot").classList.toggle("on", stOn);
    $("header-startup-text").textContent = stOn
      ? "Inicio Windows: Activo"
      : "Inicio Windows: Inactivo";
  }

  function fillDeviceSelect(selectEl, devices, activeName) {
    const currentVal = selectEl.value;
    selectEl.innerHTML = "";
    devices.forEach((d) => {
      const opt = document.createElement("option");
      opt.value = d.name;
      opt.textContent = `${d.name} (${d.hostapi})`;
      selectEl.appendChild(opt);
    });
    if (activeName && devices.some((d) => d.name === activeName)) {
      selectEl.value = activeName;
    } else if (currentVal && devices.some((d) => d.name === currentVal)) {
      selectEl.value = currentVal;
    }
  }

  function renderRouting(state) {
    const devs = state.devices || { inputs: [], outputs: [] };
    const eng = state.engine || {};
    const cfg = state.config;

    fillDeviceSelect(
      $("select-input"),
      devs.inputs || [],
      cfg.input_device || eng.active_input?.name
    );
    fillDeviceSelect(
      $("select-output"),
      devs.outputs || [],
      cfg.output_device || eng.active_output?.name
    );

    const monitorPool = (devs.outputs || []).filter(
      (d) => !d.name.toLowerCase().includes("cable in")
    );
    fillDeviceSelect(
      $("select-monitor"),
      monitorPool,
      cfg.monitor_device || eng.active_monitor?.name
    );

    $("toggle-monitor").checked = Boolean(cfg.monitor_enabled);
    const monVol = Math.round((cfg.monitor_volume ?? 0.7) * 100);
    $("range-monitor-vol").value = String(monVol);
    $("val-monitor-vol").textContent = `${monVol}%`;

    const errBanner = $("stream-error-banner");
    if (eng.stream_error) {
      errBanner.textContent = eng.stream_error;
      errBanner.classList.remove("hidden");
    } else if (!devs.vb_cable_installed) {
      errBanner.innerHTML =
        "No se detectó <strong>VB-Audio Virtual Cable</strong>. Instálalo para crear la salida de micrófono virtual.";
      errBanner.classList.remove("hidden");
    } else {
      errBanner.classList.add("hidden");
    }

    const outName = eng.active_output?.name || "";
    const banner = $("routing-banner");
    if (outName.toLowerCase().includes("cable input")) {
      banner.classList.remove("hidden");
    } else {
      banner.classList.add("hidden");
    }
  }

  function renderPresets(state) {
    const grid = $("presets-grid");
    const activeId = state.config.active_preset;
    grid.innerHTML = "";
    (state.presets || []).forEach((preset) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `preset-card${preset.id === activeId ? " active" : ""}`;
      btn.innerHTML = `
        <div class="preset-top">
          <span class="preset-name">${preset.name}</span>
          <span class="preset-badge">${preset.badge || ""}</span>
        </div>
        <p class="preset-desc">${preset.description || ""}</p>
      `;
      btn.addEventListener("click", async () => {
        const next = await apiJson(`/api/preset/${preset.id}`, "POST");
        renderAll(next);
      });
      grid.appendChild(btn);
    });
  }

  function setCardEnabledState(cardId, enabled) {
    const card = $(cardId);
    if (card) {
      card.classList.toggle("disabled", !enabled);
    }
  }

  function renderModules(cfg) {
    const m = cfg.modules;

    // 1. Noise
    $("mod-noise-enabled").checked = Boolean(m.noise_suppression.enabled);
    $("range-noise-strength").value = String(m.noise_suppression.strength);
    $("val-noise-strength").textContent = `${m.noise_suppression.strength}%`;
    setCardEnabledState("card-noise_suppression", m.noise_suppression.enabled);

    // 2. Echo
    $("mod-echo-enabled").checked = Boolean(m.echo_cancellation.enabled);
    $("range-echo-strength").value = String(m.echo_cancellation.strength);
    $("val-echo-strength").textContent = `${m.echo_cancellation.strength}%`;
    $("mod-echo-tail").checked = Boolean(m.echo_cancellation.ai_tail_gate);
    setCardEnabledState("card-echo_cancellation", m.echo_cancellation.enabled);

    // 3. Clarity
    $("mod-clarity-enabled").checked = Boolean(m.voice_clarity.enabled);
    $("range-clarity-strength").value = String(m.voice_clarity.strength);
    $("val-clarity-strength").textContent = `${m.voice_clarity.strength}%`;
    $("mod-clarity-anticanned").checked = Boolean(m.voice_clarity.anti_canned);
    $("mod-clarity-adaptive").checked = Boolean(m.voice_clarity.adaptive_ai);
    setCardEnabledState("card-voice_clarity", m.voice_clarity.enabled);

    // 4. Enhancement
    $("mod-enh-enabled").checked = Boolean(m.voice_enhancement.enabled);
    $("range-enh-strength").value = String(m.voice_enhancement.strength);
    $("val-enh-strength").textContent = `${m.voice_enhancement.strength}%`;
    $("mod-enh-warmth").checked = Boolean(m.voice_enhancement.warmth);
    $("mod-enh-compressor").checked = Boolean(m.voice_enhancement.compressor);
    $("mod-enh-deesser").checked = Boolean(m.voice_enhancement.de_esser);
    $("mod-enh-deplosive").checked = Boolean(m.voice_enhancement.de_plosive);
    setCardEnabledState("card-voice_enhancement", m.voice_enhancement.enabled);

    // 5. Gain
    $("mod-gain-enabled").checked = Boolean(m.gain_boost.enabled);
    $("range-gain-db").value = String(m.gain_boost.gain_db);
    $("val-gain-db").textContent = `+${Number(m.gain_boost.gain_db).toFixed(1)} dB`;
    $("mod-gain-auto").checked = Boolean(m.gain_boost.auto_gain);
    $("mod-gain-limiter").checked = Boolean(m.gain_boost.limiter);
    setCardEnabledState("card-gain_boost", m.gain_boost.enabled);
  }

  function renderSettings(state) {
    const cfg = state.config;
    const hw = state.engine?.ai_hardware || {};
    $("select-compute").value = cfg.compute_device || "auto";
    $("compute-detail").textContent =
      `Activo: ${hw.label || hw.provider || "CPU"}${hw.gpu_name ? ` · GPU detectada: ${hw.gpu_name}` : ""}`;

    const st = state.startup || {};
    $("toggle-startup-enabled").checked = Boolean(st.enabled);
    $("toggle-startup-minimized").checked = Boolean(st.start_minimized);
    $("toggle-startup-ask").checked = Boolean(st.ask_on_launch_if_disabled);
  }

  function patchConfig(patch, immediate = false) {
    const run = async () => {
      const next = await apiJson("/api/config", "POST", patch);
      renderAll(next);
    };
    if (immediate) {
      clearTimeout(configDebounceTimer);
      run();
    } else {
      clearTimeout(configDebounceTimer);
      configDebounceTimer = setTimeout(run, 60);
    }
  }

  // Telemetry & Spectrum Drawing
  function dbToPct(db) {
    return Math.max(0, Math.min(100, ((db + 65) / 65) * 100));
  }

  function drawSpectrum(bands) {
    const canvas = $("spectrum-canvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Subtle grid lines
    ctx.strokeStyle = "rgba(148, 163, 184, 0.1)";
    ctx.lineWidth = 1;
    [0.25, 0.5, 0.75].forEach((f) => {
      const y = Math.round(h * f);
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    });

    const n = bands.length || 24;
    const gap = 4;
    const barW = (w - gap * (n + 1)) / n;
    const grad = ctx.createLinearGradient(0, h, 0, 0);
    grad.addColorStop(0, "#0284c7");
    grad.addColorStop(0.65, "#38bdf8");
    grad.addColorStop(1, "#34d399");
    ctx.fillStyle = grad;

    for (let i = 0; i < n; i++) {
      const val = Math.max(0.03, Math.min(1, bands[i] || 0));
      const bh = val * (h - 10);
      const x = gap + i * (barW + gap);
      const y = h - bh - 4;
      ctx.beginPath();
      ctx.roundRect(x, y, barW, bh, 3);
      ctx.fill();
    }
  }

  function applyTelemetry(data) {
    const t = data.telemetry;
    if (!t) return;

    $("latency-readout").textContent = `${Number(t.process_ms || 0).toFixed(2)} ms`;
    $("in-db-text").textContent = `${Number(t.input_rms_db).toFixed(1)} dB`;
    $("out-db-text").textContent = `${Number(t.output_rms_db).toFixed(1)} dB`;

    $("meter-in-bar").style.width = `${dbToPct(t.input_rms_db)}%`;
    $("meter-out-bar").style.width = `${dbToPct(t.output_rms_db)}%`;

    const probPct = Math.round((t.speech_prob || 0) * 100);
    const vadEl = $("vad-badge");
    if (probPct >= 50) {
      vadEl.textContent = `Hablando (${probPct}%)`;
      vadEl.style.color = "var(--emerald)";
    } else {
      vadEl.textContent = `En silencio (${probPct}%)`;
      vadEl.style.color = "var(--text-muted)";
    }

    $("nr-badge").textContent = `-${Number(t.noise_reduction_db || 0).toFixed(1)} dB`;
    const agc = Number(t.auto_gain_db || 0);
    $("agc-badge").textContent = `${agc >= 0 ? "+" : ""}${agc.toFixed(1)} dB`;

    drawSpectrum(t.spectrum || []);
  }

  function connectTelemetryWs() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws/telemetry`);
    ws.onmessage = (ev) => {
      try {
        applyTelemetry(JSON.parse(ev.data));
      } catch (_) {}
    };
    ws.onclose = () => {
      setTimeout(connectTelemetryWs, 1200);
    };
  }

  // ? Help Popover System
  function openHelpPopover(helpKey, anchorEl) {
    const help = appState?.help?.[helpKey];
    if (!help) return;
    $("help-title").textContent = help.title;
    $("help-tech").textContent = help.tech || "";
    $("help-what").textContent = help.what;
    $("help-when-on").textContent = help.when_on;
    $("help-when-off").textContent = help.when_off;

    const pop = $("help-popover");
    pop.classList.remove("hidden");

    const rect = anchorEl.getBoundingClientRect();
    const popW = pop.offsetWidth || 360;
    const popH = pop.offsetHeight || 260;

    let left = rect.left + rect.width / 2 - popW / 2;
    left = Math.max(12, Math.min(window.innerWidth - popW - 12, left));

    let top = rect.bottom + 10;
    if (top + popH > window.innerHeight - 12) {
      top = Math.max(12, rect.top - popH - 10);
    }

    pop.style.left = `${Math.round(left)}px`;
    pop.style.top = `${Math.round(top)}px`;
  }

  function closeHelpPopover() {
    $("help-popover").classList.add("hidden");
  }

  // First-Run Startup Prompt Modal
  let startupModalShownThisSession = false;
  function maybeShowStartupModal(startup) {
    if (startupModalShownThisSession || !startup) return;
    if (startup.enabled) return;
    if (!startup.prompt_answered || startup.ask_on_launch_if_disabled) {
      startupModalShownThisSession = true;
      $("modal-startup-minimized").checked = Boolean(startup.start_minimized ?? true);
      $("startup-modal").classList.remove("hidden");
    }
  }

  // A/B 5-Second Test Recorder
  async function startAbTest() {
    const btn = $("btn-record-ab");
    const audioRaw = $("audio-raw");
    const audioProc = $("audio-proc");
    try {
      audioRaw.pause();
      audioProc.pause();
    } catch (_) {}

    btn.disabled = true;
    $("ab-players").classList.add("hidden");
    $("ab-progress-wrap").classList.remove("hidden");
    $("ab-progress-bar").style.width = "0%";
    $("ab-progress-text").textContent = "Habla ahora... 0%";
    $("ab-raw-label").textContent = "Original (Micrófono Crudo)";
    $("ab-proc-label").textContent = "Mejorada (VozStudio AI)";

    try {
      await apiJson("/api/test-audio/record", "POST");
    } catch (err) {
      $("ab-progress-text").textContent = "No se pudo iniciar la grabación (verifica el micrófono).";
      btn.disabled = false;
      return;
    }

    clearInterval(abPollTimer);
    abPollTimer = setInterval(async () => {
      try {
        const st = await apiJson("/api/test-audio/status");
        const pct = Math.round((st.progress || 0) * 100);

        if (st.recording) {
          $("ab-progress-bar").style.width = `${pct}%`;
          $("ab-progress-text").textContent = `Habla con normalidad... ${pct}%`;
        } else if (st.processing) {
          $("ab-progress-bar").style.width = "100%";
          $("ab-progress-text").textContent = "Procesando mejora IA...";
        } else if (st.ready) {
          clearInterval(abPollTimer);
          btn.disabled = false;
          $("ab-progress-bar").style.width = "100%";
          $("ab-progress-text").textContent = st.bypass_active_during_test
            ? "¡Listo! (Mejorada simulada — activa el botón maestro para usarla en vivo)"
            : "¡Listo! Escucha la comparación:";

          if (st.raw_rms_db !== null && st.raw_rms_db !== undefined) {
            $("ab-raw-label").textContent = `Original (Micrófono Crudo · ${Number(st.raw_rms_db).toFixed(1)} dB)`;
          }
          if (st.proc_rms_db !== null && st.proc_rms_db !== undefined) {
            $("ab-proc-label").textContent = `Mejorada (VozStudio AI · ${Number(st.proc_rms_db).toFixed(1)} dB)`;
          }

          const ts = Date.now();
          audioRaw.src = `/api/test-audio/raw?t=${ts}`;
          audioProc.src = `/api/test-audio/processed?t=${ts}`;
          audioRaw.load();
          audioProc.load();
          $("ab-players").classList.remove("hidden");
        } else {
          clearInterval(abPollTimer);
          btn.disabled = false;
          $("ab-progress-text").textContent = "No se pudo completar la grabación.";
        }
      } catch (_) {
        clearInterval(abPollTimer);
        btn.disabled = false;
        $("ab-progress-text").textContent = "Error al consultar el estado de la prueba.";
      }
    }, 150);
  }

  function bindEvents() {
    // Master bypass
    $("btn-master-toggle").addEventListener("click", () => {
      const nextVal = !Boolean(appState?.config?.processing_enabled);
      patchConfig({ processing_enabled: nextVal }, true);
    });

    // Routing
    $("select-input").addEventListener("change", (e) => {
      patchConfig({ input_device: e.target.value }, true);
    });
    $("select-output").addEventListener("change", (e) => {
      patchConfig({ output_device: e.target.value }, true);
    });
    $("btn-refresh-devices").addEventListener("click", async () => {
      renderAll(await apiJson("/api/devices/refresh", "POST"));
    });

    // Monitor
    $("toggle-monitor").addEventListener("change", (e) => {
      patchConfig({ monitor_enabled: e.target.checked }, true);
    });
    $("select-monitor").addEventListener("change", (e) => {
      patchConfig({ monitor_device: e.target.value }, true);
    });
    $("range-monitor-vol").addEventListener("input", (e) => {
      const v = Number(e.target.value);
      $("val-monitor-vol").textContent = `${v}%`;
      patchConfig({ monitor_volume: v / 100.0 });
    });

    // A/B test
    $("btn-record-ab").addEventListener("click", startAbTest);
    const abEnableBtn = $("btn-ab-enable-master");
    if (abEnableBtn) {
      abEnableBtn.addEventListener("click", () => {
        patchConfig({ processing_enabled: true }, true);
      });
    }

    // Save custom preset
    $("btn-save-custom").addEventListener("click", async () => {
      renderAll(await apiJson("/api/preset/custom/save", "POST"));
    });

    // Module 1: Noise
    $("mod-noise-enabled").addEventListener("change", (e) => {
      setCardEnabledState("card-noise_suppression", e.target.checked);
      patchConfig({ modules: { noise_suppression: { enabled: e.target.checked } } }, true);
    });
    $("range-noise-strength").addEventListener("input", (e) => {
      const v = Number(e.target.value);
      $("val-noise-strength").textContent = `${v}%`;
      patchConfig({ modules: { noise_suppression: { strength: v } } });
    });

    // Module 2: Echo
    $("mod-echo-enabled").addEventListener("change", (e) => {
      setCardEnabledState("card-echo_cancellation", e.target.checked);
      patchConfig({ modules: { echo_cancellation: { enabled: e.target.checked } } }, true);
    });
    $("range-echo-strength").addEventListener("input", (e) => {
      const v = Number(e.target.value);
      $("val-echo-strength").textContent = `${v}%`;
      patchConfig({ modules: { echo_cancellation: { strength: v } } });
    });
    $("mod-echo-tail").addEventListener("change", (e) => {
      patchConfig({ modules: { echo_cancellation: { ai_tail_gate: e.target.checked } } }, true);
    });

    // Module 3: Clarity
    $("mod-clarity-enabled").addEventListener("change", (e) => {
      setCardEnabledState("card-voice_clarity", e.target.checked);
      patchConfig({ modules: { voice_clarity: { enabled: e.target.checked } } }, true);
    });
    $("range-clarity-strength").addEventListener("input", (e) => {
      const v = Number(e.target.value);
      $("val-clarity-strength").textContent = `${v}%`;
      patchConfig({ modules: { voice_clarity: { strength: v } } });
    });
    $("mod-clarity-anticanned").addEventListener("change", (e) => {
      patchConfig({ modules: { voice_clarity: { anti_canned: e.target.checked } } }, true);
    });
    $("mod-clarity-adaptive").addEventListener("change", (e) => {
      patchConfig({ modules: { voice_clarity: { adaptive_ai: e.target.checked } } }, true);
    });

    // Module 4: Enhancement
    $("mod-enh-enabled").addEventListener("change", (e) => {
      setCardEnabledState("card-voice_enhancement", e.target.checked);
      patchConfig({ modules: { voice_enhancement: { enabled: e.target.checked } } }, true);
    });
    $("range-enh-strength").addEventListener("input", (e) => {
      const v = Number(e.target.value);
      $("val-enh-strength").textContent = `${v}%`;
      patchConfig({ modules: { voice_enhancement: { strength: v } } });
    });
    $("mod-enh-warmth").addEventListener("change", (e) => {
      patchConfig({ modules: { voice_enhancement: { warmth: e.target.checked } } }, true);
    });
    $("mod-enh-compressor").addEventListener("change", (e) => {
      patchConfig({ modules: { voice_enhancement: { compressor: e.target.checked } } }, true);
    });
    $("mod-enh-deesser").addEventListener("change", (e) => {
      patchConfig({ modules: { voice_enhancement: { de_esser: e.target.checked } } }, true);
    });
    $("mod-enh-deplosive").addEventListener("change", (e) => {
      patchConfig({ modules: { voice_enhancement: { de_plosive: e.target.checked } } }, true);
    });

    // Module 5: Gain
    $("mod-gain-enabled").addEventListener("change", (e) => {
      setCardEnabledState("card-gain_boost", e.target.checked);
      patchConfig({ modules: { gain_boost: { enabled: e.target.checked } } }, true);
    });
    $("range-gain-db").addEventListener("input", (e) => {
      const v = Number(e.target.value);
      $("val-gain-db").textContent = `+${v.toFixed(1)} dB`;
      patchConfig({ modules: { gain_boost: { gain_db: v } } });
    });
    $("mod-gain-auto").addEventListener("change", (e) => {
      patchConfig({ modules: { gain_boost: { auto_gain: e.target.checked } } }, true);
    });
    $("mod-gain-limiter").addEventListener("change", (e) => {
      patchConfig({ modules: { gain_boost: { limiter: e.target.checked } } }, true);
    });

    // Compute & Startup settings
    $("select-compute").addEventListener("change", (e) => {
      patchConfig({ compute_device: e.target.value }, true);
    });

    $("btn-open-startup").addEventListener("click", () => {
      $("startup-section").scrollIntoView({ behavior: "smooth", block: "center" });
    });

    $("toggle-startup-enabled").addEventListener("change", async (e) => {
      renderAll(
        await apiJson("/api/startup", "POST", {
          enabled: e.target.checked,
          prompt_answered: true,
        })
      );
    });
    $("toggle-startup-minimized").addEventListener("change", async (e) => {
      renderAll(
        await apiJson("/api/startup", "POST", {
          start_minimized: e.target.checked,
        })
      );
    });
    $("toggle-startup-ask").addEventListener("change", async (e) => {
      renderAll(
        await apiJson("/api/startup", "POST", {
          ask_on_launch_if_disabled: e.target.checked,
          prompt_answered: true,
        })
      );
    });

    // Startup modal buttons
    $("modal-btn-yes").addEventListener("click", async () => {
      $("startup-modal").classList.add("hidden");
      renderAll(
        await apiJson("/api/startup", "POST", {
          enabled: true,
          start_minimized: $("modal-startup-minimized").checked,
          prompt_answered: true,
          ask_on_launch_if_disabled: false,
        })
      );
    });
    $("modal-btn-later").addEventListener("click", async () => {
      $("startup-modal").classList.add("hidden");
      renderAll(
        await apiJson("/api/startup", "POST", {
          enabled: false,
          prompt_answered: true,
          ask_on_launch_if_disabled: true,
        })
      );
    });
    $("modal-btn-never").addEventListener("click", async () => {
      $("startup-modal").classList.add("hidden");
      renderAll(
        await apiJson("/api/startup", "POST", {
          enabled: false,
          prompt_answered: true,
          ask_on_launch_if_disabled: false,
        })
      );
    });

    // Help ? buttons delegation
    document.addEventListener("click", (e) => {
      const helpBtn = e.target.closest(".help-btn");
      if (helpBtn) {
        e.stopPropagation();
        const key = helpBtn.dataset.help;
        openHelpPopover(key, helpBtn);
        return;
      }
      if (!e.target.closest("#help-popover")) {
        closeHelpPopover();
      }
    });
    $("help-close").addEventListener("click", closeHelpPopover);
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeHelpPopover();
    });
  }

  async function init() {
    bindEvents();
    const state = await apiJson("/api/state");
    renderAll(state);
    connectTelemetryWs();
  }

  init().catch((err) => {
    $("stream-status-text").textContent = "Error de conexión";
    console.error(err);
  });
})();
