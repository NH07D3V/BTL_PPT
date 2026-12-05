"use strict";

/* Runtime adapter for ThreeUI <ConstellationField variant="interface-lines" />.
 * Ported directly from app/static/threeui/NeuformBatchEffects.tsx (EFFECTS.interfaceLines
 * + buildFocusedDocument + NeuformBatchEffect) using the exact canonical HTML source at
 * /threeui/sources/interface-lines.html.
 */
(function () {
  const LIGHT_PAPER = "#eef1f6";

  const NEUFORM_BATCH_DEFAULTS = Object.freeze({
    variant: "interface-lines",
    mode: "dark",
    speed: 1.0,
    size: 1.0,
    gap: 2,
    length: 1.0,
    density: 1.0,
    strokeWidth: 1.0,
    opacity: 1.0,
    hue: 0,
    saturation: 1.0,
    brightness: 1.0,
  });

  function clamp(value, minimum, maximum) {
    return Math.min(maximum, Math.max(minimum, Number(value)));
  }

  function scaleCount(base, density, minimum = 1) {
    return Math.max(minimum, Math.round(base * density));
  }

  function resolveMode(mode, fallback = "dark") {
    if (mode === undefined || mode === null) return fallback;
    if (mode === "light" || mode === 1 || mode === "1") return "light";
    return "dark";
  }

  function readAutomaticMode() {
    const root = document.documentElement;
    const declared = root.dataset.scheme || root.dataset.theme;
    if (declared === "light" || declared === "dark") return declared;
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  const INTERFACE_LINES_DEF = {
    title: "Interface Lines",
    supportsMode: true,
    background: (mode) => (mode === "light" ? LIGHT_PAPER : "#050505"),
    targets: [{ selector: "#bg-canvas", role: "background" }],
    patch(source, { size, length, density, mode }) {
      const link = Math.round(120 * length);
      let next = source
        .replace(
          "const numParticles = window.innerWidth < 640 ? 30 : 70;",
          `const numParticles = window.innerWidth < 640 ? ${scaleCount(30, density, 8)} : ${scaleCount(70, density, 12)};`,
        )
        .replace("p.x += p.vx;", "p.x += p.vx * ((window.__SF_CONTROLS&&window.__SF_CONTROLS.speed)||1);")
        .replace("p.y += p.vy;", "p.y += p.vy * ((window.__SF_CONTROLS&&window.__SF_CONTROLS.speed)||1);")
        .replace("if (dist < 120)", `if (dist < ${link})`)
        .replace("ctx.lineWidth = 1;", `ctx.lineWidth = ${Number((1 * size).toFixed(2))};`);

      if (mode === "light") {
        next = next
          .replace(
            "ctx.strokeStyle = `rgba(255, 255, 255, ${0.28 + (1 - dist / 120) * 0.42})`;",
            `ctx.strokeStyle = \`rgba(26, 31, 42, \${0.28 + (1 - dist / ${link}) * 0.42})\`;`,
          )
          .replace("ctx.fillStyle = 'rgba(255, 255, 255, 0.85)';", "ctx.fillStyle = 'rgba(26, 31, 42, 0.85)';");
      } else {
        next = next.replace(
          "ctx.strokeStyle = `rgba(255, 255, 255, ${0.28 + (1 - dist / 120) * 0.42})`;",
          `ctx.strokeStyle = \`rgba(255, 255, 255, \${0.28 + (1 - dist / ${link}) * 0.42})\`;`,
        );
      }
      return next;
    },
  };

  function buildFocusedDocument(rawSource, definition, knobs) {
    const mode = knobs.mode;
    const background = definition.background(mode);
    const targetJson = JSON.stringify(definition.targets).replace(/</g, "\\u003c");
    const controlsJson = JSON.stringify({
      mode,
      speed: knobs.speed,
      size: knobs.size,
      gap: knobs.gap,
      length: knobs.length,
      density: knobs.density,
      strokeWidth: knobs.strokeWidth,
      opacity: knobs.opacity,
    }).replace(/</g, "\\u003c");

    const patchedSource = definition.patch(rawSource, {
      variant: knobs.variant,
      size: knobs.size,
      gap: knobs.gap,
      length: knobs.length,
      density: knobs.density,
      strokeWidth: knobs.strokeWidth,
      mode,
    });

    const focusStyle = `<style data-threeui-focus>
html, body { width: 100% !important; height: 100% !important; min-height: 0 !important; margin: 0 !important; padding: 0 !important; overflow: hidden !important; background: ${background} !important; }
body { position: relative !important; display: flex !important; align-items: center !important; justify-content: center !important; }
body > * { visibility: hidden !important; }
body[data-threeui-ready] > [data-threeui-role] { visibility: visible !important; }
[data-threeui-residual] { display: none !important; }
[data-threeui-role="background"] { position: fixed !important; inset: 0 !important; width: 100% !important; height: 100% !important; max-width: none !important; max-height: none !important; z-index: 0 !important; opacity: 1 !important; pointer-events: none !important; }
[data-threeui-role="ui"] { position: relative !important; z-index: 1 !important; width: min(calc(100% - 32px), var(--threeui-target-width, 1040px)) !important; max-width: none !important; max-height: calc(100% - 32px) !important; margin: auto !important; overflow: auto !important; opacity: 1 !important; transform: none !important; filter: none !important; flex: none !important; box-sizing: border-box !important; }
</style>`;

    const controlScript = `<script data-threeui-controls>
(function () {
  if (!window.gsap) {
    window.gsap = { registerPlugin: function () {}, to: function () {} };
  }
  if (!window.ScrollTrigger) {
    window.ScrollTrigger = {};
  }
  var controls = ${controlsJson};
  window.__SF_CONTROLS = controls;
  var origin = performance.now();
  var virtual = 0;
  var last = origin;
  var performanceNow = performance.now.bind(performance);
  var dateNow = Date.now.bind(Date);
  var dateOrigin = dateNow();
  performance.now = function () {
    var real = performanceNow();
    virtual += (real - last) * (controls.speed || 1);
    last = real;
    return origin + virtual;
  };
  Date.now = function () {
    return dateOrigin + (performance.now() - origin);
  };
  var raf = window.requestAnimationFrame.bind(window);
  window.requestAnimationFrame = function (callback) {
    return raf(function () {
      callback(performance.now());
    });
  };
  function applyVisual() {
    var opacity = controls.opacity == null ? 1 : controls.opacity;
    var size = controls.size == null ? 1 : controls.size;
    Array.prototype.forEach.call(document.querySelectorAll('[data-threeui-role]'), function (element) {
      element.style.opacity = String(opacity);
      if (element.getAttribute('data-threeui-role') === 'ui') {
        element.style.transform = 'scale(' + size + ')';
        element.style.transformOrigin = 'center center';
      }
    });
  }
  window.addEventListener('message', function (event) {
    if (!event.data || event.data.type !== 'threeui-controls') return;
    var next = event.data.controls || {};
    Object.keys(next).forEach(function (key) { controls[key] = next[key]; });
    applyVisual();
  });
  window.__SF_APPLY_CONTROLS = applyVisual;
})();
</script>`;

    const focusScript = `<script data-threeui-focus>
(function () {
  var isolated = false;
  function isolate() {
    if (isolated) return;
    var specs = ${targetJson};
    var roots = [];
    specs.forEach(function (spec) {
      var element = document.querySelector(spec.selector);
      if (!element) return;
      element.setAttribute('data-threeui-role', spec.role);
      if (spec.width) element.style.setProperty('--threeui-target-width', spec.width);
      if (!roots.some(function (root) { return root.contains(element); })) roots.push(element);
    });
    if (!roots.length) return;
    isolated = true;
    roots.forEach(function (root) { document.body.appendChild(root); });
    Array.from(document.body.children).forEach(function (element) {
      if (roots.indexOf(element) !== -1) return;
      element.setAttribute('data-threeui-residual', '');
      element.setAttribute('aria-hidden', 'true');
      if ('inert' in element) element.inert = true;
    });
    document.body.setAttribute('data-threeui-ready', '');
    if (window.__SF_APPLY_CONTROLS) window.__SF_APPLY_CONTROLS();
    requestAnimationFrame(function () { window.dispatchEvent(new Event('resize')); });
  }
  function scheduleIsolation() { setTimeout(isolate, 100); }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', scheduleIsolation, { once: true });
  else scheduleIsolation();
  window.addEventListener('load', isolate, { once: true });
})();
</script>`;

    return patchedSource
      .replace(/<head([^>]*)>/i, `<head$1>${controlScript}${focusStyle}`)
      .replace(/<\/body>/i, `${focusScript}</body>`);
  }

  function sanitizeConfig(raw) {
    const merged = { ...NEUFORM_BATCH_DEFAULTS, ...raw };
    const requestedMode = merged.mode;
    const resolvedMode = requestedMode === "auto" ? readAutomaticMode() : resolveMode(requestedMode, "dark");
    return {
      variant: merged.variant || "interface-lines",
      mode: resolvedMode,
      speed: clamp(merged.speed, 0, 3),
      size: clamp(merged.size, 0.05, 200),
      gap: clamp(merged.gap, 0, 64),
      length: clamp(merged.length, 0.35, 2.5),
      density: clamp(merged.density, 0.25, 2.5),
      strokeWidth: clamp(merged.strokeWidth, 0.25, 8),
      opacity: clamp(merged.opacity, 0.05, 1),
      hue: clamp(merged.hue, -180, 180),
      saturation: clamp(merged.saturation, 0, 2),
      brightness: clamp(merged.brightness, 0.35, 1.65),
    };
  }

  async function mountConstellationField(container, initialProps = {}) {
    if (!container) return null;
    const response = await fetch("./threeui/sources/interface-lines.html");
    if (!response.ok) {
      throw new Error("Không tải được nguồn ThreeUI interface-lines.html.");
    }
    const rawSource = await response.text();

    let state = sanitizeConfig(initialProps);
    let bakedKey = "";

    const iframe = document.createElement("iframe");
    iframe.title = INTERFACE_LINES_DEF.title;
    iframe.setAttribute("sandbox", "allow-scripts");
    iframe.loading = "eager";
    iframe.className = "constellation-field__frame";
    iframe.style.display = "block";
    iframe.style.width = "100%";
    iframe.style.height = "100%";
    iframe.style.border = "0";

    function postControls() {
      const frame = iframe.contentWindow;
      if (!frame) return;
      frame.postMessage(
        {
          type: "threeui-controls",
          controls: {
            mode: state.mode,
            speed: state.speed,
            size: state.size,
            gap: state.gap,
            length: state.length,
            density: state.density,
            strokeWidth: state.strokeWidth,
            opacity: state.opacity,
          },
        },
        "*",
      );
    }

    function applyFrameAppearance() {
      iframe.style.background = INTERFACE_LINES_DEF.background(state.mode);
      iframe.style.filter =
        state.hue === 0 && state.saturation === 1 && state.brightness === 1
          ? ""
          : `hue-rotate(${state.hue}deg) saturate(${state.saturation}) brightness(${state.brightness})`;
    }

    function sync(nextProps) {
      if (nextProps) state = sanitizeConfig({ ...state, ...nextProps });
      const nextBakedKey = [
        state.variant,
        state.mode,
        state.size,
        state.gap,
        state.length,
        state.density,
        state.strokeWidth,
      ].join("|");

      applyFrameAppearance();
      if (nextBakedKey !== bakedKey) {
        bakedKey = nextBakedKey;
        iframe.srcdoc = buildFocusedDocument(rawSource, INTERFACE_LINES_DEF, {
          ...state,
          speed: NEUFORM_BATCH_DEFAULTS.speed,
          opacity: NEUFORM_BATCH_DEFAULTS.opacity,
        });
      } else {
        postControls();
      }
    }

    iframe.addEventListener("load", postControls);
    container.replaceChildren(iframe);
    sync();

    return {
      iframe,
      getState: () => ({ ...state }),
      update: (partial) => sync(partial),
    };
  }

  window.mountConstellationField = mountConstellationField;

  document.addEventListener("DOMContentLoaded", () => {
    const frame = document.getElementById("constellation-frame");
    if (!frame) return;
    mountConstellationField(frame, {
      variant: "interface-lines",
      mode: "dark",
      speed: 1.0,
      size: 1.0,
      length: 1.0,
      density: 1.0,
      opacity: 1.0,
      hue: 0,
      saturation: 1.0,
      brightness: 1.0,
    }).then((instance) => {
      window.ThreeUIConstellationField = instance;
    }).catch((error) => {
      console.error("ConstellationField mount failed:", error);
    });
  });
})();
