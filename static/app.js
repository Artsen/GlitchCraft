(() => {
  "use strict";

  const form = document.querySelector("#upload-form");
  const fileInput = document.querySelector("#input_file");
  const submitButton = document.querySelector("#submit-media");
  const imageWorkspace = document.querySelector("#image-workspace");
  const originalImage = document.querySelector("#original-image");
  const processedImage = document.querySelector("#processed-image");
  const previewStatus = document.querySelector("#image-preview-status");
  const notice = document.querySelector("#image-notice");
  const exportButton = document.querySelector("#export-image");
  const downloadImage = document.querySelector("#download-image");
  const newImageButton = document.querySelector("#new-image");
  const sourceMetadata = document.querySelector("#source-metadata");
  const comparisonHeading = document.querySelector("#comparison-heading");
  const uploadStatus = document.querySelector("#upload-status");
  const progressPanel = document.querySelector("#progress-indicator");
  const progressBar = document.querySelector("#progress-bar");

  const imageState = {
    sourceId: null,
    originalUrl: null,
    originalName: null,
    seed: null,
    recipe: null,
    previewObjectUrl: null,
    previewController: null,
    previewRevision: 0,
    debounceTimer: null,
    exporting: false,
    error: null,
    videoSource: null,
    videoJobId: null,
    videoPollTimer: null,
    videoPollController: null,
    videoPollRevision: 0,
    videoCancelPending: false,
    lastAnnouncedPhase: null,
    lastAnnouncedBucket: -1,
    lastAnnouncementAt: 0,
    videoPreviewUrl: null,
    videoPreviewController: null,
    videoPreviewRevision: 0,
    scheduleController: null,
    scheduleRevision: 0,
    scheduleTimer: null,
    effectMetadata: new Map(),
    sporadicDefaults: null,
    effectMetadataPromise: null,
    basicControllers: new Map(),
    basicTimers: new Map(),
    applyingBasicResolution: false,
    lastSchedule: null,
    selectedEffectId: null,
    videoEnabledEffects: new Map(),
    resolverStates: new Map(),
    metadataState: "loading",
    metadataRequestCount: 0,
    resolverRequestCount: 0,
    motionPreviewMode: "still",
    motionPreviewRevision: 0,
    motionPreviewController: null,
    motionStatusController: null,
    motionPollTimer: null,
    motionPollFailures: 0,
    motionActiveClipId: null,
    motionActiveSignature: null,
    motionReadyClipId: null,
    motionReadySignature: null,
    motionLastStatus: null,
    motionLastAnnouncedPhase: null,
    motionCreateRequestCount: 0,
    motionStatusRequestCount: 0,
    selectionCount: 0,
    performanceMarks: {},
  };

  // Kept inspectable while this transitional interface remains in one script.
  window.__glitchcraftState = imageState;

  const numberValue = (name) => Number(form.elements[name].value);
  const enabled = (name) => form.elements[name].checked;
  const currentMode = () => form.elements.mode.value;

  function buildRecipeV1() {
    return {
      schemaVersion: 1,
      seed: imageState.seed,
      effects: [
        {
          id: "legacy-noise",
          type: "noise",
          enabled: true,
          parameters: {
            amount: numberValue("amount"),
            strength: numberValue("strength"),
            monochromatic: enabled("monochromatic"),
          },
        },
        {
          id: "legacy-pixelation",
          type: "pixelation",
          enabled: numberValue("pixel_size") > 1,
          parameters: {pixel_size: numberValue("pixel_size")},
        },
        {
          id: "legacy-horizontal-glitch",
          type: "horizontal_glitch",
          enabled: enabled("glitch"),
          parameters: {
            count: numberValue("glitch_count"),
            shift: numberValue("glitch_shift"),
          },
        },
        {
          id: "legacy-distortion",
          type: "frame_shift",
          enabled: enabled("distortion"),
          parameters: {
            max_x: numberValue("distortion_x"),
            max_y: numberValue("distortion_y"),
          },
        },
        {
          id: "legacy-color-bleed",
          type: "color_bleed",
          enabled: enabled("color_bleed"),
          parameters: {max_shift: numberValue("color_bleed_shift")},
        },
        {
          id: "legacy-scan-lines",
          type: "scan_lines",
          enabled: enabled("scan_lines"),
          parameters: {
            gap: numberValue("scan_line_gap"),
            darkness: numberValue("scan_line_darkness"),
          },
        },
        {
          id: "legacy-static",
          type: "static",
          enabled: enabled("static"),
          parameters: {intensity: numberValue("static_intensity")},
        },
        {
          id: "legacy-flicker",
          type: "flicker",
          enabled: enabled("flicker"),
          parameters: {
            minimum: numberValue("flicker_min"),
            maximum: numberValue("flicker_max"),
          },
        },
      ],
    };
  }

  function temporalPanel(effectId) {
    return document.querySelector(
      `.temporal-control[data-effect-id="${CSS.escape(effectId)}"]`,
    );
  }

  function temporalNumber(panel, role) {
    const input = panel.querySelector(`[data-temporal-role="${role}"]`);
    return Number(input.value);
  }

  function buildEffectTiming(effectId) {
    const panel = temporalPanel(effectId);
    const mode = panel.querySelector('[data-temporal-role="mode"]').value;
    const startSeconds = temporalNumber(panel, "start");
    const endInput = panel.querySelector('[data-temporal-role="end"]');
    const endSeconds = endInput.value === "" ? null : Number(endInput.value);
    if (mode === "range") {
      return {mode, startSeconds, endSeconds};
    }
    if (mode === "sporadic") {
      return {
        mode,
        startSeconds,
        endSeconds,
        frequencyPerMinute: temporalNumber(panel, "frequency"),
        minimumDurationFrames: temporalNumber(panel, "minimum-duration"),
        maximumDurationFrames: temporalNumber(panel, "maximum-duration"),
        minimumCooldownFrames: temporalNumber(panel, "minimum-cooldown"),
        maximumCooldownFrames: temporalNumber(panel, "maximum-cooldown"),
      };
    }
    return {mode: "continuous", startSeconds, endSeconds};
  }

  function buildEffectVariation(effectId) {
    const panel = temporalPanel(effectId);
    return Object.fromEntries(
      [...panel.querySelectorAll("[data-variation-channel]")].map((select) => {
        const mode = select.value;
        const value = {mode};
        if (mode === "smooth") {
          value.periodFrames = Number(
            panel.querySelector(
              `[data-variation-period="${CSS.escape(select.dataset.variationChannel)}"]`,
            )?.value || select.dataset.periodFrames || 6,
          );
        }
        return [select.dataset.variationChannel, value];
      }),
    );
  }

  function buildRecipeV2() {
    const legacy = buildRecipeV1();
    return {
      schemaVersion: 2,
      seed: legacy.seed,
      effects: legacy.effects.map((effect) => {
        const panel = temporalPanel(effect.id);
        return {
          ...effect,
          enabled: imageState.videoEnabledEffects.has(effect.id)
            ? imageState.videoEnabledEffects.get(effect.id)
            : effect.enabled,
          intensity: temporalNumber(panel, "intensity"),
          timing: buildEffectTiming(effect.id),
          envelope: {
            attackFrames: temporalNumber(panel, "attack"),
            releaseFrames: temporalNumber(panel, "release"),
            curve: panel.querySelector('[data-temporal-role="curve"]').value,
          },
          variation: buildEffectVariation(effect.id),
        };
      }),
    };
  }

  function buildRecipe() {
    return currentMode() === "video" ? buildRecipeV2() : buildRecipeV1();
  }

  function labeledInput(fieldset, effectId, labelText, role, options = {}) {
    const wrapper = document.createElement("div");
    wrapper.className = "temporal-field";
    const id = `temporal-${effectId}-${role}`;
    const label = document.createElement("label");
    label.htmlFor = id;
    label.textContent = labelText;
    const input = document.createElement("input");
    input.id = id;
    input.type = options.type || "number";
    input.dataset.temporalRole = role;
    for (const [name, value] of Object.entries(options)) {
      if (name !== "type" && value !== null && value !== undefined) {
        input[name] = value;
      }
    }
    wrapper.append(label, input);
    fieldset.append(wrapper);
    return input;
  }

  function labeledSelect(fieldset, effectId, labelText, role, values, selected) {
    const wrapper = document.createElement("div");
    wrapper.className = "temporal-field";
    const id = `temporal-${effectId}-${role}`;
    const label = document.createElement("label");
    label.htmlFor = id;
    label.textContent = labelText;
    const select = document.createElement("select");
    select.id = id;
    select.dataset.temporalRole = role;
    for (const [value, text] of values) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = text;
      option.selected = value === selected;
      select.append(option);
    }
    wrapper.append(label, select);
    fieldset.append(wrapper);
    return select;
  }

  function basicField(section, effectId, labelText, role, options = {}) {
    const input = labeledInput(section, effectId, labelText, `basic-${role}`, options);
    input.dataset.basicRole = role;
    return input;
  }

  function intensityCategory(value) {
    const numeric = Number(value);
    if (numeric <= 20) {
      return "Subtle";
    }
    if (numeric <= 45) {
      return "Light";
    }
    if (numeric <= 70) {
      return "Moderate";
    }
    if (numeric <= 90) {
      return "Strong";
    }
    return "Maximum";
  }

  function updateIntensityPresentation(input) {
    const minimum = Number(input.min || 0);
    const maximum = Number(input.max || 100);
    const value = Math.min(maximum, Math.max(minimum, Number(input.value)));
    input.value = String(value);
    const percentage = maximum === minimum ? 0 : ((value - minimum) / (maximum - minimum)) * 100;
    input.style.setProperty("--range-progress", `${percentage}%`);
    input.setAttribute("aria-valuetext", `${value}, ${intensityCategory(value)} intensity`);
  }

  function effectEnabled(effectId) {
    if (imageState.videoEnabledEffects.has(effectId)) {
      return imageState.videoEnabledEffects.get(effectId);
    }
    return buildRecipeV1().effects.find((effect) => effect.id === effectId)?.enabled ?? false;
  }

  function nativeEffectCheckbox(effectId) {
    const names = {
      "legacy-horizontal-glitch": "glitch",
      "legacy-distortion": "distortion",
      "legacy-color-bleed": "color_bleed",
      "legacy-scan-lines": "scan_lines",
      "legacy-static": "static",
      "legacy-flicker": "flicker",
    };
    return names[effectId] ? form.elements[names[effectId]] : null;
  }

  function updateEnabledEffectCount() {
    const count = [...imageState.videoEnabledEffects.values()].filter(Boolean).length;
    document.querySelector("#enabled-effect-count").textContent =
      `${count} enabled`;
  }

  function updateRailItem(effectId) {
    const item = document.querySelector(
      `.effect-rail-item[data-effect-id="${CSS.escape(effectId)}"]`,
    );
    const panel = temporalPanel(effectId);
    if (!item || !panel) {
      return;
    }
    const enabledState = effectEnabled(effectId);
    item.querySelector('[data-effect-enable]').checked = enabledState;
    item.dataset.enabled = String(enabledState);
    const card = document.querySelector(
      `.control-card[data-effect-id="${CSS.escape(effectId)}"]`,
    );
    card?.setAttribute("aria-disabled", String(!enabledState));
    const summary = panel.querySelector("[data-basic-summary]")?.textContent;
    if (summary) {
      item.querySelector("[data-effect-summary]").textContent = summary;
    }
    item.querySelector("[data-custom-status]").textContent =
      panel.dataset.configurationOwnership === "custom" ? "Custom" : "";
    if (imageState.selectedEffectId === effectId) {
      document.querySelector("#selected-effect-status").textContent =
        enabledState ? "Enabled" : "Disabled";
    }
    updateEnabledEffectCount();
  }

  function selectEffect(effectId, {focus = false} = {}) {
    const startedAt = performance.now();
    if (!document.querySelector(`.control-card[data-effect-id="${CSS.escape(effectId)}"]`)) {
      return;
    }
    imageState.selectedEffectId = effectId;
    imageState.selectionCount += 1;
    for (const card of document.querySelectorAll(".control-card[data-effect-id]")) {
      const selected = card.dataset.effectId === effectId;
      card.hidden = !selected;
      card.inert = !selected;
    }
    for (const item of document.querySelectorAll(".effect-rail-item")) {
      const selected = item.dataset.effectId === effectId;
      item.dataset.selected = String(selected);
      const button = item.querySelector("[data-effect-select]");
      if (selected) {
        button.setAttribute("aria-current", "true");
      } else {
        button.removeAttribute("aria-current");
      }
    }
    const metadata = imageState.effectMetadata.get(temporalPanel(effectId)?.dataset.effectType);
    document.querySelector("#effect-inspector-heading").textContent =
      metadata?.name || effectNames[temporalPanel(effectId)?.dataset.effectType] || "Effect controls";
    document.querySelector("#effect-inspector-summary").textContent =
      metadata?.basicControls?.intensityHelperText || "Adjust appearance and timing for this effect.";
    updateRailItem(effectId);
    if (focus) {
      document.querySelector(
        `.effect-rail-item[data-effect-id="${CSS.escape(effectId)}"] [data-effect-select]`,
      )?.focus();
    }
    imageState.performanceMarks.effectSelectionMs = performance.now() - startedAt;
  }

  function setVideoEffectEnabled(effectId, nextEnabled) {
    imageState.videoEnabledEffects.set(effectId, nextEnabled);
    const native = nativeEffectCheckbox(effectId);
    if (native && native.checked !== nextEnabled) {
      native.checked = nextEnabled;
      native.dispatchEvent(new Event("change", {bubbles: true}));
    } else {
      scheduleTemporalRefresh();
    }
    updateRailItem(effectId);
  }

  function createRailItem(card, metadata) {
    const effectId = card.dataset.effectId;
    if (document.querySelector(`.effect-rail-item[data-effect-id="${CSS.escape(effectId)}"]`)) {
      return;
    }
    const item = document.createElement("li");
    item.className = "effect-rail-item";
    item.dataset.effectId = effectId;
    item.dataset.selected = "false";
    const enableLabel = document.createElement("label");
    enableLabel.className = "effect-enable";
    const enable = document.createElement("input");
    enable.type = "checkbox";
    enable.dataset.effectEnable = "";
    enable.checked = effectEnabled(effectId);
    enable.setAttribute("aria-label", `Enable ${metadata.name}`);
    enable.addEventListener("change", () => setVideoEffectEnabled(effectId, enable.checked));
    enableLabel.append(enable);
    const select = document.createElement("button");
    select.type = "button";
    select.className = "effect-select";
    select.dataset.effectSelect = "";
    select.innerHTML =
      `<strong></strong><span data-effect-summary>Resolving defaults…</span>` +
      `<span data-custom-status></span>`;
    select.querySelector("strong").textContent = metadata.name;
    select.setAttribute("aria-label", `Edit ${metadata.name}`);
    select.addEventListener("click", () => selectEffect(effectId));
    item.append(enableLabel, select);
    document.querySelector("#effects-rail-list").append(item);
  }

  function setResolverState(effectId, state, message = "") {
    imageState.resolverStates.set(effectId, state);
    const panel = temporalPanel(effectId);
    if (!panel) {
      return;
    }
    panel.dataset.resolverState = state;
    const validation = panel.querySelector("[data-basic-validation]");
    const retry = panel.querySelector("[data-retry-resolver]");
    if (state === "loading") {
      validation.textContent = "Resolving deterministic defaults…";
      retry.hidden = true;
    } else if (state === "error") {
      validation.textContent = message || "Basic controls could not be resolved.";
      retry.hidden = false;
    } else {
      if (validation.textContent === "Resolving deterministic defaults…") {
        validation.textContent = "";
      }
      retry.hidden = true;
    }
    updateRailItem(effectId);
  }

  function videoRecipeReady() {
    return (
      imageState.metadataState === "ready" &&
      [...imageState.videoEnabledEffects.entries()]
        .filter(([, enabledState]) => enabledState)
        .every(([effectId]) => imageState.resolverStates.get(effectId) === "ready")
    );
  }

  function setBasicOwnership(panel, ownership, message = "") {
    panel.dataset.configurationOwnership = ownership;
    const status = panel.querySelector("[data-basic-status]");
    const reset = panel.querySelector("[data-reset-basic]");
    status.textContent =
      message ||
      (ownership === "custom" ? "Advanced timing is customized." : "Using Basic-derived settings.");
    reset.hidden = ownership !== "custom";
    updateRailItem(panel.dataset.effectId);
  }

  function applyResolvedSettings(panel, resolved) {
    imageState.applyingBasicResolution = true;
    try {
      panel.querySelector('[data-temporal-role="intensity"]').value = String(resolved.intensity);
      panel.querySelector('[data-temporal-role="mode"]').value = resolved.timing.mode;
      panel.querySelector('[data-temporal-role="start"]').value = String(
        resolved.timing.startSeconds ?? 0,
      );
      panel.querySelector('[data-temporal-role="end"]').value =
        resolved.timing.endSeconds ?? "";
      if (resolved.timing.mode === "sporadic") {
        const values = {
          frequency: resolved.timing.frequencyPerMinute,
          "minimum-duration": resolved.timing.minimumDurationFrames,
          "maximum-duration": resolved.timing.maximumDurationFrames,
          "minimum-cooldown": resolved.timing.minimumCooldownFrames,
          "maximum-cooldown": resolved.timing.maximumCooldownFrames,
        };
        for (const [role, value] of Object.entries(values)) {
          panel.querySelector(`[data-temporal-role="${role}"]`).value = String(value);
        }
      }
      panel.querySelector('[data-temporal-role="attack"]').value = String(
        resolved.envelope.attackFrames,
      );
      panel.querySelector('[data-temporal-role="release"]').value = String(
        resolved.envelope.releaseFrames,
      );
      panel.querySelector('[data-temporal-role="curve"]').value = resolved.envelope.curve;
      for (const [channel, specification] of Object.entries(resolved.variation)) {
        const select = panel.querySelector(`[data-variation-channel="${channel}"]`);
        if (select) {
          select.value = specification.mode;
          select.dataset.periodFrames = String(specification.periodFrames || 6);
          const period = panel.querySelector(`[data-variation-period="${channel}"]`);
          if (period) {
            period.value = String(specification.periodFrames || 6);
          }
        }
      }
    } finally {
      imageState.applyingBasicResolution = false;
    }
  }

  async function resolveBasicSettings(effectId, {announce = false} = {}) {
    const panel = temporalPanel(effectId);
    const metadata = imageState.effectMetadata.get(panel.dataset.effectType);
    if (!metadata) {
      setResolverState(effectId, "error", "Effect metadata is unavailable.");
      return false;
    }
    const minimum = Number(panel.querySelector('[data-basic-role="minimum-duration"]').value);
    const maximum = Number(panel.querySelector('[data-basic-role="maximum-duration"]').value);
    const validation = panel.querySelector("[data-basic-validation]");
    if (minimum > maximum) {
      validation.textContent = "Minimum burst length cannot exceed maximum burst length.";
      return false;
    }
    validation.textContent = "";
    imageState.basicControllers.get(effectId)?.abort();
    const controller = new AbortController();
    imageState.basicControllers.set(effectId, controller);
    imageState.resolverRequestCount += 1;
    setResolverState(effectId, "loading");
    const payload = {
      contractVersion: 1,
      effectType: metadata.type,
      intensity: Number(panel.querySelector('[data-basic-role="intensity-number"]').value),
      minimumDurationFrames: minimum,
      maximumDurationFrames: maximum,
    };
    try {
      const response = await fetch("/api/effects/resolve-basic", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
      if (!response.ok) {
        throw new Error(await errorMessage(response, "Basic controls could not be resolved."));
      }
      const resolution = await response.json();
      if (imageState.basicControllers.get(effectId) !== controller) {
        return false;
      }
      applyResolvedSettings(panel, resolution.resolved);
      panel.querySelector("[data-basic-summary]").textContent = [
        resolution.summary.label,
        resolution.summary.frequencyPerMinute === null
          ? "Continuous activity"
          : `About ${resolution.summary.frequencyPerMinute} events per minute`,
        `${minimum}–${maximum} frames${metadata.basicControls.durationUserControllable ? " per burst" : " (used only after choosing burst timing)"}`,
      ].join(" · ");
      setBasicOwnership(
        panel,
        "basic",
        announce ? "Basic controls replaced the previous custom settings." : "",
      );
      setResolverState(effectId, "ready");
      updateRailItem(effectId);
      updateTemporalVisibility();
      return true;
    } catch (error) {
      if (error.name !== "AbortError") {
        setResolverState(effectId, "error", error.message);
      }
      return false;
    } finally {
      if (imageState.basicControllers.get(effectId) === controller) {
        imageState.basicControllers.delete(effectId);
      }
    }
  }

  function scheduleBasicResolution(effectId) {
    window.clearTimeout(imageState.basicTimers.get(effectId));
    imageState.basicTimers.set(
      effectId,
      window.setTimeout(async () => {
        const panel = temporalPanel(effectId);
        const wasCustom = panel.dataset.configurationOwnership === "custom";
        if (await resolveBasicSettings(effectId, {announce: wasCustom})) {
          scheduleTemporalRefresh();
        }
      }, 180),
    );
  }

  function markAdvancedCustom(panel) {
    const effectId = panel.dataset.effectId;
    window.clearTimeout(imageState.basicTimers.get(effectId));
    imageState.basicTimers.delete(effectId);
    imageState.basicControllers.get(effectId)?.abort();
    imageState.basicControllers.delete(effectId);
    setBasicOwnership(panel, "custom");
    panel.querySelector("[data-basic-summary]").textContent =
      "Custom advanced timing · Exact values are shown below.";
  }

  function installTimingPanel(card, metadata) {
    const effectId = card.dataset.effectId;
    if (card.querySelector(".temporal-control")) {
      return;
    }
    if (!imageState.videoEnabledEffects.has(effectId)) {
      imageState.videoEnabledEffects.set(
        effectId,
        buildRecipeV1().effects.find((effect) => effect.id === effectId)?.enabled ?? false,
      );
    }
    const defaults = metadata.naturalVideoDefaults;
    const timing = defaults.timing;
    const envelope = defaults.envelope;
    const sporadicDefaults = imageState.sporadicDefaults;
    const container = document.createElement("div");
    container.className = "temporal-control";
    container.dataset.effectId = effectId;
    container.dataset.effectType = metadata.type;
    container.dataset.configurationOwnership = "basic";
    const basic = document.createElement("fieldset");
    basic.className = "basic-effect-controls";
    const basicLegend = document.createElement("legend");
    basicLegend.textContent = "Basic controls";
    const basicGrid = document.createElement("div");
    basicGrid.className = "basic-control-grid";
    const intensityRange = basicField(
      basicGrid,
      effectId,
      metadata.basicControls.intensityLabel,
      "intensity",
      {
        type: "range",
        min: metadata.basicControls.intensityRange.minimum,
        max: metadata.basicControls.intensityRange.maximum,
        step: "1",
        value: metadata.basicControls.defaultIntensity,
      },
    );
    intensityRange.setAttribute(
      "aria-describedby",
      `basic-${effectId}-helper basic-${effectId}-status`,
    );
    intensityRange.classList.add("effect-intensity-slider");
    updateIntensityPresentation(intensityRange);
    basicField(basicGrid, effectId, "Intensity value", "intensity-number", {
      min: metadata.basicControls.intensityRange.minimum,
      max: metadata.basicControls.intensityRange.maximum,
      step: "1",
      value: metadata.basicControls.defaultIntensity,
    });
    const minimumDuration = basicField(
      basicGrid,
      effectId,
      "Minimum burst length (frames)",
      "minimum-duration",
      {
        min: metadata.basicControls.allowedDurationFrames.minimum,
        max: metadata.basicControls.allowedDurationFrames.maximum,
        step: "1",
        value: metadata.basicControls.defaultDurationFrames.minimum,
      },
    );
    const maximumDuration = basicField(
      basicGrid,
      effectId,
      "Maximum burst length (frames)",
      "maximum-duration",
      {
        min: metadata.basicControls.allowedDurationFrames.minimum,
        max: metadata.basicControls.allowedDurationFrames.maximum,
        step: "1",
        value: metadata.basicControls.defaultDurationFrames.maximum,
      },
    );
    minimumDuration.disabled = maximumDuration.disabled =
      !metadata.basicControls.durationUserControllable;
    const helper = document.createElement("p");
    helper.id = `basic-${effectId}-helper`;
    helper.className = "field-help";
    helper.textContent = metadata.basicControls.intensityHelperText;
    const durationContext = document.createElement("p");
    durationContext.dataset.durationContext = "";
    durationContext.className = "field-help";
    const basicSummary = document.createElement("p");
    basicSummary.dataset.basicSummary = "";
    basicSummary.className = "basic-summary";
    const validation = document.createElement("p");
    validation.dataset.basicValidation = "";
    validation.className = "field-error";
    validation.id = `basic-${effectId}-validation`;
    validation.setAttribute("role", "alert");
    minimumDuration.setAttribute("aria-describedby", validation.id);
    maximumDuration.setAttribute("aria-describedby", validation.id);
    const ownership = document.createElement("p");
    ownership.id = `basic-${effectId}-status`;
    ownership.dataset.basicStatus = "";
    ownership.className = "quiet-status";
    ownership.textContent = "Using Basic-derived settings.";
    const reset = document.createElement("button");
    reset.type = "button";
    reset.className = "action action-quiet compact-action";
    reset.dataset.resetBasic = "";
    reset.textContent = "Reset to Basic controls";
    reset.hidden = true;
    reset.addEventListener("click", async () => {
      if (await resolveBasicSettings(effectId, {announce: true})) {
        scheduleTemporalRefresh();
      }
    });
    const retryResolver = document.createElement("button");
    retryResolver.type = "button";
    retryResolver.className = "action action-quiet compact-action";
    retryResolver.dataset.retryResolver = "";
    retryResolver.textContent = "Retry this effect";
    retryResolver.hidden = true;
    retryResolver.addEventListener("click", () => resolveBasicSettings(effectId, {announce: true}));
    basic.append(
      basicLegend,
      basicGrid,
      helper,
      durationContext,
      basicSummary,
      validation,
      ownership,
      reset,
      retryResolver,
    );
    const appearance = document.createElement("section");
    appearance.className = "appearance-effect-controls";
    const appearanceHeading = document.createElement("h3");
    appearanceHeading.textContent = "Appearance";
    appearance.append(appearanceHeading, ...card.childNodes);
    const details = document.createElement("details");
    details.className = "advanced-effect-controls";
    const summary = document.createElement("summary");
    summary.textContent = "Advanced controls";
    const fieldset = document.createElement("fieldset");
    const legend = document.createElement("legend");
    legend.textContent = `${metadata.name} timing`;
    fieldset.append(legend);
    labeledSelect(
      fieldset,
      effectId,
      "Timing mode",
      "mode",
      [
        ["continuous", "Continuous"],
        ["range", "Selected range"],
        ["sporadic", "Sporadic bursts"],
      ],
      timing.mode,
    );
    const bounds = document.createElement("div");
    bounds.className = "temporal-grid";
    bounds.dataset.timingGroup = "bounds";
    fieldset.append(bounds);
    labeledInput(bounds, effectId, "Start time (seconds)", "start", {
      min: "0",
      step: "0.01",
      value: timing.startSeconds ?? 0,
    });
    labeledInput(bounds, effectId, "End time (blank means source end)", "end", {
      min: "0.01",
      step: "0.01",
      value: timing.endSeconds ?? "",
    });
    const sporadic = document.createElement("div");
    sporadic.className = "temporal-grid";
    sporadic.dataset.timingGroup = "sporadic";
    fieldset.append(sporadic);
    labeledInput(sporadic, effectId, "Events per minute", "frequency", {
      min: "0.1",
      max: "120",
      step: "any",
      value: timing.frequencyPerMinute ?? sporadicDefaults.frequencyPerMinute,
    });
    labeledInput(sporadic, effectId, "Minimum duration (frames)", "minimum-duration", {
      min: "1",
      max: "3600",
      step: "1",
      value: timing.minimumDurationFrames ?? sporadicDefaults.minimumDurationFrames,
    });
    labeledInput(sporadic, effectId, "Maximum duration (frames)", "maximum-duration", {
      min: "1",
      max: "3600",
      step: "1",
      value: timing.maximumDurationFrames ?? sporadicDefaults.maximumDurationFrames,
    });
    labeledInput(sporadic, effectId, "Minimum cooldown (frames)", "minimum-cooldown", {
      min: "0",
      max: "36000",
      step: "1",
      value: timing.minimumCooldownFrames ?? sporadicDefaults.minimumCooldownFrames,
    });
    labeledInput(sporadic, effectId, "Maximum cooldown (frames)", "maximum-cooldown", {
      min: "0",
      max: "36000",
      step: "1",
      value: timing.maximumCooldownFrames ?? sporadicDefaults.maximumCooldownFrames,
    });
    const envelopeFields = document.createElement("div");
    envelopeFields.className = "temporal-grid";
    fieldset.append(envelopeFields);
    labeledInput(envelopeFields, effectId, "Attack (frames)", "attack", {
      min: "0",
      max: "3600",
      step: "1",
      value: envelope.attackFrames,
    });
    labeledInput(envelopeFields, effectId, "Release (frames)", "release", {
      min: "0",
      max: "3600",
      step: "1",
      value: envelope.releaseFrames,
    });
    labeledInput(envelopeFields, effectId, "Visual Strength", "intensity", {
      min: "0",
      max: "1",
      step: "any",
      value: "1",
    });
    labeledSelect(
      envelopeFields,
      effectId,
      "Envelope curve",
      "curve",
      [
        ["linear", "Linear"],
        ["easeIn", "Ease in"],
        ["easeOut", "Ease out"],
        ["easeInOut", "Ease in/out"],
        ["sharp", "Sharp"],
      ],
      envelope.curve,
    );
    for (const [channelName, channel] of Object.entries(metadata.variationChannels)) {
      const select = labeledSelect(
        fieldset,
        effectId,
        `${channelName} variation`,
        `variation-${channelName}`,
        channel.supportedModes.map((mode) => [
          mode,
          {perFrame: "Change every frame", perEvent: "Stable for burst", smooth: "Smooth drift"}[
            mode
          ],
        ]),
        channel.default.mode,
      );
      select.dataset.variationChannel = channelName;
      select.dataset.periodFrames = String(channel.default.periodFrames || 6);
      if (channel.supportedModes.includes("smooth")) {
        const period = labeledInput(
          fieldset,
          effectId,
          `${channelName} smooth period (frames)`,
          `variation-period-${channelName}`,
          {
            min: "2",
            max: "3600",
            step: "1",
            value: channel.default.periodFrames || 6,
          },
        );
        period.dataset.variationPeriod = channelName;
      }
    }
    const help = document.createElement("p");
    help.className = "field-help";
    help.textContent =
      "Durations and cooldowns use decoded frames. Schedules are seeded and repeat after restart.";
    fieldset.append(help);
    const seed = document.createElement("p");
    seed.className = "field-help";
    seed.textContent = "Recipe seed: ";
    const seedValue = document.createElement("output");
    seedValue.dataset.recipeSeed = "";
    seedValue.textContent = imageState.seed ?? "assigned after upload";
    seed.append(seedValue);
    fieldset.append(seed);
    details.append(summary, fieldset);
    container.append(basic, details);
    card.replaceChildren(container, appearance);
    document.querySelector("#effect-inspector-panels").append(card);
    createRailItem(card, metadata);
    if (!imageState.selectedEffectId && effectEnabled(effectId)) {
      selectEffect(effectId);
    } else if (imageState.selectedEffectId) {
      selectEffect(imageState.selectedEffectId);
    }
  }

  function organizeEffectCards() {
    const target =
      currentMode() === "video"
        ? document.querySelector("#effect-inspector-panels")
        : document.querySelector("#effect-controls .control-grid");
    for (const card of document.querySelectorAll(".control-card[data-effect-id]")) {
      target.append(card);
      if (currentMode() === "image") {
        card.hidden = false;
        card.inert = false;
      }
    }
    if (currentMode() === "video" && imageState.selectedEffectId) {
      selectEffect(imageState.selectedEffectId);
    }
  }

  async function loadEffectMetadata() {
    const state = document.querySelector("#effect-metadata-state");
    const retry = document.querySelector("#retry-effect-metadata");
    imageState.metadataState = "loading";
    imageState.metadataRequestCount += 1;
    state.dataset.state = "loading";
    state.textContent = "Loading effect controls…";
    retry.hidden = true;
    const startedAt = performance.now();
    try {
      const response = await fetch("/api/effects");
      if (!response.ok) {
        throw new Error("Effect timing metadata could not be loaded.");
      }
      const payload = await response.json();
      imageState.sporadicDefaults = payload.sporadicControlDefaults;
      const resolutions = payload.effects.map(async (metadata) => {
        imageState.effectMetadata.set(metadata.type, metadata);
        const card = document.querySelector(
          `.control-card[data-effect-type="${CSS.escape(metadata.type)}"]`,
        );
        if (!card) {
          return;
        }
        installTimingPanel(card, metadata);
        const resolved = await resolveBasicSettings(card.dataset.effectId);
        if (!resolved) {
          throw new Error(`${metadata.name} defaults did not resolve.`);
        }
      });
      imageState.metadataState = "ready";
      imageState.performanceMarks.metadataToFirstInspectorMs = performance.now() - startedAt;
      const results = await Promise.allSettled(resolutions);
      const failed = results.filter((result) => result.status === "rejected").length;
      state.dataset.state = failed ? "warning" : "ready";
      state.textContent = failed
        ? `${payload.effects.length - failed} effects ready; ${failed} need attention.`
        : `${payload.effects.length} effects ready`;
      updateTemporalVisibility();
      organizeEffectCards();
      return results;
    } catch (error) {
      imageState.metadataState = "error";
      state.dataset.state = "error";
      state.textContent = `${error.message} The current preview is preserved.`;
      retry.hidden = false;
      throw error;
    }
  }

  function updateTemporalVisibility() {
    const effects = buildRecipeV1().effects;
    for (const effect of effects) {
      const panel = temporalPanel(effect.id);
      if (!panel) {
        continue;
      }
      panel.hidden = false;
      panel.dataset.effectEnabled = String(effectEnabled(effect.id));
      const mode = panel.querySelector('[data-temporal-role="mode"]').value;
      const sporadic = panel.querySelector('[data-timing-group="sporadic"]');
      sporadic.hidden = mode !== "sporadic";
      for (const input of sporadic.querySelectorAll("input, select")) {
        input.disabled = mode !== "sporadic";
      }
      const end = panel.querySelector('[data-temporal-role="end"]');
      end.required = mode === "range";
      for (const select of panel.querySelectorAll("[data-variation-channel]")) {
        const period = panel.querySelector(
          `[data-variation-period="${CSS.escape(select.dataset.variationChannel)}"]`,
        );
        if (period) {
          period.disabled = select.value !== "smooth";
          period.closest(".temporal-field").hidden = period.disabled;
        }
      }
    }
  }

  function updateBasicDurationContexts() {
    const frameRate = Number(imageState.videoSource?.frameRate || 0);
    for (const panel of document.querySelectorAll(".temporal-control")) {
      const minimum = Number(
        panel.querySelector('[data-basic-role="minimum-duration"]').value,
      );
      const maximum = Number(
        panel.querySelector('[data-basic-role="maximum-duration"]').value,
      );
      panel.querySelector("[data-duration-context]").textContent =
        frameRate > 0
          ? `${(minimum / frameRate).toFixed(2)}–${(maximum / frameRate).toFixed(2)} seconds at ${frameRate.toFixed(2)} fps`
          : "Frame durations will be shown in seconds after a video is uploaded.";
    }
  }

  function setNotice(message, kind = "status") {
    imageState.error = kind === "error" ? message : null;
    notice.textContent = message;
    notice.dataset.kind = kind;
    notice.setAttribute("role", kind === "error" ? "alert" : "status");
    notice.hidden = !message;
  }

  async function errorMessage(response, fallback) {
    try {
      const payload = await response.json();
      return payload.message || fallback;
    } catch {
      return fallback;
    }
  }

  function replacePreviewUrl(blob, revision) {
    const nextUrl = URL.createObjectURL(blob);
    if (imageState.previewObjectUrl) {
      URL.revokeObjectURL(imageState.previewObjectUrl);
    }
    imageState.previewObjectUrl = nextUrl;
    processedImage.src = nextUrl;
    processedImage.dataset.revision = String(revision);
  }

  async function requestPreview() {
    if (!imageState.sourceId || currentMode() !== "image") {
      return;
    }
    if (imageState.previewController) {
      imageState.previewController.abort();
    }
    const revision = ++imageState.previewRevision;
    const controller = new AbortController();
    imageState.previewController = controller;
    imageState.recipe = buildRecipe();
    imageWorkspace.setAttribute("aria-busy", "true");
    previewStatus.textContent = "Updating preview…";

    try {
      const response = await fetch(
        `/api/image-sources/${encodeURIComponent(imageState.sourceId)}/preview`,
        {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({recipe: imageState.recipe}),
          signal: controller.signal,
        },
      );
      if (!response.ok) {
        throw new Error(await errorMessage(response, "Preview could not be updated."));
      }
      const blob = await response.blob();
      if (revision !== imageState.previewRevision) {
        return;
      }
      replacePreviewUrl(blob, revision);
      previewStatus.textContent = "Preview ready";
      setNotice("");
    } catch (error) {
      if (error.name !== "AbortError" && revision === imageState.previewRevision) {
        previewStatus.textContent = "Preview unavailable";
        setNotice(error.message, "error");
      }
    } finally {
      if (revision === imageState.previewRevision) {
        imageWorkspace.setAttribute("aria-busy", "false");
        imageState.previewController = null;
      }
    }
  }

  function schedulePreview() {
    window.clearTimeout(imageState.debounceTimer);
    if (currentMode() === "image" && imageState.sourceId) {
      imageState.debounceTimer = window.setTimeout(requestPreview, 175);
    } else if (currentMode() === "video" && imageState.videoSource) {
      imageState.debounceTimer = window.setTimeout(requestVideoPreview, 175);
    }
  }

  async function uploadImageSource() {
    const file = fileInput.files[0];
    if (!file) {
      setNotice("Choose an image before continuing.", "error");
      fileInput.focus();
      return;
    }
    submitButton.disabled = true;
    uploadStatus.textContent = "Uploading source…";
    setNotice("");
    const body = new FormData();
    body.append("image", file);
    try {
      const response = await fetch("/api/image-sources", {method: "POST", body});
      if (!response.ok) {
        throw new Error(await errorMessage(response, "The image could not be uploaded."));
      }
      const source = await response.json();
      imageState.sourceId = source.sourceId;
      imageState.originalUrl = source.originalUrl;
      imageState.originalName = source.originalName;
      imageState.seed = source.seed;
      imageState.previewRevision = 0;
      originalImage.src = source.originalUrl;
      processedImage.removeAttribute("src");
      sourceMetadata.textContent =
        `${source.originalName} · ${source.width} × ${source.height} · ${source.format}`;
      downloadImage.hidden = true;
      imageWorkspace.hidden = false;
      await requestPreview();
      comparisonHeading.focus();
    } catch (error) {
      setNotice(error.message, "error");
    } finally {
      submitButton.disabled = false;
      uploadStatus.textContent = "";
    }
  }

  async function exportImage() {
    if (!imageState.sourceId || imageState.exporting) {
      return;
    }
    imageState.exporting = true;
    exportButton.disabled = true;
    exportButton.textContent = "Exporting image…";
    imageState.recipe = buildRecipe();
    try {
      const response = await fetch(
        `/api/image-sources/${encodeURIComponent(imageState.sourceId)}/export`,
        {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({recipe: imageState.recipe}),
        },
      );
      if (!response.ok) {
        throw new Error(await errorMessage(response, "The image could not be exported."));
      }
      const output = await response.json();
      downloadImage.href = output.downloadUrl;
      downloadImage.download = output.fileName;
      downloadImage.hidden = false;
      setNotice(`${output.fileName} is ready to download.`, "success");
      downloadImage.focus();
    } catch (error) {
      setNotice(error.message, "error");
    } finally {
      imageState.exporting = false;
      exportButton.disabled = false;
      exportButton.textContent = "Export PNG";
    }
  }

  function resetImageWorkspace() {
    window.clearTimeout(imageState.debounceTimer);
    if (imageState.previewController) {
      imageState.previewController.abort();
    }
    if (imageState.previewObjectUrl) {
      URL.revokeObjectURL(imageState.previewObjectUrl);
    }
    Object.assign(imageState, {
      sourceId: null,
      originalUrl: null,
      originalName: null,
      seed: null,
      recipe: null,
      previewObjectUrl: null,
      previewController: null,
      previewRevision: 0,
      exporting: false,
      error: null,
    });
    originalImage.removeAttribute("src");
    processedImage.removeAttribute("src");
    downloadImage.hidden = true;
    imageWorkspace.hidden = true;
    fileInput.value = "";
    setNotice("");
    fileInput.focus();
  }

  function toggleSubControls(checkboxName, targetId) {
    const checkbox = form.elements[checkboxName];
    const target = document.querySelector(targetId);
    const update = () => {
      target.hidden = !checkbox.checked;
    };
    checkbox.addEventListener("change", update);
    update();
  }

  function updateMode() {
    const imageMode = currentMode() === "image";
    document.body.dataset.mode = imageMode ? "image" : "video";
    submitButton.textContent = imageMode ? "Upload image" : "Create video preview";
    fileInput.accept = imageMode
      ? ".png,.jpg,.jpeg,.bmp,.tif,.tiff"
      : ".mp4,.avi,.mov,.mkv";
    document.querySelector("#workspace-mode-status").textContent =
      imageMode ? "Image mode" : "Video mode";
    document.querySelector("#file-support-help").textContent = imageMode
      ? "Supported images: PNG, JPEG, BMP, and TIFF."
      : "Supported videos: MP4, AVI, MOV, and MKV.";
    document.querySelector("#preview-section").hidden = imageMode;
    if (imageMode) {
      setMotionMode("still");
    }
    if (imageState.sourceId) {
      imageWorkspace.hidden = !imageMode;
    }
    if (imageState.effectMetadata.size) {
      organizeEffectCards();
    }
    updateTemporalVisibility();
  }

  function updateRangeOutputs() {
    document.querySelector("#amount-value").textContent = `${form.elements.amount.value}%`;
    document.querySelector("#strength-value").textContent = form.elements.strength.value;
    document.querySelector("#pixel_size-value").textContent =
      `${form.elements.pixel_size.value} px`;
  }

  function setPreviewStageState(state, heading, detail) {
    const stage = document.querySelector("#video-preview-stage");
    const message = document.querySelector("#preview-state");
    stage.dataset.state = state;
    stage.setAttribute("aria-busy", String(state === "loading"));
    message.querySelector("strong").textContent = heading;
    message.querySelector("span").textContent = detail;
    document.querySelector("#retry-video-preview").hidden = state !== "error";
  }

  function formatMotionTimestamp(seconds) {
    const safe = Math.max(0, Number(seconds) || 0);
    const minutes = Math.floor(safe / 60);
    const remainder = (safe % 60).toFixed(3).padStart(6, "0");
    return `${String(minutes).padStart(2, "0")}:${remainder}`;
  }

  function motionWindowValues() {
    return {
      beforeSeconds: Number(document.querySelector("#motion-before").value),
      afterSeconds: Number(document.querySelector("#motion-after").value),
    };
  }

  function motionPreviewSignature() {
    if (!imageState.videoSource) {
      return null;
    }
    const windowValues = motionWindowValues();
    return JSON.stringify({
      sourceId: imageState.videoSource.sourceId,
      recipe: buildRecipe(),
      timestampSeconds: Number(document.querySelector("#video-preview-time").value),
      ...windowValues,
    });
  }

  function updateMotionWindowSummary() {
    const {beforeSeconds, afterSeconds} = motionWindowValues();
    const anchor = Number(document.querySelector("#video-preview-time").value);
    const total = beforeSeconds + afterSeconds;
    const compact = (value) => Number(value).toLocaleString("en-US", {maximumFractionDigits: 1});
    document.querySelector("#motion-preview-window-summary").textContent =
      `${compact(beforeSeconds)} second${beforeSeconds === 1 ? "" : "s"} before · ` +
      `${compact(afterSeconds)} second${afterSeconds === 1 ? "" : "s"} after`;
    document.querySelector("#motion-preview-anchor").textContent =
      `Motion preview around ${formatMotionTimestamp(anchor)} · ${compact(total)} seconds requested`;
    const action = document.querySelector("#create-motion-preview");
    action.disabled = !imageState.videoSource || !videoRecipeReady() || total > 5 || total < 0.5;
  }

  async function submitVideoPreview() {
    const file = fileInput.files[0];
    if (!file) {
      setNotice("Choose a video before continuing.", "error");
      return;
    }
    if (!videoRecipeReady()) {
      setNotice(
        "Enabled effects must finish loading successfully before a video preview can be created.",
        "error",
      );
      document.querySelector("#effect-metadata-state").focus?.();
      return;
    }
    submitButton.disabled = true;
    uploadStatus.textContent = "Inspecting and storing video…";
    const body = new FormData();
    body.append("video", file);
    try {
      setPreviewStageState(
        "loading",
        "Inspecting video",
        "The previous preview remains visible until the new frame is ready.",
      );
      const response = await fetch("/api/video-sources", {method: "POST", body});
      if (!response.ok) {
        throw new Error(await errorMessage(response, "The video could not be uploaded."));
      }
      const source = await response.json();
      clearMotionPreview({deleteRemote: true});
      imageState.videoSource = source;
      imageState.seed = source.seed;
      for (const output of document.querySelectorAll("[data-recipe-seed]")) {
        output.textContent = String(source.seed);
      }
      updateBasicDurationContexts();
      document.querySelector("#video-source-metadata").textContent =
        `${source.originalName} · ${source.width} × ${source.height} · ` +
        `${source.durationSeconds.toFixed(2)}s · ${source.videoCodec}` +
        (source.hasAudio ? ` · audio: ${source.audioCodec}` : " · no audio");
      const timeInput = document.querySelector("#video-preview-time");
      timeInput.max = String(Math.max(0, source.durationSeconds - 0.001));
      document.querySelector("#preview-section").hidden = false;
      document.querySelector("#workspace-source-status").textContent = source.originalName;
      document.querySelector("#render-status-badge").textContent = "Ready to render";
      updateMotionWindowSummary();
      await Promise.allSettled([requestEffectSchedule(), requestVideoPreview()]);
      setNotice("");
    } catch (error) {
      setNotice(error.message, "error");
    } finally {
      submitButton.disabled = false;
      uploadStatus.textContent = "";
    }
  }

  async function requestVideoPreview() {
    const source = imageState.videoSource;
    if (!source) {
      return;
    }
    imageState.videoPreviewController?.abort();
    const controller = new AbortController();
    const revision = ++imageState.videoPreviewRevision;
    imageState.videoPreviewController = controller;
    setPreviewStageState(
      "loading",
      "Updating preview",
      "The previous frame stays visible while this timestamp is processed.",
    );
    try {
      const response = await fetch(
        `/api/video-sources/${encodeURIComponent(source.sourceId)}/preview`,
        {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            recipe: buildRecipe(),
            timestampSeconds: Number(document.querySelector("#video-preview-time").value),
          }),
          signal: controller.signal,
        },
      );
      if (!response.ok) {
        throw new Error(await errorMessage(response, "Video preview failed."));
      }
      const blob = await response.blob();
      if (revision !== imageState.videoPreviewRevision) {
        return;
      }
      releaseVideoPreview();
      imageState.videoPreviewUrl = URL.createObjectURL(blob);
      document.querySelector("#preview-image").src = imageState.videoPreviewUrl;
      setPreviewStageState("ready", "Preview ready", "Processed frame is current.");
      const activeCount = Number(response.headers.get("X-GlitchCraft-Active-Effect-Count") || 0);
      const activeIds = (response.headers.get("X-GlitchCraft-Active-Effect-Ids") || "")
        .split(",")
        .filter(Boolean);
      document.querySelector("#preview-active-state").textContent = activeCount
        ? `${activeCount} scheduled ${activeCount === 1 ? "effect" : "effects"} active: ${activeIds
            .map((id) => effectNames[buildRecipeV1().effects.find((effect) => effect.id === id)?.type] || id)
            .join(", ")}.`
        : "No scheduled effects are active here.";
    } catch (error) {
      if (error.name !== "AbortError" && revision === imageState.videoPreviewRevision) {
        setNotice(error.message, "error");
        setPreviewStageState(
          "error",
          "Preview could not be updated",
          `${error.message} The previous frame is still available.`,
        );
      }
    } finally {
      if (imageState.videoPreviewController === controller) {
        imageState.videoPreviewController = null;
      }
    }
  }

  function releaseVideoPreview() {
    imageState.videoPreviewController?.abort();
    imageState.videoPreviewController = null;
    if (imageState.videoPreviewUrl) {
      URL.revokeObjectURL(imageState.videoPreviewUrl);
      imageState.videoPreviewUrl = null;
    }
  }

  function stopMotionPolling() {
    window.clearTimeout(imageState.motionPollTimer);
    imageState.motionPollTimer = null;
    imageState.motionStatusController?.abort();
    imageState.motionStatusController = null;
  }

  function setMotionMode(mode) {
    imageState.motionPreviewMode = mode;
    const motion = mode === "motion";
    document.querySelector("#still-preview-mode").setAttribute("aria-selected", String(!motion));
    document.querySelector("#motion-preview-mode").setAttribute("aria-selected", String(motion));
    document.querySelector("#motion-preview-controls").hidden = !motion;
    const video = document.querySelector("#motion-preview-video");
    const still = document.querySelector("#preview-image");
    const ready = Boolean(imageState.motionReadyClipId && video.src);
    video.hidden = !motion || !ready;
    still.hidden = motion && ready;
    document.querySelector("#video-preview-heading").textContent = motion
      ? "Motion review"
      : "Processed frame";
    if (motion) {
      updateMotionWindowSummary();
    } else {
      video.pause();
    }
  }

  function announceMotion(phase, message) {
    if (phase !== imageState.motionLastAnnouncedPhase) {
      document.querySelector("#motion-preview-announcement").textContent = message;
      imageState.motionLastAnnouncedPhase = phase;
    }
  }

  function motionStatusText(status) {
    if (status.state === "queued") {
      return "Queued for motion preview";
    }
    if (status.state === "preparing") {
      return `Preparing frames ${status.sourceStartFrame}–${status.sourceEndFrame}`;
    }
    if (status.state === "processing") {
      const speed = Number.isFinite(status.currentFramesPerSecond)
        ? ` · ${status.currentFramesPerSecond.toFixed(1)} fps`
        : "";
      const eta = Number.isFinite(status.estimatedRemainingSeconds)
        ? ` · about ${Math.max(1, Math.round(status.estimatedRemainingSeconds))}s remaining`
        : "";
      return (
        `Rendering motion preview — frame ${status.framesProcessed} of ${status.totalFrames}` +
        ` · ${status.progress}%${speed}${eta}`
      );
    }
    if (status.state === "finalizing") {
      return "Finalizing preview MP4";
    }
    if (status.state === "verifying") {
      return "Verifying preview";
    }
    if (status.state === "ready") {
      return (
        `Motion preview ready — ${Number(status.durationSeconds).toFixed(1)} seconds · ` +
        `${status.width}×${status.height} · ${status.frameRate} fps`
      );
    }
    if (status.state === "canceled") {
      return "Motion preview canceled";
    }
    if (status.state === "expired") {
      return "Motion preview expired";
    }
    return status.error?.message || "Motion preview failed";
  }

  function renderMotionDetails(status) {
    const details = document.querySelector("#motion-preview-details");
    if (!status) {
      details.hidden = true;
      return;
    }
    details.hidden = false;
    setDefinitionList(document.querySelector("#motion-preview-metadata"), [
      ["Source frames", `${status.sourceStartFrame}–${status.sourceEndFrame} (end exclusive)`],
      [
        "Source window",
        `${Number(status.actualStartSeconds).toFixed(3)}–${Number(
          status.actualEndSeconds,
        ).toFixed(3)} seconds`,
      ],
      ["Output", status.width ? `${status.width} × ${status.height}` : "Pending"],
      ["Frame rate", status.frameRate || "Pending"],
      ["Output frames", status.frameCount ?? "Pending"],
      ["File size", status.fileSize ? formatBytes(status.fileSize) : "Pending"],
      ["Audio", status.hasAudio === false ? "Intentionally omitted" : "Pending"],
      ["Cache", status.cacheHit ? "Ready cache hit" : "Rendered for this request"],
      ["Preview ID", status.previewClipId],
      ["Expires", status.expiresAt || "Pending"],
      ["Recipe", `v${status.recipeVersion} · seed ${status.seed}`],
    ]);
  }

  function renderMotionStatus(status, revision) {
    if (
      revision !== imageState.motionPreviewRevision ||
      status.previewClipId !== imageState.motionActiveClipId
    ) {
      return;
    }
    imageState.motionLastStatus = status;
    const controls = document.querySelector("#motion-preview-controls");
    const badge = document.querySelector("#motion-preview-badge");
    const progress = document.querySelector("#motion-preview-progress");
    const progressBar = document.querySelector("#motion-preview-progress-bar");
    const statusText = motionStatusText(status);
    const action = document.querySelector("#create-motion-preview");
    const cancel = document.querySelector("#cancel-motion-preview");
    const active = ["queued", "preparing", "processing", "finalizing", "verifying"].includes(
      status.state,
    );
    controls.dataset.state = status.state;
    badge.textContent =
      {
        queued: "Queued",
        preparing: "Preparing",
        processing: "Rendering",
        finalizing: "Finalizing",
        verifying: "Verifying",
        ready: "Ready",
        failed: "Failed",
        canceled: "Canceled",
        expired: "Expired",
      }[status.state] || status.state;
  progress.hidden = false;
  progressBar.hidden = !active;
    progressBar.value = status.progress || 0;
    progressBar.setAttribute("aria-valuenow", String(status.progress || 0));
    document.querySelector("#motion-preview-status").textContent = statusText;
    cancel.hidden = !active;
    action.disabled = active;
    announceMotion(status.phase || status.state, statusText);
    renderMotionDetails(status);

    if (status.state === "ready") {
      stopMotionPolling();
      imageState.motionActiveClipId = null;
      imageState.motionReadyClipId = status.previewClipId;
      imageState.motionReadySignature = imageState.motionActiveSignature;
      const video = document.querySelector("#motion-preview-video");
      video.src = status.mediaUrl;
      video.muted = true;
      video.loop = true;
      video.controls = true;
      action.textContent = "Update motion preview";
      const currentSignature = motionPreviewSignature();
      if (currentSignature !== imageState.motionReadySignature) {
        markMotionPreviewStale(false);
      } else {
        action.disabled = false;
        if (imageState.motionPreviewMode === "motion") {
          video.hidden = false;
          document.querySelector("#preview-image").hidden = true;
          video.play().catch(() => {});
        }
      }
      return;
    }
    if (["failed", "canceled", "expired"].includes(status.state)) {
      stopMotionPolling();
      imageState.motionActiveClipId = null;
      action.disabled = !imageState.videoSource;
      action.textContent = imageState.motionReadyClipId
        ? "Update motion preview"
        : "Preview motion";
      if (status.state === "expired" && imageState.motionReadyClipId === status.previewClipId) {
        imageState.motionReadyClipId = null;
        imageState.motionReadySignature = null;
        document.querySelector("#motion-preview-video").removeAttribute("src");
        setMotionMode(imageState.motionPreviewMode);
      }
    }
  }

  async function pollMotionPreview(revision, clipId) {
    if (
      revision !== imageState.motionPreviewRevision ||
      clipId !== imageState.motionActiveClipId
    ) {
      return;
    }
    imageState.motionStatusController?.abort();
    const controller = new AbortController();
    imageState.motionStatusController = controller;
    imageState.motionStatusRequestCount += 1;
    try {
      const response = await fetch(
        `/api/motion-preview-clips/${encodeURIComponent(clipId)}`,
        {signal: controller.signal},
      );
      if (response.status === 404) {
        renderMotionStatus(
          {
            ...imageState.motionLastStatus,
            previewClipId: clipId,
            state: "expired",
            phase: "expired",
            progress: 100,
          },
          revision,
        );
        return;
      }
      if (!response.ok) {
        throw new Error(await errorMessage(response, "Motion preview status is unavailable."));
      }
      imageState.motionPollFailures = 0;
      const status = await response.json();
      renderMotionStatus(status, revision);
      if (
        revision === imageState.motionPreviewRevision &&
        clipId === imageState.motionActiveClipId
      ) {
        imageState.motionPollTimer = window.setTimeout(
          () => pollMotionPreview(revision, clipId),
          status.state === "queued" ? 1000 : 650,
        );
      }
    } catch (error) {
      if (error.name !== "AbortError" && revision === imageState.motionPreviewRevision) {
        imageState.motionPollFailures += 1;
        const delay = Math.min(5000, 900 * 2 ** Math.min(3, imageState.motionPollFailures));
        document.querySelector("#motion-preview-status").textContent =
          "Waiting for a motion preview update. The last ready clip remains available.";
        imageState.motionPollTimer = window.setTimeout(
          () => pollMotionPreview(revision, clipId),
          delay,
        );
      }
    } finally {
      if (imageState.motionStatusController === controller) {
        imageState.motionStatusController = null;
      }
    }
  }

  function markMotionPreviewStale(announce = true) {
    updateMotionWindowSummary();
    const currentSignature = motionPreviewSignature();
    const readyStale =
      imageState.motionReadyClipId &&
      currentSignature &&
      currentSignature !== imageState.motionReadySignature;
    const activeStale =
      imageState.motionActiveClipId &&
      currentSignature &&
      currentSignature !== imageState.motionActiveSignature;
    if (!readyStale && !activeStale) {
      return;
    }
    const controls = document.querySelector("#motion-preview-controls");
    controls.dataset.state = "stale";
    document.querySelector("#motion-preview-badge").textContent = "Out of date";
    const action = document.querySelector("#create-motion-preview");
    action.textContent = "Update motion preview";
    action.disabled = !imageState.videoSource || !videoRecipeReady();
    if (announce && imageState.motionPreviewMode === "motion") {
      announceMotion(`stale-${Date.now()}`, "Motion preview is out of date.");
    }
  }

  async function createMotionPreview() {
    const source = imageState.videoSource;
    if (!source || !videoRecipeReady()) {
      return;
    }
    const signature = motionPreviewSignature();
    if (!signature) {
      return;
    }
    const previousActive = imageState.motionActiveClipId;
    stopMotionPolling();
    imageState.motionPreviewController?.abort();
    if (previousActive) {
      fetch(`/api/motion-preview-clips/${encodeURIComponent(previousActive)}/cancel`, {
        method: "POST",
      }).catch(() => {});
    }
    const controller = new AbortController();
    imageState.motionPreviewController = controller;
    const revision = ++imageState.motionPreviewRevision;
    imageState.motionActiveSignature = signature;
    imageState.motionCreateRequestCount += 1;
    const action = document.querySelector("#create-motion-preview");
    action.disabled = true;
    document.querySelector("#cancel-motion-preview").hidden = false;
    document.querySelector("#motion-preview-progress").hidden = false;
    document.querySelector("#motion-preview-status").textContent =
      "Submitting bounded motion preview…";
    try {
      const {beforeSeconds, afterSeconds} = motionWindowValues();
      const response = await fetch(
        `/api/video-sources/${encodeURIComponent(source.sourceId)}/preview-clips`,
        {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            contractVersion: 1,
            recipe: buildRecipe(),
            timestampSeconds: Number(document.querySelector("#video-preview-time").value),
            beforeSeconds,
            afterSeconds,
          }),
          signal: controller.signal,
        },
      );
      if (!response.ok) {
        throw new Error(await errorMessage(response, "Motion preview could not be created."));
      }
      const status = await response.json();
      if (revision !== imageState.motionPreviewRevision) {
        return;
      }
      imageState.motionActiveClipId = status.previewClipId;
      renderMotionStatus(status, revision);
      if (!["ready", "failed", "canceled", "expired"].includes(status.state)) {
        imageState.motionPollTimer = window.setTimeout(
          () => pollMotionPreview(revision, status.previewClipId),
          650,
        );
      }
    } catch (error) {
      if (error.name !== "AbortError" && revision === imageState.motionPreviewRevision) {
        const fallback = {
          previewClipId: imageState.motionActiveClipId || "unavailable",
          state: "failed",
          phase: "failed",
          progress: 0,
          error: {message: error.message},
        };
        imageState.motionActiveClipId = fallback.previewClipId;
        renderMotionStatus(fallback, revision);
      }
    } finally {
      if (imageState.motionPreviewController === controller) {
        imageState.motionPreviewController = null;
      }
    }
  }

  async function cancelMotionPreview() {
    const clipId = imageState.motionActiveClipId;
    if (!clipId) {
      return;
    }
    document.querySelector("#cancel-motion-preview").disabled = true;
    try {
      const response = await fetch(
        `/api/motion-preview-clips/${encodeURIComponent(clipId)}/cancel`,
        {method: "POST"},
      );
      if (!response.ok && response.status !== 409) {
        throw new Error(await errorMessage(response, "Motion preview could not be canceled."));
      }
      const status = response.status === 409 ? null : await response.json();
      if (status) {
        renderMotionStatus(status, imageState.motionPreviewRevision);
      }
    } finally {
      document.querySelector("#cancel-motion-preview").disabled = false;
    }
  }

  function clearMotionPreview({deleteRemote = false} = {}) {
    const clipIds = new Set(
      [imageState.motionActiveClipId, imageState.motionReadyClipId].filter(Boolean),
    );
    stopMotionPolling();
    imageState.motionPreviewController?.abort();
    imageState.motionPreviewController = null;
    imageState.motionPreviewRevision += 1;
    if (deleteRemote) {
      for (const clipId of clipIds) {
        fetch(`/api/motion-preview-clips/${encodeURIComponent(clipId)}`, {
          method: "DELETE",
        }).catch(() => {});
      }
    }
    Object.assign(imageState, {
      motionActiveClipId: null,
      motionActiveSignature: null,
      motionReadyClipId: null,
      motionReadySignature: null,
      motionLastStatus: null,
      motionLastAnnouncedPhase: null,
    });
    const video = document.querySelector("#motion-preview-video");
    video.pause();
    video.removeAttribute("src");
    video.load();
    document.querySelector("#motion-preview-controls").dataset.state = "empty";
    document.querySelector("#motion-preview-badge").textContent = "Not generated";
    document.querySelector("#motion-preview-progress").hidden = true;
    document.querySelector("#motion-preview-details").hidden = true;
    document.querySelector("#create-motion-preview").textContent = "Preview motion";
    document.querySelector("#cancel-motion-preview").hidden = true;
    setMotionMode(imageState.motionPreviewMode);
    updateMotionWindowSummary();
  }

  function formatScheduleTime(seconds) {
    const whole = Math.max(0, Math.floor(seconds));
    const minutes = Math.floor(whole / 60);
    return `${String(minutes).padStart(2, "0")}:${String(whole % 60).padStart(2, "0")}`;
  }

  function renderEffectSchedule(schedule) {
    imageState.lastSchedule = schedule;
    const enabledIds = new Set(
      buildRecipeV1()
        .effects.filter((effect) => effect.enabled)
        .map((effect) => effect.id),
    );
    const effects = schedule.effects.filter((effect) => enabledIds.has(effect.effectId));
    const [rateNumerator, rateDenominator = 1] = String(schedule.frameRate)
      .split("/")
      .map(Number);
    const frameRate = rateNumerator / rateDenominator;
    const summaries = effects.map((effect) => {
      const name = effectNames[effect.type] || effect.type;
      if (effect.mode === "continuous" || effect.mode === "range") {
        const first = effect.events[0];
        return first
          ? `${name}: continuous ${formatScheduleTime(first.startSeconds)}–${formatScheduleTime(
              first.endSeconds,
            )}`
          : `${name}: inactive in the selected range`;
      }
      const first = effect.events[0];
      const affectedSeconds =
        effect.events.reduce((total, event) => total + event.durationFrames, 0) / frameRate;
      return `${name}: ${effect.eventCount} ${effect.eventCount === 1 ? "burst" : "bursts"}${
        first ? `, first at ${formatScheduleTime(first.startSeconds)}` : ""
      }, about ${affectedSeconds.toFixed(2)}s affected`;
    });
    document.querySelector("#schedule-status").textContent =
      summaries.join(" · ") || "No enabled effects are scheduled.";
    const eventList = document.querySelector("#schedule-events");
    eventList.replaceChildren();
    for (const effect of effects) {
      const item = document.createElement("li");
      const name = effectNames[effect.type] || effect.type;
      const times = effect.events
        .slice(0, 12)
        .map(
          (event) =>
            `${formatScheduleTime(event.startSeconds)} (${event.durationFrames} frames)`,
        );
      item.textContent = `${name}: ${times.join(", ") || "no events"}`;
      if (effect.truncated) {
        item.textContent += " (additional events omitted)";
      }
      eventList.append(item);
    }
    document.querySelector("#jump-next-glitch").disabled = !effects.some(
      (effect) => effect.events.length,
    );
  }

  async function requestEffectSchedule() {
    const source = imageState.videoSource;
    if (!source || currentMode() !== "video") {
      return;
    }
    imageState.scheduleController?.abort();
    const controller = new AbortController();
    const revision = ++imageState.scheduleRevision;
    imageState.scheduleController = controller;
    document.querySelector("#schedule-summary").setAttribute("aria-busy", "true");
    if (!imageState.lastSchedule) {
      document.querySelector("#schedule-status").textContent =
        "Compiling deterministic schedule…";
    }
    try {
      const response = await fetch(
        `/api/video-sources/${encodeURIComponent(source.sourceId)}/effect-schedule`,
        {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({recipe: buildRecipeV2()}),
          signal: controller.signal,
        },
      );
      if (!response.ok) {
        throw new Error(await errorMessage(response, "The effect schedule is invalid."));
      }
      const schedule = await response.json();
      if (revision === imageState.scheduleRevision) {
        renderEffectSchedule(schedule);
      }
    } catch (error) {
      if (error.name !== "AbortError" && revision === imageState.scheduleRevision) {
        document.querySelector("#schedule-status").textContent = error.message;
      }
    } finally {
      if (revision === imageState.scheduleRevision) {
        document.querySelector("#schedule-summary").setAttribute("aria-busy", "false");
      }
      if (imageState.scheduleController === controller) {
        imageState.scheduleController = null;
      }
    }
  }

  function scheduleTemporalRefresh() {
    markMotionPreviewStale();
    updateTemporalVisibility();
    updateBasicDurationContexts();
    schedulePreview();
    window.clearTimeout(imageState.scheduleTimer);
    if (imageState.videoSource && currentMode() === "video") {
      imageState.scheduleTimer = window.setTimeout(requestEffectSchedule, 225);
    }
  }

  function nextScheduledEvent() {
    const events = (imageState.lastSchedule?.effects || [])
      .filter((effect) => effect.mode === "sporadic")
      .flatMap((effect) => effect.events || [])
      .sort((left, right) => left.startSeconds - right.startSeconds);
    if (!events.length) {
      return;
    }
    const time = Number(document.querySelector("#video-preview-time").value);
    const next = events.find((event) => event.startSeconds > time + 0.000001);
    const selected = next || events[0];
    document.querySelector("#video-preview-time").value = String(selected.startSeconds);
    document.querySelector("#preview-active-state").textContent = next
      ? `Jumped to the next scheduled glitch at ${selected.startSeconds.toFixed(2)} seconds.`
      : `Wrapped to the first scheduled glitch at ${selected.startSeconds.toFixed(2)} seconds.`;
    requestVideoPreview();
    markMotionPreviewStale();
  }

  function regeneratePatterns() {
    const values = new Uint32Array(2);
    crypto.getRandomValues(values);
    const generated =
      (values[0] * 0x200000 + (values[1] >>> 11)) % Number.MAX_SAFE_INTEGER;
    imageState.seed =
      generated === imageState.seed ? (generated + 1) % Number.MAX_SAFE_INTEGER : generated;
    for (const output of document.querySelectorAll("[data-recipe-seed]")) {
      output.textContent = String(imageState.seed);
    }
    document.querySelector("#pattern-status").textContent =
      `All stochastic effect patterns regenerated with seed ${imageState.seed}.`;
    markMotionPreviewStale();
    requestEffectSchedule();
    requestVideoPreview();
  }

  const effectNames = {
    noise: "Noise",
    pixelation: "Pixelation",
    horizontal_glitch: "Horizontal glitch",
    frame_shift: "Frame shift",
    color_bleed: "Color bleed",
    scan_lines: "Scan lines",
    static: "Static",
    flicker: "Flicker",
  };

  const formatInteger = (value) =>
    Number.isFinite(value) ? Math.round(value).toLocaleString("en-US") : "Unknown";

  const formatFps = (value) =>
    Number.isFinite(value) && value >= 0 ? `${value.toFixed(1)} fps` : null;

  function formatDuration(value) {
    if (!Number.isFinite(value) || value < 0) {
      return "Unknown";
    }
    const seconds = Math.round(value);
    if (seconds < 60) {
      return `${seconds}s`;
    }
    const minutes = Math.floor(seconds / 60);
    return `${minutes}m ${seconds % 60}s`;
  }

  function formatClock(value) {
    if (!Number.isFinite(value) || value < 0) {
      return null;
    }
    const seconds = Math.round(value);
    return `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
  }

  const formatEta = (value) =>
    Number.isFinite(value) && value >= 0
      ? `about ${formatDuration(Math.round(value / 5) * 5)} remaining`
      : "estimating time remaining";

  function formatBytes(value) {
    if (!Number.isFinite(value) || value < 0) {
      return "Unknown";
    }
    const units = ["B", "KB", "MB", "GB"];
    let size = value;
    let unit = 0;
    while (size >= 1024 && unit < units.length - 1) {
      size /= 1024;
      unit += 1;
    }
    return `${unit === 0 ? Math.round(size) : size.toFixed(1)} ${units[unit]}`;
  }

  const effectPhrase = (count) => `Applying ${count} ${count === 1 ? "effect" : "effects"}`;

  function queuePhrase(telemetry) {
    if (telemetry.recoveredAfterRestart) {
      return "Restarted job — waiting to resume";
    }
    if (telemetry.jobsAhead === 0) {
      return "Waiting — next in queue";
    }
    if (Number.isFinite(telemetry.jobsAhead)) {
      return `Waiting — ${telemetry.jobsAhead} jobs ahead`;
    }
    return "Waiting";
  }

  function normalizedTelemetry(job) {
    if (job.telemetry) {
      return job.telemetry;
    }
    const phaseByState = {
      queued: "waiting",
      preparing: "preparing_source",
      processing: "applying_effects",
      muxing: "finalizing_output",
      completed: "completed",
      failed: "failed",
      canceled: "canceled",
    };
    const activeEffects = buildRecipe().effects.filter((effect) => effect.enabled);
    return {
      phase: job.phase || phaseByState[job.state] || "waiting",
      phaseLabel: job.stage || job.state || "Waiting",
      progress: job.progress || 0,
      enabledEffectCount: activeEffects.length,
      enabledEffectTypes: activeEffects.map((effect) => effect.type),
      audioMode: document.querySelector("#audio-mode").value,
      attempt: job.attempt || 0,
      recoveredAfterRestart: Boolean(job.recoveredAfterRestart),
      stale: false,
      totalElapsedSeconds: null,
      stageElapsedSeconds: null,
    };
  }

  function setDefinitionList(element, entries) {
    element.replaceChildren();
    entries.forEach(([term, value]) => {
      const dt = document.createElement("dt");
      const dd = document.createElement("dd");
      dt.textContent = term;
      dd.textContent = value ?? "Unknown";
      element.append(dt, dd);
    });
  }

  function renderTelemetryDetails(job, telemetry) {
    const source = imageState.videoSource || {};
    setDefinitionList(document.querySelector("#telemetry-source"), [
      ["Filename", source.originalName],
      ["Resolution", source.width && source.height ? `${source.width} × ${source.height}` : null],
      ["Duration", formatDuration(source.durationSeconds)],
      ["Frame rate", telemetry.sourceFrameRate],
      ["Expected frames", formatInteger(telemetry.totalFrames)],
    ]);
    setDefinitionList(document.querySelector("#telemetry-recipe"), [
      ["Seed", formatInteger(job.seed ?? imageState.seed)],
      ["Effects", `${telemetry.enabledEffectCount} enabled`],
      ["Audio", telemetry.audioMode === "remove" ? "Remove audio" : "Preserve source audio"],
    ]);
    const effects = document.querySelector("#telemetry-effects");
    effects.replaceChildren();
    telemetry.enabledEffectTypes.forEach((type) => {
      const item = document.createElement("li");
      item.textContent = effectNames[type] || type;
      effects.append(item);
    });
    setDefinitionList(document.querySelector("#telemetry-work"), [
      ["Phase", telemetry.phaseLabel],
      ["Current frame", formatInteger(telemetry.framesProcessed)],
      ["Current speed", formatFps(telemetry.currentFramesPerSecond)],
      ["Average speed", formatFps(telemetry.averageFramesPerSecond)],
      ["Source time", formatDuration(telemetry.processedDurationSeconds)],
      ["Stage elapsed", formatDuration(telemetry.stageElapsedSeconds)],
      ["Total elapsed", formatDuration(telemetry.totalElapsedSeconds)],
      ["ETA", formatEta(telemetry.estimatedRemainingSeconds)],
      ["Queue position", telemetry.queuePosition ? String(telemetry.queuePosition) : null],
    ]);
    setDefinitionList(document.querySelector("#telemetry-job"), [
      ["Attempt", String(telemetry.attempt)],
      ["Restart recovery", telemetry.recoveredAfterRestart ? "Yes" : "No"],
      ["Output", "MP4 · H.264 · yuv420p"],
      ["Audio output", telemetry.audioMode === "remove" ? "No audio" : "AAC, first stream"],
      ["Updated", telemetry.updatedAt || job.updatedAt],
    ]);
  }

  function announceVideoStatus(job, telemetry, primary) {
    const now = Date.now();
    const bucket = Math.floor((telemetry.progress || 0) / 10);
    const phaseChanged = telemetry.phase !== imageState.lastAnnouncedPhase;
    const thresholdChanged = bucket > imageState.lastAnnouncedBucket;
    const timedUpdate = now - imageState.lastAnnouncementAt >= 30000;
    if (
      phaseChanged ||
      thresholdChanged ||
      timedUpdate ||
      ["completed", "failed", "canceled"].includes(job.state)
    ) {
      document.querySelector("#video-progress-announcement").textContent = primary;
      imageState.lastAnnouncedPhase = telemetry.phase;
      imageState.lastAnnouncedBucket = bucket;
      imageState.lastAnnouncementAt = now;
    }
  }

  function renderVideoStatus(job) {
    const telemetry = normalizedTelemetry(job);
    const primary = document.querySelector("#video-progress-heading");
    const metrics = document.querySelector("#video-progress-metrics");
    const context = document.querySelector("#video-progress-stage");
    const effectCount = telemetry.enabledEffectCount || 0;
    let primaryText = telemetry.phaseLabel;
    let metricParts = [];
    let contextText = "";
    if (telemetry.phase === "waiting") {
      primaryText = queuePhrase(telemetry);
      contextText = `${telemetry.activeWorkers || 0} active of ${telemetry.workerConcurrency || 1} worker`;
    } else if (telemetry.phase === "preparing_source") {
      primaryText = telemetry.recoveredAfterRestart
        ? "Resumed after restart — preparing source"
        : "Preparing source";
    } else if (telemetry.phase === "applying_effects") {
      primaryText = `${effectPhrase(effectCount)} — frame ${formatInteger(telemetry.framesProcessed)}`;
      if (Number.isFinite(telemetry.totalFrames)) {
        primaryText += ` of ${formatInteger(telemetry.totalFrames)}`;
      }
      metricParts = [
        `${Math.round(telemetry.progress)}%`,
        formatFps(telemetry.currentFramesPerSecond),
        Number.isFinite(telemetry.totalElapsedSeconds)
          ? `${formatDuration(telemetry.totalElapsedSeconds)} elapsed`
          : null,
        formatEta(telemetry.estimatedRemainingSeconds),
      ];
    } else if (telemetry.phase === "finalizing_output") {
      primaryText = "Finalizing MP4";
      const encoded = formatClock(telemetry.encodedDurationSeconds);
      const duration = formatClock(telemetry.sourceDurationSeconds);
      if (encoded) {
        primaryText += ` — ${encoded}${duration ? ` of ${duration}` : ""}`;
      }
      metricParts = [
        Number.isFinite(telemetry.encodeSpeed) ? `${telemetry.encodeSpeed.toFixed(1)}x` : null,
        Number.isFinite(telemetry.stageElapsedSeconds)
          ? `${formatDuration(telemetry.stageElapsedSeconds)} elapsed`
          : null,
        formatEta(telemetry.estimatedRemainingSeconds),
      ];
    } else if (telemetry.phase === "verifying_output") {
      primaryText = "Verifying output";
      contextText = "Checking codec, pixel format, audio, duration, and playback compatibility";
    } else if (telemetry.phase === "saving_output") {
      primaryText = "Saving output";
      contextText = "Committing the processed video and completed job together";
    } else if (telemetry.phase === "completed") {
      const summary = telemetry.timingSummary || job.timingSummary || {};
      primaryText = `Complete — ${formatInteger(summary.framesProcessed ?? telemetry.framesProcessed)} frames`;
      if (Number.isFinite(summary.totalDurationSeconds)) {
        primaryText += ` in ${formatDuration(summary.totalDurationSeconds)}`;
      }
      metricParts = [
        "H.264 MP4",
        telemetry.audioMode === "remove" ? "audio removed" : "AAC audio preserved",
        Number.isFinite(summary.outputBytes) ? formatBytes(summary.outputBytes) : null,
      ];
    } else if (telemetry.phase === "canceled") {
      primaryText = "Canceled — partial files removed";
    } else if (telemetry.phase === "failed") {
      primaryText = "Video processing failed";
      contextText = job.error?.message || "The job could not be completed.";
    }
    if (
      imageState.videoCancelPending &&
      !["completed", "failed", "canceled"].includes(job.state)
    ) {
      contextText =
        telemetry.phase === "finalizing_output"
          ? "Stopping finalization…"
          : "Canceling after the current frame…";
    } else if (telemetry.stale) {
      contextText = "Waiting for a processing update…";
    } else if (telemetry.recoveredAfterRestart && telemetry.phase === "applying_effects") {
      contextText = "Resumed after restart — runtime speed and ETA are being recalculated";
    }
    primary.textContent = primaryText;
    metrics.textContent = metricParts.filter(Boolean).join(" · ");
    context.textContent = contextText;
    progressBar.value = telemetry.progress;
    progressBar.setAttribute("aria-valuenow", String(Math.round(telemetry.progress)));
    progressBar.setAttribute("aria-valuetext", `${primaryText}. ${metrics.textContent}`);
    renderTelemetryDetails(job, telemetry);
    announceVideoStatus(job, telemetry, primaryText);
  }

  function stopVideoPolling() {
    window.clearTimeout(imageState.videoPollTimer);
    imageState.videoPollTimer = null;
    imageState.videoPollController?.abort();
    imageState.videoPollController = null;
  }

  async function processFullVideo() {
    if (!imageState.videoSource) {
      return;
    }
    if (!videoRecipeReady()) {
      setNotice("Resolve every enabled effect before processing the full video.", "error");
      return;
    }
    const processButton = document.querySelector("#process-full");
    const cancelButton = document.querySelector("#cancel-processing");
    stopVideoPolling();
    imageState.videoPollRevision += 1;
    imageState.videoCancelPending = false;
    imageState.lastAnnouncedPhase = null;
    imageState.lastAnnouncedBucket = -1;
    processButton.disabled = true;
    cancelButton.disabled = false;
    try {
      const response = await fetch(
        `/api/video-sources/${encodeURIComponent(imageState.videoSource.sourceId)}/jobs`,
        {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            recipe: buildRecipe(),
            audioMode: document.querySelector("#audio-mode").value,
          }),
        },
      );
      if (!response.ok) {
        throw new Error(await errorMessage(response, "Video processing could not start."));
      }
      const job = await response.json();
      imageState.videoJobId = job.jobId;
      progressPanel.hidden = false;
      const renderStatus = document.querySelector("#render-status-badge");
      renderStatus.dataset.state = "running";
      renderStatus.textContent = "Rendering";
      progressBar.value = 0;
      if (!document.querySelector("#video-result").hidden) {
        document.querySelector("#video-result-heading").textContent = "Previous processed video";
      }
      pollVideoProgress(imageState.videoPollRevision, job.jobId);
    } catch (error) {
      processButton.disabled = false;
      cancelButton.disabled = true;
      setNotice(error.message, "error");
      const renderStatus = document.querySelector("#render-status-badge");
      renderStatus.dataset.state = "error";
      renderStatus.textContent = "Render failed";
    }
  }

  async function pollVideoProgress(revision, jobId) {
    if (
      imageState.videoPollController ||
      revision !== imageState.videoPollRevision ||
      jobId !== imageState.videoJobId
    ) {
      return;
    }
    const controller = new AbortController();
    imageState.videoPollController = controller;
    try {
      const response = await fetch(
        `/api/video-jobs/${encodeURIComponent(jobId)}`,
        {signal: controller.signal},
      );
      if (!response.ok) {
        throw new Error(await errorMessage(response, "Job status is unavailable."));
      }
      const job = await response.json();
      if (revision !== imageState.videoPollRevision || jobId !== imageState.videoJobId) {
        return;
      }
      renderVideoStatus(job);
      if (job.state === "completed") {
        stopVideoPolling();
        document.querySelector("#process-full").disabled = false;
        document.querySelector("#cancel-processing").disabled = true;
        document.querySelector("#processed-video").src = job.outputUrl;
        document.querySelector("#download-link").href = `${job.outputUrl}/download`;
        document.querySelector("#video-result-heading").textContent = "Processed video";
        document.querySelector("#video-result").hidden = false;
        const renderStatus = document.querySelector("#render-status-badge");
        renderStatus.dataset.state = "complete";
        renderStatus.textContent = "Completed";
        return;
      }
      if (job.state === "failed" || job.state === "canceled") {
        stopVideoPolling();
        document.querySelector("#process-full").disabled = false;
        document.querySelector("#cancel-processing").disabled = true;
        imageState.videoCancelPending = false;
        const renderStatus = document.querySelector("#render-status-badge");
        renderStatus.dataset.state = job.state === "failed" ? "error" : "ready";
        renderStatus.textContent = job.state === "failed" ? "Render failed" : "Canceled";
        if (job.state === "failed") {
          setNotice(job.error?.message || "Video processing failed.", "error");
        }
        return;
      }
      imageState.videoPollController = null;
      imageState.videoPollTimer = window.setTimeout(
        () => pollVideoProgress(revision, jobId),
        job.state === "queued" ? 1200 : 750,
      );
    } catch (error) {
      if (error.name !== "AbortError" && revision === imageState.videoPollRevision) {
        document.querySelector("#video-progress-stage").textContent =
          "Waiting for a processing update…";
        imageState.videoPollController = null;
        imageState.videoPollTimer = window.setTimeout(
          () => pollVideoProgress(revision, jobId),
          1200,
        );
      }
    } finally {
      if (imageState.videoPollController === controller) {
        imageState.videoPollController = null;
      }
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (currentMode() === "image") {
      uploadImageSource();
    } else {
      submitVideoPreview();
    }
  });

  form.addEventListener("input", (event) => {
    if (event.target.matches('input[type="range"]')) {
      updateRangeOutputs();
    }
    const basicRole = event.target.dataset.basicRole;
    if (basicRole) {
      const panel = event.target.closest(".temporal-control");
      if (basicRole === "intensity") {
        updateIntensityPresentation(event.target);
        panel.querySelector('[data-basic-role="intensity-number"]').value = event.target.value;
      } else if (basicRole === "intensity-number") {
        const range = panel.querySelector('[data-basic-role="intensity"]');
        const clamped = Math.min(
          Number(range.max),
          Math.max(Number(range.min), Number(event.target.value || range.min)),
        );
        event.target.value = String(clamped);
        range.value = String(clamped);
        updateIntensityPresentation(range);
      }
      scheduleBasicResolution(panel.dataset.effectId);
    } else if (
      event.target.matches("[data-temporal-role]") &&
      !imageState.applyingBasicResolution
    ) {
      const panel = event.target.closest(".temporal-control");
      markAdvancedCustom(panel);
      scheduleTemporalRefresh();
    } else if (event.target.closest(".control-card")) {
      scheduleTemporalRefresh();
    }
  });
  form.addEventListener("change", (event) => {
    if (event.target.name === "mode") {
      updateMode();
    } else if (event.target.dataset.basicRole) {
      scheduleBasicResolution(event.target.closest(".temporal-control").dataset.effectId);
    } else if (
      event.target.matches("[data-temporal-role]") &&
      !imageState.applyingBasicResolution
    ) {
      const panel = event.target.closest(".temporal-control");
      markAdvancedCustom(panel);
      scheduleTemporalRefresh();
    } else if (event.target.closest(".control-card")) {
      const card = event.target.closest(".control-card");
      if (
        currentMode() === "video" &&
        event.target.matches('.appearance-effect-controls input[type="checkbox"]')
      ) {
        imageState.videoEnabledEffects.set(card.dataset.effectId, event.target.checked);
        updateRailItem(card.dataset.effectId);
      }
      scheduleTemporalRefresh();
    }
  });

  toggleSubControls("glitch", "#glitch-params");
  toggleSubControls("distortion", "#distortion-params");
  toggleSubControls("color_bleed", "#color_bleed-params");
  toggleSubControls("scan_lines", "#scan_lines-params");
  toggleSubControls("static", "#static-params");
  toggleSubControls("flicker", "#flicker-params");
  imageState.effectMetadataPromise = loadEffectMetadata().catch((error) => {
    setNotice(error.message, "error");
    return [];
  });
  updateRangeOutputs();
  updateMode();

  exportButton.addEventListener("click", exportImage);
  newImageButton.addEventListener("click", resetImageWorkspace);
  document.querySelector("#process-full").addEventListener("click", processFullVideo);
  document.querySelector("#video-preview-time").addEventListener("input", () => {
    schedulePreview();
    markMotionPreviewStale();
  });
  document.querySelector("#still-preview-mode").addEventListener("click", () => {
    setMotionMode("still");
  });
  document.querySelector("#motion-preview-mode").addEventListener("click", () => {
    setMotionMode("motion");
  });
  document.querySelector("#create-motion-preview").addEventListener("click", createMotionPreview);
  document.querySelector("#cancel-motion-preview").addEventListener("click", cancelMotionPreview);
  for (const control of document.querySelectorAll("#motion-before, #motion-after")) {
    control.addEventListener("change", () => {
      updateMotionWindowSummary();
      markMotionPreviewStale();
    });
  }
  document.querySelector("#motion-preview-video").addEventListener("error", () => {
    if (imageState.motionReadyClipId) {
      document.querySelector("#motion-preview-status").textContent =
        "The motion preview could not be played. Generate it again or use the still preview.";
    }
  });
  document.querySelector("#jump-next-glitch").addEventListener("click", nextScheduledEvent);
  document.querySelector("#regenerate-patterns").addEventListener("click", regeneratePatterns);
  document.querySelector("#retry-effect-metadata").addEventListener("click", () => {
    imageState.effectMetadataPromise = loadEffectMetadata().catch((error) => {
      setNotice(error.message, "error");
      return [];
    });
  });
  document.querySelector("#retry-video-preview").addEventListener("click", requestVideoPreview);
  for (const button of document.querySelectorAll("[data-editor-view]")) {
    button.addEventListener("click", () => {
      const view = button.dataset.editorView;
      document.querySelector("#preview-section").dataset.mobileView = view;
      for (const peer of document.querySelectorAll("[data-editor-view]")) {
        peer.setAttribute("aria-pressed", String(peer === button));
      }
    });
  }
  document.querySelector("#cancel-processing").addEventListener("click", async () => {
    if (imageState.videoJobId && !imageState.videoCancelPending) {
      imageState.videoCancelPending = true;
      const cancelButton = document.querySelector("#cancel-processing");
      cancelButton.disabled = true;
      document.querySelector("#video-progress-stage").textContent =
        "Canceling after the current frame…";
      try {
        const response = await fetch(
          `/api/video-jobs/${encodeURIComponent(imageState.videoJobId)}/cancel`,
          {
            method: "POST",
          },
        );
        if (!response.ok) {
          throw new Error(await errorMessage(response, "Cancellation could not be requested."));
        }
      } catch {
        imageState.videoCancelPending = false;
        cancelButton.disabled = false;
      }
    }
  });
  document.querySelector("#cancel-preview").addEventListener("click", () => {
    stopVideoPolling();
    releaseVideoPreview();
    clearMotionPreview({deleteRemote: true});
    imageState.videoPollRevision += 1;
    imageState.videoJobId = null;
    imageState.videoSource = null;
    imageState.lastSchedule = null;
    document.querySelector("#jump-next-glitch").disabled = true;
    document.querySelector("#preview-image").removeAttribute("src");
    document.querySelector("#video-source-metadata").textContent = "Choose a video to begin.";
    document.querySelector("#workspace-source-status").textContent = "No source selected";
    document.querySelector("#render-status-badge").textContent = "Ready for a source";
    setPreviewStageState(
      "empty",
      "No video loaded",
      "Choose a local video above. The editor remains ready while it loads.",
    );
    fileInput.value = "";
    fileInput.focus();
  });
  document.querySelector("#process-again").addEventListener("click", () => {
    stopVideoPolling();
    releaseVideoPreview();
    document.querySelector("#video-result").hidden = true;
    fileInput.value = "";
    fileInput.focus();
  });
  imageState.performanceMarks.shellRenderMs = performance.now();
  window.__glitchcraftReview = {
    reloadEffectMetadata: () => loadEffectMetadata(),
    selectEffect: (effectId) => selectEffect(effectId),
    metrics: () => ({
      metadataRequests: imageState.metadataRequestCount,
      resolverRequests: imageState.resolverRequestCount,
      motionCreateRequests: imageState.motionCreateRequestCount,
      motionStatusRequests: imageState.motionStatusRequestCount,
      selections: imageState.selectionCount,
      ...imageState.performanceMarks,
    }),
  };
  window.addEventListener("pagehide", () => {
    stopVideoPolling();
    stopMotionPolling();
    imageState.motionPreviewController?.abort();
    releaseVideoPreview();
    imageState.scheduleController?.abort();
    for (const controller of imageState.basicControllers.values()) {
      controller.abort();
    }
    window.clearTimeout(imageState.scheduleTimer);
  });
})();
