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
          value.periodFrames = Number(select.dataset.periodFrames || 6);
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

  function installTimingPanel(card, metadata) {
    const effectId = card.dataset.effectId;
    const defaults = metadata.naturalVideoDefaults;
    const timing = defaults.timing;
    const envelope = defaults.envelope;
    const sporadicDefaults = imageState.sporadicDefaults;
    const details = document.createElement("details");
    details.className = "temporal-control";
    details.dataset.effectId = effectId;
    const summary = document.createElement("summary");
    summary.textContent = "Advanced timing";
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
      step: "0.1",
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
    labeledInput(envelopeFields, effectId, "Maximum intensity", "intensity", {
      min: "0",
      max: "1",
      step: "0.05",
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
    }
    const help = document.createElement("p");
    help.className = "field-help";
    help.textContent =
      "Durations and cooldowns use decoded frames. Schedules are seeded and repeat after restart.";
    fieldset.append(help);
    details.append(summary, fieldset);
    card.append(details);
  }

  async function loadEffectMetadata() {
    const response = await fetch("/api/effects");
    if (!response.ok) {
      throw new Error("Effect timing metadata could not be loaded.");
    }
    const payload = await response.json();
    imageState.sporadicDefaults = payload.sporadicControlDefaults;
    for (const metadata of payload.effects) {
      imageState.effectMetadata.set(metadata.type, metadata);
      const card = document.querySelector(
        `.control-card[data-effect-type="${CSS.escape(metadata.type)}"]`,
      );
      if (card) {
        installTimingPanel(card, metadata);
      }
    }
    updateTemporalVisibility();
  }

  function updateTemporalVisibility() {
    const effects = buildRecipeV1().effects;
    for (const effect of effects) {
      const panel = temporalPanel(effect.id);
      if (!panel) {
        continue;
      }
      panel.hidden = currentMode() !== "video" || !effect.enabled;
      const mode = panel.querySelector('[data-temporal-role="mode"]').value;
      const sporadic = panel.querySelector('[data-timing-group="sporadic"]');
      sporadic.hidden = mode !== "sporadic";
      for (const input of sporadic.querySelectorAll("input, select")) {
        input.disabled = mode !== "sporadic";
      }
      const end = panel.querySelector('[data-temporal-role="end"]');
      end.required = mode === "range";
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
    submitButton.textContent = imageMode ? "Upload image" : "Create video preview";
    fileInput.accept = imageMode
      ? ".png,.jpg,.jpeg,.bmp,.tif,.tiff"
      : ".mp4,.avi,.mov,.mkv";
    if (imageState.sourceId) {
      imageWorkspace.hidden = !imageMode;
    }
    updateTemporalVisibility();
  }

  function updateRangeOutputs() {
    document.querySelector("#amount-value").textContent = `${form.elements.amount.value}%`;
    document.querySelector("#strength-value").textContent = form.elements.strength.value;
    document.querySelector("#pixel_size-value").textContent =
      `${form.elements.pixel_size.value} px`;
  }

  async function submitVideoPreview() {
    const file = fileInput.files[0];
    if (!file) {
      setNotice("Choose a video before continuing.", "error");
      return;
    }
    submitButton.disabled = true;
    uploadStatus.textContent = "Inspecting and storing video…";
    const body = new FormData();
    body.append("video", file);
    try {
      await imageState.effectMetadataPromise;
      const response = await fetch("/api/video-sources", {method: "POST", body});
      if (!response.ok) {
        throw new Error(await errorMessage(response, "The video could not be uploaded."));
      }
      const source = await response.json();
      imageState.videoSource = source;
      imageState.seed = source.seed;
      document.querySelector("#video-source-metadata").textContent =
        `${source.originalName} · ${source.width} × ${source.height} · ` +
        `${source.durationSeconds.toFixed(2)}s · ${source.videoCodec}` +
        (source.hasAudio ? ` · audio: ${source.audioCodec}` : " · no audio");
      const timeInput = document.querySelector("#video-preview-time");
      timeInput.max = String(Math.max(0, source.durationSeconds - 0.001));
      document.querySelector("#preview-section").hidden = false;
      await requestEffectSchedule();
      await requestVideoPreview();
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
      const activeCount = Number(response.headers.get("X-GlitchCraft-Active-Effect-Count") || 0);
      const activeIds = (response.headers.get("X-GlitchCraft-Active-Effect-Ids") || "")
        .split(",")
        .filter(Boolean);
      document.querySelector("#preview-active-state").textContent = activeCount
        ? `${activeCount} scheduled ${activeCount === 1 ? "effect" : "effects"} active: ${activeIds
            .map((id) => effectNames[buildRecipeV1().effects.find((effect) => effect.id === id)?.type] || id)
            .join(", ")}.`
        : "No scheduled effects are active at this preview time.";
    } catch (error) {
      if (error.name !== "AbortError" && revision === imageState.videoPreviewRevision) {
        setNotice(error.message, "error");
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

  function formatScheduleTime(seconds) {
    const whole = Math.max(0, Math.floor(seconds));
    const minutes = Math.floor(whole / 60);
    return `${String(minutes).padStart(2, "0")}:${String(whole % 60).padStart(2, "0")}`;
  }

  function renderEffectSchedule(schedule) {
    const enabledIds = new Set(
      buildRecipeV1()
        .effects.filter((effect) => effect.enabled)
        .map((effect) => effect.id),
    );
    const effects = schedule.effects.filter((effect) => enabledIds.has(effect.effectId));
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
      return `${name}: ${effect.eventCount} ${effect.eventCount === 1 ? "burst" : "bursts"}${
        first ? `, first at ${formatScheduleTime(first.startSeconds)}` : ""
      }`;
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
    document.querySelector("#schedule-status").textContent = "Compiling deterministic schedule…";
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
      if (imageState.scheduleController === controller) {
        imageState.scheduleController = null;
      }
    }
  }

  function scheduleTemporalRefresh() {
    updateTemporalVisibility();
    schedulePreview();
    window.clearTimeout(imageState.scheduleTimer);
    if (imageState.videoSource && currentMode() === "video") {
      imageState.scheduleTimer = window.setTimeout(requestEffectSchedule, 225);
    }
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
      progressBar.value = 0;
      if (!document.querySelector("#video-result").hidden) {
        document.querySelector("#video-result-heading").textContent = "Previous processed video";
      }
      pollVideoProgress(imageState.videoPollRevision, job.jobId);
    } catch (error) {
      processButton.disabled = false;
      cancelButton.disabled = true;
      setNotice(error.message, "error");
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
        return;
      }
      if (job.state === "failed" || job.state === "canceled") {
        stopVideoPolling();
        document.querySelector("#process-full").disabled = false;
        document.querySelector("#cancel-processing").disabled = true;
        imageState.videoCancelPending = false;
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
    if (event.target.closest("#effect-controls")) {
      scheduleTemporalRefresh();
    }
  });
  form.addEventListener("change", (event) => {
    if (event.target.name === "mode") {
      updateMode();
    } else if (event.target.closest("#effect-controls")) {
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
    throw error;
  });
  updateRangeOutputs();
  updateMode();

  exportButton.addEventListener("click", exportImage);
  newImageButton.addEventListener("click", resetImageWorkspace);
  document.querySelector("#process-full").addEventListener("click", processFullVideo);
  document.querySelector("#video-preview-time").addEventListener("input", schedulePreview);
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
    document.querySelector("#preview-section").hidden = true;
    stopVideoPolling();
    releaseVideoPreview();
    imageState.videoPollRevision += 1;
    imageState.videoJobId = null;
    imageState.videoSource = null;
    fileInput.value = "";
    fileInput.focus();
  });
  document.querySelector("#process-again").addEventListener("click", () => {
    stopVideoPolling();
    releaseVideoPreview();
    document.querySelector("#video-result").hidden = true;
    document.querySelector("#preview-section").hidden = true;
    fileInput.value = "";
    fileInput.focus();
  });
  window.addEventListener("pagehide", () => {
    stopVideoPolling();
    releaseVideoPreview();
    imageState.scheduleController?.abort();
    window.clearTimeout(imageState.scheduleTimer);
  });
})();
