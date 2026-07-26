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
    videoPreviewUrl: null,
  };

  // Kept inspectable while this transitional interface remains in one script.
  window.__glitchcraftState = imageState;

  const numberValue = (name) => Number(form.elements[name].value);
  const enabled = (name) => form.elements[name].checked;
  const currentMode = () => form.elements.mode.value;

  function buildRecipe() {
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
        },
      );
      if (!response.ok) {
        throw new Error(await errorMessage(response, "Video preview failed."));
      }
      const blob = await response.blob();
      if (imageState.videoPreviewUrl) {
        URL.revokeObjectURL(imageState.videoPreviewUrl);
      }
      imageState.videoPreviewUrl = URL.createObjectURL(blob);
      document.querySelector("#preview-image").src = imageState.videoPreviewUrl;
    } catch (error) {
      setNotice(error.message, "error");
    }
  }

  async function processFullVideo() {
    if (!imageState.videoSource) {
      return;
    }
    const processButton = document.querySelector("#process-full");
    const cancelButton = document.querySelector("#cancel-processing");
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
      pollVideoProgress();
    } catch (error) {
      processButton.disabled = false;
      cancelButton.disabled = true;
      setNotice(error.message, "error");
    }
  }

  async function pollVideoProgress() {
    if (!imageState.videoJobId) {
      return;
    }
    try {
      const response = await fetch(
        `/api/video-jobs/${encodeURIComponent(imageState.videoJobId)}`,
      );
      if (!response.ok) {
        throw new Error(await errorMessage(response, "Job status is unavailable."));
      }
      const job = await response.json();
      progressBar.value = job.progress;
      document.querySelector("#video-progress-stage").textContent =
        `${job.stage} · ${job.progress}%`;
      if (job.state === "completed") {
        progressPanel.hidden = true;
        document.querySelector("#process-full").disabled = false;
        document.querySelector("#cancel-processing").disabled = true;
        document.querySelector("#processed-video").src = job.outputUrl;
        document.querySelector("#download-link").href = `${job.outputUrl}/download`;
        document.querySelector("#video-result").hidden = false;
        return;
      }
      if (job.state === "failed" || job.state === "canceled") {
        progressPanel.hidden = true;
        document.querySelector("#process-full").disabled = false;
        document.querySelector("#cancel-processing").disabled = true;
        setNotice(job.error?.message || `Video job ${job.state}.`, "error");
        return;
      }
      imageState.videoPollTimer = window.setTimeout(pollVideoProgress, 750);
    } catch (error) {
      progressPanel.hidden = true;
      setNotice(error.message, "error");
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
      schedulePreview();
    }
  });
  form.addEventListener("change", (event) => {
    if (event.target.name === "mode") {
      updateMode();
    } else if (event.target.closest("#effect-controls")) {
      schedulePreview();
    }
  });

  toggleSubControls("glitch", "#glitch-params");
  toggleSubControls("distortion", "#distortion-params");
  toggleSubControls("color_bleed", "#color_bleed-params");
  toggleSubControls("scan_lines", "#scan_lines-params");
  toggleSubControls("static", "#static-params");
  toggleSubControls("flicker", "#flicker-params");
  updateRangeOutputs();
  updateMode();

  exportButton.addEventListener("click", exportImage);
  newImageButton.addEventListener("click", resetImageWorkspace);
  document.querySelector("#process-full").addEventListener("click", processFullVideo);
  document.querySelector("#video-preview-time").addEventListener("input", schedulePreview);
  document.querySelector("#cancel-processing").addEventListener("click", async () => {
    if (imageState.videoJobId) {
      await fetch(`/api/video-jobs/${encodeURIComponent(imageState.videoJobId)}/cancel`, {
        method: "POST",
      });
      pollVideoProgress();
    }
  });
  document.querySelector("#cancel-preview").addEventListener("click", () => {
    document.querySelector("#preview-section").hidden = true;
    imageState.videoSource = null;
    fileInput.value = "";
    fileInput.focus();
  });
  document.querySelector("#process-again").addEventListener("click", () => {
    document.querySelector("#video-result").hidden = true;
    document.querySelector("#preview-section").hidden = true;
    fileInput.value = "";
    fileInput.focus();
  });
})();
