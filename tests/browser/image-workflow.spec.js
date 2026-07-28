const {test, expect} = require("@playwright/test");
const AxeBuilder = require("@axe-core/playwright").default;

const png = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAGCAIAAABxZ0isAAAAFElEQVR4nGMUiTrBgA0wYRWlkwQAtp4BQqPZizoAAAAASUVORK5CYII=",
  "base64",
);

async function uploadImage(page) {
  await page.setInputFiles("#input_file", {
    name: "signal-source.png",
    mimeType: "image/png",
    buffer: png,
  });
  await page.getByRole("button", {name: "Upload image"}).click();
  await expect(page.locator("#image-workspace")).toBeVisible();
  await expect(page.locator("#original-image")).toHaveAttribute(
    "src",
    /\/api\/image-sources\/.+\/original/,
  );
  await expect(page.locator("#processed-image")).toHaveAttribute("src", /^blob:/);
  await expect(page.locator("#image-preview-status")).toHaveText("Preview ready");
}

test.beforeEach(async ({page}) => {
  await page.goto("/");
});

test("uploads once and shows original and processed images without navigation", async ({
  page,
}) => {
  const startUrl = page.url();
  await uploadImage(page);
  expect(await page.evaluate(() => window.__glitchcraftState.recipe.schemaVersion)).toBe(1);
  await expect(page).toHaveURL(startUrl);
  await expect(page.getByRole("heading", {name: "Original", exact: true})).toBeVisible();
  await expect(page.getByRole("heading", {name: "Processed", exact: true})).toBeVisible();
  await expect(page.getByRole("link", {name: "Download image"})).toBeHidden();
  if (process.env.GLITCHCRAFT_CAPTURE) {
    await page.screenshot({
      path: "test-results/manual-image-workspace-desktop.png",
      fullPage: true,
    });
  }
});

test("rapid changes settle on the newest recipe, then export explicitly", async ({
  page,
}) => {
  await uploadImage(page);
  const firstRevision = Number(
    await page.locator("#processed-image").getAttribute("data-revision"),
  );
  const initialSeed = await page.evaluate(() => window.__glitchcraftState.seed);
  await page.route("**/api/image-sources/*/preview", async (route) => {
    const amount = route.request().postDataJSON().recipe.effects[0].parameters.amount;
    const response = await route.fetch();
    if (amount === 20) {
      await new Promise((resolve) => setTimeout(resolve, 350));
    }
    try {
      await route.fulfill({response});
    } catch {
      // The application is expected to abort the superseded request.
    }
  });
  const slider = page.locator("#amount");
  await slider.fill("20");
  await page.waitForTimeout(220);
  await slider.fill("35");
  await expect(page.locator("#processed-image")).toHaveAttribute(
    "data-revision",
    String(firstRevision + 2),
  );
  await expect
    .poll(() =>
      page.evaluate(
        () => window.__glitchcraftState.recipe.effects[0].parameters.amount,
      ),
    )
    .toBe(35);
  await expect
    .poll(() => page.evaluate(() => window.__glitchcraftState.seed))
    .toBe(initialSeed);
  await expect(page.locator("#image-preview-status")).toHaveText("Preview ready");

  await page.getByRole("button", {name: "Export PNG"}).click();
  const downloadLink = page.getByRole("link", {name: "Download image"});
  await expect(downloadLink).toBeVisible();
  await expect(downloadLink).toHaveAttribute("href", /\/api\/image-outputs\/.+\/download/);
  const downloadPromise = page.waitForEvent("download");
  await downloadLink.click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toBe("signal-source-glitchcraft.png");

  await page.getByRole("button", {name: "New image"}).click();
  await expect(page.locator("#image-workspace")).toBeHidden();
  await expect(page.locator("#input_file")).toBeFocused();
});

test("primary image workflow is keyboard operable and has no serious axe findings", async ({
  page,
}) => {
  await uploadImage(page);
  await page.getByRole("button", {name: "Export PNG"}).focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("link", {name: "Download image"})).toBeFocused();

  const results = await new AxeBuilder({page}).analyze();
  const serious = results.violations.filter((violation) =>
    ["serious", "critical"].includes(violation.impact),
  );
  expect(serious).toEqual([]);
});

test("comparison remains contained at supported responsive widths", async ({page}) => {
  await uploadImage(page);
  for (const width of [320, 768, 1024, 1440]) {
    await page.setViewportSize({width, height: 900});
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > document.documentElement.clientWidth,
    );
    expect(overflow, `horizontal overflow at ${width}px`).toBe(false);
    await expect(page.locator("#original-image")).toBeVisible();
    if (process.env.GLITCHCRAFT_CAPTURE && width === 320) {
      await page.screenshot({
        path: "test-results/manual-image-workspace-320.png",
        fullPage: true,
      });
    }
  }
});

test("invalid image errors stay inline", async ({page}) => {
  await page.setInputFiles("#input_file", {
    name: "broken.png",
    mimeType: "image/png",
    buffer: Buffer.from("not an image"),
  });
  await page.getByRole("button", {name: "Upload image"}).click();
  const error = page.locator("#image-notice");
  await expect(error).toBeVisible();
  await expect(error).toHaveAttribute("role", "alert");
  await expect(error).toContainText("could not be decoded");
  await expect(page.locator("#image-workspace")).toBeHidden();
});

test("persistent video UI uploads once, previews a timestamp, and polls its job", async ({
  page,
}) => {
  let previewTimestamp = null;
  let previewRecipe = null;
  let scheduleRecipe = null;
  let polls = 0;
  let submissions = 0;
  let uploads = 0;
  const scheduleSeeds = [];
  await page.route("**/api/video-sources", async (route) => {
    uploads += 1;
    await route.fulfill({
      status: 201,
      contentType: "application/json",
      body: JSON.stringify({
        sourceId: "video-source-1234",
        originalName: "signal.mp4",
        width: 640,
        height: 360,
        durationSeconds: 4,
        frameRate: 29.97002997,
        frameCount: 120,
        videoCodec: "h264",
        hasAudio: true,
        audioCodec: "aac",
        seed: 17,
      }),
    });
  });
  await page.route("**/api/video-sources/*/preview", async (route) => {
    const payload = route.request().postDataJSON();
    previewTimestamp = payload.timestampSeconds;
    previewRecipe = payload.recipe;
    await route.fulfill({
      status: 200,
      contentType: "image/png",
      headers: {
        "X-GlitchCraft-Active-Effect-Count": "1",
        "X-GlitchCraft-Active-Effect-Ids": "legacy-noise",
      },
      body: png,
    });
  });
  await page.route("**/api/video-sources/*/effect-schedule", async (route) => {
    scheduleRecipe = route.request().postDataJSON().recipe;
    scheduleSeeds.push(scheduleRecipe.seed);
    const regenerated = scheduleRecipe.seed !== 17;
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        frameRate: "30/1",
        totalFrames: 120,
        durationSeconds: 4,
        effects: [
          {
            effectId: "legacy-noise",
            type: "noise",
            mode: "continuous",
            eventCount: 1,
            truncated: false,
            events: [
              {
                eventIndex: 0,
                startFrame: 0,
                endFrame: 120,
                startSeconds: 0,
                endSeconds: 4,
                durationFrames: 120,
              },
            ],
          },
          {
            effectId: "legacy-horizontal-glitch",
            type: "horizontal_glitch",
            mode: "sporadic",
            eventCount: 2,
            truncated: false,
            events: [
              {
                eventIndex: 0,
                startFrame: regenerated ? 60 : 30,
                endFrame: regenerated ? 72 : 42,
                startSeconds: regenerated ? 2 : 1,
                endSeconds: regenerated ? 2.4 : 1.4,
                durationFrames: 12,
              },
            ],
          },
        ],
      }),
    });
  });
  await page.route("**/api/video-sources/*/jobs", async (route) => {
    submissions += 1;
    const payload = route.request().postDataJSON();
    expect(payload.audioMode).toBe("preserve");
    expect(payload.recipe.seed).toBe(scheduleSeeds.at(-1));
    expect(payload.recipe.schemaVersion).toBe(2);
    expect(payload.recipe.effects[2].timing.mode).toBe("sporadic");
    await route.fulfill({
      status: 202,
      contentType: "application/json",
      body: JSON.stringify({
        jobId: submissions === 1 ? "video-job-1234" : "video-job-5678",
      }),
    });
  });
  await page.route("**/api/video-jobs/video-job-1234", async (route) => {
    polls += 1;
    const telemetry = {
      phaseLabel: "Applying effects",
      progress: 23,
      updatedAt: "2026-07-26T06:10:30Z",
      stale: false,
      enabledEffectCount: 3,
      enabledEffectTypes: ["noise", "horizontal_glitch", "scan_lines"],
      audioMode: "preserve",
      attempt: 1,
      recoveredAfterRestart: false,
      queuePosition: null,
      jobsAhead: null,
      activeWorkers: 1,
      workerConcurrency: 1,
      queueCapacity: 4,
      framesProcessed: 842,
      totalFrames: 3600,
      sourceFrameRate: "30/1",
      processedDurationSeconds: 28,
      sourceDurationSeconds: 120,
      currentFramesPerSecond: 27.8,
      averageFramesPerSecond: 27.1,
      stageElapsedSeconds: 30,
      totalElapsedSeconds: 31,
      estimatedRemainingSeconds: 99.2,
      encodedFrame: null,
      encodedFramesPerSecond: null,
      encodedDurationSeconds: null,
      encodeSpeed: null,
      outputBytes: null,
      timingSummary: null,
    };
    const responses = [
      {
        state: "queued",
        progress: 0,
        phase: "waiting",
        telemetry: {
          ...telemetry,
          phase: "waiting",
          phaseLabel: "Waiting",
          progress: 0,
          queuePosition: 3,
          jobsAhead: 2,
          activeWorkers: 1,
          framesProcessed: null,
          totalFrames: 3600,
          currentFramesPerSecond: null,
          averageFramesPerSecond: null,
          estimatedRemainingSeconds: null,
        },
      },
      {
        state: "processing",
        progress: 23,
        phase: "applying_effects",
        seed: 17,
        telemetry: {...telemetry, phase: "applying_effects"},
      },
      {
        state: "processing",
        progress: 23,
        phase: "applying_effects",
        telemetry: {...telemetry, phase: "applying_effects", stale: true},
      },
      {
        state: "muxing",
        progress: 94,
        phase: "finalizing_output",
        telemetry: {
          ...telemetry,
          phase: "finalizing_output",
          phaseLabel: "Finalizing MP4",
          progress: 94,
          encodedDurationSeconds: 28,
          encodeSpeed: 1.4,
          stageElapsedSeconds: 18,
          estimatedRemainingSeconds: 53,
        },
      },
      {
        state: "muxing",
        progress: 98,
        phase: "verifying_output",
        telemetry: {
          ...telemetry,
          phase: "verifying_output",
          phaseLabel: "Verifying output",
          progress: 98,
        },
      },
      {
        state: "muxing",
        progress: 99,
        phase: "saving_output",
        telemetry: {
          ...telemetry,
          phase: "saving_output",
          phaseLabel: "Saving output",
          progress: 99,
        },
      },
      {
        state: "completed",
        progress: 100,
        phase: "completed",
        outputUrl: "/api/video-outputs/video-output-1234",
        telemetry: {
          ...telemetry,
          phase: "completed",
          phaseLabel: "Complete",
          progress: 100,
          currentFramesPerSecond: null,
          estimatedRemainingSeconds: null,
          timingSummary: {
            framesProcessed: 3600,
            totalDurationSeconds: 134,
            outputBytes: 25900000,
          },
        },
      },
    ];
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(responses[Math.min(polls - 1, responses.length - 1)]),
    });
  });
  await page.route("**/api/video-outputs/video-output-1234", (route) =>
    route.fulfill({status: 200, contentType: "video/mp4", body: Buffer.from("video")}),
  );
  await page.route("**/api/video-jobs/video-job-5678", (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        state: "queued",
        phase: "waiting",
        progress: 0,
      }),
    }),
  );

  await expect(page.locator(".temporal-control:visible")).toHaveCount(0);
  await page.getByLabel("Video").check();
  await page.setInputFiles("#input_file", {
    name: "signal.mp4",
    mimeType: "video/mp4",
    buffer: Buffer.from("synthetic video"),
  });
  await page.getByRole("button", {name: "Create video preview"}).click();
  await expect(page.locator("#preview-section")).toBeVisible();
  await expect(page.locator("#preview-image")).toHaveAttribute("src", /^blob:/);
  expect(previewRecipe.schemaVersion).toBe(2);
  expect(scheduleRecipe.schemaVersion).toBe(2);
  await expect(page.locator("#preview-active-state")).toContainText("1 scheduled effect active");
  await expect(page.locator("#schedule-status")).toContainText("Noise: continuous");
  await expect(page.locator("#video-source-metadata")).toContainText("640 × 360");
  expect(uploads).toBe(1);

  await page.locator("#video-preview-time").fill("1.5");
  await expect.poll(() => previewTimestamp).toBe(1.5);
  await page.getByRole("button", {name: "Edit Horizontal glitch"}).click();
  await page.getByRole("checkbox", {name: "Enable Horizontal glitch"}).check();
  const glitchTiming = page.locator(
    '.temporal-control[data-effect-id="legacy-horizontal-glitch"]',
  );
  await expect(glitchTiming).toBeVisible();
  await expect(
    glitchTiming.locator('[data-basic-role="intensity-number"]'),
  ).toHaveValue("40");
  await expect(glitchTiming.locator("[data-basic-summary]")).toContainText(
    "Occasional horizontal glitch displacement",
  );
  await glitchTiming.locator('[data-basic-role="intensity"]').fill("50");
  await expect(glitchTiming.locator('[data-basic-role="intensity-number"]')).toHaveValue(
    "50",
  );
  await expect(glitchTiming.locator('[data-temporal-role="intensity"]')).toHaveValue("0.6");
  await glitchTiming.locator('[data-basic-role="minimum-duration"]').fill("7");
  await glitchTiming.locator('[data-basic-role="maximum-duration"]').fill("16");
  await expect(
    glitchTiming.locator('[data-temporal-role="minimum-duration"]'),
  ).toHaveValue("7");
  await expect(
    glitchTiming.locator('[data-temporal-role="maximum-duration"]'),
  ).toHaveValue("16");
  await expect(glitchTiming.locator("[data-duration-context]")).toContainText(
    "seconds at 29.97 fps",
  );
  await glitchTiming.locator('[data-basic-role="minimum-duration"]').fill("20");
  await glitchTiming.locator('[data-basic-role="maximum-duration"]').fill("10");
  await expect(glitchTiming.locator("[data-basic-validation]")).toContainText(
    "cannot exceed",
  );
  await glitchTiming.locator('[data-basic-role="minimum-duration"]').fill("7");
  await glitchTiming.locator('[data-basic-role="maximum-duration"]').fill("16");
  await glitchTiming.locator("summary").click();
  await expect(glitchTiming.locator('[data-temporal-role="mode"]')).toHaveValue("sporadic");
  await expect(glitchTiming.locator('[data-temporal-role="minimum-duration"]')).toHaveValue("7");
  await expect(glitchTiming.locator('[data-temporal-role="release"]')).toHaveValue("5");
  await expect(glitchTiming.locator('[data-variation-channel="layout"]')).toHaveValue(
    "perEvent",
  );
  await expect(glitchTiming.locator('[data-variation-channel="offset"]')).toHaveValue(
    "smooth",
  );
  await glitchTiming.locator('[data-temporal-role="frequency"]').fill("7.5");
  await expect(glitchTiming).toHaveAttribute("data-configuration-ownership", "custom");
  await expect(glitchTiming.locator("[data-basic-status]")).toContainText("customized");
  await glitchTiming.locator("summary").click();
  await glitchTiming.locator("summary").click();
  await expect(glitchTiming.locator('[data-temporal-role="frequency"]')).toHaveValue("7.5");
  await glitchTiming.getByRole("button", {name: "Reset to Basic controls"}).click();
  await expect(glitchTiming).toHaveAttribute("data-configuration-ownership", "basic");
  await expect(glitchTiming.locator('[data-temporal-role="frequency"]')).toHaveValue("12.5");
  const seedBeforeRegeneration = await page.evaluate(
    () => window.__glitchcraftState.seed,
  );
  await page.getByRole("button", {name: "Regenerate all effect patterns"}).click();
  await expect
    .poll(() => page.evaluate(() => window.__glitchcraftState.seed))
    .not.toBe(seedBeforeRegeneration);
  await expect(page.locator("#pattern-status")).toContainText("patterns regenerated");
  await expect.poll(() => scheduleSeeds.at(-1)).not.toBe(17);
  expect(uploads).toBe(1);
  await page.getByRole("button", {name: "Jump to next scheduled glitch"}).click();
  await expect(page.locator("#video-preview-time")).toHaveValue("2");
  await page.setViewportSize({width: 390, height: 844});
  await page.getByRole("button", {name: "Inspector"}).click();
  const glitchBasicControls = glitchTiming.locator(".basic-effect-controls");
  await glitchBasicControls.scrollIntoViewIfNeeded();
  await expect(glitchBasicControls).toBeInViewport();
  const accessibility = await new AxeBuilder({page})
    .withTags(["wcag2a", "wcag2aa"])
    .analyze();
  expect(
    accessibility.violations.filter((violation) =>
      ["serious", "critical"].includes(violation.impact),
    ),
  ).toEqual([]);
  await page.getByRole("button", {name: "Effects"}).click();
  await page.getByRole("checkbox", {name: "Enable Horizontal scan lines"}).check();
  await page.getByRole("button", {name: "Render"}).click();
  await page.getByRole("button", {name: "Process full video"}).click();
  await expect(page.locator("#progress-indicator")).toBeVisible();
  await expect(page.locator("#video-progress-heading")).toContainText("2 jobs ahead");
  await expect(page.locator("#video-progress-heading")).toContainText(
    "Applying 3 effects — frame 842 of 3,600",
  );
  await expect(page.locator("#video-progress-metrics")).toContainText("27.8 fps");
  await expect(page.locator("#video-progress-metrics")).toContainText("31s elapsed");
  await expect(page.locator("#video-progress-metrics")).toContainText("about 1m 40s remaining");
  const detailsSummary = page.getByText("Processing details");
  await detailsSummary.focus();
  await page.keyboard.press("Enter");
  await expect(page.locator("#telemetry-effects li")).toHaveText([
    "Noise",
    "Horizontal glitch",
    "Scan lines",
  ]);
  await expect(page.locator("#video-progress-stage")).toContainText(
    "Waiting for a processing update",
  );
  await expect(page.locator("#video-progress-heading")).toContainText(
    "Finalizing MP4 — 00:28 of 02:00",
  );
  await expect(page.locator("#video-progress-heading")).toHaveText("Verifying output");
  await expect(page.locator("#video-progress-stage")).toContainText("Checking codec");
  await expect(page.locator("#video-progress-heading")).toHaveText("Saving output");
  await expect(page.locator("#video-progress-heading")).toContainText(
    "Complete — 3,600 frames in 2m 14s",
  );
  await expect(page.locator("#video-progress-metrics")).toContainText("24.7 MB");
  await expect(page.locator("#video-result")).toBeVisible();
  await expect(page.locator("#processed-video")).toHaveAttribute(
    "src",
    "/api/video-outputs/video-output-1234",
  );
  await expect(page.getByRole("link", {name: "Download video"})).toHaveAttribute(
    "href",
    "/api/video-outputs/video-output-1234/download",
  );
  await page.getByRole("button", {name: "Process full video"}).click();
  await expect(page.locator("#video-result-heading")).toHaveText("Previous processed video");
  await expect(page.locator("#video-result")).toBeVisible();
  await expect(page.locator("#processed-video")).toHaveAttribute(
    "src",
    "/api/video-outputs/video-output-1234",
  );
});

test("persistent video processing can be canceled accessibly", async ({page}) => {
  let canceled = false;
  await page.route("**/api/video-sources", (route) =>
    route.fulfill({
      status: 201,
      contentType: "application/json",
      body: JSON.stringify({
        sourceId: "cancel-source",
        originalName: "cancel.mp4",
        width: 320,
        height: 180,
        durationSeconds: 2,
        videoCodec: "h264",
        hasAudio: false,
        audioCodec: null,
        seed: 23,
      }),
    }),
  );
  await page.route("**/api/video-sources/*/preview", (route) =>
    route.fulfill({status: 200, contentType: "image/png", body: png}),
  );
  await page.route("**/api/video-sources/*/jobs", (route) =>
    route.fulfill({
      status: 202,
      contentType: "application/json",
      body: JSON.stringify({jobId: "cancel-job"}),
    }),
  );
  await page.route("**/api/video-jobs/cancel-job/cancel", async (route) => {
    canceled = true;
    await route.fulfill({
      status: 202,
      contentType: "application/json",
      body: JSON.stringify({state: "canceled", stage: "canceled", progress: 30}),
    });
  });
  await page.route("**/api/video-jobs/cancel-job", (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        state: canceled ? "canceled" : "processing",
        stage: canceled ? "canceled" : "processing",
        progress: 30,
        phase: canceled ? "canceled" : "applying_effects",
        telemetry: {
          phase: canceled ? "canceled" : "applying_effects",
          phaseLabel: canceled ? "Canceled" : "Applying effects",
          progress: 30,
          updatedAt: "2026-07-26T06:10:30Z",
          stale: false,
          enabledEffectCount: 1,
          enabledEffectTypes: ["noise"],
          audioMode: "remove",
          attempt: 1,
          recoveredAfterRestart: false,
          queuePosition: null,
          jobsAhead: null,
          activeWorkers: canceled ? 0 : 1,
          workerConcurrency: 1,
          queueCapacity: 4,
          framesProcessed: 10,
          totalFrames: 60,
          sourceFrameRate: "30/1",
          processedDurationSeconds: 0.3,
          sourceDurationSeconds: 2,
          currentFramesPerSecond: 20,
          averageFramesPerSecond: 18,
          stageElapsedSeconds: 1,
          totalElapsedSeconds: 1,
          estimatedRemainingSeconds: 2.5,
          encodedFrame: null,
          encodedFramesPerSecond: null,
          encodedDurationSeconds: null,
          encodeSpeed: null,
          outputBytes: null,
          timingSummary: canceled
            ? {framesProcessed: 10, totalDurationSeconds: 1, terminalPhase: "canceled"}
            : null,
        },
      }),
    }),
  );

  await page.getByLabel("Video").check();
  await page.setInputFiles("#input_file", {
    name: "cancel.mp4",
    mimeType: "video/mp4",
    buffer: Buffer.from("synthetic video"),
  });
  await page.getByRole("button", {name: "Create video preview"}).click();
  await page.getByRole("button", {name: "Process full video"}).click();
  const cancel = page.getByRole("button", {name: "Cancel processing"});
  await expect(cancel).toBeVisible();
  await cancel.focus();
  await page.keyboard.press("Enter");
  await expect(page.locator("#video-progress-stage")).toContainText(
    "Canceling after the current frame",
  );
  await expect.poll(() => canceled).toBe(true);
  await expect(page.locator("#progress-indicator")).toBeVisible();
  await expect(page.locator("#video-progress-heading")).toContainText(
    "Canceled — partial files removed",
  );

  await page.setViewportSize({width: 320, height: 800});
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth > document.documentElement.clientWidth,
    ),
  ).toBe(false);
  const results = await new AxeBuilder({page}).analyze();
  expect(
    results.violations.filter((violation) =>
      ["serious", "critical"].includes(violation.impact),
    ),
  ).toEqual([]);
});
