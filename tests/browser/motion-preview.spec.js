const {test, expect} = require("@playwright/test");
const AxeBuilder = require("@axe-core/playwright").default;

const png = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
  "base64",
);

async function prepareVideoWorkspace(page) {
  await page.route("**/api/video-sources", (route) =>
    route.fulfill({
      status: 201,
      contentType: "application/json",
      body: JSON.stringify({
        sourceId: "motion-source",
        originalName: "motion-source.mp4",
        width: 1280,
        height: 720,
        durationSeconds: 12,
        frameRate: 30,
        frameCount: 360,
        videoCodec: "h264",
        hasAudio: true,
        audioCodec: "aac",
        seed: 184729,
      }),
    }),
  );
  await page.route("**/api/video-sources/*/preview", (route) =>
    route.fulfill({
      status: 200,
      contentType: "image/png",
      headers: {
        "X-GlitchCraft-Active-Effect-Count": "1",
        "X-GlitchCraft-Active-Effect-Ids": "legacy-noise",
      },
      body: png,
    }),
  );
  await page.route("**/api/video-sources/*/effect-schedule", (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        frameRate: "30/1",
        totalFrames: 360,
        durationSeconds: 12,
        effects: [],
      }),
    }),
  );
  await page.route("**/api/motion-preview-clips/*/media", (route) =>
    route.fulfill({
      status: 200,
      contentType: "video/mp4",
      headers: {"Accept-Ranges": "bytes"},
      body: Buffer.from("deterministic mocked preview media"),
    }),
  );
  await page.goto("/");
  await page.getByRole("radio", {name: "Video"}).check();
  await expect(page.locator("#effect-metadata-state")).toHaveText("8 effects ready");
  await page.setInputFiles("#input_file", {
    name: "motion-source.mp4",
    mimeType: "video/mp4",
    buffer: Buffer.from("mock source"),
  });
  await page.getByRole("button", {name: "Create video preview"}).click();
  await expect(page.locator("#video-preview-stage")).toHaveAttribute("data-state", "ready");
}

function readyStatus(id, overrides = {}) {
  return {
    previewClipId: id,
    sourceId: "motion-source",
    state: "ready",
    phase: "ready",
    progress: 100,
    framesProcessed: 90,
    totalFrames: 90,
    currentSourceFrame: 104,
    sourceStartFrame: 15,
    sourceEndFrame: 105,
    actualStartSeconds: 0.5,
    actualEndSeconds: 3.5,
    anchorSeconds: 1.5,
    currentFramesPerSecond: 28.4,
    averageFramesPerSecond: 27.8,
    elapsedSeconds: 3.4,
    estimatedRemainingSeconds: null,
    cacheHit: false,
    createdAt: "2026-07-28T08:00:00Z",
    updatedAt: "2026-07-28T08:00:04Z",
    mediaUrl: `/api/motion-preview-clips/${id}/media`,
    width: 960,
    height: 540,
    frameRate: "30/1",
    durationSeconds: 3,
    frameCount: 90,
    fileSize: 245760,
    videoCodec: "h264",
    pixelFormat: "yuv420p",
    hasAudio: false,
    expiresAt: "2026-07-28T08:15:00Z",
    recipeVersion: 2,
    seed: 184729,
    error: null,
    ...overrides,
  };
}

test("motion preview is explicit, progresses to ranged playback, and becomes stale", async ({
  page,
}) => {
  let createRequests = 0;
  let statusRequests = 0;
  let submitted = null;
  await page.route("**/api/video-sources/*/preview-clips", async (route) => {
    createRequests += 1;
    submitted = route.request().postDataJSON();
    await route.fulfill({
      status: 202,
      contentType: "application/json",
      body: JSON.stringify(
        readyStatus("motion-one", {
          state: "queued",
          phase: "queued",
          progress: 0,
          framesProcessed: 0,
          currentSourceFrame: null,
          mediaUrl: null,
          width: null,
          height: null,
          frameRate: null,
          durationSeconds: null,
          frameCount: null,
          fileSize: null,
          videoCodec: null,
          pixelFormat: null,
          hasAudio: null,
          expiresAt: null,
        }),
      ),
    });
  });
  await page.route("**/api/motion-preview-clips/motion-one", async (route) => {
    statusRequests += 1;
    const status =
      statusRequests === 1
        ? readyStatus("motion-one", {
            state: "processing",
            phase: "applying_effects",
            progress: 46,
            framesProcessed: 42,
            mediaUrl: null,
          })
        : readyStatus("motion-one");
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(status),
    });
  });

  await prepareVideoWorkspace(page);
  await expect(page.getByRole("tab", {name: "Still"})).toHaveAttribute(
    "aria-selected",
    "true",
  );
  expect(createRequests).toBe(0);
  await page.getByRole("tab", {name: "Motion"}).click();
  await expect(page.locator("#motion-before")).toHaveValue("1");
  await expect(page.locator("#motion-after")).toHaveValue("2");
  await page.getByRole("button", {name: "Preview motion"}).click();
  await expect(page.locator("#motion-preview-status")).toContainText(
    "Rendering motion preview",
  );
  await expect(page.locator("#motion-preview-badge")).toHaveText("Ready");
  expect(createRequests).toBe(1);
  expect(submitted.contractVersion).toBe(1);
  expect(submitted.beforeSeconds).toBe(1);
  expect(submitted.afterSeconds).toBe(2);
  const video = page.locator("#motion-preview-video");
  await expect(video).toHaveAttribute(
    "src",
    "/api/motion-preview-clips/motion-one/media",
  );
  expect(await video.evaluate((element) => element.muted)).toBe(true);
  expect(await video.evaluate((element) => element.loop)).toBe(true);
  expect(await video.evaluate((element) => element.controls)).toBe(true);
  await expect(page.locator("#motion-preview-note")).toContainText("muted");

  await page.getByRole("button", {name: "Edit Pixelation"}).click();
  await expect(page.locator("#motion-preview-badge")).toHaveText("Ready");
  await page.getByRole("button", {name: "Edit Noise"}).click();
  const noise = page.locator('.temporal-control[data-effect-id="legacy-noise"]');
  await noise.locator("summary").click();
  await expect(page.locator("#motion-preview-badge")).toHaveText("Ready");
  await noise.locator("summary").click();
  await noise.locator('[data-basic-role="intensity"]').fill("64");
  await expect(page.locator("#motion-preview-badge")).toHaveText("Out of date");
  await expect(page.getByRole("button", {name: "Update motion preview"})).toBeEnabled();
  await expect(video).toHaveAttribute(
    "src",
    "/api/motion-preview-clips/motion-one/media",
  );
  expect(createRequests).toBe(1);
  const metrics = await page.evaluate(() => window.__glitchcraftReview.metrics());
  expect(metrics.motionCreateRequests).toBe(1);
  expect(metrics.motionStatusRequests).toBe(2);
});

test("motion preview cancellation, failure retry, and source reset are isolated", async ({
  page,
}) => {
  let creations = 0;
  await page.route("**/api/video-sources/*/preview-clips", async (route) => {
    creations += 1;
    const id = `motion-${creations}`;
    const status =
      creations === 1
        ? readyStatus(id, {
            state: "queued",
            phase: "queued",
            progress: 0,
            framesProcessed: 0,
            mediaUrl: null,
          })
        : readyStatus(id, {
            state: "failed",
            phase: "failed",
            progress: 12,
            mediaUrl: null,
            error: {code: "motion_preview_failed", message: "Motion preview failed."},
          });
    await route.fulfill({
      status: 202,
      contentType: "application/json",
      body: JSON.stringify(status),
    });
  });
  await page.route("**/api/motion-preview-clips/motion-1/cancel", (route) =>
    route.fulfill({
      status: 202,
      contentType: "application/json",
      body: JSON.stringify(
        readyStatus("motion-1", {
          state: "canceled",
          phase: "canceled",
          progress: 0,
          framesProcessed: 0,
          mediaUrl: null,
        }),
      ),
    }),
  );
  await page.route("**/api/motion-preview-clips/*", (route) => {
    if (route.request().method() === "DELETE") {
      return route.fulfill({status: 200, body: "{}"});
    }
    return route.fallback();
  });

  await prepareVideoWorkspace(page);
  await page.getByRole("tab", {name: "Motion"}).click();
  await page.getByRole("button", {name: "Preview motion"}).click();
  await expect(page.getByRole("button", {name: "Cancel motion preview"})).toBeVisible();
  await page.getByRole("button", {name: "Cancel motion preview"}).click();
  await expect(page.locator("#motion-preview-badge")).toHaveText("Canceled");
  await page.getByRole("button", {name: "Preview motion"}).click();
  await expect(page.locator("#motion-preview-badge")).toHaveText("Failed");
  await expect(page.getByRole("button", {name: "Preview motion"})).toBeEnabled();
  await page.getByRole("button", {name: "Clear source"}).click();
  await expect(page.locator("#motion-preview-badge")).toHaveText("Not generated");
  await expect(page.locator("#motion-preview-video")).not.toHaveAttribute("src", /.+/);
});

test("ready motion playback remains bounded and accessible at required viewports", async ({
  page,
}) => {
  await page.route("**/api/video-sources/*/preview-clips", (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(readyStatus("motion-geometry", {cacheHit: true})),
    }),
  );
  await prepareVideoWorkspace(page);
  await page.getByRole("tab", {name: "Motion"}).click();
  await page.getByRole("button", {name: "Preview motion"}).click();
  await expect(page.locator("#motion-preview-badge")).toHaveText("Ready");
  for (const viewport of [
    {width: 1440, height: 900},
    {width: 1280, height: 720},
    {width: 1024, height: 768},
    {width: 768, height: 1024},
    {width: 390, height: 844},
    {width: 360, height: 800},
  ]) {
    await page.setViewportSize(viewport);
    if (viewport.width < 800) {
      await page.getByRole("button", {name: "Preview", exact: true}).click();
    }
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= document.documentElement.clientWidth,
      ),
      `horizontal overflow at ${viewport.width}x${viewport.height}`,
    ).toBe(true);
    await expect(page.locator("#motion-preview-mode")).toBeVisible();
    await expect(page.locator("#motion-preview-video")).toBeInViewport();
    const stageBox = await page.locator("#video-preview-stage").boundingBox();
    const videoBox = await page.locator("#motion-preview-video").boundingBox();
    expect(videoBox.width).toBeLessThanOrEqual(stageBox.width + 1);
  }
  const accessibility = await new AxeBuilder({page})
    .withTags(["wcag2a", "wcag2aa"])
    .analyze();
  expect(
    accessibility.violations.filter((violation) =>
      ["serious", "critical"].includes(violation.impact),
    ),
  ).toEqual([]);
});
