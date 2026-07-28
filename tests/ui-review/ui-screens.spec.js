const path = require("path");
const {test, expect} = require("@playwright/test");

const outputRoot = path.join(".tmp", "ui-review");
const previewSvg = Buffer.from(`
  <svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720">
    <defs>
      <linearGradient id="field" x1="0" x2="1">
        <stop stop-color="#111827"/>
        <stop offset=".56" stop-color="#231f48"/>
        <stop offset="1" stop-color="#301b1c"/>
      </linearGradient>
      <linearGradient id="signal" x1="0" x2="1">
        <stop stop-color="#6a5bcf"/>
        <stop offset="1" stop-color="#f2763f"/>
      </linearGradient>
    </defs>
    <rect width="1280" height="720" fill="url(#field)"/>
    <g opacity=".18" stroke="#b8c2cf">
      <path d="M0 120h1280M0 240h1280M0 360h1280M0 480h1280M0 600h1280"/>
      <path d="M160 0v720M320 0v720M480 0v720M640 0v720M800 0v720M960 0v720M1120 0v720"/>
    </g>
    <rect x="86" y="112" width="1108" height="496" rx="18" fill="#080c12" opacity=".72"/>
    <path d="M128 374h120l28-78 58 168 54-236 68 286 48-180 54 93 60-138 58 93h396"
      fill="none" stroke="url(#signal)" stroke-width="14" stroke-linejoin="round"/>
    <g fill="#f2f5f8" font-family="Segoe UI, sans-serif">
      <text x="128" y="178" font-size="34" font-weight="600">GLITCHCRAFT // SIGNAL PREVIEW</text>
      <text x="128" y="560" font-size="24" fill="#b8c2cf">FRAME 072  ·  00:02.40  ·  HORIZONTAL GLITCH ACTIVE</text>
    </g>
    <g fill="#f2763f" opacity=".72">
      <rect x="740" y="214" width="330" height="16"/>
      <rect x="682" y="252" width="418" height="9"/>
      <rect x="790" y="286" width="250" height="12"/>
    </g>
  </svg>
`);

async function capture(page, name) {
  await page.screenshot({
    path: path.join(outputRoot, `${name}.png`),
    fullPage: false,
    animations: "disabled",
  });
}

test("captures the deterministic focused-workspace review set", async ({page}) => {
  let jobState = "processing";
  await page.route("**/api/video-sources", (route) =>
    route.fulfill({
      status: 201,
      contentType: "application/json",
      body: JSON.stringify({
        sourceId: "ui-review-source",
        originalName: "deterministic-signal.mp4",
        width: 1920,
        height: 1080,
        durationSeconds: 12,
        frameRate: 30,
        frameCount: 360,
        videoCodec: "h264",
        hasAudio: true,
        audioCodec: "aac",
        seed: 20260728,
      }),
    }),
  );
  await page.route("**/api/video-sources/*/preview", (route) =>
    route.fulfill({
      status: 200,
      contentType: "image/svg+xml",
      headers: {
        "X-GlitchCraft-Active-Effect-Count": "1",
        "X-GlitchCraft-Active-Effect-Ids": "legacy-horizontal-glitch",
      },
      body: previewSvg,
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
        effects: [
          {
            effectId: "legacy-noise",
            type: "noise",
            mode: "continuous",
            eventCount: 1,
            truncated: false,
            events: [{startSeconds: 0, endSeconds: 12, durationFrames: 360}],
          },
          {
            effectId: "legacy-horizontal-glitch",
            type: "horizontal_glitch",
            mode: "sporadic",
            eventCount: 2,
            truncated: false,
            events: [
              {startSeconds: 2.4, endSeconds: 2.7, durationFrames: 9},
              {startSeconds: 7.2, endSeconds: 7.6, durationFrames: 12},
            ],
          },
        ],
      }),
    }),
  );
  await page.route("**/api/video-sources/*/jobs", (route) =>
    route.fulfill({
      status: 202,
      contentType: "application/json",
      body: JSON.stringify({jobId: "ui-review-job"}),
    }),
  );
  await page.route("**/api/video-jobs/ui-review-job", (route) => {
    const completed = jobState === "completed";
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        state: completed ? "completed" : "processing",
        phase: completed ? "completed" : "applying_effects",
        progress: completed ? 100 : 48,
        outputUrl: completed ? "/api/video-outputs/ui-review-output" : null,
        telemetry: {
          phase: completed ? "completed" : "applying_effects",
          phaseLabel: completed ? "Complete" : "Applying effects",
          progress: completed ? 100 : 48,
          updatedAt: "2026-07-28T06:00:00Z",
          stale: false,
          enabledEffectCount: 2,
          enabledEffectTypes: ["noise", "horizontal_glitch"],
          audioMode: "preserve",
          attempt: 1,
          recoveredAfterRestart: false,
          queuePosition: null,
          jobsAhead: null,
          activeWorkers: 1,
          workerConcurrency: 1,
          queueCapacity: 4,
          framesProcessed: completed ? 360 : 173,
          totalFrames: 360,
          sourceFrameRate: "30/1",
          processedDurationSeconds: completed ? 12 : 5.77,
          sourceDurationSeconds: 12,
          currentFramesPerSecond: completed ? null : 29.8,
          averageFramesPerSecond: 29.4,
          stageElapsedSeconds: completed ? 0 : 6,
          totalElapsedSeconds: completed ? 13 : 7,
          estimatedRemainingSeconds: completed ? null : 7,
          outputBytes: completed ? 12582912 : null,
          timingSummary: completed
            ? {framesProcessed: 360, totalDurationSeconds: 13}
            : null,
        },
      }),
    });
  });

  await page.setViewportSize({width: 1440, height: 900});
  await page.goto("/");
  await page.getByRole("radio", {name: "Video"}).check();
  await expect(page.locator("#effect-metadata-state")).toHaveText("8 effects ready");
  await capture(page, "desktop-1440-empty");

  await page.setInputFiles("#input_file", {
    name: "deterministic-signal.mp4",
    mimeType: "video/mp4",
    buffer: Buffer.from("stable screenshot fixture"),
  });
  await page.getByRole("button", {name: "Create video preview"}).click();
  await expect(page.locator("#video-preview-stage")).toHaveAttribute("data-state", "ready");
  await capture(page, "desktop-1440-uploaded");

  await page.setViewportSize({width: 1024, height: 768});
  await capture(page, "medium-1024-uploaded");
  await page.setViewportSize({width: 1440, height: 900});

  await page.getByRole("button", {name: "Edit Horizontal glitch"}).click();
  await page.getByRole("checkbox", {name: "Enable Horizontal glitch"}).check();
  const glitch = page.locator(
    '.temporal-control[data-effect-id="legacy-horizontal-glitch"]',
  );
  await glitch.locator("summary").click();
  await page.evaluate(() => {
    window.scrollTo(0, 0);
    document.querySelector(".effect-inspector").scrollTop = 1000;
  });
  await capture(page, "desktop-1440-advanced");

  await glitch.locator('[data-temporal-role="start"]').fill("1.5");
  await expect(glitch.locator("[data-basic-status]")).toContainText("customized");
  await page.evaluate(() => {
    window.scrollTo(0, 0);
    document.querySelector(".effect-inspector").scrollTop = 1000;
  });
  await capture(page, "desktop-1440-custom");

  await page.getByRole("button", {name: "Process full video"}).click();
  await expect(page.locator("#progress-indicator")).toBeVisible();
  await expect(page.locator("#video-progress-heading")).toContainText("Applying 2 effects");
  await page.locator("#progress-indicator").scrollIntoViewIfNeeded();
  await capture(page, "desktop-1440-rendering");

  jobState = "completed";
  await expect(page.locator("#video-result")).toBeVisible({timeout: 5_000});
  await page.locator("#video-result").scrollIntoViewIfNeeded();
  await capture(page, "desktop-1440-completed");

  await page.setViewportSize({width: 768, height: 1024});
  for (const view of ["preview", "inspector", "effects"]) {
    await page.locator(`[data-editor-view="${view}"]`).click();
    await capture(page, `tablet-768-${view}`);
  }

  await page.setViewportSize({width: 390, height: 844});
  await page.locator('[data-editor-view="effects"]').click();
  await capture(page, "mobile-390-effects");
  await page.locator('[data-editor-view="inspector"]').click();
  if (await glitch.locator("details").evaluate((details) => details.open)) {
    await glitch.locator("summary").click();
  }
  await page.evaluate(() => {
    document.querySelector(".effect-inspector").scrollTop = 0;
    document.querySelector(".effect-inspector").scrollIntoView({block: "start"});
  });
  await capture(page, "mobile-390-basic");
  await glitch.locator("summary").click();
  await capture(page, "mobile-390-advanced");
  await page.locator('[data-editor-view="render"]').click();
  await capture(page, "mobile-390-render");

  const captures = [
    "desktop-1440-empty",
    "desktop-1440-uploaded",
    "desktop-1440-advanced",
    "desktop-1440-custom",
    "desktop-1440-rendering",
    "desktop-1440-completed",
    "medium-1024-uploaded",
    "tablet-768-preview",
    "tablet-768-inspector",
    "tablet-768-effects",
    "mobile-390-effects",
    "mobile-390-basic",
    "mobile-390-advanced",
    "mobile-390-render",
  ];
  console.log(`UI review captured ${captures.length} states in ${outputRoot}`);
  for (const name of captures) {
    console.log(path.join(outputRoot, `${name}.png`));
  }
});
