const {test, expect} = require("@playwright/test");
const AxeBuilder = require("@axe-core/playwright").default;

const png = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAGCAIAAABxZ0isAAAAFElEQVR4nGMUiTrBgA0wYRWlkwQAtp4BQqPZizoAAAAASUVORK5CYII=",
  "base64",
);

async function chooseVideo(page) {
  await page.getByRole("radio", {name: "Video"}).check();
  await expect(page.locator("#preview-section")).toBeVisible();
}

async function mockVideoWorkspace(page) {
  await page.route("**/api/video-sources", (route) =>
    route.fulfill({
      status: 201,
      contentType: "application/json",
      body: JSON.stringify({
        sourceId: "review-source",
        originalName: "review-signal.mp4",
        width: 1280,
        height: 720,
        durationSeconds: 8,
        frameRate: 30,
        frameCount: 240,
        videoCodec: "h264",
        hasAudio: true,
        audioCodec: "aac",
        seed: 417,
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
        totalFrames: 240,
        durationSeconds: 8,
        effects: [
          {
            effectId: "legacy-noise",
            type: "noise",
            mode: "continuous",
            eventCount: 1,
            truncated: false,
            events: [{startSeconds: 0, endSeconds: 8, durationFrames: 240}],
          },
        ],
      }),
    }),
  );
}

async function uploadMockVideo(page) {
  await page.setInputFiles("#input_file", {
    name: "review-signal.mp4",
    mimeType: "video/mp4",
    buffer: Buffer.from("deterministic review video"),
  });
  await page.getByRole("button", {name: "Create video preview"}).click();
  await expect(page.locator("#video-preview-stage")).toHaveAttribute("data-state", "ready");
}

test("metadata failure keeps the shell stable and retry restores independent controls", async ({
  page,
}) => {
  let failMetadata = true;
  await page.route("**/api/effects", async (route) => {
    if (failMetadata) {
      await route.fulfill({
        status: 503,
        contentType: "application/json",
        body: JSON.stringify({error: {message: "metadata unavailable"}}),
      });
    } else {
      await route.continue();
    }
  });
  await page.goto("/");
  await chooseVideo(page);
  await expect(page.locator(".video-editor-grid")).toBeVisible();
  await expect(page.locator("#effect-metadata-state")).toContainText(
    "could not be loaded",
  );
  failMetadata = false;
  await page.getByRole("button", {name: "Retry effect controls"}).click();
  await expect(page.locator(".effect-rail-item")).toHaveCount(8);
  await expect(page.locator("#effect-metadata-state")).toHaveText("8 effects ready");
});

test("metadata reload failure preserves the current preview and recovers in place", async ({
  page,
}) => {
  let failMetadata = false;
  await page.route("**/api/effects", async (route) => {
    if (failMetadata) {
      await route.fulfill({status: 503, body: "temporary metadata failure"});
    } else {
      await route.continue();
    }
  });
  await mockVideoWorkspace(page);
  await page.goto("/");
  await chooseVideo(page);
  await expect(page.locator("#effect-metadata-state")).toHaveText("8 effects ready");
  await uploadMockVideo(page);
  const previewUrl = await page.locator("#preview-image").getAttribute("src");
  failMetadata = true;
  await page.evaluate(() => window.__glitchcraftReview.reloadEffectMetadata().catch(() => {}));
  await expect(page.locator("#effect-metadata-state")).toContainText(
    "current preview is preserved",
  );
  await expect(page.locator("#preview-image")).toHaveAttribute("src", previewUrl);
  failMetadata = false;
  await page.getByRole("button", {name: "Retry effect controls"}).click();
  await expect(page.locator("#effect-metadata-state")).toHaveText("8 effects ready");
  await expect(page.locator("#preview-image")).toHaveAttribute("src", previewUrl);
});

test("one resolver failure stays local and blocks only an enabled unresolved effect", async ({
  page,
}) => {
  await page.route("**/api/effects/resolve-basic", async (route) => {
    if (route.request().postDataJSON().effectType === "horizontal_glitch") {
      await route.fulfill({
        status: 503,
        contentType: "application/json",
        body: JSON.stringify({error: {message: "horizontal resolver unavailable"}}),
      });
    } else {
      await route.continue();
    }
  });
  await page.goto("/");
  await chooseVideo(page);
  await expect(page.locator("#effect-metadata-state")).toContainText("1 need attention");
  await page.getByRole("button", {name: "Edit Horizontal glitch"}).click();
  const glitch = page.locator(
    '.temporal-control[data-effect-id="legacy-horizontal-glitch"]',
  );
  await expect(glitch.locator("[data-basic-validation]")).toContainText(
    "Basic controls could not be resolved",
  );
  await expect(glitch.locator(".advanced-effect-controls")).toBeVisible();
  await expect(
    page.locator(
      '.temporal-control[data-effect-id="legacy-noise"] [data-basic-role="intensity"]',
    ),
  ).toBeEnabled();
  await page.getByRole("checkbox", {name: "Enable Horizontal glitch"}).check();
  await page.setInputFiles("#input_file", {
    name: "blocked.mp4",
    mimeType: "video/mp4",
    buffer: Buffer.from("video"),
  });
  await page.getByRole("button", {name: "Create video preview"}).click();
  await expect(page.locator("#image-notice")).toContainText(
    "Enabled effects must finish loading",
  );
});

test("selection is local, disabled effects remain selectable, and custom state persists", async ({
  page,
}) => {
  await page.goto("/");
  await chooseVideo(page);
  await expect(page.locator("#effect-metadata-state")).toHaveText("8 effects ready");
  const before = await page.evaluate(() => window.__glitchcraftReview.metrics());
  await page.getByRole("button", {name: "Edit Static"}).click();
  await expect(page.locator("#selected-effect-status")).toHaveText("Disabled");
  await page.getByRole("checkbox", {name: "Enable Static"}).check();
  const staticPanel = page.locator('.temporal-control[data-effect-id="legacy-static"]');
  await staticPanel.locator("summary").click();
  const start = staticPanel.locator('[data-temporal-role="start"]');
  await start.fill("1.25");
  await expect(staticPanel.locator("[data-basic-status]")).toContainText("customized");
  await page.getByRole("button", {name: "Edit Noise"}).click();
  await page.getByRole("button", {name: "Edit Static"}).click();
  await expect(start).toHaveValue("1.25");
  await expect(
    page.locator(
      '.effect-rail-item[data-effect-id="legacy-static"] [data-custom-status]',
    ),
  ).toHaveText("Custom");
  const after = await page.evaluate(() => window.__glitchcraftReview.metrics());
  expect(after.metadataRequests).toBe(before.metadataRequests);
  expect(after.resolverRequests).toBe(before.resolverRequests);
  const duplicateIds = await page.evaluate(() => {
    const ids = [...document.querySelectorAll("[id]")].map((element) => element.id);
    return ids.filter((id, index) => ids.indexOf(id) !== index);
  });
  expect(duplicateIds).toEqual([]);
  const hiddenFocusable = await page.evaluate(() =>
    [...document.querySelectorAll(".control-card[hidden]")].some((card) =>
      [...card.querySelectorAll("button, input, select, a[href]")].some(
        (control) => !control.closest("[inert]"),
      ),
    ),
  );
  expect(hiddenFocusable).toBe(false);
  await staticPanel.getByRole("button", {name: "Reset to Basic controls"}).click();
  await expect(start).toHaveValue("0");
  await expect(page.locator("#effect-inspector-heading")).toHaveText("Static");
});

test("stale resolver responses cannot overwrite the newest intensity", async ({page}) => {
  let newestResolvedIntensity = null;
  await page.route("**/api/effects/resolve-basic", async (route) => {
    const payload = route.request().postDataJSON();
    const response = await route.fetch();
    if (payload.effectType === "noise" && payload.intensity === 72) {
      newestResolvedIntensity = (await response.json()).resolved.intensity;
    }
    if (payload.effectType === "noise" && payload.intensity === 41) {
      await new Promise((resolve) => setTimeout(resolve, 350));
    }
    try {
      await route.fulfill({response});
    } catch {
      // The stale request is expected to be aborted.
    }
  });
  await page.goto("/");
  await chooseVideo(page);
  const number = page.locator(
    '.temporal-control[data-effect-id="legacy-noise"] [data-basic-role="intensity-number"]',
  );
  await number.fill("41");
  await page.waitForTimeout(220);
  await number.fill("72");
  await expect(number).toHaveValue("72");
  await expect.poll(() => newestResolvedIntensity).not.toBeNull();
  await expect(
    page.locator(
      '.temporal-control[data-effect-id="legacy-noise"] [data-temporal-role="intensity"]',
    ),
  ).toHaveValue(String(newestResolvedIntensity));
});

test("workspace geometry, slider affordance, performance, and accessibility stay bounded", async ({
  page,
}) => {
  await page.goto("/");
  await chooseVideo(page);
  await expect(page.locator("#effect-metadata-state")).toHaveText("8 effects ready");
  for (const viewport of [
    {width: 1440, height: 900},
    {width: 1280, height: 720},
    {width: 1024, height: 768},
    {width: 768, height: 1024},
    {width: 390, height: 844},
    {width: 360, height: 800},
  ]) {
    await page.setViewportSize(viewport);
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= document.documentElement.clientWidth,
      ),
      `horizontal overflow at ${viewport.width}x${viewport.height}`,
    ).toBe(true);
    if (viewport.width < 800) {
      for (const view of ["preview", "effects", "inspector", "render"]) {
        await page.getByRole("button", {name: new RegExp(`^${view}$`, "i")}).click();
        expect(
          await page.evaluate(
            () => document.documentElement.scrollWidth <= document.documentElement.clientWidth,
          ),
          `${view} overflow at ${viewport.width}`,
        ).toBe(true);
      }
    }
  }
  await page.setViewportSize({width: 1440, height: 900});
  const regionWidths = await page.evaluate(() => ({
    rail: document.querySelector(".effects-rail").getBoundingClientRect().width,
    inspector: document.querySelector(".effect-inspector").getBoundingClientRect().width,
  }));
  expect(regionWidths.rail).toBeGreaterThanOrEqual(230);
  expect(regionWidths.rail).toBeLessThanOrEqual(280);
  expect(regionWidths.inspector).toBeGreaterThanOrEqual(320);
  expect(regionWidths.inspector).toBeLessThanOrEqual(400);
  const slider = page.locator(".effect-intensity-slider:visible");
  const sliderBox = await slider.boundingBox();
  expect(sliderBox.width).toBeGreaterThanOrEqual(180);
  expect(sliderBox.height).toBeGreaterThanOrEqual(32);
  await expect(slider).toHaveAttribute("aria-valuetext", /intensity/);
  const metrics = await page.evaluate(() => window.__glitchcraftReview.metrics());
  expect(metrics.shellRenderMs).toBeLessThan(1500);
  expect(metrics.metadataToFirstInspectorMs).toBeLessThan(1500);
  expect(metrics.effectSelectionMs).toBeLessThan(100);
  expect(metrics.metadataRequests).toBe(1);
  expect(metrics.resolverRequests).toBe(8);
  const axe = await new AxeBuilder({page}).analyze();
  expect(
    axe.violations.filter((violation) =>
      ["serious", "critical"].includes(violation.impact),
    ),
  ).toEqual([]);
});
