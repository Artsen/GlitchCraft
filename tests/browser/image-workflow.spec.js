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
