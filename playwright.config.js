const {defineConfig, devices} = require("@playwright/test");

const pythonCommand =
  process.platform === "win32"
    ? ".venv\\Scripts\\python.exe app.py"
    : "python app.py";

module.exports = defineConfig({
  testDir: "tests/browser",
  outputDir: "test-results",
  timeout: 30_000,
  fullyParallel: false,
  reporter: [["list"], ["html", {open: "never", outputFolder: "playwright-report"}]],
  use: {
    baseURL: "http://127.0.0.1:5000",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  webServer: {
    command: pythonCommand,
    url: "http://127.0.0.1:5000",
    env: {
      ...process.env,
      GLITCHCRAFT_DATA_ROOT: "test-results/browser-data",
    },
    reuseExistingServer: false,
    timeout: 30_000,
  },
  projects: [
    {
      name: "chromium",
      use: {...devices["Desktop Chrome"]},
    },
  ],
});
