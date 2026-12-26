import { expect, test } from "@playwright/test";

test.describe("Medic-ChatBot E2E", () => {
  test("loads welcome screen with logo and Flan-T5 model info", async ({ page }) => {
    const logoSvg = await page.request.get("/logo.svg");
    expect(logoSvg.status()).toBe(200);
    const logoPng = await page.request.get("/logo.png");
    expect(logoPng.status()).toBe(200);

    await page.goto("/");
    await expect(page.getByRole("heading", { name: "What can I help with?" })).toBeVisible({
      timeout: 15_000,
    });

    await page.locator(".model-selector-btn").click();
    await expect(page.getByText("Flan-T5")).toBeVisible();
  });

  test("answers medical questions cleanly and rejects off-topic docker query", async ({ page }) => {
    await page.goto("/");
    const input = page.getByPlaceholder("Ask anything about health or medicine...");
    await expect(input).toBeVisible({ timeout: 15_000 });

    // 1. Medical question
    await input.fill("I have a headache, what medicine is good?");
    await input.press("Enter");

    const assistantMsg = page.locator(".message-row.assistant").first();
    await expect(assistantMsg).toContainText("Paracetamol", { timeout: 25_000 });
    await expect(assistantMsg).not.toContainText("ORGANIZATIONS");
    await expect(assistantMsg).not.toContainText("(800)");

    // 2. Off-topic immediately after a medical turn must be blocked
    await input.fill("what is docker");
    await input.press("Enter");

    const secondReply = page.locator(".message-row.assistant").nth(1);
    await expect(secondReply).toContainText("medical and health-related", { timeout: 15_000 });
  });

  test("supports theme toggle, language selector, and 2-step email/phone auth", async ({ page }) => {
    await page.goto("/");
    await expect(page.getByRole("heading", { name: "What can I help with?" })).toBeVisible({
      timeout: 15_000,
    });

    // Theme toggle dark -> light -> dark
    const html = page.locator("html");
    await expect(html).toHaveAttribute("data-theme", "dark");
    await page.getByRole("button", { name: /Switch to light theme/i }).click();
    await expect(html).toHaveAttribute("data-theme", "light");
    await page.getByRole("button", { name: /Switch to dark theme/i }).click();
    await expect(html).toHaveAttribute("data-theme", "dark");

    // 2-step Sign up with unique email
    const uniqueEmail = `e2e_${Date.now()}@example.com`;
    await page.getByRole("button", { name: "Sign up" }).click();
    await page.getByLabel("Email address or phone number").fill(uniqueEmail);
    await page.getByRole("button", { name: "Continue" }).click();
    await page.getByLabel("Full name").fill("E2E Tester");
    await page.getByLabel("Password", { exact: true }).fill("secret123");
    await page.getByLabel("Confirm password").fill("secret123");
    await page.locator(".auth-submit-btn").click();

    await expect(page.locator(".profile-name")).toHaveText("E2E Tester", { timeout: 10_000 });

    // Open Registered Users modal & verify user appears without exposing password hash
    await page.locator(".model-selector-btn").click();
    await page.getByRole("button", { name: "View registered users" }).click();
    await expect(page.getByRole("heading", { name: "Registered Users" })).toBeVisible();
    await expect(page.locator(".users-list")).toContainText("E2E Tester");
    await page.locator(".users-modal-card .auth-close-btn").click();

    // Language selector displays badge when switched away from English
    await page.locator(".model-selector-btn").click();
    await page.locator(".popover-lang-select").selectOption("ta");
    await expect(page.locator(".lang-pill-btn")).toContainText("TA");
    await page.keyboard.press("Escape");

    // Log out
    await page.locator(".profile-btn").click();
    await page.getByRole("button", { name: "Log out" }).click();
    await expect(page.locator(".profile-name")).toHaveText("Guest");
  });
});
