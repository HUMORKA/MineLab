import asyncio
from playwright.async_api import async_playwright
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(headless=True)
        page=await b.new_page(viewport={"width":1360,"height":960})
        page.on("pageerror",lambda exc: print("PAGE",exc))
        await page.goto("http://127.0.0.1:7868/")
        await page.wait_for_selector(".viewer img",timeout=45000)
        await page.evaluate("document.fonts.ready")
        await page.locator("input[type=range]").fill("43")
        await page.locator("input[type=checkbox]").first.check()
        await page.locator(".primary").click()
        await page.wait_for_selector(".pair img",timeout=30000)
        await page.wait_for_timeout(400)
        print(await page.locator("article").inner_text())
        await page.screenshot(path="docs/screen.png",full_page=True)
        await page.set_viewport_size({"width":390,"height":860})
        print("mobile",await page.evaluate("document.body.scrollWidth"))
        await b.close()
asyncio.run(main())
