"""Exercise the real remote browser and FastAPI, without connecting to any camera."""
from pathlib import Path
import asyncio,requests
from playwright.async_api import async_playwright
import subprocess, imageio_ffmpeg as ff
base="http://127.0.0.1:7868"
for path in ["/reports/no.pdf","/stream.jpg"]:
    assert requests.get(base+path).status_code==404
assert requests.post(base+"/enhance",files={"file":("bad.jpg",b"bad")}).status_code==400
print("bad upload 400, unspecified camera and missing document 404")
a,b=sorted(Path("data/sim/Test/Low").glob("*.png"))[:2]
mp4=Path("results/demo-vp9.mp4")
subprocess.run([ff.get_ffmpeg_exe(),"-nostdin","-hide_banner","-loglevel","error","-y","-loop","1","-i",str(a),"-t","2","-r","5","-pix_fmt","yuv420p","-c:v","libvpx-vp9",str(mp4)],check=True)
async def test():
    async with async_playwright() as runtime:
        browser=await runtime.chromium.launch(headless=True)
        page=await browser.new_page()
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        await page.goto(base)
        await page.wait_for_selector(".viewer img",timeout=60000)
        await page.locator("select").select_option("Official")
        upload=page.locator('input[type=file]').first
        await upload.set_input_files([str(a),str(b)])
        await page.wait_for_function("document.querySelectorAll('article > a').length===2",timeout=60000)
        assert await page.locator("strong").inner_text()==b.name
        print("batch OK",a.name,b.name)
        await page.locator(".viewer").hover()
        assert await page.locator(".viewer div").is_visible()
        print("loupe OK")
        await upload.set_input_files(str(mp4))
        await page.wait_for_function('document.querySelector("strong").textContent.includes("1.01s") || document.body.innerText.includes("视频无法解码")',timeout=60000)
        print("video",await page.locator("strong").inner_text(),await page.locator("aside p").first.inner_text())
        assert '1.01s' in await page.locator('strong').inner_text()
        assert not errors,errors
        await browser.close()
asyncio.run(test())
