from pathlib import Path
import hashlib,sys
from playwright.sync_api import sync_playwright
import requests
D=Path(__file__).resolve().parent
public=['compare.html','paper-v2.pdf','design-v2.pdf','supplement.pdf','experiments.zip']
s=requests.Session()
s.trust_env=False
base='http://127.0.0.1:7868'
live='--live' in sys.argv
if live:
    reports=s.get(base+'/capabilities',timeout=10).json()['reports']
    assert set(reports)==set(public+['paper.pdf','design.pdf','source.zip'])
    for file in reports:
        r=s.get(base+'/reports/'+file,timeout=15)
        r.raise_for_status()
        p=D/'release'/file if file in public else D.parents[1]/'docs'/file
        assert hashlib.sha256(r.content).digest()==hashlib.sha256(p.read_bytes()).digest()
        print('HTTP OK',file,len(r.content))
    assert s.get(base+'/reports/unknown.pdf').status_code==404
with sync_playwright() as api:
    browser=api.chromium.launch(headless=True)
    page=browser.new_page(viewport={'width':1350,'height':900})
    errors=[]
    page.on('pageerror',lambda err:errors.append(str(err)))
    if live:
        page.goto(base+'/')
        page.wait_for_selector('.docs a[href="/reports/compare.html"]',timeout=20000)
        print('report links',page.locator('.docs a').count())
        assert page.locator('.docs a').count()==8
    page.goto(base+'/reports/compare.html' if live else (D/'release/compare.html').as_uri())
    page.wait_for_selector('#enh tbody tr',timeout=7000)
    assert page.locator('#enh tbody tr').count()==12
    assert '22.45196' in page.locator('#ref').inner_text()
    assert '0.8067' in page.locator('#det').inner_text()
    page.select_option('#rule','robust')
    assert '36 / 36' in page.locator('#ref').inner_text()
    page.select_option('#data','sim')
    for k in ['psnr','ssim','lpips','abs_bias']:
        page.select_option('#score',k)
        assert page.locator('#enh tbody tr').count()==12
    for mode,n in [('scale',3),('pipeline',5)]:
        page.select_option('#mode',mode)
        for subset in ['val','test','extra','M53','rest']:
            page.select_option('#split',subset)
            tab=page.locator('#det').inner_text()
            assert 'NaN' not in tab and 'undefined' not in tab and page.locator('#det tbody tr').count()==n
            if subset=='extra' and mode=='scale':
                assert '17.45%' in tab and '14.39' in tab and '632 / 2990' in tab
    for w in [390,1360]:
        page.set_viewport_size({'width':w,'height':850})
        assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth+1')
    assert not errors,errors
    print('DASHBOARD PASS')
    browser.close()
