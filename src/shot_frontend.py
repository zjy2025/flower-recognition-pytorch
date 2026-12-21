"""用 Playwright 打开真实前端，上传图片并推理，截取结果页面。"""
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def main():
    sample = ROOT / "dataset" / "samples" / "07_sunflowers_sunflowers_01.jpg"
    out = ROOT / "docs" / "figures" / "frontend.png"
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, headless=True)
        page = browser.new_page(viewport={"width": 1200, "height": 900}, device_scale_factor=1.5)
        page.goto("http://127.0.0.1:5000", wait_until="networkidle")
        page.wait_for_timeout(500)
        page.set_input_files("#file-input", str(sample))
        page.wait_for_timeout(300)
        page.click("#predict-btn")
        page.wait_for_selector("#result:not([hidden])", timeout=30000)
        page.wait_for_timeout(300)
        page.screenshot(path=str(out), full_page=True)
        browser.close()
    print(f"前端截图已保存: {out}")


if __name__ == "__main__":
    main()
