"""The page in a browser: every crop, keys, planes, answers kept over a reload, no request to the outside.

Works in $ANYZOOM_LABELS, with scripts/structures on PYTHONPATH."""

import os
from playwright.sync_api import sync_playwright

EXE = os.environ.get("CHROMIUM")
O = "agent/page/"
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=EXE)
    g = b.new_page(viewport=dict(width=1500, height=900))
    bad = []
    g.on("pageerror", lambda e: bad.append(str(e)))
    g.on("console", lambda m: bad.append(m.text) if m.type == "error" else None)
    g.on("request", lambda r: bad.append(r.url) if r.url.startswith("http") else None)
    g.goto("file://" + os.path.abspath(O + "labeling-agent-8-crops.html"))
    g.screenshot(path=O + "t_start.png")
    g.click("#start button.on")
    for i in range(8):
        g.click(f"#tabs button:nth-child({i + 1})")
        g.wait_for_timeout(1500)
        g.screenshot(path=O + f"t_{i + 1}.png")
    g.click("#tabs button:nth-child(4)")
    g.keyboard.press("ArrowDown")
    assert "middle" not in g.inner_text("#pl")
    g.keyboard.press("1")
    g.keyboard.press("2")
    assert g.inner_text("#count").startswith("2 of"), g.inner_text("#count")
    g.keyboard.press("4")
    g.fill(".item.cur input[type=text]", "test name")
    g.keyboard.press("Tab")
    g.mouse.move(400, 400)
    g.mouse.wheel(0, 100)
    g.keyboard.press("+")
    g.keyboard.press("f")
    n = 0
    for i in range(8):
        g.click(f"#tabs button:nth-child({i + 1})")
        for q in range(12):
            for e in range(g.locator(".ans").count()):
                if g.locator(".ans").nth(e).locator(".on").count() == 0:
                    g.locator(".ans").nth(e).locator("button").first.click()
                    break
            else:
                break
        if g.locator("#views button").count():
            g.locator("#views button").nth(1).click()
            [g.locator(".ans").nth(e).locator("button").nth(4).click() for e in range(g.locator(".ans").count())]
    g.reload()
    g.click("header [data-go=end]")
    t = g.input_value("#text")
    print(t[:600])
    assert "All answered" in t and "test name" in t
    g.set_viewport_size(dict(width=420, height=800))
    g.click("#tabs button:nth-child(3)")
    print("overflow on a phone", g.evaluate("document.documentElement.scrollWidth-innerWidth"))
    print("problems", bad)
    b.close()
