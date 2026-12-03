"""Record the CorpusMR demo screencast (one continuous take, smooth zooms, captions, visible pointer).

Needs: pip install playwright imageio-ffmpeg; python -m playwright install chromium; the demo running at URL
(docker-compose.demo.yml or the API + built frontend); a short test clip as CLIP. The test upload is left in the
index under the recording browser's ID: delete it afterwards. Convert: ffmpeg -i cast/*.webm -c:v libx264 -crf 20
-pix_fmt yuv420p -movflags +faststart corpusmr_demo.mp4
"""
import shutil
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

HERE = Path(__file__).parent
OUT = HERE / "cast"
shutil.rmtree(OUT, ignore_errors=True); OUT.mkdir()
URL = "https://54-88-172-31.sslip.io/"
W, H = 1440, 900
CLIP = HERE / "charades_00607.mp4"

SETUP_JS = """
() => {
  const s = document.createElement('style');
  s.textContent = `
    #root { transform-origin: 0 0; transition: transform 1.1s cubic-bezier(.4,0,.2,1); will-change: transform; }
    #cm-cap { position: fixed; left: 50%; bottom: 28px; transform: translateX(-50%); max-width: 1100px;
      background: rgba(20,20,24,.86); color: #fff; font: 500 22px/1.35 system-ui, sans-serif; padding: 12px 22px;
      border-radius: 12px; z-index: 99999; opacity: 0; transition: opacity .45s; text-align: center; pointer-events: none; }
    #cm-cur { position: fixed; left: 0; top: 0; width: 22px; height: 22px; border-radius: 50%; z-index: 99998;
      background: rgba(225,80,50,.35); border: 2px solid rgba(225,80,50,.95); pointer-events: none;
      transform: translate(720px, 450px); transition: transform .7s cubic-bezier(.4,0,.2,1); }
    #cm-cur.click { box-shadow: 0 0 0 10px rgba(225,80,50,.25); }
    #cm-card { position: fixed; inset: 0; z-index: 100000; background: #faf9f7; display: flex; flex-direction: column;
      align-items: center; justify-content: center; font-family: system-ui, sans-serif; color: #1d1d1f;
      opacity: 0; transition: opacity .6s; pointer-events: none; text-align: center; }
    #cm-card h1 { font-size: 54px; margin: 0 0 14px; } #cm-card p { font-size: 24px; color: #555; margin: 4px 0; max-width: 1000px; }`;
  document.head.appendChild(s);
  for (const id of ['cm-cap', 'cm-cur', 'cm-card']) { const d = document.createElement('div'); d.id = id; document.body.appendChild(d); }
}"""


def setup(pg):
    if not pg.evaluate("() => !!document.getElementById('cm-cap')"):
        pg.evaluate(SETUP_JS)


def caption(pg, text, hold=0.0):
    pg.evaluate("t => { const c = document.getElementById('cm-cap'); c.textContent = t; c.style.opacity = t ? 1 : 0; }", text)
    time.sleep(hold)


def card(pg, title, lines, hold, fade_out=True):
    pg.evaluate("""([t, ls]) => { const c = document.getElementById('cm-card');
        c.innerHTML = '<h1>' + t + '</h1>' + ls.map(l => '<p>' + l + '</p>').join(''); c.style.opacity = 1; }""", [title, lines])
    time.sleep(hold)
    if fade_out:
        pg.evaluate("() => { document.getElementById('cm-card').style.opacity = 0; }")
        time.sleep(0.7)


def zoom(pg, loc=None, scale=1.0, pad=1.0):
    """Zoom the app so that `loc` is centred at `scale` (1.0 = zoom out)."""
    if loc is None or scale == 1.0:
        pg.evaluate("() => { document.getElementById('root').style.transform = 'none'; }")
        time.sleep(1.2); return
    pg.evaluate("() => { document.getElementById('root').style.transform = 'none'; }")
    time.sleep(0.05)
    b = loc.bounding_box()
    cx, cy = b["x"] + b["width"] / 2, b["y"] + b["height"] / 2
    tx = min(0, max(W - W * scale, W / 2 - cx * scale))
    ty = min(0, max(H - H * scale, H / 2 - cy * scale))
    pg.evaluate(f"() => {{ document.getElementById('root').style.transform = 'translate({tx}px,{ty}px) scale({scale})'; }}")
    time.sleep(1.2 * pad)


def point(pg, loc, click=True):
    b = loc.bounding_box()
    x, y = b["x"] + b["width"] / 2, b["y"] + b["height"] / 2
    pg.evaluate(f"() => {{ document.getElementById('cm-cur').style.transform = 'translate({x - 11}px,{y - 11}px)'; }}")
    time.sleep(0.8)
    if click:
        pg.evaluate("() => document.getElementById('cm-cur').classList.add('click')")
        loc.click()
        time.sleep(0.25)
        pg.evaluate("() => document.getElementById('cm-cur').classList.remove('click')")


def to_last_turn(pg):
    pg.evaluate("() => document.querySelectorAll('video').forEach(v => v.pause())")
    pg.mouse.move(800, 500)
    vis = "[...document.querySelectorAll('h2')].filter(h => h.offsetParent)"
    for _ in range(12):
        top = pg.evaluate(f"() => {{ const hs={vis}; return hs[hs.length-1].getBoundingClientRect().top; }}")
        if abs(top - 20) < 8:
            break
        pg.mouse.wheel(0, top - 20); time.sleep(0.4)


with sync_playwright() as p:
    b = p.chromium.launch()
    ctx = b.new_context(viewport={"width": W, "height": H}, record_video_dir=str(OUT), record_video_size={"width": W, "height": H})
    pg = ctx.new_page()
    t0 = time.time()
    pg.goto(URL); pg.wait_for_timeout(1500); setup(pg)

    # ---- title ----
    card(pg, "CorpusMR", ["Find a moment in your own video collection by describing it,",
                          "and narrow it down by saying what happened just before or after."], 5.5)

    # ---- landing ----
    caption(pg, "The public demo indexes 1,000 ActivityNet Captions videos (32 hours). No training, no annotations.", 5)

    # ---- upload ----
    caption(pg, "Upload a short video: it is cut into events, captioned by Gemini, embedded and indexed.")
    point(pg, pg.get_by_text("Upload", exact=True).first)
    time.sleep(1.2)
    pg.locator("input[type=file]").first.set_input_files(str(CLIP)); time.sleep(1.0)
    pg.get_by_text("Ingestion queue").first.evaluate("e => e.scrollIntoView({block: 'center'})"); time.sleep(0.5)
    zoom(pg, pg.get_by_text("Ingestion queue").first, 1.35)
    point(pg, pg.get_by_text("Upload & Ingest All").first)
    pg.wait_for_function("() => /ready to search/.test(document.body.innerText)", timeout=240_000)
    caption(pg, "Queued, ingested, indexed: now searchable, and only by the browser that uploaded it.", 3.5)
    zoom(pg)

    # ---- collection ----
    caption(pg, "")
    point(pg, pg.get_by_text("Corpus", exact=True).first)
    pg.wait_for_function("() => /indexed moments/i.test(document.body.innerText) && document.querySelectorAll('video').length > 4", timeout=120_000)
    time.sleep(1.0)
    caption(pg, "The collection: every indexed video, with its moments.")
    time.sleep(1.5)
    zoom(pg, pg.get_by_text("Every video VCMR has ingested").first, 1.3)
    time.sleep(3.0)
    zoom(pg)

    # ---- search 1: the system asks ----
    caption(pg, "Search by describing a moment in your own words.")
    point(pg, pg.get_by_text("New search").first)
    time.sleep(1.0)
    box = pg.locator("input:visible, textarea:visible").first
    point(pg, box)
    box.press_sequentially("A marching band goes down the road in parade style.", delay=55)
    time.sleep(0.4); box.press("Enter")
    caption(pg, "")
    pg.wait_for_function("() => /moments? found/.test(document.body.innerText)", timeout=180_000)
    time.sleep(1.5)
    cardloc = pg.get_by_text("Help me narrow it down").first
    pg.mouse.move(800, 500)
    cardbox = cardloc.locator("xpath=ancestor::div[contains(@style,'dashed')][1]")
    cardbox.evaluate("e => e.scrollIntoView({block: 'center'})"); time.sleep(1.0)
    caption(pg, "Two marching-band videos score almost the same (1.00 and 0.98), and the top one is the wrong video.")
    zoom(pg, cardbox, 1.35, pad=1.2)
    time.sleep(3.5)
    caption(pg, "So CorpusMR asks what happened just before or after the moment.")
    point(pg, pg.get_by_role("button", name="Just after"))
    ans = pg.get_by_label("What happened just after the moment")
    point(pg, ans)
    ans.press_sequentially("a group of people cross a crosswalk", delay=60)
    time.sleep(1.2)
    caption(pg, "It looks for the answer next to each candidate on its video's timeline, not in the candidate itself.", 3.5)
    zoom(pg)
    ans.press("Enter")
    caption(pg, "")
    pg.wait_for_function("() => (document.body.innerText.match(/moments? found/g) || []).length >= 2", timeout=180_000)
    time.sleep(2.5)
    to_last_turn(pg); time.sleep(0.8)
    caption(pg, "The intended video moves to rank 1 and its moment plays: 0:00-0:31, exactly the annotated span.")
    player = pg.locator("video:visible").last
    zoom(pg, player, 1.5)
    pg.evaluate("() => { const v=[...document.querySelectorAll('video')].filter(v=>v.offsetParent).pop(); if (v) v.play(); }")
    time.sleep(7)
    zoom(pg)

    # ---- search 2: confident but wrong -> the button ----
    caption(pg, "When the system is confident, the same question stays one click away.")
    point(pg, pg.get_by_text("New search").first); time.sleep(1.0)
    box = pg.locator("input:visible, textarea:visible").first
    point(pg, box)
    box.press_sequentially("The dogs are playing with a frisbee.", delay=55)
    time.sleep(0.3); box.press("Enter")
    pg.wait_for_function("() => /moments? found/.test(document.body.innerText)", timeout=180_000)
    time.sleep(1.5)
    btn = pg.get_by_text("Not this one? Narrow it down").first
    if btn.count():
        btn.evaluate("e => e.scrollIntoView({block: 'center'})"); time.sleep(0.8)
        zoom(pg, btn, 1.5)
        caption(pg, "Here the top result is confidently wrong. \"Not this one? Narrow it down\".")
        point(pg, btn); time.sleep(0.8)
        zoom(pg)
        pg.get_by_role("button", name="Just before").evaluate("e => e.scrollIntoView({block: 'center'})"); time.sleep(0.8)
        point(pg, pg.get_by_role("button", name="Just before"))
        ans = pg.get_by_label("What happened just before the moment")
        point(pg, ans)
        ans.press_sequentially("there are three dogs in the yard", delay=60)
        time.sleep(0.6); ans.press("Enter")
        caption(pg, "")
        pg.wait_for_function("() => (document.body.innerText.match(/moments? found/g) || []).length >= 2", timeout=180_000)
        time.sleep(2.5)
        to_last_turn(pg); time.sleep(0.6)
        caption(pg, "One answer, and the right event is found.")
        zoom(pg, pg.locator("video:visible").last, 1.4)
        pg.evaluate("() => { const v=[...document.querySelectorAll('video')].filter(v=>v.offsetParent).pop(); if (v) v.play(); }")
        time.sleep(9.5)  # the video opens with a title card; the dogs appear about 3 s in
        zoom(pg)
    else:
        print("note: the dogs query asked on its own this time; skipped the button segment")

    # ---- end ----
    caption(pg, "")
    card(pg, "CorpusMR", ["Open source and self-hostable (Docker); training-free; grows as you upload.",
                          "On 1,000 ActivityNet videos, one answer raises Recall@1 (IoU 0.5) from 7.9% to 14.2%.",
                          "Code and Docker package: github.com/sgakula/CorpusMR", "Live demo: 54-88-172-31.sslip.io"], 6.5, fade_out=False)
    guest = pg.evaluate("() => localStorage.getItem('vcmr_guest_id')")
    print("duration", round(time.time() - t0, 1), "s; guest", guest)
    ctx.close(); b.close()
print("video:", [str(x) for x in OUT.glob("*.webm")])
