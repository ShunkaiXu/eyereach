#!/usr/bin/env python3
"""Fast, keyboard-first label review for the auto-labelled photos (browser UI).

    .venv/bin/python training/review.py                          # training/data/labeled  -> http://localhost:8431
    .venv/bin/python training/review.py --dir training/data/fresh # review the test photos too

Works on <dir>/images/*.jpg + <dir>/labels/*.txt (YOLO format) written by autolabel.py.
Every change is saved at once. The review state is kept in <dir>/review.json:
    accepted  -> used by prepare.py (and evaluate.py for test folders)
    rejected  -> image + label moved to <dir>/rejected/ (never used)

Keys
    Enter / A        accept this photo (boxes are right) and go to the next one to review
    E                accept as EMPTY (none of our objects: removes all boxes) - we want ~20 of these
    X                reject the photo (blurry, bad, useless) - it is moved out of the dataset
    drag             draw a new box, then press 1-5 for its class
    1-5              class of the selected box: 1 water_bottle 2 cup 3 phone 4 glasses 5 tissues
    Tab / Shift+Tab  select next / previous box          click a box = select it
    Backspace / D    delete the selected box
    Z                undo the last change on this photo
    <- / ->          previous / next photo                N  next photo not reviewed yet
"""
import argparse
import json
import re
import shutil
import sys
import time
import webbrowser
from pathlib import Path

from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, HERE, IMG_EXT  # noqa: E402

NAME_RE = re.compile(r"^[\w+\-][\w.+\-]*$")   # no slashes, no leading dot


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.img_dir, self.lbl_dir = self.root / "images", self.root / "labels"
        self.rej_dir = self.root / "rejected"
        self.review_path = self.root / "review.json"
        if not self.img_dir.is_dir():
            raise SystemExit(f"{self.img_dir} not found - run autolabel.py first.")
        self.lbl_dir.mkdir(exist_ok=True)
        (self.lbl_dir / "classes.txt").write_text("\n".join(CLASSES) + "\n")
        self.review = json.loads(self.review_path.read_text() or "{}") if self.review_path.exists() else {}

    def save_review(self):
        tmp = self.review_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.review, indent=1, sort_keys=True))
        tmp.replace(self.review_path)

    def images(self):
        return sorted(p for p in self.img_dir.iterdir() if p.suffix.lower() in IMG_EXT)

    def image_path(self, name):
        for p in (self.img_dir / f"{name}.jpg", *self.img_dir.glob(f"{name}.*")):
            if p.exists() and p.suffix.lower() in IMG_EXT:
                return p
        return None

    def read_boxes(self, name):
        txt = self.lbl_dir / f"{name}.txt"
        boxes = []
        if txt.exists():
            for line in txt.read_text().splitlines():
                parts = line.split()
                if len(parts) == 5:
                    try:
                        c = int(float(parts[0]))
                        vals = [float(v) for v in parts[1:]]
                    except ValueError:
                        continue
                    if 0 <= c < len(CLASSES):
                        boxes.append([c, *vals])
        return boxes

    def write_boxes(self, name, boxes):
        lines = []
        for b in boxes:
            c = int(b[0])
            cx, cy, w, h = (float(v) for v in b[1:5])
            # clip to the picture
            x1, y1 = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
            x2, y2 = min(1.0, cx + w / 2), min(1.0, cy + h / 2)
            if not 0 <= c < len(CLASSES) or x2 - x1 < 0.003 or y2 - y1 < 0.003:
                continue
            lines.append(f"{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
        txt = self.lbl_dir / f"{name}.txt"
        tmp = txt.with_suffix(".tmp")
        tmp.write_text("".join(l + "\n" for l in lines))
        tmp.replace(txt)
        return len(lines)

    def status(self, name):
        return self.review.get(name, {}).get("status", "todo")

    def set_status(self, name, st):
        if st == "todo":
            self.review.pop(name, None)
        else:
            self.review[name] = {"status": st, "t": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.save_review()

    def reject(self, name):
        self.rej_dir.mkdir(exist_ok=True)
        img = self.image_path(name)
        if img:
            shutil.move(str(img), self.rej_dir / img.name)
        txt = self.lbl_dir / f"{name}.txt"
        if txt.exists():
            shutil.move(str(txt), self.rej_dir / txt.name)
        self.set_status(name, "rejected")

    def restore(self, name):
        for p in list(self.rej_dir.glob(f"{name}.*")):
            dst = (self.img_dir if p.suffix.lower() in IMG_EXT else self.lbl_dir) / p.name
            shutil.move(str(p), dst)
        self.set_status(name, "todo")

    def summary(self):
        imgs = self.images()
        per_class = [0] * len(CLASSES)
        per_class_all = [0] * len(CLASSES)
        st_count = {"accepted": 0, "todo": 0, "empty": 0}
        for p in imgs:
            st = self.status(p.stem)
            boxes = self.read_boxes(p.stem)
            for b in boxes:
                per_class_all[b[0]] += 1
            if st == "accepted":
                st_count["accepted"] += 1
                st_count["empty"] += not boxes
                for b in boxes:
                    per_class[b[0]] += 1
            else:
                st_count["todo"] += 1
        rejected = sum(1 for v in self.review.values() if v.get("status") == "rejected")
        return {"total": len(imgs) + rejected, "accepted": st_count["accepted"], "todo": st_count["todo"],
                "empty": st_count["empty"], "rejected": rejected,
                "per_class": per_class, "per_class_all": per_class_all}


def make_app(store):
    app = web.Application()

    def check(name):
        if not name or not NAME_RE.match(name):
            raise web.HTTPBadRequest(text="bad name")
        return name

    async def index(_):
        html = PAGE.replace("__CLASSES__", json.dumps(CLASSES)).replace("__DIR__", str(store.root))
        return web.Response(text=html, content_type="text/html")

    async def state(_):
        items = [{"name": p.stem, "status": store.status(p.stem)} for p in store.images()]
        return web.json_response({"classes": CLASSES, "dir": str(store.root), "images": items,
                                  "summary": store.summary()})

    async def image(req):
        p = store.image_path(check(req.match_info["name"]))
        if p is None:
            raise web.HTTPNotFound()
        return web.FileResponse(p, headers={"Cache-Control": "max-age=60"})

    async def labels(req):
        name = check(req.match_info["name"])
        return web.json_response({"name": name, "boxes": store.read_boxes(name), "status": store.status(name)})

    async def save(req):
        d = await req.json()
        name = check(d.get("name"))
        if store.image_path(name) is None:
            raise web.HTTPNotFound(text="no such image")
        n = store.write_boxes(name, d.get("boxes") or [])
        if d.get("status") in ("accepted", "todo"):
            store.set_status(name, d["status"])
        return web.json_response({"ok": True, "boxes": n, "status": store.status(name), "summary": store.summary()})

    async def reject(req):
        d = await req.json()
        name = check(d.get("name"))
        store.reject(name)
        return web.json_response({"ok": True, "summary": store.summary()})

    async def restore(req):
        d = await req.json()
        name = check(d.get("name"))
        store.restore(name)
        return web.json_response({"ok": True, "summary": store.summary()})

    app.router.add_get("/", index)
    app.router.add_get("/api/state", state)
    app.router.add_get("/api/image/{name}", image)
    app.router.add_get("/api/labels/{name}", labels)
    app.router.add_post("/api/save", save)
    app.router.add_post("/api/reject", reject)
    app.router.add_post("/api/restore", restore)
    return app


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>EyeReach label review</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#f5f6f8;--card:#fff;--ink:#1f2933;--muted:#616e7c;--line:#e4e7eb;--accent:#2563eb;--ok:#16a34a;--bad:#dc2626}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;height:100vh;display:flex;flex-direction:column}
header{display:flex;align-items:center;gap:18px;padding:10px 18px;background:var(--card);border-bottom:1px solid var(--line)}
h1{font-size:17px;margin:0;font-weight:650;white-space:nowrap}
.prog{flex:1;min-width:120px}
.bar{height:8px;background:var(--line);border-radius:4px;overflow:hidden}
.bar>div{height:100%;background:var(--ok);width:0;transition:width .2s}
.prog small{color:var(--muted)}
.counts{display:flex;gap:6px;flex-wrap:wrap}
.chip{display:inline-flex;align-items:center;gap:5px;padding:3px 9px;border-radius:999px;background:var(--bg);border:1px solid var(--line);font-size:13px;white-space:nowrap}
.dot{width:10px;height:10px;border-radius:3px;display:inline-block}
.low{color:var(--bad);font-weight:600}
main{flex:1;display:flex;min-height:0}
#stage{flex:1;display:flex;align-items:center;justify-content:center;padding:14px;min-width:0;position:relative}
#wrap{position:relative;line-height:0;box-shadow:0 1px 4px rgba(0,0,0,.12);border-radius:6px;overflow:hidden;background:#000}
#img{display:block;max-width:100%;user-select:none;-webkit-user-drag:none}
#cv{position:absolute;inset:0;cursor:crosshair}
aside{width:300px;background:var(--card);border-left:1px solid var(--line);padding:14px;overflow:auto;display:flex;flex-direction:column;gap:14px}
.name{font-weight:600;word-break:break-all}
.badge{display:inline-block;padding:2px 8px;border-radius:5px;font-size:12px;font-weight:700;letter-spacing:.02em;text-transform:uppercase}
.b-todo{background:#fef3c7;color:#92400e}.b-accepted{background:#dcfce7;color:#166534}.b-rejected{background:#fee2e2;color:#991b1b}
.boxes{display:flex;flex-direction:column;gap:4px}
.boxrow{display:flex;align-items:center;gap:8px;padding:5px 8px;border-radius:6px;border:1px solid var(--line);cursor:pointer}
.boxrow.sel{border-color:var(--accent);background:#eff6ff}
.classes{display:grid;grid-template-columns:1fr;gap:4px}
.cbtn{display:flex;gap:8px;align-items:center;border:1px solid var(--line);background:var(--card);border-radius:6px;padding:6px 8px;font:inherit;cursor:pointer;text-align:left}
.cbtn kbd{margin-left:auto}
.cbtn.cur{border-color:var(--ink)}
kbd{font:12px ui-monospace,Menlo,monospace;background:var(--bg);border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:1px 5px}
.keys{font-size:13px;color:var(--muted);display:grid;grid-template-columns:auto 1fr;gap:4px 10px;align-items:center}
.btns{display:flex;gap:6px;flex-wrap:wrap}
.btn{border:1px solid var(--line);background:var(--card);padding:7px 11px;border-radius:7px;font:inherit;cursor:pointer}
.btn.primary{background:var(--ok);border-color:var(--ok);color:#fff;font-weight:600}
.btn.danger{color:var(--bad)}
#toast{position:fixed;left:50%;bottom:22px;transform:translateX(-50%);background:var(--ink);color:#fff;padding:8px 14px;border-radius:8px;opacity:0;transition:opacity .2s;pointer-events:none}
#hint{position:absolute;top:22px;left:50%;transform:translateX(-50%);background:rgba(31,41,51,.85);color:#fff;padding:6px 12px;border-radius:7px;font-size:14px;display:none}
.muted{color:var(--muted);font-size:13px}
</style></head><body>
<header>
  <h1>EyeReach label review</h1>
  <div class="prog"><div class="bar"><div id="barfill"></div></div><small id="progtext"></small></div>
  <div class="counts" id="counts"></div>
</header>
<main>
  <div id="stage"><div id="wrap"><img id="img" alt=""><canvas id="cv"></canvas></div><div id="hint">Now press 1&ndash;5 for the class</div></div>
  <aside>
    <div><div class="name" id="name">&nbsp;</div><div style="margin-top:4px"><span id="badge" class="badge"></span> <span class="muted" id="pos"></span></div></div>
    <div class="btns">
      <button class="btn primary" onclick="accept()">Accept <kbd>Enter</kbd></button>
      <button class="btn" onclick="acceptEmpty()">Empty <kbd>E</kbd></button>
      <button class="btn danger" onclick="reject()">Reject <kbd>X</kbd></button>
    </div>
    <div><div class="muted" style="margin-bottom:4px">Boxes on this photo</div><div class="boxes" id="boxes"></div></div>
    <div><div class="muted" style="margin-bottom:4px">Class of selected box (or of the next box you draw)</div><div class="classes" id="classes"></div></div>
    <div class="keys">
      <kbd>Enter</kbd><span>accept, next photo</span>
      <kbd>E</kbd><span>accept as empty (no objects)</span>
      <kbd>X</kbd><span>reject photo (bad / useless)</span>
      <kbd>drag</kbd><span>draw a box, then <kbd>1</kbd>&ndash;<kbd>5</kbd></span>
      <kbd>Tab</kbd><span>next box (<kbd>&#8679;</kbd><kbd>Tab</kbd> previous)</span>
      <kbd>&#9003;</kbd><span>delete box (also <kbd>D</kbd>)</span>
      <kbd>Z</kbd><span>undo</span>
      <kbd>&larr;</kbd><span>previous / <kbd>&rarr;</kbd> next photo</span>
      <kbd>N</kbd><span>next photo not reviewed yet</span>
    </div>
    <div class="muted" id="dir">__DIR__</div>
  </aside>
</main>
<div id="toast"></div>
<script>
const CLASSES = __CLASSES__;
const COLORS = ["#2563eb","#f59e0b","#db2777","#dc2626","#16a34a","#9333ea","#0d9488","#4f46e5","#0284c7","#a16207"];
let images=[], idx=0, boxes=[], sel=-1, status="todo", drawCls=0, history=[], lastRejected=null;
const img=document.getElementById("img"), cv=document.getElementById("cv"), ctx=cv.getContext("2d");

function toast(t){const e=document.getElementById("toast");e.textContent=t;e.style.opacity=1;clearTimeout(e._t);e._t=setTimeout(()=>e.style.opacity=0,1300);}
async function api(path, body){const r=await fetch(path,body?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)}:{});if(!r.ok)throw new Error(await r.text());return r.json();}

function summary(s){
  const done=s.accepted+s.rejected;
  document.getElementById("barfill").style.width=(s.total?100*done/s.total:0)+"%";
  document.getElementById("progtext").textContent=`${done} of ${s.total} reviewed · ${s.accepted} accepted (${s.empty} empty) · ${s.rejected} rejected · ${s.todo} to go`;
  document.getElementById("counts").innerHTML=CLASSES.map((c,i)=>`<span class="chip" title="boxes in accepted photos (all photos: ${s.per_class_all[i]})"><span class="dot" style="background:${COLORS[i]}"></span>${c.replace("_"," ")} <b class="${s.per_class[i]<40?'low':''}">${s.per_class[i]}</b></span>`).join("")
   +`<span class="chip" title="accepted photos with no objects (aim ~20)">empty <b class="${s.empty<20?'low':''}">${s.empty}</b></span>`;
}
async function loadState(){const s=await api("/api/state");images=s.images;summary(s.summary);return s;}

function fit(){
  const st=document.getElementById("stage");
  const maxW=st.clientWidth-28, maxH=st.clientHeight-28;
  if(!img.naturalWidth)return;
  const k=Math.min(maxW/img.naturalWidth,maxH/img.naturalHeight);
  img.style.width=Math.round(img.naturalWidth*k)+"px";img.style.height=Math.round(img.naturalHeight*k)+"px";
  cv.width=img.clientWidth*devicePixelRatio;cv.height=img.clientHeight*devicePixelRatio;
  cv.style.width=img.clientWidth+"px";cv.style.height=img.clientHeight+"px";draw();
}
window.addEventListener("resize",fit);
img.onload=fit;

let drag=null;
function draw(){
  const W=cv.width,H=cv.height,d=devicePixelRatio;ctx.clearRect(0,0,W,H);
  boxes.forEach((b,i)=>{
    const [c,cx,cy,w,h]=b, x=(cx-w/2)*W, y=(cy-h/2)*H, col=COLORS[c%COLORS.length], s=i===sel;
    ctx.lineWidth=(s?4:2.5)*d;ctx.strokeStyle=col;ctx.setLineDash(s?[]:[]);
    if(s){ctx.fillStyle=col+"22";ctx.fillRect(x,y,w*W,h*H);}
    ctx.strokeRect(x,y,w*W,h*H);
    const label=(s?"▶ ":"")+CLASSES[c];ctx.font=`${600} ${13*d}px -apple-system,sans-serif`;
    const tw=ctx.measureText(label).width+10*d, th=19*d, ly=y-th<0?y:y-th;
    ctx.fillStyle=col;ctx.fillRect(x-(s?2:1)*d,ly,tw,th);ctx.fillStyle="#fff";ctx.fillText(label,x+4*d,ly+14*d);
  });
  if(drag&&drag.moved){ctx.setLineDash([6*d,4*d]);ctx.lineWidth=2*d;ctx.strokeStyle="#fff";
    const [x1,y1,x2,y2]=drag.rect;ctx.strokeRect(x1*W,y1*H,(x2-x1)*W,(y2-y1)*H);ctx.setLineDash([]);}
  // side panel
  document.getElementById("boxes").innerHTML=boxes.length?boxes.map((b,i)=>`<div class="boxrow ${i===sel?'sel':''}" onclick="selectBox(${i})"><span class="dot" style="background:${COLORS[b[0]]}"></span>${CLASSES[b[0]]}<span class="muted" style="margin-left:auto">${Math.round(b[3]*100)}×${Math.round(b[4]*100)}%</span></div>`).join(""):'<span class="muted">No boxes (an empty photo is fine: press E)</span>';
  const cur=sel>=0?boxes[sel][0]:drawCls;
  document.getElementById("classes").innerHTML=CLASSES.map((c,i)=>`<button class="cbtn ${i===cur?'cur':''}" onclick="setClass(${i})"><span class="dot" style="background:${COLORS[i]}"></span>${c}<kbd>${i+1}</kbd></button>`).join("");
}
function selectBox(i){sel=i;draw();}

async function show(i){
  if(!images.length){document.getElementById("name").textContent="No images to review";img.removeAttribute("src");return;}
  idx=Math.max(0,Math.min(images.length-1,i));
  const it=images[idx];
  const d=await api("/api/labels/"+encodeURIComponent(it.name));
  boxes=d.boxes;status=d.status;it.status=status;sel=boxes.length?0:-1;history=[];
  img.src="/api/image/"+encodeURIComponent(it.name);
  document.getElementById("name").textContent=it.name;
  const bd=document.getElementById("badge");bd.textContent=status==="todo"?"to review":status;bd.className="badge b-"+status;
  document.getElementById("pos").textContent=`${idx+1} / ${images.length}`;
  document.getElementById("hint").style.display="none";
  draw();
  if(images[idx+1]){const p=new Image();p.src="/api/image/"+encodeURIComponent(images[idx+1].name);}
}
async function save(newStatus){
  const it=images[idx];if(!it)return;
  const r=await api("/api/save",{name:it.name,boxes,status:newStatus});
  if(newStatus){status=r.status;it.status=r.status;}
  summary(r.summary);
}
function changed(){draw();save().catch(e=>toast("Save failed: "+e.message));}
function remember(){history.push(JSON.stringify(boxes));if(history.length>50)history.shift();}
function nextTodo(from){for(let k=1;k<=images.length;k++){const j=(from+k)%images.length;if(images[j].status==="todo")return j;}return -1;}
async function advance(){const j=nextTodo(idx);if(j<0){toast("All photos reviewed - run training/run_all.sh");await show(Math.min(idx+1,images.length-1));}else await show(j);}

async function accept(){await save("accepted");toast(`Accepted (${boxes.length} box${boxes.length===1?"":"es"})`);await advance();}
async function acceptEmpty(){remember();boxes=[];sel=-1;await save("accepted");toast("Accepted as empty");await advance();}
async function reject(){
  const it=images[idx];if(!it)return;
  const r=await api("/api/reject",{name:it.name});lastRejected=it.name;summary(r.summary);
  images.splice(idx,1);toast("Rejected (Z on the next photo = undo)");
  if(!images.length)return show(0);
  const j=nextTodo(idx-1);await show(j<0?Math.min(idx,images.length-1):j);
}
function setClass(c){
  if(sel>=0){remember();boxes[sel][0]=c;drawCls=c;document.getElementById("hint").style.display="none";changed();}
  else{drawCls=c;draw();toast("Next box: "+CLASSES[c]);}
}
async function undo(){
  if(history.length){boxes=JSON.parse(history.pop());sel=Math.min(sel,boxes.length-1);changed();toast("Undone");return;}
  if(lastRejected){const n=lastRejected;lastRejected=null;await api("/api/restore",{name:n});await loadState();
    const j=images.findIndex(x=>x.name===n);await show(j);toast("Photo restored");}
}

// mouse: click selects a box, drag draws a new one
function pos(e){const r=cv.getBoundingClientRect();return [Math.min(1,Math.max(0,(e.clientX-r.left)/r.width)),Math.min(1,Math.max(0,(e.clientY-r.top)/r.height))];}
cv.addEventListener("mousedown",e=>{const [x,y]=pos(e);drag={x0:x,y0:y,rect:[x,y,x,y],moved:false};});
window.addEventListener("mousemove",e=>{if(!drag)return;const [x,y]=pos(e);
  drag.rect=[Math.min(drag.x0,x),Math.min(drag.y0,y),Math.max(drag.x0,x),Math.max(drag.y0,y)];
  const r=cv.getBoundingClientRect();if(Math.abs(x-drag.x0)*r.width>5||Math.abs(y-drag.y0)*r.height>5)drag.moved=true;draw();});
window.addEventListener("mouseup",e=>{if(!drag)return;const d=drag;drag=null;
  if(d.moved){const [x1,y1,x2,y2]=d.rect;if((x2-x1)>0.005&&(y2-y1)>0.005){remember();boxes.push([drawCls,(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1]);sel=boxes.length-1;
      document.getElementById("hint").style.display="block";changed();}else draw();return;}
  // click: pick the smallest box under the pointer
  let best=-1,area=9;boxes.forEach((b,i)=>{const [,cx,cy,w,h]=b;if(Math.abs(d.x0-cx)<=w/2&&Math.abs(d.y0-cy)<=h/2&&w*h<area){best=i;area=w*h;}});
  sel=best;draw();});

document.addEventListener("keydown",async e=>{
  if(e.metaKey||e.ctrlKey||e.altKey)return;
  const k=e.key;
  if(k==="Enter"||k==="a"||k==="A"){e.preventDefault();await accept();}
  else if(k==="x"||k==="X"){e.preventDefault();await reject();}
  else if(k==="e"||k==="E"){e.preventDefault();await acceptEmpty();}
  else if(k==="Backspace"||k==="Delete"||k==="d"||k==="D"){e.preventDefault();if(sel>=0){remember();boxes.splice(sel,1);sel=Math.min(sel,boxes.length-1);document.getElementById("hint").style.display="none";changed();}}
  else if(k>="1"&&k<=String(CLASSES.length)){e.preventDefault();setClass(+k-1);}
  else if(k==="Tab"){e.preventDefault();if(boxes.length){sel=e.shiftKey?(sel-1+boxes.length)%boxes.length:(sel+1)%boxes.length;draw();}}
  else if(k==="ArrowRight"){e.preventDefault();await show(idx+1);}
  else if(k==="ArrowLeft"){e.preventDefault();await show(idx-1);}
  else if(k==="n"||k==="N"){e.preventDefault();await advance();}
  else if(k==="z"||k==="Z"){e.preventDefault();await undo();}
  else if(k==="Escape"){sel=-1;draw();}
});

loadState().then(()=>{const j=images.findIndex(x=>x.status==="todo");show(j<0?0:j);});
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(HERE / "data" / "labeled"), help="folder with images/ + labels/")
    ap.add_argument("--port", type=int, default=8431)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true", help="don't open the browser")
    args = ap.parse_args()
    store = Store(args.dir)
    url = f"http://localhost:{args.port}"
    s = store.summary()
    print(f"Reviewing {store.root}: {s['total']} photos, {s['accepted']} accepted, {s['rejected']} rejected")
    print(f"Open {url}   (Ctrl+C to stop; every change is saved immediately)")
    if not args.no_browser:
        webbrowser.open(url)
    web.run_app(make_app(store), host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
