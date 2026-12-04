"""Local YOLO annotation reviewer. Run from the FruitScan AI project."""
from pathlib import Path
from math import isfinite
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / 'datasets/processed'
DRAFTS = ROOT / 'datasets/labels_draft'
REVIEWED = ROOT / 'datasets/labels_reviewed'
REVIEWED.mkdir(parents=True, exist_ok=True)
FILES = sorted(IMAGES.glob('*.jpg'))
NAMES = ['apple', 'banana', 'pear', 'orange']
app = FastAPI()


class Box(BaseModel):
    cls: int
    x: float
    y: float
    w: float
    h: float


class Review(BaseModel):
    boxes: list[Box]


def paths(i):
    if not 0 <= i < len(FILES):
        raise HTTPException(404, 'Image not found')
    photo = FILES[i]
    return photo, DRAFTS / (photo.stem + '.txt'), REVIEWED / (photo.stem + '.txt')


def read_boxes(path):
    if not path.exists():
        return []
    result = []
    for line in path.read_text().splitlines():
        if line.strip():
            c, x, y, w, h = line.split()
            result.append(dict(cls=int(c), x=float(x), y=float(y), w=float(w), h=float(h)))
    return result


def stats():
    counts = [0] * 4
    positive = negative = 0
    done = []
    for i, photo in enumerate(FILES):
        p = REVIEWED / (photo.stem + '.txt')
        if not p.exists():
            continue
        done.append(i)
        boxes = read_boxes(p)
        positive += bool(boxes)
        negative += not boxes
        for b in boxes:
            counts[b['cls']] += 1
    return dict(total=len(FILES), done=done, positive=positive, negative=negative, counts=counts)


@app.get('/api/stats')
def get_stats():
    return stats()


@app.get('/api/item/{i}')
def get_item(i: int):
    photo, draft, reviewed = paths(i)
    return dict(name=photo.name, reviewed=reviewed.exists(),
                boxes=read_boxes(reviewed if reviewed.exists() else draft))


@app.get('/image/{i}')
def image(i: int):
    return FileResponse(paths(i)[0], media_type='image/jpeg')


@app.post('/api/item/{i}')
def save_item(i: int, data: Review):
    _, _, dest = paths(i)
    lines = []
    for b in data.boxes:
        if (b.cls not in range(4) or not all(isfinite(v) for v in (b.x,b.y,b.w,b.h))
                or b.w <= 0 or b.h <= 0 or b.x-b.w/2 < -1e-6 or b.y-b.h/2 < -1e-6
                or b.x+b.w/2 > 1+1e-6 or b.y+b.h/2 > 1+1e-6):
            raise HTTPException(422, 'Invalid box')
        lines.append(f'{b.cls} {b.x:.8f} {b.y:.8f} {b.w:.8f} {b.h:.8f}')
    tmp = dest.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
    tmp.replace(dest)
    return stats()


HTML = r'''<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FruitScan — разметка</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#111827;color:#e5e7eb;font:15px system-ui,sans-serif}main{max-width:1450px;margin:auto;padding:12px}h2{margin:0 0 8px}button{background:#263449;color:#fff;border:1px solid #536278;padding:9px 13px;border-radius:6px;cursor:pointer;font:inherit}button.active{outline:2px solid white}button:disabled{opacity:.45;cursor:default}.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0}.save{background:#166534}.empty{background:#713f12}#canvas{display:block;max-width:100%;max-height:70vh;width:auto;height:auto;touch-action:none;cursor:crosshair;margin:auto;background:#030712}#stage{background:#030712;border:1px solid #374151;border-radius:8px;padding:4px}#status{color:#fbbf24;min-height:20px}#stats{font-size:14px;color:#cbd5e1}.hint{color:#9ca3af;font-size:13px}#objects{display:flex;gap:6px;flex-wrap:wrap;max-height:100px;overflow:auto}#objects button{padding:4px 8px;font-size:13px}
</style></head><body><main><h2>FruitScan — проверка разметки</h2><div id="stats"></div><div class="bar"><button id="prev">← Назад</button><strong id="name"></strong><button id="next">Далее →</button><button id="unreviewed">К непроверенному</button><span id="status"></span></div>
<div class="bar" id="classes"></div><div id="stage"><canvas id="canvas"></canvas></div><div class="bar"><button class="save" id="save">Сохранить + дальше (Enter)</button><button class="empty" id="empty">Нет фруктов (0)</button><button id="undo">Отменить (Z)</button><button id="clear">Удалить все рамки</button></div><div id="objects"></div><p class="hint">1–4 — класс. Зажми левую кнопку и протяни рамку. Правая кнопка внутри рамки — удалить. Кнопки объектов ниже фото — удалить конкретную рамку. ← / → — навигация. Несохранённые изменения при переходе требуют подтверждения.</p></main>
<script>
const $=id=>document.getElementById(id), names=['apple','banana','pear','orange'], colors=['#ff6464','#facc15','#84e64a','#fb923c'];
const canvas=$('canvas'), ctx=canvas.getContext('2d');
let s, i=0, cls=0, boxes=[], undo=[], pic=null, drag=null, dirty=false, busy=false, reviewed=false;
async function api(url, data){const r=await fetch(url,data===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});if(!r.ok)throw Error(await r.text());return r.json()}
function showStats(){ $('stats').textContent=`Проверено: ${s.done.length}/${s.total} | С фруктами: ${s.positive} | Без фруктов: ${s.negative} | `+names.map((n,k)=>`${n}: ${s.counts[k]}`).join(' · '); }
function status(){ $('status').textContent=dirty?'Не сохранено':reviewed?'Проверено':'Черновик'; }
function choose(k){cls=k;[...$('classes').children].forEach((el,j)=>el.classList.toggle('active',j===k))}
names.forEach((n,k)=>{let b=document.createElement('button');b.textContent=`${k+1} · ${n}`;b.style.borderColor=colors[k];b.onclick=()=>choose(k);$('classes').append(b)});choose(0);
function render(){if(!pic)return;let W=canvas.width,H=canvas.height;ctx.drawImage(pic,0,0,W,H);const scale=Math.max(W/canvas.clientWidth,1);ctx.lineWidth=2*scale;ctx.font=`${14*scale}px sans-serif`;
for(const b of boxes){let x=(b.x-b.w/2)*W,y=(b.y-b.h/2)*H;ctx.strokeStyle=colors[b.cls];ctx.strokeRect(x,y,b.w*W,b.h*H);let text=names[b.cls], tw=ctx.measureText(text).width+8*scale, th=18*scale, ty=Math.max(0,y-th);ctx.fillStyle=colors[b.cls];ctx.fillRect(x,ty,tw,th);ctx.fillStyle='#111827';ctx.fillText(text,x+4*scale,ty+13*scale)}
if(drag){ctx.strokeStyle=colors[cls];ctx.setLineDash([6*scale,4*scale]);ctx.strokeRect(drag.x*W,drag.y*H,(drag.u-drag.x)*W,(drag.v-drag.y)*H);ctx.setLineDash([])}}
function refreshObjects(){ $('objects').replaceChildren();boxes.forEach((b,k)=>{let el=document.createElement('button');el.textContent=`${k+1}. ${names[b.cls]} ×`;el.style.borderColor=colors[b.cls];el.onclick=()=>remove(k);$('objects').append(el)});render();status();}
function snapshot(){undo.push(boxes.map(b=>({...b})));dirty=true}
function remove(k){if(busy)return;snapshot();boxes.splice(k,1);refreshObjects()}
function revert(){if(busy||!undo.length)return;boxes=undo.pop();dirty=true;refreshObjects()}
function point(e){let r=canvas.getBoundingClientRect();return {x:Math.min(1,Math.max(0,(e.clientX-r.left)/r.width)),y:Math.min(1,Math.max(0,(e.clientY-r.top)/r.height))}}
canvas.onpointerdown=e=>{if(busy||!pic||e.button!==0)return;const p=point(e);drag={...p,u:p.x,v:p.y};canvas.setPointerCapture(e.pointerId)};
canvas.onpointermove=e=>{if(drag){let p=point(e);drag.u=p.x;drag.v=p.y;render()}};
canvas.onpointerup=e=>{if(!drag)return;let p=point(e),w=Math.abs(p.x-drag.x),h=Math.abs(p.y-drag.y);if(w*canvas.clientWidth>=4&&h*canvas.clientHeight>=4){snapshot();boxes.push({cls,x:(p.x+drag.x)/2,y:(p.y+drag.y)/2,w,h})}drag=null;refreshObjects()};
canvas.onpointercancel=()=>{drag=null;render()};
canvas.oncontextmenu=e=>{e.preventDefault();if(busy)return;let p=point(e),hits=boxes.map((b,k)=>({b,k})).filter(({b})=>Math.abs(p.x-b.x)<=b.w/2&&Math.abs(p.y-b.y)<=b.h/2).sort((a,b)=>a.b.w*a.b.h-b.b.w*b.b.h);if(hits.length)remove(hits[0].k)};
function controls(){document.querySelectorAll('button').forEach(b=>b.disabled=busy);$('prev').disabled=busy||i===0;$('next').disabled=busy||i>=s.total-1;}
async function load(n,force=false){if(busy||n<0||n>=s.total)return;if(dirty&&!force&&!confirm('Уйти без сохранения изменений?'))return;busy=true;controls();try{let d=await api('/api/item/'+n), im=new Image();im.src='/image/'+n;await im.decode();i=n;pic=im;canvas.width=im.naturalWidth;canvas.height=im.naturalHeight;boxes=d.boxes;reviewed=d.reviewed;dirty=false;undo=[];drag=null;$('name').textContent=`${i+1}/${s.total} · ${d.name}`;refreshObjects()}catch(e){alert(e.message)}finally{busy=false;controls()}}
function firstUnreviewed(){return Array.from({length:s.total},(_,k)=>k).find(k=>!s.done.includes(k))}
async function save(empty=false){if(busy||!pic)return;if(empty&&boxes.length&&!confirm('Удалить все рамки и подтвердить, что целевых фруктов нет?'))return;if(!empty&&!boxes.length&&!confirm('Подтвердить: на фото нет ни одного целевого фрукта?'))return;busy=true;controls();let ok=false;try{s=await api('/api/item/'+i,{boxes:empty?[]:boxes});if(empty)boxes=[];dirty=false;reviewed=true;showStats();refreshObjects();ok=true}catch(e){alert(e.message)}finally{busy=false;controls()}if(ok){let n=i+1<s.total?i+1:firstUnreviewed();if(n!==undefined)await load(n,true);else alert('Все фотографии проверены!')}}
$('prev').onclick=()=>load(i-1);$('next').onclick=()=>load(i+1);$('unreviewed').onclick=()=>{let n=firstUnreviewed();if(n!==undefined)load(n);else alert('Все фотографии проверены!')};$('save').onclick=()=>save();$('empty').onclick=()=>save(true);$('undo').onclick=revert;$('clear').onclick=()=>{if(boxes.length){snapshot();boxes=[];refreshObjects()}};
window.addEventListener('keydown',e=>{if(e.ctrlKey||e.altKey||e.metaKey||busy||e.repeat)return;if(['Enter','ArrowLeft','ArrowRight','0','1','2','3','4','z','Z','я','Я'].includes(e.key))e.preventDefault();if(/^[1-4]$/.test(e.key))choose(Number(e.key)-1);else if(e.key==='Enter')save();else if(e.key==='0')save(true);else if(e.key==='ArrowLeft')load(i-1);else if(e.key==='ArrowRight')load(i+1);else if(['z','Z','я','Я'].includes(e.key))revert()});
window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue=''}});
window.addEventListener('resize',render);
(async()=>{try{s=await api('/api/stats');showStats();if(s.total)await load(firstUnreviewed()??0);else $('status').textContent='Нет JPEG в datasets/processed'}catch(e){alert(e.message)}})();
</script></body></html>'''


@app.get('/', response_class=HTMLResponse)
def index():
    return HTML


if __name__ == '__main__':
    if not FILES:
        raise SystemExit(f'No JPEG images in {IMAGES}')
    uvicorn.run(app, host='127.0.0.1', port=8765)
