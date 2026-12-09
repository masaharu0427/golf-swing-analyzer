"""ブラウザー側で動く編集画面・送信画面のHTML。"""
import json

from core import VIDEO_FPS_FILTER

PINCH_ZOOM_JS = """
// Track touch pointers before the one-finger editing handlers see them.
function bindPinchZoom(canvas, getView, setView, cancelEdit, options = {}) {
    const touches = new Map();
    let pinching = false;
    let previous = null;
    const listener = {...options, capture: true};
    function pair() {
        const [a, b] = touches.values();
        return a && b ? {
            x: (a.x + b.x) / 2, y: (a.y + b.y) / 2,
            distance: Math.hypot(a.x - b.x, a.y - b.y),
        } : null;
    }
    function stop(event) {
        event.preventDefault();
        event.stopImmediatePropagation();
    }
    canvas.addEventListener("pointerdown", event => {
        if (event.pointerType !== "touch") return;
        touches.set(event.pointerId, {x: event.clientX, y: event.clientY});
        canvas.setPointerCapture(event.pointerId);
        if (touches.size < 2 && !pinching) return;
        if (!pinching) cancelEdit();
        pinching = true;
        previous = pair();
        stop(event);
    }, listener);
    canvas.addEventListener("pointermove", event => {
        if (!touches.has(event.pointerId)) return;
        touches.set(event.pointerId, {x: event.clientX, y: event.clientY});
        if (!pinching) return;
        const next = pair();
        if (next && previous?.distance >= 2 && next.distance >= 2) {
            const view = getView();
            const zoom = Math.max(1, Math.min(4, view.zoom * next.distance / previous.distance));
            const ratio = zoom / view.zoom;
            const box = canvas.getBoundingClientRect();
            const centerX = box.left + box.width / 2, centerY = box.top + box.height / 2;
            // Keep the image point under the moving midpoint.
            setView({
                zoom,
                x: view.x + next.x - centerX - (previous.x - centerX) * ratio,
                y: view.y + next.y - centerY - (previous.y - centerY) * ratio,
            });
        }
        previous = next;
        stop(event);
    }, listener);
    function end(event) {
        if (!touches.delete(event.pointerId) || !pinching) return;
        previous = pair();
        pinching = touches.size > 0;
        stop(event);
    }
    for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
        canvas.addEventListener(name, end, listener);
    }
}

function boundedZoomView(view, canvas, viewport) {
    const maxX = Math.max(0, (canvas.offsetWidth * view.zoom - viewport.clientWidth) / 2);
    const maxY = Math.max(0, (canvas.offsetHeight * view.zoom - viewport.clientHeight) / 2);
    return {
        zoom: view.zoom,
        x: Math.max(-maxX, Math.min(maxX, view.x)),
        y: Math.max(-maxY, Math.min(maxY, view.y)),
    };
}
"""


EDITOR_HTML = r"""
<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
*{box-sizing:border-box}
:root{color-scheme:dark;--canvas:#0b171b;--panel:#182a30;--control:#233c43;--edge:#39545c;--ink:#edf7f5;--quiet:#adc5c8;--mint:#68e5bd}
body{margin:0;background:#101c21;color:var(--ink);font-family:Arial,"Yu Gothic",Meiryo,sans-serif}
html,body{overscroll-behavior:none}#root{padding:1px 2px 5px}
canvas{-webkit-touch-callout:none;user-select:none;touch-action:none;cursor:grab;display:block;max-width:100%;max-height:min(120vw,560px);width:auto;height:auto}
button,select,input{font:inherit}
button,select{min-height:44px;background:var(--control);border:1px solid var(--edge);border-radius:8px;color:var(--ink);padding:4px 8px;cursor:pointer}
button:disabled{opacity:.5;cursor:default}
button:is(.active,[aria-pressed=true]){background:var(--mint);border-color:var(--mint);color:#102821;font-weight:bold}
button:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid var(--mint);outline-offset:1px}
#phases,.toolbar{display:grid;grid-template-columns:repeat(10,minmax(0,1fr));gap:5px;margin-bottom:8px}
#phases button{padding:0;font-size:14px;font-weight:bold}
.toolbar{grid-template-columns:repeat(6,minmax(0,1fr));margin:8px 0 5px}
.toolbar button{font-size:23px;padding:0}
.tool-options,.zoom-tools{display:flex;flex-wrap:wrap;gap:5px;align-items:center}
.tool-options button{min-width:44px;font-size:18px}
.tool-options label{display:flex;align-items:center;gap:2px;font-size:12px;min-height:44px}
input[type=color]{width:44px;height:44px;cursor:pointer;background:var(--control);border:1px solid var(--edge);border-radius:8px}
input[type=checkbox]{accent-color:var(--mint)}
.view{position:relative;background:var(--canvas);border:1px solid var(--edge);border-radius:12px;display:flex;justify-content:center;overflow:hidden}
.canvas-wrap{position:relative;display:inline-flex;max-width:100%}
.hint,#saved{font-size:12px;color:var(--quiet);margin:5px 2px 0}
.zoom-tools{justify-content:flex-end;margin-top:5px}
.zoom-tools button{min-height:36px;font-size:12px}
.frame-overlay{position:absolute;inset:7px 7px auto;z-index:2;padding:5px 7px;
    border:1px solid #4f666a;border-radius:9px;background:rgba(10,21,24,.91);touch-action:manipulation}
.frame-overlay.at-bottom{top:auto;bottom:7px}
.frame-meta,.frame-inputs{display:flex;align-items:center;gap:7px}
.frame-meta{justify-content:space-between;font-size:13px;font-variant-numeric:tabular-nums}
.frame-meta button{min-height:29px;padding:0 6px;font-size:12px}
.frame-inputs button{min-height:36px;min-width:36px;padding:0}
.frame-inputs input{flex:1;min-width:0;height:36px;margin:0;accent-color:var(--mint);cursor:pointer;touch-action:pan-y}
@media(max-width:620px){#phases{grid-template-columns:repeat(5,minmax(0,1fr))}}
</style></head><body><div id="root"><nav id="phases" aria-label="ポジション"><button data-phase="P1" aria-pressed="false">P1</button><button data-phase="P2" aria-pressed="false">P2</button><button data-phase="P3" aria-pressed="false">P3</button><button data-phase="P4" aria-pressed="false">P4</button><button data-phase="P5" aria-pressed="false">P5</button><button data-phase="P6" aria-pressed="false">P6</button><button data-phase="P7" aria-pressed="false">P7</button><button data-phase="P8" aria-pressed="false">P8</button><button data-phase="P9" aria-pressed="false">P9</button><button data-phase="P10" aria-pressed="false">P10</button></nav>
<div class="view" id="viewport"><div class="canvas-wrap"><canvas id="canvas" width="720" height="960" aria-label="管理線を直接ドラッグするプレビュー"></canvas><section id="frameOverlay" class="frame-overlay" aria-label="コマ調整">
<div class="frame-meta"><output id="frameCount" for="frameSlider">— / — コマ</output><button type="button" id="dockFrame" aria-label="コマ調整を下へ移動">下へ</button></div>
<div class="frame-inputs">
<button type="button" id="previousFrame" aria-label="前のコマ" disabled>◀</button>
<input type="range" id="frameSlider" min="0" max="0" value="0" aria-label="コマ番号" disabled>
<button type="button" id="nextFrame" aria-label="次のコマ" disabled>▶</button>
</div></section></div></div>
<div class="zoom-tools" aria-label="映像の拡大と移動">
<button id="zoomOut" aria-label="縮小">−</button><button id="zoomIn" aria-label="拡大">＋</button><button id="panView" aria-pressed="false">表示位置を移動</button><button id="zoomReset">全体表示</button>
</div>
<div class="toolbar"><button data-tool="move" class="active" aria-pressed="true" aria-label="線を動かす" title="線を動かす">✥</button><button data-tool="line" aria-pressed="false" aria-label="直線" title="直線">／</button><button data-tool="arrow" aria-pressed="false" aria-label="矢印線" title="矢印線">→</button><button data-tool="angle" aria-pressed="false" aria-label="角度線" title="角度線">∠</button><button data-tool="circle" aria-pressed="false" aria-label="円" title="円">○</button><button data-tool="free" aria-pressed="false" aria-label="手描き" title="手描き">∿</button></div><div class="tool-options"><input id="color" type="color" value="#ffff00" aria-label="手描きの色"><select id="width" aria-label="手描きの太さ"><option>2</option><option selected>3</option><option>4</option><option>5</option><option>6</option></select><select id="dash" aria-label="手描きの線種"><option value="solid">実線</option><option value="dashed">点線</option></select><label><input id="angle" type="checkbox" checked>角度</label><label><input id="bind" type="checkbox" checked>このPのみ</label><button id="undo" aria-label="戻す" title="戻す">↶</button><button id="clear" aria-label="描画を消去" title="描画を消去">⌫</button></div>
<p class="hint">2本指で拡大・縮小と表示位置の移動ができます。</p><p class="hint" id="angleHint" hidden></p><div id="saved" role="status">映像を読み込んでいます…</div></div><script>
const $=id=>document.getElementById(id),canvas=$('canvas'),ctx=canvas.getContext('2d');let args=null,scene=null,g=null,body=null,shapes=[],tool='move',drag=null,active=null,history=[],lastEvent=null,lastHeight=0;const img=new Image();const clamp=(v,a=0,b=1)=>Math.max(a,Math.min(b,v)),clone=x=>JSON.parse(JSON.stringify(x));let changedG=false,changedB=false,changedS=false,angleDraft=null;
const noteImage=new Image(),pelvisImage=new Image();
let notePosition=null,changedNote=false,pelvisPosition=null,changedPelvis=false;
function overlayPosition(kind){return kind==='pelvis'?pelvisPosition:notePosition;}
function setOverlayPosition(kind,value){if(kind==='pelvis')pelvisPosition=value;else notePosition=value;}
function setOverlayChanged(kind,value){if(kind==='pelvis')changedPelvis=value;else changedNote=value;}
function noteBounds(kind='note'){
    const image=kind==='pelvis'?pelvisImage:noteImage,position=overlayPosition(kind);
    const source=kind==='pelvis'?args.pelvis_image:args.note_image;
    if(!position||!source||!image.complete||!image.naturalWidth)return null;
    const width=image.naturalWidth,height=image.naturalHeight;
    const travelX=Math.max(0,canvas.width-width),travelY=Math.max(0,canvas.height-height);
    return {x:Math.round(travelX*position[0]),y:Math.round(travelY*position[1]),
        width,height,travelX,travelY};
}
function hitNote(p){
    // 腰の移動量は後に描くので、重なったときは手前の腰を優先してつかむ。
    for(const kind of ['pelvis','note']){
        const bounds=noteBounds(kind);
        if(!bounds)continue;
        const dx=p[0]*canvas.width-bounds.x,dy=p[1]*canvas.height-bounds.y;
        const rect=canvas.getBoundingClientRect();
        const slopX=8*canvas.width/rect.width,slopY=8*canvas.height/rect.height;
        if(dx< -slopX||dy< -slopY||dx>bounds.width+slopX||dy>bounds.height+slopY)continue;
        return {type:'note',kind,start:p,originalPosition:overlayPosition(kind)};
    }
    return null;
}
function moveNote(p,drag){
    const bounds=noteBounds(drag.kind);
    if(!bounds)return;
    const [originX,originY]=drag.originalPosition;
    const x=bounds.travelX?clamp(originX+(p[0]-drag.start[0])*canvas.width/bounds.travelX):originX;
    const y=bounds.travelY?clamp(originY+(p[1]-drag.start[1])*canvas.height/bounds.travelY):originY;
    const current=overlayPosition(drag.kind);
    if(x!==current[0]||y!==current[1])setOverlayChanged(drag.kind,true);
    setOverlayPosition(drag.kind,[x,y]);
}
function message(type,extra={}){window.parent.postMessage({isGolfMessage:true,type,...extra},'*');}
function height(){const h=Math.ceil($('root').getBoundingClientRect().height)+8;if(h!==lastHeight){lastHeight=h;message('golf:setFrameHeight',{height:h});}}
function visible(s){return s.target_p?s.target_p===args.phase:args.custom_visible!==false;}
function style(s){ctx.strokeStyle=s.color||'#ffff00';ctx.lineWidth=Math.max(1,(s.width||3)*canvas.height/1080);ctx.lineCap=s.dash==='dashed'?'butt':'round';ctx.lineJoin='round';const dash=Math.max(2,4*canvas.height/1080);ctx.setLineDash(s.dash==='dashed'?[dash,dash]:[]);}
function angleText(label,p,color){ctx.save();ctx.font=`bold ${Math.max(14,canvas.height*26/1080)}px sans-serif`;ctx.lineWidth=2;ctx.strokeStyle='#101c17';ctx.fillStyle=color;ctx.setLineDash([]);const x=clamp(p[0],0,.88)*canvas.width,y=clamp(p[1],.03,.97)*canvas.height;ctx.strokeText(label,x,y);ctx.fillText(label,x,y);ctx.restore();}
function geometry(item){const s=clone(item);if(s.id==='shaft'){const[a,b]=g.shaft;s.a=a;s.b=[a[0]+(b[0]-a[0])*2.2,a[1]+(b[1]-a[1])*2.2];s.label_pos=[a[0]+(b[0]-a[0])*.45+.014,a[1]+(b[1]-a[1])*.45+.015];}if(s.id==='hip'){s.a=[g.hip,g.top];s.b=[g.hip,g.bottom];}if(s.id==='vertical'){s.a=[g.vertical,g.top];s.b=[g.vertical,g.bottom];}if(s.id==='back_vertical'){s.a[0]=s.b[0]=g.back_vertical;}if(s.id==='ankles'){s.a=[g.ankles[s.part],g.top];s.b=[g.ankles[s.part],g.bottom];}if(s.sway_guide){
    const p=g[s.sway_guide+'_center']||s.anchor;
    s.center=[p[0]+s.offset[0],p[1]+s.offset[1]];
    s.radius=g[s.sway_guide+'_radius']||s.radius;
}if(s.id==='head_reference'){s.center=g.head;s.radius=g.radius;}if(s.id==='head'){const d=s.head_delta||[0,0];s.center=[g.head[0]+d[0],g.head[1]+d[1]];s.radius=g.radius;}if(body){if(s.id==='shoulders'){s.a=body.ls;s.b=body.rs;}if(s.id==='hip_right_knee'&&body.rk){s.a=body.hip;s.b=body.rk;}if(s.id==='right_leg_outer'&&args.phase==='P1'){s.a=body.right_ankle_outer;s.b=body.right_thigh_outer;}if(s.id==='tilt_zero'){s.a=body.hip;s.b=[body.hip[0],body.sh[1]];}if(s.id==='spine'||s.id==='tilt'){s.a=body.hip;s.b=body.sh;}}if(s.id==='shoulders'){const right=s.a[0]>=s.b[0]?s.a:s.b;s.label_pos=[right[0]+.025,right[1]-.01];}return s;}
function draw(s){
    const point=p=>[p[0]*canvas.width,p[1]*canvas.height];
    const segment=(a,b)=>{ctx.moveTo(...a);ctx.lineTo(...b);};
    let label=null,labelPosition=null;
    ctx.save();style(s);ctx.beginPath();
    if(s.type==='line'||s.type==='arrow'){
        const a=point(s.a),b=point(s.b);
        const dx=b[0]-a[0],dy=b[1]-a[1];
        segment(a,b);
        if(s.type==='arrow'){
            const direction=Math.atan2(dy,dx);
            const size=Math.min(Math.hypot(dx,dy)*.45,Math.max(9,4*s.width)*Math.max(.6,canvas.height/1080));
            ctx.stroke();ctx.setLineDash([]);ctx.beginPath();
            for(const offset of [-.5,.5]){
                segment(b,[b[0]-size*Math.cos(direction+offset),b[1]-size*Math.sin(direction+offset)]);
            }
        }else if(s.angle){
            label=Math.round(Math.atan2(Math.abs(dy),Math.abs(dx))*180/Math.PI);
            if(s.vertical){
                label=Math.round(Math.atan2(Math.abs(dx),Math.abs(dy))*180/Math.PI);
                if(dx*(s.target_dir??1)<0)label=-label;
            }
            labelPosition=s.label_pos||[(s.a[0]+s.b[0])/2+.014,(s.a[1]+s.b[1])/2-.01];
        }
    }else if(s.type==='angle'){
        const a=point(s.a),v=point(s.vertex),b=point(s.b);
        segment(v,a);segment(v,b);
        const ux=a[0]-v[0],uy=a[1]-v[1],vx=b[0]-v[0],vy=b[1]-v[1];
        if((ux||uy)&&(vx||vy)){
            label=Math.round(Math.atan2(Math.abs(ux*vy-uy*vx),ux*vx+uy*vy)*180/Math.PI);
            labelPosition=[s.vertex[0]+10/canvas.width,s.vertex[1]-10/canvas.height];
        }
    }else if(s.type==='circle'&&s.center){
        ctx.arc(...point(s.center),s.radius*canvas.width,0,Math.PI*2);
    }else if(s.type==='free'){
        s.points.forEach((p,i)=>i?ctx.lineTo(...point(p)):ctx.moveTo(...point(p)));
    }
    ctx.stroke();ctx.restore();
    if(label!==null)angleText(label+'°',labelPosition,s.color);
}
function handles(){const out=[],shown=id=>args.primitives.some(s=>s.id===id);const add=(p,type,key,extra={})=>{if(p)out.push({p,type,key,...extra});};if(shown('shaft'))g.shaft.forEach((p,i)=>add(p,'shaft',i,{color:i===0?'#58d6ef':'#e9f38a'}));if(shown('hip'))add([g.hip,(g.top+g.bottom)/2],'hip',null,{color:'#ffbf69'});
const swayGuide={pelvis_circle:'pelvis',right_knee_circle:'right_knee',left_knee_circle:'left_knee'}[args.active_line];
if(swayGuide){
    const circle=args.primitives.find(s=>s.id===args.active_line)
        || args.primitives.find(s=>s.sway_guide===swayGuide);
    if(circle){
        const s=geometry(circle);
        add(s.center,'swayCenter',swayGuide+'_center',{offset:s.offset,color:s.color});
        add([s.center[0]+s.radius,s.center[1]],'swayRadius',swayGuide+'_radius',
            {center:s.center,color:s.color});
    }
}if(args.active_line==='head'&&shown('head_reference')&&g.head){add(g.head,'head');add([g.head[0]+g.radius,g.head[1]],'radius');}if(args.active_line==='vertical'&&shown('vertical'))add([g.vertical,(g.top+g.bottom)/2],'vertical');if(args.active_line==='back_vertical'&&shown('back_vertical')){const s=args.primitives.find(p=>p.id==='back_vertical');add([g.back_vertical,(s.a[1]+s.b[1])/2],'back_vertical');}if(args.active_line==='ankles'&&shown('ankles'))g.ankles.forEach((x,i)=>add([x,(g.top+g.bottom)/2],'ankles',i));
if(body){if(['spine','tilt'].includes(args.active_line)&&shown(args.active_line)){
    add(body.sh,'body','sh');
    add(body.hip,'body','hip');
    const midpoint=body.sh.map((value,i)=>(value+body.hip[i])/2);
    add(midpoint,'torsoMove',null,{color:'#ffffff'});
}if(args.active_line==='shoulders'&&shown('shoulders')){add(body.ls,'body','ls');add(body.rs,'body','rs');}if(args.active_line==='hip_right_knee'&&shown('hip_right_knee')){add(body.hip,'body','hip');add(body.rk,'body','rk');}if(args.phase==='P1'&&args.active_line==='right_leg_outer'&&shown('right_leg_outer')){add(body.right_ankle_outer,'body','right_ankle_outer');add(body.right_thigh_outer,'body','right_thigh_outer');}}
shapes.forEach((s,i)=>{if(!visible(s))return;if(['line','arrow','angle'].includes(s.type)){add(s.a,'custom',i,{end:'a'});add(s.b,'custom',i,{end:'b'});if(s.type==='angle')add(s.vertex,'custom',i,{end:'vertex'});}if(s.type==='circle'){add(s.center,'custom',i,{end:'center'});add([s.center[0]+s.radius,s.center[1]],'custom',i,{end:'radius'});}if(s.type==='free'&&s.points.length)add(s.points[0],'custom',i,{end:'free'});});return out;}
function drawSportsbox(panels){
    if(!panels?.length)return;
    const size=Math.max(8,Math.min(Math.max(15,Math.round(canvas.height*.028)),Math.floor(canvas.width/17)));
    const margin=Math.max(6,Math.round(size*.65));
    const pad=Math.max(4,Math.round(size*.35)),stroke=Math.max(1,Math.round(size*.1));
    ctx.save();
    ctx.font=`bold ${size}px "Yu Gothic", Meiryo, sans-serif`;
    ctx.textAlign='right';
    ctx.textBaseline='alphabetic';
    ctx.setLineDash([]);
    ctx.lineJoin='round';
    ctx.lineWidth=2*stroke;
    ctx.strokeStyle='#000';
    let top=margin;
    for(const lines of panels){
        const metrics=lines.map(line=>ctx.measureText(line.map(([text])=>text).join('')));
        const ascent=Math.max(...metrics.map(m=>m.actualBoundingBoxAscent));
        const descent=Math.max(...metrics.map(m=>m.actualBoundingBoxDescent));
        const step=ascent+descent+2*stroke+2;
        const x=canvas.width-margin-pad-stroke-Math.max(...metrics.map(m=>m.actualBoundingBoxRight));
        const y=top+pad+stroke+ascent;
        const left=x-Math.max(...metrics.map(m=>m.actualBoundingBoxLeft))-stroke-pad;
        const bottom=y+descent+stroke+pad+(lines.length-1)*step;
        ctx.fillStyle='rgba(0,0,0,.65)';
        ctx.fillRect(left,top,canvas.width-margin-left,bottom-top);
        lines.forEach((line,i)=>{
            const baseline=y+i*step;
            let right=x;
            for(let j=line.length-1;j>=0;j--){
                const [text,color]=line[j];
                ctx.fillStyle=color;
                ctx.strokeText(text,right,baseline);
                ctx.fillText(text,right,baseline);
                right-=ctx.measureText(text).width;
            }
        });
        top=bottom+pad+1;
    }
    ctx.restore();
}
function render(){if(!args||!img.complete||!img.naturalWidth)return;ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(img,0,0,canvas.width,canvas.height);args.primitives.forEach(s=>draw(geometry(s)));shapes.filter(visible).forEach(draw);if(active)draw(active);if(angleDraft){
    const {a,vertex,color}=angleDraft;
    if(vertex)draw({...angleDraft,type:'line',b:vertex});
    ctx.save();ctx.fillStyle=color;
    for(const p of vertex?[a,vertex]:[a]){
        ctx.beginPath();ctx.arc(p[0]*canvas.width,p[1]*canvas.height,5,0,Math.PI*2);ctx.fill();
    }
    ctx.restore();
}if(tool==='move'){for(const h of handles()){ctx.save();ctx.setLineDash([]);ctx.fillStyle=h.color||'#e5f28b';ctx.strokeStyle='#163c30';ctx.lineWidth=2;ctx.beginPath();ctx.arc(h.p[0]*canvas.width,h.p[1]*canvas.height,Math.max(8,canvas.height*.012),0,Math.PI*2);ctx.fill();ctx.stroke();ctx.restore();}}drawSportsbox(args.sportsbox);
    const note=noteBounds();
    if(note)ctx.drawImage(noteImage,note.x,note.y);
    const pelvisBox=noteBounds('pelvis');
    if(pelvisBox)ctx.drawImage(pelvisImage,pelvisBox.x,pelvisBox.y);
    height();
}
function remember(){history.push(clone({g,body,shapes,notePosition,pelvisPosition}));if(history.length>25)history.shift();}
function emit(){if(!changedG&&!changedB&&!changedS&&!changedNote&&!changedPelvis)return;lastEvent=Date.now().toString(36)+'-'+Math.random().toString(36).slice(2);updatePhaseButtons();message('golf:setComponentValue',{dataType:'json',value:{scene,event_id:lastEvent,guides:changedG?g:null,body:changedB?body:null,shapes:changedS?shapes:null,note_position:changedNote?notePosition:null,pelvis_position:changedPelvis?pelvisPosition:null}});changedG=changedB=changedS=changedNote=changedPelvis=false;$('saved').textContent='変更を反映中…';}
function pos(e){const r=canvas.getBoundingClientRect();return[clamp((e.clientX-r.left)/r.width),clamp((e.clientY-r.top)/r.height)];}
function hit(p){const rect=canvas.getBoundingClientRect();const distances=handles().map(h=>({h,d:Math.hypot((h.p[0]-p[0])*rect.width,(h.p[1]-p[1])*rect.height)})).filter(v=>v.d<25).sort((a,b)=>a.d-b.d);if(distances.length)return distances[0].h;
const candidates=[];if(args.primitives.some(s=>s.id==='hip'))candidates.push({type:'hip',d:Math.abs(g.hip-p[0])*rect.width});if(args.primitives.some(s=>s.id==='shaft')){const[a,b]=g.shaft,dx=(b[0]-a[0])*2.2*rect.width,dy=(b[1]-a[1])*2.2*rect.height,x=(p[0]-a[0])*rect.width,y=(p[1]-a[1])*rect.height,t=clamp((x*dx+y*dy)/(dx*dx+dy*dy||1));candidates.push({type:'shaftMove',d:Math.hypot(x-dx*t,y-dy*t)});}return candidates.filter(v=>v.d<13).sort((a,b)=>a.d-b.d)[0]||null;}
function translate(pts,delta){const dx=clamp(delta[0],-Math.min(...pts.map(p=>p[0])),1-Math.max(...pts.map(p=>p[0]))),dy=clamp(delta[1],-Math.min(...pts.map(p=>p[1])),1-Math.max(...pts.map(p=>p[1])));return pts.map(p=>[p[0]+dx,p[1]+dy]);}
let activePointer=null, touchEdit=null;
function drawingStyle(){
    return {color:$('color').value,width:Number($('width').value),dash:$('dash').value,
        target_p:$('bind').checked?args.phase:null};
}
function angleHint(){
    const hint=$('angleHint');
    hint.hidden=tool!=='angle';
    hint.textContent=angleDraft?.vertex?'③ もう一方の端点をタップ':
        angleDraft?'② 角の頂点をタップ':'角度線 ① 最初の端点をタップ';
}
function addAnglePoint(p){
    if(!angleDraft){
        angleDraft={type:'angle',a:p,...drawingStyle()};
    }else if(!angleDraft.vertex){
        if(distance(angleDraft.a,p)>4)angleDraft.vertex=p;
    }else if(distance(angleDraft.vertex,p)>4){
        remember();
        shapes.push({...angleDraft,b:p});
        angleDraft=null;
        changedS=true;
    }
    angleHint();
}
function distance(a,b){
    return Math.hypot((a[0]-b[0])*canvas.width,(a[1]-b[1])*canvas.height);
}
canvas.addEventListener('pointerdown',e=>{
    if(!args||args.disabled||activePointer!==null||!e.isPrimary||e.button!==0)return;
    activePointer=e.pointerId;
    if(e.pointerType==='touch'){
        touchEdit={g:clone(g),body:clone(body),shapes:clone(shapes),notePosition:clone(notePosition),pelvisPosition:clone(pelvisPosition),history:history.slice()};
    }
    const p=pos(e);
    canvas.setPointerCapture(e.pointerId);
    if(panView){panStart=[e.clientX-viewX,e.clientY-viewY];e.preventDefault();return;}
    drag=hitNote(p);
    if(drag){
        canvas.style.cursor='grabbing';
        $('saved').textContent=drag.kind==='pelvis'?'腰の移動量を移動中…':'テキストを移動中…';
    }else if(tool==='move'){
        drag=hit(p);
        if(drag){remember();drag.last=p;$('saved').textContent='調整中…';}
    }else if(tool!=='angle'){
        const base=drawingStyle();
        if(tool==='line'||tool==='arrow')active={type:tool,a:p,b:[...p],angle:tool==='line'&&$('angle').checked,...base};
        if(tool==='circle')active={type:'circle',center:p,radius:.001,...base};
        if(tool==='free')active={type:'free',points:[p],...base};
    }
    e.preventDefault();
});
canvas.addEventListener('pointermove',e=>{if(e.pointerId!==activePointer)return;if(panStart){viewX=e.clientX-panStart[0];viewY=e.clientY-panStart[1];updateZoom();e.preventDefault();return;}if(!drag&&!active)return;const p=pos(e);if(drag){const d=drag;if(d.type==='note'){moveNote(p,d);}else if(d.type==='shaft'){g.shaft[d.key]=p;changedG=true;}else if(d.type==='shaftMove'){g.shaft=translate(g.shaft,[p[0]-d.last[0],p[1]-d.last[1]]);d.last=p;changedG=true;}else if(d.type==='hip'){g.hip=p[0];changedG=true;}else if(d.type==='vertical'||d.type==='back_vertical'){g[d.type]=p[0];changedG=true;}else if(d.type==='ankles'){g.ankles[d.key]=p[0];changedG=true;}else if(d.type==='torsoMove'){
    const delta=p.map((value,i)=>value-d.last[i]);
    const [hip,sh,ls,rs]=translate([body.hip,body.sh,body.ls,body.rs],delta);
    Object.assign(body,{hip,sh,ls,rs});
    d.last=p;
    changedB=true;
}else if(d.type==='swayCenter'){
    g[d.key]=p.map((value,i)=>clamp(value-d.offset[i]));
    changedG=true;
}else if(d.type==='swayRadius'){
    g[d.key]=clamp(Math.hypot((p[0]-d.center[0])*canvas.width,
        (p[1]-d.center[1])*canvas.height)/canvas.width,.01,.25);
    changedG=true;
}else if(d.type==='head'){g.head=p;changedG=true;}else if(d.type==='radius'){g.radius=clamp(Math.hypot((p[0]-g.head[0])*canvas.width,(p[1]-g.head[1])*canvas.height)/canvas.width,.01,.25);changedG=true;}else if(d.type==='body'){if(d.key==='sh'){const delta=[p[0]-body.sh[0],p[1]-body.sh[1]];body.ls=[clamp(body.ls[0]+delta[0]),clamp(body.ls[1]+delta[1])];body.rs=[clamp(body.rs[0]+delta[0]),clamp(body.rs[1]+delta[1])];}body[d.key]=p;if(['ls','rs'].includes(d.key))body.sh=[(body.ls[0]+body.rs[0])/2,(body.ls[1]+body.rs[1])/2];changedB=true;}else if(d.type==='custom'){const s=shapes[d.key];if(d.end==='radius')s.radius=clamp(Math.hypot((p[0]-s.center[0])*canvas.width,(p[1]-s.center[1])*canvas.height)/canvas.width,.003,2);else if(d.end==='free'){s.points=translate(s.points,[p[0]-d.last[0],p[1]-d.last[1]]);d.last=p;}else {
    const adjacent = s.type==='arrow' ? [d.end==='a'?s.b:s.a] :
        s.type!=='angle' ? [] : d.end==='vertex' ? [s.a,s.b] : [s.vertex];
    if(adjacent.some(point=>distance(point,p)<=4))return;
    s[d.end]=p;
}changedS=true;}}
if(active){if(active.type==='line'||active.type==='arrow')active.b=p;if(active.type==='circle')active.radius=Math.max(.001,Math.hypot((p[0]-active.center[0])*canvas.width,(p[1]-active.center[1])*canvas.height)/canvas.width);if(active.type==='free'&&active.points.length<5000)active.points.push(p);}render();e.preventDefault();});
function finishGesture(e){
    if(e.pointerId!==activePointer)return;
    activePointer=null;touchEdit=null;
    if(panStart){panStart=null;return;}
    if(drag?.type==='note'){
        const kind=drag.kind;
        let moved=false;
        if(e.type==='pointerup'){
            moveNote(pos(e),drag);
            moved=overlayPosition(kind).some((value,i)=>value!==drag.originalPosition[i]);
            if(moved){
                history.push({noteOnly:true,kind,position:drag.originalPosition});
                if(history.length>25)history.shift();
            }
        }else{
            setOverlayPosition(kind,drag.originalPosition);
        }
        setOverlayChanged(kind,moved);
        canvas.style.cursor='grab';
        if(!moved)$('saved').textContent='テキストをドラッグして移動できます';
    }else if(tool==='angle'&&e.type==='pointerup'){
        addAnglePoint(pos(e));
    }
    if(active){
        if(active.type==='arrow'&&e.type==='pointerup')active.b=pos(e);
        const valid=active.type==='free'?active.points.length>=2:
            active.type==='circle'?active.radius>.003:
            active.type==='arrow'?distance(active.a,active.b)>4:
            Math.hypot(active.a[0]-active.b[0],active.a[1]-active.b[1])>.005;
        if(valid&&(active.type!=='arrow'||e.type==='pointerup')){
            remember();
            shapes.push(active);
            changedS=true;
        }
        active=null;
    }
    drag=null;render();emit();
}
for(const name of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(name,finishGesture);
document.querySelectorAll('[data-tool]').forEach(b=>b.onclick=()=>{
    angleDraft=null;
    tool=b.dataset.tool;
    document.querySelectorAll('[data-tool]').forEach(x=>{x.classList.toggle('active',x===b);x.setAttribute('aria-pressed',String(x===b));});
    panView=false;updateZoom();
    angleHint();render();
});
$('undo').onclick=()=>{
    if(angleDraft){angleDraft=null;angleHint();render();return;}
    if(!history.length)return;
    const prev=history.pop();
    if(prev.noteOnly){
        const kind=prev.kind||'note';
        setOverlayPosition(kind,prev.position||prev.notePosition);
        setOverlayChanged(kind,!!(kind==='pelvis'?args.pelvis_image:args.note_image));
        render();emit();return;
    }
    g=prev.g;body=prev.body;shapes=prev.shapes;
    changedG=changedS=true;changedB=!!body;
    changedNote=!!args.note_image&&prev.notePosition?.some((value,i)=>value!==notePosition?.[i]);
    notePosition=prev.notePosition;
    if(prev.pelvisPosition!==undefined){
        changedPelvis=!!args.pelvis_image&&prev.pelvisPosition?.some((value,i)=>value!==pelvisPosition?.[i]);
        pelvisPosition=prev.pelvisPosition;
    }
    render();emit();
};
$('clear').onclick=()=>{
    angleDraft=null;angleHint();remember();shapes=shapes.filter(s=>!visible(s));changedS=true;render();emit();
};
const phaseButtons=[...document.querySelectorAll('[data-phase]')];
function updatePhaseButtons(){
    const waiting=!!(lastEvent&&args?.ack!==lastEvent);
    updateFrameControls(waiting);
    for(const button of phaseButtons){
        button.disabled=!args||args.disabled||waiting;
        button.setAttribute('aria-pressed',String(button.dataset.phase===args?.phase));
    }
}
for(const button of phaseButtons) button.onclick=()=>{
    if(!args||button.dataset.phase===args.phase)return;
    lastEvent=Date.now().toString(36)+'-'+Math.random().toString(36).slice(2);
    updatePhaseButtons();
    message('golf:setComponentValue',{dataType:'json',value:{scene,event_id:lastEvent,action:'select_phase',phase:button.dataset.phase}});
};
const frameSlider=$('frameSlider');
function showFrameCount(frame){
    $('frameCount').textContent=`${frame+1} / ${args.frame_count} コマ`;
    frameSlider.setAttribute('aria-valuetext', `${frame+1} コマ目 / 全 ${args.frame_count} コマ`);
}
function updateFrameControls(waiting){
    if(!args)return;
    const last=Math.max(0,args.frame_count-1), current=args.frame;
    const disabled=!!args.disabled||waiting;
    frameSlider.max=String(last);
    frameSlider.disabled=disabled||last===0;
    $('previousFrame').disabled=disabled||current<=0;
    $('nextFrame').disabled=disabled||current>=last;
    if(!waiting){
        frameSlider.value=String(current);
        showFrameCount(current);
    }
}
function selectFrame(frame){
    if(!args||args.disabled||(lastEvent&&args.ack!==lastEvent)||frame===args.frame)return;
    frameSlider.value=String(frame);
    showFrameCount(frame);
    lastEvent=Date.now().toString(36)+'-'+Math.random().toString(36).slice(2);
    updatePhaseButtons();
    message('golf:setComponentValue',{dataType:'json',value:{scene,event_id:lastEvent,action:'select_frame',frame}});
}
frameSlider.oninput=()=>showFrameCount(Number(frameSlider.value));
frameSlider.onchange=()=>selectFrame(Number(frameSlider.value));
$('previousFrame').onclick=()=>selectFrame(args.frame-1);
$('nextFrame').onclick=()=>selectFrame(args.frame+1);
$('dockFrame').onclick=()=>{
    const atBottom=$('frameOverlay').classList.toggle('at-bottom');
    $('dockFrame').textContent=atBottom?'上へ':'下へ';
    $('dockFrame').setAttribute('aria-label',atBottom?'コマ調整を上へ移動':'コマ調整を下へ移動');
};
let zoom=1, viewX=0, viewY=0, panView=false, panStart=null;
function updateZoom(){
    const view=boundedZoomView({zoom,x:viewX,y:viewY},canvas,$('viewport'));
    viewX=view.x;viewY=view.y;
    if(zoom===1){panView=false;viewX=viewY=0;}
    canvas.style.transform=`translate(${viewX}px,${viewY}px) scale(${zoom})`;
    $('panView').setAttribute('aria-pressed',String(panView));
    $('panView').disabled=zoom===1;
    $('zoomOut').disabled=zoom===1;
    $('zoomIn').disabled=zoom===4;
    $('zoomReset').disabled=zoom===1;
    canvas.style.cursor=panView?'move':tool==='move'?'grab':'crosshair';
}
$('zoomIn').onclick=()=>{zoom=Math.min(4,zoom+.5);updateZoom();};
$('zoomOut').onclick=()=>{zoom=Math.max(1,zoom-.5);updateZoom();};
$('zoomReset').onclick=()=>{zoom=1;updateZoom();};
$('panView').onclick=()=>{panView=!panView;updateZoom();};
__PINCH_ZOOM_JS__
bindPinchZoom(canvas,()=>({zoom,x:viewX,y:viewY}),view=>{
    zoom=view.zoom;viewX=view.x;viewY=view.y;updateZoom();
},()=>{
    if(touchEdit){
        ({g,body,shapes,notePosition,pelvisPosition,history}=touchEdit);
        touchEdit=null;
    }
    activePointer=null;
    drag=active=panStart=null;
    changedG=changedB=changedS=changedNote=changedPelvis=false;
    $('saved').textContent='丸・線をドラッグして調整';
    updateZoom();
    render();
});
new ResizeObserver(updateZoom).observe($('viewport'));
updatePhaseButtons();
let scrolledView=null;
function returnToEditor(id){
    if(!id||scrolledView===id)return;
    scrolledView=id;
    requestAnimationFrame(()=>{
        if(!window.frameElement)return;
        try{
            if(sessionStorage.getItem('golf-restored-view')===id)return;
            sessionStorage.setItem('golf-restored-view',id);
        }catch{}
        window.frameElement.scrollIntoView({block:'start'});
    });
}
img.onload=()=>{render();height();};noteImage.onload=render;pelvisImage.onload=render;window.addEventListener('message',e=>{if(e.source!==window.parent||e.data.type!=='golf:render')return;args=e.data.args;
updatePhaseButtons();returnToEditor(args.restore_view);const newScene=args.scene!==scene;scene=args.scene;g=clone(args.guides);body=clone(args.body);shapes=clone(args.shapes);notePosition=args.note_position;pelvisPosition=args.pelvis_position;
if(args.pelvis_image){
    const pelvisSrc='data:image/png;base64,'+args.pelvis_image;
    if(pelvisImage.src!==pelvisSrc)pelvisImage.src=pelvisSrc;
}
if(args.note_image){
    const noteSrc='data:image/png;base64,'+args.note_image;
    if(noteImage.src!==noteSrc)noteImage.src=noteSrc;
}if(newScene){history=[];angleDraft=null;tool='move';canvas.style.cursor='grab';angleHint();document.querySelectorAll('[data-tool]').forEach(b=>{b.classList.toggle('active',b.dataset.tool==='move');b.setAttribute('aria-pressed',String(b.dataset.tool==='move'));});}canvas.width=args.width;canvas.height=args.height;updateZoom();const src='data:image/jpeg;base64,'+args.image;if(img.src!==src)img.src=src;else render();$('saved').textContent=lastEvent&&args.ack===lastEvent?'変更を反映しました':'丸・線をドラッグして調整';height();});
new ResizeObserver(height).observe($('root'));window.addEventListener('resize',height);message('golf:componentReady',{apiVersion:1});height();
</script></body></html>
""".replace("__PINCH_ZOOM_JS__", PINCH_ZOOM_JS)


MOBILE_UPLOAD_HTML = r"""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
body{margin:0;font-family:Arial,'Yu Gothic',sans-serif;color:#eff7f6}*{box-sizing:border-box}.box{padding:12px;background:#172a30;border:1px solid #41616a;border-radius:8px}button{font:inherit;padding:12px;border:1px solid #41616a;border-radius:6px;background:#223a42;color:#eff7f6;cursor:pointer;margin:4px 4px 4px 0}button:disabled{opacity:.45;cursor:default}#send{background:#68e5bd;color:#102821}#name{margin:10px 0;overflow-wrap:anywhere;font-weight:bold}#status{font-size:14px;line-height:1.6;white-space:pre-wrap}progress{width:100%;height:18px;accent-color:#68e5bd}small{display:block;margin:8px 0;color:#bfd2d4;line-height:1.6}
</style><div class="box" id="root"><button id="choose">① ファイルから__MEDIA__を選ぶ</button><button id="gallery">__GALLERY__</button><input type="file" id="files" hidden><input type="file" id="videos" accept="__ACCEPT__" hidden><div id="name">__MEDIA__はまだ選ばれていません</div><button id="send" disabled>② __MEDIA__を送信</button><progress id="progress" value="0" max="100"></progress><div id="status" role="status">端末内に保存した__MEDIA__を選んでください（__LIMIT__MBまで）</div><small>__MEDIA__名が出たら「② __MEDIA__を送信」を押してください__AFTER_SEND__</small></div><script>
const $=id=>document.getElementById(id);let file=null,busy=false,args={},pending=null,picker=false;
__COMPRESS_JS__
function post(type,extra={}){window.parent.postMessage({isGolfMessage:true,type,...extra},'*');}
function height(){post('golf:setFrameHeight',{height:Math.ceil($('root').getBoundingClientRect().height)+8});}
function status(t){$('status').textContent=t;height();}
function controls(){for(const id of ['choose','gallery','files','videos'])$(id).disabled=busy;$('send').disabled=busy||!file;}
for(const [button,input] of [['choose','files'],['gallery','videos']]){$(button).onclick=()=>{picker=true;$(input).value='';$(input).click();};$(input).onchange=()=>{picker=false;const f=$(input).files[0];if(!f)return;file=f;$('name').textContent=f.name+'（'+(f.size/1048576).toFixed(1)+' MB）';$('progress').value=0;if(!f.size||f.size>__LIMIT__*1048576){file=null;status('空の__MEDIA__、または__LIMIT__MBを超える__MEDIA__です。別の__MEDIA__を選んでください。');}else status('__MEDIA__を選択しました。「② __MEDIA__を送信」を押してください。');controls();height();};}
window.addEventListener('focus',()=>{if(picker)setTimeout(()=>{if(picker){picker=false;status('__MEDIA__名がまだ返っていません。「① ファイルから__MEDIA__を選ぶ」で端末内の__MEDIA__を選んでください。');}},2000);});
function send(value,expected){return new Promise((resolve,reject)=>{let attempts=0;const transmit=()=>{post('golf:setComponentValue',{dataType:'json',value});};const timer=setInterval(()=>{if(++attempts>=3){clearInterval(timer);pending=null;reject(Error('応答がありません。アプリを開き直してから、もう一度送信してください。'));}else{status('接続を確認して再送しています…');transmit();}},15000);pending={id:value.id,expected,resolve:()=>{clearInterval(timer);pending=null;resolve();},reject:e=>{clearInterval(timer);pending=null;reject(Error(e));}};transmit();});}
function read(slice){return new Promise((resolve,reject)=>{const r=new FileReader();r.onload=()=>resolve(String(r.result).split(',')[1]);r.onerror=()=>reject(Error('この__MEDIA__を端末から読み出せません。端末内へ保存した__MEDIA__で試してください。'));r.readAsDataURL(slice);});}
$('send').onclick=async()=>{if(!file||busy)return;let chosen=file;const id=Date.now().toString(36)+'-'+Math.random().toString(36).slice(2);busy=true;controls();try{let originalHash=null;__BEFORE_UPLOAD__
status('送信を開始しています…');await send({kind:'begin',id,name:chosen.name,size:chosen.size,original_sha256:originalHash},0);let seq=0;for(let offset=0;offset<chosen.size;offset+=262144){const end=Math.min(chosen.size,offset+262144),data=await read(chosen.slice(offset,end));status('__MEDIA__を送信中… '+Math.floor(offset/chosen.size*100)+'%');await send({kind:'chunk',id,seq,data},seq+1);seq++;$('progress').value=Math.round(end/chosen.size*100);}status('受信完了__AFTER_SEND__');}catch(e){status(e.message);}finally{busy=false;controls();}};
window.addEventListener('message',e=>{if(e.source!==window.parent||e.data.type!=='golf:render')return;args=e.data.args||{};if(pending&&args.transfer_id===pending.id){if(args.error)pending.reject(args.error);else if(args.next_seq>=pending.expected)pending.resolve();}if(!file&&args.complete){$('name').textContent='受信済み：'+args.name;$('progress').value=100;status('受信完了__AFTER_SEND__');}height();});
new ResizeObserver(height).observe($('root'));post('golf:componentReady',{apiVersion:1});height();
</script></html>"""


COMPRESS_VIDEO_JS = """
let prepared = null;
function compressVideo(source, maxSide) {
    const workerCode = `
        self.onmessage = async ({data: {bytes, maxSide}}) => {
            try {
                const hash = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)),
                    byte => byte.toString(16).padStart(2, '0')).join('');
                const core = 'https://cdn.jsdelivr.net/npm/@ffmpeg/core@0.12.10/dist/umd/ffmpeg-core';
                importScripts(core + '.js');
                const wasmURL = core + '.wasm';
                const ffmpeg = await createFFmpegCore({
                    mainScriptUrlOrBlob: core + '.js#' + btoa(JSON.stringify({wasmURL})),
                });
                ffmpeg.FS.writeFile('input', new Uint8Array(bytes));
                const scale = "scale=w='min(" + maxSide + ",iw)':h='min(" + maxSide +
                    ",ih)':force_original_aspect_ratio=decrease:force_divisible_by=2";
                ffmpeg.setProgress(({progress}) => postMessage({progress}));
                const result = ffmpeg.exec('-loglevel', 'error', '-i', 'input', '-map', '0:v:0',
                    '-vf', scale + "," + __FPS_FILTER__, '-an', '-t', '61', '-c:v', 'libx264',
                    '-preset', 'ultrafast', '-crf', '25', '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart', '-threads', '1', 'output.mp4');
                if (result !== 0) throw new Error('変換に失敗しました。');
                const output = ffmpeg.FS.readFile('output.mp4');
                postMessage({output, hash}, [output.buffer]);
            } catch (error) {
                postMessage({error: String(error)});
            }
        };
    `;
    return new Promise(async (resolve, reject) => {
        let worker, url, timeout;
        function finish(callback, value) {
            clearTimeout(timeout);
            if (worker) worker.terminate();
            if (url) URL.revokeObjectURL(url);
            callback(value);
        }
        try {
            url = URL.createObjectURL(new Blob([workerCode], {type: 'text/javascript'}));
            worker = new Worker(url);
            timeout = setTimeout(() => finish(reject, Error('縮小に時間がかかっています。')), 180000);
            worker.onerror = () => finish(reject, Error('端末での縮小を開始できませんでした。'));
            worker.onmessage = ({data}) => {
                if (data.error) finish(reject, Error('端末で動画を縮小できませんでした。'));
                else if (data.output) finish(resolve, data);
                else if (Number.isFinite(data.progress)) {
                    status('端末で動画を縮小中… ' + Math.round(Math.max(0, Math.min(1, data.progress)) * 100) + '%');
                }
            };
            const bytes = await source.arrayBuffer();
            worker.postMessage({bytes, maxSide}, [bytes]);
        } catch (error) {
            finish(reject, error);
        }
    });
}
"""

COMPRESS_BEFORE_UPLOAD = r"""
const maxSide = args.max_side;
if (!prepared || prepared.source !== file || prepared.maxSide !== maxSide) {
    status('端末で動画を縮小しています… 初回は変換機能の読み込みに時間がかかります。');
    try {
        const {output, hash} = await compressVideo(file, maxSide);
        prepared = {source: file, maxSide, output, hash};
    } catch (error) {
        throw Error(error.message + ' 「通常」または「Android向け（分割送信）」をお試しください。');
    }
}
if (prepared.output.byteLength >= file.size) {
    throw Error('この動画はすでに軽いため、縮小版のほうが小さくなりませんでした。「通常」または「Android向け（分割送信）」をお選びください。');
}
chosen = new File([prepared.output], file.name.replace(/\.[^.]+$/, '') + '.mp4', {type: 'video/mp4'});
originalHash = prepared.hash;
$('name').textContent = file.name + '（' + (file.size / 1048576).toFixed(1) + ' MB → ' +
    (chosen.size / 1048576).toFixed(1) + ' MB）';
"""


def upload_html(kind: str, *, compress: bool = False, after_send: str | None = None) -> str:
    """Build the chunked upload picker (the same picker the earlier version used)."""
    image = kind == "image"
    limit = 15 if image else 200
    media = "画像" if image else "動画"
    send_hint = after_send or ("。下に読み取り結果が表示されます。" if image
                               else "。下の「動画を読み込んで解析」を押してください。")
    html = (MOBILE_UPLOAD_HTML.replace("__MEDIA__", media)
            .replace("__LIMIT__", str(limit))
            .replace("__GALLERY__", "写真から選ぶ" if image else "写真・動画から選ぶ")
            .replace("__ACCEPT__", "image/*" if image else "video/*")
            .replace("__AFTER_SEND__", send_hint)
            .replace("__COMPRESS_JS__", COMPRESS_VIDEO_JS.replace("__FPS_FILTER__", json.dumps(VIDEO_FPS_FILTER)) if compress else "")
            .replace("__BEFORE_UPLOAD__", COMPRESS_BEFORE_UPLOAD if compress else ""))
    if compress:
        html = html.replace("② 動画を送信", "② 縮小して送信")
    return html


# The rod picker runs in its own page and
# talks to the app with the same message protocol as the other embedded pages.
CALIBRATION_HTML = r"""<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
html,body{margin:0;background:#101c21;color:#eff7f6;font-family:Arial,"Yu Gothic",Meiryo,sans-serif;overscroll-behavior:none}
canvas {display: block; max-width: 100%; height: auto; cursor: crosshair; touch-action: none;}
.rod-viewport {width: fit-content; max-width: 100%; overflow: hidden;}
.rod-actions {display: flex; flex-wrap: wrap; gap: .5rem; margin-top: .5rem;}
button {font: inherit; color: inherit; background: transparent; border: 1px solid currentColor;
        border-radius: .5rem; padding: .35rem .75rem; min-height: 44px; cursor: pointer;}
button:disabled {opacity: .45; cursor: default;}
</style></head><body><div id="host">
<div class="rod-viewport"><canvas aria-label="基準棒の両端を指定する映像"></canvas></div>
<div class="rod-actions">
    <button type="button" id="rod-full-view">全体表示</button>
    <button type="button" id="rod-undo">↶ 元に戻す</button>
    <button type="button" id="rod-reset">2点を指定し直す</button>
</div></div><script>
__PINCH_ZOOM_JS__
const zoomViews = new WeakMap();
function calibrationPicker({parentElement, data, setTriggerValue}) {
    const canvas = parentElement.querySelector("canvas");
    const viewport = parentElement.querySelector(".rod-viewport");
    const fullView = parentElement.querySelector("#rod-full-view");
    const undo = parentElement.querySelector("#rod-undo");
    const reset = parentElement.querySelector("#rod-reset");
    const ctx = canvas.getContext("2d");
    const image = new Image();
    const listeners = new AbortController();
    const options = {signal: listeners.signal};
    let points = data.points;
    let pending = false;
    let gesture = null;
    canvas.width = data.width;
    canvas.height = data.height;
    canvas.style.width = Math.min(760, 620 * data.width / data.height) + "px";
    canvas.style.cursor = points.length === 2 ? "grab" : "crosshair";

    const initialView = {zoom: 1, x: 0, y: 0};
    const savedView = zoomViews.get(parentElement);
    let view = savedView?.scene === data.scene ? savedView.view : initialView;
    function updateView(next) {
        view = boundedZoomView(next, canvas, viewport);
        zoomViews.set(parentElement, {scene: data.scene, view});
        canvas.style.transform = `translate(${view.x}px,${view.y}px) scale(${view.zoom})`;
        fullView.disabled = view.zoom === 1;
        redraw();
    }
    fullView.addEventListener("click", () => updateView(initialView), options);
    bindPinchZoom(canvas, () => view, updateView, () => cancelDrag(), options);

    function redraw() {
        const {width, height} = canvas.getBoundingClientRect();
        if (!image.naturalWidth || !width || !height) return;
        ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
        ctx.save();
        // Make each handle the same size on screen, regardless of video resolution.
        ctx.scale(canvas.width / width, canvas.height / height);
        const pixelPoints = points.map(([x, y]) => [x * width, y * height]);
        if (pixelPoints.length === 2) {
            ctx.beginPath();
            ctx.moveTo(...pixelPoints[0]);
            ctx.lineTo(...pixelPoints[1]);
            ctx.strokeStyle = "#FFDB44";
            ctx.lineWidth = 2;
            ctx.stroke();
        }
        pixelPoints.forEach(([x, y], index) => {
            ctx.beginPath();
            ctx.arc(x, y, 9, 0, 2 * Math.PI);
            ctx.fillStyle = "#FFDB44";
            ctx.fill();
            ctx.lineWidth = 2;
            ctx.strokeStyle = "#151515";
            ctx.stroke();
            ctx.font = "bold 15px sans-serif";
            const labelX = x > width - 26 ? x - 22 : x + 12;
            const labelY = y < 20 ? y + 23 : y - 10;
            ctx.strokeText(String(index + 1), labelX, labelY);
            ctx.fillText(String(index + 1), labelX, labelY);
        });
        ctx.restore();
    }

    function send(action, nextPoints) {
        if (pending) return;
        pending = true;
        undo.disabled = reset.disabled = true;
        setTriggerValue("selection", {frame: data.frame, action, points: nextPoints});
    }

    function hitPoint(event, box) {
        const radius = event.pointerType === "mouse" ? 14 : 22;
        const distances = points.map(([x, y]) =>
            Math.hypot(event.clientX - box.left - x * box.width,
                       event.clientY - box.top - y * box.height));
        const nearest = Math.min(...distances);
        return nearest <= radius ? distances.indexOf(nearest) : -1;
    }

    const clamp = value => Math.max(0, Math.min(1, value));
    canvas.addEventListener("pointerdown", event => {
        if (!image.naturalWidth || pending || gesture || event.button !== 0) return;
        const box = canvas.getBoundingClientRect();
        const index = hitPoint(event, box);
        if (index < 0 && points.length === 2) return;
        gesture = {id: event.pointerId, index, startX: event.clientX, startY: event.clientY,
                   initial: points, moved: false};
        canvas.setPointerCapture(event.pointerId);
        if (index >= 0) canvas.style.cursor = "grabbing";
    }, options);

    function movePoint(event) {
        const box = canvas.getBoundingClientRect();
        const dx = event.clientX - gesture.startX;
        const dy = event.clientY - gesture.startY;
        gesture.moved ||= Math.hypot(dx, dy) >= 3;
        if (!gesture.moved || gesture.index < 0) return;
        points = gesture.initial.map(([x, y], index) => index === gesture.index
            ? [clamp(x + dx / box.width), clamp(y + dy / box.height)] : [x, y]);
        redraw();
    }

    canvas.addEventListener("pointermove", event => {
        if (gesture?.id === event.pointerId) movePoint(event);
    }, options);

    canvas.addEventListener("pointerup", event => {
        if (gesture?.id !== event.pointerId) return;
        movePoint(event);
        const {index, initial, moved} = gesture;
        gesture = null;
        canvas.style.cursor = points.length === 2 ? "grab" : "crosshair";
        if (index >= 0 && moved) {
            if (points[index].some((value, axis) => value !== initial[index][axis])) send("set", points);
        } else if (!moved && points.length < 2) {
            const box = canvas.getBoundingClientRect();
            const point = [clamp((event.clientX - box.left) / box.width),
                           clamp((event.clientY - box.top) / box.height)];
            if (points.length && Math.hypot((points[0][0] - point[0]) * box.width,
                                            (points[0][1] - point[1]) * box.height) < 3) return;
            points = [...points, point];
            redraw();
            send("set", points);
        }
    }, options);

    function cancelDrag(event) {
        if (!gesture || (event && gesture.id !== event.pointerId)) return;
        points = gesture.initial;
        gesture = null;
        canvas.style.cursor = points.length === 2 ? "grab" : "crosshair";
        redraw();
    }
    canvas.addEventListener("pointercancel", cancelDrag, options);
    canvas.addEventListener("lostpointercapture", cancelDrag, options);
    undo.disabled = !data.can_undo;
    reset.disabled = !points.length;
    undo.addEventListener("click", () => send("undo"), options);
    reset.addEventListener("click", () => send("reset"), options);

    const observer = new ResizeObserver(() => updateView(view));
    observer.observe(viewport);
    updateView(view);
    image.onload = redraw;
    image.src = data.image;
    return () => {
        observer.disconnect();
        listeners.abort();
        image.onload = null;
    };
}
const host = document.getElementById("host");
const post = (type, extra = {}) => window.parent.postMessage({isGolfMessage: true, type, ...extra}, "*");
let cleanup = null, lastHeight = 0;
function height() {
    const h = Math.ceil(host.getBoundingClientRect().height) + 4;
    if (h !== lastHeight) { lastHeight = h; post("golf:setFrameHeight", {height: h}); }
}
window.addEventListener("message", event => {
    if (event.source !== window.parent || event.data?.type !== "golf:render") return;
    if (cleanup) cleanup();
    cleanup = calibrationPicker({
        parentElement: host, data: event.data.args.data,
        setTriggerValue: (name, value) => post("golf:setComponentValue", {dataType: "json", value: {[name]: value}}),
    });
    height();
});
new ResizeObserver(height).observe(host);
post("golf:componentReady", {apiVersion: 1});
height();
</script></body></html>
""".replace("__PINCH_ZOOM_JS__", PINCH_ZOOM_JS)


# Parent-page side of the message protocol used by the embedded pages above.
BRIDGE_JS = r"""
<script>
window.StBridge = (() => {
  const args = {};
  const ready = new WeakSet();
  const frames = (key) => [...document.querySelectorAll(`iframe[data-st-key="${key}"]`)];
  function post(frame, key) {
    if (ready.has(frame) && args[key] !== undefined && frame.contentWindow)
      frame.contentWindow.postMessage({type: "golf:render", args: args[key]}, "*");
  }
  window.addEventListener("message", (event) => {
    const data = event.data;
    if (!data || !data.isGolfMessage) return;
    const frame = [...document.querySelectorAll("iframe[data-st-key]")].find((f) => f.contentWindow === event.source);
    if (!frame) return;
    const key = frame.dataset.stKey;
    if (data.type === "golf:componentReady") { ready.add(frame); post(frame, key); }
    else if (data.type === "golf:setFrameHeight") { frame.style.height = Math.max(0, data.height) + "px"; }
    else if (data.type === "golf:setComponentValue") { emitEvent("st_component", {key, value: data.value}); }
  });
  return {
    render(key, value) { args[key] = value; frames(key).forEach((frame) => post(frame, key)); },
    forget(key) { delete args[key]; },
  };
})();

// Page scrollbar that is easy to grab on touch screens.
(() => {
  function mount() {
    if (document.getElementById("golf-rail")) return;
    const rail = document.createElement("div");
    rail.id = "golf-rail"; rail.hidden = true; rail.tabIndex = 0;
    rail.setAttribute("role", "scrollbar"); rail.setAttribute("aria-label", "ページの縦スクロール");
    rail.setAttribute("aria-orientation", "vertical");
    rail.setAttribute("aria-valuemin", "0"); rail.setAttribute("aria-valuemax", "100");
    const thumb = document.createElement("div");
    thumb.id = "golf-thumb"; rail.appendChild(thumb); document.body.appendChild(rail);
    const page = document.scrollingElement;
    const touch = matchMedia("(pointer: coarse)");
    let maxScroll = 0, travel = 0, drag = null;
    const clamp = (v) => Math.max(0, Math.min(1, v));
    function sync() {
      maxScroll = Math.max(0, page.scrollHeight - page.clientHeight);
      rail.hidden = !touch.matches || maxScroll < 2;
      if (rail.hidden) return;
      const height = rail.clientHeight;
      const thumbHeight = Math.min(height, Math.max(44, height * page.clientHeight / page.scrollHeight));
      travel = height - thumbHeight;
      const fraction = clamp(page.scrollTop / maxScroll);
      thumb.style.height = thumbHeight + "px";
      thumb.style.top = fraction * travel + "px";
      rail.setAttribute("aria-valuenow", Math.round(fraction * 100));
    }
    function scrollAt(clientY) {
      if (!travel) return;
      const top = clientY - rail.getBoundingClientRect().top - drag.offset;
      page.scrollTop = maxScroll * clamp(top / travel);
      sync();
    }
    rail.addEventListener("pointerdown", (event) => {
      if (event.button !== 0 || drag || !travel) return;
      event.preventDefault();
      const box = thumb.getBoundingClientRect();
      const onThumb = event.clientY >= box.top && event.clientY <= box.bottom;
      drag = {id: event.pointerId, offset: onThumb ? event.clientY - box.top : box.height / 2};
      rail.setPointerCapture(event.pointerId);
      if (!onThumb) scrollAt(event.clientY);
    });
    rail.addEventListener("pointermove", (event) => { if (drag?.id === event.pointerId) scrollAt(event.clientY); });
    rail.addEventListener("lostpointercapture", (event) => { if (drag?.id === event.pointerId) drag = null; });
    rail.addEventListener("keydown", (event) => {
      const steps = {ArrowUp: -40, ArrowDown: 40, PageUp: -page.clientHeight,
                     PageDown: page.clientHeight, Home: -maxScroll, End: maxScroll};
      if (!Object.hasOwn(steps, event.key)) return;
      event.preventDefault();
      page.scrollTop += steps[event.key];
      sync();
    });
    document.addEventListener("scroll", sync, {capture: true});
    window.addEventListener("resize", sync);
    touch.addEventListener("change", sync);
    new ResizeObserver(sync).observe(document.body);
    sync();
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mount);
  else mount();
})();
</script>
"""

WORKSPACE_ID_JS = """
(() => {
    try {
        const key = 'golf-swing-edit-workspace';
        let id = sessionStorage.getItem(key);
        if (!/^[0-9a-f]{32}$/.test(id || '')) {
            id = Array.from(crypto.getRandomValues(new Uint8Array(16)),
                            byte => byte.toString(16).padStart(2, '0')).join('');
            sessionStorage.setItem(key, id);
        }
        return id;
    } catch { return null; }
})()
"""
