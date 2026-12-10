// Keep pinch zoom native and delegate navigation to the same controls as desktop.
const reader = '.public-reader,.deck-slide-nav';
const touchScreen = matchMedia('(pointer: coarse)');
const interactive = 'a,button,input,select,textarea,video[controls],[role="button"],[contenteditable="true"]';
let gesture;
const fingers = new Set();
document.addEventListener('pointerdown', event => {
  if (event.pointerType !== 'touch' || !touchScreen.matches) return;
  fingers.add(event.pointerId);
  if (fingers.size > 1) gesture = null;
  const stage = event.target.closest('#slide-container');
  if (!stage || event.target.closest(interactive + ',nav,.deck-slide-nav') || !stage.querySelector(reader)) return;
  event.stopPropagation();
  if (fingers.size === 1 && (window.visualViewport?.scale || 1) <= 1.01)
    gesture = { id:event.pointerId, x:event.clientX, y:event.clientY, time:event.timeStamp, stage };
}, true);
document.addEventListener('pointercancel', event => {
  fingers.delete(event.pointerId);
  gesture = null;
}, true);
document.addEventListener('pointerup', event => {
  fingers.delete(event.pointerId);
  if (!gesture || gesture.id !== event.pointerId) return;
  const { x, y, time, stage } = gesture;
  gesture = null;
  const dx = event.clientX - x, dy = event.clientY - y;
  const tap = Math.hypot(dx,dy) < 10 && event.timeStamp - time < 550;
  const swipe = Math.abs(dx) > 40 && Math.abs(dx) > 1.5 * Math.abs(dy);
  if (!tap && !swipe) return;
  const box = stage.getBoundingClientRect();
  const forward = swipe ? dx < 0 : x > box.left + box.width / 2;
  if (stage.querySelector('.public-reader')) {
    stage.querySelector(forward ? '.public-reader .advance' : '.public-reader .arrow:not(.advance)')?.click();
  } else {
    stage.querySelector(forward ? '[title="Go to next slide"]' : '[title="Go to previous slide"]')?.click();
  }
}, true);

// WebKit paints positioned HTML inside SVG foreignObject in the wrong coordinate
// system. Render the very same KaTeX markup in the surrounding HTML layer.
// The original stays mounted so Vue's measurements and updates still run.
if (/AppleWebKit/.test(navigator.userAgent) && !/(Chrome|Chromium|Android|Edg)\//.test(navigator.userAgent)) {
  document.documentElement.classList.add('webkit-reader');
  const planes = new Map();
  let dirty = true, frame = 0, active;
  function wake() { if (!frame) frame = requestAnimationFrame(update); }
  const observer = new MutationObserver(records => {
    let changed = false;
    for (const r of records) {
      const el = r.target.nodeType === 1 ? r.target : r.target.parentElement;
      if (!el || el.closest('.svg-html-plane') || r.attributeName === 'data-html-plane') continue;
      if (r.type === 'childList' && [...r.addedNodes, ...r.removedNodes].every(n => n.classList?.contains('svg-html-plane'))) continue;
      const fo = el.closest('foreignObject');
      if (fo && (fo !== el || r.type === 'childList')) {
        const entry = planes.get(fo);
        if (entry) entry.refresh = true;
      }
      if (r.type === 'childList' || (el.matches('.slidev-page') && r.attributeName === 'style')) dirty = true;
      changed = true;
    }
    if (changed) wake();
  });
  observer.observe(document.body,{subtree:true,attributes:true,childList:true,characterData:true});
  function update() {
    frame = 0;
    if (dirty) {
      dirty = false;
      active = [...document.querySelectorAll('#slideshow > .slidev-page')].find(p => p.getClientRects().length);
      const sources = new Set(active?.querySelectorAll('foreignObject') || []);
      for (const [fo, item] of planes) if (!sources.has(fo)) {
        fo.removeAttribute('data-html-plane'); item.box.remove();
        if (!item.layer.childElementCount) item.layer.remove();
        planes.delete(fo);
      }
      for (const fo of sources) if (!planes.has(fo)) {
        let svg=fo.ownerSVGElement;
        while (svg.ownerSVGElement) svg=svg.ownerSVGElement;
        let layer=svg.nextElementSibling;
        if (!layer?.classList.contains('svg-html-plane')) {
          layer=document.createElement('div'); layer.className='svg-html-plane';
          layer.setAttribute('aria-hidden','true'); svg.after(layer);
        }
        const box=document.createElement('div'); layer.append(box);
        fo.setAttribute('data-html-plane',''); planes.set(fo,{layer,box,refresh:true});
      }
    }
    if (!planes.size || !active) return;
    const slide=active.getBoundingClientRect(), scale=slide.width/active.offsetWidth;
    if (!scale) return;
    const opacity=new Map(),origins=new Map();
    function alpha(el) {
      if (el===active || !el) return 1;
      if (!opacity.has(el)) opacity.set(el,Number(getComputedStyle(el).opacity)*alpha(el.parentElement));
      return opacity.get(el);
    }
    for (const [fo,item] of planes) {
      const {box,layer}=item;
      const r=fo.getBoundingClientRect(), w=fo.width.baseVal.value,h=fo.height.baseVal.value;
      const a=r.width && r.height && alpha(fo);
      box.hidden=!a;
      if (!a) continue;
      if (item.refresh) {
        const style=getComputedStyle(fo);
        box.replaceChildren(...Array.from(fo.childNodes,n=>n.cloneNode(true)));
        box.className=fo.getAttribute('class') || '';
        for (const name of fo.getAttributeNames()) if (name.startsWith('data-v-')) box.setAttribute(name,'');
        box.style.font=style.font;
        box.style.color=style.color;
        box.style.overflow=style.overflow;
        item.refresh=false;
      }
      if (!origins.has(layer)) origins.set(layer,layer.getBoundingClientRect());
      const origin=origins.get(layer);
      box.style.width=w+'px'; box.style.height=h+'px'; box.style.opacity=a;
      box.style.transform='translate('+((r.left-origin.left)/scale)+'px,'+((r.top-origin.top)/scale)+'px) scale('+(r.width/w/scale)+','+(r.height/h/scale)+')';
    }
    // CSS and SVG animations can move labels without a DOM mutation.
    if (active.getAnimations({subtree:true}).some(a=>a.playState==='running')) wake();
  }
  addEventListener('resize',wake);
  document.fonts?.ready.then(wake);
  wake();
}
