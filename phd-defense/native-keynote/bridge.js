/* Adapter around Apple's exported controller. No timing, artwork or renderer is replaced. */
(() => {
  let controller
  const report = () => {
    if (!controller?.script) return
    parent.postMessage({type:'keynote-state', state:controller.state, scene:controller.currentSceneIndex}, location.origin)
  }
  Object.defineProperty(window,'__nativeKeynote',{
    configurable:true,
    get:()=>controller,
    set(value){
      controller=value
      const change=value.changeState
      value.changeState=function(state){const result=change.call(this,state);requestAnimationFrame(report);return result}
    },
  })
  // The containing Slidev page owns keyboard, pointer and touch navigation.
  window.focus=()=>{}
  addEventListener('keydown',event=>{
    if(['ArrowRight','ArrowLeft',' ','PageDown','PageUp'].includes(event.key)) {
      event.preventDefault();event.stopImmediatePropagation()
      parent.postMessage({type:'keynote-navigation',key:event.key},location.origin)
    }
  },true)
  addEventListener('message',event=>{
    if(event.source!==parent||event.origin!==location.origin||event.data?.type!=='keynote-play')return
    const scene=event.data.scene
    if(!controller?.script||!Number.isInteger(scene)||scene<0||scene>=controller.script.numScenes-1)return
    if(!['IdleAtInitialState','IdleAtFinalState'].includes(controller.state))return
    controller.jumpToScene(scene,true)
  })
  addEventListener('load',()=>{
    const style=document.createElement('style')
    style.textContent='html,body{background:white!important}#slideshowNavigator,#slideNumberControl,#slideNumberDisplay,#helpPlacard{display:none!important}'
    document.head.appendChild(style)
  })
})()
