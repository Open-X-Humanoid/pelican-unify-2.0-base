'use strict';
function setupReport(t, motion) {
  const all = (selector, root=document) => Array.from(root.querySelectorAll(selector));
  const get = (selector, root=document) => root.querySelector(selector);
  const comparison = get('dialog.comparison');
  const figure = get('.lightbox');
  const updateLabels = [];
  const figures = {
    2: ['Model architecture','模型架构'],
    3: ['Examples from the pretraining corpus','预训练数据样本'],
    4: ['Data curation pipeline','数据筛选流程'],
    5: ['Progressive training curriculum','渐进式训练流程'],
    6: ['Short and structured prompts','简短指令与结构化指令'],
    7: ['Object selection with and without PGT','使用 PGT 前后的物体选择'],
    9: ['Supervised fine-tuning','监督微调'],
    10: ['Reinforcement learning','强化学习'],
    11: ['Rigid and deformable objects','刚性与柔性物体']
  };
  const zoomImage=get('.zoom-scroll img');
  for(const button of all('[data-figure]')){
    const id=button.dataset.figure;
    button.addEventListener('click',()=>{
      const title=t('Figure ','图 ')+id+' · '+t(...figures[id]);
      get('h3',figure).textContent=title;
      zoomImage.alt=title;
      zoomImage.src='media/figure-'+id+'.webp';
      zoomImage.classList.remove('zoom');
      figure.showModal();
      zoomImage.parentElement.scrollTo(0,0);
    });
  }
  function zoom(x,y) {
    zoomImage.classList.toggle('zoom');
    const box=zoomImage.parentElement;
    box.scrollTo(zoomImage.width*x-box.clientWidth/2,zoomImage.height*y-box.clientHeight/2);
  }
  zoomImage.addEventListener('click',e=>{
    const rect=zoomImage.getBoundingClientRect();
    zoom((e.clientX-rect.left)/rect.width,(e.clientY-rect.top)/rect.height);
  });
  zoomImage.addEventListener('keydown',e=>{
    if(e.key==='Enter'||e.key===' '){e.preventDefault();zoom(.5,.5)}
  });

  // Only the visible examples run. The user's pause state survives scrolling and dialogs.
  const players=new Map();
  const observer=new IntersectionObserver(entries=>{
    entries.forEach(e=>{
      const player=players.get(e.target);
      player.visible=e.isIntersecting && e.intersectionRatio>.07;
      player.sync();
    });
  },{threshold:[0,.08,.3]});
  const syncAll=()=>players.forEach(player=>player.sync());
  const watcher=new MutationObserver(syncAll);
  all('dialog').forEach(dialog=>watcher.observe(dialog,{attributes:true,attributeFilter:['open']}));
  document.addEventListener('visibilitychange',syncAll);
  motion.addEventListener('change',()=>players.forEach(p=>p.hold(motion.matches)));

  function playback(root,button,run,label) {
    let held=motion.matches, playing=false;
    const refresh=()=>{
      const name=(held?t('Play','播放'):t('Pause','暂停'))+(label?' · '+label():'');
      button.setAttribute('aria-label',name);
      button.title=name;
      root.classList.toggle('held',held);
      get('use',button).setAttribute('href',held?'#i-Play':'#i-Pause');
    };
    const player={
      visible:false,
      sync(){
        const modal=get('dialog[open]');
        const on=!held && !document.hidden && !root.closest("[hidden]") && (modal?modal.contains(root):player.visible);
        if(on!==playing) {playing=on;run(on)}
      },
      hold(state){held=state;refresh();player.sync()},
      play(){player.hold(false)},
      toggle(){player.hold(!held)},
      get playing(){return playing}
    };
    button.addEventListener('click',player.toggle);
    players.set(root,player);
    observer.observe(root);
    updateLabels.push(refresh);
    return player;
  }
  function requestPlay(v,player){
    v.muted=true;
    v.play().catch(err=>{
      if(err.name!=='AbortError' && player.playing)player.hold(true);
    });
  }
  for(const button of all('.sample')){
    const video=get('video',button);
    const player=playback(button,button,on=>{
      if(on)requestPlay(video,player);else video.pause();
    },()=>t(button.dataset.en,button.dataset.cn));
  }

  // These are reported keyframes. Playback time is for inspection, not model latency.
  function sequence(root,steps,paint) {
    const list=get('.frame-ticks',root), out=get('output',root);
    let index=0, elapsed=0, previous=0, loop=0;
    const ticks=steps.map((step,i)=>{
      const button=document.createElement('button');
      button.type='button';
      button.addEventListener('click',()=>select(i,true));
      list.append(button);
      return button;
    });
    function render(){
      ticks.forEach((btn,i)=>{
        const text=t(...steps[i].label);
        btn.setAttribute('aria-label',text);
        btn.title=text;
        btn.setAttribute('aria-pressed',String(i===index));
        btn.classList.toggle('past',i<index);
      });
      paint(index,steps[index],out);
      root.style.setProperty('--progress',(elapsed/steps[index].duration*100)+'%');
    }
    function select(i,manual){
      index=(i+steps.length)%steps.length;
      elapsed=0;
      if(manual)player.hold(true);
      render();
    }
    function step(now){
      if(!player.playing)return;
      if(previous)elapsed+=Math.min(now-previous,200);
      previous=now;
      if(elapsed>=steps[index].duration)select(index+1);
      root.style.setProperty('--progress',Math.min(100,elapsed/steps[index].duration*100)+'%');
      loop=requestAnimationFrame(step);
    }
    const player=playback(root,get('.toggle',root),on=>{
      cancelAnimationFrame(loop);previous=0;
      if(on)loop=requestAnimationFrame(step);
    });
    list.addEventListener('keydown',e=>{
      const n={ArrowLeft:index-1,ArrowRight:index+1,Home:0,End:steps.length-1}[e.key];
      if(n===undefined)return;
      e.preventDefault();select(n,true);ticks[index].focus({preventScroll:true});
    });
    updateLabels.push(render);
    return {player};
  }
  // A single media clock drives the controls and the illustrated pipeline.
  // Cue points pace the explanation and do not measure model runtime.
  const method=get('.architecture'), walk=get('.walkthrough',method);
  const stages=all('[data-stage]',method), cues=[0,2.05,4.25];
  let phase=-1;
  const walkthrough=videoTimeline(walk, seconds=>{
    const active=cues.findLastIndex(start=>seconds>=start);
    if(active===phase)return;
    phase=active;
    method.dataset.phase=String(phase);
    stages.forEach((button,k)=>button.setAttribute('aria-pressed',String(k===phase)));
  });
  expandable(walk,walkthrough,get('dialog.movie'));
  function jumpStage(i){
    walkthrough.seek(cues[i]);
    if(!motion.matches)walkthrough.player.play();
    const top=get('.site-header').offsetHeight;
    const flow=get('.method-grid',method);
    if(flow.getBoundingClientRect().top<top) {
      (flow.offsetHeight>innerHeight-top-40?walk:flow).scrollIntoView({block:'start'});
    }
  }
  stages.forEach((stage,i)=>{
    stage.addEventListener('click',()=>jumpStage(i));
    stage.addEventListener('keydown',e=>{
      if(!['ArrowLeft','ArrowRight'].includes(e.key))return;
      e.preventDefault();
      const k=(i+(e.key==='ArrowRight'?1:2))%3;
      stages[k].focus({preventScroll:true});jumpStage(k);
    });
  });

  // Keep direct case links working while playing only the selected pair.
  const tabs=all('.case-tabs [role=tab]');
  const panels=tabs.map(tab=>document.getElementById(tab.getAttribute('aria-controls')));
  let active=0;
  function selectCase(next,{focus=false,save=true}={}){
    active=(next+tabs.length)%tabs.length;
    tabs.forEach((tab,i)=>{
      tab.setAttribute('aria-selected',String(i===active));
      tab.tabIndex=i===active?0:-1;
      panels[i].hidden=i!==active;
    });
    syncAll();
    if(focus)tabs[active].focus({preventScroll:true});
    if(save){
      try{history.replaceState(history.state,'','#'+panels[active].id)}catch{}
    }
  }
  tabs.forEach((button,i)=>{
    button.addEventListener('click',()=>selectCase(i));
    button.addEventListener('keydown',e=>{
      const next={ArrowRight:i+1,ArrowLeft:i-1,Home:0,End:tabs.length-1}[e.key];
      if(next===undefined)return;
      e.preventDefault();
      selectCase(next,{focus:true});
    });
  });
  function linkedCase(){
    const id=location.hash.slice(1),index=panels.findIndex(panel=>panel.id===id);
    if(index===-1)return;
    selectCase(index,{save:false});
    requestAnimationFrame(()=>get('#demos').scrollIntoView({behavior:'instant'}));
  }
  addEventListener('hashchange',linkedCase);
  if(document.readyState==='complete')linkedCase();
  else addEventListener('load',linkedCase,{once:true});
  const deck=get('.case-deck');
  let start=null;
  deck.addEventListener('touchstart',e=>{
    start=e.touches.length===1 && e.target.closest('.pair')?e.touches[0]:null;
  },{passive:true});
  deck.addEventListener('touchcancel',()=>{start=null},{passive:true});
  deck.addEventListener('touchend',e=>{
    if(!start)return;
    const end=e.changedTouches[0];
    const dx=end.clientX-start.clientX,dy=end.clientY-start.clientY;
    start=null;
    if(Math.abs(dx)>48 && Math.abs(dx)>Math.abs(dy)*1.6)selectCase(active+(dx<0?1:-1));
  },{passive:true});

  function stills(root,key){
    const nums={jacket:[0,40,70,110,120],muffin:[0,40,96,128,168,192],materials:[0,48,96,192]}[key];
    const parts={materials:['tape-','cloth-'],muffin:['muffin-direct-','muffin-pgt-']}[key];
    const images=all('.pair img',root);
    const steps=nums.map((frame,n)=>({
      duration:n===nums.length-1?2550:1550,
      label:['Frame '+frame,'第 '+frame+' 帧'],frame
    }));
    // Figure 6 contains two time-aligned strips. Clip the viewport to the selected column.
    const left=[3,486,969,1451,1933];
    const top=[217,706];
    return sequence(root,steps,(n,step,out)=>{
      images.forEach((img,i)=>{
        if(key==='jacket'){
          img.style.transform='translate('+(-left[n]/24)+'%,'+(-top[i]/10.73)+'%)';
        }else{
          const suffix=key==='materials' && !n?'cam':step.frame;
          const file='media/'+parts[i]+suffix+'.webp';
          if(img.getAttribute('src')!==file)img.src=file;
        }
        img.alt=get('strong',img.closest('figure')).textContent+' · '+t(...step.label);
      });
      out.textContent=t('Keyframe ','关键帧 ')+(n+1)+' / '+nums.length;
    });
  }
  function videoTimeline(root,onTime){
    const media=all('video',root), [first,second]=media;
    const time=get('output',root),range=get('input',root);
    let length=8.05,drag=false,frame=0,position=0;
    const format=s=>'0:'+String(Math.floor(s)).padStart(2,'0');
    const show=()=>{
      onTime?.(position);
      if(!drag)range.value=position;
      range.style.setProperty('--position',(position/length*100)+'%');
      const value=format(position)+' / '+format(length);
      if(value!==time.textContent)time.textContent=value;
    };
    const seek=s=>{
      position=s;show();
      for(const v of media){
        if(v.readyState)v.currentTime=Math.min(s,length-.05);
        else v.preload='auto';
      }
    };
    function tick(){
      if(!player.playing||drag)return;
      if(first.readyState>=2 && !first.seeking){
        position=first.currentTime;
        if(second && second.readyState>=2 && !second.seeking && Math.abs(second.currentTime-position)>.10)second.currentTime=position;
        show();
      }
      frame=requestAnimationFrame(tick);
    }
    function change(on){
      cancelAnimationFrame(frame);
      if(!on||drag){media.forEach(v=>v.pause());return}
      if(first.ended || position>=length-.03)seek(0);
      media.forEach(v=>requestPlay(v,player));
      frame=requestAnimationFrame(tick);
    }
    const player=playback(root,get('.toggle',root),change);
    first.addEventListener('ended',()=>{
      if(player.playing){seek(0);change(true)}
    });
    for(const v of media){
      v.addEventListener('loadedmetadata',()=>{
        if(Number.isFinite(v.duration))range.max=length=v.duration;
        if(position)v.currentTime=position;
        show();
      });
    }
    range.max=length;
    range.addEventListener('pointerdown',e=>{
      drag=true;range.setPointerCapture(e.pointerId);change(false);
    });
    range.addEventListener('input',()=>seek(Number(range.value)));
    range.addEventListener('lostpointercapture',()=>{drag=false;change(player.playing)});
    show();
    return {player,seek,refresh:()=>change(player.playing)};
  }
  function expandable(root,runtime,dialog,prepare){
    const space=root.parentElement, expand=get('.expand',root);
    function move(to){
      if(to.moveBefore)to.moveBefore(root,null);
      else to.append(root);
      runtime.player.sync();
      runtime.refresh?.();
    }
    expand.addEventListener('click',()=>{
      space.style.minHeight=space.offsetHeight+'px';
      prepare?.();
      dialog.showModal();
      move(dialog);
      dialog.addEventListener('close',()=>{
        move(space);space.style.minHeight='';
        expand.focus({preventScroll:true});
      },{once:true});
    });
  }
  for(const root of all('.player')){
    const row=root.closest('article');
    const runtime=get('video',root)?videoTimeline(root):stills(root,root.dataset.example);
    for(const button of all('.open-pair',root)){
      button.addEventListener('click',()=>get('.expand',root).click());
    }
    expandable(root,runtime,comparison,()=>{
      const skill=get('.case-skill',document.getElementById(row.getAttribute('aria-labelledby')));
      get('h3',comparison).textContent=skill.textContent+' · '+get('h3',row).textContent;
      get('.comparison-focus',comparison).textContent=get('.explanation',row).textContent;
      get('p',comparison).textContent=get('.prompt',row).textContent;
    });
  }
  return ()=>updateLabels.forEach(render=>render());
}
