Vue.createApp({
 data:()=>({reports:{},hasStream:false,live:false,cut:50,model:"Blend",det:false,iq:false,busy:false,stop:false,last:null,r:null,outputs:[],status:"",title:"",models:{Blend:"亮度校准融合",Official:"RetinexMamba",Full:"两阶段适配",A:"曝光门控",B:"门控与小波",Expanded42:"扩展训练 · 种子 42"},captions:["强度","曝光掩码","低频幅度","高频幅度"]}),
 async mounted(){this.demo();try{let state=await (await fetch("/capabilities")).json();this.reports=state.reports;this.hasStream=state.stream}catch{}},
 methods:{
 async stream(){
 if(this.live||this.busy)return
 this.live=true;this.stop=false
 try{while(!this.stop){
  let t=Date.now(),q=await fetch("/stream.jpg",{cache:"no-store"})
  if(!q.ok)throw Error("视频源不可用")
  if(this.stop)break
  await this.apply(new File([await q.blob()],"监控抽帧 "+new Date().toLocaleTimeString(),{type:"image/jpeg"}))
  await new Promise(resolve=>setTimeout(resolve,Math.max(0,1000-Date.now()+t)))
 }}catch(e){this.status=e.message}finally{this.live=false}},
 async demo(){let b=await(await fetch("/sample")).blob();this.batch([new File([b],"Mine / 004000.png",{type:"image/png"})])},
 async apply(f){this.busy=true;this.last=f;this.status="推理中";
 try{let d=new FormData();d.append("file",f);let q=await fetch("/enhance?model="+this.model+"&detect="+this.det+"&iq="+this.iq,{method:"POST",body:d});if(!q.ok)throw Error(q.status);this.r=await q.json();this.title=f.name;this.status=this.iq&&!this.r.quality.length?"小图不计算无参考指标":"处理完成";await this.$nextTick();document.querySelectorAll("canvas").forEach((el,i)=>{let c=el.getContext("2d");c.clearRect(0,0,380,96);c.fillStyle="white";c.fillText(i?"RGB / OUT":"RGB / IN",10,15);this.r.hist[i].forEach((a,j)=>{c.strokeStyle=["#ff7357","#89dda9","#57a5fa"][j];c.beginPath();a.forEach((v,k)=>c.lineTo(k*6,94-74*v/Math.max(...a)));c.stroke()})});return this.r.after}
 catch(e){this.status="处理失败 "+e.message}finally{this.busy=false}},
 async batch(fs){if(this.busy||this.live)return;this.stop=false;this.outputs=[];for(let f of fs){if(this.stop)break;if(f.type.startsWith("video")){try{await this.frames(f)}catch{this.status="视频无法解码"}continue}if(!f.type.startsWith("image"))continue;let src=await this.apply(f);if(src&&fs.length>1)this.outputs.push({src,name:f.name})}},
 async frames(f){let v=this.$refs.video,url=URL.createObjectURL(f);try{await new Promise((ok,no)=>{v.onloadeddata=ok;v.onerror=no;v.src=url});let c=document.createElement("canvas");c.width=v.videoWidth;c.height=v.videoHeight;for(let t=.01;t<v.duration&&!this.stop;t+=1){await new Promise(ok=>{v.onseeked=ok;v.currentTime=t});c.getContext("2d").drawImage(v,0,0);let b=await new Promise(ok=>c.toBlob(ok));await this.apply(new File([b],f.name+" @ "+t.toFixed(2)+"s",{type:"image/png"}))}}finally{URL.revokeObjectURL(url)}},
 zoom(e){let p=e.currentTarget.getBoundingClientRect(),x=e.clientX-p.left,y=e.clientY-p.top,l=this.$refs.lens;l.hidden=false;Object.assign(l.style,{left:x-71+"px",top:y-71+"px",backgroundImage:"url("+(x/p.width<this.cut/100?this.r.before:this.r.after)+")",backgroundSize:p.width*2+"px "+p.height*2+"px",backgroundPosition:71-2*x+"px "+(71-2*y)+"px"})}
 }}).mount("#lab")