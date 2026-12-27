"use strict";
const $ = id => document.getElementById(id);
let session = null, currentJob = null, busy = false, pollToken = 0;
let sessionId = null;
let traceStream = null, traceJob = null, traceRows = [], traceState = "", waitMs = 0;
function clearTrace() {
  traceStream?.close(); traceStream=null; traceJob=null; traceRows=[];traceState="";waitMs=0;
}
function startTrace(jid){
  if(traceJob===jid)return;
  clearTrace();traceJob=jid;traceState="Connexion aux traces…";
  if(!window.EventSource){traceState="Flux indisponible ; suivi HTTP actif.";return;}
  const stream=new EventSource(path()+"/jobs/"+encodeURIComponent(jid)+"/events");
  traceStream=stream;
  stream.addEventListener("trace",event=>{
    if(traceJob!==jid)return;
    const row=JSON.parse(event.data);traceRows.push(row);
    if(typeof row.rate_limit_wait_ms==="number")waitMs+=row.rate_limit_wait_ms;
    traceState="Événements du Harness";
    showJob(currentJob);
  });
  stream.addEventListener("end",event=>{
    if(traceJob!==jid)return;
    const result=JSON.parse(event.data);
    traceState=result.trace_available?"Flux terminé.":"Traces détaillées indisponibles ; état HTTP conservé.";
    stream.close();showJob(currentJob);
  });
  stream.onerror=()=>{
    if(traceJob!==jid)return;
    traceState="Flux interrompu ; suivi HTTP actif.";
    stream.close();showJob(currentJob);
  };
}
const statuses = {queued:"En file d’attente",running:"Traitement en cours",finished:"Terminé",error:"Erreur",
  completed:"Terminée",waiting_clarification:"Clarification",waiting_approval:"Validation humaine",rejected:"Refusée",failed:"Échec"};
const skills = {wine_pairing:"Accord mets-vins",inventory_management:"Gestion de cave",supplier_order:"Commande"};
const names = {wine_pairing:"Wine pairing",inventory_management:"Inventory management",supplier_orders:"Supplier orders",
  clarification:"Clarification",safety_permissions:"Safety & permissions",out_of_scope:"Out of scope"};
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const node = (tag, cls, text) => {
  const element = document.createElement(tag);
  if (cls) element.className = cls;
  if (text !== undefined) element.textContent = text;
  return element;
};
function notify(message="", error=false) {
  $("notice").hidden = !message;
  $("notice").textContent = message;
  $("notice").className = error ? "error" : "";
}
async function api(path, options={}) {
  const response = await fetch(path, {...options, cache:"no-store",
    headers:{"Accept":"application/json",...(options.body ? {"Content-Type":"application/json"} : {}),...(options.headers||{})}});
  let value;
  try { value = await response.json(); } catch { value = {}; }
  if (!response.ok) {
    const err = new Error(typeof value.detail === "string" ? value.detail : "Requête non valide ("+response.status+").");
    err.status=response.status;
    throw err;
  }
  return value;
}
const path = () => "/api/sessions/" + encodeURIComponent(sessionId);
function rememberSession() {
  try { sessionStorage.setItem("wine-intelligence-session",sessionId); } catch {}
}
function readSessionId() {
  try { return sessionStorage.getItem("wine-intelligence-session"); } catch {return null;}
}
function setConnection(online) {
  const el=$("connection");el.className="connection "+(online?"online":"offline");
  el.replaceChildren(node("i"),document.createTextNode(online?"API connectée":"API indisponible"));
}
function inline(parent, text) {
  // Only a small, safe Markdown subset; model output is never inserted as HTML.
  for (const part of String(text).split(/(\*\*[^*]+\*\*)/g)) {
    if(part.startsWith("**") && part.endsWith("**")) parent.append(node("strong","",part.slice(2,-2)));
    else parent.append(document.createTextNode(part));
  }
}
function renderText(parent, text) {
  const lines=String(text || "").split("\n");
  const isRow=x=>x.trim().startsWith("|") && x.trim().endsWith("|");
  const cells=x=>x.trim().slice(1,-1).split("|").map(y=>y.trim());
  for(let i=0;i<lines.length;i++){
    if(isRow(lines[i]) && i+1<lines.length && isRow(lines[i+1]) &&
      cells(lines[i+1]).every(v=>/^:?-{3,}:?$/.test(v))) {
      const wrap=node("div","table-wrap"),table=node("table"),head=node("thead"),row=node("tr");
      for(const v of cells(lines[i])){const th=node("th");inline(th,v);row.append(th);}
      head.append(row);table.append(head);const body=node("tbody");i+=2;
      while(i<lines.length && isRow(lines[i])){const tr=node("tr");for(const v of cells(lines[i])){const td=node("td");inline(td,v);tr.append(td);}body.append(tr);i++;}
      table.append(body);wrap.append(table);parent.append(wrap);i--;continue;
    }
    const line=node("div","md-line");inline(line,lines[i].replace(/^#{1,4}\s+/,"").replace(/^[-*]\s+/,"• "));parent.append(line);
  }
}
function renderHistory(){
  const history=$("chat-history");
  const entries=session?.history||[];
  // Preserve the initial welcome with accessible example buttons.
  $("welcome").hidden=entries.length>0;
  history.querySelectorAll(".message").forEach(x=>x.remove());
  for(const item of entries){
    const article=node("article","message "+(item.role==="user"?"user":"assistant"));
    article.append(node("div","message-label",item.role==="user"?"Vous":"Wine Intelligence"));
    const bubble=node("div","bubble");renderText(bubble,item.content);article.append(bubble);
    if(item.task){const t=item.task;article.append(node("div","meta",
      (statuses[t.status]||t.status)+" · "+(skills[t.skill]||t.skill||"—")+" · "+t.tool_calls+" outil(s) · "+t.iterations+" itération(s)"));}
    history.append(article);
  }
  history.scrollTop=history.scrollHeight;
}
function renderApproval(){
  const box=$("approval-panel"),pending=session?.pending;
  box.replaceChildren();
  box.hidden=pending?.status!=="waiting_approval";
  if(box.hidden)return;
  box.append(node("h3","","Validation humaine requise"),node("p","","Décidez pour chaque commande, puis reprenez le workflow. Mode démonstration locale, sans envoi fournisseur."));
  const actor=node("input");actor.type="text";actor.placeholder="Nom du responsable";actor.maxLength=120;actor.setAttribute("aria-label","Nom du responsable");
  const label=node("label","write-option"),confirm=node("input");confirm.type="checkbox";label.append(confirm,document.createTextNode("Je confirme agir comme responsable (démo)."));
  box.append(actor,label);
  const buttons=[];
  const update=()=>buttons.forEach(b=>{b.disabled=busy||!confirm.checked||!actor.value.trim();});
  actor.addEventListener("input",update);confirm.addEventListener("change",update);
  const orders=pending.pending_orders||[];
  for(const order of orders){
    const row=node("div","order-decision");row.append(node("span","", "Commande n° "+order.order_id));
    if(order.decision)row.append(node("strong","",order.decision==="approved"?"Approuvée":"Refusée"));
    else for(const [decision,caption] of [["approved","Approuver"],["rejected","Refuser"]]){
      const b=node("button","secondary "+(decision==="rejected"?"danger":""),caption);b.type="button";buttons.push(b);
      b.addEventListener("click",()=>startJob("/decisions",{order_id:order.order_id,decision,actor:actor.value.trim(),manager_confirmed:confirm.checked,comment:""}));
      row.append(b);
    }
    box.append(row);
  }
  const resume=node("button","primary","Reprendre le workflow");resume.type="button";
  resume.disabled=busy||!orders.length||orders.some(o=>!o.decision);
  resume.addEventListener("click",()=>startJob("/resume"));box.append(resume);update();
}
function updateControls(){
  const approval=session?.pending?.status==="waiting_approval",clarification=session?.pending?.status==="waiting_clarification";
  const review=Boolean(session?.requires_review);
  const disabled=busy||!session||approval||review;
  $("message").disabled=disabled;$("send").disabled=disabled;
  $("write-authorized").disabled=disabled||clarification;
  if(disabled||clarification)$("write-authorized").checked=false;
  $("message").placeholder=clarification?"Répondez à la question de clarification…":"Écrivez votre demande…";
  $("new-session").disabled=busy||approval;
  $("composer-state").textContent=review?"Une vérification du terminal et des données est nécessaire avant toute nouvelle demande.":
    approval?"Une décision humaine est requise.":busy?"Demande en cours. Le traitement peut prendre plusieurs minutes.":clarification?"Reprise en lecture seule.":"";
  document.querySelectorAll("[data-prompt]").forEach(b=>b.disabled=disabled);
  if(busy)$("approval-panel").querySelectorAll("button").forEach(b=>b.disabled=true);
}
function render(){renderHistory();renderApproval();updateControls();}
function showJob(job){
  currentJob=job;
  const state=job?.status||"idle",result=job?.result;
  $("job-status").textContent=statuses[state]||"Prêt";
  $("activity-dot").classList.toggle("active",state==="running"||state==="finished");
  $("metric-skill").textContent=result?skills[result.skill]||result.skill||"—":"—";
  $("metric-tools").textContent=result?.tool_calls??"—";$("metric-iterations").textContent=result?.iterations??"—";
  $("metric-result").textContent=result?statuses[result.status]||result.status:"—";
  const timeline=$("timeline");timeline.replaceChildren();
  const add=(text,kind)=>timeline.append(node("li",kind,text));
  if(!job)add("En attente d’une demande","idle");
  else {
    add("Demande acceptée","done");
    add("Exécution du Harness",state==="queued"?"idle":state==="running"?"active":"done");
    if(state==="running")add("Traitement en arrière-plan · attente possible de Groq","active");
    if(state==="finished")add(result?.status==="waiting_approval"?"Décision humaine demandée":result?.status==="waiting_clarification"?"Clarification demandée":"Résultat disponible","done");
    if(state==="error")add("Vérifiez les journaux locaux avant de réessayer","error");
  }
  if(traceJob && job?.job_id===traceJob){
    if(traceRows.length){
      timeline.replaceChildren();
      add("Demande acceptée","done");
      for(const event of traceRows.slice(-30)){
        let label=event.label;
        if(event.tool)label+=" · "+event.tool;
        if(event.operation)label+=" · "+event.operation;
        if(event.iteration!==undefined&&event.iteration!==null)label+=" #"+event.iteration;
        if(typeof event.rate_limit_wait_ms==="number"&&event.rate_limit_wait_ms>=1000)
          label+=" · attente "+(event.rate_limit_wait_ms/1000).toFixed(1)+" s";
        add(label,event.success===false||event.event==="task_failed"?"error":"done");
      }
      if(state==="running") add("Traitement en cours…","active");
    }
    document.querySelector(".activity .note").textContent=traceState+
      (waitMs>0?" · Attente API mesurée : "+(waitMs/1000).toFixed(1)+" s.":"");
  }
  else document.querySelector(".activity .note").textContent="Le temps d’attente peut dépendre du rate limit Groq. Les traces apparaissent pendant l’exécution.";
  tick();
}
function tick(){
  if(!currentJob?.created_at){$("elapsed").textContent="—";return;}
  const end=currentJob.finished_at?Date.parse(currentJob.finished_at):Date.now(),start=Date.parse(currentJob.started_at||currentJob.created_at);
  const sec=Math.max(0,Math.floor((end-start)/1000));
  $("elapsed").textContent=Math.floor(sec/60)+" min "+String(sec%60).padStart(2,"0")+" s";
}
setInterval(tick,1000);
async function refresh(){session=await api(path());render();}
async function createSession(){
  session=await api("/api/sessions",{method:"POST"});sessionId=session.session_id;rememberSession();
  busy=false;clearTrace();showJob(null);notify();render();
}
async function poll(jid){
  const token=++pollToken;busy=true;updateControls();startTrace(jid);
  let failures=0;
  while(token===pollToken){
    try{
      const job=await api(path()+"/jobs/"+encodeURIComponent(jid));failures=0;showJob(job);
      if(job.status==="finished"||job.status==="error"){
        busy=false;await refresh();
        if(job.status==="error")notify(job.error||"Erreur du workflow.",true);
        else notify();
        return true;
      }
    }catch(err){
      failures++;
      notify("Impossible de consulter le traitement. Nouvelle tentative de lecture uniquement.",true);
      if(err.status===404||failures>=6){
        notify("Le suivi est interrompu. Vérifiez le serveur et rechargez cette page. Ne renvoyez pas la demande.",true);return false;
      }
    }
    await sleep(1500);
  }
  return false;
}
async function startJob(suffix,payload){
  if(busy||!session)return;
  busy=true;notify();updateControls();
  try{
    const job=await api(path()+suffix,{method:"POST",...(payload?{body:JSON.stringify(payload)}:{})});
    showJob(job);if(suffix==="/chat")$("message").value="";
    await refresh();await poll(job.job_id);
  }catch(err){
    notify(err.message+". Vérifiez l’état de la session avant toute nouvelle action.",true);
    try{await refresh();if(session.active_job_id){await poll(session.active_job_id);return;}}
    catch{notify("État inconnu. Rechargez la page, sans resoumettre la demande.",true);return;}
    // An ambiguous connection failure is not automatically retried.
    if(!err.status){notify("Envoi non confirmé. Vérifiez l’historique avant toute nouvelle demande.",true);return;}
    busy=false;render();
  }
}
$("chat-form").addEventListener("submit",e=>{
  e.preventDefault();const message=$("message").value.trim();if(!message)return;
  startJob("/chat",{message,write_authorized:$("write-authorized").checked});
});
document.querySelectorAll("[data-prompt]").forEach(button=>button.addEventListener("click",()=>{
  $("message").value=button.dataset.prompt;$("message").focus();
}));
$("new-session").addEventListener("click",async()=>{
  if(busy||session?.pending?.status==="waiting_approval")return;
  if(session?.requires_review&&!window.confirm("Une tâche exige une vérification. Démarrer une nouvelle session sans répéter cette demande ?"))return;
  try{await createSession();}catch(err){notify(err.message,true);}
});
function openView(which){
  const evaluation=which==="evaluation";
  $("chat-view").hidden=evaluation;$("evaluation-view").hidden=!evaluation;
  $("page-title").textContent=evaluation?"Évaluation":"Assistant IA";
  for(const [id,active] of [["chat-nav",!evaluation],["eval-nav",evaluation]]){
    $(id).classList.toggle("selected",active);
    if(active)$(id).setAttribute("aria-current","page");else $(id).removeAttribute("aria-current");
  }
}
$("chat-nav").addEventListener("click",()=>openView("chat"));
$("eval-nav").addEventListener("click",()=>{openView("evaluation");loadEvaluation();});
const fmt=(n,d=0)=>Number(n).toLocaleString("fr-FR",{maximumFractionDigits:d});
async function loadEvaluation(){
  const host=$("evaluation-content");host.replaceChildren(node("p","muted","Chargement…"));
  try{
    const data=await api("/api/evaluation");host.replaceChildren();
    const a=data.summary.baseline,b=data.summary.harness,grid=node("div","score-grid");
    for(const [title,s] of [["Baseline",a],["Agent Harness",b]]){
      const card=node("div","score-card");card.append(node("small","",title),node("strong","",fmt(s.overall.score_pct,2)+" %"),node("span","muted",s.overall.passed+" / "+s.overall.total+" critères validés"));grid.append(card);
    }host.append(grid);
    const wrap=node("div","eval-table"),table=node("table");
    const header=node("tr");["Catégorie","Baseline","Harness"].forEach(t=>header.append(node("th","",t)));
    const head=node("thead");head.append(header);table.append(head);
    const body=node("tbody");
    for(const [k,s] of Object.entries(a.by_category)){
      const row=node("tr");row.append(node("td","",names[k]||k),node("td","",fmt(s.score_pct,2)+" %"),node("td","",fmt(b.by_category[k].score_pct,2)+" %"));body.append(row);
    }
    for(const [label,k,div] of [["Tokens moyens","mean_tokens",1],["Durée moyenne (s)","mean_end_to_end_ms",1000]]){
      const row=node("tr");row.append(node("td","",label),node("td","",fmt(a[k]/div,2)),node("td","",fmt(b[k]/div,2)));body.append(row);
    }
    table.append(body);wrap.append(table);host.append(wrap);
    if(data.limitation)host.append(node("p","eval-warning",data.limitation));
    const plots=node("div","plot-grid");
    for(const filename of data.plots||[]){
      const card=node("div","plot-card"),img=node("img");img.src="/plots/"+encodeURIComponent(filename)+".png";img.alt=filename.replaceAll("_"," ");img.loading="lazy";
      const link=node("a");link.href=img.src;link.target="_blank";link.rel="noopener";link.append(img);card.append(link);plots.append(card);
    }
    host.append(plots);
  }catch(err){host.replaceChildren(node("p","eval-warning",err.message+" Vérifiez le fichier artifacts/evaluation_results_comparaison_scored.json."));}
}
async function init(){
  try{
    await api("/api/health");setConnection(true);sessionId=readSessionId();
    if(sessionId){
      try{await refresh();}catch(err){if(err.status!==404)throw err;sessionId=null;}
    }
    if(!sessionId){await createSession();return;}
    if(session.active_job_id){await poll(session.active_job_id);}
    else{const last=[...session.history].reverse().find(x=>x.task);if(last)showJob({status:"finished",result:last.task});}
  }catch(err){setConnection(false);notify("API indisponible : "+err.message,true);updateControls();}
}
init();
