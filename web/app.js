"use strict";
const $=id=>document.getElementById(id);
const percent=x=>x===null||x===undefined?"—":(x*100).toFixed(1)+"%";
function element(tag,text,cls){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n}
async function request(url, options){const res=await fetch(url,options);const data=await res.json();if(!res.ok)throw Error(data.error||"Request failed");return data}
function evidenceCard(title,body,detail){const card=element("div",undefined,"evidence-card");card.append(element("strong",title),element("p",body),element("small",detail));return card}
function setTab(name){document.querySelectorAll("[data-tab]").forEach(b=>b.classList.toggle("active",b.dataset.tab===name));$("sources").classList.toggle("hidden",name!=="sources");$("retrieved").classList.toggle("hidden",name!=="retrieved")}
async function ask(e){e.preventDefault();const question=$("question").value.trim();if(!question)return;const btn=$("ask");btn.disabled=true;btn.textContent="Retrieving…";$("error").classList.add("hidden");$("response").classList.add("hidden");
try{
const data=await request("/api/ask",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({question,method:$("method").value,chunk_size:Number($("chunk-size").value),top_k:Number($("top-k").value),min_coverage:Number($("threshold").value),mode:$("mode").value})});
$("answer-text").textContent=data.answer;$("answer-state").textContent=data.abstained?"Abstained":"Evidence selected";$("answer-state").classList.toggle("warn",data.abstained);
$("coverage").textContent="Query coverage: "+percent(data.coverage);$("retrieval-count").textContent=data.retrieved.length+" passages retrieved · "+data.mode;
$("sources").replaceChildren();data.claims.forEach((c,i)=>$("sources").append(evidenceCard("["+ (i+1) +"] "+c.title,c.quote,c.source_id+(data.mode==="llm"?" · quote checked; entailment needs review":" · exact source text"))));
if(!data.claims.length)$("sources").append(element("p","No claims were cited. Inspect retrieved passages for possible near misses.","micro"));
$("retrieved").replaceChildren();data.retrieved.forEach((r,i)=>$("retrieved").append(evidenceCard((i+1)+". "+r.title,r.text,r.id+" · lexical relevance "+r.score)));
if(!data.retrieved.length)$("retrieved").append(element("p","No matching passages.","micro"));
setTab("sources");$("response").classList.remove("hidden");
}catch(err){$("error").textContent=err.message;$("error").classList.remove("hidden")}
finally{btn.disabled=false;btn.textContent="Ask CampusGPT ↗"}}
$("question-form").addEventListener("submit",ask);
$("question").addEventListener("input",()=>{$("char-count").textContent=$("question").value.length+" / 500"});
$("threshold").addEventListener("input",()=>$("threshold-value").textContent=Number($("threshold").value).toFixed(2));
document.querySelectorAll("[data-tab]").forEach(b=>b.addEventListener("click",()=>setTab(b.dataset.tab)));
document.querySelectorAll("[data-example]").forEach(b=>b.addEventListener("click",()=>{$("question").value=b.dataset.example;$("question").dispatchEvent(new Event("input"));$("question").focus()}));
function metric(label,value){const card=element("div",undefined,"metric"),meter=element("div",undefined,"meter"),fill=element("i");fill.style.width=percent(value);meter.append(fill);card.append(element("span",label),element("strong",percent(value)),meter);return card}
async function init(){try{const info=await request("/api/info");$("doc-count").textContent=info.documents;$("sentence-count").textContent=info.sentences;info.titles.forEach(d=>$("doc-list").append(element("li",d.title)));if(info.llm_enabled){$("llm-option").disabled=false;$("llm-option").textContent="LLM synthesis · external endpoint"}
const rows=await request("/api/benchmark");
const primary=rows.find(r=>r.method==="bm25"&&r.chunk_size===2&&r.top_k===2);
if(primary){$("metric-cards").append(metric("Retrieval hit rate",primary.retrieval_hit_rate),metric("Answerable pass rate",primary.answerable_pass_rate),metric("Missing-answer abstention",primary.unanswerable_abstention))}
rows.forEach(r=>{const tr=element("tr");if(r===primary)tr.className="selected";[r.method.toUpperCase(),r.chunk_size+" / "+r.top_k,percent(r.retrieval_hit_rate),percent(r.all_gold_docs_rate),percent(r.verbatim_faithfulness),percent(r.overall_pass_rate)].forEach(v=>tr.append(element("td",v)));$("benchmark-rows").append(tr)});
}catch(err){$("error").textContent="Unable to load lab metadata: "+err.message;$("error").classList.remove("hidden")}}
init();
