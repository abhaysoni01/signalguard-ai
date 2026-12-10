"use strict";
const id = key => document.getElementById(key);
let baseline;
function line(key, value) {
  const p = document.createElement("p");
  p.textContent = value;
  id(key).append(p);
}
async function post(path, payload) {
  const res = await fetch(path, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)});
  if (!res.ok) throw new Error("Request failed (" + res.status + "). Please retry.");
  return res.json();
}
const pct = n => n == null ? "Unavailable" : (n*100).toFixed(1)+"%";
function draw(values) {
  const canvas = id("chart"), ctx = canvas.getContext("2d");
  const prices = values.map(row=>row[1]), lo=Math.min(...prices), hi=Math.max(...prices);
  ctx.clearRect(0,0,canvas.width,canvas.height);
  ctx.beginPath();
  prices.forEach((p,i)=>ctx.lineTo(4+i*(canvas.width-8)/(prices.length-1),canvas.height-4-(p-lo)/(hi-lo||1)*(canvas.height-8)));
  ctx.strokeStyle="#5846c6";ctx.lineWidth=3;ctx.stroke();
}
async function run(e) {
  e?.preventDefault();
  const button=id("run").querySelector("button"), shock=id("challenge").querySelector("button");
  button.disabled=true;id("company").disabled=true;shock.disabled=true;baseline=null;
  for(const key of ["metrics","prob","records","committee-output","allocations","comparison"]) id(key).replaceChildren();
  id("chart").getContext("2d").clearRect(0,0,660,140);
  id("progress").textContent="Calculating synthetic history and requesting the Gemini committee. Results appear when the request finishes.";
  try {
    const data=await post("/api/v1/simulation/run?ticker="+encodeURIComponent(id("company").value));
    const r=data.research, f=data.forecast, risk=data.portfolio;
    baseline=r;
    id("prob").textContent=f.ticker+" · "+pct(f.probability)+" probability of beating the Fictional Lab Index over 20 sessions.";
    draw(data.chart);
    line("metrics","Simulated closing prices · "+data.chart[0][0]+" to "+data.chart.at(-1)[0]);
    for(const row of data.evaluation.results) {
      const m=row.metrics;
      line("metrics",row.model_id+" · "+(m?"Simulated Brier "+m.brier_score.toFixed(3)+" · log loss "+m.log_loss.toFixed(3)+" · directional accuracy "+pct(m.directional_accuracy):row.detail));
    }
    data.evidence.forEach(text=>line("records",text));
    for(const a of r.agents) line("committee-output",a.role+" · "+(a.analysis?.thesis||a.error_code||"Unavailable"));
    for(const b of r.rebuttals) line("committee-output",b.rebuttal.agent+" on "+b.rebuttal.target_claim_id+" · "+b.rebuttal.reasoning+" ("+b.support_status+")");
    line("committee-output","Judge · "+(r.thesis||"Unavailable"));
    line("committee-output","Citation audit · "+(r.citation_audit_complete?"complete":"incomplete"));
    for(const c of r.claims) {
      const details=document.createElement("details"), summary=document.createElement("summary");
      summary.textContent=c.claim_id+" · "+c.statement+" ("+c.support_status+")";details.append(summary);
      for(const ref of c.evidence||[]) details.append(document.createTextNode(ref.passage_id+" · "+ref.exact_quote+" "));
      id("committee-output").append(details);
    }
    showRisk(risk);
    id("risk-settings").reset();
    id("risk-settings").querySelector("button").disabled=false;
    id("examples").length=1;
    Object.entries(data.events).forEach(([name,value])=>id("examples").add(new Option(name,value)));
    id("event").value="";shock.disabled=!r.thesis;
    id("progress").textContent=(r.telemetry.reused_cached_result?"Cached committee result":"Fresh Gemini committee")+" · "+r.status+" · "+r.telemetry.request_count+" provider attempts.";
    if(!r.thesis) line("comparison","A Judge thesis is unavailable. Check Gemini configuration or quota and rerun.");
  } catch(error){id("progress").textContent=error.message;}
  finally{button.disabled=false;id("company").disabled=false;}
}
id("run").onsubmit=run;
id("examples").onchange=()=>id("event").value=id("examples").value;
id("challenge").onsubmit=async e=>{
  e.preventDefault();if(!baseline)return;
  const btn=e.submitter;btn.disabled=true;id("run").querySelector("button").disabled=true;id("company").disabled=true;
  id("comparison").textContent="Checking evidence and processing the event…";
  try{
    const {shock}=await post("/api/v1/simulation/"+encodeURIComponent(baseline.analysis_id)+"/shocks",{ticker:baseline.ticker,text:id("event").value});
    id("comparison").textContent=shock.classification.classification.toUpperCase()+" · "+shock.classification.explanation;
    line("comparison","Before · "+shock.comparison.original_thesis);
    line("comparison","After · "+shock.comparison.revised_thesis);
    line("comparison",shock.comparison.forecast_change_reason);
    line("comparison","Audit · "+shock.event_id+" · "+shock.classification.reason_codes.join(", ")+" · provider attempts "+shock.audit.telemetry.request_count);
  }catch(error){id("comparison").textContent=error.message;}
  finally{btn.disabled=false;id("company").disabled=false;id("run").querySelector("button").disabled=false;}
};
if(location.search==="?launch") {history.replaceState(null,"","/simulation");run();}


function showRisk(risk) {
  id("allocations").replaceChildren();
  for (const a of risk.allocations) line("allocations", a.ticker+" - simulated weight "+pct(a.weight));
  line("allocations","Cash "+pct(risk.cash_weight)+" - simulated annualized risk "+pct(risk.historical_annualized_volatility));
  line("allocations","At a "+pct(-risk.hypothetical_market_decline_pct)+" decline, simulated loss is INR "+risk.hypothetical_loss_amount.toFixed(0));
}
id("risk-settings").onsubmit=async e=>{
  e.preventDefault(); const btn=e.submitter; btn.disabled=true;
  try {
    showRisk(await post("/api/v1/simulation/portfolio",{tickers:["SIMLOOM","SIMFERRY","SIMCELL"],
      max_single_position_weight:Number(id("cap").value)/100,risk_target_annualized_volatility:Number(id("vol").value)/100,
      hypothetical_market_decline_pct:-Number(id("decline").value)/100}));
  } catch(error){line("allocations",error.message);}
  finally {btn.disabled=false;}
};
const navLinks=[...document.querySelectorAll(".section-nav a")];
const observer=new IntersectionObserver(entries=>{
  for(const entry of entries) if(entry.isIntersecting)
    for(const a of navLinks) a.setAttribute("aria-current",a.hash==="#"+entry.target.id?"location":"false");
},{rootMargin:"-5% 0px -55% 0px"});
for(const a of navLinks) observer.observe(document.querySelector(a.hash));
