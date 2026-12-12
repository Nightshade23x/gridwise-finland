"use strict";

const S = [
  {key:"actual_mw", label:"Measured demand", color:"#80c8ff"},
  {key:"model_mw", label:"LightGBM prediction", color:"#59dfba"},
  {key:"selected_baseline_mw", label:"Selected baseline", color:"#ffad66"}
];
const ns = "http://www.w3.org/2000/svg";
const $ = id => document.getElementById(id);

async function loadJSON(url) {
  const response = await fetch(url,{cache:"no-store"});
  const body = await response.json();
  if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : `HTTP ${response.status}`);
  return body;
}
// Public deployment exposes only a committed historical sample, not a live feed.
async function loadDeploymentInfo() {
  try {
    const info = await loadJSON("/api/deployment-info");
    if (info.mode !== "demo") return;
    const banner = $("demo-banner");
    banner.hidden = false;
    banner.textContent = `PUBLIC ARCHIVED DEMO · Real historical data snapshot created ${formatFinland(info.snapshot_generated_at_utc)}. The source measurements and backtests do not update here. No live predictions or refresh jobs run on this site.`;
    document.querySelectorAll(".latest-panel, .forward-panel, .verification-panel, .official-panel")
      .forEach(panel => { panel.hidden = true; });
    const recentOption = document.querySelector('#kind option[value="recent"]');
    if (recentOption) recentOption.disabled = true;
    const caption = $("coverage-caption");
    if (caption) caption.textContent = "Coverage of exported historical sample";
    const status = document.querySelector(".topbar .status");
    if (status) status.textContent = "Archived data demo · Not live";
  } catch (error) {
    notice(`Deployment status unavailable: ${error.message}`);
  }
}
function notice(message) { $("notice").textContent = message; $("notice").hidden = !message; }
function fmt(n, digits=1) { return typeof n === "number" ? n.toLocaleString("en-US",{maximumFractionDigits:digits}) : "—"; }

// Display the source event time, NOT when the browser fetched the JSON.
// These ages update locally every minute; no API polling or worker is started.
// All viewer-facing timestamps use Finland's IANA time zone, not the
// browser's own zone. DST is automatically handled (EET/EEST).
const FINLAND_TZ = "Europe/Helsinki";
const finlandFormatter = new Intl.DateTimeFormat("en-GB", {
  timeZone: FINLAND_TZ, year: "numeric", month: "2-digit", day: "2-digit",
  hour: "2-digit", minute: "2-digit", hourCycle: "h23", timeZoneName: "short"
});
function finlandParts(instant) {
  const d = new Date(instant);
  if (!Number.isFinite(d.getTime())) return null;
  const parts = Object.fromEntries(finlandFormatter.formatToParts(d).map(p => [p.type, p.value]));
  return {date: `${parts.year}-${parts.month}-${parts.day}`,
    time: `${parts.hour}:${parts.minute}`, zone: parts.timeZoneName};
}
function formatFinland(utc) {
  const f = finlandParts(utc);
  return f ? `${f.date} ${f.time} ${f.zone}` : "unknown";
}
function finlandCalendarDate(utc) { return finlandParts(utc)?.date || null; }
function shiftCalendarDate(dateString, days) {
  const d = new Date(`${dateString}T12:00:00Z`);
  d.setUTCDate(d.getUTCDate()+days);
  return d.toISOString().slice(0,10);
}
function relativeAge(utc) {
  const ms = Date.now()-Date.parse(utc);
  if (!Number.isFinite(ms)) return "unknown age";
  if (ms < -60000) return "scheduled in the future";
  const minutes=Math.max(0,Math.floor(ms/60000));
  if (minutes<1) return "less than a minute ago";
  if (minutes<60) return `${minutes} min ago`;
  const hours=Math.floor(minutes/60);
  if (hours<48) return `${hours} h ago`;
  return `${Math.floor(hours/24)} d ago`;
}
function renderFreshness(el) {
  el.textContent=`${el.dataset.sourceLabel}: ${formatFinland(el.dataset.sourceUpdated)} (${relativeAge(el.dataset.sourceUpdated)}). ${el.dataset.sourceHelp||""}`;
}
function markFreshness(id,label,utc,help="") {
  const el=$(id);
  if (!utc || !Number.isFinite(Date.parse(utc))) {
    el.classList.add("freshness-missing");
    delete el.dataset.sourceUpdated;
    el.textContent=`${label}: not available. ${help}`;
    return;
  }
  el.classList.remove("freshness-missing");
  el.dataset.sourceUpdated=utc;
  el.dataset.sourceLabel=label;
  el.dataset.sourceHelp=help;
  el.title=`${label}: ${formatFinland(utc)} (stored as ${new Date(utc).toISOString()})`;
  renderFreshness(el);
}
setInterval(()=>document.querySelectorAll(".freshness[data-source-updated]").forEach(renderFreshness),60000);


let recentLatestUTC = null;
function recentDateRange() {
  const localDay = finlandCalendarDate(recentLatestUTC || new Date());
  const exclusive = shiftCalendarDate(localDay, 1);
  return [shiftCalendarDate(exclusive, -7), exclusive];
}
async function updateRecentStatus() {
  try {
    const status = await loadJSON("/api/refresh-status");
    recentLatestUTC = status.latest_measurement_utc;
    const format = value => value ? formatFinland(value) : "—";
    $("recent-latest").textContent = format(status.latest_measurement_utc) +
      (typeof status.latest_demand_mw === "number" ? ` · ${fmt(status.latest_demand_mw)} MW` : "");
    $("recent-refresh").textContent = format(status.last_success_utc);
    const lastEvent = status.status === "failed" ? status.last_attempt_utc : status.last_success_utc;
    markFreshness("recent-updated",status.status === "failed" ? "Last refresh attempt" : "Measurements last refreshed",
      lastEvent,"The dashboard does not download new readings; run python -m gridwise.refresh.");
    $("recent-state").textContent = status.status === "ok" ? "Last refresh succeeded" :
      status.status === "failed" ? "Last refresh failed" : "Not configured";
    $("recent-note").textContent = status.status === "ok"
      ? `${fmt(status.stored_rows,0)} measured intervals stored. This does not represent a prediction or verified real-time feed.`
      : status.status === "failed" ? "The last download failed; previously stored measurements remain available. Check the refresh command output."
      : "Run the standalone data-refresh command to enable recent measurements.";
  } catch(error) {
    $("recent-state").textContent = "Status unavailable";
    $("recent-note").textContent = "Unable to read refresh status.";
    markFreshness("recent-updated","Last data refresh",null,"Refresh status unavailable.");
  }
}
async function updateSummary() {
  try {
    const data = await loadJSON("/api/summary");
    const metrics = data.evaluation.metrics;
    $("model-mae").innerHTML = `${fmt(metrics.lightgbm?.mae_mw)} <em>MW</em>`;
    $("baseline-mae").innerHTML = `${fmt(metrics.selected_baseline?.mae_mw)} <em>MW</em>`;
    const base = metrics.selected_baseline?.mae_mw;
    const model = metrics.lightgbm?.mae_mw;
    $("improvement").textContent = base > 0 && typeof model === "number" ? `${fmt(100*(base-model)/base)}%` : "—";
    $("coverage").textContent = `${fmt(data.history.completeness_percent,2)}%`;
    markFreshness("summary-updated","Historical backtest file last modified",
      data.saved_artifact_times_utc?.backtest_file_modified,
      `Historical evaluation ends ${formatFinland(data.evaluation.end_utc)}; this is not live accuracy.`);
  } catch (error) {
    notice(error.message);
    markFreshness("summary-updated","Historical backtest artifact",null,"Unable to read summary.");
  }
}

function svgElement(tag, attrs = {}, text = "") {
  const e = document.createElementNS(ns, tag);
  for (const [key,value] of Object.entries(attrs)) e.setAttribute(key,String(value));
  if (text) e.textContent = text;
  return e;
}

/** Render Finnish calendar ticks, including the active EET/EEST offset. */
function axisTickLabel(timestamp, spanMs, interval) {
  const f = finlandParts(timestamp);
  if (!f) return "—";
  if (interval === "day" || spanMs >= 6 * 86400000) return f.date;
  if (spanMs <= 36 * 3600000) return `${f.time} ${f.zone}`;
  return `${f.date.slice(5)} ${f.time}`;
}

function drawChart(points, kind, interval="hour") {
  const svg = $("chart"); svg.replaceChildren();
  const legend = $("legend"); legend.replaceChildren();
  const cols = kind === "test" ? S : [{key:"demand_mw",label:"Measured demand",color:"#80c8ff"}];
  for (const series of cols) {
    const node = document.createElement("span"); node.className = "legend-item";
    const swatch = document.createElement("span"); swatch.className = "swatch"; swatch.style.background = series.color;
    node.append(swatch,document.createTextNode(series.label)); legend.append(node);
  }
  const W=960,H=380,left=73,right=28,top=23,bottom=47,plotW=W-left-right,plotH=H-top-bottom;
  if (!points.length) {
    svg.append(svgElement("text",{x:W/2,y:H/2,"text-anchor":"middle",fill:"#9aafc1"},"No observations in the selected period"));
    return;
  }
  const xValues=points.map(p=>Date.parse(p.timestamp_utc));
  const vals=points.flatMap(p=>cols.map(s=>p[s.key]).filter(v=>typeof v==="number"));
  if (!vals.length) {
    svg.append(svgElement("text",{x:W/2,y:H/2,"text-anchor":"middle",fill:"#9aafc1"},"No measured values in selected period"));
    return;
  }
  const minValue=Math.min(...vals),maxValue=Math.max(...vals);
  const padding=Math.max((maxValue-minValue)*.12,150),yMin=Math.max(0,minValue-padding),yMax=maxValue+padding;
  const xMin=xValues[0],xMax=Math.max(xValues[xValues.length-1],xMin+1);
  const X=t=>left+(t-xMin)/(xMax-xMin)*plotW;
  const Y=n=>top+(yMax-n)/(yMax-yMin)*plotH;
  for (let i=0;i<=5;i++) {
    const y=top+i*plotH/5;
    svg.append(svgElement("line",{x1:left,x2:W-right,y1:y,y2:y,class:"chart-grid"}));
    svg.append(svgElement("text",{x:left-12,y:y+4,"text-anchor":"end",class:"chart-axis"},Math.round(yMax-i*(yMax-yMin)/5).toLocaleString()));
  }
  // Tick positions are actual observations. This avoids duplicate date labels
  // for daily charts and uses hour labels for a single-day 15-minute view.
  const tickCount=Math.min(7, points.length);
  for(let i=0;i<tickCount;i++) {
    const idx=tickCount===1?0:Math.round(i*(points.length-1)/(tickCount-1));
    const t=xValues[idx];
    const stamp=axisTickLabel(t,xMax-xMin,interval);
    svg.append(svgElement("text",{x:X(t),y:H-15,"text-anchor":"middle",class:"chart-axis"},stamp));
  }
  for(const series of cols) {
    // Separate missing-data segments instead of drawing misleading connecting lines.
    let segments=[],current=[];
    points.forEach((p,i)=>{
      const v=p[series.key];
      if(typeof v==="number") current.push(`${X(xValues[i]).toFixed(2)},${Y(v).toFixed(2)}`);
      else if(current.length){segments.push(current);current=[];}
    });
    if(current.length)segments.push(current);
    segments.forEach(seg=>{
      if(seg.length===1) {
        const [cx,cy]=seg[0].split(",");
        svg.append(svgElement("circle",{cx,cy,r:2.5,fill:series.color}));
      } else svg.append(svgElement("polyline",{points:seg.join(" "),stroke:series.color,class:"chart-line"}));
    });
  }
  // Full-width overlay supports mouse readout without thousands of circles.
  const overlay=svgElement("rect",{x:left,y:top,width:plotW,height:plotH,class:"chart-overlay"});
  const crosshair=svgElement("line",{x1:left,x2:left,y1:top,y2:H-bottom,stroke:"#9bb9c8","stroke-dasharray":"4 5",visibility:"hidden"});
  svg.append(crosshair,overlay);
  const tooltip=$("tooltip");
  overlay.addEventListener("mousemove",event=>{
    const rect=svg.getBoundingClientRect();
    const rx=(event.clientX-rect.left)/rect.width*W;
    const target=xMin+(Math.max(left,Math.min(W-right,rx))-left)/plotW*(xMax-xMin);
    let lo=0,hi=xValues.length-1;
    while(lo<hi){const mid=(lo+hi)>>1;if(xValues[mid]<target)lo=mid+1;else hi=mid;}
    const idx=lo>0&&Math.abs(xValues[lo-1]-target)<Math.abs(xValues[lo]-target)?lo-1:lo;
    const p=points[idx],x=X(xValues[idx]);
    crosshair.setAttribute("x1",String(x));crosshair.setAttribute("x2",String(x));crosshair.setAttribute("visibility","visible");
    tooltip.replaceChildren();
    const first=document.createElement("strong");
    const f=finlandParts(p.timestamp_utc);
    first.textContent=interval==="day"?`${f.date} (Finnish day)`:`${f.date} ${f.time} ${f.zone}`;
    tooltip.append(first);
    cols.forEach(s=>{const line=document.createElement("div");line.textContent=`${s.label}: ${fmt(p[s.key])} MW`;line.style.color=s.color;tooltip.append(line);});
    tooltip.hidden=false;
    const px=(x/W)*rect.width;
    tooltip.style.left=`${Math.min(rect.width-205,Math.max(12,px+12))}px`;
    tooltip.style.top=`${Math.max(12,(event.clientY-rect.top)-tooltip.offsetHeight-16)}px`;
  });
  overlay.addEventListener("mouseleave",()=>{tooltip.hidden=true;crosshair.setAttribute("visibility","hidden");});
}

function showInsights(data) {
  $("insights-headline").textContent = data.headline;
  const metrics = $("insights-metrics"); metrics.replaceChildren();
  for (const metric of data.metrics) {
    const card = document.createElement("div"); card.className = "insight-metric";
    const label = document.createElement("span"); label.textContent = metric.label;
    const value = document.createElement("strong"); value.textContent = metric.value;
    card.append(label, value); metrics.append(card);
  }
  const details = $("insights-details"); details.replaceChildren();
  for (const item of data.details) {
    const li = document.createElement("li"); li.textContent = item; details.append(li);
  }
  $("insights-implication").textContent = data.implication;
}

// Export precisely the points and resolution currently displayed, including
// missing values as blank cells. The downloaded file is never sent elsewhere.
let currentSeries = null;
function exportChartCSV() {
  if (!currentSeries || !currentSeries.points.length) return;
  const columns=currentSeries.kind === "test" ? ["timestamp_finland", "timestamp_utc", "actual_mw", "model_mw", "selected_baseline_mw"] : ["timestamp_finland", "timestamp_utc", "demand_mw"];
  const escapeCSV=value=>value===null||value===undefined?"":`"${String(value).replaceAll('"','""')}"`;
  const csv=[columns.join(","), ...currentSeries.points.map(p=>columns.map(k=>escapeCSV(k==="timestamp_finland"?formatFinland(p.timestamp_utc):p[k])).join(","))].join("\r\n")+"\r\n";
  const blob=new Blob([csv],{type:"text/csv;charset=utf-8"});
  const url=URL.createObjectURL(blob);
  const link=document.createElement("a");
  link.href=url;
  link.download=`gridwise_${currentSeries.kind}_${currentSeries.startDate}_${currentSeries.endDate}_${currentSeries.interval}.csv`;
  document.body.append(link);link.click();link.remove();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
$("download-csv").addEventListener("click",exportChartCSV);

let chartRequestSequence = 0;
async function updateChart(event) {
  event?.preventDefault();
  const requestId=++chartRequestSequence;
  notice("");
  const button=$("apply");button.disabled=true;button.textContent="Loading…";
  $("download-csv").disabled=true;
  $("insights-headline").textContent="Calculating insights for your selection…";
  try {
    const params=new URLSearchParams({kind:$("kind").value,start:$("start").value,end:$("end").value,interval:$("interval").value,tz:FINLAND_TZ});
    const insightParams=new URLSearchParams({kind:$("kind").value,start:$("start").value,end:$("end").value,tz:FINLAND_TZ});
    const [data, insights]=await Promise.all([
      loadJSON(`/api/series?${params}`),
      loadJSON(`/api/insights?${insightParams}`)
    ]);
    if(requestId!==chartRequestSequence)return;
    drawChart(data.points,data.kind,data.interval);
    currentSeries={...data,startDate:params.get("start"),endDate:params.get("end")};
    markFreshness("explore-updated", "Selected CSV last modified", data.source_file_modified_utc,
      "The selected date range is historical; file modification is not source publication time.");
    $("download-csv").disabled=!data.points.length;
    showInsights(insights);
    $("point-count").textContent=`${data.count.toLocaleString()} ${data.interval} observations shown`;
  } catch(error) {
    if(requestId===chartRequestSequence){
      notice(error.message);
      currentSeries=null;
      $("download-csv").disabled=true;
      $("insights-headline").textContent="Unable to calculate insights for this selection.";
      $("insights-metrics").replaceChildren();
      $("insights-details").replaceChildren();
      $("insights-implication").textContent="";
      markFreshness("explore-updated","Selected CSV timestamp",null,"Selection unavailable.");
    }
  } finally {
    if(requestId===chartRequestSequence){button.disabled=false;button.textContent="Apply";}
  }
}

$("filters").addEventListener("submit",updateChart);
$("kind").addEventListener("change",()=>{
  if($("kind").value === "history") {$("start").value="2024-01-01";$("end").value="2024-01-08";}
  else if($("kind").value === "recent") {[$("start").value,$("end").value] = recentDateRange();}
  else {$("start").value="2026-07-01";$("end").value="2026-07-08";}
  updateChart();
});
$("show-recent").addEventListener("click",()=>{
  $("kind").value="recent";
  $("kind").dispatchEvent(new Event("change"));
  $("filters").scrollIntoView({behavior:"smooth",block:"center"});
});
// Phase 12: forward predictions are produced by a separate CLI worker.
// The API only serves an immutable snapshot; do not conflate with backtests.
async function updateForwardForecast() {
  const svg = $("forward-chart");
  svg.replaceChildren();
  try {
    const f = await loadJSON("/api/forward-forecast");
    if (f.status !== "ok" || !Array.isArray(f.points) || f.points.length !== 96) {
      $("forecast-status").textContent = f.message || "No forward forecast has been generated yet.";
      markFreshness("forecast-updated","Forward forecast issued",null,"Run python -m gridwise.forward.");
      return;
    }
    const dateText = formatFinland;
    const hoursOld = (Date.now()-Date.parse(f.issued_at_utc))/3600000;
    $("forecast-issued").textContent=dateText(f.issued_at_utc);
    markFreshness("forecast-updated","Forward forecast issued",f.issued_at_utc,
      "It changes only after running python -m gridwise.forward, not on browser reload.");
    $("forecast-source").textContent=dateText(f.source_latest_measurement_utc);
    $("forecast-range").textContent=`${fmt(Math.min(...f.points.map(p=>p.predicted_mw)),0)}–${fmt(Math.max(...f.points.map(p=>p.predicted_mw)),0)} MW`;
    const selected = f.preferred_strategy;
    $("forecast-selection").textContent = selected === "lightgbm"
      ? "Validation favoured LightGBM over the reference baseline. Both curves remain visible; future accuracy is unverified."
      : selected && selected === f.selected_reference_baseline
      ? `Validation favoured the ${selected.replaceAll("_", " ")} reference over LightGBM. Treat the orange curve as the preferred candidate for this issuance; the green curve remains the experimental ML forecast.`
      : "This forecast predates validation-based selection; both curves are experimental.";
    $("forecast-status").textContent=hoursOld>6
      ? `Forecast generated ${fmt(hoursOld,1)} hours ago and may be stale. Refresh data and rerun the worker.`
      : `96 forward-looking 15-minute predictions. These are unverified research forecasts, not measured demand.`;

    const W=960,H=245,L=76,R=25,T=20,B=40,PW=W-L-R,PH=H-T-B;
    const all=f.points.flatMap(p=>[p.predicted_mw,p.baseline_mw]).filter(Number.isFinite);
    const lo=Math.min(...all),hi=Math.max(...all),pad=Math.max(150,(hi-lo)*0.13);
    const min=Math.max(0,lo-pad),max=hi+pad;
    const X=i=>L+i/(f.points.length-1)*PW;
    const Y=value=>T+(max-value)/(max-min)*PH;
    for(let i=0;i<=4;i++) {
      const y=T+i*PH/4;
      svg.append(svgElement("line",{x1:L,x2:W-R,y1:y,y2:y,class:"chart-grid"}));
      svg.append(svgElement("text",{x:L-9,y:y+4,"text-anchor":"end",class:"chart-axis"},Math.round(max-i*(max-min)/4).toLocaleString()));
    }
    for(let i=0;i<=4;i++) {
      const idx=i===4?95:i*24;
      const stamp=finlandParts(f.points[idx].timestamp_utc);
      svg.append(svgElement("text",{x:X(idx),y:H-14,"text-anchor":"middle",class:"chart-axis"},`${stamp.time} ${stamp.zone}`));
    }
    for(const [key,color] of [["predicted_mw","#59dfba"],["baseline_mw","#ffad66"]]) {
      let path=[];
      for(const [i,p] of f.points.entries()) {
        if(Number.isFinite(p[key])) path.push(`${X(i).toFixed(1)},${Y(p[key]).toFixed(1)}`);
        else {
          if(path.length>1) svg.append(svgElement("polyline",{points:path.join(" "),class:"chart-line",stroke:color}));
          path=[];
        }
      }
      if(path.length>1)svg.append(svgElement("polyline",{points:path.join(" "),class:"chart-line",stroke:color}));
    }
  } catch(error) {
    $("forecast-status").textContent=`Could not load forward forecast: ${error.message}`;
    markFreshness("forecast-updated","Forward forecast issued",null,"Unable to read saved forecast.");
  }
}

// Phase 13 verification is a saved report. The dashboard never trains or
// verifies predictions in-browser. Missing values remain unscored.
async function updateVerification() {
  const label = $("verification-status");
  label.textContent = "Loading verification report…";
  const horizonList = $("verification-horizons");
  const historyList = $("verification-history");
  horizonList.replaceChildren(); historyList.replaceChildren();
  try {
    const response = await loadJSON("/api/forecast-verification");
    if (response.status !== "ok" || !response.forecasts?.length) {
      label.textContent = response.message || "No archived forecast has been verified yet.";
      $("verification-coverage").textContent = "—";
      $("verification-model-mae").textContent = "—";
      $("verification-baseline-mae").textContent = "—";
      $("verification-summary").textContent = "Run gridwise.verify after refreshing measurements to evaluate issued forecasts.";
      markFreshness("verification-updated","Verification report recalculated",null,
        "Run python -m gridwise.verify to create a report.");
      return;
    }
    const f = response.forecasts[0];
    markFreshness("verification-updated","Verification report recalculated",response.verified_at_utc,
      "Reload only rereads the report. To update scores, refresh demand and run python -m gridwise.verify.");
    const stamp = formatFinland;
    label.textContent = `${response.forecast_count} archived issuance(s) · Last checked ${stamp(response.verified_at_utc)} · Latest issue ${stamp(f.issued_at_utc)} · ${f.status.replaceAll("_"," ")}`;
    $("verification-coverage").textContent = `${f.matched_targets} of 96 targets`;
    $("verification-model-mae").textContent = f.model.mae_mw === null ? "Pending" : `${fmt(f.model.mae_mw)} MW`;
    $("verification-baseline-mae").textContent = f.baseline.mae_mw === null ? "Pending" : `${fmt(f.baseline.mae_mw)} MW`;
    if (f.status === "pending") {
      $("verification-summary").textContent = "The forecast is archived. Actual readings for its target window are not eligible yet; no accuracy score is available.";
    } else if (!f.matched_targets) {
      $("verification-summary").textContent = "Targets have passed, but no matching source readings have been retrieved. Refresh Fingrid data and re-run verification.";
    } else {
      const delta = f.mae_reduction_percent;
      const outcome = delta === null ? "The baseline has zero measured error; relative comparison is unavailable." :
        delta > 0 ? `LightGBM's MAE is ${fmt(delta)}% lower than the baseline on the matched targets.` :
        delta < 0 ? `LightGBM's MAE is ${fmt(-delta)}% higher than the baseline on the matched targets.` :
        "LightGBM and the baseline have equal MAE on the matched targets.";
      const bias = f.model.bias_mw;
      const biasLabel = bias > 0 ? `mean overprediction ${fmt(bias)} MW` :
        bias < 0 ? `mean underprediction ${fmt(-bias)} MW` : "no net mean bias";
      $("verification-summary").textContent = `${f.status === "complete" ? "All 96 targets verified." : "Preliminary/incomplete verification."} ${outcome} Model ${biasLabel}. ${f.missing_eligible_targets} eligible targets lack source observations.`;
    }
    for (const b of f.by_horizon) {
      const item = document.createElement("li");
      item.textContent = `${b.range} · ${b.matched}/${b.slots} measured · Model MAE: ${b.model_mae_mw === null ? "pending" : fmt(b.model_mae_mw)+" MW"} · Baseline: ${b.baseline_mae_mw === null ? "pending" : fmt(b.baseline_mae_mw)+" MW"}`;
      horizonList.append(item);
    }
    for (const old of response.forecasts.slice(0,6)) {
      const item = document.createElement("li");
      item.textContent = `${stamp(old.issued_at_utc)} · ${old.status.replaceAll("_", " ")} · ${old.matched_targets}/96 matched · Model MAE: ${old.model.mae_mw === null ? "pending" : fmt(old.model.mae_mw)+" MW"}`;
      historyList.append(item);
    }
  } catch(error) {
    label.textContent = `Verification unavailable: ${error.message}`;
    $("verification-summary").textContent = "Run gridwise.verify to regenerate the report.";
    markFreshness("verification-updated","Verification report",null,"Unable to read report.");
  }
}
$("reload-verification").addEventListener("click", updateVerification);

// Phase 14: this screen reads a persisted official benchmark. Never fetch
// dataset 166 in the browser, because its current values can be revised.
async function updateOfficialBenchmark() {
  const status=$('official-status'), history=$('official-history'), horizons=$('official-horizons');
  status.textContent='Loading archived official benchmark…';
  history.replaceChildren();horizons.replaceChildren();
  try {
    const r=await loadJSON('/api/official-benchmark');
    if(r.status!=='ok' || !r.comparisons?.length) {
      status.textContent=r.message||'No official snapshots captured yet.';
      $('official-coverage').textContent='—';
      $('official-gridwise-mae').textContent='—';
      $('official-fingrid-mae').textContent='—';
      $('official-conclusion').textContent='To start, issue a fresh GridWise forecast, then immediately run: python -m gridwise.official capture';
      markFreshness('official-updated','Official benchmark report',null,
        'Capture a forecast, then run python -m gridwise.official verify.');
      return;
    }
    const item=r.comparisons[0], stamp=formatFinland;
    markFreshness('official-updated','Official comparison recalculated',r.verified_at_utc,
      'Reload only rereads saved results. To update scores, refresh demand and run python -m gridwise.official verify.');
    status.textContent=`${r.snapshot_count} captured forecast(s) · Last checked ${stamp(r.verified_at_utc)} · Latest: ${item.status.replaceAll('_',' ')}`;
    $('official-coverage').textContent=`${item.matched_targets} of ${item.official_future_targets} available target slots`;
    $('official-gridwise-mae').textContent=item.model.mae_mw===null?'Pending':`${fmt(item.model.mae_mw)} MW`;
    $('official-fingrid-mae').textContent=item.fingrid.mae_mw===null?'Pending':`${fmt(item.fingrid.mae_mw)} MW`;
    const diff=item.model_mae_improvement_vs_fingrid_percent;
    const answer=item.matched_targets===0?'Waiting for subsequent measured demand to score these forecasts.':
      diff===null?'The Fingrid MAE is zero, so a relative improvement is not defined.':
      diff>0?`GridWise had ${fmt(diff)}% lower MAE than Fingrid on matched targets.`:
      diff<0?`GridWise had ${fmt(-diff)}% higher MAE than Fingrid on matched targets.`:
      'Both forecasts had equal MAE on matched targets.';
    $('official-conclusion').textContent=`${answer} Official values captured ${stamp(item.fingrid_captured_at_utc)}; matching measurements only. ${item.status==='complete'?'All eligible captured targets were scored.':'Incomplete horizon: results are preliminary.'}`;
    for(const bucket of item.by_horizon) {
      const li=document.createElement('li');
      li.textContent=`${bucket.range}: ${bucket.matched_targets} measured · GridWise: ${bucket.model_mae_mw===null?'pending':fmt(bucket.model_mae_mw)+' MW'} · Fingrid: ${bucket.official_mae_mw===null?'pending':fmt(bucket.official_mae_mw)+' MW'}`;
      horizons.append(li);
    }
    for(const past of r.comparisons.slice(0,6)) {
      const li=document.createElement('li');
      li.textContent=`${stamp(past.gridwise_issued_at_utc)} · ${past.status.replaceAll('_',' ')} · ${past.matched_targets}/${past.official_future_targets} scored`;
      history.append(li);
    }
  } catch(e) {
    status.textContent=`Official benchmark unavailable: ${e.message}`;
    markFreshness('official-updated','Official comparison',null,'Unable to read saved report.');
  }
}
$('reload-official').addEventListener('click',updateOfficialBenchmark);

// Phase 16 candidate: read-only forecast; no API calls for weather or training in JS.
async function updateWeatherCandidate() {
  const status = $("weather-experiment-status");
  const svg = $("weather-candidate-chart");
  svg.replaceChildren();
  status.textContent = "Loading weather-model experiment…";
  try {
    const f = await loadJSON("/api/weather-model-comparison");
    if (f.status !== "ok" || !Array.isArray(f.points) || f.points.length !== 96) {
      status.textContent = f.message || "Weather-model experiment not generated.";
      $("weather-preferred").textContent = "—";
      markFreshness("weather-updated","Weather candidate issued",null,"Run python -m gridwise.weather_forward.");
      $("weather-demand-mae").textContent = "—";
      $("weather-weather-mae").textContent = "—";
      return;
    }
    const m = f.validation_mae_mw || {};
    markFreshness("weather-updated","Weather candidate issued",f.issued_at_utc,
      "Reload only rereads the saved experiment; run python -m gridwise.weather_forward for a new one.");
    $("weather-demand-mae").textContent = `${fmt(m.demand_only)} MW`;
    $("weather-weather-mae").textContent = `${fmt(m.demand_weather)} MW`;
    $("weather-preferred").textContent = (f.preferred_strategy || "unknown").replaceAll("_", " ");
    const stamp = formatFinland(f.issued_at_utc);
    status.textContent = `Candidate issued ${stamp} · Five Finnish cities · Archived 48-hour-lead temperature predictions`;
    const diff = m.demand_only > 0 && Number.isFinite(m.demand_weather) ?
      (100 * (m.demand_only-m.demand_weather) / m.demand_only) : null;
    $("weather-experiment-explanation").textContent = diff === null
      ? "Weather-data evaluation unavailable. This candidate is separate from the verified GridWise issuance."
      : `On shared validation timestamps, weather ${diff > 0 ? "reduced" : "increased"} demand-model MAE by ${fmt(Math.abs(diff))}%. Validation selected ${(f.preferred_strategy||'').replaceAll('_',' ')} across both models and the reference baseline. These are not verified future accuracy scores; existing official forecasts are unchanged.`;
    const W=960,H=245,L=76,R=25,T=20,B=40,PW=W-L-R,PH=H-T-B;
    const series=[['demand_weather_mw','#59dfba'], ['demand_only_mw','#ffad66'], ['baseline_mw','#80c8ff']];
    const all=f.points.flatMap(p=>series.map(([k])=>p[k])).filter(Number.isFinite);
    if(!all.length) return;
    const lo=Math.min(...all),hi=Math.max(...all), pad=Math.max(150,(hi-lo)*0.13);
    const min=Math.max(0,lo-pad), max=hi+pad;
    const X=i=>L+i/(f.points.length-1)*PW;
    const Y=value=>T+(max-value)/(max-min)*PH;
    for(let i=0;i<=4;i++) {
      const y=T+i*PH/4;
      svg.append(svgElement('line',{x1:L,x2:W-R,y1:y,y2:y,class:'chart-grid'}));
      svg.append(svgElement('text',{x:L-9,y:y+4,'text-anchor':'end',class:'chart-axis'},Math.round(max-i*(max-min)/4).toLocaleString()));
      const idx=i===4?95:i*24;
      const time=finlandParts(f.points[idx].timestamp_utc);
      svg.append(svgElement('text',{x:X(idx),y:H-14,'text-anchor':'middle',class:'chart-axis'},`${time.time} ${time.zone}`));
    }
    for(const [key,color] of series) {
      const path=f.points.map((p,i)=> `${X(i).toFixed(1)},${Y(p[key]).toFixed(1)}`);
      svg.append(svgElement('polyline',{points:path.join(' '),class:'chart-line',stroke:color}));
    }
  } catch(error) {
    status.textContent = `Weather experiment unavailable: ${error.message}`;
    markFreshness("weather-updated","Weather candidate",null,"Unable to read saved experiment.");
  }
}
$("reload-weather-candidate").addEventListener("click",updateWeatherCandidate);

// Phase 17: verification is generated separately; this UI never estimates
// actual readings, retrains, or fetches live weather data.
async function updateWeatherVerification() {
  const status=$('weather-verification-status');
  const horizon=$('weather-verification-horizons');
  const history=$('weather-verification-history');
  horizon.replaceChildren(); history.replaceChildren();
  status.textContent='Loading saved weather-candidate verification…';
  try {
    const report=await loadJSON('/api/weather-forecast-verification');
    if(report.status !== 'ok' || !report.forecasts?.length) {
      status.textContent=report.message||'No archived weather candidates have been verified.';
      $('weather-verification-coverage').textContent='—';
      $('weather-verification-weather-mae').textContent='—';
      $('weather-verification-demand-mae').textContent='—';
      $('weather-verification-summary').textContent='Issue a weather-model candidate, refresh measured demand, and run python -m gridwise.weather_verify.';
      markFreshness('weather-verification-updated','Weather verification recalculated',report.verified_at_utc,
        'Reload only rereads the report; run python -m gridwise.weather_verify to calculate it.');
      return;
    }
    const item=report.forecasts[0];
    markFreshness('weather-verification-updated','Weather verification recalculated',report.verified_at_utc,
      'Reload only rereads the saved report; refresh demand and run python -m gridwise.weather_verify for new scores.');
    status.textContent=`${report.forecast_count} archived candidate(s) · Latest ${formatFinland(item.issued_at_utc)} · ${item.status.replaceAll('_',' ')}`;
    $('weather-verification-coverage').textContent=`${item.matched_targets} of 96 targets`;
    const metrics=item.metrics;
    $('weather-verification-weather-mae').textContent=metrics.demand_weather.mae_mw===null?'Pending':`${fmt(metrics.demand_weather.mae_mw)} MW`;
    $('weather-verification-demand-mae').textContent=metrics.demand_only.mae_mw===null?'Pending':`${fmt(metrics.demand_only.mae_mw)} MW`;
    if(!item.matched_targets) {
      $('weather-verification-summary').textContent='No eligible measured targets yet. Forecasts are archived; only later published readings can be scored.';
    } else {
      const delta=item.weather_mae_reduction_vs_demand_only_pct;
      const result=delta===null?'Relative improvement is undefined for a zero-error comparator.' :
        delta>0?`Weather lowered MAE by ${fmt(delta)}% versus demand-only on matched targets.` :
        delta<0?`Weather raised MAE by ${fmt(-delta)}% versus demand-only on matched targets.` :
        'Both demand models had the same MAE on matched targets.';
      const bias=metrics.demand_weather.bias_mw;
      const drift=bias>0?`mean overprediction ${fmt(bias)} MW`:
        bias<0?`mean underprediction ${fmt(-bias)} MW`:'zero mean bias';
      const baseline=metrics.baseline.mae_mw===null?'pending':`${fmt(metrics.baseline.mae_mw)} MW`;
      $('weather-verification-summary').textContent=`${item.status==='complete'?'Complete 24-hour window.':'Preliminary/incomplete window.'} ${result} Weather model ${drift}. Baseline MAE: ${baseline}. ${item.missing_eligible_targets} eligible measurements missing.`;
    }
    for(const bucket of item.by_horizon) {
      const li=document.createElement('li');
      const m=bucket.metrics;
      li.textContent=`${bucket.range}: ${bucket.matched_targets}/${bucket.total_targets} measured · Weather ${m.demand_weather.mae_mw===null?'pending':fmt(m.demand_weather.mae_mw)+' MW'} · Demand-only ${m.demand_only.mae_mw===null?'pending':fmt(m.demand_only.mae_mw)+' MW'} · Baseline ${m.baseline.mae_mw===null?'pending':fmt(m.baseline.mae_mw)+' MW'}`;
      horizon.append(li);
    }
    for(const old of report.forecasts.slice(0,8)) {
      const li=document.createElement('li');
      const mae=old.metrics.demand_weather.mae_mw;
      li.textContent=`${formatFinland(old.issued_at_utc)} · ${old.status.replaceAll('_',' ')} · ${old.matched_targets}/96 measured · Weather MAE ${mae===null?'pending':fmt(mae)+' MW'}`;
      history.append(li);
    }
  } catch(error) {
    status.textContent=`Weather verification unavailable: ${error.message}`;
    $('weather-verification-summary').textContent='Run python -m gridwise.weather_verify to regenerate the report.';
    markFreshness('weather-verification-updated','Weather verification',null,'Unable to read saved report.');
  }
}
$('reload-weather-verification').addEventListener('click',updateWeatherVerification);

// Phase 20: display saved issuance-specific analysis; never recalculate in browser.
let failureReport = null;
function showFailureIssuance() {
  const id=$('failure-issuance').value;
  const item=failureReport?.issuances?.find(x=>x.forecast_id===id);
  const horizons=$('failure-horizons'),worst=$('failure-worst'), flags=$('failure-flags');
  const hours=$('failure-hours'),levels=$('failure-levels');
  horizons.replaceChildren(); worst.replaceChildren(); flags.replaceChildren(); hours.replaceChildren(); levels.replaceChildren();
  if(!item) {
    $('failure-coverage').textContent='—'; $('failure-mae').textContent='—';
    $('failure-bias').textContent='—'; $('failure-summary').textContent='No analysis record selected.';
    return;
  }
  const m=item.methods[item.focus_method];
  $('failure-coverage').textContent=`${item.coverage.matched}/${item.coverage.eligible} eligible (${item.coverage.total} total)`;
  $('failure-mae').textContent=m.mae_mw===null?'Pending':`${fmt(m.mae_mw)} MW`;
  $('failure-bias').textContent=m.bias_mw===null?'Pending':`${m.bias_mw>=0?'+':''}${fmt(m.bias_mw)} MW`;
  const modelName=item.focus_method.replaceAll('_',' ');
  const state=item.status.replaceAll('_',' ');
  const duplicate=item.identical_prediction_to?' An identical archived prediction curve exists.':'';
  $('failure-summary').textContent=`${item.kind==='weather'?'Weather-candidate':'Demand-only'} issuance · ${state} · ${modelName}. Positive bias means overprediction; negative means underprediction.${duplicate}`;
  for(const bucket of item.by_horizon) {
    const li=document.createElement('li');
    const mae=bucket.mae_by_method?.[item.focus_method];
    const bias=bucket.bias_by_method?.[item.focus_method];
    li.textContent=`${bucket.range}: ${bucket.matched}/${bucket.total} measured · MAE ${mae===null?'pending':fmt(mae)+' MW'} · Bias ${bias===null?'pending':(bias>=0?'+':'')+fmt(bias)+' MW'}`;
    horizons.append(li);
  }
  for(const x of item.largest_errors || []) {
    const li=document.createElement('li');
    li.textContent=`${formatFinland(x.timestamp_utc)} · Error ${x.signed_error_mw>=0?'+':''}${fmt(x.signed_error_mw)} MW · Actual ${fmt(x.actual_mw)} MW`;
    worst.append(li);
  }
  const localHourly = Array.isArray(item.by_finland_hour);
  const hourRows = localHourly ? item.by_finland_hour : (item.by_utc_hour||[]);
  $('failure-hour-heading').textContent=localHourly
    ? 'Finland local hours with largest average errors'
    : 'UTC hours (rerun analysis to enable Finnish hours)';
  const rankedHours=[...hourRows].filter(h=>typeof h.mae_by_method?.[item.focus_method]==='number')
    .sort((a,b)=>b.mae_by_method[item.focus_method]-a.mae_by_method[item.focus_method]).slice(0,5);
  for(const hour of rankedHours) {
    const li=document.createElement('li');
    const hourNo=localHourly?hour.finland_hour:hour.utc_hour;
    li.textContent=`${String(hourNo).padStart(2,'0')}:00 ${localHourly?'Finland local':'UTC'} · MAE ${fmt(hour.mae_by_method[item.focus_method])} MW · ${hour.matched} target(s)`;
    hours.append(li);
  }
  for(const level of item.by_actual_demand_level||[]) {
    const li=document.createElement('li');
    const name=level.group==='above_median'?'Above':'At/below';
    const value=level.mae_by_method?.[item.focus_method];
    li.textContent=`${name} this window's median (${fmt(level.threshold_mw)} MW): ${level.matched} measured · MAE ${value===null?'pending':fmt(value)+' MW'}`;
    levels.append(li);
  }
  for(const value of item.flags || []) {
    const li=document.createElement('li');li.textContent=value;flags.append(li);
  }
  if(!item.largest_errors?.length){const li=document.createElement('li');li.textContent='No eligible measured targets yet.';worst.append(li);}
}
async function updateFailureAnalysis() {
  const previous=$('failure-issuance').value;
  try {
    const r=await loadJSON('/api/failure-analysis');
    failureReport=r;
    markFreshness('failure-updated','Failure analysis recalculated',r.analyzed_at_utc,
      'Reload only rereads the report; run python -m gridwise.failure_analysis for updated measurements.');
    const picker=$('failure-issuance'); picker.replaceChildren();
    if(r.status!=='ok'||!r.issuances?.length){
      $('failure-status').textContent=r.message||'No archived forecasts analyzed yet.';
      const opt=document.createElement('option');opt.value='';opt.textContent='No saved diagnostics';picker.append(opt);
      showFailureIssuance();return;
    }
    $('failure-status').textContent=`${r.issuance_count} archived issuances analyzed separately; no pooled headline accuracy. Select an issuance below.`;
    for(const item of r.issuances){
      const opt=document.createElement('option');opt.value=item.forecast_id;
      opt.textContent=`${formatFinland(item.issued_at_utc)} · ${item.kind==='weather'?'Weather':'Demand'} · ${item.status.replaceAll('_',' ')}`;
      picker.append(opt);
    }
    picker.value=r.issuances.some(x=>x.forecast_id===previous)?previous:r.issuances[0].forecast_id;
    showFailureIssuance();
  } catch(error){
    $('failure-status').textContent=`Failure analysis unavailable: ${error.message}`;
    markFreshness('failure-updated','Failure analysis',null,'Unable to read report.');
  }
}
$('failure-issuance').addEventListener('change',showFailureIssuance);
$('reload-failure').addEventListener('click',updateFailureAnalysis);

async function updateLevelShift(){
  const status=$('level-shift-status');
  const monthly=$('level-shift-months'), method=$('level-shift-method');
  monthly.replaceChildren(); method.replaceChildren();
  try {
    const r=await loadJSON('/api/level-shift');
    markFreshness('level-shift-updated','Level-shift experiment recalculated',r.evaluated_at_utc,
      'Reload only reads the saved report; run python -m gridwise.level_shift for a new evaluation.');
    if(r.status!=='evaluated'){
      status.textContent=r.message||'No level-shift experiment saved yet.';
      $('level-shift-original').textContent='—';
      $('level-shift-candidate').textContent='—';
      $('level-shift-change').textContent='—';
      return;
    }
    const p=r.selected_parameters, later=r.later_period;
    const orig=later.uncorrected_reference?.mae_mw, corr=later.candidate?.mae_mw;
    $('level-shift-original').textContent=`${fmt(orig)} MW`;
    $('level-shift-candidate').textContent=`${fmt(corr)} MW`;
    const change=later.mae_change_percent;
    $('level-shift-change').textContent=typeof change==='number'?`${change>=0?'+':''}${fmt(change,2)}% reduction`:'—';
    status.textContent=`${r.selection_period.coverage.valid_issuances} calibration issuances and ${later.coverage.valid_issuances} later checking issuances; ${later.coverage.paired_target_rows} shared measured targets.`;
    $('level-shift-parameters').textContent=`Chosen from January–March 2026: ${p.baseline.replaceAll('_',' ')}, correction strength ${p.alpha}, decay ${p.decay_hours} hours; capped at ±${fmt(p.offset_cap_mw,0)} MW.`;
    const bullets=[
      `Every simulated daily issuance predicts the next 96 quarter-hour slots, starting after the issuance time.`,
      `Each correction is calculated only from already available demand; no future target reading is a feature.`,
      `Original reference and corrected candidate are evaluated on identical timestamps.`,
      `A positive reduction is an improvement; a negative value means the correction increased errors.`
    ];
    for(const line of bullets){const li=document.createElement('li');li.textContent=line;method.append(li);}
    for(const item of later.by_month||[]){
      const li=document.createElement('li');
      li.textContent=`${item.month}: ${item.issuances} issues · Reference ${fmt(item.uncorrected_reference.mae_mw)} MW · Corrected ${fmt(item.candidate.mae_mw)} MW`;
      monthly.append(li);
    }
  }catch(error){
    status.textContent=`Level-shift diagnostic unavailable: ${error.message}`;
    markFreshness('level-shift-updated','Level-shift diagnostic',null,'Saved report is missing or invalid.');
  }
}
$('reload-level-shift').addEventListener('click',updateLevelShift);

let shadowReport=null;
function showShadowIssuance(){
  const record=shadowReport?.issuances?.find(x=>x.forecast_id===$('shadow-issuance').value);
  const horizon=$('shadow-horizons');horizon.replaceChildren();
  if(!record){
    $('shadow-coverage').textContent='—';$('shadow-uncorrected').textContent='—';
    $('shadow-corrected').textContent='—';$('shadow-conclusion').textContent='No shadow issuance selected.';
    return;
  }
  $('shadow-coverage').textContent=`${record.matched_targets}/${record.total_targets} targets (${record.eligible_targets} eligible)`;
  $('shadow-uncorrected').textContent=record.uncorrected.mae_mw===null?'Pending':`${fmt(record.uncorrected.mae_mw)} MW`;
  $('shadow-corrected').textContent=record.corrected.mae_mw===null?'Pending':`${fmt(record.corrected.mae_mw)} MW`;
  if(record.matched_targets===0){
    $('shadow-conclusion').textContent='No eligible published measurements yet; this is a pending point-in-time shadow forecast.';
  }else{
    const d=record.mae_reduction_percent;
    const comparison=d===null?'The reference MAE is zero, so no percentage change is available.':
      d>0?`The correction reduced MAE by ${fmt(d,2)}% on matched targets.`:
      d<0?`The correction increased MAE by ${fmt(-d,2)}% on matched targets.`:
      'The correction and reference had equal MAE on matched targets.';
    $('shadow-conclusion').textContent=`${comparison} Status: ${record.status.replaceAll('_',' ')}; ${record.missing_eligible_targets} eligible observations missing. These results are ${record.status==='complete'?'for one complete issuance':'preliminary'}.`;
  }
  for(const b of record.by_horizon){
    const li=document.createElement('li');
    li.textContent=`${b.range}: ${b.matched_targets}/${b.total_targets} measured · Original ${b.uncorrected.mae_mw===null?'pending':fmt(b.uncorrected.mae_mw)+' MW'} · Corrected ${b.corrected.mae_mw===null?'pending':fmt(b.corrected.mae_mw)+' MW'}`;
    horizon.append(li);
  }
}
async function updateShadow(){
  const picker=$('shadow-issuance'),history=$('shadow-history'),previous=picker.value;
  picker.replaceChildren();history.replaceChildren();
  try{
    const r=await loadJSON('/api/level-shift-shadow');shadowReport=r;
    markFreshness('shadow-updated','Shadow verification recalculated',r.verified_at_utc,
      'Reload only rereads the report; run python -m gridwise.level_shift_shadow verify for updated scores.');
    if(r.status!=='ok'||!r.issuances?.length){
      $('shadow-status').textContent=r.message||'No archived shadow issuances yet. Run the issue command first.';
      const o=document.createElement('option');o.value='';o.textContent='No archived shadow issuances';picker.append(o);
      showShadowIssuance();return;
    }
    $('shadow-status').textContent=`${r.issuance_count} shadow issuance(s) evaluated independently. No pooled live-performance claim.`;
    for(const x of r.issuances){
      const o=document.createElement('option');o.value=x.forecast_id;
      o.textContent=`${formatFinland(x.issued_at_utc)} · ${x.status.replaceAll('_',' ')}`;picker.append(o);
      const li=document.createElement('li');
      li.textContent=`${formatFinland(x.issued_at_utc)} · ${x.status.replaceAll('_',' ')} · ${x.matched_targets}/96 matched · Corrected MAE ${x.corrected.mae_mw===null?'pending':fmt(x.corrected.mae_mw)+' MW'}`;
      history.append(li);
    }
    picker.value=r.issuances.some(x=>x.forecast_id===previous)?previous:r.issuances[0].forecast_id;
    showShadowIssuance();
  }catch(error){
    $('shadow-status').textContent=`Shadow verification unavailable: ${error.message}`;
    markFreshness('shadow-updated','Shadow verification',null,'Saved report unavailable.');
    showShadowIssuance();
  }
}
$('shadow-issuance').addEventListener('change',showShadowIssuance);
$('reload-shadow').addEventListener('click',updateShadow);

// Phase 28: read-only, nonpooled prospective experiment dashboard.
let overviewReport=null;
const overviewLabels={uncorrected:"Uncorrected blend",corrected:"Level-shift correction",six_hour:"Six-hour correction",learned:"Frozen learned model"};
function overviewScore(x){return x?.mae_mw===null||x?.mae_mw===undefined?"Pending":`${fmt(x.mae_mw)} MW`;}
function showOverviewIssuance(){
  const selected=$('overview-issuance').value;
  const methods=$('overview-methods'),horizons=$('overview-horizons');
  methods.replaceChildren();horizons.replaceChildren();
  const [cohortId,id]=selected.split('|');
  const cohort=overviewReport?.cohorts?.find(x=>x.id===cohortId);
  const record=cohort?.issuances?.find(x=>x.forecast_id===id);
  if(!record){$('overview-selected').textContent='No archived forecast selected.';return;}
  const eligible=record.eligible_targets, matched=record.matched_targets;
  $('overview-selected').textContent=`${cohort.label} · ${formatFinland(record.issued_at_utc)} · ${record.status.replaceAll('_',' ')} · ${matched}/96 measured (${eligible} eligible). ${record.nonoverlapping?'Nonoverlapping issuance.':'Overlapping prior issuance; excluded from aggregate.'} ${record.status==='complete'?'A complete forecast.':'Any shown MAE is preliminary or pending.'}`;
  for(const name of cohort.methods){
    const li=document.createElement('li');li.textContent=`${overviewLabels[name]||name}: ${overviewScore(record.methods[name])} · RMSE ${record.methods[name].rmse_mw===null?'pending':fmt(record.methods[name].rmse_mw)+' MW'} · Bias ${record.methods[name].bias_mw===null?'pending':fmt(record.methods[name].bias_mw)+' MW'}`;methods.append(li);
  }
  for(const bucket of record.by_horizon){
    const li=document.createElement('li');
    li.textContent=`${bucket.range} · ${bucket.matched_targets}/24 observed · ${cohort.methods.map(name=>`${overviewLabels[name]||name}: ${overviewScore(bucket.methods[name])}`).join(' · ')}`;
    horizons.append(li);
  }
}
function renderOverviewCohorts(r){
  const holder=$('overview-cohorts');holder.replaceChildren();
  for(const cohort of r.cohorts||[]){
    const card=document.createElement('article');card.className='overview-cohort';
    const title=document.createElement('h3');title.textContent=cohort.label;card.append(title);
    const meta=document.createElement('p');meta.className='overview-meta';
    meta.textContent=`${cohort.issuance_count} archived · ${cohort.complete_count} complete · ${cohort.independent_complete_count} independent complete · ${cohort.overlap_excluded_count} overlap(s) excluded`;
    card.append(meta);
    if(!cohort.independent_complete_count){
      const p=document.createElement('p');p.className='overview-no-aggregate';
      p.textContent='Awaiting at least one complete nonoverlapping 24-hour forecast. Pending or partial results are not counted.';card.append(p);
    }else{
      const scores=cohort.methods.map(method=>cohort.aggregate_mae_mw[method]);
      const max=Math.max(...scores,1);
      for(const method of cohort.methods){
        const line=document.createElement('div');line.className='overview-method-row';
        const row=document.createElement('div');row.className='overview-values';
        const label=document.createElement('span');label.textContent=overviewLabels[method]||method;
        const strong=document.createElement('strong');strong.textContent=`${fmt(cohort.aggregate_mae_mw[method])} MW MAE`;
        row.append(label,strong);line.append(row);
        const bar=document.createElement('div');bar.className='overview-bar';
        const fill=document.createElement('span');fill.style.width=`${Math.max(1,cohort.aggregate_mae_mw[method]/max*100)}%`;
        bar.append(fill);line.append(bar);card.append(line);
      }
    }
    holder.append(card);
  }
}
async function updateShadowOverview(){
  const picker=$('overview-issuance'),previous=picker.value;
  picker.replaceChildren();overviewReport=null;
  try{
    const r=await loadJSON('/api/shadow-overview');overviewReport=r;
    markFreshness('overview-updated','Unified evaluation calculated',r.generated_at_utc,
      'Refresh measured demand, then run python -m gridwise.shadow_overview to recalculate.');
    if(r.status!=='ok'&&r.status!=='no_issuances'){
      $('overview-status').textContent=r.message||'Generate the local prospective overview first.';
      $('overview-cohorts').replaceChildren();showOverviewIssuance();return;
    }
    renderOverviewCohorts(r);
    const total=r.cohorts.reduce((sum,c)=>sum+c.issuance_count,0);
    $('overview-status').textContent=`${total} archived shadow forecasts across ${r.cohorts.length} separate cohorts. ${r.stale_measurements?'Measurements have changed since this report was generated; rerun the overview command.':'Only saved, later-published measurements are scored.'}`;
    for(const c of r.cohorts){
      for(const record of c.issuances){
        const opt=document.createElement('option');opt.value=`${c.id}|${record.forecast_id}`;
        opt.textContent=`${c.id==='learned'?'Learned':'Level-shift'} · ${formatFinland(record.issued_at_utc)} · ${record.status.replaceAll('_',' ')} · ${record.matched_targets}/96`;
        picker.append(opt);
      }
    }
    if([...picker.options].some(x=>x.value===previous)) picker.value=previous;
    showOverviewIssuance();
  }catch(error){
    $('overview-status').textContent=`Prospective overview unavailable: ${error.message}`;
    $('overview-cohorts').replaceChildren();
    markFreshness('overview-updated','Unified evaluation',null,'Saved overview unavailable.');
    showOverviewIssuance();
  }
}
$('overview-issuance').addEventListener('change',showOverviewIssuance);
$('reload-overview').addEventListener('click',updateShadowOverview);


// Phase 30: display saved local health evidence; no API-side workers.
async function updateShadowHealth(){
  const facts=$('health-facts'),checks=$('health-checks');
  facts.replaceChildren();checks.replaceChildren();
  try{
    const r=await loadJSON('/api/shadow-health');
    markFreshness('health-updated','Health report calculated',r.generated_at_utc,
      'Run python -m gridwise.shadow_health report to recompute locally.');
    if(!['healthy','attention','blocked'].includes(r.status)){
      $('health-status').textContent=r.message||'Run the local health report first.';
      return;
    }
    $('health-status').textContent=`${r.status.toUpperCase()} · ${r.checks.filter(c=>c.status==='critical').length} critical, ${r.checks.filter(c=>c.status==='warning').length} warning checks.${r.report_stale?' This saved report is older than 36 hours; rerun it.':''}`;
    const summary=r.summary||{};
    for(const [name,value] of [
      ['Latest measured demand',summary.latest_measurement_utc?formatFinland(summary.latest_measurement_utc):'Not available'],
      ['Independent learned forecasts',summary.completed_learned??'Not calculated'],
      ['Last Phase 29 run',summary.latest_run_status||'No audit']
    ]){
      const card=document.createElement('div'),label=document.createElement('small'),strong=document.createElement('strong');
      label.textContent=name;strong.textContent=String(value);card.append(label,strong);facts.append(card);
    }
    for(const check of r.checks){
      const item=document.createElement('li'),heading=document.createElement('strong'),body=document.createElement('span');
      heading.textContent=`${check.status} · ${check.id.replaceAll('_',' ')}`;
      body.textContent=check.message;item.append(heading,body);checks.append(item);
    }
  }catch(error){
    $('health-status').textContent=`Saved health report unavailable: ${error.message}`;
    markFreshness('health-updated','Shadow health report',null,'Run the local Phase 30 report command.');
  }
}
$('reload-health').addEventListener('click',updateShadowHealth);

loadDeploymentInfo();updateShadow();updateEvidenceTimeline();updateLevelShift();updateShadowOverview();updateShadowHealth();updateSummary();updateRecentStatus();updateChart();updateForwardForecast();updateVerification();updateOfficialBenchmark();updateWeatherCandidate();updateWeatherVerification();updateFailureAnalysis();


// Phase 32: rendered entirely from the SAVED Phase 31-derived timeline.
// This UI makes no forecasting, verification or archive modification requests.
let timelineReport=null;
const timelineName={uncorrected:'Uncorrected blend',corrected:'Level-shift correction',six_hour:'Six-hour correction',learned:'Frozen learned model'};
function timelineValue(v){return v===null||v===undefined?'—':`${v>0?'+':''}${fmt(v)} MW`;}
function timelineSVG(tag, attributes={}){
  const node=document.createElementNS('http://www.w3.org/2000/svg',tag);
  for(const [key,value] of Object.entries(attributes)) node.setAttribute(key,String(value));
  return node;
}
function timelineSVGText(parent,x,y,value,anchor='middle'){
  const label=timelineSVG('text',{x,y,fill:'#b9cfdd','font-size':12,'text-anchor':anchor});
  label.textContent=value;parent.append(label);return label;
}
function timelineChart(svg,records,field,kind){
  svg.replaceChildren();
  const pts=records.filter(x=>x.included&&x[field]!==null);
  if(!pts.length){timelineSVGText(svg,360,114,'Waiting for completed, independent 24-hour forecasts');return;}
  // Show the latest 45 days, retaining running averages over ALL prior days.
  const visible=pts.slice(-45), nums=visible.map(x=>x[field]);
  const cap=Math.max(15,...nums.map(x=>Math.abs(x)))*1.13;
  const left=65,right=685,top=18,bottom=188,w=right-left,h=bottom-top;
  const sy=y=>top+(cap-y)/(2*cap)*h;
  for(let i=-2;i<=2;i++){
    const value=i*cap/2,y=sy(value);
    const line=timelineSVG('line',{x1:left,y1:y,x2:right,y2:y,stroke:i===0?'#adc5d8':'#253c51','stroke-width':i===0?1.5:1});
    svg.append(line);timelineSVGText(svg,left-8,y+4,`${Math.round(value)} MW`,'end');
  }
  const x=i=>left+w*(i+.5)/visible.length;
  if(kind==='daily'){
    for(let i=0;i<visible.length;i++){
      const p=visible[i],value=p[field],width=Math.max(2,Math.min(35,w/visible.length*.7));
      const y=Math.min(sy(0),sy(value)),height=Math.max(1,Math.abs(sy(value)-sy(0)));
      const rect=timelineSVG('rect',{x:x(i)-width/2,y,width,height,rx:2,fill:value>0?'#d88180':'#52b9ad'});
      const title=timelineSVG('title');title.textContent=`${formatFinland(p.issued_at_utc)} · ${timelineValue(value)}`;rect.append(title);svg.append(rect);
    }
  }else{
    const path=visible.map((p,i)=>`${i?'L':'M'}${x(i).toFixed(2)},${sy(p[field]).toFixed(2)}`).join(' ');
    svg.append(timelineSVG('path',{d:path,stroke:'#8bd7ee','stroke-width':2.5,fill:'none','stroke-linejoin':'round'}));
    visible.forEach((p,i)=>{
      const dot=timelineSVG('circle',{cx:x(i),cy:sy(p[field]),r:visible.length<14?4:2.6,fill:'#8bd7ee'});
      const title=timelineSVG('title');title.textContent=`${formatFinland(p.issued_at_utc)} · ${timelineValue(p[field])}`;dot.append(title);svg.append(dot);
    });
  }
  timelineSVGText(svg,left,bottom+24,formatFinland(visible[0].issued_at_utc).split(',')[0],'start');
  if(visible.length>1)timelineSVGText(svg,right,bottom+24,formatFinland(visible.at(-1).issued_at_utc).split(',')[0],'end');
}
function showEvidenceTimeline(){
  const cohort=timelineReport?.cohorts?.find(x=>x.id===$('timeline-cohort').value);
  const pair=cohort?.comparisons?.find((_,i)=>String(i)===$('timeline-comparison').value);
  const facts=$('timeline-facts'),history=$('timeline-history');facts.replaceChildren();history.replaceChildren();
  if(!cohort||!pair){
    $('timeline-daily').replaceChildren();$('timeline-cumulative').replaceChildren();
    $('timeline-window').textContent='Generate Phase 31 and Phase 32 reports to show paired history.';return;
  }
  const metric=[
    ['Complete independent issues',`${pair.completed_issuances} / ${cohort.minimum_issuances_for_exploratory_interval} exploratory minimum`],
    ['Wins / losses / ties',`${pair.wins} / ${pair.losses} / ${pair.ties}`],
    ['Mean paired MAE change',timelineValue(pair.mean_delta_mae_mw)],
    ['Assessment',pair.assessment.replaceAll('_',' ')]];
  for(const [key,val] of metric){
    const item=document.createElement('div'),lab=document.createElement('small'),value=document.createElement('strong');
    lab.textContent=key;value.textContent=val;item.append(lab,value);facts.append(item);
  }
  timelineChart($('timeline-daily'),pair.series,'delta_mae_mw','daily');
  timelineChart($('timeline-cumulative'),pair.series,'running_mean_delta_mae_mw','cumulative');
  const all=pair.series.filter(x=>x.included);
  $('timeline-window').textContent=`Charts show the latest ${Math.min(45,all.length)} of ${all.length} completed independent issues. ${cohort.pending_or_incomplete_issuances} pending/incomplete; ${cohort.overlaps_excluded} overlapping. Negative paired MAE changes are improvements.`;
  for(const entry of pair.series.slice(-8).reverse()){
    const li=document.createElement('li'),date=document.createElement('strong'),description=document.createElement('span');
    date.textContent=formatFinland(entry.issued_at_utc);
    description.textContent=entry.included
      ?`Complete · 96/96 · daily change ${timelineValue(entry.delta_mae_mw)} · running mean ${timelineValue(entry.running_mean_delta_mae_mw)} · wins ${entry.cumulative_wins}, losses ${entry.cumulative_losses}`
      :`${entry.status.replaceAll('_',' ')} · ${entry.matched_targets}/96 targets · excluded: ${entry.excluded_reason?.replaceAll('_',' ')||'not complete'}`;
    li.append(date,description);history.append(li);
  }
  if(!pair.series.length){const li=document.createElement('li');li.textContent='No archived issuances yet.';history.append(li);}
}
function updateTimelinePairs(){
  const select=$('timeline-comparison'),previous=select.value;
  select.replaceChildren();
  const cohort=timelineReport?.cohorts?.find(x=>x.id===$('timeline-cohort').value);
  if(cohort){cohort.comparisons.forEach((pair,i)=>{
    const opt=document.createElement('option');opt.value=String(i);
    opt.textContent=`${timelineName[pair.candidate]||pair.candidate} vs ${timelineName[pair.reference]||pair.reference}`;
    select.append(opt);
  });}
  if([...select.options].some(o=>o.value===previous))select.value=previous;
  // Prefer the learned correction vs the uncorrected baseline, if present.
  else if(cohort?.id==='learned'){
    const idx=cohort.comparisons.findIndex(p=>p.candidate==='learned'&&p.reference==='uncorrected');
    if(idx>=0)select.value=String(idx);
  }
  showEvidenceTimeline();
}
async function updateEvidenceTimeline(){
  try{
    const r=await loadJSON('/api/prospective-timeline');
    if(!['current','stale_evidence'].includes(r.status)){
      timelineReport=null;
      $('timeline-status').textContent=r.message||'Generate the local Phase 32 report first.';
      $('timeline-cohort').replaceChildren();updateTimelinePairs();return;
    }
    timelineReport=r;
    markFreshness('timeline-updated','Longitudinal report calculated',r.generated_at_utc,
      'Rerun Phase 31 and Phase 32 locally after measurement refresh.');
    $('timeline-status').textContent=`${r.status==='current'&&!r.report_stale?'Saved evidence is current.':'Saved evidence is stale; rerun Phase 29 verification, Phase 31, then Phase 32.'} Independent daily paired comparisons; research only.`;
    const picker=$('timeline-cohort'),previous=picker.value;picker.replaceChildren();
    r.cohorts.forEach(c=>{
      const opt=document.createElement('option');opt.value=c.id;
      opt.textContent=c.id==='learned'?'Phase 27 · Frozen learned':'Phase 22 · Level-shift';picker.append(opt);
    });
    picker.value=[...picker.options].some(o=>o.value===previous)?previous:'learned';
    updateTimelinePairs();
  }catch(error){
    timelineReport=null;
    $('timeline-status').textContent=`Longitudinal report unavailable: ${error.message}`;
    $('timeline-cohort').replaceChildren();updateTimelinePairs();
    markFreshness('timeline-updated','Longitudinal evaluation',null,'Generate Phase 32 report locally.');
  }
}
$('timeline-cohort').addEventListener('change',updateTimelinePairs);
$('timeline-comparison').addEventListener('change',showEvidenceTimeline);
$('reload-timeline').addEventListener('click',updateEvidenceTimeline);

updateEvidenceTimeline();

// Phase38: read the saved, independently verified Phase36 sidecar timeline ONLY.
let cautiousReport=null;
const cautiousLabel={uncorrected:'Uncorrected blend',learned:'Frozen learned',cautious:'Cautious ±150 MW'};
function showCautiousTimeline(){
  const comparison=cautiousReport?.comparisons?.find((_,i)=>String(i)===$('cautious-comparison').value);
  const facts=$('cautious-facts'),history=$('cautious-history');
  facts.replaceChildren();history.replaceChildren();
  if(!comparison){
    $('cautious-daily').replaceChildren();$('cautious-cumulative').replaceChildren();
    $('cautious-window').textContent='Run the local Phase 36 and Phase 38 reports to show paired candidate history.';
    return;
  }
  const metrics=[
    ['Complete paired days',`${comparison.completed_issuances} / ${cautiousReport.minimum_issuances_for_exploration}`],
    ['Wins / losses / ties',`${comparison.wins} / ${comparison.losses} / ${comparison.ties}`],
    ['Mean paired MAE change',timelineValue(comparison.mean_delta_mae_mw)],
    ['Missing prospective sidecars',String(cautiousReport.missing_sidecars_after_start)]];
  metrics.forEach(([key,value])=>{
    const div=document.createElement('div'),lab=document.createElement('small'),strong=document.createElement('strong');
    lab.textContent=key;strong.textContent=value;div.append(lab,strong);facts.append(div);
  });
  timelineChart($('cautious-daily'),comparison.series,'delta_mae_mw','daily');
  timelineChart($('cautious-cumulative'),comparison.series,'running_mean_delta_mae_mw','cumulative');
  const complete=comparison.series.filter(x=>x.included).length;
  $('cautious-window').textContent=`${complete} complete independent paired days; ${cautiousReport.pending_or_excluded_issuances} incomplete or excluded; ${cautiousReport.historical_original_issuances_excluded} pre-trial originals excluded. Negative values mean improvement. This is exploratory evidence, not deployment approval.`;
  comparison.series.slice(-8).reverse().forEach(x=>{
    const li=document.createElement('li'),date=document.createElement('strong'),detail=document.createElement('span');
    date.textContent=formatFinland(x.issued_at_utc);
    detail.textContent=x.included
      ?`Complete · 96/96 · MAE change ${timelineValue(x.delta_mae_mw)} · running ${timelineValue(x.running_mean_delta_mae_mw)} · wins ${x.cumulative_wins}, losses ${x.cumulative_losses}`
      :`${x.status.replaceAll('_',' ')} · ${x.matched_targets}/96 targets · excluded: ${(x.excluded_reason||'not complete').replaceAll('_',' ')}`;
    li.append(date,detail);history.append(li);
  });
  if(!comparison.series.length){const li=document.createElement('li');li.textContent='No cautious candidate sidecars yet.';history.append(li);}
}
async function updateCautiousTimeline(){
  try{
    const result=await loadJSON('/api/cautious-timeline');
    if(!['current','stale_evidence'].includes(result.status)){
      cautiousReport=null;
      $('cautious-status').textContent=result.message||'Generate Phase 38 report locally.';
      $('cautious-comparison').replaceChildren();showCautiousTimeline();return;
    }
    cautiousReport=result;
    markFreshness('cautious-updated','Cautious model evaluation',result.generated_at_utc,
      'Regenerate Phase 38 after Phase 29 verification and Phase 36 evaluation.');
    $('cautious-status').textContent=`${result.status==='current'&&!result.report_stale?'Saved evaluation is current.':'Saved evaluation may be stale; regenerate Phase 36 then Phase 38.'} Only contemporaneous Phase 36 sidecars are included.`;
    const menu=$('cautious-comparison'),previous=menu.value;menu.replaceChildren();
    result.comparisons.forEach((c,i)=>{
      const opt=document.createElement('option');opt.value=String(i);
      opt.textContent=`${cautiousLabel[c.candidate]} vs ${cautiousLabel[c.reference]}`;menu.append(opt);
    });
    menu.value=[...menu.options].some(o=>o.value===previous)?previous:'0';
    showCautiousTimeline();
  }catch(error){
    cautiousReport=null;
    $('cautious-status').textContent=`Cautious timeline unavailable: ${error.message}`;
    $('cautious-comparison').replaceChildren();showCautiousTimeline();
    markFreshness('cautious-updated','Cautious timeline',null,'Generate Phase 38 report locally.');
  }
}
$('cautious-comparison').addEventListener('change',showCautiousTimeline);
$('reload-cautious').addEventListener('click',updateCautiousTimeline);
updateCautiousTimeline();


// Phase 39: saved, provenance-checked threshold alerts. No model or archive calls.
async function updateForecastAlerts(){
  const facts=$('alerts-facts'),list=$('alerts-list');
  facts.replaceChildren();list.replaceChildren();
  try{
    const result=await loadJSON('/api/forecast-alerts');
    if(!['current','stale_evidence'].includes(result.status)){
      $('alerts-status').textContent=result.message||'Generate Phase 39 report locally.';
      markFreshness('alerts-updated','Forecast reliability alerts',null,'Generate Phase 39 report locally.');
      return;
    }
    $('alerts-status').textContent=result.status==='current'&&!result.report_stale
      ? 'Saved alert evidence is current. Pending forecasts are not considered inaccurate.'
      : 'Saved alerts may be stale; regenerate Phase 28, 36, 38 and 39 after refreshing measurements.';
    markFreshness('alerts-updated','Forecast reliability alerts',result.generated_at_utc,
      'Regenerate Phase 39 after the latest completed evaluation.');
    [['Complete paired days',result.summary.completed_issuances],
     ['Accuracy warnings',result.summary.warnings],
     ['Integrity issues',result.summary.critical],
     ['Pending / excluded',result.summary.pending_or_excluded_issuances]].forEach(([name,value])=>{
       const div=document.createElement('div'),lab=document.createElement('small'),strong=document.createElement('strong');
       lab.textContent=name;strong.textContent=String(value);div.append(lab,strong);facts.append(div);
     });
    if(!result.alerts.length){const li=document.createElement('li');li.textContent='No fixed-threshold signals in completed paired issues; this does not establish model accuracy.';list.append(li);}
    result.alerts.slice(-12).reverse().forEach(x=>{
      const li=document.createElement('li'),date=document.createElement('strong'),text=document.createElement('span');
      date.textContent=`${formatFinland(x.issued_at_utc)} · ${x.severity.toUpperCase()} · ${x.category.replaceAll('_',' ')}`;
      const value=x.observed_mw===null?'sidecar absent':`${x.observed_mw} MW; threshold ${x.threshold_mw} MW`;
      text.textContent=`${x.method.replaceAll('_',' ')}: ${x.message} (${value})`;
      li.append(date,text);list.append(li);
    });
  }catch(error){
    $('alerts-status').textContent=`Forecast alert report unavailable: ${error.message}`;
    markFreshness('alerts-updated','Forecast reliability alerts',null,'Regenerate Phase 39 locally.');
  }
}
$('reload-alerts').addEventListener('click',updateForecastAlerts);
updateForecastAlerts();
