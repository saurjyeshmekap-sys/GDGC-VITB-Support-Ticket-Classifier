"""FastAPI service: POST /predict (JSON API) and GET / (single-page demo UI)."""
from typing import Dict

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

from common import MIN_CONFIDENCE, MIN_MARGIN, load_bundle, predict_ticket

bundle = load_bundle()
app = FastAPI(title="GDGC VIT Bhopal - Student Support Ticket Classifier", version="1.0.0")


class TicketRequest(BaseModel):
    text: str = Field(..., max_length=1000, description="Student support request (may be empty to test the gate)")

    @field_validator("text")
    @classmethod
    def strip_text(cls, v: str) -> str:
        return v.strip()


class PredictionResponse(BaseModel):
    predicted_category: str
    confidence: float = Field(ge=0.0, le=1.0)
    class_probabilities: Dict[str, float]
    manual_review: bool
    review_reason: str


@app.post("/predict", response_model=PredictionResponse)
def predict(req: TicketRequest) -> PredictionResponse:
    return PredictionResponse(**predict_ticket(req.text, bundle))


@app.get("/health")
def health():
    return {"status": "ok", "model": bundle["model_name"], "classes": bundle["classes"]}


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GDGC VIT Bhopal - Ticket Classifier</title>
<style>
:root{--blue:#4285F4;--red:#EA4335;--yellow:#FBBC04;--green:#34A853;--ink:#202124;--mut:#5f6368;--bg:#f6f8fc}
*{box-sizing:border-box}
body{margin:0;font-family:"Segoe UI",Roboto,Arial,sans-serif;background:var(--bg);color:var(--ink)}
header{background:#fff;padding:18px 24px;border-bottom:4px solid;border-image:linear-gradient(90deg,var(--blue),var(--red),var(--yellow),var(--green)) 1}
header h1{margin:0;font-size:20px}header p{margin:4px 0 0;color:var(--mut);font-size:13px}
main{max-width:860px;margin:24px auto;padding:0 16px}
.card{background:#fff;border-radius:14px;padding:20px;box-shadow:0 1px 4px rgba(60,64,67,.25);margin-bottom:18px}
textarea{width:100%;min-height:110px;border:1px solid #dadce0;border-radius:10px;padding:12px;font:15px inherit;resize:vertical}
textarea:focus{outline:2px solid var(--blue);border-color:transparent}
button{background:var(--blue);color:#fff;border:0;border-radius:999px;padding:10px 26px;font-size:15px;cursor:pointer}
button:disabled{opacity:.6;cursor:wait}
.chips{margin:10px 0 14px;display:flex;flex-wrap:wrap;gap:8px}
.chip{background:#e8f0fe;color:#1a73e8;border:0;border-radius:999px;padding:6px 12px;font-size:12.5px;cursor:pointer}
.head{display:flex;align-items:center;gap:14px;margin-bottom:12px}
.badge{color:#fff;font-weight:700;padding:6px 16px;border-radius:999px;letter-spacing:.5px}
.conf{color:var(--mut)}
.banner{padding:10px 14px;border-radius:10px;font-size:14px;margin-bottom:14px}
.banner.ok{background:#e6f4ea;color:#137333}.banner.warn{background:#fef7e0;color:#b06000;border:1px solid var(--yellow)}
.row{display:flex;align-items:center;gap:10px;margin:6px 0;font-size:14px}
.lab{width:130px}.pct{width:56px;text-align:right;color:var(--mut)}
.bar{flex:1;height:10px;background:#eceff1;border-radius:6px;overflow:hidden}.fill{height:100%}
.json{background:#202124;color:#e8eaed;padding:12px;border-radius:10px;font-size:12.5px;overflow:auto;margin-top:14px}
footer{color:var(--mut);font-size:12.5px;text-align:center;margin:10px 0 30px}
</style></head><body>
<header><h1>Student Support Ticket Classifier</h1>
<p>Google Developer Groups on Campus - VIT Bhopal University | AI and ML Team Task Round</p></header>
<main>
<div class="card">
<textarea id="ticket" placeholder="Type a student support request... (Ctrl+Enter to classify)"></textarea>
<div class="chips" id="chips"></div>
<button id="btn" onclick="classify()">Classify ticket</button>
</div>
<div class="card" id="result" style="display:none"></div>
<footer>Manual review if confidence &lt; __MINC__ or top-2 margin &lt; __MINM__ or empty / out-of-vocabulary input.</footer>
</main>
<script>
const $=id=>document.getElementById(id);
const COLORS={"academics":"#4285F4","hostel":"#34A853","technical support":"#FBBC04","administration":"#EA4335","uncertain":"#9AA0A6"};
const EXAMPLES=[
 "I want re-evaluation of my Java FAT paper, the marks look far too low",
 "No hot water in Boys Hostel Block 4 since two mornings and the warden is not picking up",
 "VTOP captcha keeps failing and the OTP never reaches my phone",
 "Need a bonafide certificate and fee receipt for my education loan",
 "wifi in my hostel block is dead and i cannot download the fee receipt from vtop",
 "what is the capital of france",
 "asdkjh qwerty zxcv"];
function el(tag,cls,txt){const e=document.createElement(tag);if(cls)e.className=cls;if(txt!==undefined)e.textContent=txt;return e}
EXAMPLES.forEach(t=>{const c=el("button","chip",t.length>38?t.slice(0,38)+"...":t);c.onclick=()=>{$("ticket").value=t;classify()};$("chips").append(c)});
$("ticket").addEventListener("keydown",e=>{if(e.ctrlKey&&e.key==="Enter")classify()});
async function classify(){
 const box=$("result");$("btn").disabled=true;
 try{
  const r=await fetch("/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({text:$("ticket").value})});
  if(!r.ok)throw new Error("HTTP "+r.status);
  render(await r.json());
 }catch(err){box.style.display="block";box.innerHTML="";box.append(el("div","banner warn","Request failed: "+err.message))}
 finally{$("btn").disabled=false}
}
function render(d){
 const box=$("result");box.style.display="block";box.innerHTML="";
 const head=el("div","head");
 const badge=el("span","badge",d.predicted_category.toUpperCase());badge.style.background=COLORS[d.predicted_category]||"#9AA0A6";
 head.append(badge,el("span","conf","confidence "+(d.confidence*100).toFixed(1)+"%"));
 box.append(head,el("div","banner "+(d.manual_review?"warn":"ok"),(d.manual_review?"MANUAL REVIEW REQUIRED - ":"AUTO-ROUTED - ")+d.review_reason));
 Object.entries(d.class_probabilities).sort((a,b)=>b[1]-a[1]).forEach(([k,v])=>{
  const row=el("div","row"),bar=el("div","bar"),fill=el("div","fill");
  fill.style.width=(v*100)+"%";fill.style.background=COLORS[k]||"#9AA0A6";bar.append(fill);
  row.append(el("span","lab",k),bar,el("span","pct",(v*100).toFixed(1)+"%"));box.append(row)});
 box.append(el("pre","json",JSON.stringify(d,null,2)));
}
</script></body></html>
""".replace("__MINC__", str(MIN_CONFIDENCE)).replace("__MINM__", str(MIN_MARGIN))


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
