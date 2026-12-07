"""FastAPI demo: REST endpoints + a single-page HTML UI.

    uvicorn api.app:app --reload        -> http://127.0.0.1:8000  (docs at /docs)
"""
from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from phishguard.inference import get_predictor, load_demo_samples

app = FastAPI(title="PhishGuard — PhiUSIIL phishing URL classifier", version="1.0")


class UrlRequest(BaseModel):
    urls: list[str] = Field(..., min_length=1, max_length=500,
                            examples=[["https://www.wikipedia.org", "http://secure-login.paypa1-verify.top/x"]])
    top_k: int = Field(5, ge=1, le=20)


class FeatureRequest(BaseModel):
    rows: list[dict] = Field(..., min_length=1, max_length=500,
                             description="Rows with PhiUSIIL's numeric columns (names as in the CSV)")
    feature_set: Literal["robust", "robust_no_size", "full"] = "robust"
    top_k: int = Field(5, ge=1, le=20)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model-info")
def model_info() -> dict:
    p = get_predictor()
    return {fs: {k: v for k, v in m.items() if k != "numeric"} | {"n_features": len(m["numeric"])}
            for fs, m in p.meta.items()}


@app.post("/predict/url")
def predict_url(req: UrlRequest) -> list[dict]:
    return get_predictor().predict_urls(req.urls, top_k=req.top_k)


@app.post("/predict/features")
def predict_features(req: FeatureRequest) -> list[dict]:
    try:
        return get_predictor().predict_features(req.rows, req.feature_set, top_k=req.top_k)
    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


@app.get("/samples")
def samples(n: int = 5, feature_set: Literal["robust", "robust_no_size", "full"] = "robust") -> list[dict]:
    demo = load_demo_samples()
    if demo.empty:
        raise HTTPException(404, "models/demo_samples.csv not found; run training first")
    rows = demo.sample(min(max(n, 1), 50))
    res = get_predictor().predict_features(rows, feature_set, top_k=5)
    for r, t in zip(res, rows["is_phishing"]):
        r["true_label"] = "phishing" if t else "legitimate"
    return res


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>PhishGuard demo</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;color:#222}
 textarea{width:100%;height:110px;font-family:monospace}
 button{margin:.4rem .4rem .4rem 0;padding:.45rem .9rem;cursor:pointer}
 .card{border:1px solid #ddd;border-radius:8px;padding:.7rem 1rem;margin:.6rem 0}
 .phishing{border-left:6px solid #c62828}.legitimate{border-left:6px solid #2e7d32}
 .url{font-family:monospace;word-break:break-all}.muted{color:#666;font-size:.85rem}
 table{border-collapse:collapse;font-size:.85rem;margin-top:.3rem}td{padding:2px 8px}
 .pos{color:#c62828}.neg{color:#2e7d32}
</style></head><body>
<h2>PhishGuard — PhiUSIIL phishing URL classifier</h2>
<p class="muted">1) Paste URLs (one per line) → <b>url_host</b> model: lexical features of the
hostname only, no page download. 2) “Dataset samples” → held-out PhiUSIIL rows scored by the
<b>robust</b> model (URL + page-content features, shortcut features removed).
Reasons = TreeSHAP contributions in log-odds (red pushes to phishing).</p>
<textarea id="urls">https://www.wikipedia.org
http://secure-login.paypa1-verify.top/account/update
https://hrcnlnexzi.web.app/
https://www.bbc.co.uk</textarea><br>
<button onclick="checkUrls()">Check URLs</button>
<button onclick="samples('robust')">5 dataset samples (robust)</button>
<button onclick="samples('full')">5 dataset samples (full)</button>
<div id="out"></div>
<script>
function el(tag, cls, text){const e=document.createElement(tag); if(cls) e.className=cls;
  if(text!==undefined) e.textContent=text; return e;}
function render(items){
  const out=document.getElementById('out'); out.innerHTML='';
  for(const r of items){
    const c=el('div','card '+r.verdict);
    c.appendChild(el('div','url',r.url||'(row without URL)'));
    let head=`${r.verdict.toUpperCase()} — score ${r.phishing_score.toFixed(4)} (threshold ${r.threshold.toFixed(4)}, ${r.model})`;
    if(r.true_label) head+=` — true: ${r.true_label}`;
    if(r.host_analyzed) head+=` — host: ${r.host_analyzed}`;
    c.appendChild(el('div','',head));
    const t=el('table');
    for(const x of r.top_reasons){const tr=el('tr');
      tr.appendChild(el('td',x.shap>0?'pos':'neg',(x.shap>0?'+':'')+x.shap.toFixed(3)));
      tr.appendChild(el('td','',x.feature)); tr.appendChild(el('td','muted','= '+x.value));
      t.appendChild(tr);}
    c.appendChild(t); out.appendChild(c);}
}
async function call(url,opts){const r=await fetch(url,opts); const j=await r.json();
  if(!r.ok){alert(JSON.stringify(j)); return;} render(j);}
function checkUrls(){const urls=document.getElementById('urls').value.split('\\n').map(s=>s.trim()).filter(Boolean);
  call('/predict/url',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({urls})});}
function samples(fs){call('/samples?n=5&feature_set='+fs);}
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return PAGE
