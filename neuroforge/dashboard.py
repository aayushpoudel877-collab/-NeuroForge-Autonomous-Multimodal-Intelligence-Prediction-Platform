from fastapi.responses import HTMLResponse

DASHBOARD_HTML="""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeuroForge Operations</title>
<style>
body{font-family:system-ui,sans-serif;max-width:1100px;margin:40px auto;padding:0 20px;background:#f6f7f9;color:#17191c}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:16px}.card{background:white;border:1px solid #ddd;border-radius:14px;padding:18px}.value{font-size:28px;font-weight:700;margin-top:8px}
table{width:100%;border-collapse:collapse;background:white}th,td{text-align:left;padding:10px;border-bottom:1px solid #eee}
.badge{display:inline-block;padding:4px 8px;border-radius:99px;background:#eee}
form.card{margin:24px 0;display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px}form .full{grid-column:1/-1}
label{display:block;font-size:13px;color:#555;margin-bottom:4px}input,textarea{width:100%;box-sizing:border-box;padding:8px;border:1px solid #ccc;border-radius:8px;font:inherit}
button{padding:9px 16px;border:0;border-radius:8px;background:#1f4fd1;color:white;font:inherit;cursor:pointer}button:disabled{opacity:.5}
#result{white-space:pre-wrap}.err{color:#b00020}
</style></head><body>
<h1>NeuroForge Operations</h1><p>Live service telemetry from the local API.</p>
<div id="cards" class="grid"></div>
<h2>Run a prediction</h2>
<form id="predict" class="card">
<div class="full"><label for="text">Text</label><textarea id="text" rows="2">The quarterly results look great and the launch was a success</textarea></div>
<div><label for="series">Time series (comma separated, at least 3 numbers)</label><input id="series" placeholder="1.2, 1.4, 1.9, 2.3"></div>
<div><label for="image">Image (optional)</label><input id="image" type="file" accept="image/*"></div>
<div><label for="audio">Audio (optional, WAV)</label><input id="audio" type="file" accept="audio/*"></div>
<div><label for="key">API key (only if the server requires one)</label><input id="key" type="password" autocomplete="off"></div>
<div class="full"><button>Predict</button><div id="result"></div></div>
</form><h2>Recent Alerts</h2><div id="alerts">Loading...</div>
<script>
async function load(){
 const [m,a]=await Promise.all([fetch('/metrics').then(r=>r.json()),fetch('/observability/alerts?limit=10').then(r=>r.json())]);
 const cards=[['Status',m.health.status],['Predictions',m.api.predictions_total],['Failures',m.api.prediction_failures_total],['Failure rate',(m.api.failure_rate*100).toFixed(2)+'%'],['Mean latency',m.inference.mean_latency_ms.toFixed(2)+' ms'],['Samples in window',m.inference.samples]];
 document.getElementById('cards').innerHTML=cards.map(x=>'<div class="card"><div>'+x[0]+'</div><div class="value">'+x[1]+'</div></div>').join('');
 document.getElementById('alerts').innerHTML=a.length?'<table><tr><th>Type</th><th>Severity</th><th>Value</th><th>Threshold</th><th>Time</th></tr>'+a.slice().reverse().map(x=>'<tr><td>'+x.alert_type+'</td><td><span class="badge">'+x.severity+'</span></td><td>'+x.value+'</td><td>'+x.threshold+'</td><td>'+x.created_at+'</td></tr>').join('')+'</table>':'No recent alerts.';
}
load();setInterval(load,10000);
const b64=f=>new Promise((ok,fail)=>{const r=new FileReader();r.onload=()=>ok(r.result.split(',')[1]);r.onerror=fail;r.readAsDataURL(f)});
document.getElementById('predict').onsubmit=async e=>{
 e.preventDefault();const out=document.getElementById('result'),btn=e.target.querySelector('button');btn.disabled=true;out.className='';out.textContent='Running...';
 try{
  const body={},v=id=>document.getElementById(id);
  if(v('text').value.trim())body.text=v('text').value;
  if(v('series').value.trim())body.series=v('series').value.split(',').map(Number);
  if(v('image').files[0])body.image_base64=await b64(v('image').files[0]);
  if(v('audio').files[0])body.audio_base64=await b64(v('audio').files[0]);
  const headers={'Content-Type':'application/json'};if(v('key').value)headers['X-API-Key']=v('key').value;
  const r=await fetch('/v1/predict',{method:'POST',headers,body:JSON.stringify(body)}),d=await r.json();
  if(!r.ok){const m=d.detail;throw new Error(Array.isArray(m)?m.map(x=>x.loc.slice(-1)+': '+x.msg).join('\\n'):m||('HTTP '+r.status))}
  out.textContent='Prediction: '+d.prediction+'  (probability '+d.probability.toFixed(3)+', confidence '+d.confidence.toFixed(3)+')\\n\\n'+
   d.modalities.map(m=>m.modality+': score '+m.score.toFixed(3)+', confidence '+m.confidence.toFixed(3)).join('\\n')+
   '\\n\\nExplanation:\\n'+JSON.stringify(d.explanation,null,2);
  load();
 }catch(err){out.className='err';out.textContent=err.message}finally{btn.disabled=false}
};
</script></body></html>"""

def dashboard():
    return HTMLResponse(DASHBOARD_HTML)
