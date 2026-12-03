"""Local browser demo for Labs 05/06. No external accounts or models required."""
import sys,json,tempfile
from pathlib import Path
from fastapi import FastAPI,UploadFile,File,Form,HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
R=Path(__file__).resolve().parent
sys.path[:0]=[str(R/'Lab-05-RAG-Pipeline'),str(R/'Lab-06-AI-Agents')]
from enhanced import query
from integrated_agent import Agent,WRITES
from university_tools import Sandbox
app=FastAPI();agent=Agent(Sandbox())
class Command(BaseModel):
    tool:str;args:dict;approve:bool=False
@app.post('/tool')
def tool(c:Command):
    try:return agent.execute(c.tool,c.args,lambda n,a:c.approve)
    except Exception as e:raise HTTPException(400,str(e))
@app.post('/rag')
async def rag(question:str=Form(...),mode:str=Form('hybrid'),files:list[UploadFile]=File(default=[])):
    try:
        with tempfile.TemporaryDirectory() as td:
            paths=[]
            for i,f in enumerate(files):
                if not f.filename.lower().endswith('.pdf'):raise ValueError('PDF only')
                d=Path(td)/str(i);d.mkdir();p=d/Path(f.filename).name;data=await f.read(20_000_001)
                if len(data)>20_000_000:raise ValueError('File exceeds 20 MB')
                p.write_bytes(data);paths.append(p)
            return query(question,paths or sorted((R/'Lab-05-RAG-Pipeline/documents').glob('*.pdf')),mode)
    except Exception as e:raise HTTPException(400,str(e))
@app.get('/',response_class=HTMLResponse)
def home():return '''<!doctype html><html><head><meta charset="utf-8"><title>PUSL3205 | Local Lab Console</title><style>
*{box-sizing:border-box}body{font:16px system-ui;background:#eef2f7;color:#18253a;margin:0}header{background:#152e4d;color:white;padding:30px 6%}h1{font-size:30px;margin:8px 0}header small{color:#c4d5e8}main{max-width:1080px;margin:28px auto;padding:0 20px}.panel{background:white;padding:24px;border:1px solid #dbe3ec;border-radius:14px;margin-bottom:18px}h2{font-size:22px;margin:0 0 8px}.tag{display:inline-block;background:#e7f2eb;color:#236c46;padding:5px 10px;border-radius:6px;font-size:12px;font-weight:700}label{display:block;font-size:13px;font-weight:700;margin:14px 0 6px}input,select,textarea{padding:10px;border:1px solid #bdc9d9;border-radius:6px;width:100%;font:inherit}button{background:#205c91;color:white;border:0;border-radius:7px;padding:12px 18px;font-weight:700;margin:14px 0;cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f6fa;border:1px solid #e0e6ed;padding:15px;border-radius:8px;font-size:13px;max-height:300px;overflow:auto}p{color:#53647c;font-size:14px}.split{display:grid;grid-template-columns:1fr 1fr;gap:18px}input[type=checkbox]{width:auto}footer{font-size:13px;color:#53647c;padding-bottom:20px}@media(max-width:700px){.split{grid-template-columns:1fr}}
</style></head><body><header><small>PUSL3205 / PRACTICAL PORTFOLIO</small><h1>University Knowledge &amp; Agent Console</h1><small>Local demonstration · fictional data · no live Google or Ollama calls</small></header><main><div class="split"><section class="panel"><span class="tag">LAB 05 · PDF RETRIEVAL</span><h2>Knowledge assistant</h2><p>Upload multiple PDFs or use the bundled fictional handbooks. Answers are extractive, not LLM generated.</p><form id="ragform"><label>PDF documents</label><input type="file" name="files" id="pdfs" accept=".pdf" multiple><label>Retrieval method</label><select name="mode"><option value="hybrid">Hybrid + lexical reranking</option><option value="baseline">TF-IDF baseline</option></select><label>Question</label><input name="question" value="When does the library close?" required><button>Retrieve answer</button></form><pre id="ragout">No query submitted.</pre></section><section class="panel"><span class="tag">LAB 06 · LOCAL TOOL SANDBOX</span><h2>Agent execution console</h2><p>Explicit tool selection; simulated Google operations persist in local SQLite.</p><label>Tool</label><select id="tool"><option>calculator</option><option>rag_search</option><option>memory_save</option><option>memory_search</option><option>today</option><option>free_busy</option><option>create_event</option><option>read_record</option><option>update_record</option><option>create_document</option><option>send_notification</option><option>system_info</option><option>file_search</option><option>create_file</option><option>date_time</option></select><label>JSON arguments</label><textarea id="args" rows="4">{"expression":"25 × 4"}</textarea><label><input id="approve" type="checkbox"> Approve this specific write action</label><button id="run">Execute tool</button><pre id="toolout">No tool executed.</pre></section></div><footer>Actual local application · no external accounts modified · Google service responses in this mode are simulations.</footer></main><script>
const $=id=>document.getElementById(id);$('ragform').onsubmit=async e=>{e.preventDefault();const f=new FormData(e.target);if(!$('pdfs').files.length)f.delete('files');$('ragout').textContent='Retrieving...';try{const r=await fetch('/rag',{method:'POST',body:f});const j=await r.json();$('ragout').textContent=r.ok?j.answer+'\\n\\nSources: '+j.sources.map(x=>x.source+' p. '+x.page).join('; '):JSON.stringify(j)}catch(err){$('ragout').textContent=String(err)}};$('run').onclick=async()=>{try{const r=await fetch('/tool',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({tool:$('tool').value,args:JSON.parse($('args').value),approve:$('approve').checked})});$('toolout').textContent=JSON.stringify(await r.json(),null,2);$('approve').checked=false}catch(err){$('toolout').textContent=String(err)}};
</script></body></html>'''
