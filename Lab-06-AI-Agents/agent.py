"""Safe workspace tools, SQLite memory and optional Ollama tool selection."""
import ast,operator,datetime,platform,sqlite3,json,sys,subprocess,os
from pathlib import Path
from contextlib import closing
ROOT=Path(__file__).resolve().parent;WORK=ROOT/'workspace';WORK.mkdir(exist_ok=True)
OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,ast.Mod:operator.mod,ast.USub:operator.neg,ast.UAdd:operator.pos}
def calculator(expression):
    if len(expression)>100:raise ValueError('Expression too long')
    def ev(n):
        if isinstance(n,ast.Constant) and type(n.value) in (int,float) and abs(n.value)<=1e12:return n.value
        if isinstance(n,ast.BinOp) and type(n.op) in OPS:return OPS[type(n.op)](ev(n.left),ev(n.right))
        if isinstance(n,ast.UnaryOp) and type(n.op) in OPS:return OPS[type(n.op)](ev(n.operand))
        raise ValueError('Only basic arithmetic supported')
    return str(ev(ast.parse(expression.replace('×','*').replace('÷','/'),mode='eval').body))
def date_time():return datetime.datetime.now().astimezone().isoformat()
def safe(name):
    p=(WORK/name).resolve()
    if p.parent!=WORK.resolve() or p.suffix.lower()!='.txt':raise ValueError('Only .txt files in workspace')
    return p
def create_file(name,content):
    p=safe(name)
    with p.open('x',encoding='utf8') as f:f.write(content)
    return str(p.name)
def notepad(content):
    if platform.system()!='Windows':raise RuntimeError('Notepad requires Windows')
    p=WORK/'notepad_note.txt';p.write_text(content,encoding='utf8');subprocess.Popen(['notepad.exe',str(p)]);return 'Opened note in Notepad'
def windows_calculator(expression):
    result=calculator(expression)
    if platform.system()!='Windows':raise RuntimeError('Windows Calculator requires Windows')
    import pyautogui,time
    subprocess.Popen(['calc.exe']);time.sleep(2);pyautogui.press('esc');pyautogui.write(expression.replace('×','*').replace('÷','/'),interval=.12);pyautogui.press('enter');return result
def file_search(pattern):
    if '/' in pattern or '\\' in pattern or '..' in pattern:raise ValueError('Workspace patterns only')
    return [p.name for p in WORK.glob(pattern) if p.is_file()]
def system_info():return {'os':platform.platform(),'processor':platform.processor() or platform.machine(),'python':platform.python_version(),'logical_cpus':os.cpu_count(),'memory_bytes':__import__('psutil').virtual_memory().total}
def memory_save(key,value):
    with closing(sqlite3.connect(ROOT/'memory.sqlite')) as db, db:
        db.execute('create table if not exists memories(key text primary key,value text)');db.execute('insert or replace into memories values(?,?)',(key,value))
    return 'Saved'
def memory_search(key):
    with closing(sqlite3.connect(ROOT/'memory.sqlite')) as db, db:
        db.execute('create table if not exists memories(key text primary key,value text)');r=db.execute('select value from memories where key=?',(key,)).fetchone()
    return r[0] if r else 'No matching memory'
def rag_search(question):
    sys.path.insert(0,str(ROOT.parent/'Lab-05-RAG-Pipeline'));from rag_pipeline import Retriever,chunks,answer,ROOT as R
    return answer(question,Retriever(chunks((R/'documents').glob('*'))).search(question))
TOOLS={f.__name__:f for f in [calculator,date_time,create_file,notepad,windows_calculator,file_search,system_info,memory_save,memory_search,rag_search]}
def run_agent():
    import requests
    schema={'calculator':{'expression':'string'},'date_time':{},'create_file':{'name':'string','content':'string'},'notepad':{'content':'string'},'windows_calculator':{'expression':'string'},'file_search':{'pattern':'string'},'system_info':{},'memory_save':{'key':'string','value':'string'},'memory_search':{'key':'string'},'rag_search':{'question':'string'}}
    tools=[{'type':'function','function':{'name':name,'description':name.replace('_',' '),'parameters':{'type':'object','properties':{k:{'type':v} for k,v in props.items()},'required':list(props)}}} for name,props in schema.items()];messages=[{'role':'system','content':'Use tools for calculations and evidence. Save memories only if explicitly requested. Do not claim successful actions without tool results.'}]
    def call():
        r=requests.post('http://localhost:11434/api/chat',json={'model':'llama3.2:3b','messages':messages,'tools':tools,'stream':False},timeout=120);r.raise_for_status();return r.json()['message']
    while True:
        q=input('You: ')
        if q.lower()=='exit':break
        messages.append({'role':'user','content':q})
        try:
            for _ in range(4):
                msg=call();messages.append(msg);calls=msg.get('tool_calls',[])
                if not calls:print('Agent:',msg.get('content'));break
                for c in calls:
                    f=c['function'];name=f['name'];args=f['arguments'];print('Tool:',name,args)
                    try:
                        if name not in TOOLS:raise ValueError('Unknown tool')
                        if name in {'create_file','notepad','windows_calculator','memory_save'} and input('Approve action? [y/N] ').lower()!='y':result='Declined'
                        else:result=TOOLS[name](**args)
                    except Exception as e:result=f'Error: {e}'
                    messages.append({'role':'tool','tool_name':name,'content':str(result)})
            else:print('Tool call limit reached')
        except Exception as e:print('Agent error:',e)
if __name__=='__main__':run_agent()
