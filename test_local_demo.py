"""HTTP-level checks through the FastAPI test client; no browser required."""
from fastapi.testclient import TestClient
import tempfile,unittest
from pathlib import Path
import local_demo as d
from university_tools import Sandbox
from integrated_agent import Agent
class LocalDemoTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();d.agent=Agent(Sandbox(Path(self.tmp.name)/'test.sqlite'));self.c=TestClient(d.app)
    def tearDown(self):self.c.close();self.tmp.cleanup()
    def test_home(self):self.assertIn('University Knowledge &amp; Agent Console',self.c.get('/').text)
    def test_upload(self):
        paths=sorted((d.R/'Lab-05-RAG-Pipeline/documents').glob('*.pdf'))
        r=self.c.post('/rag',data={'question':'When does the library close?','mode':'hybrid'},files=[('files',(p.name,p.read_bytes(),'application/pdf')) for p in paths]);self.assertEqual(r.status_code,200);self.assertIn('6 PM',r.json()['answer']);self.assertIn('demo_academic.pdf',r.json()['answer']);print('Actual multi-PDF HTTP response:',r.json()['answer'])
    def test_abstention(self):self.assertIn('Insufficient evidence',self.c.post('/rag',data={'question':'What is the astronomy telescope diameter?'}).json()['answer'])
    def test_invalid_upload(self):self.assertEqual(self.c.post('/rag',data={'question':'test'},files=[('files',('bad.txt',b'bad','text/plain'))]).status_code,400)
    def test_calculator(self):self.assertEqual(self.c.post('/tool',json={'tool':'calculator','args':{'expression':'25 × 4'}}).json()['result'],'100')
    def test_approval_and_event(self):
        payload={'tool':'create_event','args':{'title':'Demo','start':'2030-01-01T09:00:00+05:30','end':'2030-01-01T10:00:00+05:30'}};self.assertEqual(self.c.post('/tool',json=payload).json()['status'],'declined');payload['approve']=True;out=self.c.post('/tool',json=payload).json();self.assertEqual(out['status'],'ok');self.assertIn('event_id',out['result']);print('Actual sandbox HTTP response:',out)
    def test_invalid_tool(self):self.assertEqual(self.c.post('/tool',json={'tool':'shell','args':{}}).status_code,400)
if __name__=='__main__':unittest.main(verbosity=2)
