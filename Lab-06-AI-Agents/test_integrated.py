import unittest,tempfile
from pathlib import Path
from university_tools import Sandbox
from integrated_agent import Agent
class Integration(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.b=Sandbox(Path(self.tmp.name)/'test.sqlite');self.a=Agent(self.b);self.yes=lambda n,a:True;self.slot=dict(start='2030-01-01T09:00:00+05:30',end='2030-01-01T10:00:00+05:30')
    def tearDown(self):self.tmp.cleanup()
    def test_approval(self):self.assertEqual(self.a.execute('create_event',dict(title='Demo',**self.slot))['status'],'declined');self.assertEqual(self.b.free_busy(**self.slot)['busy'],[])
    def test_calendar(self):
        self.a.execute('create_event',dict(title='Demo',**self.slot),self.yes);self.assertEqual(len(self.b.free_busy(**self.slot)['busy']),1)
        with self.assertRaises(ValueError):self.a.execute('create_event',dict(title='Conflict',**self.slot),self.yes)
    def test_bad_dates(self):
        with self.assertRaises(ValueError):self.b.free_busy('2030-01-01T09:00','2030-01-01T10:00')
    def test_records(self):
        self.assertEqual(self.b.read_record('DEMO001')['record'][1],'Active');self.a.execute('update_record',dict(student_id='DEMO001',status='Completed'),self.yes);self.assertEqual(self.b.read_record('DEMO001')['record'][1],'Completed')
    def test_document(self):self.assertEqual(self.a.execute('create_document',dict(title='Demo',body='Hello'),self.yes)['result']['document_id'],1)
    def test_outbox(self):self.assertEqual(self.a.execute('send_notification',dict(recipient='demo@example.invalid',subject='Test',body='Hello'),self.yes)['result']['queued_not_sent'],1)
    def test_no_real_email(self):
        with self.assertRaises(ValueError):self.b.send_notification('demo@example.com','test','test')
    def test_unknown_tool(self):
        with self.assertRaises(ValueError):self.a.execute('shell',{})
    def test_mocked_llm_loop(self):
        # Scripted provider tests orchestration, not actual LLM intelligence.
        def fake(messages,tools):
            if messages[-1]['role']=='tool':return {'role':'assistant','content':'Result received: '+messages[-1]['content']}
            return {'role':'assistant','tool_calls':[{'function':{'name':'calculator','arguments':{'expression':'25*4'}}}]}
        out=self.a.chat('Calculate 25 times 4',call=fake);self.assertIn('100',out['answer']);self.assertEqual(out['trace'][0]['result'],'100')
    def test_rag(self):self.assertIn('6 PM',self.a.execute('rag_search',{'question':'When does the library close?'})['result'])
    def test_persistence(self):self.b.update_record('DEMO001','Checked');self.assertEqual(Sandbox(self.b.path).read_record('DEMO001')['record'][1],'Checked')
if __name__=='__main__':unittest.main(verbosity=2)
