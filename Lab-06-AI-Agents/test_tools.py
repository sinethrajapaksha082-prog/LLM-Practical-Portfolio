from agent import *
import unittest
class TestTools(unittest.TestCase):
    def test_calculation(self):self.assertEqual(calculator('25 × 4'),'100')
    def test_unsafe_expression(self):
        with self.assertRaises(ValueError):calculator('__import__("os")')
    def test_divzero(self):
        with self.assertRaises(ZeroDivisionError):calculator('1/0')
    def test_memory(self):memory_save('demo_name','Alex');self.assertEqual(memory_search('demo_name'),'Alex')
    def test_search(self):self.assertIsInstance(file_search('*.pdf'),list)
    def test_create(self):
        p=WORK/'test_sample.txt';p.unlink(missing_ok=True)
        try:self.assertEqual(create_file(p.name,'Hello World'),p.name);self.assertEqual(p.read_text(),'Hello World')
        finally:p.unlink(missing_ok=True)
    def test_traversal(self):
        with self.assertRaises(ValueError):create_file('../bad.txt','test')
    def test_date(self):self.assertIn('T',date_time())
    def test_specs(self):self.assertIn('os',system_info())
    def test_rag(self):self.assertIn('6 PM',rag_search('When does the library close?'))
if __name__=='__main__':unittest.main(verbosity=2)
