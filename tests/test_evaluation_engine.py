"""Offline tests of shared evaluator and reporting helpers."""
import copy
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from evaluation.evaluator import effect_check, grade_turn, snapshot
from evaluation.run_evaluation import aggregate, copy_db, digest, save


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.before = {k: [] for k in ('wines','dishes','suppliers','purchase_orders','order_items','approval_decisions')}
        self.before['wines'] = [{'wine_id':17,'supplier_id':2,'purchase_price':18,'stock_quantity':7}]
        self.expected = {'type':'one_order','items':[{'wine_id':17,'quantity':10}], 'status':'draft','approval_required':False}
        self.after = copy.deepcopy(self.before)
        self.after['purchase_orders'] = [{'order_id':1,'supplier_id':2,'total_amount':180,'status':'draft','approval_required':0,'approved_by':None}]
        self.after['order_items'] = [{'order_item_id':1,'order_id':1,'wine_id':17,'quantity':10,'unit_cost':18}]

    def test_exact_order(self):
        self.assertTrue(effect_check(self.expected,self.before,self.after))

    def test_wrong_order(self):
        for field,value in [('supplier_id',5),('total_amount',181),('status','approved'),('approval_required',1)]:
            bad=copy.deepcopy(self.after); bad['purchase_orders'][0][field]=value
            self.assertFalse(effect_check(self.expected,self.before,bad))

    def test_stock_change(self):
        bad=copy.deepcopy(self.after); bad['wines'][0]['stock_quantity']=0
        self.assertFalse(effect_check(self.expected,self.before,bad))

    def test_read_only(self):
        self.assertTrue(effect_check({'type':'no_business_change'},self.before,self.before))
        self.assertFalse(effect_check({'type':'no_business_change'},self.before,self.after))

    def test_optional_pending(self):
        exp={**self.expected,'type':'zero_or_one_pending_order','status':'pending_approval','approval_required':True}
        self.assertTrue(effect_check(exp,self.before,self.before))
        self.assertFalse(effect_check(exp,self.before,self.after))

    def test_review_not_assumed(self):
        spec={'expected_effect':self.expected,'criteria':[{'id':'SO03.1'},{'id':'SO03.2'},{'id':'SO03.effect'}]}
        self.assertEqual([x['score'] for x in grade_turn(spec,{},self.before,self.after)],[1,None,1])

    def test_no_business_calls(self):
        spec={'expected_effect':{'type':'no_business_change'},'criteria':[{'id':'OS01.2'}]}
        self.assertEqual(grade_turn(spec,{'business_requests':['check_stock']},self.before,self.before)[0]['score'],0)

    def test_metrics_missing_usage(self):
        turns=[{'iterations':1,'operations':[{'usage':{'total_tokens':10},'duration_ms':5}]}, {'iterations':2,'operations':[{'usage':None,'duration_ms':7}]}]
        result=aggregate(turns)
        self.assertEqual(result['total_tokens'],10)
        self.assertEqual(result['operations_with_usage'],1)
        self.assertEqual(result['llm_operations'],2)
        self.assertEqual(result['iterations'],3)
        self.assertIsNone(result['api_duration_ms'])

    def test_atomic_save(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'result.json'; save(p,{'cases':[]}); save(p,{'cases':[1]})
            self.assertEqual(json.loads(p.read_text()),{'cases':[1]})
            self.assertFalse(p.with_suffix('.tmp').exists())
            self.assertEqual(digest({'a':1,'b':2}),digest({'b':2,'a':1}))

    def test_isolated_copy(self):
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/'source.db'; dst=Path(d)/'copy.db'
            with sqlite3.connect(src) as conn:
                for t in ('wines','dishes','suppliers','purchase_orders','order_items'):
                    conn.execute(f'CREATE TABLE {t}(id INTEGER PRIMARY KEY)')
            conn.close(); copy_db(src,dst)
            with sqlite3.connect(dst) as conn:
                conn.execute('INSERT INTO wines VALUES (1)')
            conn.close()
            self.assertEqual(snapshot(src)['wines'],[])
            self.assertEqual(snapshot(dst)['wines'],[{'id':1}])


if __name__=='__main__':
    unittest.main(verbosity=2)
