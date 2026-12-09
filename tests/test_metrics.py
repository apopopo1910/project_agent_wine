import unittest
from evaluation.metrics import task_success, aggregate, score_summary
from evaluation.score_evaluation import review_rows, apply_reviews

def case(scores, technical=True):
    return {'agent':'baseline','case_id':'X','technical_success':technical,'metrics':{},'turns':[{'criteria':[{'id':str(i),'dimension':'semantic','description':'criterion','score':s} for i,s in enumerate(scores)]}]}

class Tests(unittest.TestCase):
    def test_pass(self): self.assertEqual(task_success(case([1,1])),1)
    def test_pending(self): self.assertIsNone(task_success(case([1,None])))
    def test_fail(self): self.assertEqual(task_success(case([0,None])),0)
    def test_technical(self): self.assertEqual(task_success(case([1],False)),0)
    def test_rate(self): self.assertIsNone(score_summary([1,None])['final_rate'])
    def test_missing_metrics(self): self.assertIsNone(aggregate([case([1])])['baseline']['metrics']['total_tokens']['total'])
    def test_review(self):
        r={'cases':[case([1,None])]}; rows=list(review_rows(r)); rows[0].update(score='1',review_note='Verified');apply_reviews(r,rows);self.assertEqual(task_success(r['cases'][0]),1)
    def test_duplicate(self):
        r={'cases':[case([None])]}; rows=list(review_rows(r));self.assertRaises(ValueError,apply_reviews,r,rows+rows)
    def test_changed_evidence(self):
        r={'cases':[case([None])]}; rows=list(review_rows(r)); rows[0]['response']='changed';self.assertRaises(ValueError,apply_reviews,r,rows)

if __name__=='__main__': unittest.main()
