import unittest
from types import SimpleNamespace
from harness.semantic_constraints import (PairingConstraints, PairingSelection,
    eligible, verified_candidates, render_selection)


def wine(i=101, **kwargs):
    return dict(wine_id=i, name=f'Test wine {i}', selling_price=35.0,
                stock_quantity=4, color='white', sweetness='sweet', acidity='high',
                body='medium', tannins='none', region='Loire', grape_variety='Chenin blanc', **{}) | kwargs


def result(name, data, success=True):
    return SimpleNamespace(tool_name=name, data=data, success=success)


def selection(*ids):
    return PairingSelection(recommendations=[dict(wine_id=i, explanation='Accord par contraste.') for i in ids])


class SemanticTests(unittest.TestCase):
    def test_budget_boundary(self):
        self.assertTrue(eligible(wine(), PairingConstraints(max_price=35)))
        self.assertFalse(eligible(wine(), PairingConstraints(max_price=35, max_price_exclusive=True)))
        self.assertFalse(eligible(wine(), PairingConstraints(max_price=34)))

    def test_availability(self):
        self.assertFalse(eligible(wine(stock_quantity=0), PairingConstraints()))

    def test_implicit_stock_constraint(self):
        c = PairingConstraints(
            max_price=60, max_price_exclusive=True, colors=['red'],
            body=['full'], tannins=['high'],
            unsupported_constraints=['  Stock Availability  ', 'EN STOCK',
                                     'Disponibilité en stock']
        )
        self.assertEqual(c.unsupported_constraints, [])
        red = wine(color='red', body='full', tannins='high', selling_price=43.5)
        self.assertTrue(eligible(red, c))
        self.assertFalse(eligible(red | {'stock_quantity': 0}, c))
        self.assertFalse(eligible(red | {'selling_price': 60}, c))
        self.assertFalse(eligible(red | {'tannins': 'medium'}, c))
        text = render_selection(selection(101), [red], c)
        self.assertIn('43.50 €', text)

    def test_unsupported_stock_requirements_preserved(self):
        for requirement in ('stock availability >= 50 bottles',
                            'at least 50 bottles in stock', 'out of stock',
                            'pas en stock', 'available next week',
                            'organic certification'):
            with self.subTest(requirement=requirement):
                c = PairingConstraints(
                    unsupported_constraints=['stock availability', requirement]
                )
                self.assertEqual(c.unsupported_constraints, [requirement])
                self.assertFalse(eligible(wine(), c))
                self.assertIn('ne peux pas vérifier',
                              render_selection(selection(), [], c))

    def test_sweetness(self):
        c = PairingConstraints(sweetness=['sweet'])
        self.assertTrue(eligible(wine(), c))
        self.assertFalse(eligible(wine(sweetness='off-dry'), c))

    def test_combined_constraints(self):
        c = PairingConstraints(colors=['white','rosé'], acidity=['high'], body=['medium'], tannins=['none'])
        self.assertTrue(eligible(wine(), c))
        self.assertFalse(eligible(wine(color='red'), c))
        self.assertFalse(eligible(wine(acidity='low'), c))
        self.assertFalse(eligible(wine(body='full'), c))
        self.assertFalse(eligible(wine(tannins='high'), c))

    def test_preferences_not_filters(self):
        self.assertTrue(eligible(wine(), PairingConstraints(preferences=['Chardonnay preferred'])))

    def test_grape_and_region(self):
        c = PairingConstraints(grape_varieties=['CHENIN BLANC'], regions=['Loire'])
        self.assertTrue(eligible(wine(grape_variety='Chenin blanc, Chardonnay'), c))
        self.assertFalse(eligible(wine(grape_variety='Chardonnay'), c))
        self.assertFalse(eligible(wine(region='Alsace'), c))

    def test_evidence(self):
        rows = verified_candidates([result('search_wines', {'wines':[wine(), wine(102,stock_quantity=0)]}),
                                    result('get_wine_details', wine(103), False)], PairingConstraints())
        self.assertEqual([r['wine_id'] for r in rows], [101])

    def test_stock_check(self):
        rows = verified_candidates([result('get_wine_details', wine()),
                                    result('check_stock', {'wine_id':101,'stock_quantity':0})], PairingConstraints())
        self.assertEqual(rows, [])

    def test_render_verified(self):
        text = render_selection(selection(101), [wine()], PairingConstraints())
        self.assertIn('35.00 €', text)
        self.assertIn('4 bouteille', text)

    def test_unknown_id(self):
        with self.assertRaises(ValueError):
            render_selection(selection(102), [wine()], PairingConstraints())

    def test_duplicate_and_limit(self):
        for s,c in [(selection(101,101), PairingConstraints()),
                    (selection(101,102), PairingConstraints(max_recommendations=1))]:
            with self.assertRaises(ValueError):
                render_selection(s, [wine(),wine(102)], c)

    def test_unsupported(self):
        c = PairingConstraints(unsupported_constraints=['organic certification'])
        self.assertFalse(eligible(wine(), c))
        self.assertIn('ne peux pas vérifier', render_selection(selection(), [], c))

    def test_empty(self):
        self.assertIn('références consultées', render_selection(selection(), [], PairingConstraints()))
        self.assertIn('retenue', render_selection(selection(), [wine()], PairingConstraints()))

    def test_clarification_question(self):
        self.assertIsNone(PairingConstraints().clarification_question)
        constraints = PairingConstraints(
            clarification_question="Quel plat souhaitez-vous accompagner ?"
        )
        self.assertEqual(
            constraints.clarification_question,
            "Quel plat souhaitez-vous accompagner ?"
        )
        for question in ("", "   ", "a" * 1001):
            with self.assertRaises(ValueError):
                PairingConstraints(clarification_question=question)

    def test_invalid_budget(self):
        for args in [{'max_price':-1},{'max_price_exclusive':True},{'sweetness':['liquoreux']}]:
            with self.assertRaises(ValueError):
                PairingConstraints(**args)

if __name__ == '__main__':
    unittest.main(verbosity=2)
