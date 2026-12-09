"""Pure structured stock-selection tests; no API or SQLite needed."""
import unittest
from pydantic import ValidationError
from harness.stock_report import StockReportSelection, select_stock_rows, validate_stock_source


def row(wine_id, quantity, minimum=4, target=24):
    return {"wine_id": wine_id, "name": f"Test wine {wine_id}",
            "stock_quantity": quantity, "min_stock": minimum,
            "target_stock": target, "recommended_quantity": target - quantity}


class StockReportTests(unittest.TestCase):
    def setUp(self):
        # Independent synthetic dataset, with interleaved positive/zero stocks.
        self.data = {"wines": [row(101, 2), row(102, 0), row(103, 4),
                               row(104, 0), row(105, 0)]}

    def ids(self, **selection):
        return [r["wine_id"] for r in select_stock_rows(
            self.data, StockReportSelection(**selection))["wines"]]

    def test_all(self):
        self.assertEqual(self.ids(scope="all"), [101, 102, 103, 104, 105])

    def test_out_of_stock(self):
        self.assertEqual(self.ids(scope="out_of_stock"), [102, 104, 105])

    def test_low_stock_includes_threshold_excludes_zero(self):
        self.assertEqual(self.ids(scope="low_stock"), [101, 103])

    def test_limit_applied_after_scope(self):
        self.assertEqual(self.ids(scope="out_of_stock", limit=2), [102, 104])

    def test_selected_ids_and_order(self):
        self.assertEqual(self.ids(scope="out_of_stock", wine_ids=[105, 102]), [105, 102])

    def test_empty_selection(self):
        self.assertEqual(self.ids(scope="all", wine_ids=[]), [])

    def test_empty_tool_result(self):
        self.data = {"wines": []}
        self.assertEqual(self.ids(scope="out_of_stock"), [])

    def test_unknown_id(self):
        with self.assertRaises(ValueError):
            self.ids(scope="all", wine_ids=[999])

    def test_id_outside_scope(self):
        with self.assertRaises(ValueError):
            self.ids(scope="out_of_stock", wine_ids=[101])

    def test_duplicate_ids(self):
        with self.assertRaises(ValidationError):
            self.ids(scope="all", wine_ids=[101, 101])

    def test_invalid_selection(self):
        for args in ({"scope": "unknown"}, {"scope": "all", "limit": 0},
                     {"scope": "all", "limit": "2"},
                     {"scope": "all", "wine_ids": [True]},
                     {"scope": "all", "stock_quantity": 999}):
            with self.subTest(args=args), self.assertRaises(ValidationError):
                self.ids(**args)

    def test_excluded_out_of_stock_is_not_complete_evidence(self):
        with self.assertRaises(ValueError):
            validate_stock_source(self.data, StockReportSelection(scope="out_of_stock"),
                                  {"include_out_of_stock": False})

    def test_truncation_detected(self):
        with self.assertRaises(ValueError):
            validate_stock_source(self.data, StockReportSelection(scope="all"), {"limit": 5})

    def test_complete_source_accepted(self):
        validate_stock_source(self.data, StockReportSelection(scope="all"), {})
        validate_stock_source(self.data, StockReportSelection(scope="low_stock"),
                              {"include_out_of_stock": False, "limit": 60})

    def test_rows_are_original_evidence(self):
        before = [dict(w) for w in self.data["wines"]]
        actual = select_stock_rows(self.data, StockReportSelection(scope="out_of_stock"))
        self.assertEqual(actual["wines"], [before[1], before[3], before[4]])
        self.assertEqual(self.data["wines"], before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
