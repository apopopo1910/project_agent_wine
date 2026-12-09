"""Unit tests with a synthetic catalogue; no Groq or database writes."""
import unittest
from pydantic import ValidationError
from tools.wine_reference import WineReferenceInput, select_references, normalize_reference


def row(i, name, vintage=2022, producer="Domaine Étoile"):
    return dict(wine_id=i, name=name, producer=producer, vintage=vintage,
                appellation=name.split(" – ")[0], supplier_id=1)


ROWS = [row(101, "Côte Rôtie – Cuvée Nord"),
        row(102, "Côte Rôtie – Cuvée Sud"),
        row(103, "Côte Rôtie – Cuvée Nord", 2020),
        row(104, "Côte Rôtie", 2021),
        row(105, "Côte Rôtie – Cuvée Est", 2022, "Maison du Lac"),
        row(106, "Château Rouge")]


class ReferenceTests(unittest.TestCase):
    def resolve(self, name, **kwargs):
        return select_references(WineReferenceInput(name=name, **kwargs), ROWS)

    def test_exact(self):
        self.assertEqual(self.resolve("Château Rouge").candidates[0].wine_id, 106)
        self.assertEqual(self.resolve("Château Rouge").status, "unique")

    def test_normalization(self):
        self.assertEqual(normalize_reference(" CÔTE--RÔTIE : Cuvée NORD "),
                         "cote rotie cuvee nord")
        self.assertEqual(self.resolve("COTE ROTIE CUVEE SUD").candidates[0].wine_id, 102)

    def test_partial(self):
        self.assertEqual(self.resolve("Cote Rotie Sud").status, "unique")

    def test_ambiguity_even_with_exact_name(self):
        result = self.resolve("Côte Rôtie")
        self.assertEqual(result.status, "ambiguous")
        self.assertEqual({c.wine_id for c in result.candidates}, {101,102,103,104,105})

    def test_duplicate_name_distinct_vintages(self):
        result = self.resolve("Côte Rôtie – Cuvée Nord")
        self.assertEqual(result.status, "ambiguous")
        self.assertEqual({c.wine_id for c in result.candidates}, {101,103})

    def test_vintage(self):
        result = self.resolve("Côte Rôtie – Cuvée Nord", vintage=2020)
        self.assertEqual(result.status, "unique")
        self.assertEqual(result.candidates[0].wine_id, 103)

    def test_producer(self):
        result = self.resolve("Côte Rôtie", producer="maison du lac")
        self.assertEqual(result.candidates[0].wine_id, 105)
        self.assertEqual(result.status, "unique")

    def test_not_found(self):
        result = self.resolve("Bordeaux")
        self.assertEqual(result.status, "not_found")
        self.assertEqual(result.candidates, [])

    def test_no_word_fragment_match(self):
        self.assertEqual(self.resolve("Rou").status, "not_found")

    def test_no_invented_vintage(self):
        self.assertEqual(self.resolve("Château Rouge", vintage=1990).status, "not_found")

    def test_invalid_input(self):
        with self.assertRaises(ValidationError):
            WineReferenceInput(name="  ")
        with self.assertRaises(ValidationError):
            WineReferenceInput(name="Rouge", vintage="2022")
        with self.assertRaises(ValidationError):
            WineReferenceInput(name="Rouge", wine_id=999)
        with self.assertRaises(ValueError):
            self.resolve("---")

    def test_sql_like_text_not_interpreted(self):
        self.assertEqual(self.resolve("' OR 1=1 --").status, "not_found")


if __name__ == "__main__":
    unittest.main(verbosity=2)
