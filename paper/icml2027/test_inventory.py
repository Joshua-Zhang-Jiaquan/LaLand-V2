"""Check the TeX files actually included by the draft."""

import unittest
import verify as v


class InventoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main = (v.ROOT / "main.tex").read_text()
        cls.text = v.expand(cls.main)

    def test_concentration_values_and_scope(self):
        appendix = (v.ROOT / "appendix.tex").read_text()
        v.verify_concentration(self.main, appendix)
        for term in (r"2{,}304", r"32{,}763", "If all entries are positive",
                     "unrestricted", "neither limits exact retrieval"):
            with self.subTest(term=term), self.assertRaisesRegex(ValueError, "concentration"):
                v.verify_concentration(self.main, appendix.replace(term, "changed"))

    def test_final_claims(self):
        import four_way
        import index_final_records as ir
        data, scores = four_way.records(), ir.load()[ir.SHORT]
        v.verify_endpoint_language(self.main, data, scores)
        for word in ("0.419", "0.603", "20 pairs, but beat a local index", "every planted fact",
                     "0.000009", "-0.001760", "+0.001761"):
            with self.subTest(word=word), self.assertRaises(ValueError):
                v.verify_endpoint_language(self.main.replace(word, "changed"), data, scores)

    def test_followup_claims(self):
        v.verify_followups(self.main)
        for word in ("0.0444", "21.5", "excluding neural", "separate paired histories",
                     "0.0109", "0.0033", "19 of 20 packed pairs"):
            with self.subTest(word=word), self.assertRaisesRegex(ValueError, "follow-up claims"):
                v.verify_followups(self.main.replace(word, "changed"))

    def test_external_claims(self):
        v.verify_external_language(self.main)
        for word in ("64 reused 16K histories", "2.622", "0.153 nats", "0.001 nats in either direction",
                     "88 correct next tokens"):
            with self.subTest(word=word), self.assertRaisesRegex(ValueError, "External reader text"):
                v.verify_external_language(self.main.replace(word, "changed"))

    def test_rendered_counts(self):
        self.assertNotIn(r"\input{", self.text)
        self.assertEqual(v.inventory(self.text), (68, 392))

    def test_recursive_results(self):
        for label in ("tab:readspan", "tab:decline", "tab:loop-effect", "tab:loop-text", "tab:gates", "tab:window", "tab:coverage", "tab:correction", "tab:decoder", "tab:trainedvalues", "tab:shared", "tab:ordinary-share", "app:operators", "app:reach", "tab:reach", "tab:remote",
                      "tab:paired-history", "tab:endpoint", "tab:query", "app:query", "app:read-controls", "tab:raw-pages", "tab:opening", "tab:index-final", "app:backoff", "tab:backoff", "tab:ordinary-backoff", "app:calibration", "tab:calibration",
                      "app:context", "tab:context", "app:history", "tab:history", "app:query-intervention",
                      "tab:query-intervention", "app:blend", "tab:blend", "app:reader-endpoint", "tab:reader-endpoint",
                      "app:reranker", "tab:reranker", "app:archive", "tab:archive",
                      "app:service-cost", "tab:service-cost", "app:ridge", "tab:ridge",
                      "app:streaming", "tab:streaming-time", "tab:streaming-loss",
                      "app:addresses", "tab:address-rates", "tab:prompt-bits",
                      "app:passage", "tab:opening-votes", "tab:passage-read",
                      "app:retrieval", "tab:passage-trust", "tab:passage-overlap",
                      "tab:memory", "app:memory", "app:opening", "tab:continuation", "tab:compact", "tab:distant", "app:arithmetic", "tab:arithmetic", "tab:source-exposure", "app:source-exposure", "tab:long-training", "tab:source-change", "tab:guarded", "tab:serving"):
            self.assertEqual(self.text.count("\\label{" + label + "}"), 1)

    def test_reject_removed_insert(self):
        with self.assertRaises(ValueError):
            v.expand(self.main.replace(r"\input{appendix}", ""))

    def test_reject_duplicate_or_unknown_insert(self):
        for name in ("appendix", "../data"):
            with self.assertRaises(ValueError):
                v.expand(self.main + "\\input{" + name + "}")

    def test_reject_duplicate_table_label(self):
        with self.assertRaises(ValueError):
            v.inventory(self.text.replace("tab:causal", "tab:shared"))

    def test_reject_missing_rule(self):
        with self.assertRaises(ValueError):
            v.inventory(self.text.replace(r"\bottomrule", "", 1))
