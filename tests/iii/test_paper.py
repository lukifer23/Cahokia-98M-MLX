"""Public chart inputs and publication boundaries for the research draft."""

from html.parser import HTMLParser
from xml.etree import ElementTree
from unittest import TestCase

from scripts import iii_paper as paper


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        for k, v in attrs:
            if k in {"href", "src"}:
                self.links.append((tag, v))


class Paper(TestCase):
    def test_reproducible_charts(self):
        html = paper.manuscript()
        self.assertEqual(html, paper.manuscript())
        self.assertEqual(html.count("<section "), 35)
        self.assertGreaterEqual(html.count("<svg "), 8)
        self.assertEqual(html.count("<section "), html.count("<footer>"))
        self.assertIn("1,472 / 1,472", html)
        self.assertIn("1,471 / 1,472", html)
        self.assertIn("523 clean answers", html)
        self.assertIn("847 / 1,408", html)
        self.assertIn("0 / 64", html)
        self.assertIn("49,161", html)
        self.assertIn("8,378", html)
        for name, digest in paper.SOURCES.items():
            self.assertIn(digest[:16], html)
            self.assertIn(name + ".json", html)
        for value in ("/Users/", "file://", "localhost", "<iframe", "<script src", "<img "):
            self.assertNotIn(value, html)
        links = Links()
        links.feed(html)
        self.assertGreater(len(links.links), len(paper.SOURCES))
        for tag, url in links.links:
            self.assertEqual(tag, "a")
            if url.startswith("#page-"):
                self.assertIn(url, {f"#page-{i}" for i in range(1, 36)})
                self.assertEqual(html.count(f'id="{url[1:]}"'), 1)
                continue
            if url != paper.REPO:
                prefix = paper.REPO + "/blob/main/"
                self.assertTrue(url.startswith(prefix))
                path = (paper.ROOT / url.removeprefix(prefix).split("#")[0]).resolve()
                self.assertTrue(path.is_relative_to(paper.ROOT) and path.is_file())

    def test_measured_migration_and_transition(self):
        _, _, _, _, _, _, _, z = paper.read()
        plan, base, move, q = paper.transition_records(z)
        self.assertEqual(q["attempts"][-1]["durable"], 49289)
        self.assertEqual(move["copied"]["initialized"] + move["copied"]["retained"], 82051792)
        self.assertEqual(128, q["through"] - z["update"])
        self.assertEqual(plan["counts"]["returns"] - plan["counts"]["calls"], 5428)
        self.assertEqual(plan["counts"]["routing"] + 5428, plan["counts"]["rows"])
        self.assertEqual(plan["work"]["added_targets"] + z["targets"], 283398144)
        for split, proven in (("standard", 859), ("transfer", 903)):
            m = base["panels"][split]["transition"]
            audit = m["all_programs"]["autonomous/all"]
            self.assertEqual(audit["proven"], proven)
            self.assertEqual(audit["historical"] - audit["probed/inequivalent"], proven)
        self.assertIn("164", paper.baseline_page(base))
        self.assertIn("12 / 64", paper.address_page(base))
        self.assertIn("82,051,792", paper.migration_page(move, q))
        self.assertIn("12,043,132", paper.curriculum_page(plan))

    def test_training_chart(self):
        obs = paper.load("iii-deliberation-observation")
        t = paper.load("iii-deliberation-segment")
        fragment = paper.training_page(t)
        for label in ("13,600", "233.23 M", "62,761", "21,760", f"{t['charged_rate']:,.1f}"):
            self.assertIn(label, fragment)
        self.assertEqual(fragment.count("<circle"), len(t["blocks"]))
        self.assertEqual([b["rate"] for b in t["blocks"][:11]], obs["rates"])
        with self.assertRaises(ValueError):
            paper.training_page(dict(t, added=t["added"] + 4096))

    def test_primary_endpoint(self):
        t = paper.load("iii-deliberation-training")
        z = paper.load("iii-deliberation-quarter")
        s = paper.load("iii-deliberation-segment")
        fragment = paper.completion_page(t, s, z)
        for label in ("30.00%", "27,208", "283,398,144", "661,258,240"):
            self.assertIn(label, fragment)
        self.assertIn("43,536", paper.training_page(t))
        self.assertEqual(paper.training_page(t).count("<circle"), 68)
        with self.assertRaises(ValueError):
            paper.completion_page(dict(t, added=t["added"] - 4096), s, z)

    def test_illustrated_results_match_the_research_record(self):
        final = paper.load("iii-deliberation-result")
        review = paper.load("iii-deliberation-review")
        training = paper.load("iii-deliberation-training")
        disk = paper.load("iii-deliberation-result-storage")
        svg = paper.outcome_chart(review, final)
        self.assertEqual((paper.PUBLIC / "iii-deliberation-result.svg").read_text(), svg + "\n")
        tree = ElementTree.fromstring(svg)
        self.assertEqual(tree.tag, "{http://www.w3.org/2000/svg}svg")
        self.assertFalse(any(k.endswith("href") for e in tree.iter() for k in e.attrib))
        self.assertEqual(paper.manuscript().count(svg), 1)
        actual = final["research"]["registered"]["paired"]["autonomous"]
        for v in ("before", "after"):
            self.assertIn(f">{actual[v]}/192<", svg)
        self.assertIn(">523/896<", svg)
        self.assertIn(">54/128<", svg)
        self.assertIn(">896/896<", svg)
        self.assertIn("1,408", paper.timing_page(final["research"]))
        self.assertIn("661,258,240", paper.release_page(final, training, disk))
        with self.assertRaises(ValueError):
            paper.outcome_chart(review, dict(final, native=training["identity"]))
        with self.assertRaises(ValueError):
            paper.release_page(final, training, dict(disk, tail=459))
        with self.assertRaises(ValueError):
            paper.release_page(
                final, training, dict(disk, current=dict(disk["current"], pinned=False))
            )

    def test_raw_counts_and_uncertainty(self):
        parent, result, training, end, audit, coverage, models, z = paper.read()
        self.assertEqual(z["publications"][-1]["state"], z["checkpoint"])
        self.assertFalse(z["fixed_endpoint_reached"])
        self.assertEqual(z["control"], training["checkpoint"])
        self.assertEqual(end["source"], result["verified"])
        self.assertEqual([m["update"] for m in models], [40783, 40783, 76369])
        self.assertEqual(sum(v["diagnostic"] for v in z["blocks"]), 11)
        self.assertEqual(sum(v["slow"] for v in z["blocks"]), 0)
        for item in (
            parent["records"]["elementary"]["computations"],
            end["paired"]["records"]["computations"],
        ):
            self.assertEqual(item["n"], 64)
            self.assertEqual(item["presentations"], 128)
            self.assertEqual(sum(item[k] for k in ("gains", "losses", "ties")), 64)
            self.assertLessEqual(item["interval"][0], item["delta"])
            self.assertGreaterEqual(item["interval"][1], item["delta"])
