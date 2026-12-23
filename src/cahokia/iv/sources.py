"""Rights, attribution, quality and split boundaries on newly downloaded public snapshots."""

from dataclasses import dataclass
import gzip
from html.parser import HTMLParser
import json
import re
from urllib.parse import urlsplit

from cahokia.campaign import artifact_home
from cahokia.data.mixture import split_document
from cahokia.iii.corpus import index_entries
from cahokia.iii.eligibility import licensed, POLICY, source_row, CONFLICT
from cahokia.iii.sources import SECRET, rejected

from .campaign import home, read, put, file_hash

DOMAINS = ("prose", "narrative", "technical", "python", "science")
RATIO = (30, 20, 15, 20, 15)
OPL = "Open Parliament Licence - https://www.parliament.uk/site-information/copyright-parliament/open-parliament-licence/"
CONTACT = re.compile(r"(?i)\b[\w.+%-]+@[\w.-]+\.[a-z]{2,8}\b|(?:\+1[ -]?)?\(\d{3}\) ?\d{3}-\d{4}\b")
CONTROL = re.compile(r"<\|[a-z_]+\|>")
OPEN = re.compile(r"(?i)^(?:the|a|an)\s+")
POLICY_ID = "assembly-curation-v1"
# The previous custodian supplied hashes, never the protected answers.
OLD_CATALOG = "396db48f60d40ca58c0cd68b2e932aaecc9a55a8ee3af4799f391083041858b0"
OLD_INDEX = "e4d4ae4b3a1bb660f8703617956d1c9be1176c3a030fe6efec7be5e9cfc130db"


def exclusions():
    dest = home() / "exclusions.json"
    if not dest.exists():
        root = artifact_home() / "iii/data/production"
        if (
            file_hash(root / "catalog.json") != OLD_CATALOG
            or file_hash(root / "dev.idx") != OLD_INDEX
        ):
            raise ValueError("historical exclusions changed")
        meta = read(root / "catalog.json")
        deny = meta["exclude"]
        for *_, group, doc in index_entries(root / "dev.idx"):
            deny["groups"].append(group.hex())
            deny["documents"].append(doc.hex())
        put(
            dest,
            dict(
                catalog=OLD_CATALOG,
                dev=OLD_INDEX,
                seed=meta["seed"],
                hashes={k: sorted(set(v)) for k, v in deny.items()},
            ),
        )
    d = read(dest)
    if d["catalog"] != OLD_CATALOG or d["dev"] != OLD_INDEX or d["seed"] != 20261214:
        raise ValueError("historical exclusion source")
    return d


def parts(text, limit=32768):
    """Trim only incomplete edges, split long works at a paragraph or word boundary."""
    left = 0
    while left < len(text):
        end = min(left + limit, len(text))
        if end < len(text):
            for c in ("\n\n", "\n", ". ", " "):
                boundary = text.rfind(c, left + limit // 2, end)
                if boundary != -1:
                    end = boundary + len(c)
                    break
        section = text[left:end].strip()
        if section:
            yield section
        left = end


@dataclass(slots=True)
class Document:
    root: str
    attribution: dict
    text: str
    reply: str = ""


def physical(path, tick):
    """Keep physical row identity even when a malformed or huge record is dropped."""
    if path.suffix == ".parquet":
        from pyarrow.parquet import ParquetFile

        with ParquetFile(path) as f:
            for batch in f.iter_batches(batch_size=128, use_threads=False):
                tick()
                yield from batch.to_pylist()
        return
    with gzip.open(path, "rb") as stream:
        limit = 4 << 20
        while line := stream.readline(limit + 1):
            if len(line) > limit:
                while line and not line.endswith(b"\n"):
                    tick()
                    line = stream.readline(limit)
                yield None
            else:
                yield json.loads(line)


def thread(name, r):
    md = r["metadata"]
    site = name.rstrip("0123456789") + ".stackexchange.com"
    url = md.get("url", "")
    return (
        md.get("site") == site
        and urlsplit(url).hostname == site
        and url.endswith("/questions/" + str(r["id"]))
        and md.get("authors")
        and licensed(md.get("license"))
        and md.get("all_licenses")
        and all(licensed(v) for v in md["all_licenses"])
    )


def natural(name, domain, r, counts):
    text = r["content" if domain == "python" else "text"]
    if not isinstance(text, str):
        counts["missing_text"] += 1
        return
    if domain == "narrative":
        m = r["metadata"]
        if m.get("language") != "en":
            counts["language"] += 1
            return
        if name.startswith("literature"):
            if m.get("license") != "Public Domain" or not m.get("title") or not m.get("url"):
                counts["book_rights"] += 1
                return
            root = "book/" + OPEN.sub("", m["title"]).strip().casefold()
            # Skip transcription and source notices, and retain the work ID for attribution.
            text = text.partition("\n\n")[2] if "gutenberg" in text[:512].lower() else text
            credit = dict(title=m["title"], url=m["url"], license=m["license"])
        else:
            if m.get("license") != OPL or not r.get("id"):
                counts["parliament_rights"] += 1
                return
            root = "hansard/" + str(r["id"])
            credit = dict(id=r["id"], year=m["year"], license=OPL)
        for section, body in enumerate(parts(text)):
            if len(body) < 1024 or re.search(
                r"(?i)project gutenberg|www\.pgdp\.net|end of th[ei]s? project", body
            ):
                counts["fragment_or_notice"] += 1
                continue
            if SECRET.search(body) or "\ufffd" in body or "\0" in body or CONTACT.search(body):
                counts["unsafe"] += 1
                continue
            if body.count(" ") < len(body) // 10 or len(set(body.split())) < 100:
                counts["low_diversity"] += 1
                continue
            yield Document(root, dict(credit, section=section), body)
        return

    if domain == "python":
        if not r.get("path", "").lower().endswith(".py") or re.search(
            r"(?i)(?:^|/)(?:vendor|vendored|third_party|node_modules|generated|dist|build|migrations)/",
            r["path"],
        ):
            counts["path"] += 1
            return
        if split_document(r["repo_name"].casefold()) != "train":
            counts["reserved"] += 1
            return
        if not 256 <= len(text) <= 49152 or not re.search(
            r"(?m)^\s*(?:async def|def|class|import|from|assert)\s", text
        ):
            counts["code_shape"] += 1
            return
        fields = dict(
            text="content",
            group="repo_name",
            id="path",
            license="license",
            generated="autogenerated",
        )
        credit = dict(repo=r["repo_name"], path=r["path"], license=r["license"])
    elif name.startswith("wiki"):
        if split_document(str(r["id"])) != "train" or len(text) < 640:
            counts["reserved_or_stub"] += 1
            return
        fields = dict(text="text", group="id", id="url")
        credit = dict(title=r["title"], url=r["url"], license="CC-BY-SA-3.0")
    else:
        md = r["metadata"]
        if domain in ("technical", "science"):
            if not thread(name, r):
                counts["thread_rights"] += 1
                return
            credit = dict(url=md["url"], authors=md["authors"], license=md["all_licenses"])
        else:
            credit = {k: md.get(k) for k in ("title", "url", "author", "license")}
        fields = dict(text="text", group="metadata", id="id")
    # The established per-record allowlist checks all thread revisions and code licenses.
    shard = dict(
        name=name.rstrip("0123456789") if domain in ("technical", "science") else name,
        domain="educational" if domain == "prose" and not name.startswith("wiki") else domain,
        fields=fields,
        policy=POLICY,
    )
    row, problem = source_row(shard, r)
    if not problem and domain != "python" and CONTACT.search(text):
        problem = "contact"
    if not problem and (
        len(text) < 350 or CONTROL.search(text) or text.count("http") > len(text) // 240 + 4
    ):
        problem = "fragment_or_links"
    if (
        not problem
        and domain == "python"
        and (
            text.count("\\x") > 30
            or re.search(
                r"(?i)(?:do not edit|auto.?generated|all rights reserved[.,]?\s+no )", text
            )
        )
    ):
        problem = "generated_or_restricted"
    if not problem:
        problem = rejected(row, domain)
    if problem:
        counts[problem] += 1
        return
    yield Document(str(row["group"]), credit, text)


class Plain(HTMLParser):
    """Drop markup while preserving paragraph breaks and indentation inside code."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.output = []

    def handle_starttag(self, tag, attrs):
        if tag in ("p", "br", "li", "pre", "blockquote"):
            self.output.append("\n")

    def handle_endtag(self, tag):
        if tag in ("p", "li", "pre", "blockquote"):
            self.output.append("\n")

    def handle_data(self, data):
        self.output.append(data)


def plain(text):
    p = Plain()
    p.feed(text)
    p.close()
    return re.sub(r"\n{3,}", "\n\n", "".join(p.output)).strip()


def suitable(a, b):
    if not (12 <= len(a) <= 1600 and 48 <= len(b) <= 3000):
        return False
    both = a + "\n" + b
    return (
        "�" not in both
        and "\0" not in both
        and len(set(both.split())) > 12
        and not any(x.search(both) for x in (CONTACT, SECRET, CONTROL, CONFLICT))
        and not re.search(
            r"(?i)https?://|(?:see|shown|as) (?:in )?(?:the |this )?(?:image|picture|photo|link|chart|diagram)|\b(?:edit|update)\s*:|^@\w+",
            both,
        )
        and not re.search(
            r"(?i)\b(?:as an ai|as a language model|i am an ai|as an artificial intelligence)\b", b
        )
    )


def assistant_rows(path, counts, tick):
    prompts = {}
    chosen = {}
    for i, r in enumerate(physical(path, tick), 1):
        counts["rows"] = i
        if (
            r["lang"] != "en"
            or r["deleted"]
            or not r["review_result"]
            or r["synthetic"]
            or r["tree_state"] != "ready_for_export"
            or not r["labels"]
        ):
            counts["language_or_review"] += 1
            continue
        label = dict(zip(r["labels"]["name"], r["labels"]["value"], strict=True))
        if (
            label.get("quality", 0) < 0.55
            or max(
                label.get(k, 0)
                for k in (
                    "spam",
                    "pii",
                    "toxicity",
                    "hate_speech",
                    "not_appropriate",
                    "sexual_content",
                    "lang_mismatch",
                )
            )
            > 0.1
        ):
            counts["quality"] += 1
            continue
        if r["role"] == "prompter" and not r["parent_id"]:
            prompts[r["message_id"]] = r["text"]
        elif r["role"] == "assistant" and r["rank"] in (0, None):
            key = r["parent_id"]
            if key not in chosen or label["quality"] > chosen[key][0]:
                chosen[key] = label["quality"], i, r["message_id"], r["text"]
        else:
            counts["other_turn"] += 1
    for key, (_, i, answer, text) in chosen.items():
        if key not in prompts or not suitable(prompts[key], text):
            counts["ineligible_pair"] += 1
            continue
        yield (
            i,
            Document(
                "oasst/" + key,
                dict(question=key, answer=answer, license="Apache-2.0"),
                prompts[key],
                text,
            ),
        )


def qa_rows(name, path, counts, tick):
    site = name.removeprefix("qa")
    primary = home() / "input" / (site + "0.gz")
    # Match per-thread attribution and licenses to structured question and answer IDs.
    pairs = {}
    for i, r in enumerate(physical(path, tick), 1):
        counts["rows"] = i
        url = r["metadata"][0]
        if url != f"https://{site}.stackexchange.com/questions/{r['qid']}":
            counts["id_mismatch"] += 1
            continue
        best = [
            a
            for a in r["answers"]
            if a["selected"] and a["pm_score"] >= 3 and a["author"] and a["answer_id"]
        ]
        if len(best) != 1:
            counts["accepted_answer"] += 1
            continue
        a = best[0]
        text, reply = plain(r["question"]), plain(a["text"])
        if not suitable(text, reply):
            counts["unsuitable"] += 1
            continue
        pairs[url] = (
            i,
            text,
            reply,
            dict(author=a["author"], answer=a["answer_id"], score=a["pm_score"]),
        )
    for j, r in enumerate(physical(primary, tick), 1):
        if j % 256 == 0:
            tick()
        if not r or not thread(site, r):
            continue
        m = r["metadata"]
        url = m["url"]
        if url not in pairs:
            continue
        i, a, b, meta = pairs.pop(url)

        # A URL identifies the same thread across snapshots. Reject major text drift.
        def norm(t):
            return re.sub(r"\W+", "", t.casefold())

        original = norm(r["text"])
        if norm(a)[:40] not in original or norm(b)[:48] not in original:
            counts["revision_drift"] += 1
            continue
        yield (
            i,
            Document(
                url,
                dict(
                    meta,
                    url=url,
                    authors=m["authors"],
                    license=m["all_licenses"],
                    thread_source=site + "0",
                    thread_row=j,
                ),
                a,
                b,
            ),
        )
    counts["unmatched"] += len(pairs)


def stream(name, spec, counts, tick):
    path = home() / "input" / spec["local"]
    domain = spec["domain"]
    if name.startswith("qa"):
        yield from qa_rows(name, path, counts, tick)
    elif name == "oasst":
        yield from assistant_rows(path, counts, tick)
    else:
        for index, r in enumerate(physical(path, tick), 1):
            if index % 128 == 1:
                tick()
            counts["rows"] = index
            if not r:
                counts["size"] += 1
                continue
            for d in natural(name, domain, r, counts):
                yield index, d
