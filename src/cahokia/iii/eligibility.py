"""Physical-row preserving adapters for the reviewed III public source snapshots."""

import re
from urllib.parse import urlsplit

from cahokia.data.mixture import CODE_LICENSES

POLICY = "iii-open-v1"
BOUND = 192 * 1024
CC = re.compile(
    r"Creative Commons - Attribution( Share-Alike)? - https://creativecommons\.org/licenses/"
    r"(by(?:-sa)?)/(?:1\.0|2\.0|2\.5|3\.0|4\.0)/"
)
PUBLIC = {
    "Public Domain",
    "Creative Commons Zero - Public Domain - https://creativecommons.org/publicdomain/zero/1.0/",
}
CONFLICT = re.compile(
    r"(?i)\b(?:gnu (?:affero |lesser )?general public licen[cs]e|[al]?gpl[- ]?[23]?|"
    r"proprietary and confidential|non[- ]commercial use only|cc[- ]by[- ](?:nc|nd))\b"
)
ENGLISH = re.compile(
    r"(?i)\b(?:of|the|that|which|with|in|and|as|for|is|it|are|from|on|this|to|or|a)\b"
)


def licensed(s):
    if not isinstance(s, str):
        return False
    if s in PUBLIC:
        return True
    m = CC.fullmatch(s)
    return bool(m and bool(m[1]) == (m[2] == "by-sa"))


def source_row(shard, raw):
    """Return the mapped row and, if excluded, one reason for the rejected physical cursor."""
    row = {k: raw.get(field) for k, field in shard["fields"].items()}
    if shard.get("policy") != POLICY:
        return row, None
    name = shard["name"]
    text = row["text"]
    if not isinstance(text, str) or len(text) > BOUND:
        return row, "size"
    if name.startswith("python"):
        if str(row["license"]).lower() not in CODE_LICENSES or row["generated"] is not False:
            return row, "code_license_or_generated"
        if CONFLICT.search(text):
            return row, "conflicting_terms"
        if not row["group"] or not row["id"]:
            return row, "no_attribution"
        # Collapse same-name repository mirrors across owners, preserving the exact owner in id.
        row["id"] = str(row["group"]) + "/" + str(row["id"])
        row["group"] = "repo/" + str(row["group"]).rsplit("/", 1)[-1]
    elif name.startswith("wiki"):
        if not row["id"] or not row["group"]:
            return row, "no_attribution"
        row["group"] = "enwiki/" + str(row["group"])
    else:
        md = raw["metadata"]
        license = md.get("license")
        if not licensed(license):
            return row, "license"
        row["license"] = license
        if name in ("libretexts", "pressbooks", "oercommons"):
            row["group"] = md.get("url" if name == "oercommons" else "book_url")
            if not md.get("url"):
                return row, "no_attribution"
        elif name.startswith("books"):
            row["group"] = md.get("book_id")
            if not md.get("url"):
                return row, "no_attribution"
        else:
            licenses = md.get("all_licenses")
            if not isinstance(licenses, list) or not licenses or not all(map(licensed, licenses)):
                return row, "thread_license"
            site = name + ".stackexchange.com"
            url = urlsplit(md.get("url", ""))
            if md.get("site") != site or url.hostname != site or not md.get("authors"):
                return row, "no_attribution"
            row["group"] = row["id"] = md["url"]
            if "wikipedia.org/wiki/" in text.lower():
                return row, "linked_wikipedia"
        if shard["domain"] == "educational":
            # Reject boilerplate, fragmentary front matter and non-English pages.
            words = text.split()
            if len(words) < 80 or len(ENGLISH.findall(text)) < 0.075 * len(words):
                return row, "fragment_or_language"
    return row, None
