"""Rebuild the pinned, public National Law Information Center snapshot."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = date(2026, 11, 28)
BASE = "https://www.law.go.kr/LSW/lsInfoR.do"
VERSIONS = [
    ("주택임대차보호법", "276291", "2026-01-02"),
    ("주택임대차보호법 시행령", "287183", "2026-07-01"),
    ("부동산 거래신고 등에 관한 법률", "259641", "2024-05-17"),
    ("부동산 거래신고 등에 관한 법률 시행령", "290839", "2026-10-01"),
    ("부동산 거래신고 등에 관한 법률 시행규칙", "283339", "2026-02-10"),
    ("민간임대주택에 관한 특별법", "276995", "2026-01-02"),
    ("민간임대주택에 관한 특별법 시행령", "291499", "2026-10-27"),
    ("민간임대주택에 관한 특별법 시행규칙", "291515", "2026-10-27"),
    ("공공주택 특별법", "289289", "2026-09-08"),
    ("공공주택 특별법 시행령", "291909", "2026-11-17"),
    ("공공주택 특별법 시행규칙", "291921", "2026-11-13"),
    ("전세사기피해자 지원 및 주거안정에 관한 특별법", "285963", "2026-11-13"),
    ("전세사기피해자 지원 및 주거안정에 관한 특별법 시행령", "291183", "2026-11-13"),
    ("주거기본법", "280141", "2026-06-03"),
    ("주택공급에 관한 규칙", "292055", "2026-11-24"),
    ("주택법", "289171", "2026-09-08"),
    ("주거급여법", "250087", "2023-10-19"),
]


def normalized(text):
    return " ".join(text.split())


class ArticleParser(HTMLParser):
    def __init__(self, markup):
        super().__init__(convert_charrefs=True)
        self.anchor = ""
        self.depth = 0
        self.paragraph = []
        self.in_paragraph = False
        self.in_label = False
        self.articles = []
        self.feed(markup)
        self.close()

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if tag == "a" and re.fullmatch(r"J\d+:\d+", attrs.get("id", "")):
            self.anchor = attrs["id"]
        if tag == "div" and (self.depth or "lawcon" in attrs.get("class", "").split()):
            if not self.depth:
                self.article = {"key": None, "anchor": self.anchor, "labels": [], "body": [], "notes": []}
            self.depth += 1
        if not self.depth:
            return
        if tag == "p":
            self.paragraph = []
            self.in_paragraph = True
            self.is_note = attrs.get("class") == "pty1_de2"
        elif tag == "input" and attrs.get("name") == "joNoList":
            self.article["key"] = attrs.get("id")
        elif tag == "label" and attrs.get("for", "").startswith("Y"):
            self.in_label = True
        elif tag == "br" and self.in_paragraph:
            self.paragraph.append("\n")

    def handle_endtag(self, tag):
        if not self.depth:
            return
        if tag == "label":
            self.in_label = False
        elif tag == "p" and self.in_paragraph:
            parts = [normalized(p) for p in "".join(self.paragraph).split("\n")]
            if text := "\n".join(part for part in parts if part):
                self.article["notes" if self.is_note else "body"].append(text)
            self.in_paragraph = False
        elif tag == "div":
            self.depth -= 1
            if not self.depth and self.article["key"]:
                self.articles.append(self.article)

    def handle_data(self, text):
        if self.depth and self.in_paragraph:
            self.paragraph.append(text)
        if self.depth and self.in_label:
            self.article["labels"].append(text)


def download(version):
    name, seq, effective = version
    assert date.fromisoformat(effective) <= SNAPSHOT
    url = BASE + "?" + urlencode({"lsiSeq": seq, "ancYnChk": "0", "efYd": effective.replace("-", "")})
    request = Request(url, headers={"User-Agent": "CH4-public-law-snapshot/1.0"})
    with urlopen(request, timeout=25) as response:
        markup = response.read().decode("utf-8")
    parser = ArticleParser(markup)
    displayed = len(set(re.findall(r'<input name="joNoList" id="Y(\d+)"', markup)))
    if not displayed or len(parser.articles) != displayed:
        raise ValueError(f"Missing/duplicate official article containers for {name}: {displayed}/{len(parser.articles)}")

    rows, skipped = [], {"repealed": 0, "future_annotation": 0}
    for item in parser.articles:
        label = normalized("".join(item["labels"]))
        match = re.match(r"(제\d+조(?:의\d+)?)\s*(.*)", label)
        if not match or not item["anchor"] or not item["body"]:
            raise ValueError(f"Invalid article in {name}: {item['key']}")
        article, heading = match.groups()
        body = "\n".join(item["body"])
        if re.match(r"^삭제(?:\s|$)", body.removeprefix(label).strip()) or heading.startswith("삭제"):
            skipped["repealed"] += 1
            continue
        dates = [date(int(y), int(m), int(d)) for y, m, d in re.findall(
            r"\[시행일\s*:\s*(\d{4})\.\s*(\d+)\.\s*(\d+)\.", "\n".join(item["notes"]))]
        if any(value > SNAPSHOT for value in dates):
            skipped["future_annotation"] += 1
            continue
        rows.append({"row_id": f"{seq}:{item['anchor']}", "law_name": name, "article": article,
                     "heading": heading.removeprefix("(").removesuffix(")"),
                     "effective_on": effective, "article_effective_on": max(dates).isoformat() if dates else None,
                     "source_url": url + "#" + item["anchor"], "text": body})
    if len({row["article"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate article numbers for {name}")
    return rows, {"law_name": name, "version": seq, "effective_on": effective, "source_url": url,
                  "active_articles": len(rows), "excluded": skipped}


def main():
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(download, VERSIONS))
    rows = [row for articles, _ in results for row in articles]
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    manifest = {"as_of": SNAPSHOT.isoformat(), "publisher": "국가법령정보센터",
                "articles": len(rows), "sha256": sha256(payload).hexdigest(),
                "sources": [version for _, version in results]}
    (ROOT / "data/housing_laws.jsonl").write_bytes(payload)
    (ROOT / "data/law_sources.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(len(rows), manifest["sha256"])


if __name__ == "__main__":
    main()
