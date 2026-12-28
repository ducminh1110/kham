"""Polite text crawler for the owner-permitted learning sites (DATA.md). Same host and path prefix as the seed,
robots.txt respected, >= DELAY s between requests, page cap, text from headings/paragraphs/list items only.
Output: OUT_DIR/<host>.jsonl.gz with {url, title, text}."""
import collections, gzip, json, os, re, sys, time, urllib.parse, urllib.request, urllib.robotparser
from html.parser import HTMLParser

UA = "kham-research-reader/0.1 (owner-permitted crawl; 1 request per 1.5 s)"
DELAY = 1.5


class P(HTMLParser):
    KEEP = {"p", "li", "h1", "h2", "h3", "h4", "td", "blockquote", "dd", "dt"}

    def __init__(self):
        super().__init__(); self.links, self.parts, self.title, self.stack, self.skip = [], [], "", [], 0

    def handle_starttag(self, tag, a):
        if tag in ("script", "style", "nav", "footer", "header", "noscript", "form"):
            self.skip += 1
        if tag == "a":
            h = dict(a).get("href")
            if h:
                self.links.append(h)
        self.stack.append(tag)

    def handle_endtag(self, tag):
        if tag in ("script", "style", "nav", "footer", "header", "noscript", "form") and self.skip:
            self.skip -= 1
        if self.stack:
            self.stack.pop()

    def handle_data(self, d):
        if self.skip or not d.strip():
            return
        if self.stack and self.stack[-1] == "title":
            self.title += d.strip()
        elif any(t in self.KEEP for t in self.stack[-3:]):
            self.parts.append(d.strip())


def crawl(seed, out_dir, cap):
    u = urllib.parse.urlparse(seed); host = u.netloc; prefix = u.path.rsplit("/", 1)[0] if u.path.count("/") > 1 else "/"
    rp = urllib.robotparser.RobotFileParser()
    try:     # fetch robots.txt with our own UA; a 4xx answer means no rules (Google's convention)
        with urllib.request.urlopen(urllib.request.Request(f"{u.scheme}://{host}/robots.txt", headers={"User-Agent": UA}), timeout=30) as r:
            rp.parse(r.read().decode("utf-8", "replace").splitlines())
    except Exception:
        rp.parse([])
    f_out = os.path.join(out_dir, host + ".jsonl.gz")
    seen, q, n, last = set(), collections.deque([seed]), 0, 0.0
    with gzip.open(f_out, "at") as g:
        while q and n < cap:
            url = q.popleft()
            if url in seen:
                continue
            seen.add(url)
            if not rp.can_fetch(UA, url):
                continue
            w = DELAY - (time.time() - last)
            if w > 0:
                time.sleep(w)
            last = time.time()
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=30) as r:
                    if "html" not in r.headers.get("Content-Type", ""):
                        continue
                    html = r.read(3_000_000).decode(r.headers.get_content_charset() or "utf-8", "replace")
            except Exception:
                continue
            p = P()
            try:
                p.feed(html)
            except Exception:
                continue
            text = "\n".join(p.parts)
            if len(text) > 300:
                g.write(json.dumps({"url": url, "title": p.title, "text": text}, ensure_ascii=False) + "\n"); n += 1
            for h in p.links:
                v = urllib.parse.urljoin(url, h).split("#")[0]
                pu = urllib.parse.urlparse(v)
                if pu.netloc == host and pu.path.startswith(prefix) and v not in seen and not re.search(r"\.(jpg|png|gif|pdf|mp3|mp4|zip|css|js)$", pu.path, re.I):
                    q.append(v)
    print(json.dumps({"site": host, "pages": n, "seen": len(seen)}), flush=True)


if __name__ == "__main__":
    out_dir, cap = sys.argv[1], int(sys.argv[2])
    os.makedirs(out_dir, exist_ok=True)
    for s in sys.argv[3:]:
        crawl(s, out_dir, cap)
