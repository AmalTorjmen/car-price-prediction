#!/usr/bin/env python3
"""
Raw scraper for car ads: Automobile.tn and Baniola.tn -- NEW (Neuf) and USED (Occasion)
Academic ML project (CRISP-DM) -- raw data collection only.

Output CSV columns (13, in this exact order):
  source, vehicle_condition, price, brand, model, year, mileage_km, fuel_type,
  transmission, fiscal_power, engine_capacity, body_type, location

How each site separates new and used (checked on the live sites)
  Automobile.tn  used : /fr/occasion  (classified ads, numeric id, ~1,800 ads)
                 new  : /fr/neuf      (price catalogue brand -> model -> version)
  Baniola.tn     used : /voitures     (classified ads, /details/<id>/..., ~4,700 ads)
                 new  : /voitures-neuves (catalogue brand -> model -> version)
  `vehicle_condition` = "Neuf" or "Occasion" according to the section the record comes
  from. For "Neuf" a record is one catalogue VERSION page: it shows a list price
  ("à partir de ...") and the technical sheet, but no year, no mileage and no location.
  Those three columns are therefore left EMPTY for "Neuf" (nothing is invented).

Rules implemented
  * Values are stored exactly as displayed on the page. The only processing is
    HTML-whitespace collapsing (runs of spaces/newlines -> one space).
    No cleaning, no conversion, no imputation. Missing values stay empty.
  * No record is removed for being incomplete or suspicious.
  * De-duplication per (site, condition, ad id / catalogue path). The keys live in a side
    file (<output>.seen), so the CSV itself contains only the 13 columns.
  * The CSV is appended row by row: an interrupted run can be restarted.
  * Collection order: new catalogues first (small, complete), then Automobile.tn used,
    then Baniola.tn used to fill the target.
  * robots.txt is enforced for every URL; delays between requests; retries with
    back-off; a source is stopped after repeated HTTP 403 (no bypass).
  * Cross-site duplicates are NOT removed here (data-preparation step).

Parsing was written from: 1 Automobile.tn used ad, 2 Baniola used ads, and (new) 1
Automobile.tn catalogue version page + 1 Baniola catalogue version page. Check the
fill-rate report printed at the end.
"""
import argparse
import csv
import logging
import os
import random
import re
import sys
import time
from collections import deque
from urllib import robotparser
from urllib.parse import parse_qs, urlencode, urljoin, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup, Comment

# --------------------------------------------------------------------------- #
# CONFIG
# --------------------------------------------------------------------------- #
CONTACT = "CHANGE_ME@your-university.tn"   # <-- put your real contact address
USER_AGENT = f"AcademicCarPriceBot/1.0 (university ML project; contact: {CONTACT})"

SRC_AUTO = "Automobile.tn"
SRC_BAN = "Baniola.tn"

COND_NEW = "Neuf"
COND_USED = "Occasion"

DATA_FIELDS = ["price", "brand", "model", "year", "mileage_km", "fuel_type",
               "transmission", "fiscal_power", "engine_capacity", "body_type", "location"]
COLUMNS = ["source", "vehicle_condition"] + DATA_FIELDS

log = logging.getLogger("scraper")


class BlockedError(Exception):
    """Raised when a site keeps answering 403: we stop instead of bypassing."""


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
MONEY = re.compile(r"\d[\d\s\u00a0\u202f.,]*\s*(?:DT|TND|dt|tnd)(?![A-Za-z])")
DATE_RE = re.compile(r"^(Il y a\s.+|Aujourd.hui.*|Hier.*|\d{1,2}[/.]\d{1,2}[/.]\d{2,4})$", re.I)
NEGOTIABLE = {"négociable", "negociable", "à discuter", "a discuter"}


def collapse(s):
    return re.sub(r"[ \t\r\n]+", " ", s).strip(" \t\r\n")


def norm(s):
    """Only used for MATCHING labels, never for stored values."""
    return s.replace("\xa0", " ").replace("\u202f", " ").replace("\u2019", "'").strip().lower()


def clean_soup(html):
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style", "noscript", "template"]):
        t.decompose()
    return soup


def strings_after(tag):
    out = []
    for s in tag.find_all_next(string=True):
        if isinstance(s, Comment):
            continue
        t = collapse(s)
        if t:
            out.append(t)
    return out


def find_price(h1, stop_texts, max_tags, max_len=60):
    """Find the price near the title. The number and the currency may be in different
    tags ("28 900" + "DT"), so we look at the text of whole short ELEMENTS and keep the
    shortest one containing an amount. Scanning stops at the first element whose own
    text is in `stop_texts` (a button placed right after the price block)."""
    best = None
    for i, tag in enumerate(h1.find_all_next(True)):
        if i >= max_tags:
            break
        own = norm(" ".join(collapse(x) for x in tag.find_all(string=True, recursive=False)
                            if not isinstance(x, Comment)))
        if own in stop_texts:
            break
        txt = collapse(tag.get_text(" "))
        if len(txt) <= max_len:
            m = MONEY.search(txt)
            if m and (best is None or len(txt) < len(best[2])):
                best = (m.group(0).strip(), tag, txt)
    return best


def split_dates(items):
    out = []
    for s in items:
        m = re.match(r"^(.*?)\s*(Il y a\s.+|Aujourd.hui.*|Hier.*)$", s)
        if m:
            if m.group(1):
                out.append(m.group(1))
            out.append(m.group(2))
        else:
            out.append(s)
    return out


# --------------------------------------------------------------------------- #
# HTTP layer with robots.txt, delays, retries
# --------------------------------------------------------------------------- #
class Http:
    def __init__(self, min_delay, max_delay, timeout=30):
        self.min_delay, self.max_delay, self.timeout = min_delay, max_delay, timeout
        self.s = requests.Session()
        self.s.headers.update({
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.5",
        })
        self._robots = {}
        self.consec_403 = 0

    def robots(self, url):
        p = urlparse(url)
        base = f"{p.scheme}://{p.netloc}"
        if base not in self._robots:
            rp = robotparser.RobotFileParser()
            try:
                r = self.s.get(base + "/robots.txt", timeout=self.timeout)
                if r.status_code == 200:
                    rp.parse(r.text.splitlines())
                elif 400 <= r.status_code < 500:
                    rp.parse([])            # no robots.txt -> no restriction (standard)
                else:
                    rp.disallow_all = True  # server error -> be conservative
                rp.modified()               # required, otherwise can_fetch() is always False
            except requests.RequestException as e:
                log.warning("robots.txt unreachable for %s (%s) -> treating as disallowed", base, e)
                rp.disallow_all = True
                rp.modified()
            self._robots[base] = rp
        return self._robots[base]

    def allowed(self, url):
        ok = self.robots(url).can_fetch(USER_AGENT, url)
        if not ok:
            log.warning("robots.txt disallows %s -> skipped", url)
        return ok

    def pause(self, url):
        d = random.uniform(self.min_delay, self.max_delay)
        cd = self.robots(url).crawl_delay(USER_AGENT)
        if cd:
            d = max(d, float(cd))
        time.sleep(d)

    def get(self, url):
        if not self.allowed(url):
            return None
        for attempt in range(1, 4):
            self.pause(url)
            try:
                r = self.s.get(url, timeout=self.timeout)
            except requests.RequestException as e:
                log.warning("request error %s (attempt %d): %s", url, attempt, e)
                time.sleep(5 * attempt)
                continue
            if r.status_code == 200:
                self.consec_403 = 0
                if not r.encoding or r.encoding.lower() == "iso-8859-1":
                    r.encoding = "utf-8"
                return r.text
            if r.status_code == 403:
                self.consec_403 += 1
                log.warning("403 on %s", url)
                if self.consec_403 >= 3:
                    raise BlockedError("Repeated 403: the site refuses automated access. Stopping.")
                return None
            if r.status_code in (404, 410):
                return None
            if r.status_code in (429, 503):
                wait = r.headers.get("Retry-After", "")
                wait = int(wait) if wait.isdigit() else 30 * attempt
                log.warning("HTTP %s on %s -> waiting %ss", r.status_code, url, wait)
                time.sleep(wait)
                continue
            log.warning("HTTP %s on %s", r.status_code, url)
            time.sleep(5 * attempt)
        return None


# --------------------------------------------------------------------------- #
# CSV store (13 columns) + side file of ad ids for resume / de-dup
# --------------------------------------------------------------------------- #
class Store:
    def __init__(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path, self.seen_path = path, path + ".seen"
        self.seen, self.count = set(), {}
        csv_exists = os.path.exists(path) and os.path.getsize(path) > 0
        seen_exists = os.path.exists(self.seen_path)
        if csv_exists and not seen_exists:
            sys.exit(f"{path} exists but {self.seen_path} is missing: cannot de-duplicate on resume. "
                     "Rename/delete the CSV or restore the .seen file.")
        if csv_exists:
            with open(path, newline="", encoding="utf-8-sig") as f:
                header = next(csv.reader(f), [])
            if header != COLUMNS:
                sys.exit(f"{path} has a different header ({len(header)} columns) than the expected "
                         f"{len(COLUMNS)} columns (old 12-column file?). Rename/delete it and its "
                         ".seen file to start the new dataset.")
            with open(path, newline="", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    k = (row["source"], row["vehicle_condition"])
                    self.count[k] = self.count.get(k, 0) + 1
            with open(self.seen_path, encoding="utf-8") as f:
                self.seen = {line.rstrip("\n") for line in f if line.strip()}
        self.f = open(path, "a", newline="", encoding="utf-8-sig")
        # a stale .seen without its CSV must not leak into a fresh dataset
        self.ids = open(self.seen_path, "a" if csv_exists else "w", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=COLUMNS, extrasaction="ignore")
        if not csv_exists:
            self.w.writeheader()

    @staticmethod
    def key(source, condition, ad_id):
        return f"{source}|{condition}|{ad_id}"

    def has(self, source, condition, ad_id):
        return self.key(source, condition, ad_id) in self.seen

    def n(self, source, condition):
        return self.count.get((source, condition), 0)

    def total(self):
        return sum(self.count.values())

    def add(self, source, condition, ad_id, row):
        out = {c: row.get(c, "") for c in DATA_FIELDS}
        out["source"] = source
        out["vehicle_condition"] = condition
        self.w.writerow(out)
        self.f.flush()
        k = self.key(source, condition, ad_id)
        self.ids.write(k + "\n")
        self.ids.flush()
        self.seen.add(k)
        self.count[(source, condition)] = self.n(source, condition) + 1

    def close(self):
        self.f.close()
        self.ids.close()


# --------------------------------------------------------------------------- #
# Sitemap discovery (optional, uses Sitemap: lines of robots.txt)
# --------------------------------------------------------------------------- #
def sitemap_urls(http, base, url_re, cap=20000):
    sms = http.robots(base + "/").site_maps() or []
    stack, seen_sm, out = list(sms), set(), []
    while stack and len(out) < cap:
        sm = stack.pop()
        if sm in seen_sm:
            continue
        seen_sm.add(sm)
        xml = http.get(sm)
        if not xml:
            continue
        for loc in re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", xml):
            if loc.endswith(".xml") or ".xml?" in loc:
                stack.append(loc)
            elif url_re.match(loc):
                out.append(loc)
    log.info("sitemap discovery on %s -> %d ad URLs", base, len(out))
    return out


# --------------------------------------------------------------------------- #
# AUTOMOBILE.TN
# --------------------------------------------------------------------------- #
AUTO_BASE = "https://www.automobile.tn"
AUTO_AD_RE = re.compile(r"^https://www\.automobile\.tn/fr/occasion/(?:s=[^/]*/\d+/)?"
                        r"([a-z0-9-]+)/([a-z0-9-]+)/(\d+)$")
AUTO_LABELS = {
    "kilométrage": "mileage_km", "mise en circulation": "year", "énergie": "fuel_type",
    "boite vitesse": "transmission", "boîte vitesse": "transmission",
    "puissance fiscale": "fiscal_power", "cylindrée": "engine_capacity",
    "carrosserie": "body_type", "gouvernorat": "location",
    "marque": "brand", "modèle": "model",
}
AUTO_LABELS_SORTED = sorted(AUTO_LABELS.items(), key=lambda kv: -len(kv[0]))


def canonical_auto(href, base_url):
    m = AUTO_AD_RE.match(urljoin(base_url, href).split("#")[0].split("?")[0])
    if not m:
        return None
    brand, model, ad_id = m.groups()
    return ad_id, f"{AUTO_BASE}/fr/occasion/{brand}/{model}/{ad_id}"


def automobile_urls(http, args):
    seen = set()
    if args.use_sitemap:
        rx = re.compile(r"^https://www\.automobile\.tn/fr/occasion/[a-z0-9-]+/[a-z0-9-]+/\d+$")
        for u in sitemap_urls(http, AUTO_BASE, rx):
            ad_id = u.rsplit("/", 1)[1]
            if ad_id not in seen:
                seen.add(ad_id)
                yield ad_id, u
    for page in range(1, args.max_list_pages + 1):
        candidates = [f"{AUTO_BASE}/fr/occasion/s=/{page}"]
        if page == 1:
            candidates.append(f"{AUTO_BASE}/fr/occasion")
        found = []
        for url in candidates:
            html = http.get(url)
            if not html:
                continue
            soup = BeautifulSoup(html, "lxml")
            for a in soup.find_all("a", href=True):
                c = canonical_auto(a["href"], url)
                if c:
                    found.append(c)
            if found:
                break
        new = [(i, u) for i, u in dict(found).items() if i not in seen]
        log.info("Automobile.tn list page %d: %d ads (%d new)", page, len(set(found)), len(new))
        if not found:
            break
        for i, u in new:
            seen.add(i)
            yield i, u


def parse_automobile(html, url):
    soup = clean_soup(html)
    h1 = soup.find("h1")
    row = {}
    if h1 is None:
        return row
    fp = find_price(h1, {"ajouter au comparateur"}, max_tags=250)
    if fp:
        row["price"] = fp[0]
    else:
        log.warning("Automobile.tn: no price found on %s", url)
    # "Label value" list items (first occurrence of each label wins)
    for li in h1.find_all_next("li"):
        txt = collapse(li.get_text(" "))
        n = norm(txt)
        for lab, key in AUTO_LABELS_SORTED:
            if n == lab or n.startswith(lab + " "):
                if key not in row:
                    row[key] = txt[len(lab):].strip()
                break
    return row


# --------------------------------------------------------------------------- #
# BANIOLA.TN
# --------------------------------------------------------------------------- #
BAN_BASE = "https://baniola.tn"
BAN_AD_RE = re.compile(r"^https://baniola\.tn/details/(\d+)/[^?#]*$")
BAN_LABELS = {
    "marque": "brand", "modèle": "model", "année": "year", "kilométrage": "mileage_km",
    "carburant": "fuel_type", "boîte de vitesse": "transmission",
    "puissance fiscale": "fiscal_power", "cylindrée": "engine_capacity",
    "carrosserie": "body_type",
}


def with_page(url, page, param="page", path_mode=False):
    p = urlparse(url)
    if path_mode:
        return urlunparse(p._replace(path=p.path.rstrip("/") + f"/page/{page}"))
    q = parse_qs(p.query)
    q[param] = [str(page)]
    return urlunparse(p._replace(query=urlencode(q, doseq=True)))


def infer_pagination(soup):
    for a in soup.find_all("a", href=True):
        q = parse_qs(urlparse(a["href"]).query)
        for k in ("page", "p", "pg", "paged"):
            if k in q and q[k] and q[k][0].isdigit():
                return k, False
        if re.search(r"/page/\d+", a["href"]):
            return "page", True
    return "page", False


def baniola_detail_links(soup, base_url):
    out = {}
    for a in soup.find_all("a", href=True):
        u = urljoin(base_url, a["href"]).split("#")[0].split("?")[0]
        m = BAN_AD_RE.match(u)
        if m:
            out[m.group(1)] = u
    return out


def baniola_urls(http, args):
    seen = set()
    if args.use_sitemap:
        for u in sitemap_urls(http, BAN_BASE, BAN_AD_RE):
            ad_id = BAN_AD_RE.match(u).group(1)
            if ad_id not in seen:
                seen.add(ad_id)
                yield ad_id, u
    seeds = [f"{BAN_BASE}/voitures"]
    brands_html = http.get(f"{BAN_BASE}/voitures/marques")
    if brands_html:
        bs = BeautifulSoup(brands_html, "lxml")
        rx = re.compile(r"^https://baniola\.tn/voitures/marques/[a-z0-9-]+/?$")
        for a in bs.find_all("a", href=True):
            u = urljoin(BAN_BASE, a["href"]).split("#")[0].split("?")[0]
            if rx.match(u) and u not in seeds:
                seeds.append(u)
    log.info("Baniola.tn: %d listing seeds (all ads + brand pages)", len(seeds))
    for seed in seeds:
        param, path_mode = "page", False
        for page in range(1, args.max_list_pages + 1):
            url = seed if page == 1 else with_page(seed, page, param, path_mode)
            html = http.get(url)
            if not html:
                break
            soup = BeautifulSoup(html, "lxml")
            if page == 1:
                param, path_mode = infer_pagination(soup)
            links = baniola_detail_links(soup, url)
            new = {i: u for i, u in links.items() if i not in seen}
            log.info("Baniola.tn %s p%d: %d ads (%d new)", seed.rsplit("/", 1)[-1], page,
                     len(links), len(new))
            if not new:
                break            # page ignored / end of pagination
            for i, u in new.items():
                seen.add(i)
                yield i, u


def parse_baniola(html, url):
    soup = clean_soup(html)
    h1 = soup.find("h1")
    row = {}
    if h1 is None:
        return row
    after = strings_after(h1)
    nrm = [norm(s) for s in after]

    # header block: price, optional "Négociable" note, location, relative date
    stop = nrm.index("favoris") if "favoris" in nrm else min(len(after), 12)
    fp = find_price(h1, {"favoris"}, max_tags=80)
    if fp is None:
        log.warning("Baniola.tn: no price found on %s", url)
    else:
        row["price"] = fp[0]
        tag_strs = [collapse(x) for x in fp[1].strings
                    if not isinstance(x, Comment) and collapse(x)]
        k = len(tag_strs)
        idx = next((j for j in range(len(after) - k + 1) if after[j:j + k] == tag_strs), None)
        if idx is not None:
            rest = split_dates(after[idx + k:stop])
            di = next((i for i, x in enumerate(rest) if DATE_RE.match(x)), None)
            before = rest[:di] if di is not None else rest
            if before and norm(before[-1]) not in NEGOTIABLE:
                row["location"] = before[-1]

    # "Caractéristiques" block (label on one line, value on the next)
    if "caractéristiques" in nrm:
        s = nrm.index("caractéristiques") + 1
        e = next((i for i in range(s, len(after))
                  if nrm[i].startswith("équipements") or nrm[i] == "description"), len(after))
        block = after[s:e]
        i = 0
        while i < len(block):
            key = BAN_LABELS.get(norm(block[i]))
            if key:
                val = ""
                if i + 1 < len(block) and norm(block[i + 1]) not in BAN_LABELS:
                    val = block[i + 1]
                    i += 1
                row.setdefault(key, val)
            i += 1
    return row


# --------------------------------------------------------------------------- #
# NEW-CAR CATALOGUES  (Automobile.tn /fr/neuf  and  Baniola.tn /voitures-neuves)
# --------------------------------------------------------------------------- #
# Structure on both sites: brand page -> model page -> version page. One version page
# is one record. A model page with several versions is only a list; a model page that
# lists no version but carries a technical sheet is itself a record (single version).
SEG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*")
BAD_SEGS = {"devis", "financement", "financement-zitouna", "comparer", "comparateur"}

AUTO_NEW_PREFIX = AUTO_BASE + "/fr/neuf"
AUTO_NEW_RESERVED = {"electrique", "concessionnaires", "comparateur", "recherche"}
AUTO_NEW_LABELS = {            # rows of the "Fiche technique" tables: label | value
    "carrosserie": "body_type", "énergie": "fuel_type", "energie": "fuel_type",
    "puissance fiscale": "fiscal_power", "cylindrée": "engine_capacity",
    "cylindree": "engine_capacity", "boîte": "transmission", "boite": "transmission",
}

BAN_NEW_PREFIX = BAN_BASE + "/voitures-neuves"
BAN_NEW_RESERVED = {"comparer"}
BAN_NEW_SEEDS = [BAN_NEW_PREFIX, BAN_BASE + "/voitures-populaires"]
BAN_NEW_LABELS = {             # "Fiche technique" block: label on one line, value on the next
    "carrosserie": "body_type", "boîte de vitesses": "transmission", "carburant": "fuel_type",
    "puissance fiscale": "fiscal_power", "cylindrée": "engine_capacity",
}


def crawl_new(http, store, source, prefix, reserved, seeds, max_pages, use_sitemap=False):
    """Breadth-first walk of a new-car catalogue. Yields (key, url, html) for every version
    page (html is already fetched; None when the URL only came from a sitemap).
    Key = 'neuf:<brand>/<model>/<version>' (the catalogue path), unique per record."""
    host = urlparse(prefix).netloc
    seed_set = set(seeds)

    def parse_url(href, base_url):
        u = urljoin(base_url, href).split("#")[0].split("?")[0].rstrip("/")
        if urlparse(u).netloc != host or not (u == prefix or u.startswith(prefix + "/")):
            return None
        segs = [s for s in u[len(prefix):].split("/") if s]
        if len(segs) > 3 or not all(SEG_RE.fullmatch(s) for s in segs):
            return None
        if segs and segs[0].lower() in reserved:
            return None
        if any(s.lower() in BAD_SEGS for s in segs[1:]):
            return None
        return u, segs

    def key_of(segs):
        return "neuf:" + "/".join(s.lower() for s in segs)

    if use_sitemap:
        rx = re.compile(r"^" + re.escape(prefix) + r"/[^/?#]+/[^/?#]+/[^/?#]+$")
        for u in sitemap_urls(http, f"{urlparse(prefix).scheme}://{host}", rx):
            p = parse_url(u, u)
            if p:
                yield key_of(p[1]), p[0], None

    visited, queue, pages = set(), deque(seeds), 0
    while queue and pages < max_pages:
        url = queue.popleft()
        if url in visited:
            continue
        visited.add(url)
        if url in seed_set:
            segs, depth = [], 0
        else:
            p = parse_url(url, url)
            if p is None:
                continue
            segs = p[1]
            depth = len(segs)
        parent = prefix + "/" + "/".join(segs[:2]) if depth == 3 else None
        if depth == 3 and store.has(source, COND_NEW, key_of(segs)):
            if parent not in visited:            # resume: no re-download of stored versions
                queue.append(parent)
            continue
        html = http.get(url)
        pages += 1
        if not html:
            continue
        if depth == 3:
            yield key_of(segs), url, html
            if parent not in visited:            # the model page lists the sibling versions
                queue.append(parent)
            continue
        soup = BeautifulSoup(html, "lxml")
        found = {}
        for a in soup.find_all("a", href=True):
            r = parse_url(a["href"], url)
            if r:
                found[r[0]] = r[1]
        if depth <= 1:                           # listing pagination (?page=N), if any
            here = urlparse(url).path.rstrip("/")
            for a in soup.find_all("a", href=True):
                full = urljoin(url, a["href"]).split("#")[0]
                pu = urlparse(full)
                if pu.netloc == host and pu.path.rstrip("/") == here and "page" in parse_qs(pu.query):
                    seed_set.add(full)
                    if full not in visited:
                        queue.append(full)
        low = [s.lower() for s in segs]
        if depth == 0:
            targets = list(found)
        elif depth == 1:
            targets = [u for u, s in found.items() if len(s) >= 2 and s[0].lower() == low[0]]
        else:
            targets = [u for u, s in found.items()
                       if len(s) == 3 and [x.lower() for x in s[:2]] == low]
            if not targets and soup.find(string=re.compile(r"fiche technique", re.I)):
                yield key_of(segs), url, html    # single-version model: the page is the record
        for t in targets:
            if t not in visited:
                queue.append(t)
    log.info("%s new catalogue: %d pages fetched", source, pages)


def first_link_text(soup, base_url, target):
    """Text of the first link pointing exactly to `target` (breadcrumb: brand / model)."""
    for a in soup.find_all("a", href=True):
        u = urljoin(base_url, a["href"]).split("#")[0].split("?")[0].rstrip("/")
        if u.lower() == target.lower():
            t = collapse(a.get_text(" "))
            if t:
                return t
    return ""


def new_brand_model(soup, url, prefix):
    """Brand and model as displayed in the breadcrumb; falls back to the URL slug."""
    url = url.split("?")[0].rstrip("/")
    segs = [s for s in url[len(prefix):].split("/") if s]
    brand = first_link_text(soup, url, f"{prefix}/{segs[0]}") or segs[0]
    model = ""
    if len(segs) > 1:
        model = first_link_text(soup, url, f"{prefix}/{segs[0]}/{segs[1]}") or segs[1]
    return brand, model


def labels_from_strings(block, labels, row):
    """'label' on one text line and its value on the next (first occurrence wins)."""
    i = 0
    while i < len(block):
        key = labels.get(norm(block[i]))
        if key:
            val = ""
            if i + 1 < len(block) and norm(block[i + 1]) not in labels:
                val = block[i + 1]
                i += 1
            row.setdefault(key, val)
        i += 1


def price_after_partir(soup):
    """Automobile.tn catalogue price: 'A partir de 63 900 DT TTC' -> '63 900 DT'."""
    for s in soup.find_all(string=re.compile(r"partir\s+de", re.I)):
        node = s.parent
        for _ in range(4):
            if node is None:
                break
            txt = collapse(node.get_text(" "))
            m = re.search(r"partir\s+de\s*(" + MONEY.pattern + ")", txt, re.I)
            if m and len(txt) <= 120:
                return m.group(1).strip()
            node = node.parent
    return None


def parse_automobile_new(html, url):
    soup = clean_soup(html)
    row = {}
    row["brand"], row["model"] = new_brand_model(soup, url, AUTO_NEW_PREFIX)
    price = price_after_partir(soup)
    if price is None and soup.title:             # last resort: amount shown in the tab title
        m = MONEY.search(collapse(soup.title.get_text(" ")))
        price = m.group(0).strip() if m else None
    if price:
        row["price"] = price
    else:
        log.warning("Automobile.tn new: no price found on %s", url)
    for tr in soup.find_all("tr"):               # "Fiche technique": label | value
        cells = tr.find_all(["th", "td"])
        if len(cells) >= 2:
            key = AUTO_NEW_LABELS.get(norm(collapse(cells[0].get_text(" "))))
            if key and key not in row:
                row[key] = collapse(cells[1].get_text(" "))
    if not any(k in row for k in ("fuel_type", "transmission", "fiscal_power",
                                  "engine_capacity", "body_type")):
        node = soup.find(string=re.compile(r"fiche technique", re.I))   # layout fallback
        if node is not None:
            labels_from_strings(strings_after(node.parent)[:400], AUTO_NEW_LABELS, row)
    return row


def parse_baniola_new(html, url):
    soup = clean_soup(html)
    h1 = soup.find("h1")
    row = {}
    if h1 is None:
        return row
    row["brand"], row["model"] = new_brand_model(soup, url, BAN_NEW_PREFIX)
    fp = find_price(h1, {"ajouter au comparateur"}, max_tags=60)
    if fp:
        row["price"] = fp[0]
    else:
        log.warning("Baniola.tn new: no price found on %s", url)
    after = strings_after(h1)
    nrm = [norm(s) for s in after]
    if "fiche technique" in nrm:
        s = nrm.index("fiche technique") + 1
        e = next((i for i in range(s, len(after))
                  if nrm[i].startswith("équipements de série") or nrm[i] == "présentation"),
                 len(after))
        labels_from_strings(after[s:e], BAN_NEW_LABELS, row)
    return row


def automobile_new_entries(http, store, args):
    return crawl_new(http, store, SRC_AUTO, AUTO_NEW_PREFIX, AUTO_NEW_RESERVED,
                     [AUTO_NEW_PREFIX], args.max_new_pages, args.use_sitemap)


def baniola_new_entries(http, store, args):
    return crawl_new(http, store, SRC_BAN, BAN_NEW_PREFIX, BAN_NEW_RESERVED,
                     BAN_NEW_SEEDS, args.max_new_pages, args.use_sitemap)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def collect(source, condition, urls, http, parse, store, cap, target, save_html=0):
    """Collect until `cap` rows exist for (source, condition) or the global target is reached.
    `urls` yields (id, url) or (id, url, html_already_fetched)."""
    bad, saved = 0, 0
    label = f"{source}/{condition}"
    try:
        for item in urls:
            ad_id, url = item[0], item[1]
            html = item[2] if len(item) > 2 else None
            if store.n(source, condition) >= cap or store.total() >= target:
                return
            if store.has(source, condition, ad_id):
                continue
            if html is None:
                html = http.get(url)
            if html is None:
                continue
            if saved < save_html:
                os.makedirs("data/debug_html", exist_ok=True)
                fname = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{label}_{ad_id}")
                with open(f"data/debug_html/{fname}.html", "w", encoding="utf-8") as fh:
                    fh.write(html)
                saved += 1
            row = parse(html, url)
            store.add(source, condition, ad_id, row)      # always stored, even if incomplete
            n = store.n(source, condition)
            if n % 25 == 0:
                log.info("%s: %d rows saved (total %d/%d)", label, n, store.total(), target)
            # safety stop ONLY (record above is kept): selectors likely do not match the site
            if sum(bool(row.get(c)) for c in DATA_FIELDS) < 3:
                bad += 1
                if bad >= 10:
                    log.error("%s: 10 consecutive pages with <3 fields parsed -> selectors probably "
                              "wrong for this section. Stopping it.", label)
                    return
            else:
                bad = 0
    except BlockedError as e:
        log.error("%s: %s", label, e)


def report(store, target):
    with open(store.path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    total = len(rows)
    print("\n" + "=" * 60)
    print(f"ACTUAL NUMBER OF UNIQUE RECORDS COLLECTED: {total}   (target: {target})")
    if total < target:
        print(f"TARGET NOT REACHED: {target - total} short. No record was duplicated or generated.")
    for cond in (COND_NEW, COND_USED):
        print(f"   {cond:9s}: {sum(r['vehicle_condition'] == cond for r in rows)}")
    for src in (SRC_AUTO, SRC_BAN):
        for cond in (COND_NEW, COND_USED):
            sub = [r for r in rows if r["source"] == src and r["vehicle_condition"] == cond]
            print(f"\n[{src} / {cond}] rows = {len(sub)}")
            if not sub:
                continue
            print("   non-empty count per column (report only, nothing imputed):")
            for c in DATA_FIELDS:
                n = sum(bool(r[c]) for r in sub)
                print(f"   {c:16s} {n:5d}/{len(sub)}  ({100 * n / len(sub):5.1f}%)")
    print("\nNote: for 'Neuf' (catalogue pages) year, mileage_km and location are not displayed "
          "by the sites, so they are empty by design.")
    print(f"File: {store.path}")


def main():
    ap = argparse.ArgumentParser(
        description="Raw car scraper (Automobile.tn + Baniola.tn), new and used")
    ap.add_argument("--output", default="data/raw_cars.csv")
    ap.add_argument("--target", type=int, default=5000, help="total unique records wanted")
    ap.add_argument("--max-automobile-used", "--max-automobile", dest="max_auto_used",
                    type=int, default=1800,
                    help="Automobile.tn used ads collected in the first pass (site shows ~1,800)")
    ap.add_argument("--max-new-per-source", type=int, default=0, metavar="N",
                    help="optional cap on new-car records per site (0 = whole catalogue)")
    ap.add_argument("--max-new-pages", type=int, default=4000,
                    help="safety limit on catalogue pages fetched per site")
    ap.add_argument("--sources", nargs="+", default=["automobile", "baniola"],
                    choices=["automobile", "baniola"])
    ap.add_argument("--conditions", nargs="+", default=["neuf", "occasion"],
                    choices=["neuf", "occasion"],
                    help="which sections to collect (default: both)")
    ap.add_argument("--test-per-source", type=int, default=0, metavar="N",
                    help="smoke test: collect exactly N records from EACH site AND each condition, "
                         "write to data/test_sample.csv (unless --output is given), print the rows")
    ap.add_argument("--save-html", type=int, default=0, metavar="N",
                    help="debug: save the raw HTML of the first N pages per site and condition "
                         "in data/debug_html/")
    ap.add_argument("--min-delay", type=float, default=1.5)
    ap.add_argument("--max-delay", type=float, default=3.0)
    ap.add_argument("--max-list-pages", type=int, default=250)
    ap.add_argument("--use-sitemap", action="store_true",
                    help="also discover URLs from sitemaps listed in robots.txt")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    if "CHANGE_ME" in CONTACT:
        log.warning("Set CONTACT at the top of the script to a real address (identifies you to site admins).")

    test_n = args.test_per_source
    if test_n:
        args.target = test_n * len(args.sources) * len(args.conditions)
        if args.output == "data/raw_cars.csv":
            args.output = "data/test_sample.csv"
        log.info("TEST MODE: %d records per site and condition -> %s", test_n, args.output)

    http = Http(args.min_delay, args.max_delay)
    store = Store(args.output)
    try:
        if "neuf" in args.conditions:
            new_cap = test_n or args.max_new_per_source or args.target
            if "automobile" in args.sources:
                collect(SRC_AUTO, COND_NEW, automobile_new_entries(http, store, args), http,
                        parse_automobile_new, store, new_cap, args.target, args.save_html)
            if "baniola" in args.sources:
                collect(SRC_BAN, COND_NEW, baniola_new_entries(http, store, args), http,
                        parse_baniola_new, store, new_cap, args.target, args.save_html)
        if "occasion" in args.conditions:
            if "automobile" in args.sources:
                collect(SRC_AUTO, COND_USED, automobile_urls(http, args), http, parse_automobile,
                        store, test_n or args.max_auto_used, args.target, args.save_html)
            if "baniola" in args.sources:
                collect(SRC_BAN, COND_USED, baniola_urls(http, args), http, parse_baniola,
                        store, test_n or args.target, args.target, args.save_html)
            if not test_n and store.total() < args.target and "automobile" in args.sources:
                log.info("Target not reached (%d/%d): second Automobile.tn used pass without cap",
                         store.total(), args.target)
                collect(SRC_AUTO, COND_USED, automobile_urls(http, args), http, parse_automobile,
                        store, args.target, args.target, args.save_html)
    except KeyboardInterrupt:
        log.warning("Interrupted. Re-run the same command to resume.")
    finally:
        store.close()
    report(store, args.target)
    if test_n:
        print("\nRAW ROWS COLLECTED (test mode):")
        with open(store.path, encoding="utf-8-sig") as f:
            print(f.read())


if __name__ == "__main__":
    sys.exit(main())