"""Fetch title/authors/journal_ref/DOI for cited arXiv IDs from the arXiv API (for checking references.bib)."""
import requests, xml.etree.ElementTree as ET, json, time
import re
IDS = re.findall(r'eprint = \{([^}]+)\}', open('paper/references.bib').read())
ns = {'a': 'http://www.w3.org/2005/Atom', 'x': 'http://arxiv.org/schemas/atom'}
out = {}
for i in range(0, len(IDS), 20):
    r = requests.get('http://export.arxiv.org/api/query', params={'id_list': ','.join(IDS[i:i+20]), 'max_results': 20}, timeout=120)
    root = ET.fromstring(r.text)
    for e in root.findall('a:entry', ns):
        aid = e.find('a:id', ns).text.split('/abs/')[-1].rsplit('v', 1)[0]
        jr = e.find('x:journal_ref', ns); doi = e.find('x:doi', ns)
        out[aid] = dict(title=' '.join(e.find('a:title', ns).text.split()),
                        authors=[a.find('a:name', ns).text for a in e.findall('a:author', ns)][:4],
                        n_authors=len(e.findall('a:author', ns)),
                        year=e.find('a:published', ns).text[:4],
                        journal_ref=jr.text if jr is not None else None, doi=doi.text if doi is not None else None)
    time.sleep(3)
json.dump(out, open('paper/arxiv_meta.json', 'w'), indent=1)
missing = sorted(set(IDS) - set(out)); assert not missing, missing
for k, v in out.items(): print(k, '|', v['authors'][0], v['year'], '|', v['title'][:70], '|', v['journal_ref'], '|', v['doi'])
