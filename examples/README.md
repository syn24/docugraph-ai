# Demo Document

`ap-20-air-purifier-manual.pdf` is a short user manual for a fictional product, the AP-20 air
purifier (models AP-20 and AP-20 Plus). It was written for this project, so unlike the
[test manuals](../docs/test-documents.md) it may be redistributed: it is dedicated to the public domain under
[CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/). Any resemblance to real
products is coincidental.

It has five digitally generated pages with headings, running text, numbered steps and tables,
including a specification table that compares the two models. Import it in the UI to try the
application without downloading anything.

Questions to try:

| Question | Expected answer | PDF page |
| --- | --- | --- |
| How do I replace the filter? | Switch off and unplug, open the rear cover, pull out the old filter, insert a new F-20 filter with the tab outwards, close the cover, plug in, switch on and hold Timer for 3 seconds | 4 |
| What is the noise level of the AP-20 Plus at speed 3? | 50 dB(A) | 5 |
| Wie schwer ist der AP-20 Plus? | 4.6 kg | 5 |
| How much does the AP-20 Plus cost? | Knowledge gap: the manual does not state a price | – |

These are demo questions, not part of the evaluation sets in `evaluation/`. [`demo.py`](demo.py)
asks them in the running application and checks the answers (see [docs/demo.md](../docs/demo.md)).

## Regenerating the PDF

The PDF is rendered from `ap-20-air-purifier-manual.html` with Playwright and an installed
Chrome (run from the project folder; the URL must be the absolute `file:///` path of the HTML
file on your machine):

```powershell
uv run playwright pdf --channel chrome --paper-format A4 "file:///<project folder>/examples/ap-20-air-purifier-manual.html" examples/ap-20-air-purifier-manual.pdf
```

Without `--channel chrome`, Playwright needs its own browser: `uv run playwright install chromium`.
A regenerated PDF has different bytes (creation date), so imports treat it as a new document.
