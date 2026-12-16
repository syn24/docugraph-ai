# Test Documents

The evaluation uses manufacturer manuals. None of them may be redistributed, so none of them is
part of this repository. Download them yourself from the manufacturers and check the SHA-256
hashes below: the test questions refer to exactly these versions.

To try the application without downloading anything, use the self-written demo manual in
[`examples/`](../examples/README.md) instead; it is not part of the evaluation.

## Samsung Odyssey G5 (development)

The first test corpus is the Samsung Odyssey G5 user manual (models C27G5\*T\*, C32G5\*T\*,
C34G5\*T\*), in English and German. Samsung owns the copyright and prohibits reproduction
without its authorization, so the PDFs are **not** part of this repository. Download them
yourself:

1. Download the EU manual package (version 2211300, 39.35 MB) from the
   [Samsung support page for C27G55TQWR](https://www.samsung.com/de/support/model/LC27G55TQWRXEN/)
   under "Manuals & Downloads": `BN81-22481A-01_WEB_G55T_EU_L25_221130.0.zip`.
2. Extract `BN81-22481A-01_WEB_G55T_EU_ENG_221130.0.pdf` and
   `BN81-22481A-01_WEB_G55T_EU_DEU_221130.0.pdf` into `data/manuals/`.
3. Check that you have the same version the test questions refer to:

   ```bash
   sha256sum data/manuals/*.pdf
   ```

| File | Pages | SHA-256 |
| --- | --- | --- |
| `BN81-22481A-01_WEB_G55T_EU_ENG_221130.0.pdf` | 41 | `086bca82d9d2b3927ae9ddcd533761ebb977e082f5d4e9e054efe35aeb173505` |
| `BN81-22481A-01_WEB_G55T_EU_DEU_221130.0.pdf` | 41 | `c753be0d9bbed8166e01dc8101b25e1025c9333c3e9cd9a2f0c2647f54036737` |
| `BN81-22481A-01_WEB_G55T_EU_L25_221130.0.zip` (package) | – | `8bf381806650fc88072d0ced34377f0db5ed6a2c933b15a697a03212b05923fb` |

Test questions and answers in this repository are written independently; reference passages
are stored as PDF page, section and a short quote only.

Known extraction limitation: Docling's table model drops four text cells of the specification
table on PDF page 34 in both editions, so the storage temperature reads "-20 °C – 45 °C (-4"
without "113 °F)". The import log shows this as `MatchingPostProcessor WARNING 4 of 150 pdf
cells … were dropped from the table` (134 cells in the German edition). Test question Q07 asks
for exactly this value.

## Further Documents for the Evaluation

Added for Step 8 so that the evaluation does not depend on a single manual. Each one is marked
"All rights reserved" (Dell, Intel) or is a manufacturer manual without a redistribution
license (Bosch). Save them under the file names shown:

| Role | Document | File (download link) | Pages | SHA-256 |
| --- | --- | --- | --- | --- |
| Development | Dell P3421W User's Guide, English (Rev. A00, 2020-10) | [`data/manuals/dell-p3421w-monitor_User's-Guide_en-us.pdf`](https://dl.dell.com/manuals/all-products/esuprt_electronics_accessories/esuprt_electronics_accessories_monitors/dell-p3421w-monitor_User's-Guide_en-us.pdf) | 75 | `dfe5a09d43d706f10e5be5627ae742520aa841b4f8828cfa9e5297aaf0f099c7` |
| Development | Dell P3421W Benutzerhandbuch, German | [`data/manuals/dell-p3421w-monitor_User's-Guide_de-de.pdf`](https://dl.dell.com/manuals/all-products/esuprt_electronics_accessories/esuprt_electronics_accessories_monitors/dell-p3421w-monitor_User's-Guide_de-de.pdf) | 77 | `a099a0f9f416cf94dda2ee58b7fc74692b7f69205a4392de9ee9c56df1ccb859` |
| Development | Intel NUC 11 Performance (NUC11PA) Technical Product Specification, English | [`data/manuals/NUC11PA_TechProdSpec.pdf`](https://kmpic.asus.com/images/nuc/NUC11PA_TechProdSpec.pdf) | 45 | `95e02bac15d686837cbc12c2df89ab37da3a8c7aed01aaca02f43c5d6102f5d0` |
| Held-out | Bosch fridge-freezer `KGN..` Gebrauchsanleitung (covers KGN39OCAF), German, document 9002003608, revision B | [`data/manuals/held-out/9002003608_B.pdf`](https://media3.bsh-group.com/Documents/9002003608_B.pdf) | 28 | `411e0fdabe65ebcaa70b49bccabf4e7bc3e10ec1ddfd035aa6f4f68e75a632cb` |
| Held-out | Bosch fridge-freezer `KGN..` Information for Use, English (UK edition), document 9002003846, revision B | [`data/manuals/held-out/9002003846_B.pdf`](https://media3.bsh-group.com/Documents/9002003846_B.pdf) | 28 | `dd84b70fcb3a3474c3bfb3c511d18fb2c59a2913f6725df43e67444bf655603f` |

The Intel NUC product line moved to ASUS, which now hosts the specification. The German Bosch
link is the "Gebrauchsanleitung" on the Bosch product page for KGN39OCAF; the English edition
covers the same `KGN..` series with the same edition code. Manufacturers replace manuals
with new revisions; if a hash differs, the questions may no longer match.

The held-out document is reserved for the final evaluation: do not import it or tune anything
on it during development (see [evaluation/README.md](../evaluation/README.md#held-out-set)).
