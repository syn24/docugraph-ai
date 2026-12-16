# Bosch KGN.. Held-Out Questions

Status: drafted by Claude Code; the author verified all ten questions, expected answers and PDF
page references on 2026-10-06, including the unanswerable case B10.

**Held-out set.** These questions are reserved for the final evaluation in Step 12. Do not run
them, import the Bosch manual, or use them to choose prompts, models or parameters before then
(see "Held-out Set" in `evaluation/README.md`).

Source: `held-out/9002003846_B.pdf` (Bosch fridge-freezer combination `KGN..`, Information for
Use, English UK edition, document 9002003846 revision B). SHA-256:
`dd84b70fcb3a3474c3bfb3c511d18fb2c59a2913f6725df43e67444bf655603f`.
Page numbers below are one-based PDF page positions; in this manual they equal the printed page
numbers. The manual covers the whole `KGN..` series, which includes KGN39OCAF. Reference
locators identify the supporting passage or table cells independently of future chunk IDs;
answers are paraphrases.

| ID | Question | Expected answer | Reference locator |
| --- | --- | --- | --- |
| B01 | Which temperatures can I set for the refrigerator compartment, and what is recommended? | 2 °C to 8 °C; 4 °C is recommended. | PDF p. 16, Section 10 Refrigerator compartment. PDF p. 14, Section 7.4 Setting the temperature. |
| B02 | How do I switch on rest mode, and when does the appliance return to normal mode? | Press and hold "super freeze" for 15 seconds until an audible signal sounds; after about 80 hours the appliance switches back to normal mode. | PDF p. 15, Section 8.4 Rest mode, "Switching on rest mode" and its note. |
| B03 | How long can fresh fish be kept in the cold storage compartment? | Up to 3 days (at 0 °C). | PDF p. 17, Section 11.1, storage time table, "Fresh fish, seafood". Distractor: PDF p. 18, Section 12.5, frozen fish up to 6 months at −18 °C. |
| B04 | The fridge is not cooling, although the displays and the light are on. What can I do? | Showroom mode is switched on: switch the appliance off, wait 2 minutes, switch it back on, wait 1 minute, then press and hold "super cool" until 4 audible signals have sounded; check after a short time whether it cools. | PDF p. 21, Section 15 Troubleshooting, first fault in the table. |
| B05 | At which room temperatures may the appliance be operated? | It is intended for ambient temperatures of 10 °C to 43 °C; at colder room temperatures it is not damaged down to 5 °C. | PDF p. 10, Section 4.2 Criteria for the installation location. |
| B06 | The appliance was transported lying down. How long should I wait before plugging it in? | At least one hour after transport and installation. | PDF p. 10, Section 4.5 Connecting the appliance to the electricity supply, requirement. |
| B07 | Do I need to defrost the freezer compartment regularly? | No. The fully automatic NoFrost system keeps the freezer compartment frost-free; defrosting is not required. | PDF p. 19, Section 13.1 Defrosting in the freezer compartment. Distractor: PDF p. 22, troubleshooting, frost on the back wall of the refrigerator compartment. |
| B08 | For how long are spare parts available? | Function-relevant genuine spare parts for at least 10 years, and other function-relevant, storable genuine spare parts for up to 15 years, from when the appliance was placed on the market in the European Economic Area. | PDF p. 26, Section 17 Customer Service, first two paragraphs. |
| B09 | How long is the manufacturer's warranty? | At least 2 years for private consumers in the European Economic Area; details depend on the country (QR code on the enclosed document, customer service or website). | PDF p. 26, Section 17 Customer Service, note on the warranty. |
| B10 | What is the appliance's annual energy consumption in kWh? | Report insufficient evidence: the manual gives no consumption value; it refers to the rating plate, the energy label and the EPREL database. | No supporting passage. Expected distractors: PDF p. 27, Section 18 Technical data (EPREL); PDF p. 9, scope of delivery (energy label). |

Design notes:

- Only answers stated in the manual count. The local Bosch data sheets (not part of the corpus)
  list a consumption of 112 kWh/annum; B10 must still be answered as a knowledge gap.
- B09 contrasts with the Dell case D08: the Dell guide states no warranty period, this manual
  does.
- B03 and B07 have close distractors in neighbouring sections.
- B01 and B05 ask for temperatures that the development documents also specify (Dell, NUC).
- German counterparts are in `bosch-questions-de.md`; both editions have the same content on the
  same PDF pages. These are paired cases, not independent examples.
