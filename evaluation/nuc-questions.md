# Intel NUC 11 Performance Development Questions

Status: drafted by Claude Code; the author verified all eight questions, expected answers and PDF
page references on 2026-10-06, including the unanswerable case N08. These are development
cases, not held-out evaluation questions. The baselines are recorded in `README.md`
(Baseline, Historical Baseline). The
specification exists in English only, so there are no German counterparts.

Source: `NUC11PA_TechProdSpec.pdf` (Intel NUC Products NUC11PA[x]i3/i5/i7 Technical Product
Specification, Revision 7.0, August 2023). SHA-256:
`95e02bac15d686837cbc12c2df89ab37da3a8c7aed01aaca02f43c5d6102f5d0`.
Page numbers below are one-based PDF page positions. The front matter is numbered in roman
numerals (PDF p. 2 prints "ii"); from PDF p. 11 on, printed numbers equal PDF positions.
Reference locators identify the supporting passage or table cells independently of future
chunk IDs; answers are paraphrases.

| ID | Question | Expected answer | Reference locator |
| --- | --- | --- | --- |
| N01 | What processor does the NUC11PA i7 version use, and what are its base and turbo frequencies? | Intel Core i7-1165G7 (quad-core, 8 threads, 12 MB cache): 2.80 GHz base, 4.70 GHz turbo, up to 28 W TDP. | PDF p. 15, Table 1 Feature Summary, Processor row, third (i7) entry. |
| N02 | How much memory does the NUC11PA support, and which type? | Up to 64 GB in two 260-pin DDR4 SO-DIMM sockets (1.2 V, DDR4-3200, non-ECC; 64 GB with 16 Gb memory technology). | PDF p. 15, Table 1 Feature Summary, Memory row. |
| N03 | How do I open the Power Button Menu of the NUC? | With the system in S4/S5 (not G3), press and hold the power button for 3 seconds; when the power button LED starts blinking, release it before the 4-second shutdown override. The menu then offers hotkeys such as F2 (BIOS Setup), F4 (BIOS Recovery), F7 (Update BIOS) and F10 (Boot Menu). | PDF p. 42, Section 6.3.2 Power Button Menu, steps 1–4, and Table 21 Power Button Menu Options (continues on PDF p. 43). |
| N04 | How can I recover the NUC's BIOS from a USB flash drive? | A USB flash drive can be used (it does not need to be bootable) with an NTFS (not sparse, compressed or encrypted), FAT32 or EXT file system. Put the matching .CAP recovery file in the \EFI\Intel folder and choose F4 BIOS Recovery in the Power Button Menu; recovery starts after 20 seconds unless cancelled with Esc. | PDF p. 41, Section 6.2.1 BIOS Recovery and Table 20 with its note on file systems. PDF pp. 42–43, Table 21, [F4] BIOS Recovery row. |
| N05 | Up to which ambient temperature may the NUC kit be operated? | 0 °C to +35 °C. Processor performance may drop in the top 5 °C of that range, and above 35 °C further thermal testing is required. | PDF p. 39, Section 5.4 Environmental, caution and Table 19 (Ambient Operating – NUC Kit, footnote). |
| N06 | How long can a BIOS Supervisor password be, and which characters are allowed? | Up to 20 characters: A–Z, a–z, 0–9 and special characters. | PDF p. 44, Section 6.5 BIOS Security Features, bullet on valid password characters. Distractor: PDF p. 43, Section 6.4, hard disk drive passwords (up to 32 characters, letters and digits only). |
| N07 | Does the NUC11PAHi7 have a wireless charging lid? | No. The Wireless Charging lid ships only with the NUC11PAQ models; the NUC11PAH kits are HDD-capable kits without it. | PDF p. 7, product identification table (RNUC11PAHi7000 vs. RNUC11PAQi7000). PDF p. 16, Table 2, Wireless Charging Lid row ("NUC11PAQx"). PDF p. 23, Section 4.2. |
| N08 | How loud is the NUC's fan under full load (in dB)? | Report insufficient evidence: the specification gives no noise or acoustic values. | No supporting passage. Expected distractors: PDF p. 16 (fan speed control), PDF p. 36 (Table 18, fan header current 1 A). |

Design notes:

- N01 and N07 are model-specific in a document that covers several models, like Q02 and Q08
  for the Samsung manual. N07 needs an inference from two passages ("only NUC11PAQ"), which the
  Samsung case Q02 showed to be hard.
- N05 asks for a value that the Dell guide also specifies (Dell: 0 °C to 40 °C); with several
  documents selected it tests that the answer comes from the right one.
- N04 combines two sections; N03 and N04 continue across a page break (Table 21).
- N06 has a close distractor with a different limit (hard disk drive password, 32 characters).
