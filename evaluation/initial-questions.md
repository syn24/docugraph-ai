# Initial Development Questions

The author manually verified all ten questions, expected answers and PDF page references on
2026-10-02, including the two unanswerable cases. These are development cases, not held-out
evaluation questions. The baselines are recorded in `README.md` (Baseline, Historical Baseline).
On 2026-10-08, Codex clarified Q01, Q03, Q04, Q05, Q07 and Q09 to name Samsung explicitly
when multiple manuals are searched; the author verified the revised wording on 2026-10-08. The
expected answers and references are unchanged.

Source: `BN81-22481A-01_WEB_G55T_EU_ENG_221130.0.pdf` (English Samsung Odyssey G5 manual).
SHA-256: `086bca82d9d2b3927ae9ddcd533761ebb977e082f5d4e9e054efe35aeb173505`.
Page numbers below are one-based PDF page positions. Reference locators identify the
supporting passage or table cells independently of future chunk IDs; answers are paraphrases.

| ID | Question | Expected answer | Reference locator |
| --- | --- | --- | --- |
| Q01 | How do I connect the Samsung Odyssey G5 monitor to power and turn it on? | Connect the power cable to the adapter, connect the adapter to the DC 19V port, plug into the outlet, then press the JOG button. | PDF p. 16, Connecting the Power, steps 1–3. |
| Q02 | Does C27G5*T* support PBP? | The manual lists PBP support only for C34G5*T*. | PDF p. 25, PBP section heading and its supported-model restriction; or PDF p. 13, PBP row of the Function Key Guide ("C34G5*T* model only"). |
| Q03 | What should I do if text becomes blurry when using PBP on the Samsung Odyssey G5? | Set the PC screen to the recommended resolution. | PDF p. 25, note below the PBP heading about blurry or corrupted PC text. |
| Q04 | Why is the Samsung Odyssey G5 screen blank while the power LED blinks every 0.5–1 second? | The monitor is in power-saving mode; press a keyboard key or move the mouse to restore the display. | PDF p. 32, Screen issue, blank-screen/blinking-LED symptom and the following two solution passages. |
| Q05 | Why does an HDMI-DVI connection to the Samsung Odyssey G5 provide video but no sound? | That connection does not provide sound; use HDMI or DisplayPort. | PDF p. 32, Sound issue, video-without-sound symptom and the following cable advice. |
| Q06 | What is the display area of C32G5*T*? | 697.3 mm horizontally × 392.2 mm vertically. | PDF p. 34, General table, Display area row, C32G5*T* column. |
| Q07 | What storage temperature range is specified for the Samsung Odyssey G5 in Fahrenheit? | −4 °F to 113 °F. | PDF p. 34, General table, Environmental conditions row, Storage temperature. |
| Q08 | What maximum resolution and refresh rate are specified for C27G5*T* / C32G5*T*? | 2560 × 1440 at 144 Hz. | PDF p. 36, resolution summary table, C27G5*T* / C32G5*T* column, merged optimum/maximum resolution cell. |
| Q09 | What is the Samsung Odyssey G5 monitor's administrator Wi-Fi password? | Report insufficient evidence: the manual provides no such information. | No supporting passage in the manual; manually verified as unanswerable. |
| Q10 | What is the exact input lag of C34G5*T* at 165 Hz? | Report insufficient evidence: the manual does not provide that measurement. | No supporting passage in the manual; manually verified as unanswerable. Expected distractor: PDF p. 19, Game menu, "Low Input Lag" setting (no measured value). |

Q07 and Q08 are answerable from the original PDF but target known Docling extraction
failures: the Fahrenheit storage range is truncated, and the merged maximum-resolution
value is absent from its extracted row. Keep these separate from Q09 and Q10 when
evaluating missing evidence. Expected answers must not be changed to match extraction loss.

The original English cases were manually verified; the six wording revisions above are pending.
Ten paired German cases are stored in
`initial-questions-de.md`; the author verified them against the German PDF on 2026-10-02. These are ten
bilingual case pairs, not twenty independent examples. Additional cases, scoring rules and the
held-out set are documented in `README.md`.
