# Dell P3421W Development Questions

Status: drafted by Claude Code; the author verified all eight questions, expected answers and PDF
page references against the PDF on 2026-10-06, including the unanswerable case D08. These are
development cases, not held-out evaluation questions. The historical baseline is recorded in
`README.md` (Baseline, Historical Baseline). On 2026-10-08, D04 (and D04-DE) was reworded to ask how to change the
setting, matching its expected answer, and the DisplayPort procedure on the same page became a
second evidence group; the author verified the new wording the same day.

Source: `dell-p3421w-monitor_User's-Guide_en-us.pdf` (English Dell P3421W User's Guide,
Rev. A00, 2020-10). SHA-256: `dfe5a09d43d706f10e5be5627ae742520aa841b4f8828cfa9e5297aaf0f099c7`.
Page numbers below are one-based PDF page positions; in this guide they equal the printed page
numbers. Reference locators identify the supporting passage or table cells independently of
future chunk IDs; answers are paraphrases.

| ID | Question | Expected answer | Reference locator |
| --- | --- | --- | --- |
| D01 | How much power can the Dell P3421W deliver to a notebook over USB-C, and what happens if the notebook needs more? | Up to 65 W (USB Power Delivery). A notebook that needs more than 65 W and has a drained battery may not power up or charge from the monitor. | PDF p. 31, Connecting the USB Type-C cable, second and third bullet. Supporting: PDF p. 13, Connectivity row ("Power Delivery PD up to 65 W"). |
| D02 | What ambient temperature is the Dell P3421W specified for during operation? | 0 °C to 40 °C (32 °F to 104 °F). | PDF p. 18, Environmental characteristics table, Temperature, Operating row. |
| D03 | How do I run the built-in diagnostics of the Dell P3421W? | Make sure the screen is clean; move and hold the joystick up/down/left/right for about 4 seconds until a pop-up menu appears; select the Diagnostic icon and press the joystick (a gray test pattern appears); inspect the screen, pressing the joystick to step through the red, green, blue, black, white and text patterns; press the joystick to end the program. | PDF pp. 67–68, Built-in diagnostics, steps 1–7 (the steps continue across the page break). |
| D04 | The Dell P3421W shows nothing after I connect it with a DisplayPort cable. Which setting can I change, and how? | Switch the DisplayPort setting from the factory default DP1.2 to DP1.1: open the Menu Launcher and the OSD main menu, go to Input Source, highlight DP, press and hold the joystick for about 10 seconds until the DisplayPort configuration message appears, then select Yes. | PDF p. 29, Connecting the DisplayPort (DisplayPort to DisplayPort) cable, note and bullet steps. |
| D05 | The joystick of my Dell P3421W no longer opens the menu. How do I unlock it? | The controls may be locked: move and hold the joystick up/down/left/right for 4 seconds, then press the joystick to confirm and close the pop-up menu. | PDF p. 50, Menu, Lock, note on unlocking. Supporting: PDF p. 72, Product specific problems, "Cannot adjust the monitor with the joystick". |
| D06 | Which video inputs does the Dell P3421W have? | One DisplayPort 1.2 and one HDMI 2.0 port (both HDCP 2.3), and one USB Type-C upstream port with DisplayPort 1.2 Alternate Mode. | PDF p. 13, Monitor specifications table, Connectivity row. |
| D07 | I want to mount the Dell P3421W on a wall. Which screws does the VESA mount use, and how heavy is the monitor without the stand? | M4 × 10 mm screws; 6.7 kg (14.85 lb) without stand assembly and cables. | PDF p. 34, VESA wall mounting (optional), screw dimension. PDF p. 17, Weight table, "Weight without stand assembly". |
| D08 | How long is the warranty period of the Dell P3421W? | Report insufficient evidence: the guide does not state a warranty period. | No supporting passage in the guide. Expected distractor: PDF p. 54, Others menu, Service Tag ("check your warranty status"). |

Design notes:

- D02, D06 and D07 ask for values that the Samsung manual also specifies for its own monitors
  (temperatures, inputs, weight). With both manuals selected they test that the answer comes
  from the Dell guide; the question names the model for that reason.
- D03 and D07 need passages from two different places (a page break; two sections).
- D05 combines a menu description with a troubleshooting entry; either passage alone answers it.
- German counterparts are in `dell-questions-de.md`. The German edition has 77 pages instead of
  75, so the same passage sits on a different PDF page; these are paired cases, not
  independent examples.
