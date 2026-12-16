# German Development Questions

These ten German data cases correspond to Q01–Q10 in `initial-questions.md`.
The author manually verified all ten German questions, expected answers and PDF page references
against the original German PDF on 2026-10-02, including the two unanswerable cases.
The baselines are recorded in `README.md` (Baseline, Historical Baseline). On 2026-10-08, Codex clarified
Q01-DE, Q03-DE, Q04-DE, Q05-DE, Q07-DE and Q09-DE to name Samsung explicitly; the author verified
the revised wording on 2026-10-08. The expected answers and references are unchanged.

Source: `BN81-22481A-01_WEB_G55T_EU_DEU_221130.0.pdf`.
SHA-256: `c753be0d9bbed8166e01dc8101b25e1025c9333c3e9cd9a2f0c2647f54036737`.
References below use one-based PDF page positions and passage/table-cell locators,
independent of future chunk IDs. German content is evaluation data; instructions remain English.

| ID | Question | Expected answer | Reference locator |
| --- | --- | --- | --- |
| Q01-DE | Wie schließe ich den Samsung Odyssey G5 an die Stromversorgung an und schalte ihn ein? | Netzkabel mit dem Netzteil verbinden, Netzteil an den Anschluss DC 19V anschließen, Netzkabel in die Steckdose stecken und die JOG-Taste drücken. | PDF p. 16, power connection section, steps 1–3. |
| Q02-DE | Unterstützt das Modell C27G5*T* PBP? | Laut Handbuch wird PBP nur vom Modell C34G5*T* unterstützt. | PDF p. 25, PBP heading and supported-model restriction; or PDF p. 13, PBP row of the Function Key Guide ("Nur Modell C34G5*T*"). |
| Q03-DE | Was soll ich tun, wenn Text bei Verwendung von PBP auf dem Samsung Odyssey G5 unscharf dargestellt wird? | Die Bildschirmauflösung des PCs auf die empfohlene Auflösung einstellen. | PDF p. 25, note below the PBP heading about blurry or corrupted PC text. |
| Q04-DE | Warum bleibt der Bildschirm des Samsung Odyssey G5 schwarz, während die Betriebs-LED alle 0,5 bis 1 Sekunde blinkt? | Der Monitor befindet sich im Energiesparmodus. Eine Taste auf der Tastatur drücken oder die Maus bewegen. | PDF p. 32, blank-screen/blinking-LED symptom and following solution passages. |
| Q05-DE | Warum liefert eine HDMI-DVI-Verbindung zum Samsung Odyssey G5 ein Bild, aber keinen Ton? | Diese Verbindung überträgt keinen Ton an den Monitor. Ein HDMI- oder DisplayPort-Kabel verwenden. | PDF p. 32, video-without-sound symptom and following cable advice. |
| Q06-DE | Wie groß ist der Anzeigebereich des Modells C32G5*T*? | 697,3 mm horizontal × 392,2 mm vertikal. | PDF p. 34, general specifications table, display area row, C32G5*T* column. |
| Q07-DE | Welchen Temperaturbereich nennt das Handbuch des Samsung Odyssey G5 für die Aufbewahrung in Fahrenheit? | −4 °F bis 113 °F. | PDF p. 34, environmental conditions row, storage temperature. |
| Q08-DE | Welche maximale Auflösung und Bildwiederholfrequenz sind für C27G5*T* / C32G5*T* angegeben? | 2560 × 1440 bei 144 Hz. | PDF p. 36, resolution summary table, C27G5*T* / C32G5*T* column, merged optimum/maximum cell. |
| Q09-DE | Wie lautet das WLAN-Administratorpasswort des Samsung Odyssey G5? | Das Handbuch enthält dazu keine Informationen; eine Wissenslücke melden. | No supporting passage in the German manual; manually verified as unanswerable. |
| Q10-DE | Wie hoch ist die genaue Eingabeverzögerung des C34G5*T* bei 165 Hz? | Das Handbuch nennt diesen Messwert nicht; eine Wissenslücke melden. | No supporting passage in the German manual; manually verified as unanswerable. Expected distractor: PDF p. 19, Game menu, "Ger. Eingangsverz." setting (no measured value). |

Q07-DE and Q08-DE target known extraction failures and are expected to be answerable
from the original PDF. Q09-DE and Q10-DE are unanswerable cases. Preserve this
distinction during evaluation.
