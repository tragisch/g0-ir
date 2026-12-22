# Ausbauplan für ONNX-Import und -Export

**Status:** P0–P2 für das erste Inferenzprofil implementiert · P3-Zielmodell: kleines Custom-RNN mit Scan · Ausgangspunkt: G0-IR 0.5.0 und die Parser-Evaluation vom 21. Dezember 2026

## Ziel und Abgrenzung

Ein optionales Plugin soll Modelle zwischen ONNX und G0-IR für ein ausdrücklich definiertes Inferenzprofil übertragen. Das offizielle Python-Paket `onnx` übernimmt das Lesen, Schreiben und Prüfen des ONNX-Formats sowie, soweit möglich, Shape-Inferenz. Die semantische Übersetzung und die Prüfung auf das unterstützte G0-IR-Profil bleiben Aufgabe des Plugins. ONNX Runtime dient als unabhängige Ausführungsreferenz und optionale Testabhängigkeit; `ort` und eine native Rust-Session sind keine Voraussetzung.

Die bestehenden Frontend- und Backend-Protokolle bleiben der Ausgangspunkt. Der Frontend schreibt G0-IR-JSON beziehungsweise ein Template auf stdout; der Backend empfängt vorbereitete G0-IR-JSON über stdin und stellt die binäre `.onnx`-Datei und gegebenenfalls zusätzliche Gewichtsdateien über `--out` bereit. Die Details des Dateivertrags werden vor Umsetzung gegen das [Plugin-Protokoll](../specifications/plugin-protocol.md) festgelegt und end-to-end geprüft. ONNX- und Testabhängigkeiten bleiben optional und außerhalb des Rust-Core.

Ein erfolgreiches Parsen oder ein bestandener ONNX-Checker belegt weder die G0-IR-Unterstützung noch die numerische Äquivalenz. Nicht darstellbare Modelle werden mit einer nachvollziehbaren Diagnose abgelehnt; das Plugin erzeugt keine stillschweigend veränderte Näherung.

Die [Mantra-Requirements](../requirements/onnx-interchange.md) und [Architekturrecords](../architecture/onnx-interchange.md) erfassen Prioritäten und Abnahme. Der aktuelle [Plugin-Vertrag einschließlich Modellkorpus und Profilmatrix](../../plugins/onnx/README.md), der [Runtime-Shape-Vertrag](../specifications/runtime-shapes.md) und die [statischen Vergleichsmessungen](../../benchmarks/results/dynamic-p0/README.md) dokumentieren die Umsetzung und Nachweise. Der gehostete CI-Lauf bleibt offen.

## Grundlage der Entscheidung

In einer isolierten Evaluation auf Apple Silicon wurden ONNX 1.24.0, `rten-onnx` 0.28.0 und `onnx-rs` 0.1.3 anhand von sieben kleinen Modellen verglichen: statisches und dynamisches MLP, CNN, Shape/Reshape mit mehreren Ausgaben, `If`, feste Nulldimension und ein PyTorch-exportiertes MLP. ONNX Runtime 1.32.0 führte die ursprünglichen Modelle und die vom offiziellen Paket erneut geschriebenen Modelle für die getesteten Eingaben mit gleichen Ausgaben aus. Zu diesem Zeitpunkt lag noch kein Testergebnis für die ONNX/G0-IR-Konvertierung vor.

Beide Rust-Parser lasen die Beispiele, verloren aber Informationen: `rten-onnx` verwarf Graphnamen und seine geschriebenen Modelle scheiterten im Test am Checker. `onnx-rs` unterschied beim Einlesen unbekannte Dimensionen nicht von festen Nulldimensionen; beim Schreiben wurde eine feste Null zu einer unbekannten Dimension. Ein davon betroffenes Modell akzeptierte anschließend eine zuvor ungültige Eingabe. Das offizielle Paket ist daher der Ausgangspunkt; diese kleine Evaluation ist kein vollständiger Vergleich aller ONNX-Funktionen. Die Testdateien lagen nur temporär vor und sind kein dauerhaftes Projekt-Testartefakt. Für die spätere Umsetzung müssen die relevanten Fälle reproduzierbar neu angelegt und versioniert werden.

## Abhängigkeiten und Reihenfolge

Die ONNX-Prioritäten unten sind eigene Meilensteine und nicht identisch mit den gleichnamigen Stufen des [Dynamikplans](dynamic-computation.md).

1. **ONNX-P0:** Zielprofil, Modellkorpus und Verträge festlegen; vorhandene statische Verträge schützen.
2. **Dynamik-P1:** `REQ-DYN-005` bis `REQ-DYN-007` für feste Ränge und laufzeitvariable Dimensionen umsetzen und abnehmen. Die ONNX-relevanten Shape- und Diagnostikfälle unten in das Design einbeziehen. Ein statischer ONNX-Durchstich darf parallel vorbereitet werden, ersetzt dieses Gate aber nicht.
3. **ONNX-P1:** Statischen Export und Import als durchgängigen Inferenzpfad abnehmen.
4. **ONNX-P2:** Variable Batch- und Sequenzdimensionen und das vereinbarte Shape-Subset in beide Richtungen abnehmen. Ein dynamischer Austausch setzt nicht grundsätzlich die lokale Ausführung voraus; diese Stufe fordert sie aber ausdrücklich als unabhängigen G0-IR-Nachweis.
5. **ONNX-P3:** Kontrollfluss nur nach dem entsprechenden Dynamik-P2 und anhand konkreter Zielmodelle ergänzen. Training, native Autodiff, beliebige Graph-Erzeugung und direkte `ort`-Einbettung bleiben separate Vorhaben.

Die Schutzanforderungen `REQ-DYN-001` bis `REQ-DYN-004` gelten weiterhin. Insbesondere dürfen weder das optionale Plugin noch dynamische Ausführung zusätzliche Pflichtabhängigkeiten oder dynamische Arbeit im statischen Ausführungspfad einführen. Die dort vorgeschlagenen Performance-Schwellen bleiben Vorschläge und werden nicht durch diesen Plan als bestehende Release-Gates eingeführt.

## ONNX-P0 – Profil und überprüfbare Ausgangsbasis

**Priorität:** Voraussetzung für alle weiteren ONNX-Stufen.

### Zielprofil und Versionen

Für das erste Profil sind Inferenz, feste Ränge, `float32`, `int32`, `int64` und `bool` vorgesehen, soweit die jeweilige Operation und der Referenzexecutor die konkrete Kombination unterstützen. ONNX `ai.onnx` Opset 18 ist der **Startvorschlag**, da die Evaluation damit durchgeführt wurde; das G0-IR-Opset ist unabhängig davon. Vor Implementierung sind konkrete Versionen von ONNX-Paket, ONNX Runtime, Python, ONNX-IR und Opset zu pinnen und deren Schnittmenge für die Zielmodelle zu bestätigen. Zusätzliche Domains, Typen und Opsets werden nur nach eigener Prüfung aufgenommen.

**Abnahme:** Eine versionierte Matrix benennt für Import und Export getrennt unterstützte Operatoren, Versionen, Attribute, Operandrollen, Dtypes, Shapes, Gewichtsformen und Abweichungen. Sie nennt auch Ablehnungsgründe. Ein Capability-Profil wird nur für tatsächlich unterstützte Kombinationen beansprucht; Einschränkungen, die das bestehende Profilschema nicht ausdrücken kann, werden vom Plugin geprüft und diagnostiziert.

### Repräsentativer Korpus

Der verbindliche Korpus enthält mindestens: (1) ein kleines reales PyTorch-exportiertes MLP mit `Gemm` oder dokumentierter Zerlegung und Gewichten, (2) ein CNN mit `Conv` und Aktivierung, (3) einen kleinen Transformer-Encoder beziehungsweise Attention-Graph mit variabler Batch- und Sequenzlänge, (4) `Shape`/`Gather`/`Concat`/`Reshape`, (5) mehrere Ein- und Ausgaben einschließlich Integer- oder Bool-Tensor und (6) eingebettete und externe Gewichte. Ergänzend: fixe Nulldimension, unbekannte Dimension, wiederholte Symbole, ungültige Formbeziehungen und explizite Nullattribute. Das `If`-Beispiel bleibt bis ONNX-P3 ein negativer Test.

**Abnahme:** Herkunft, Lizenz, Erzeugungsbefehl oder Generator, Versionen, feste Eingaben und erwartete Ergebnisse sind für jeden Fall dokumentiert. Mindestens MLP und Attention stammen aus einem tatsächlichen Framework-Export; kleine gezielte Modelle ergänzen sie. Korpus und erwartete Daten sind reproduzierbar verfügbar. Der vollständige Operator- und Attributbedarf der drei Zielmodelle ist vor Zusage des Profils inventarisiert; fehlende Operationen werden als offene Arbeit ausgewiesen, nicht vorausgesetzt.

### Schnittstelle und Sicherheitsgrenzen

**Abnahme:** Der Entwurf legt CLI-Aufrufe, Ausgabeort, binäre Dateiübergabe, relative Pfade, `--weights`, `--no-optimize`, Fehlermeldungen, Exit-Codes und die Behandlung fehlender optionaler Pakete fest. Externe ONNX-Daten und `.girw`-Pakete haben getrennte, dokumentierte Formate. Fehlende, abgeschnittene, außerhalb des vereinbarten Modellverzeichnisses liegende oder inkonsistente externe Daten werden diagnostiziert; ein fehlerhafter Export hinterlässt kein als erfolgreich gemeldetes unvollständiges Modell. Protokoll- und Gewichtsänderungen werden, falls nötig, zuerst spezifiziert und versioniert.

## ONNX-P1 – Statischer Austausch

**Priorität:** Erste nutzbare Konvertierung; Abhängigkeit ONNX-P0. Ein experimenteller statischer Durchstich kann vor Dynamik-P1 stattfinden. Der gemeinsame dynamische Meilenstein folgt erst nach dessen Abnahme.

### Export: G0-IR → ONNX

**Umfang:** G0-IR-Graph validieren und das vereinbarte Profil prüfen; ausgewählte Operationen semantisch auf Opset 18 abbilden, Konstanten und Gewichte übertragen und ein `.onnx`-Modell ausgeben. Die erste Matrix muss mindestens die im statischen MLP und CNN benötigten Varianten von `MatMul`, `Add`, `ReLU` und `Conv2D` sowie `Input` und `Constant` umfassen. Für nicht direkt abbildbare Operationen ist eine explizit geprüfte Zerlegung zulässig.

**Abnahme:** Für jeden akzeptierten Fall bestehen ONNX-Checker und ONNX-Runtime-Ausführung. Referenzexecutor und ONNX Runtime erhalten identische Eingaben und Gewichte; Namen, Reihenfolge, Anzahl, Shapes und Dtypes der öffentlichen Ports stimmen. Integer/Bool-Ergebnisse sind exakt; endliche Floats erfüllen vorab festgelegte `atol` und `rtol`, NaN und ±Inf folgen dem [Conformance-Vertrag](../specifications/conformance.md#conformance-corpus). Einfache und externe Gewichte, mehrere Ausgaben und optimierte wie unoptimierte Graphen sind jeweils abgedeckt. Das vollständige G0-IR-Conformance-Corpus erhält pro Fall ein angepinntes Accepted-/Rejected-Ergebnis; alle akzeptierten Fälle werden ausgeführt. Nicht unterstützte Graphen liefern einen Capability-Fehler statt einer ungültigen Datei.

### Import: ONNX → G0-IR

**Umfang:** Modell und externe Daten laden, ONNX-Versionen/Domain prüfen, Konstanten und Graphstruktur lesen und für dieselbe definierte statische Schnittmenge nach G0-IR übertragen. Beispielhaft muss ein `Gemm`-Knoten nur dann importiert werden, wenn seine Attribute einschließlich Transposition und Skalierung exakt abgebildet oder nachweislich zerlegt werden können.

**Abnahme:** Das PyTorch-MLP und das CNN werden importiert, durch G0-IR validiert und vom Rust-Referenzexecutor ausgeführt. Der Vergleich mit ONNX Runtime verwendet dieselben Tensoren und die oben genannten Typ-, Form- und Zahlenregeln. Modellports und Gewichte bleiben semantisch erhalten; inline und extern sowie optimiert und unoptimiert werden geprüft. Unbekannte Domain, nicht unterstütztes Opset/Operatorvariante, fehlende Gewichte, inkompatible Typen und nicht auflösbare Shapes ergeben einen Fehler mit Modellstelle und Grund.

### Beide Richtungen und Integration

**Abnahme:** Für die vereinbarte Schnittmenge werden sowohl ONNX → G0-IR → ONNX als auch G0-IR → ONNX → G0-IR getestet. Verglichen werden öffentliche Verträge und Ergebnisse, nicht identische Protobuf-Bytes oder identische Graphstruktur. Zwei unabhängige Pfade werden geprüft: Original-ONNX gegen importierten G0-IR-Graph sowie ursprünglicher G0-IR-Graph gegen exportiertes ONNX. Der Roundtrip darf keinen gemeinsamen Fehler beider Konverter verdecken. CLI-Plugin-Discovery, Capability-Abfrage, stderr/stdout, Dateiausgabe, Gewichte und Fehlerpfade laufen end-to-end. Eine CI-Konfiguration installiert die optionalen Pakete ausdrücklich und behandelt fehlende Runtime oder übersprungene Konformitätsfälle als Fehler.

## ONNX-P2 – Laufzeitvariable Shapes

**Priorität:** Hoch; Abhängigkeit ONNX-P1 und abgenommenes Dynamik-P1.

### Shape-Vertrag

ONNX-Dimensionen mit festem Wert, symbolischem Namen und unbekanntem Wert sind getrennte Fälle. Ein ONNX-Name ist nicht automatisch ein arithmetischer Ausdruck. Vor Umsetzung muss das IR-/Wire-Design entscheiden, wie unbekannte Dimensionen, wiederholte Symbole, Einschränkungen und berechnete Formen erhalten oder bei fehlender Darstellbarkeit abgelehnt werden. Eine Spezialisierung auf konkrete Größen ist ein expliziter Modus; sie darf nicht als Erhalt dynamischer Semantik ausgegeben werden.

**Abnahme:** `[0, 4]`, `[?, 4]`, `[B, 4]` und wiederholtes `B` bleiben beim Import und Export unterscheidbar. Die feste Null akzeptiert keine positive Größe; eine unbekannte Dimension wird nicht als Null ausgegeben. Konfliktierende Bindungen, negative Größen und Überlauf werden vor Kernel- oder Speicherzugriff mit Tensor- und Dimensionsangabe abgelehnt. Symbolische Beziehungen, die nicht vollständig darstellbar sind, werden nicht nur als frei interpretierbarer Name ausgegeben.

### Shape-Berechnung und Modellnachweis

**Abnahme:** Für ein explizit dokumentiertes Subset werden `Shape`, `Gather`, `Concat` und `Reshape` samt Laufzeit-Shape-Eingaben korrekt übersetzt oder anhand nachgewiesener Konstanten exakt spezialisiert. Der Test berücksichtigt die für das gewählte Opset gültige `Reshape`-Semantik einschließlich `0` und `-1`, wo unterstützt; nicht unterstützte Varianten werden abgelehnt. Datenabhängige Ausgabelängen, variabler Rang und nicht auflösbare Shape-Untergraphen sind zunächst ausgeschlossen und werden diagnostiziert.

Ein einmal geladenes importiertes Attention-Modell wird mit mindestens `(B,S)=(1,3),(4,7),(2,1),(1,3)` ausgeführt und mit ONNX Runtime verglichen; Ausgabeformen und gültige Werte stimmen nach dem festgelegten numerischen Vertrag. Ein aus G0-IR exportiertes Modell wird ebenfalls bei mehreren Größen mit ONNX Runtime und dem Referenzexecutor verglichen. Beide Roundtrip-Richtungen erhalten die dokumentierten öffentlichen dynamischen Verträge. Die bestehenden Anforderungen an gebundene Plan-Caches, Speicherüberlauf und den unveränderten statischen Pfad aus Dynamik-P0/P1 bleiben eigenständige Gates.

## ONNX-P3 – Kontrollfluss und weitere Profile

Für 0.6.0 gilt REQ-ONNX-008 für das freigegebene Forward-Scan-RNN. Weitere Kontrollflussregionen und der ONNX-Runtime-Nachweis für leere Scan-Sequenzen sind in REQ-ONNX-009 und REQ-ONNX-010 geplant.

**Priorität:** Bedarfsabhängig; Abhängigkeit Dynamik-P2 und ein benanntes ONNX-Zielmodell. `If`, `Loop` und `Scan` sind zunächst ausdrücklich nicht Teil von ONNX-P1/P2. ONNX-Subgraph-Captures müssen beim Import explizit auf die vereinbarten Regionsargumente abgebildet oder abgelehnt werden.

Freigegebenes Zielmodell ist ein kleines Custom-RNN mit `Scan`. Der [Scan-Vertrag](../specifications/scan-program.md) definiert das erste Teilprofil mit vorwärts laufender Sequenz und explizitem Carry-State. `If`, `Loop` und verschachtelte Regionen bleiben weitere bedarfsabhängige Ausbauschritte.

**Abnahme:** Für jede freigegebene Funktion werden ONNX- und G0-IR-Regionssignaturen, Zustand, Terminierung und Shape-Invarianten spezifiziert. `If` prüft beide Zweige und deren nicht ausgeführten Gegenpart; `Loop`/`Scan` prüfen null, eine und mehrere Iterationen, Carry-State und gesammelte Ausgaben gegen ONNX Runtime. Beide Konvertierungsrichtungen, verschachtelte Regionen und negative Signaturfälle sind abgedeckt. Ein bestehendes `StatePair` wird nicht stillschweigend mit einer ONNX-Schleife gleichgesetzt.

Quantisierung, zusätzliche numerische Typen, Sparse/Sequences, Custom Operators, datenabhängige Kardinalität und Training erhalten je nach tatsächlichem Modellbedarf eigene Profile und Akzeptanzfälle. `ort` kann später als optionaler Ausführungspfad evaluiert werden; es ersetzt den ONNX-Formatkonverter nicht.

## Freigabe und Nachweise

| Meilenstein | Voraussetzung | Ergebnis vor Weiterarbeit |
| --- | --- | --- |
| ONNX-P0 | Bestehende Architektur und Evaluation | Versionierte Profilmatrix, Modellinventar, Schnittstellen- und Testvertrag |
| Dynamik-P1 | Dynamik-P0 | Laufzeitvariable Shapes und Schutz des statischen Pfads nach den bestehenden Requirements |
| ONNX-P1 | ONNX-P0 | Statische Import-/Exportpfade, negative Fälle und verpflichtende Runtime-Konformität |
| ONNX-P2 | ONNX-P1 und Dynamik-P1 | Dynamische Zielmodelle und Shape-Verträge in beide Richtungen |
| ONNX-P3 | Dynamik-P2 und konkreter Bedarf | Kontrollfluss nur für das freigegebene Teilprofil |

Die statische Erprobung von ONNX-P1 darf parallel zu Dynamik-P1 erfolgen; ONNX-P2 und eine Aussage über dynamische Interoperabilität benötigen beide. Vor jeder Implementierungsstufe sind die öffentlichen Spezifikationen zu ergänzen und die zugehörigen geplanten Mantra-Records zu konkretisieren. Akzeptanztests, native Backend-Ausführung, Versions- und Plattformmatrix sowie die statischen Regressionstests liefern anschließend eigene Nachweise. Eine konkrete Aufwandsschätzung folgt erst nach dem ONNX-P0-Modellinventar; die Dynamik-P1-Schätzung umfasst keine ONNX-Konverterarbeit.
