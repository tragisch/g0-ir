# Ausbauplan für dynamische Berechnungen

**Status:** P0-Schutzgates geprüft, P1 und erstes Scan-Teilprofil von P2 implementiert · weitere P2–P4-Profile geplant · Basis: G0-IR 0.5.0 (`c2f144c`)

## Ziel und Architektur

G0-IR soll dynamische Tensorgrößen, datenabhängigen Kontrollfluss und portable Trainingsmodelle beschreiben können. Die Kosten einer statischen Berechnung sollen weiterhin allein von ihrem statischen Graphen und dem gewählten Backend abhängen.

Die bestehende Abstraktion `Graph` bleibt ein typisierter DAG mit konkreten Tensorgrößen, stabilen Ports und optionalem rekurrentem Zustand. Als Erweiterung wird ein typisiertes Programm mit statischen oder formvariablen Teilgraphen vorgeschlagen. Kontrollfluss wird durch strukturierte Regionen mit definierten Ein- und Ausgängen ausgedrückt. Ein statischer Graph kann direkt ausgeführt, optimiert und emittiert werden. Ein Programm kann dieselben statischen Graphen mehrfach verwenden. Shape-Ausdrücke und Programmlogik werden außerhalb des statischen Ausführungspfads verarbeitet.

Die verbindlichen Records stehen unter [Dynamic computation](../requirements/dynamic-computation.md) und [Complementary roadmap](../requirements/roadmap.md). Die [Runtime-Shape-Spezifikation](../specifications/runtime-shapes.md) und der [P0-Vergleich](../../benchmarks/results/dynamic-p0/README.md) dokumentieren die abgeschlossenen Erweiterungen und Nachweise. Die weiteren Planungsrecords sind mit `Planned: true` erfasst. Die vorhandenen Requirement-IDs und Nachweise bleiben gültig.

## P0 – Statische Kompatibilität und Performance

| Requirement-ID | Requirement | Akzeptanzkriterien |
| --- | --- | --- |
| REQ-DYN-001 | Bestehende Graphen und APIs bleiben verwendbar (PRD-001/003). | Die bisherigen Rust-Beispiele kompilieren unverändert. Alle bisherigen JSON-Versionen werden wie zuvor gelesen; kanonische v4-Ausgaben für den vorhandenen Korpus bleiben bytegleich. Vergleich der öffentlichen Ports, Typen, State-Paare und Ergebnisse mit der Basisversion. Statische DAG-Zyklen werden weiterhin abgelehnt. |
| REQ-DYN-002 | Statische Ausführung besitzt weiterhin einen direkten, vorbereiteten Pfad (PRD-002/004). | Erneute Ausführung desselben statischen Graphen verwendet denselben vorbereiteten Schedule und dieselben Lifetimes. Kein zusätzlicher Shape-Bindungsschritt, Graph-Neuaufbau, dynamischer Programmdispatch oder Autodiff-Tape im statischen Ausführungspfad. Test über mehrere Aufrufe einschließlich `execute_step`. |
| REQ-DYN-003 | Statische Ressourcenplanung bleibt exakt und reproduzierbar (PRD-006). | Vergleich von Slot-IDs, Slot-Kapazitäten, Lifetimes und Constant/State/Temporary-Budgets für den gesamten vorhandenen statischen Conformance-Korpus. Keine zusätzlichen Heap-Allokationen pro statischem Aufruf bei identischen Inputs und identischer Backend-Konfiguration. |
| REQ-DYN-004 | Statische Backend- und Optimierungsverträge bleiben erhalten (PRD-004/005/009). | Bestehende Acceptance-/Rejection-Ergebnisse der Capability-Profile bleiben gleich. Numerische Konformität der optimierten und unoptimierten Graphen sowie generierter Rust-Programme nach bisherigen Toleranzen. Core behält null Drittanbieter-Rust-Abhängigkeiten; bestehende Backend-Protokolle bleiben nutzbar. |

### Performance-Freigabe jeder Ausbaustufe

Vor P1 wird die vorhandene Benchmark-Suite anhand des aktuellen Ausgangsstands reproduziert. Jede weitere Stufe wird mit derselben Basis und ihrer unmittelbar vorhergehenden Stufe auf Apple Silicon und Linux x86-64 gepaart verglichen. Hardware, Compiler, Features, Eingaben, Gewichte, Optimierung, Warm-up und Messprotokoll sind identisch. Direkte Ausführung, ReferenceExecutor und generierter Rust-Code werden geprüft. Vorbereitung, warmes Ausführen, Allokationen und Payload-Budget werden getrennt erfasst.

Vorgeschlagene Freigabeschwelle für diese Erweiterung: Eine reproduzierbare Regression des p50 oder p95 um mehr als 5 % **und** mehr als 50 ns je Aufruf bzw. 1 µs für Vorbereitung erfordert Ursachenanalyse und Korrektur oder eine explizite Entscheidung. Zusätzliche Allokationen, statische Slots oder dynamische Arbeit im statischen Pfad verletzen die obigen strukturellen Kriterien unabhängig vom Timing. Die Prozent- und Absolutgrenzen sind ein Vorschlag für die Entscheidung zur Roadmap; sie ersetzen den bestehenden [Benchmark-Vertrag](../../benchmarks/README.md) erst nach Freigabe. Bei Streuung werden gepaarte Sessions wiederholt und Rohdaten mit Revision und Messumgebung gespeichert.

## P1 – Laufzeitvariable Shapes (3–5 Entwicklerwochen)

Abhängigkeit: P0. Erste Stufe mit festem Tensor-Rang und symbolischen Dimensionen, einschließlich Ausdrücken wie `B*5`. Die Werte werden pro Aufruf gebunden. Der Compiler darf statisch bekannte Dimensionen weiter spezialisieren.

| Requirement-ID | Requirement | Akzeptanzkriterien |
| --- | --- | --- |
| REQ-DYN-005 | Ein Modell akzeptiert unterschiedliche Laufzeitdimensionen (PRD-001/003). | Ein serialisiertes Modell mit Form `[B, S, H]` wird einmal geladen und mit mindestens `(B,S)=(1,3),(4,7),(2,1),(1,3)` ausgeführt. Ergebnisse und Ausgabeformen stimmen mit unabhängigen statischen Referenzgraphen überein. Symbolgleichheit, Expressions, deklarierte Grenzen, Null-Dimensionen und Overflow sind geprüft. Konflikte werden mit Tensor und Dimension diagnostiziert. Bestehende Load-time-Templates funktionieren weiterhin. |
| REQ-DYN-006 | Shape-Inferenz und Ressourcenplanung berücksichtigen konkrete Laufzeitgrößen (PRD-002/006). | Teste MatMul, Broadcast, Reshape, Transpose, Concat, Gather, Slice, Reduktionen und Softmax in einem vereinbarten dynamischen Subset. Ungültige Formbeziehungen werden vor dem betroffenen Kernel abgelehnt. Die ausgeführten Kernel sehen konkrete Größen. Die Speichergröße wird geprüft und ein kompatibler vorbereiteter Plan kann wiederverwendet werden. Wechselnde Dimensionen über 1.000 Aufrufe führen zu keinem unbeschränkt wachsenden Plan-Cache; ggf. begrenzte Cache-Größe dokumentieren und testen. |
| REQ-DYN-007 | Dynamische Batches und Sequenzen funktionieren ohne Graph-Neubau (PRD-002/005). | Mehrere Requests unterschiedlicher Länge werden hostseitig mit Padding und Masken zu wechselnden Batches kombiniert. Vergleiche deren gültige Positionen mit Einzelausführung. Ein kleines Attention-Modell verarbeitet variable Promptlängen und mehrere Decode-Schritte mit Host-Orchestrierung und explizitem Cache. Jede Sequenzlänge muss ohne erneutes Parsen oder Neuaufbau des Modellgraphen laufen. Ein Backend ohne passende Unterstützung liefert eine eindeutige Capability-Diagnose. |

**Meilenstein:** Ein geladenes Modell verarbeitet dynamische Batch- und Sequenzlängen; bestehende statische Benchmarks erfüllen P0. Datenabhängige Ausgabelängen (etwa NonZero) und variabler Rang werden nur bei konkretem Bedarf ergänzt. Dynamisches Batching bezeichnet hier Modellfähigkeit; Request-Scheduling bleibt Anwendungslogik.

## P2 – Strukturierter Kontrollfluss und Zustand (3–5 Entwicklerwochen)

Für 0.6.0 gelten REQ-DYN-009 und REQ-DYN-011 für das freigegebene Forward-Scan-RNN. Die weiteren While-/Nested- und Programmfähigkeiten einschließlich Regionsvisualisierung sind REQ-DYN-017 und REQ-DYN-018 zugeordnet.

Abhängigkeit: P0, für formvariable Regionen zusätzlich P1. Die Teilgraphen bleiben DAGs. Verzweigung und Schleifen werden explizit durch Programmregionen repräsentiert.

| Requirement-ID | Requirement | Akzeptanzkriterien |
| --- | --- | --- |
| REQ-DYN-008 | Typisierte Regionen mit expliziten Eingängen, Ergebnissen und `If` (PRD-001/002). | Wähle die beiden Zweige anhand eines zur Laufzeit berechneten skalaren Bool-Werts. Vergleiche beide Ergebnisse mit unabhängiger Referenz. Ein nicht gewählter Zweig wird nicht aufgerufen, auch wenn er bei Ausführung einen Fehler erzeugen würde. Ablehnung inkompatibler Zweigsignaturen, ungültiger Verweise und impliziter Captures. Roundtrip des Programms einschließlich Regionensignaturen. |
| REQ-DYN-009, REQ-DYN-017 | `Scan` und geplantes `While` transportieren expliziten Carry-State (PRD-002/006). | Referenzvergleich eines While-Loops mit 0, 1 und mehreren Iterationen, eines Scans mit 0 und variabler Eingabelänge sowie verschachteltem If/While. Prüfe Ausgabe und finalen Zustand, vertragliche Shape-Invarianten und kontrollierbare Terminierung (Iteration/Werkbudget auf Aufrufebene). Ein Laufzeitfehler lässt einen extern gespeicherten State unverändert; erneuter Aufruf liefert reproduzierbare Ergebnisse. Prüfe Speicherverbrauch über zunehmende Schleifenlängen bei konstantem Carry-State. Scan-Ausgaben wachsen entsprechend ihrem Vertrag. |
| REQ-DYN-010 | Zustände und Zufallszahlen sind explizite Ein-/Ausgaben (PRD-002/003/004). | Bestehende StatePair- und Delay-Line-Semantik bleibt erhalten. Definiere PRNG-Algorithmus, Zustandsdarstellung und Sampling-Verträge für Uniform, diskret/kategorial und Normal. Prüfe Golden-Sequenzen, feste Seeds, Zustandsfortschritt, unabhängige Sessions, Wiederaufnahme und fehlgeschlagene Schritte. Optimierung erhält die Reihenfolge beobachtbarer Zustandsübergänge und faltet keine Zufallsziehung zu einer Konstante. |
| REQ-DYN-011, REQ-DYN-018 | Programme besitzen überprüfbare und versionsgebundene Backend-Fähigkeiten (PRD-003/005). | Referenzexecutor führt If/While/Scan aus; generierter Rust-Code und mindestens ein Framework-Backend liefern für dasselbe unterstützte Subset dieselben Ergebnisse und Zustände gemäß festgelegter Toleranzen. Capability-Checks erfassen verschachtelte Regionen, Shape-Ausdrücke, Zustands-/RNG-Anforderungen. Alte Leser und Backends lehnen unbekannte Programmfunktionen nachvollziehbar ab. Frontend importiert mindestens ein echtes datenabhängiges Verzweigungs-/Schleifenmodell; Graph Breaks werden eindeutig diagnostiziert. DOT/VeX zeigen Regionen und Kontrollfluss. |

**Meilenstein:** Ein adaptiver Algorithmus mit Verzweigung und variabler Schleifenlänge, ein rekurrentes Modell und ein vereinfachter RL-Rollout mit explizitem Zufallszustand laufen gegen unabhängige Referenzen. Für externe Umgebungen verbleiben Reset/Step/IO beim Host. Der strukturierte Programmgraph beschreibt berechenbare Policy und Zustandsübergänge.

## P3 – Portable Trainingssemantik (2–4 Entwicklerwochen)

Abhängigkeit: P0; P1/P2 für variable Shapes bzw. Kontrollfluss. Ein erstes statisches Training ist unabhängig von P1/P2 realisierbar.

| Requirement-ID | Requirement | Akzeptanzkriterien |
| --- | --- | --- |
| REQ-DYN-012 | Trainierbare Parameter haben explizite Identität und Rollen (PRD-001/003/004). | Ein Modell mit geteilt verwendetem Parameter, trainierbarem Bias und unveränderlichem Buffer wird serialisiert und emittiert. Parameteridentität, Rollen, Dtype, Shape und Werte bleiben erhalten. Training-aware Optimierung erhält die Parameteridentität; trainierbare Parameter werden nicht konstant gefaltet. Vorwärtswerte der optimierten/unoptimierten Version stimmen innerhalb der bestehenden Toleranz überein. Alte Graphen behalten die bisherige Backend-Semantik. |
| REQ-DYN-013 | Frameworks trainieren und evaluieren das gleiche Modell aus G0-IR (PRD-002/005). | PyTorch und TensorFlow führen einen kleinen deterministischen Trainingsschritt mit identischen Gewichten, F32-Eingaben, Loss und SGD-Update aus. Vergleiche Loss, Gradienten und aktualisierte Parameter gegen unabhängige Framework-Referenzen sowie untereinander mit dokumentierter Toleranz. Checkpoint und Reload reproduzieren nächsten Schritt; Buffer bleiben unverändert. Unsupported Training bzw. Kontrollfluss wird diagnostiziert. |
| REQ-DYN-014 | RL als durchgängiges Beispiel (PRD-002/005). | Ein DQN-Agent in CartPole nutzt G0-IR für Q-Netz und Zielnetz; Environment und Replay Buffer werden im Host orchestriert. Seeded Episode mit unterschiedlichen Aktionspfaden, Replay-Batch, überprüfbarem Bellman-Ziel, Parameter-Update und Zielnetz-Synchronisation. Führt mehrere Trainingsschritte und eine Evaluation mit festen Seeds aus. Vergleich mit einem unabhängigen DQN-Referenzlauf bei identischen Übergängen; Lernkurve als ergänzende Evidenz. Export und Wiederimport der trainierten Policy, Vergleich ihrer Vorhersagen im statischen Rust-Executor. |

**Meilenstein:** Ein portables trainierbares Modell und eine wieder exportierbare RL-Policy. Differenzierung und Optimizer-Algorithmen werden von den Frameworks ausgeführt.

## P4 – Native Autodiff und weitergehende Dynamik (optional)

Nur nach separater Entscheidung anhand der P1–P3-Beispiele und Nachfrage nach frameworkfreiem Training bzw. nicht darstellbaren Programmen.

| Requirement-ID | Requirement | Akzeptanzkriterien |
| --- | --- | --- |
| REQ-DYN-015 | Native Differenzierung für ein definiertes F32/F64-Subset (PRD-002/004). | Reverse-mode-Gradienten für MatMul, Add, Broadcast, elementare Aktivierungen, Reduktionen und einen Loss. Prüfe finite Differenzen fern von nicht differenzierbaren Stellen und unabhängige Framework-Gradienten, Shared-Parameter-Akkumulation, StopGradient und Fehler für nicht unterstützte Operationen. Training bleibt opt-in. Erst danach differenzierbare dynamische Regionen mit explizitem Tape-/Speichervertrag. |
| REQ-DYN-016 | Laufzeitabhängige Graph-Erzeugung und datenabhängige Kardinalität (PRD-001/002/005). | Vor einer Umsetzung wird ein konkretes Beispiel benannt, das mit Teilgraphen und dynamischen Shapes nicht darstellbar ist. Für das freigegebene Subset: mindestens zwei unterschiedliche zur Laufzeit erzeugte Strukturen, numerischer Vergleich mit unabhängiger Referenz, Validierung der erzeugten Struktur, reproduzierbare Serialisierung sofern möglich und begrenzte Plan-/Payload-Ressourcen. Anforderungen an variablen Rang, Ragged Tensors und echte Graph Breaks werden getrennt bewertet. |

## Abdeckung der bestehenden Roadmap

Referenz: [Current limits and roadmap](../guides/scope.md#current-limits-and-roadmap).

| Roadmap-Punkt | Abdeckung P0–P3 | Restumfang / Entscheidung |
| --- | --- | --- |
| Dynamic shapes | P1, für konkret spezifiziertes dynamisches Shape-Subset | Datenabhängiger Rang und beliebige Kardinalität in P4 prüfen. |
| State and control flow | P2, typisierte Regionen, If/While/Scan, Carry und RNG | Backend-Abdeckung je Capability-Profil. |
| Additional data types | Vorhandene Dtypes bleiben durch P0 abgedeckt | Complex, Sparse und strukturierte Daten benötigen eigene Profile, siehe R1. |
| Extended numerics | P2 liefert PRNG und initiale Verteilungen | CumSum/TopK (R2), FFT/IFFT (R3) und weitere Verteilungen nach Bedarf. |
| Low-bit kernels | Bestehende gepackte Gewichte und Dequantisierung sind P0-Regressionsfälle | Native Integer-Kernel, quantisierte Aktivierungen und Plugin-Unterstützung R4. |
| Streaming & real-time | P2 liefert zeitliche Ausführung und Zustand | Raten, Blockgrößen, Latency-Verträge und Echtzeit-Ausführung R5. |
| GPU/compute profiles | Eigene Erweiterung | Buffers, Texturen, Zeituniformen und GPU-Semantik R6. |

### Ergänzende Roadmap-Arbeitspakete (eigene Freigabe)

| Paket | Priorität / Abhängigkeit | Requirement und Abnahme |
| --- | --- | --- |
| R2 · `CumSum`, `TopK` | Hoch, P1/P2-Anwendungen | Versionierte Operationen mit Axis-/Dtype-Verträgen; TopK mit Laufzeit-k, deterministischer Tie-Regel und gültigem Werte-/Indexpaar. Prüfe k=0, 1, Achsenlänge und darüber, negative Achsen, Gleichstände und unterschiedliche Shapes. CumSum inklusive dokumentierter Inklusiv-/Exklusivsemantik gegen unabhängige Referenz prüfen. Beam Search mit variabler gültiger Breite als Integrationsnachweis. |
| R4 · Low-bit kernels | Mittel, unabhängig | Definiere Integer-Akkumulation, Scale/Zero-Point und Rounding; teste Grenzwerte und Out-of-range-Eingaben, quantisierte Aktivierungen sowie gepackte Gewichte gegen einen Integer-Oracle. Capability/Profile und tatsächliche Ausführung pro Backend. Benchmark gegen bisherige Dequantisierung inklusive Speicher und numerischer Fehlergrenzen. |
| R3 · FFT/IFFT | Mittel bei DSP-Bedarf, R1 Complex-Teilprofil | Versionierte komplexe Dtype-/Layout- und FFT-Normalisierungsverträge; Impuls, Sinus, nicht-potenz-von-zwei-Längen und Roundtrip gegen unabhängige DFT/FFT-Referenz. |
| R5 · Streaming & real-time | Mittel bei Produktbedarf, P2 | Definierte Raten, Blockgrößen, Zeitbasis, Puffergrenzen und Überlaufverhalten. Vergleiche kontinuierliches Signal mit verschiedenen zulässigen Blockaufteilungen; verifiziere Reset, Unter-/Überlauf und Latenzbudget auf benannter Hardware mit benanntem Scheduler. |
| R1 · Weitere Datenprofile | Bedarfsabhängig | Complex, Sparse und strukturierte Daten getrennt spezifizieren. Je aktiviertem Profil vollständige Typ-/Layout-/Wire-Verträge, deterministische Roundtrips, negative Fälle und numerische bzw. strukturierte Referenztests. Sparse-Test umfasst Indexvalidierung und Duplikatsemantik. |
| R6 · GPU/compute profile | Bedarfsabhängig | Versionierter GPU-Ressourcen-/Dispatch-Vertrag für Buffer, Texturen, Zeituniformen, Zugriff und Synchronisierung. Deterministische Referenzszene/Compute-Kernel, Readback-Vergleich, ungültige Ressourcenbindungen und native GPU-Ausführung nachweisbar. |

Die Mantra-Records `REQ-ROAD-001` bis `REQ-ROAD-009` erfassen R1–R6 mit Prioritäten und Akzeptanzkriterien. P0–P3 erledigen damit die dynamische Tensor- und Programmentwicklung. Für eine vollständige Abarbeitung der bisherigen Roadmap sind R1–R6 eigene Ausbaubereiche. Wenn variable Beam-Breite Teil der P2-Abnahme sein soll, ist R2 ein verpflichtendes Arbeitspaket vor deren Abschluss.

## Freigabereihenfolge und Aufwand

| Stufe | Abnahme vor Weiterarbeit | Schätzung |
| --- | --- | ---: |
| P0 | Referenzrevision, alle statischen Verträge und gepaarte Performance-Baseline festgelegt | 1 Woche |
| P1 | Variable Batch-/Sequenzgrößen und P0-Gate | 3–5 Wochen |
| P2 | If/While/Scan, deterministischer State/RNG, Capability-Nachweise und P0-Gate | 3–5 Wochen |
| P3 | Framework-Trainingsparität, DQN-Beispiel, statischer Policy-Export und P0-Gate | 2–4 Wochen |
| P4 | Separater Bedarf, Scope und Aufwand freigegeben | Autodiff-Subset 3–6 Wochen; weitergehende Graphdynamik offen |

P0–P3 insgesamt 9–15 Entwicklerwochen als erste Planungsschätzung, einschließlich Kernimplementierung, Spezifikation, Conformance und den oben definierten Backend-Nachweisen. Vollständiges Lowering aller dynamischen Konzepte in sämtliche Plugins und die optionalen Roadmap-Pakete sind zusätzliche Vorhaben. Je Stufe: zuerst Vertrag und Design beschließen, anschließend fokussierte Akzeptanztests, vollständige vorhandene Testbasis und native Backend-Tests der unterstützten Fähigkeiten, Mantra-Evidenz sowie gepaarte statische Benchmarks. Bei Nichterreichen eines Gates bleibt die Stufe offen.

## Abdeckung der ursprünglichen Anwendungsfälle

| Fall | Geplanter Nachweis |
| --- | --- |
| Dynamische neuronale Netze | P1/P2 für strukturierte, datenabhängige Ausführung; beliebige Topologie/Graph Breaks P4. |
| Dynamisches Batching | P1, Modell mit wechselndem Batch und Sequenzdimension; Host bündelt Requests. |
| LLM-Chat | P1 variable Sequenzen und KV-State mit Host-Schleife; P2 strukturierte Decode-Schleife, weitere benötigte Modelloperationen je konkretem LLM prüfen. |
| If/else und adaptive Algorithmen | P2; variable Beam-Breite zusätzlich R2. |
| Reinforcement Learning | P2 Rollout und RNG; P3 DQN mit Training und Policy-Export. |
| Rekurrente Modelle | P0 erhält StatePair; P2 generische Schleifen und Carry-State. |
| Training / Backpropagation | P3 Framework-Differenzierung, P4 native Differenzierung im Core. |

## Entscheidung

Empfohlener Umfang ist P0–P3. Vor der Implementierung jeder Stufe werden Architektur, Operations-Subset, öffentliche Vertragsänderungen und erforderliche Backend-Abdeckung konkretisiert. P4 und R1–R6 werden separat anhand von Produktbedarf und messbarem Nutzen freigegeben.
