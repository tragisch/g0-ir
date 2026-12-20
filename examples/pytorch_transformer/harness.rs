// Treiber für den erzeugten Encoder-Code (wird von compare.py mit rustc gebaut).
//
// stdin: pro Eingabesatz zwei Zeilen, Token-IDs und Padding-Maske (0/1),
// jeweils durch Leerzeichen getrennt. stdout: eine Zeile Logits pro Satz.
// Mit `harness <n>` wird jeder Satz zusätzlich n-mal gemessen; die mittlere
// Zeit pro Aufruf in Mikrosekunden geht nach stderr.

include!("build/text_encoder.rs");

use std::io::Read;
use std::time::Instant;

fn main() {
    let iterations: usize = std::env::args().nth(1).map_or(0, |n| n.parse().unwrap());
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap();
    let lines: Vec<&str> = input.lines().filter(|l| !l.trim().is_empty()).collect();
    for pair in lines.chunks(2) {
        let ids: Vec<i64> = pair[0].split_whitespace().map(|v| v.parse().unwrap()).collect();
        let padding: Vec<bool> = pair[1].split_whitespace().map(|v| v == "1").collect();
        let logits = run_text_encoder(&ids, &padding);
        let text: Vec<String> = logits.iter().map(|v| format!("{v:e}")).collect();
        println!("{}", text.join(" "));
        if iterations > 0 {
            let start = Instant::now();
            for _ in 0..iterations {
                std::hint::black_box(run_text_encoder(
                    std::hint::black_box(&ids),
                    std::hint::black_box(&padding),
                ));
            }
            let micros = start.elapsed().as_secs_f64() * 1e6 / iterations as f64;
            eprintln!("{micros:.1}");
        }
    }
}
