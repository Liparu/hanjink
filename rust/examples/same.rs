//! The Rust part of tests/same.py: drawings in, answers out, one JSON per line.
use std::io::BufRead;

use hanjink::{Error, Recognizer};
use serde_json::{json, Value};

fn main() -> Result<(), Error> {
    let reader = Recognizer::load(concat!(env!("CARGO_MANIFEST_DIR"), "/../models"), &std::env::args().nth(1).unwrap_or("zh".into()))?;
    for line in std::io::stdin().lock().lines() {
        let d: Value = serde_json::from_str(&line?)?;
        let strokes: Vec<Vec<Vec<f64>>> = serde_json::from_value(d["strokes"].clone())?;
        let strokes: Vec<Vec<[f64; 2]>> = strokes.iter().map(|s| s.iter().map(|p| [p[0], p[1]]).collect()).collect();
        let against: Vec<char> = serde_json::from_value(d["against"].clone())?;
        let group = |s: &[Vec<[f64; 2]>]| -> Result<Vec<Value>, Error> {
            against
                .iter()
                .map(|c| {
                    let v = reader.check(s, *c, 2)?;
                    Ok(json!({ "ok": v.ok, "reason": v.reason, "looksLike": v.looks_like, "margin": v.margin, "complete": v.complete }))
                })
                .collect()
        };
        let found: Vec<Value> = reader.recognize(&strokes, 10, None)?.into_iter().map(|(c, p)| json!({ "char": c, "probability": p })).collect();
        println!("{}", json!({ "found": found, "whole": group(&strokes)?, "less": group(&strokes[1..])? }));
    }
    Ok(())
}
