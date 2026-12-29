//! cargo run --release --example read -- MODELS SCRIPT STROKES.json [EXPECTED CHARACTER]
use hanjink::{Error, Recognizer};

fn main() -> Result<(), Error> {
    let a: Vec<String> = std::env::args().collect();
    let [_, models, script, file, expected @ ..] = &a[..] else { return Err("give MODELS SCRIPT STROKES.json [EXPECTED CHARACTER]".into()) };
    let reader = Recognizer::load(models, script)?;
    let strokes: Vec<Vec<[f64; 2]>> = serde_json::from_slice(&std::fs::read(file)?)?;
    match expected.first().and_then(|e| e.chars().next()) {
        Some(c) => println!("{:?}", reader.check(&strokes, c, 2)?),
        None => println!("{:?}", reader.recognize(&strokes, 10, None)?),
    }
    Ok(())
}
