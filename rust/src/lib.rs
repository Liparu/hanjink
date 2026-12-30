//! Handwritten Chinese and Japanese characters, read from pen strokes.
//!
//! ```no_run
//! let zh = hanjink::Recognizer::load("models", "zh")?;
//! let strokes = [
//!     vec![[82.0, 18.0], [60.0, 30.0], [34.0, 38.0]],
//!     vec![[18.0, 52.0], [50.0, 50.0], [88.0, 47.0]],
//!     vec![[52.0, 34.0], [52.0, 60.0], [51.0, 92.0]],
//! ];
//! let found = zh.recognize(&strokes, 10, None)?; // [('千', 0.89), ('干', 0.04), ...]
//! let verdict = zh.check(&strokes, '千', 2)?;    // verdict.ok == Some(true)
//! # Ok::<(), hanjink::Error>(())
//! ```
//!
//! A stroke is a list of points `[x, y]`, y growing downwards; any unit, size and position will do. The order and the
//! direction of the strokes play no part. Everything runs on this computer; nothing is sent.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use rten::{Model, NodeId, RunOptions, ThreadPool, Value};
use rten_tensor::prelude::*;
use rten_tensor::NdTensor;
use serde::{Deserialize, Serialize};

pub type Error = Box<dyn std::error::Error + Send + Sync>;

/// Points closer than this share of the drawing's longer side add nothing to the picture.
const NEAR: f64 = 0.2 / 57.0;

#[derive(Deserialize)]
struct Limit {
    margin: f64,
    complete: f64,
    strict: HashMap<char, String>,
}

#[derive(Deserialize)]
struct Meta {
    chars: Vec<char>,
    thresholds: HashMap<String, Limit>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Reason {
    /// It looks like another character, see [`Verdict::looks_like`].
    Other,
    /// Something is missing or out of place.
    Incomplete,
    /// Nothing is written.
    Empty,
    /// The model does not know the expected character.
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Verdict {
    /// `None` when the model does not know the expected character.
    pub ok: Option<bool>,
    pub reason: Option<Reason>,
    /// Another character that is more probable than the expected one; with `ok` true the drawing passes, but could be read either way.
    pub looks_like: Option<char>,
    /// How far the expected character is ahead of the best other one (log-probabilities).
    pub margin: Option<f32>,
    /// How surely the drawing is the whole expected character (higher is surer).
    pub complete: Option<f32>,
}

/// One script: `zh` (simplified Chinese), `zh-tw` (traditional Chinese) or `ja` (Japanese). Can be shared between threads.
pub struct Recognizer {
    model: Model,
    inputs: [NodeId; 3],
    outputs: [NodeId; 4],
    pool: Arc<ThreadPool>,
    meta: Meta,
    index: HashMap<char, usize>,
}

struct Packed {
    points: NdTensor<f32, 3>,
    stroke: NdTensor<i32, 2>,
}

fn pack<S: AsRef<[[f64; 2]]>>(strokes: &[S]) -> Option<Packed> {
    let all = || strokes.iter().flat_map(|s| s.as_ref().iter());
    all().next()?;
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in all() {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let near = (hi[0] - lo[0]).max(hi[1] - lo[1]) * NEAR;
    let (mut points, mut number) = (Vec::new(), Vec::new());
    for (i, s) in strokes.iter().map(|s| s.as_ref()).filter(|s| !s.is_empty()).enumerate() {
        let mut last: Option<[f64; 2]> = None;
        for (j, p) in s.iter().enumerate() {
            if last.is_none_or(|l| j == s.len() - 1 || (p[0] - l[0]).abs() >= near || (p[1] - l[1]).abs() >= near) {
                points.extend([(p[0] - lo[0]) as f32, (p[1] - lo[1]) as f32]);
                number.push(i as i32);
                last = Some(*p);
            }
        }
    }
    let n = number.len();
    Some(Packed { points: NdTensor::from_data([1, n, 2], points), stroke: NdTensor::from_data([1, n], number) })
}

impl Recognizer {
    /// Reads `<script>.onnx` and `<script>.json` from `folder`.
    pub fn load(folder: impl AsRef<Path>, script: &str) -> Result<Self, Error> {
        let file = |end: &str| {
            let path = folder.as_ref().join(format!("{script}.{end}"));
            std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))
        };
        Self::from_bytes(file("onnx")?, &file("json")?)
    }

    /// The same from memory, for example from `include_bytes!`.
    pub fn from_bytes(onnx: Vec<u8>, json: &[u8]) -> Result<Self, Error> {
        let (model, meta) = (Model::load(onnx)?, serde_json::from_slice::<Meta>(json)?);
        let index = meta.chars.iter().enumerate().map(|(i, c)| (*c, i)).collect();
        let id = |name| model.node_id(name);
        Ok(Self {
            inputs: [id("points")?, id("stroke")?, id("expected")?],
            outputs: [id("scores")?, id("other")?, id("margin")?, id("complete")?],
            pool: Arc::new(ThreadPool::with_num_threads(1)),
            model,
            meta,
            index,
        })
    }

    /// Lets one reading use several processor cores; the default is one.
    pub fn threads(mut self, count: usize) -> Self {
        self.pool = Arc::new(ThreadPool::with_num_threads(count));
        self
    }

    /// The characters the model knows.
    pub fn chars(&self) -> &[char] {
        &self.meta.chars
    }

    fn run(&self, p: Packed, expected: usize) -> Result<[Value; 4], Error> {
        let expected = NdTensor::from_data([1], vec![expected as i32]);
        let inputs = vec![(self.inputs[0], p.points.into()), (self.inputs[1], p.stroke.into()), (self.inputs[2], expected.into())];
        Ok(self.model.run_n(inputs, self.outputs, Some(RunOptions::default().with_thread_pool(Some(self.pool.clone()))))?)
    }

    /// The `count` most probable characters with their probabilities. `only`: choose just from these characters.
    pub fn recognize<S: AsRef<[[f64; 2]]>>(&self, strokes: &[S], count: usize, only: Option<&str>) -> Result<Vec<(char, f64)>, Error> {
        let Some(packed) = pack(strokes) else { return Ok(vec![]) };
        let [scores, ..] = self.run(packed, 0)?;
        let scores: NdTensor<f32, 2> = scores.try_into()?;
        let only: Option<HashSet<char>> = only.map(|s| s.chars().collect());
        let mut found: Vec<(char, f64)> =
            self.meta.chars.iter().zip(scores.iter()).filter(|(c, _)| only.as_ref().is_none_or(|o| o.contains(c))).map(|(c, s)| (*c, *s as f64)).collect();
        found.sort_by(|a, b| b.1.total_cmp(&a.1));
        let Some(top) = found.first().map(|f| f.1) else { return Ok(vec![]) };
        let sum: f64 = found.iter().map(|f| (f.1 - top).exp()).sum();
        found.truncate(count);
        Ok(found.into_iter().map(|(c, s)| (c, (s - top).exp() / sum)).collect())
    }

    /// Is this drawing the expected character, whole and correct?
    /// `strictness`: 1, 2 or 5 = about how many of a hundred right drawings get questioned.
    pub fn check<S: AsRef<[[f64; 2]]>>(&self, strokes: &[S], expected: char, strictness: u8) -> Result<Verdict, Error> {
        let none = Verdict { ok: None, reason: Some(Reason::Unknown), looks_like: None, margin: None, complete: None };
        let limit = self.meta.thresholds.get(&format!("{strictness}%")).ok_or("strictness is 1, 2 or 5")?;
        let Some(&at) = self.index.get(&expected) else { return Ok(none) };
        let Some(packed) = pack(strokes) else { return Ok(Verdict { ok: Some(false), reason: Some(Reason::Empty), ..none }) };
        let [_, other, margin, complete] = self.run(packed, at)?;
        let one = |v: Value| -> Result<f32, Error> { Ok(NdTensor::<f32, 1>::try_from(v)?[[0]]) };
        let other = self.meta.chars[NdTensor::<i32, 1>::try_from(other)?[[0]] as usize];
        let (margin, complete) = (one(margin)?, one(complete)?);
        let least = if limit.strict.get(&expected).is_some_and(|s| s.contains(other)) { 0.0 } else { limit.margin };
        let reason = if (margin as f64) < least {
            Some(Reason::Other)
        } else if (complete as f64) < limit.complete {
            Some(Reason::Incomplete)
        } else {
            None
        };
        let looks_like = (margin < 0.0 || reason == Some(Reason::Other)).then_some(other);
        Ok(Verdict { ok: Some(reason.is_none()), reason, looks_like, margin: Some(margin), complete: Some(complete) })
    }
}
