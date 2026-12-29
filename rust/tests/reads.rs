use hanjink::{Reason, Recognizer};

const QIAN: [&[[f64; 2]]; 3] = [&[[82., 18.], [60., 30.], [34., 38.]], &[[18., 52.], [50., 50.], [88., 47.]], &[[52., 34.], [52., 60.], [51., 92.]]];

#[test]
fn reads_and_checks() {
    let zh = Recognizer::load("../models", "zh").unwrap();
    assert_eq!(zh.recognize(&QIAN, 3, None).unwrap()[0].0, '千');
    assert_eq!(zh.recognize(&QIAN, 3, Some("干王")).unwrap().iter().map(|f| f.0).collect::<String>(), "干王");
    assert_eq!(zh.check(&QIAN, '千', 2).unwrap().ok, Some(true));
    // the same drawing with the strokes in another order, backwards, larger and elsewhere
    let turned: Vec<Vec<[f64; 2]>> = QIAN.iter().rev().map(|s| s.iter().rev().map(|p| [p[0] * 30. + 7000., p[1] * 30. - 900.]).collect()).collect();
    assert_eq!(zh.recognize(&turned, 1, None).unwrap()[0].0, '千');
    let less = zh.check(&QIAN[..2], '千', 2).unwrap();
    assert_eq!((less.ok, less.looks_like), (Some(false), Some('二')));
    assert_eq!(zh.check(&QIAN, '囍', 2).unwrap().reason, Some(Reason::Unknown));
    let nothing: [Vec<[f64; 2]>; 0] = [];
    assert_eq!(zh.check(&nothing, '千', 2).unwrap().reason, Some(Reason::Empty));
    assert!(zh.recognize(&nothing, 10, None).unwrap().is_empty());
}
