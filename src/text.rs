//! Text helpers of normalizer/src/infer.py: windows, span merge, splice. Text is indexed by
//! Unicode code point (`&[char]`), exactly like Python `str`.

/// Python `str.isspace()`.
pub fn py_isspace(c: char) -> bool {
    matches!(
        c,
        '\t' | '\n' | '\u{0b}' | '\u{0c}' | '\r' | '\u{1c}'..='\u{1f}' | ' ' | '\u{85}' | '\u{a0}'
            | '\u{1680}' | '\u{2000}'..='\u{200a}' | '\u{2028}' | '\u{2029}' | '\u{202f}'
            | '\u{205f}' | '\u{3000}'
    )
}

/// End offsets of the matches of `[.!?…]+["»)\]]*\s+` (Python re.finditer).
fn sentence_cuts(t: &[char]) -> Vec<usize> {
    let n = t.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        if !matches!(t[i], '.' | '!' | '?' | '…') {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < n && matches!(t[j], '.' | '!' | '?' | '…') {
            j += 1;
        }
        while j < n && matches!(t[j], '"' | '»' | ')' | ']') {
            j += 1;
        }
        if j < n && py_isspace(t[j]) {
            while j < n && py_isspace(t[j]) {
                j += 1;
            }
            out.push(j);
        }
        // no match can start inside the run just scanned (it would fail the same way)
        i = j.max(i + 1);
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Window {
    pub start: usize,
    pub end: usize,
    pub core_lo: usize,
    pub core_hi: usize,
}

/// Windows of <= max_len chars whose cores partition [0, len) (infer.plan_windows).
pub fn plan_windows(t: &[char], max_len: usize, overlap: usize) -> Vec<Window> {
    let n = t.len();
    if n <= max_len {
        return vec![Window { start: 0, end: n, core_lo: 0, core_hi: n }];
    }
    let mut cuts = vec![0, n];
    cuts.extend(sentence_cuts(t));
    cuts.sort_unstable();
    cuts.dedup();
    let half = overlap / 2;
    let mut wins = Vec::new();
    let mut a = 0;
    while a < n {
        let fits = cuts.iter().copied().filter(|&c| a < c && c + overlap <= a + max_len).max();
        if let Some(b) = fits {
            wins.push(Window { start: a.saturating_sub(half), end: n.min(b + half), core_lo: a, core_hi: b });
            a = b;
            continue;
        }
        let b = cuts.iter().copied().filter(|&c| c > a).min().unwrap_or(n);
        let (mut pos, mut lo) = (a, a);
        loop {
            let end = (pos + max_len).min(b);
            let hi = if end == b { b } else { end - overlap / 2 };
            wins.push(Window { start: pos, end, core_lo: lo, core_hi: hi });
            if end == b {
                break;
            }
            let mut nxt = end - overlap;
            for k in nxt..(nxt + overlap / 2).min(hi) {
                if py_isspace(t[k]) {
                    nxt = k + 1;
                    break;
                }
            }
            pos = nxt;
            lo = hi;
        }
        a = b;
    }
    wins
}

/// Sort by (start, end) and drop spans overlapping an earlier kept one.
pub fn merge_spans(mut spans: Vec<(usize, usize, String)>) -> Vec<(usize, usize, String)> {
    spans.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
    let mut out: Vec<(usize, usize, String)> = Vec::new();
    for s in spans {
        if let Some(last) = out.last() {
            if s.0 < last.1 {
                continue;
            }
        }
        out.push(s);
    }
    out
}

/// Replace non-overlapping [s, e) spans (sorted by start) with their norm.
pub fn splice(t: &[char], spans: &[(usize, usize, String)]) -> String {
    let mut out = String::with_capacity(t.len() * 2);
    let mut pos = 0;
    for (s, e, norm) in spans {
        out.extend(&t[pos..*s]);
        out.push_str(norm);
        pos = *e;
    }
    out.extend(&t[pos..]);
    out
}
