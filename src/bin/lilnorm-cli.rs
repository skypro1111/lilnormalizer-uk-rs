//! lilnorm-cli: normalize text with a lilnormalizer-uk .safetensors model.
//!
//!   lilnorm-cli -m MODEL "Зустріч о 10:30."                     one text -> stdout
//!   lilnorm-cli -m MODEL --jsonl in.jsonl -o out.jsonl [-j N]   {"text":..} per line ->
//!                                                               {"out":..,"spans":[[s,e,norm],..]}
//!   lilnorm-cli -m MODEL --trace "text"                         intermediate tensors (JSON)
//!   lilnorm-cli -m MODEL --bench in.jsonl [--n 300] [--profile]  1-thread latency (p50/p95/mean), stage split

#![forbid(unsafe_code)]

use std::io::{BufRead, Write};
use std::time::Instant;

use lilnormalizer::json::{self, quote};
use lilnormalizer::{Normalizer, Span};

fn spans_json(sp: &[Span]) -> String {
    let v: Vec<String> = sp.iter().map(|s| format!("[{},{},{}]", s.start, s.end, quote(&s.norm))).collect();
    format!("[{}]", v.join(","))
}

fn floats(v: &[f32]) -> String {
    let s: Vec<String> = v.iter().map(|x| format!("{x:e}")).collect();
    format!("[{}]", s.join(","))
}

fn read_texts(path: &str) -> Result<Vec<String>, String> {
    let f = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let mut out = Vec::new();
    for line in std::io::BufReader::new(f).lines() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let j = json::parse(&line)?;
        out.push(j.get("text").and_then(|t| t.as_str()).ok_or("jsonl: missing \"text\"")?.to_string());
    }
    Ok(out)
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut model = None;
    let (mut jsonl, mut out, mut trace, mut bench, mut text) = (None, None, None, None, None);
    let (mut threads, mut n_bench, mut profile) = (1usize, 300usize, false);
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let mut val = || {
            i += 1;
            args.get(i).cloned().ok_or(format!("missing value for {a}"))
        };
        match a {
            "-m" | "--model" => model = Some(val()?),
            "--jsonl" => jsonl = Some(val()?),
            "-o" | "--out" => out = Some(val()?),
            "-j" | "--threads" => threads = val()?.parse().map_err(|_| "bad --threads")?,
            "--trace" => trace = Some(val()?),
            "--bench" => bench = Some(val()?),
            "--n" => n_bench = val()?.parse().map_err(|_| "bad --n")?,
            "--profile" => profile = true,
            _ => text = Some(args[i].clone()),
        }
        i += 1;
    }
    let t0 = Instant::now();
    let nz = Normalizer::from_file(model.ok_or("missing -m MODEL")?)?;
    eprintln!("loaded ({}) in {:.0} ms", nz.quant, t0.elapsed().as_secs_f64() * 1e3);

    if let Some(t) = trace {
        let (o, sp, tr) = nz.trace(&t);
        let spans: Vec<String> = tr
            .spans
            .iter()
            .map(|s| {
                format!(
                    "{{\"ts\":{},\"te\":{},\"feats\":{},\"cls_p\":{},\"dists\":{},\"prefix\":{},\"mem\":{},\"first_logits\":{},\"tokens\":{:?}}}",
                    s.ts, s.te, floats(&s.feats), floats(&s.cls_p), floats(&s.dists), floats(&s.prefix),
                    floats(&s.mem), floats(&s.first_logits), s.tokens
                )
            })
            .collect();
        println!(
            "{{\"out\":{},\"spans\":{},\"ids\":{:?},\"tags\":{:?},\"hidden\":{},\"emissions\":{},\"trace_spans\":[{}]}}",
            quote(&o), spans_json(&sp), tr.ids, tr.tags, floats(&tr.hidden), floats(&tr.emissions), spans.join(",")
        );
        return Ok(());
    }
    if let Some(p) = bench {
        let texts = read_texts(&p)?;
        let texts = &texts[..texts.len().min(n_bench)];
        for t in texts.iter().take(20) {
            nz.normalize(t);
        }
        let mut lat: Vec<f64> = texts
            .iter()
            .map(|t| {
                let s = Instant::now();
                nz.normalize(t);
                s.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        if profile {
            let mut p = lilnormalizer::Prof::default();
            for t in texts {
                p.add(&nz.profile(t));
            }
            let pct = |x: f64| 100.0 * x / p.total;
            println!(
                "PROFILE total={:.0}ms encode={:.1}% viterbi={:.1}% heads={:.1}% memory={:.1}% decode={:.1}% other={:.1}% | tokens={} spans={} decode_steps={}",
                p.total * 1e3, pct(p.encode), pct(p.viterbi), pct(p.heads), pct(p.memory), pct(p.decode),
                pct(p.total - p.encode - p.viterbi - p.heads - p.memory - p.decode), p.tokens, p.spans, p.steps
            );
        }
        let mean = lat.iter().sum::<f64>() / lat.len() as f64;
        lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "BENCH n={} mean_ms={:.2} p50_ms={:.2} p95_ms={:.2}",
            lat.len(), mean, lat[lat.len() / 2], lat[lat.len() * 95 / 100]
        );
        return Ok(());
    }
    if let Some(p) = jsonl {
        let texts = read_texts(&p)?;
        let t1 = Instant::now();
        // dynamic work queue: each thread takes the next unprocessed text
        let next = std::sync::atomic::AtomicUsize::new(0);
        let res: Vec<std::sync::Mutex<String>> = texts.iter().map(|_| std::sync::Mutex::new(String::new())).collect();
        std::thread::scope(|s| {
            for _ in 0..threads.max(1) {
                let (nz, next, res, texts) = (&nz, &next, &res, &texts);
                s.spawn(move || loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if k >= texts.len() {
                        break;
                    }
                    let (o, sp) = nz.analyze(&texts[k]);
                    *res[k].lock().unwrap() = format!("{{\"out\":{},\"spans\":{}}}", quote(&o), spans_json(&sp));
                });
            }
        });
        let res: Vec<String> = res.into_iter().map(|m| m.into_inner().unwrap()).collect();
        eprintln!("normalized {} texts in {:.1} s ({} threads)", texts.len(), t1.elapsed().as_secs_f64(), threads);
        let path = out.ok_or("--jsonl needs -o OUT")?;
        let mut f = std::io::BufWriter::new(std::fs::File::create(&path).map_err(|e| e.to_string())?);
        for r in res {
            writeln!(f, "{r}").map_err(|e| e.to_string())?;
        }
        return Ok(());
    }
    let t = text.ok_or("nothing to do: give a text, --jsonl, --trace or --bench")?;
    println!("{}", nz.normalize(&t));
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
