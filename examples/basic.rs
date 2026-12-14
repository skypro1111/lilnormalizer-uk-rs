use lilnormalizer::Normalizer;
fn assert_sync<T: Sync + Send>() {}
fn main() -> Result<(), String> {
    assert_sync::<Normalizer>();
    let path = std::env::args().nth(1).ok_or("usage: readme MODEL")?;
    let nz = Normalizer::from_file(&path)?;
    println!("{}", nz.normalize("Напруга 220 В / 50 Гц."));
    let (out, spans) = nz.analyze("Опитування охопило 5 мешканців.");
    println!("{out}");
    for s in &spans { println!("{}..{} -> {}", s.start, s.end, s.norm); }
    Ok(())
}
