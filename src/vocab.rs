//! Raw Unicode character vocabulary with UTF-8 byte fallback (normalizer/src/vocab.py).

use std::collections::HashMap;

pub struct Vocab {
    chars: Vec<char>,
    map: HashMap<char, u32>,
    pub byte0: u32,
    pub first_char: u32,
    pub eos: u32,
}

impl Vocab {
    pub fn new(codepoints: &[i32], byte0: u32, first_char: u32, eos: u32) -> Result<Self, String> {
        let chars: Vec<char> = codepoints
            .iter()
            .map(|&c| char::from_u32(c as u32).ok_or_else(|| format!("vocab: bad code point {c}")))
            .collect::<Result<_, _>>()?;
        let map = chars.iter().enumerate().map(|(i, &c)| (c, first_char + i as u32)).collect();
        Ok(Self { chars, map, byte0, first_char, eos })
    }

    pub fn len(&self) -> usize {
        self.first_char as usize + self.chars.len()
    }

    /// Token ids and, per token, the index of its source character in `text`.
    pub fn encode(&self, text: &[char]) -> (Vec<u32>, Vec<usize>) {
        let mut ids = Vec::with_capacity(text.len());
        let mut offs = Vec::with_capacity(text.len());
        let mut buf = [0u8; 4];
        for (k, &ch) in text.iter().enumerate() {
            match self.map.get(&ch) {
                Some(&id) => {
                    ids.push(id);
                    offs.push(k);
                }
                None => {
                    for &b in ch.encode_utf8(&mut buf).as_bytes() {
                        ids.push(self.byte0 + b as u32);
                        offs.push(k);
                    }
                }
            }
        }
        (ids, offs)
    }

    /// Ids -> text; stops at EOS, byte runs decoded as UTF-8 (lossy), specials dropped.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut out = String::new();
        let mut buf: Vec<u8> = Vec::new();
        for &i in ids {
            if i == self.eos {
                break;
            }
            if i >= self.byte0 && i < self.first_char {
                buf.push((i - self.byte0) as u8);
                continue;
            }
            if !buf.is_empty() {
                out.push_str(&String::from_utf8_lossy(&buf));
                buf.clear();
            }
            if i >= self.first_char {
                if let Some(&c) = self.chars.get((i - self.first_char) as usize) {
                    out.push(c);
                }
            }
        }
        if !buf.is_empty() {
            out.push_str(&String::from_utf8_lossy(&buf));
        }
        out
    }
}
