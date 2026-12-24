use misaki_rs::{Language, G2P};

fn main() {
    let g2p = G2P::new(Language::EnglishUS);
    let (phonemes, tokens) = g2p.g2p("Elrond").unwrap();
    println!("Phonemes: {}", phonemes);
    println!("Tokens: {:?}", tokens);
}
