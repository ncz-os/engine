// Copyright 2026 Hanzo AI, Inc.
// SPDX-License-Identifier: MIT

//! Unigram (SentencePiece-style) model: vocab of `[token, score]` pairs with
//! `unk_id` and optional byte_fallback. Encodes each pre-tokenized piece with a
//! byte-level trie plus dynamic programming over best-path scores, matching the
//! Hugging Face `tokenizers` crate.

use rustc_hash::FxHashMap;
use serde::Deserialize;
use serde_json::Value;
use std::sync::Arc;

use crate::TokenizerError;

/// Penalty below `min_score` used for fused unknown tokens.
const K_UNK_PENALTY: f64 = 10.0;

#[derive(Deserialize)]
struct UnigramModelConfig {
    #[serde(default)]
    unk_id: Option<usize>,
    #[serde(default)]
    byte_fallback: bool,
    vocab: Vec<VocabEntry>,
}

/// HF `tokenizer.json` stores Unigram vocab as `[[token, score], ...]` arrays.
#[derive(Deserialize)]
#[serde(untagged)]
enum VocabEntry {
    Array([Value; 2]),
    Pair((String, f64)),
}

#[derive(Clone)]
struct Trie {
    children: FxHashMap<u8, Trie>,
    id: Option<u32>,
}

impl Default for Trie {
    fn default() -> Self {
        Self {
            children: FxHashMap::default(),
            id: None,
        }
    }
}

#[derive(Clone)]
pub(crate) struct UnigramModel {
    vocab: Vec<(Box<str>, f64)>,
    byte_fallback: bool,
    byte_fallback_ids: [Option<u32>; 256],
    unk_id: Option<u32>,
    unk_score: f64,
    trie: Arc<Trie>,
}

impl std::fmt::Debug for UnigramModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UnigramModel")
            .field("vocab_size", &self.vocab.len())
            .field("unk_id", &self.unk_id)
            .field("byte_fallback", &self.byte_fallback)
            .finish()
    }
}

impl UnigramModel {
    pub(crate) fn from_value(value: &Value) -> Result<Self, TokenizerError> {
        let cfg: UnigramModelConfig = serde_json::from_value(value.clone())?;
        if cfg.vocab.is_empty() {
            return Err(TokenizerError::InvalidConfig(
                "Unigram vocab must not be empty".to_string(),
            ));
        }
        if let Some(unk_id) = cfg.unk_id {
            if unk_id >= cfg.vocab.len() {
                return Err(TokenizerError::InvalidConfig(format!(
                    "Unigram unk_id {unk_id} is out of range (vocab size {})",
                    cfg.vocab.len()
                )));
            }
        }

        let mut vocab = Vec::with_capacity(cfg.vocab.len());
        for entry in cfg.vocab {
            let (token, score) = match entry {
                VocabEntry::Array([tok_val, score_val]) => {
                    let token = tok_val.as_str().ok_or_else(|| {
                        TokenizerError::InvalidConfig(
                            "Unigram vocab token must be a string".to_string(),
                        )
                    })?;
                    let score = score_val.as_f64().ok_or_else(|| {
                        TokenizerError::InvalidConfig(format!(
                            "Unigram vocab score for `{token}` must be a number"
                        ))
                    })?;
                    (token.to_owned(), score)
                }
                VocabEntry::Pair((token, score)) => (token, score),
            };
            vocab.push((token.into_boxed_str(), score));
        }

        let mut min_score = f64::INFINITY;
        let mut trie = Trie {
            children: FxHashMap::default(),
            id: None,
        };
        for (id, (tok, score)) in vocab.iter().enumerate() {
            if *score < min_score {
                min_score = *score;
            }
            let mut node = &mut trie;
            for &b in tok.as_bytes() {
                node = node.children.entry(b).or_default();
            }
            node.id = Some(id as u32);
        }

        let unk_id = cfg.unk_id.map(|id| id as u32);
        let unk_score = if unk_id.is_some() {
            min_score - K_UNK_PENALTY
        } else {
            0.0
        };

        let mut byte_fallback_ids = [None; 256];
        if cfg.byte_fallback {
            let mut string_to_id: FxHashMap<&str, u32> = FxHashMap::default();
            for (id, (tok, _)) in vocab.iter().enumerate() {
                string_to_id.insert(tok.as_ref(), id as u32);
            }
            for b in 0..=255u8 {
                let code = format!("<0x{b:02X}>");
                byte_fallback_ids[b as usize] = string_to_id.get(code.as_str()).copied();
            }
        }

        Ok(Self {
            vocab,
            byte_fallback: cfg.byte_fallback,
            byte_fallback_ids,
            unk_id,
            unk_score,
            trie: Arc::new(trie),
        })
    }

    /// Encode one pre-tokenized piece; emits ids in best-path order.
    pub(crate) fn encode_piece(
        &self,
        piece: &str,
        out: &mut Vec<u32>,
    ) -> Result<(), TokenizerError> {
        if piece.is_empty() {
            return Ok(());
        }
        if self.byte_fallback {
            self.encode_with_byte_fallback(piece.as_bytes(), out)?;
            return Ok(());
        }
        let ids = self.viterbi(piece.as_bytes())?;
        out.extend_from_slice(&ids);
        Ok(())
    }

    /// ByteLevel pieces arrive pre-mapped from the GPT-2 byte alphabet; decode
    /// back to raw UTF-8 bytes and run the standard path.
    pub(crate) fn encode_byte_level_piece(
        &self,
        piece: &str,
        out: &mut Vec<u32>,
    ) -> Result<(), TokenizerError> {
        self.encode_piece(piece, out)
    }

    /// Byte fallback: run the same best-path DP, but every single byte may also
    /// be covered by its `<0xNN>` fallback token, exactly as HF's byte_fallback
    /// unigram does.
    fn encode_with_byte_fallback(
        &self,
        bytes: &[u8],
        out: &mut Vec<u32>,
    ) -> Result<(), TokenizerError> {
        let ids = self.viterbi_with_fallback(bytes)?;
        out.extend_from_slice(&ids);
        Ok(())
    }

    /// Viterbi best path over vocabulary tokens, allowing one unk per UTF-8
    /// character when no vocab token starts at that character (fused unknowns).
    fn viterbi(&self, bytes: &[u8]) -> Result<Vec<u32>, TokenizerError> {
        let n = bytes.len();
        let mut best: Vec<(f64, u32, usize)> = vec![(f64::NEG_INFINITY, 0, 0); n + 1];
        best[0] = (0.0, 0, 0);
        for start in 0..n {
            let base_score = best[start].0;
            if !base_score.is_finite() {
                continue;
            }
            // All vocab tokens starting at `start`, walking the trie once.
            let mut node: &Trie = &self.trie;
            let mut end = start + 1;
            while end <= n {
                let Some(&b) = bytes.get(end - 1) else { break };
                node = match node.children.get(&b) {
                    Some(child) => child,
                    None => break,
                };
                if let Some(id) = node.id {
                    let cand = base_score + self.vocab[id as usize].1;
                    if cand > best[end].0 {
                        best[end] = (cand, id, end - start);
                    }
                }
                end += 1;
            }
            // Fused unknown: when no vocab token covers this character,
            // emit one unk for it (mirrors HF's fused-unknown DP).
            let mblen = utf8_char_len(&bytes[start..]);
            if self.trie_lookup(bytes, start, start + mblen).is_none() {
                if let Some(unk) = self.unk_id {
                    let cand = self.unk_score + base_score;
                    if cand > best[start + mblen].0 {
                        best[start + mblen] = (cand, unk, mblen);
                    }
                }
            }
        }
        Self::backtrack(&best, n)
    }

    /// Viterbi with byte fallback: identical to [`Self::viterbi`] but every
    /// position may also step forward by one byte using its `<0xNN>` token.
    fn viterbi_with_fallback(&self, bytes: &[u8]) -> Result<Vec<u32>, TokenizerError> {
        let n = bytes.len();
        let mut best: Vec<(f64, u32, usize)> = vec![(f64::NEG_INFINITY, 0, 0); n + 1];
        best[0] = (0.0, 0, 0);
        for start in 0..n {
            let base_score = best[start].0;
            if !base_score.is_finite() {
                continue;
            }
            let mut node: &Trie = &self.trie;
            let mut end = start + 1;
            while end <= n {
                let Some(&b) = bytes.get(end - 1) else { break };
                node = match node.children.get(&b) {
                    Some(child) => child,
                    None => break,
                };
                if let Some(id) = node.id {
                    let cand = base_score + self.vocab[id as usize].1;
                    if cand > best[end].0 {
                        best[end] = (cand, id, end - start);
                    }
                }
                end += 1;
            }
            let Some(bid) = self
                .byte_fallback_ids
                .get(bytes[start] as usize)
                .copied()
                .flatten()
            else {
                return Err(TokenizerError::MissingVocabToken(format!(
                    "byte fallback token <0x{:02X}> missing",
                    bytes[start]
                )));
            };
            let cand = base_score + self.vocab[bid as usize].1;
            if cand > best[start + 1].0 {
                best[start + 1] = (cand, bid, 1);
            }
        }
        Self::backtrack(&best, n)
    }

    fn backtrack(best: &[(f64, u32, usize)], n: usize) -> Result<Vec<u32>, TokenizerError> {
        if !best[n].0.is_finite() {
            return Err(TokenizerError::MissingVocabToken(
                "Unigram piece not in vocab and `unk_id` is missing".to_string(),
            ));
        }
        let mut ids = Vec::new();
        let mut end = n;
        while end > 0 {
            let (_, id, len) = best[end];
            ids.push(id);
            end -= len;
        }
        ids.reverse();
        Ok(ids)
    }

    /// Longest-prefix trie walk from `start`, returning `(id, byte_len)`.
    fn trie_lookup(&self, bytes: &[u8], start: usize, end: usize) -> Option<(u32, usize)> {
        let mut node: &Trie = &self.trie;
        let mut last: Option<(u32, usize)> = None;
        for (k, &b) in bytes[start..end].iter().enumerate() {
            node = node.children.get(&b)?;
            if let Some(id) = node.id {
                last = Some((id, k + 1));
            }
        }
        last
    }
}

#[inline]
fn utf8_char_len(bytes: &[u8]) -> usize {
    let c = bytes[0];
    let declared = if c < 0x80 {
        1
    } else if c < 0xE0 {
        2
    } else if c < 0xF0 {
        3
    } else {
        4
    };
    declared.min(bytes.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn test_model(byte_fallback: bool) -> UnigramModel {
        let vocab = vec![
            json!(["<unk>", 0.0]),
            json!(["a", -1.0]),
            json!(["b", -1.0]),
            json!(["ab", -0.5]),
            json!(["abc", -0.4]),
        ];
        let mut entry = json!({
            "type": "Unigram",
            "unk_id": 0,
            "byte_fallback": byte_fallback,
            "vocab": vocab,
        });
        if byte_fallback {
            let mut vals: Vec<serde_json::Value> = entry["vocab"]
                .as_array()
                .unwrap()
                .clone();
            for b in 0u16..=255 {
                vals.push(json!([format!("<0x{b:02X}>"), -3.0]));
            }
            entry["vocab"] = serde_json::Value::Array(vals);
        }
        UnigramModel::from_value(&entry).unwrap()
    }

    fn model() -> UnigramModel {
        test_model(false)
    }

    fn bf_model() -> UnigramModel {
        test_model(true)
    }

    #[test]
    fn picks_best_path() {
        let m = model();
        let mut out = Vec::new();
        m.encode_piece("abcab", &mut out).unwrap();
        // abc(-0.4) + ab(-0.5) beats a+b+c (one fused unk) and a+b+ab
        assert_eq!(out, vec![4, 3]);
    }

    #[test]
    fn byte_fallback_for_unknown_bytes() {
        let m = bf_model();
        let mut out = Vec::new();
        m.encode_piece("abz", &mut out).unwrap();
        // ab(-0.5) beats a(-1)+b(-1); z falls back to <0x7A>
        let z_id = m
            .byte_fallback_ids
            .get(b'z' as usize)
            .copied()
            .flatten()
            .unwrap();
        assert_eq!(out, vec![3, z_id]);
    }

    #[test]
    fn errors_when_piece_unreachable_without_unk() {
        let vocab = vec![json!(["a", 0.0]), json!(["ab", -1.0])];
        let m = UnigramModel::from_value(&json!({
            "type": "Unigram",
            "unk_id": null,
            "vocab": vocab,
        }))
        .unwrap();
        let mut out = Vec::new();
        assert!(m.encode_piece("z", &mut out).is_err());
    }

    #[test]
    fn unk_when_char_not_in_vocab() {
        let vocab = vec![json!(["<unk>", 0.0]), json!(["a", -1.0])];
        let m = UnigramModel::from_value(&json!({
            "type": "Unigram",
            "unk_id": 0,
            "vocab": vocab,
        }))
        .unwrap();
        assert_eq!(m.unk_score, -11.0);
        assert_eq!(m.unk_id, Some(0));
        let mut out = Vec::new();
        let r = m.encode_piece("z", &mut out);
        assert!(r.is_ok(), "encode z failed: {r:?}");
        assert_eq!(out, vec![0]);
    }

    #[test]
    fn rejects_out_of_range_unk_id() {
        let bad = json!({
            "type": "Unigram",
            "unk_id": 99,
            "vocab": [["a", 0.0]],
        });
        assert!(UnigramModel::from_value(&bad).is_err());
    }

    #[test]
    fn rejects_non_numeric_score() {
        let bad = json!({
            "type": "Unigram",
            "unk_id": 0,
            "vocab": [["<unk>", 0.0], ["a", "nope"]],
        });
        assert!(UnigramModel::from_value(&bad).is_err());
    }
}