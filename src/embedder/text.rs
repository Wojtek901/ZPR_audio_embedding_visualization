use ndarray::Array2;
use tokenizers::{PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};
use std::path::Path;

const MAX_LENGTH:usize = 77;

pub struct TokenizedText{
    input_id: Array2<i64>,
    attantion_mask: Array2<i64>
}

struct TextPreprocessor{
    tokenizer: Tokenizer,
}

impl TextPreprocessor{
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self>{
        let mut text_tokenizer:Tokenizer = Tokenizer::from_file(path).map_err(|e| anyhow::anyhow!("Error: {e}"))?;
        let text_tokenizer_truncation = TruncationParams{
            max_length: MAX_LENGTH,
        };
        let text_tokenizer_padding = PaddingParams{
            strategy: PaddingStrategy::Fixed(MAX_LENGTH),
        };

        text_tokenizer.with_truncation(Some(text_tokenizer_truncation));
        text_tokenizer.with_padding(Some(text_tokenizer_padding));

        Ok(Self{tokenizer: text_tokenizer})
    }
}

fn encode(text_in: &[u32]){
    let mut text_in_i64: Vec<i64> = text_in.iter().map(|&x| x as i64).collect();

}




