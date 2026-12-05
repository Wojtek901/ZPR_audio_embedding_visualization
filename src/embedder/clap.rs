use hf_hub::HFClient;
use ort::{value::Tensor, session::Session};
use tokenizers::Tokenizer;
use crate::embedder::*;
use crate::embedder::text::*;
use anyhow::Result;
use std::sync::Mutex;

struct ClapEmbedder{
    clap_variant: ClapVariant,
    text_session: Mutex<Session>,
    audio_session: Mutex<Session>,
    text_preprocessor: TextPreprocessor,
}

impl ClapEmbedder{
    pub async fn load(variant: ClapVariant) -> Result<Self>{
        let hf_client = HFClient::new()?;
        let repo_data = variant.hf_repo();
        let repo = hf_client.model(repo_data.0, repo_data.1);
        let repo_path_buff = repo.download_file().filename("temp/hf_repository").send().await?;

        let text_session = Session::builder(repo_path_buff)?.commit_from_file("onnx/text_model.onnx")?;
        let audio_session = Session::builder(repo_path_buff)?.commit_from_file("onnx/audio_model.onnx")?;

        let text_session_mutex = Mutex::new(text_session);
        let audio_session_mutex = Mutex::new(audio_session);

        let tokenizer = Tokenizer::from_file("{repo_path_buff}/tokenizer.json").map_err(|e| anyhow::anyhow!("Error {e}"))?;
        let text_preprocessor = TextPreprocessor::from_tokenizer(tokenizer)?;

        Ok(ClapEmbedder{
            clap_variant: variant,
            text_session: text_session_mutex,
            audio_session: audio_session_mutex,
            text_preprocessor: text_preprocessor,
        })
    }
}

impl EmbeddingModel for ClapEmbedder{
    fn name(&self) -> &str{
        self.clap_variant.hf_repo().0
    }

    fn dim(&self) -> usize{
        512
    }

    fn embed_text(&self, text: &str) -> Result<Embedding>{
        let tokenized_text = self.text_preprocessor.encode(text)?.input_ids;
        let tokenized_text_wrapped = Tensor::from_array(tokenized_text)?;

        self.text_session.lock();
        let session_output = self.text_session.into_inner()?.run(tokenized_text_wrapped)?;
        let embedded_text = session_output[0].try_extract_array::<f32>()?.iter().copied().collect();
        Ok(l2_normalize(embedded_text))
    }

    fn embed_audio(&self, audio_bytes: &[u8]) -> Result<Embedding>{
        todo!("Audio preprocessing to be done")
    }
}










