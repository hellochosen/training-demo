# Tokenizer

For real training, replace this directory with the Hunyuan tokenizer (from
[Tencent-Hunyuan-Large](https://github.com/Tencent-Hunyuan/Tencent-Hunyuan-Large)
`models/` or the Hugging Face release), or any HF-compatible tokenizer with a
large bilingual vocab (~128K).

Smoke tests will automatically fall back to a tiny byte-level BPE if
`tokenizer.json` is missing. Do **not** use the fallback for the 40B-token run.
