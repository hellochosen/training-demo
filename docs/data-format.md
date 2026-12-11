# Data format

## Pretrain JSONL

One JSON object per line:

```json
{"text": "Question: ...\nAnswer: ..."}
```

or chat-style (used more in the final 5% anneal / light SFT):

```json
{"messages": [
  {"role": "system", "content": "You are a helpful assistant."},
  {"role": "user", "content": "..."},
  {"role": "assistant", "content": "..."}
]}
```

Optional pre-tokenized:

```json
{"input_ids": [1, 2, 3]}
```

## Recommended mix (S-tier, ZH/EN, simple QA)

| bucket | ratio | notes |
|--------|-------|-------|
| zh_web_filtered | 0.35 | quality / education / toxicity filtered |
| en_web_filtered | 0.35 | same |
| zh_en_synth_qa | 0.15 | synthetic Q→A after critique filter |
| math_code_synth | 0.10 | math + code |
| books_wiki | 0.05 | longer natural text |

During the last 5% of tokens, raise chat/QA style toward ~40%
(`chat_style_ratio_in_last_5pct` in `configs/s.yaml`).

## Packing

`pack: true` concatenates documents with EOS and cuts fixed `seq_len` windows.
Replace `data/sample/train.jsonl` with your sharded corpus paths in the yaml.
