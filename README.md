# jina-wrapper

Mirror of these Hugging Face models, with safetensors weights only:

- `_jina-reranker-v3/`: https://huggingface.co/jinaai/jina-reranker-v3
- `jina-embeddings-v3/`: https://huggingface.co/jinaai/jina-embeddings-v3
- `xlm-roberta-flash-implementation/`: https://huggingface.co/jinaai/xlm-roberta-flash-implementation (code only)
- `roberta-base/`: https://huggingface.co/FacebookAI/roberta-base

Each folder keeps its original model card and license.

## Rebuild the weights first

GitHub does not accept files over 100 MB, so these weights are stored as pieces, in folders named after the original file. No Git LFS is needed.

- `_jina-reranker-v3/model.safetensors` (1,193,708,120 bytes when joined)
- `jina-embeddings-v3/model.safetensors` (1,144,685,320 bytes when joined)
- `roberta-base/model.safetensors` (498,818,054 bytes when joined)

After cloning, run:

```bash
sh rebuild.sh
```

It joins the pieces, checks them against `SHA256SUMS`, and puts each file where the model expects it.

To rebuild only one, pass its path, for example `sh rebuild.sh roberta-base/model.safetensors`.
