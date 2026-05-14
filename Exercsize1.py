from transformers import AutoModel
model = AutoModel.from_pretrained("mradermacher/meta-translation-chinese-english-model-GGUF", dtype="auto")