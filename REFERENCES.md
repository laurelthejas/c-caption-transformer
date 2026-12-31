# References

The code, documentation and datasets in this repository are covered by the MIT license in [LICENSE](LICENSE). The
libraries below are installed separately, are not stored in this repository, and keep their own licenses. The papers at
the end describe the published methods this repo builds on.

## Datasets

All three datasets are original work, written by the repo's own scripts: `make_c_dataset.py` for version 1, and
`v2/make_c_dataset.py` and `v3/make_c_dataset.py` for versions 2 and 3. No outside code, text or datasets are included.
All three models were trained only on these datasets. The datasets and their test files are also on
[Hugging Face](https://huggingface.co/datasets/laurelthejas/c-caption-dataset), under the same MIT license.

## Libraries and tools

PyTorch, NumPy, matplotlib, Streamlit, safetensors, tokenizers and huggingface_hub keep their own licenses.

The dataset scripts, the notebooks and the app build and run C programs with gcc, or another C compiler found on the
computer. The compiler is a separate program and is not part of this repository.

## Papers

- Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser and Illia
  Polosukhin. [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762). NeurIPS 2017. The attention mechanism
  and the transformer block used here.
- Alec Radford, Karthik Narasimhan, Tim Salimans and Ilya Sutskever.
  [*Improving Language Understanding by Generative Pre-Training*](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf).
  OpenAI, 2018. The GPT design of training a transformer to predict the next token.
- Ilya Loshchilov and Frank Hutter. [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101).
  ICLR 2019. AdamW, the optimizer used in training.
- Jimmy Lei Ba, Jamie Ryan Kiros and Geoffrey E. Hinton. [*Layer Normalization*](https://arxiv.org/abs/1607.06450).
  arXiv:1607.06450, 2016. LayerNorm, used before each layer.
- Dan Hendrycks and Kevin Gimpel. [*Gaussian Error Linear Units (GELUs)*](https://arxiv.org/abs/1606.08415).
  arXiv:1606.08415, 2016. GELU, used in the feed-forward layers.
- Rico Sennrich, Barry Haddow and Alexandra Birch.
  [*Neural Machine Translation of Rare Words with Subword Units*](https://arxiv.org/abs/1508.07909). ACL 2016.
  Byte-pair encoding, which version 3 uses to learn its sub-words.
- Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning and Chelsea Finn.
  [*Direct Preference Optimization: Your Language Model is Secretly a Reward Model*](https://arxiv.org/abs/2305.18290).
  NeurIPS 2023. DPO, the method used in `v3/learn_from_ratings.py` to learn from ratings saved in the app.

## Further reading

- [nanoGPT](https://github.com/karpathy/nanoGPT) by Andrej Karpathy, a well-known compact GPT.
