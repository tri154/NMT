from shared import Config, Loss, Prepocessing, Tester, Trainer, WordTokenizer, BPETokenizer
from transformer import Model
import html
import re
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

def clean_text(cfg, s):
    # return self.clean_text_simple(s, lowercase=self.cfg.lowercase)
    lowercase = cfg.lowercase
    s = str(s)
    s = html.unescape(s)
    s = re.sub(r"<[^>]+>", " ", s)
    # s = "".join(ch for ch in s if not unicodedata.category(ch).startswith("P"))
    if lowercase:
        s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s

def load_data(cfg, src, filter=False):

    src_sents = open(src, "r").readlines()
    res_src = list()

    for s in src_sents:
        s = clean_text(cfg, s)
        res_src.append(s)
    return {"source": res_src}


class CustomDataset(Dataset):

    def __init__(self, cfg, data, tokenizer):
        self.tokenizer = tokenizer

        src  = data["source"]
        self.source = src

    def __len__(self):
        return len(self.source)

    def __getitem__(self, idx):
        return self.source[idx]

    def collate_fn(self, batch):
        # training: pad both src and trg, tokenize both src, trg.
        # otherwise: only pad src, only tokenize src.
        pad = self.tokenizer.pad
        src = list()
        mlen_src = max([len(s) for s in batch])
        for s in batch:
            s = s + [pad] * (mlen_src - len(s))
            src.append(s)
        src_idx = self.tokenizer.token2ids(src)
        src_idx = torch.tensor(src_idx)
        return src_idx

def translate(cfg, model, tokenizer, eval_set, batch_size):
    eval_collate_fn = eval_set.collate_fn
    device = cfg.device

    eval_dataloader = DataLoader(
        eval_set,
        collate_fn=eval_collate_fn,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False
    )

    preds = []

    for idx_batch, batch_src in enumerate(eval_dataloader):
        batch_src = batch_src.to(device)
        with torch.no_grad():
            batch_preds = model(batch_src)
            batch_preds = tokenizer.detokenize(batch_preds.cpu().numpy())
            preds.extend(batch_preds)

    return preds

def run_inference(cfg):
    tokenizer = WordTokenizer(cfg) if cfg.tkn_type == "word" else BPETokenizer(cfg)
    tokenizer.load()
    model = Model(cfg, tokenizer).to(cfg.device)
    model.load_state_dict(torch.load(cfg.save_path, map_location=cfg.device))
    test_src = "data/demo/test.en"
    test_data = load_data(cfg, test_src)

    src = test_data["source"]
    src_tkn = tokenizer.tokenize_with_vocab(src)
    test_data = {"source": src_tkn,
                 "target": None}

    test_dataset = CustomDataset(cfg, test_data, tokenizer)
    preds = translate(cfg, model, tokenizer, test_dataset, cfg.test_batch_size)
    for s, t in zip(src, preds):
        print(s, "-->", t)

if __name__ == "__main__":
    dft = "configs/demo.yaml"
    cfg = Config(dft)
    run_inference(cfg)
