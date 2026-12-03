"""
train_both.py
一个文件完成 Bi-encoder 与 Cross-encoder 的训练。

用法：
    python train_both.py --stage bi
    python train_both.py --stage cross
    python train_both.py --stage both

数据约定（按需改 CONFIG）：
  Bi-encoder   : 至少 query + positive；可选 negative 列（三元组）
  Cross-encoder: query + passage + label
"""
import argparse
import torch
from datasets import load_dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
    CrossEncoder,
    CrossEncoderTrainer,
    CrossEncoderTrainingArguments,
)
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss
from sentence_transformers.evaluation import NanoBEIREvaluator
from sentence_transformers.cross_encoder.evaluation import CrossEncoderNanoBEIREvaluator
from sentence_transformers.base.sampler import BatchSamplers

# ==================== 配置区：只改这里 ====================
CONFIG = {
    # ---- 数据 ----
    "bi_dataset_path": "your_bi_dataset",      # 本地 csv/json 或 HF 数据集名
    "bi_train_split": "train",
    "bi_query_col": "query",
    "bi_positive_col": "positive",
    "bi_negative_col": None,                   # 有三元组则填列名，否则 None

    "cross_dataset_path": "your_cross_dataset",
    "cross_train_split": "train",
    "cross_query_col": "query",
    "cross_passage_col": "passage",
    "cross_label_col": "label",                # 0/1 或连续分数

    # ---- 模型 ----
    "bi_model_name": "distilbert-base-uncased",           # 中文可换 bert-base-chinese
    "cross_model_name": "cross-encoder/ms-marco-MiniLM-L6-v2",

    # ---- 输出 ----
    "bi_output_dir": "./bi_encoder_model",
    "cross_output_dir": "./cross_encoder_model",

    # ---- 超参 ----
    "bi_batch_size": 32,
    "bi_epochs": 3,
    "bi_lr": 2e-5,
    "cross_batch_size": 16,
    "cross_epochs": 3,
    "cross_lr": 2e-5,
}
# =========================================================


def _load(path, split):
    """支持 HF 数据集名，也支持本地 csv / json 文件。"""
    if path.endswith(".csv"):
        return load_dataset("csv", data_files=path, split=split)
    if path.endswith(".json") or path.endswith(".jsonl"):
        return load_dataset("json", data_files=path, split=split)
    return load_dataset(path, split=split)


def _bf16():
    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()


# ---------------------- Bi-encoder ----------------------
def train_bi_encoder():
    cfg = CONFIG
    print("=" * 60)
    print("开始训练 Bi-encoder")
    print("=" * 60)

    dataset = _load(cfg["bi_dataset_path"], cfg["bi_train_split"])

    model = SentenceTransformer(cfg["bi_model_name"])
    loss = MultipleNegativesRankingLoss(model=model)

    # 列名映射：有三元组则 sentence1/2/3，否则 sentence1/2 + in-batch negatives
    if cfg["bi_negative_col"] and cfg["bi_negative_col"] in dataset.column_names:
        dataset = dataset.rename_columns({
            cfg["bi_query_col"]: "sentence1",
            cfg["bi_positive_col"]: "sentence2",
            cfg["bi_negative_col"]: "sentence3",
        })
        print("使用三元组格式（含 hard negative）")
    else:
        dataset = dataset.rename_columns({
            cfg["bi_query_col"]: "sentence1",
            cfg["bi_positive_col"]: "sentence2",
        })
        print("使用正例对格式（in-batch negatives）")

    args = SentenceTransformerTrainingArguments(
        output_dir=cfg["bi_output_dir"],
        num_train_epochs=cfg["bi_epochs"],
        per_device_train_batch_size=cfg["bi_batch_size"],
        learning_rate=cfg["bi_lr"],
        warmup_ratio=0.1,
        logging_steps=50,
        save_strategy="epoch",
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        bf16=_bf16(),
    )

    # 评估器默认在英文检索基准上跑；数据集不匹配时注释掉 evaluator 参数即可
    evaluator = NanoBEIREvaluator()

    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        loss=loss,
        evaluator=evaluator,
    )
    trainer.train()
    model.save_pretrained(cfg["bi_output_dir"])
    print(f"Bi-encoder 已保存至 {cfg['bi_output_dir']}\n")


# ---------------------- Cross-encoder ----------------------
def train_cross_encoder():
    cfg = CONFIG
    print("=" * 60)
    print("开始训练 Cross-encoder")
    print("=" * 60)

    dataset = _load(cfg["cross_dataset_path"], cfg["cross_train_split"])
    dataset = dataset.rename_columns({
        cfg["cross_query_col"]: "sentence1",
        cfg["cross_passage_col"]: "sentence2",
        cfg["cross_label_col"]: "label",
    })

    # 类别不平衡时给正例加权
    labels = dataset["label"]
    n_pos = sum(1 for l in labels if l > 0.5)
    n_neg = len(labels) - n_pos
    pos_weight = torch.tensor(n_neg / max(n_pos, 1)) if n_pos > 0 else torch.tensor(1.0)
    print(f"正例: {n_pos}, 负例: {n_neg}, pos_weight: {pos_weight.item():.2f}")

    model = CrossEncoder(cfg["cross_model_name"], num_labels=1)
    loss = BinaryCrossEntropyLoss(model=model, pos_weight=pos_weight)

    evaluator = CrossEncoderNanoBEIREvaluator()

    args = CrossEncoderTrainingArguments(
        output_dir=cfg["cross_output_dir"],
        num_train_epochs=cfg["cross_epochs"],
        per_device_train_batch_size=cfg["cross_batch_size"],
        learning_rate=cfg["cross_lr"],
        warmup_ratio=0.1,
        logging_steps=50,
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_msmarco_ndcg@10",  # 与 evaluator 指标对应
        greater_is_better=True,
        bf16=_bf16(),
    )

    trainer = CrossEncoderTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        loss=loss,
        evaluator=evaluator,
    )
    trainer.train()
    model.save_pretrained(cfg["cross_output_dir"])
    print(f"Cross-encoder 已保存至 {cfg['cross_output_dir']}\n")


# ---------------------- 入口 ----------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["bi", "cross", "both"],
        default="both",
        help="训练哪个模型：bi / cross / both",
    )
    args = parser.parse_args()

    if args.stage in ("bi", "both"):
        train_bi_encoder()
    if args.stage in ("cross", "both"):
        train_cross_encoder()


if __name__ == "__main__":
    main()
