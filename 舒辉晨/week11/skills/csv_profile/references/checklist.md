# CSV 体检检查项与参考代码

## 检查项（按优先级）

| 项 | 怎么查 | 报告里写什么 |
|---|---|---|
| 规模 | `df.shape` | 行 × 列 |
| 类型 | `df.dtypes` | 每列类型（object 要指出像数字还是像日期） |
| 缺失 | `df.isna().sum()` | 列名、行数、占比（>0 才列） |
| 完全重复 | `df.duplicated().sum()` + 主键列 `duplicated(keep=False)` | 重复行数 + 重复的 id |
| 口径核对 | 如 `amount ≈ quantity * unit_price`，容差 0.01 | 不符行数 + 单号 + 差额 |
| 异常值 | 数值列用 IQR：`< Q1-1.5IQR` 或 `> Q3+1.5IQR` | 行号 + 值 + 偏离倍数 |
| 枚举列 | `df[col].value_counts()` | 取值个数；出现拼写不一致要指出 |

## 参考代码（pandas 不可用时退回 csv 标准库）

```python
import pandas as pd
df = pd.read_csv("data/sales_2026q1.csv", encoding="utf-8-sig")
print("shape:", df.shape)
print("dtypes:\n", df.dtypes)
print("missing:\n", df.isna().sum()[lambda s: s > 0])
print("dup rows:", df.duplicated().sum())
# 口径核对：金额 = 数量 * 单价
calc = df["quantity"] * df["unit_price"]
bad = df[(calc - df["amount"]).abs() > 0.01]
print("amount mismatch:", len(bad))
print(bad[["order_id", "quantity", "unit_price", "amount"]].assign(calc=calc[bad.index]))
# 异常值：IQR
for col in df.select_dtypes("number").columns:
    q1, q3 = df[col].quantile([0.25, 0.75]); iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    out = df[(df[col] < lo) | (df[col] > hi)]
    if len(out):
        print(f"outliers {col}:", out["order_id"].tolist(), out[col].tolist())
```

## 常见坑

- 文件带 BOM：用 `encoding="utf-8-sig"`，否则第一列列名前面多一个不可见字符，按列名取会 KeyError。
- 金额列带千分位或货币符号：先 `str.replace(",", "").astype(float)`，别直接 `astype(float)`。
- `quantity` 出现负数通常是退货行，不要当脏数据直接删，报告里写「负数 n 行，疑似退货，需确认」。
- 单价缺失时口径核对要跳过该行（`dropna`），不要把 NaN 当「不符」。
- 不要假设主键列叫 `id`：先 `print(df.columns.tolist())`，单号列可能是 `order_id` / `编号`；
  猜错列名会让「重复检测」静默变成「未检测」，报告里必须写清实际用的列名。
