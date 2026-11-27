# LightGBM 调参记录

金融面板数据的信噪比低，模型越复杂越容易记住噪声。本次调参的主线是**逐步降低模型复杂度 + 加强正则**，共四组配置。

## 参数演进

| 参数 | #1 基线 | #2 | #3 | #4 最终采用 |
|---|---|---|---|---|
| `num_leaves` | 63 | 31 | 15 | **15** |
| `max_depth` | 8 | 6 | 4 | **4** |
| `min_data_in_leaf` | 100 | 200 | 500 | **500** |
| `learning_rate` | 0.02 | 0.01 | 0.02 | **0.02** |
| `feature_fraction` | 0.8 | 0.7 | 0.6 | **0.6** |
| `bagging_fraction` | 0.7 | 0.7 | 0.6 | **0.6** |
| `lambda_l1` | 0.1 | 0.5 | 1.0 | **1.0** |
| `lambda_l2` | 0.2 | 0.5 | 1.0 | **1.0** |
| `num_boost_round` | — | 800（早停 50） | — | 500（早停 30） |

## 设计逻辑

1. **压缩树容量**：`num_leaves` 从 63 降到 15、`max_depth` 从 8 降到 4，限制单棵树的拟合能力
2. **提高叶子样本下限**：`min_data_in_leaf` 从 100 提到 500，避免在稀疏样本上切分
3. **加强 L1/L2 正则**：从 0.1/0.2 提到 1.0/1.0，抑制特征权重膨胀
4. **降低列采样与行采样**：`feature_fraction` / `bagging_fraction` 降到 0.6，增加随机性

## 最终配置

```python
params = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'num_leaves': 15,
    'learning_rate': 0.02,
    'max_depth': 4,
    'min_data_in_leaf': 500,
    'lambda_l1': 1.0,
    'lambda_l2': 1.0,
    'feature_fraction': 0.6,
    'bagging_fraction': 0.6,
    'bagging_freq': 5,
    'verbosity': -1,
    'seed': 42
}
```

训练轮数 500，早停 30 轮。

## 验证方式

调参效果通过两条链路检验，而非单一验证集分数：

- **Purged Walk-Forward 交叉验证**（`purge_months=12`）：剔除训练集与验证集之间 12 个月的标签重叠窗口，避免前视泄漏
- **样本外 Rank IC 与 ICIR**：在 2020–2025 测试期逐月计算截面秩相关系数，关注方向一致性与稳定性，而非单纯 RMSE

> 原始记录见 [`tuning_raw.txt`](./tuning_raw.txt)。
