# PyTorch 多变量时序回归

本项目使用 117 个历史特征预测单一连续目标。保留实验来源于区域 COVID-19 指标数据，作品集版本将数据校验、确定性划分、模型、训练、评估和预测拆分为独立模块。

## 可复核结果

- 当前保留 checkpoint：MSE `1.930`、RMSE `1.389`、MAE `1.038`
- 三份保留 TensorBoard 运行日志中的历史最佳验证 MSE：`1.498`

两项结果分别陈述，因为无法证明当前 checkpoint 就来自历史最佳运行。

## 实际模型

```text
117 → 16 → 8 → 4 → 1
```

共四个线性层，隐藏层使用 ReLU，训练使用带 0.9 动量的 SGD 和 MSE 损失。仓库以实际代码和保留产物为准，不沿用无法验证的“五层网络、Adam、相关性筛选”等简历表述。

## 快速使用

```bash
python -m pip install -e .
timeseries-regression inspect
timeseries-regression train --train-csv /path/to/train.csv --config configs/mlp.json
python -m unittest discover -s tests -v
```

原始数据、checkpoint 和预测文件不会上传。完整命令、实验限制和结果证据见英文主 README。
