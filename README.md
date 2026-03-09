# GenerativeModel

最小实现：`DDPM` vs `Flow Matching` 的 2D 轨迹预测对比（纯 `numpy`，无需深度学习框架）。

## 文件结构

- `common.py`: 合成轨迹数据、一步样本转换、`ADE/FDE/MSE` 指标、Adam 优化器
- `ddpm/min_ddpm.py`: 条件 DDPM（噪声预测）训练 + 反向采样
- `flowmatch/min_flowmatch.py`: 条件 Flow Matching 训练 + Euler 采样
- `compare.py`: 统一训练、评估和结果对比入口

## 运行

```bash
python3 compare.py
```

常用参数：

```bash
python3 compare.py \
  --num-trajectories 800 \
  --horizon 25 \
  --ddpm-steps 5000 \
  --flow-steps 5000 \
  --plot
```

输出会给出：

- `ADE`: 全轨迹平均位移误差
- `FDE`: 末点位移误差
- `MSE`: 均方误差
- `TrainLoss` / `TrainTime(s)`: 训练收敛和耗时参考
