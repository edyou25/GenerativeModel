# GenerativeModel

最小实现：`DDPM` vs `Flow Matching` 的 2D 轨迹预测对比，基于 `PyTorch` 训练。

现在默认流程已经改成：

- 轨迹数据只生成一次，并缓存到磁盘
- 后续直接加载同一份数据，不再每次重生成
- 默认比较模式是 `teacher`：
  每一步都用真实历史做下一步预测，优先追求较高的一步预测精度
- 自动搜索共享训练超参数，直到 `DDPM` 和 `FlowMatch` 都达到目标误差，或达到最大尝试次数
- 搜索历史、最佳训练配置和两个模型 ckpt 会落盘保存
- 如果当前数据集和模型形状匹配，且已有成功的 ckpt，下次会直接加载 compare，不再重新训练

## 文件结构

- `common.py`: 合成轨迹数据、数据缓存、一步样本转换、`ADE/FDE/MSE` 指标
- `ddpm/min_ddpm.py`: 条件 DDPM（噪声预测）训练 + 反向采样
- `flowmatch/min_flowmatch.py`: 条件 Flow Matching 训练 + Euler 采样
- `compare.py`: 统一训练、自动调参、评估和结果对比入口

## 运行

默认就是自动搜索共享超参数：

```bash
conda activate robodiff
python compare.py
```

查看当前已保存结果并直接加载 ckpt：

```bash
conda activate robodiff
python compare.py --device cpu
```

强制重新训练并重新自动调节：

```bash
conda activate robodiff
python compare.py --force-train --device cpu
```

常用参数：

```bash
conda activate robodiff
python compare.py \
  --num-trajectories 800 \
  --horizon 25 \
  --max-trials 12 \
  --rollout-mode teacher \
  --plot
```

自定义搜索空间：

```bash
conda activate robodiff
python compare.py \
  --search-train-steps 3000,5000,7000 \
  --search-lrs 8e-4,4e-4,2e-4 \
  --search-hidden-dims 192,256,384 \
  --search-batch-sizes 256,128
```

如果只想跑一次，不做自动搜索：

```bash
conda activate robodiff
python compare.py --mode single
```

如果你想忽略已有 ckpt，强制重新训练：

```bash
conda activate robodiff
python compare.py --force-train
```

如果你想看真正 autoregressive 的开放式 rollout，而不是默认的一步预测：

```bash
conda activate robodiff
python compare.py --rollout-mode open --force-train
```

## 数据缓存

- 默认缓存路径：`artifacts/datasets/trajectories_n<num>_h<horizon>_seed<seed>.npz`
- 可以用 `--dataset-path` 指定固定缓存文件
- 只有在显式传 `--regenerate-dataset` 时才会重生成

## 搜索产物

- `artifacts/search_history.json`: 每次 trial 的完整历史
- `artifacts/best_config.json`: 当前最佳训练配置、指标和 ckpt 路径
- `artifacts/checkpoints/ddpm_best.pt`: 最佳 DDPM checkpoint
- `artifacts/checkpoints/flowmatch_best.pt`: 最佳 FlowMatch checkpoint

## 输出指标

- `ADE`: 全轨迹平均位移误差
- `FDE`: 末点位移误差
- `MSE`: 均方误差
- `TrainLoss` / `TrainTime(s)`: 训练收敛和耗时参考
- `Rollout mode: teacher`: 用真实历史做下一步预测，通常精度最高
- `Rollout mode: open`: 完全 autoregressive rollout，误差会明显更大
