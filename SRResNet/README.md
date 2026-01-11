# SRResNet 视频超分辨率

基于SRResNet的视频超分辨率项目，支持将低分辨率视频放大2倍或4倍。

## 模型版本

项目包含三个版本的模型：

| 版本 | 特点 | 适用场景 |
|------|------|----------|
| **V1** | 平衡版 | 日常使用，质量与速度平衡 |
| **V2** | 标准版 | 追求最佳质量，资源充足 |
| **V3** | 轻量版 | 实时处理，速度优先 |

### 架构差异

- **V1**: nf=64, nb=16, 带下采样层，支持NoBN/IN
- **V2**: 标准SRResNet，nf=64, nb=16, 使用InstanceNorm，9×9卷积核
- **V3**: nf=32, nb=8, 带下采样层，模型最小最快

## 安装

```bash
pip install -r requirements.txt
```

**注意**: 需要 NumPy < 2.0，如遇到兼容性问题：
```bash
pip install 'numpy<2.0'
```

## 使用方法

### 视频超分辨率

```bash
# 使用V3模型（默认，最快）
python scripts_srresnet/video_sr.py -i input.mp4 -o output.mp4

# 指定版本
python scripts_srresnet/video_sr.py -i input.mp4 -o output.mp4 --model_version v1
python scripts_srresnet/video_sr.py -i input.mp4 -o output.mp4 --model_version v2
python scripts_srresnet/video_sr.py -i input.mp4 -o output.mp4 --model_version v3

# 使用CPU
python scripts_srresnet/video_sr.py -i input.mp4 -o output.mp4 --gpu_ids -1
```

### 参数说明

- `-i, --input`: 输入视频文件
- `-o, --output`: 输出视频文件
- `--model_version`: 模型版本 (v1/v2/v3，默认v3)
- `--model_file`: 模型文件路径（可选，会自动查找）
- `--gpu_ids`: GPU ID，`-1` 表示CPU

## 训练

```bash
cd scripts_srresnet
python train.py --model_version v1  # 或 v2, v3
```

模型保存路径: `scripts_srresnet/exp/{version}_{scale}x/models/`

## 测试

```bash
python scripts_srresnet/test.py \
    --tt_file input.png \
    --model_file ./exp/v3_4x/models/best.pt \
    --model_version v3 \
    --est_path output.png
```

## 版本选择建议

- **追求速度/实时处理**: 使用 **V3**
- **日常使用/平衡需求**: 使用 **V1**
- **追求最佳质量**: 使用 **V2**
