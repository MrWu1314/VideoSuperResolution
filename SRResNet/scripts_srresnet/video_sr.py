import argparse
import os
import sys

# 检查NumPy版本兼容性（必须在导入torch之前）
import numpy as np
import cv2
import torch
from tqdm import tqdm
from model import Model, CheckPoint
from utils import getLogger
from configs import model_conf

logger = getLogger(__name__)


def load_model(model_file, model_version='v3', device='cpu'):
    """加载超分辨率模型"""
    logger.info(f'Loading model from {model_file}')
    logger.info(f'Model version: {model_version}')
    
    # 获取模型类
    if model_version == 'v1':
        from SRResNet_v1 import SRResNet
        net = SRResNet(device=device)
    elif model_version == 'v2':
        from SRResNet_v2 import SRResNet
        net = SRResNet(device=device)
    elif model_version == 'v3':
        from SRResNet_V3 import MSRResNetLiteModel as SRResNet
        net = SRResNet(model_dir='', device=device)
    else:
        raise ValueError(f"Unsupported model version: {model_version}")
    
    net = net.to(device)
    
    # 加载checkpoint
    ckpt = CheckPoint()
    ckpt.load(model_file, device)
    net.load_state_dict(ckpt.net_state_dict)
    
    net.eval()
    logger.info('Model loaded successfully')
    return net


def process_frame(model, frame, device, model_version='v3'):
    """处理单帧图像"""
    # 将BGR转为RGB（OpenCV默认BGR，模型需要RGB）
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # v1版本有bug，enhance方法中尝试访问字典但实际返回tensor，需要手动处理
    if model_version == 'v1':
        # 手动处理v1版本
        # v1模型的_inference_forward返回tensor而不是字典
        # 模型输入：RGB -> BGR（通过flip）
        img = np.flip(frame_rgb, axis=2)  # RGB转BGR用于模型
        img = torch.from_numpy(img / 255.).permute(2, 0, 1).float()
        img = img.unsqueeze(0)
        img = img.to(device)
        
        with torch.no_grad():
            # 模型输出BGR格式的tensor
            output = model._inference_forward(img)  # 直接返回tensor
        output = output.cpu()
        
        # tensor2img期望输入是RGB，但实际是BGR，所以会反转通道
        # 最终tensor2img返回RGB格式
        from SRResNet_v1 import tensor2img
        enhanced_frame_rgb = tensor2img(output)
        # 转为BGR用于OpenCV
        enhanced_frame_bgr = cv2.cvtColor(enhanced_frame_rgb, cv2.COLOR_RGB2BGR)
        return enhanced_frame_bgr
    
    # 使用模型的enhance方法（v3版本）
    elif hasattr(model, 'enhance'):
        # enhance方法的处理流程：
        # 1. 输入RGB -> np.flip转为BGR给模型
        # 2. 模型输出BGR tensor
        # 3. tensor2img将BGR tensor转为RGB（因为tensor2img期望输入是RGB，但反转了通道）
        # 所以enhance返回的是RGB格式
        enhanced_frame_rgb = model.enhance(frame_rgb)
        # 需要转为BGR用于OpenCV VideoWriter
        enhanced_frame_bgr = cv2.cvtColor(enhanced_frame_rgb, cv2.COLOR_RGB2BGR)
        return enhanced_frame_bgr
    else:
        # 手动处理（v2版本，没有enhance方法）
        # v2模型期望RGB格式输入（从model.py的test方法可以看出，使用PIL Image和ToTensor）
        # PIL Image是RGB格式，ToTensor会保持RGB顺序
        # 所以不需要flip，直接使用RGB
        img = torch.from_numpy(frame_rgb / 255.).permute(2, 0, 1).float()
        img = img.unsqueeze(0)
        img = img.to(device)
        
        with torch.no_grad():
            # v2模型输入RGB，输出也是RGB格式
            output = model(img)
        
        # 转换为numpy数组
        output = output.squeeze(0).cpu().numpy()
        output = output.transpose((1, 2, 0))  # (C, H, W) -> (H, W, C)
        output = np.clip(output, 0, 1)
        output = (output * 255).astype(np.uint8)
        
        # 模型输出是RGB，需要转为BGR用于OpenCV
        output_bgr = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
        return output_bgr


def video_super_resolution(input_video, output_video, model_file, model_version='v3', 
                          gpu_ids='-1', batch_size=1):
    """视频超分辨率主函数"""
    # 设置设备
    gpu_ids = tuple(map(int, gpu_ids.split(',')))
    if len(gpu_ids) == 1 and gpu_ids[0] == -1:
        device = torch.device('cpu')
    else:
        device = torch.device(f'cuda:{gpu_ids[0]}')
    
    logger.info(f'Using device: {device}')
    
    # 加载模型
    model = load_model(model_file, model_version, device)
    
    # 打开输入视频
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise ValueError(f'Cannot open input video: {input_video}')
    
    # 获取视频属性
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    logger.info(f'Input video info: {width}x{height}, {fps} FPS, {total_frames} frames')
    
    # 获取模型的上采样倍数
    if hasattr(model, 'upscale'):
        upscale = model.upscale
    else:
        # 从配置文件获取，默认4倍
        upscale = model_conf.get('rs_multiple', 4)
    
    out_width = width * upscale
    out_height = height * upscale
    
    logger.info(f'Output video size: {out_width}x{out_height} (upscale: {upscale}x)')
    
    # 创建视频写入器
    # 尝试多种编码格式以确保兼容性
    fourcc_list = [('mp4v', 'mp4v'), ('XVID', 'XVID'), ('MJPG', 'MJPG')]
    out = None
    
    for codec_name, fourcc_code in fourcc_list:
        fourcc = cv2.VideoWriter_fourcc(*fourcc_code)
        out = cv2.VideoWriter(output_video, fourcc, fps, (out_width, out_height))
        if out.isOpened():
            logger.info(f'Video writer created successfully with {codec_name} codec')
            break
    
    if out is None or not out.isOpened():
        raise ValueError(f'Cannot create output video: {output_video}. Please check if OpenCV is compiled with video codec support.')
    
    # 处理每一帧
    frame_count = 0
    with tqdm(total=total_frames, desc='Processing frames') as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 处理帧
            enhanced_frame = process_frame(model, frame, device, model_version)
            
            # 写入输出视频
            out.write(enhanced_frame)
            
            frame_count += 1
            pbar.update(1)
    
    # 释放资源
    cap.release()
    out.release()
    
    logger.info(f'Processed {frame_count} frames')
    logger.info(f'Output video saved to: {output_video}')


def main():
    parser = argparse.ArgumentParser(description='Video Super-Resolution using SRResNet',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--input', '-i',
                        type=str,
                        required=True,
                        help='Input video file (MP4)')
    parser.add_argument('--output', '-o',
                        type=str,
                        required=True,
                        help='Output video file (MP4)')
    parser.add_argument('--model_file', '-m',
                        type=str,
                        default=None,
                        help='Path to model checkpoint file (e.g., ./exp/v3_4x/models/best.pt)')
    parser.add_argument('--model_version',
                        type=str,
                        default='v3',
                        choices=['v1', 'v2', 'v3'],
                        help='Model version: v1, v2, or v3')
    parser.add_argument('--gpu_ids',
                        type=str,
                        default='0',
                        help='GPU IDs to use (comma-separated); -1 for CPU only')
    
    args = parser.parse_args()
    
    # 检查输入文件
    if not os.path.isfile(args.input):
        logger.error(f'Input video file not found: {args.input}')
        sys.exit(1)
    
    # 如果未指定模型文件，尝试自动查找
    if args.model_file is None:
        # 根据模型版本和exp目录自动查找
        exp_dir = './exp'
        possible_paths = [
            os.path.join(exp_dir, f'{args.model_version}_4x', 'models', 'best.pt'),
            os.path.join(exp_dir, f'{args.model_version}_2x', 'models', 'best.pt'),
        ]
        for path in possible_paths:
            if os.path.isfile(path):
                args.model_file = path
                logger.info(f'Auto-detected model file: {args.model_file}')
                break
        if args.model_file is None:
            logger.error(f'Cannot auto-detect model file. Please specify --model_file')
            sys.exit(1)
    
    # 检查模型文件
    if not os.path.isfile(args.model_file):
        logger.error(f'Model file not found: {args.model_file}')
        sys.exit(1)
    
    # 创建输出目录
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        logger.info(f'Created output directory: {output_dir}')
    
    # 执行视频超分辨率
    try:
        video_super_resolution(
            input_video=args.input,
            output_video=args.output,
            model_file=args.model_file,
            model_version=args.model_version,
            gpu_ids=args.gpu_ids
        )
        logger.info('Video super-resolution completed successfully!')
    except Exception as e:
        logger.error(f'Error during processing: {str(e)}')
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
