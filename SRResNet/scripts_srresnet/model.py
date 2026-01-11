import os
import shutil
import timeit

import torch
from torch.nn import DataParallel
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import Dataset
from torch.optim import Adam, lr_scheduler
import numpy as np
from utils import getLogger, numParams, lossLog
from torchvision import transforms
from PIL import Image
from torch.utils.data import DataLoader
from configs import model_conf
from tqdm import tqdm


class PreprocessDataset(Dataset):
    """预处理数据集类"""

    def __init__(self, imgPath, ex=10):
        """初始化预处理数据集类"""
        self.transforms = transforms.Compose([transforms.Resize(256),  # 将图像的最小边调整为256，同时保持宽高比
                                              transforms.RandomCrop(256),
                                              transforms.ToTensor()])

        for _, _, files in os.walk(imgPath):
            # ex变量是用于扩充数据集的，在这里默认的是扩充十倍
            self.imgs = [imgPath + file for file in files] * ex

        np.random.shuffle(self.imgs)  # 随机打乱

    def __len__(self):
        """获取数据长度"""
        return len(self.imgs)

    def __getitem__(self, index):
        """获取数据"""
        tempImg = self.imgs[index]
        tempImg = Image.open(tempImg)

        sourceImg = self.transforms(tempImg)  # 对原始图像进行处理
        cropImg = torch.nn.MaxPool2d(4)(sourceImg)
        return cropImg, sourceImg


class CheckPoint(object):
    def __init__(self, ckpt_info=None, net_state_dict=None, optim_state_dict=None):
        self.ckpt_info = ckpt_info
        self.net_state_dict = net_state_dict
        self.optim_state_dict = optim_state_dict

    def save(self, filename, is_best, best_model=None):
        torch.save(self, filename)
        if is_best:
            shutil.copyfile(filename, best_model)

    def load(self, filename, device):
        if not os.path.isfile(filename):
            raise FileNotFoundError('No checkpoint found at {}'.format(filename))
        ckpt = torch.load(filename, map_location=device)
        self.ckpt_info = ckpt.ckpt_info
        self.net_state_dict = ckpt.net_state_dict
        self.optim_state_dict = ckpt.optim_state_dict


class Model(object):
    def __init__(self, model_version='v1'):
        self.model_version = model_version
        self.upscale = model_conf['rs_multiple']
        if self.upscale != 2 and self.upscale != 4:
            self.upscale = 4

    def _get_model_class(self):
        """根据模型版本获取对应的模型类和损失函数类"""
        if self.model_version == 'v1':
            from SRResNet_v1 import SRResNet, LossFunction
            return SRResNet, LossFunction
        elif self.model_version == 'v2':
            from SRResNet_v2 import SRResNet, LossFunction
            return SRResNet, LossFunction
        elif self.model_version == 'v3':
            from SRResNet_V3 import MSRResNetLiteModel as SRResNet, LossFunction
            return SRResNet, LossFunction
        else:
            raise ValueError(f"Unsupported model version: {self.model_version}. Supported versions: v1, v2, v3")

    def train(self, args):
        self.tr_file = args.tr_file
        self.cv_file = args.cv_file
        base_ckpt_dir = args.ckpt_dir  # 保存原始基础目录
        self.logging_period = args.logging_period
        self.resume_model = args.resume_model
        self.time_log = args.time_log
        self.lr = args.lr
        self.lr_decay_factor = args.lr_decay_factor
        self.lr_decay_period = args.lr_decay_period
        self.lr_scheduler = args.lr_scheduler
        self.max_n_epochs = args.max_n_epochs
        self.batch_size = args.batch_size
        self.clip_norm = args.clip_norm
        self.loss_log = args.loss_log
        # 如果参数中指定了版本，则更新
        if hasattr(args, 'model_version') and args.model_version:
            self.model_version = args.model_version

        self.gpu_ids = tuple(map(int, args.gpu_ids.split(',')))
        if len(self.gpu_ids) == 1 and self.gpu_ids[0] == -1:
            # cpu only
            self.device = torch.device('cpu')
        else:
            # gpu
            self.device = torch.device('cuda:{}'.format(self.gpu_ids[0]))

        # 为不同版本的模型创建独立的检查点目录
        # 格式: {base_ckpt_dir}/{model_version}_{upscale}x/
        # 例如: exp/v1_4x/, exp/v2_4x/, exp/v3_2x/
        self.ckpt_dir = os.path.join(base_ckpt_dir, f'{self.model_version}_{self.upscale}x')
        if not os.path.isdir(self.ckpt_dir):
            os.makedirs(self.ckpt_dir)

        logger = getLogger(os.path.join(self.ckpt_dir, 'train.log'), log_file=True)
        logger.info(f'Using model version: {self.model_version}, upscale: {self.upscale}x')
        logger.info(f'Base checkpoint directory: {base_ckpt_dir}')
        logger.info(f'Version-specific checkpoint directory: {self.ckpt_dir}')

        tr_Dataset = PreprocessDataset(imgPath=self.tr_file)
        self.tr_size = len(tr_Dataset)
        tr_loader = DataLoader(tr_Dataset, batch_size=self.batch_size)

        cv_Dataset = PreprocessDataset(imgPath=self.cv_file)
        cv_loader = DataLoader(cv_Dataset, batch_size=1)

        # create a network
        SRResNet, LossFunction = self._get_model_class()
        
        # 根据版本创建模型，不同版本的初始化方式可能不同
        if self.model_version == 'v1':
            net = SRResNet(device=self.device)
        elif self.model_version == 'v2':
            net = SRResNet(device=self.device)
        elif self.model_version == 'v3':
            net = SRResNet(model_dir='', device=self.device)
        else:
            net = SRResNet(device=self.device)
            
        logger.info('Model summary:\n{}'.format(net))

        net = net.to(self.device)
        if len(self.gpu_ids) > 1:
            net = DataParallel(net, device_ids=self.gpu_ids)

        # calculate model size
        param_count = numParams(net)
        logger.info(
            'Trainable parameter count: {:,d} -> {:.2f} MB\n'.format(param_count, param_count * 32 / 8 / (2 ** 20)))

        # training criterion and optimizer
        criterion = LossFunction(self.device)
        optimizer = Adam(net.parameters(), lr=self.lr)
        # optimizer = Adam(net.parameters(), lr=self.lr, amsgrad=True)
        scheduler = None
        if self.lr_scheduler:
            scheduler = lr_scheduler.StepLR(optimizer, step_size=self.lr_decay_period, gamma=self.lr_decay_factor)

        # resume model if needed
        if self.resume_model:
            logger.info('Resuming model from {}'.format(self.resume_model))
            ckpt = CheckPoint()
            ckpt.load(self.resume_model, self.device)
            state_dict = {}
            for key in ckpt.net_state_dict:
                if len(self.gpu_ids) > 1:
                    state_dict['module.' + key] = ckpt.net_state_dict[key]
                else:
                    state_dict[key] = ckpt.net_state_dict[key]
            net.load_state_dict(state_dict)
            optimizer.load_state_dict(ckpt.optim_state_dict)
            ckpt_info = ckpt.ckpt_info
            logger.info('model info: epoch {}, iter {}, cv_loss - {:.4f}\n'.format(ckpt.ckpt_info['cur_epoch'] + 1,
                                                                                   ckpt.ckpt_info['cur_iter'] + 1,
                                                                                   ckpt.ckpt_info['cv_loss']))
        else:
            logger.info('Training from scratch...\n')
            ckpt_info = {'cur_epoch': 0,
                         'cur_iter': 0,
                         'tr_loss': None,
                         'cv_loss': None,
                         'best_loss': float('inf')}

        start_iter = 0
        # train model
        while ckpt_info['cur_epoch'] < self.max_n_epochs:
            accu_tr_loss = 0.
            accu_n_frames = 0
            net.train()
            #for n_iter, egs in enumerate(tr_loader):
            for n_iter, (cropImg, sourceImg) in tqdm(enumerate(tr_loader, 1), disable=True):
                #cropImg, sourceImg = cropImg.to(self.device), sourceImg.to(self.device)
                cropImg, sourceImg = cropImg.to(self.device), sourceImg.to(self.device)
                n_iter += start_iter

                start_time = timeit.default_timer()
                # forward + backward + optimize
                optimizer.zero_grad()
                with torch.enable_grad():
                    outputs = net(cropImg)
                # print("cropImg is ", cropImg.shape)
                # print("sourceImg is ", sourceImg.shape)
                # print("outputs is ", outputs.shape)
                loss = criterion(outputs, sourceImg)
                loss.backward()
                if self.clip_norm >= 0.0:
                    clip_grad_norm_(net.parameters(), self.clip_norm)
                optimizer.step()
                # calculate loss
                running_loss = loss.data.item()
                accu_tr_loss += running_loss
                accu_n_frames += 1

                end_time = timeit.default_timer()
                batch_time = end_time - start_time

                if self.time_log:
                    with open(self.time_log, 'a+') as f:
                        print('Epoch [{}/{}], Iter [{}/{}], tr_loss = {:.4f} / {:.4f}, batch_time (s) = {:.4f}'.format(
                            ckpt_info['cur_epoch'] + 1,
                            self.max_n_epochs, n_iter, self.tr_size // self.batch_size, running_loss,
                            accu_tr_loss / accu_n_frames, batch_time), file=f)
                        f.flush()
                else:
                    print('Epoch [{}/{}], Iter [{}/{}], tr_loss = {:.4f} / {:.4f}, batch_time (s) = {:.4f}'.format(
                        ckpt_info['cur_epoch'] + 1,
                        self.max_n_epochs, n_iter, self.tr_size // self.batch_size, running_loss,
                        accu_tr_loss / accu_n_frames, batch_time), flush=True)

                if ((n_iter + 1) % self.logging_period == 0) or ((n_iter + 1) == self.tr_size // self.batch_size):
                    avg_tr_loss = accu_tr_loss / accu_n_frames
                    avg_cv_loss = self.validate(net, cv_loader, criterion)
                    net.train()

                    ckpt_info['cur_iter'] = n_iter
                    is_best = True if avg_cv_loss < ckpt_info['best_loss'] else False
                    ckpt_info['best_loss'] = avg_cv_loss if is_best else ckpt_info['best_loss']
                    latest_model = 'latest.pt'
                    best_model = 'best.pt'
                    ckpt_info['tr_loss'] = avg_tr_loss
                    ckpt_info['cv_loss'] = avg_cv_loss
                    if len(self.gpu_ids) > 1:
                        ckpt = CheckPoint(ckpt_info, net.module.state_dict(), optimizer.state_dict())
                    else:
                        ckpt = CheckPoint(ckpt_info, net.state_dict(), optimizer.state_dict())
                    # 在 ckpt_dir 下创建 models 子目录保存模型文件
                    model_path = os.path.join(self.ckpt_dir, 'models')
                    if not os.path.isdir(model_path):
                        os.makedirs(model_path)

                    latest_model_path = os.path.join(model_path, latest_model)
                    best_model_path = os.path.join(model_path, best_model)
                    
                    logger.info('Saving checkpoint into {}'.format(latest_model_path))
                    if is_best:
                        logger.info('Saving checkpoint into {}'.format(best_model_path))
                    logger.info(
                        'Epoch [{}/{}], ( tr_loss: {:.4f} | cv_loss: {:.4f} )\n'.format(ckpt_info['cur_epoch'] + 1,
                                                                                        self.max_n_epochs, avg_tr_loss,
                                                                                        avg_cv_loss))

                    ckpt.save(latest_model_path, is_best, best_model_path)

                    lossLog(os.path.join(self.ckpt_dir, self.loss_log), ckpt, self.logging_period)

                    accu_tr_loss = 0.
                    accu_n_frames = 0

                    if n_iter + 1 == self.tr_size // self.batch_size:
                        start_iter = 0
                        ckpt_info['cur_iter'] = 0
                        break

            ckpt_info['cur_epoch'] += 1
            if scheduler is not None:
                scheduler.step()  # learning rate decay

        return

    def validate(self, net, cv_loader, criterion):
        accu_cv_loss = 0.
        accu_n_frames = 0

        if len(self.gpu_ids) > 1:
            net = net.module

        net.eval()
        # for k, egs in enumerate(cv_loader):
        for n_iter, (cropImg, sourceImg) in tqdm(enumerate(cv_loader, 1), disable=True):
            cropImg, sourceImg = cropImg.to(self.device), sourceImg.to(self.device)

            with torch.no_grad():
                outputs = net(cropImg)
                loss = criterion(outputs, sourceImg)

            accu_cv_loss += loss.data.item()
            accu_n_frames += 1

        avg_cv_loss = accu_cv_loss / accu_n_frames
        return avg_cv_loss

    def test(self, args):
        self.tt_file = args.tt_file
        self.model_file = args.model_file
        self.ckpt_dir = args.ckpt_dir
        self.est_path = args.est_path
        self.model_version = args.model_version if hasattr(args, 'model_version') else 'v1'
        self.gpu_ids = tuple(map(int, args.gpu_ids.split(',')))
        if len(self.gpu_ids) == 1 and self.gpu_ids[0] == -1:
            # cpu only
            self.device = torch.device('cpu')
        else:
            # gpu
            self.device = torch.device('cuda:{}'.format(self.gpu_ids[0]))

        if not os.path.isdir(self.ckpt_dir):
            os.makedirs(self.ckpt_dir)
        logger = getLogger(os.path.join(self.ckpt_dir, 'test.log'), log_file=True)
        logger.info(f'Using model version: {self.model_version}')

        # create a network
        SRResNet, LossFunction = self._get_model_class()
        
        # 根据版本创建模型
        if self.model_version == 'v1':
            net = SRResNet(device=self.device)
        elif self.model_version == 'v2':
            net = SRResNet(device=self.device)
        elif self.model_version == 'v3':
            net = SRResNet(model_dir='', device=self.device)
        else:
            net = SRResNet(device=self.device)
            
        logger.info('Model summary:\n{}'.format(net))

        net = net.to(self.device)

        # calculate model size
        param_count = numParams(net)
        logger.info(
            'Trainable parameter count: {:,d} -> {:.2f} MB\n'.format(param_count, param_count * 32 / 8 / (2 ** 20)))

        # training criterion and optimizer
        criterion = LossFunction()
        # load model
        logger.info('Loading model from {}'.format(self.model_file))
        ckpt = CheckPoint()
        ckpt.load(self.model_file, self.device)
        net.load_state_dict(ckpt.net_state_dict)
        logger.info('model info: epoch {}, iter {}, cv_loss - {:.4f}\n'.format(ckpt.ckpt_info['cur_epoch'] + 1,
                                                                               ckpt.ckpt_info['cur_iter'] + 1,
                                                                               ckpt.ckpt_info['cv_loss']))

        net.eval()

        preTransform = transforms.Compose([transforms.ToTensor()])
        img = Image.open(self.tt_file)
        img = preTransform(img).unsqueeze(0)

        # 使用cpu就行
        net.cpu()
        source = net(img)[0, :, :, :]
        source = source.cpu().detach().numpy()  # 转为numpy
        # source = source[0]  # 去除批次维度，假设批次大小为 1
        source = source.transpose((1, 2, 0))  # 切换形状
        source = np.clip(source, 0, 1)  # 修正图片

        img = Image.fromarray(np.uint8(source * 255))
        img.save(self.est_path)  # 将数组保存为图片

        return
