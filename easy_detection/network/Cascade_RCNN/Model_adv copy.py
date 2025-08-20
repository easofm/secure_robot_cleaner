import pdb
import sys

import numpy as np
import torch
import cv2
import os

from torch import nn
import torch

from options import opt
from options.helper import is_distributed, is_first_gpu

from network.base_model import BaseModel
from mscv import ExponentialMovingAverage, print_network, load_checkpoint, save_checkpoint
# from mscv.cnn import normal_init
from mscv.summary import write_image

from torchvision.transforms import ToPILImage

import ipdb

from .frcnn.cascade_rcnn import CascadeRCNN, FastRCNNPredictor
from .frcnn.rpn import AnchorGenerator
from .frcnn import cascadercnn_resnet50_fpn

from .backbones import vgg16_backbone, res101_backbone


def restore_box(box, input_shape):
    box_restore = torch.zeros_like(box)
    print("input shape", input_shape)
    # 恢复宽高到原始尺寸
    box_restore[:, [0, 2]] = box[:, [0, 2]] * input_shape[1]  # 恢复 x 和 w 到原始图像宽度
    box_restore[:, [1, 3]] = box[:, [1, 3]] * input_shape[0]  # 恢复 y 和 h 到原始图像高度

    # 恢复中心点为左上角和右下角
    # 序号为0、1部分是中心点，2、3部分是宽和高
    box_restore[:, 0:2] = box_restore[:, 0:2] - box_restore[:, 2:4] / 2  # 还原为左上角
    box_restore[:, 2:4] = box_restore[:, 0:2] + box_restore[:, 2:4]      # 还原为右下角

    return box_restore

def add_mask_via_polyfill(pos):
    array = np.zeros((640, 640), dtype=np.uint8)

    trapezoid = np.array(pos, dtype=np.float32)

    trapezoid = np.int32(trapezoid)

    cv2.fillPoly(array, [trapezoid], 1)

    array_expanded = np.stack([array] * 3, axis=0)  # 复制到3个通道
    # array_expanded = np.expand_dims(array_expanded, axis=0) 

    return array_expanded

class Model(BaseModel):
    def __init__(self, config, **kwargs):
        super(Model, self).__init__(config, **kwargs)
        self.config = config

        kargs = {}
        if 'SCALE' in config.DATA:
            scale = config.DATA.SCALE
            if isinstance(scale, int):
                min_size = scale
                max_size = int(min_size / 3 * 5)
            else:
                min_size, max_size = config.DATA.SCALE

            kargs = {'min_size': min_size,
                     'max_size': max_size,
                    }
        
        kargs.update({'box_nms_thresh': config.TEST.NMS_THRESH})

        # 多卡使用 SyncBN
        if is_distributed():
            kargs.update({'norm_layer': torch.nn.SyncBatchNorm})

        # 定义backbone和Faster RCNN模型
        if config.MODEL.BACKBONE is None or config.MODEL.BACKBONE.lower() in ['res50', 'resnet50']:
            # 默认是带fpn的resnet50
            self.detector = cascadercnn_resnet50_fpn(pretrained=False, **kargs)

            in_features = self.detector.roi_heads[0].box_predictor.cls_score.in_features

            # replace the pre-trained head with a new one
            self.detector.roi_heads[0].box_predictor = FastRCNNPredictor(in_features, config.DATA.NUM_CLASSESS + 1)
            self.detector.roi_heads[1].box_predictor = FastRCNNPredictor(in_features, config.DATA.NUM_CLASSESS + 1)
            self.detector.roi_heads[2].box_predictor = FastRCNNPredictor(in_features, config.DATA.NUM_CLASSESS + 1)

        elif config.MODEL.BACKBONE.lower() in ['vgg16', 'vgg']:
            backbone = vgg16_backbone()
            self.detector = CascadeRCNN(backbone, num_classes=config.DATA.NUM_CLASSESS + 1, **kargs)

        elif config.MODEL.BACKBONE.lower() in ['res101', 'resnet101']:
            # 不带FPN的resnet101
            backbone = res101_backbone()
            self.detector = CascadeRCNN(backbone, num_classes=config.DATA.NUM_CLASSESS + 1, **kargs)

        elif config.MODEL.BACKBONE.lower() in ['res', 'resnet']:
            raise RuntimeError(f'backbone "{config.MODEL.BACKBONE}" is ambiguous, please specify layers.')

        else:
            raise NotImplementedError(f'no such backbone: {config.MODEL.BACKBONE}')

        if opt.debug:
            print_network(self.detector)

        self.init_common()

    def update(self, sample, *arg):
        """
        给定一个batch的图像和gt, 更新网络权重, 仅在训练时使用.
        Args:
            sample: {'input': a Tensor [b, 3, height, width],
                   'bboxes': a list of bboxes [[N1 × 4], [N2 × 4], ..., [Nb × 4]],
                   'labels': a list of labels [[N1], [N2], ..., [Nb]],
                   'path': a list of paths}
        """
        labels = sample['labels']
        for label in labels:
            label += 1.  # effdet的label从1开始

        image, bboxes, labels = sample['image'], sample['bboxes'], sample['labels']
             
        
        for b in range(len(image)):
            if len(bboxes[b]) == 0:  # 没有bbox，不更新参数
                return {}

        #image = image.to(opt.device)
        bboxes = [bbox.to(opt.device).float() for bbox in bboxes]
        labels = [label.to(opt.device).float() for label in labels]
        image = list(im.to(opt.device) for im in image)
        
        # image = list(im.clone().detach().to(opt.device) for im in image)

        print("targets: ", bboxes, labels)
        # box_restore = restore_box(targets[0], images.shape[-2:])
        # xmin_mask, ymin_mask, xmax_mask, ymax_mask, label = box_restore[0]
        # print("box restore: ", box_restore)
        # print("y_trues: ", y_trues)
        
        # eps (float): maximum perturbation. (Default: 8/255)
        # alpha (float): step size. (Default: 2/255)
        # steps (int): number of steps. (Default: 10)
        # random_start (bool): using random initialization of delta. (Default: True)
        # eps=8 / 255
        # eps=150 / 255
        # alpha=2 / 255
        # for PGD
        alpha= 500
        alpha = 1000
        eps = 1
        # for FGSM
        # alpha = 0.05
        # alpha = 0.2
        # steps= 600
        steps= 120
        random_start = False
        eps_for_division=1e-10
        # loss = nn.CrossEntropyLoss()
        adv_image = list(im.clone().detach().to(opt.device) for im in image)
        
        # masks = torch.zeros_like(adv_images)
        # masks[:, :, 378:482, 118:490] = 1
        pos = [[200, 359.5], [390, 360.5], [550, 471], [83.5, 471]]
        # pos = [[435,510], [865,510], [1183,645], [142,645]]
        
        # pos = [[xmin_mask.item(), ymin_mask.item()], [xmax_mask.item(), ymin_mask.item()], 
            #    [xmax_mask.item(), ymax_mask.item()], [xmin_mask.item(), ymax_mask.item()]]
        mask_array = add_mask_via_polyfill(pos)
        masks = torch.Tensor(mask_array).int().to(opt.device) 

        # if random_start:
        #         # Starting at a uniformly random point
        #         adv_images = adv_images + masks * torch.empty_like(adv_images).uniform_(
        #             -eps, eps
        #         )
        #         adv_images = torch.clamp(adv_images, min=0, max=1).detach()

        b = len(bboxes)

        target = [{'boxes': bboxes[i], 'labels': labels[i].long()} for i in range(b)]
        """
            target['boxes'] = boxes
            target['labels'] = labels
            # target['masks'] = None
            target['image_id'] = torch.tensor([index])
            target['area'] = area
            target['iscrowd'] = iscrowd
        """

        for step in range(steps):

                    
            # Get adversarial images
            adv_image[0].requires_grad = True
            
            # try:
            loss_dict = self.detector(adv_image, target)
            # except:
            #     return {}
                # import ipdb
                # ipdb.set_trace()

            loss = sum(l for l in loss_dict.values())
            
            # image = adv_images[0].clone().detach().cpu()
            # image = image.numpy() * 255
            # print(image.shape)
            # im = Image.fromarray(image.astype(np.uint8).transpose(1, 2, 0))
            # # file_name = 'pic.png'
            # # im.save(file_name)

            # Calculate loss
            # Update adversarial images
            if step % 20 == 0:
                print("Loss: ", loss.item())
            grad = torch.autograd.grad(
                loss, adv_image[0], retain_graph=False, create_graph=False
            )[0]
            grad_norms = (
                torch.norm(grad.view(1, -1), p=2, dim=1)
                + eps_for_division
            )  # nopep8
            grad = grad / grad_norms.view(1, 1, 1)
            # print("mask shape", masks.shape)
            grad = grad * masks
            # adv_images = adv_images.detach() - alpha * grad
            adv_image[0] = adv_image[0].detach() - alpha * grad.sign()

            delta = adv_image[0] - image[0]
            delta = torch.clamp(delta, min=-eps, max=eps)
            # delta_norms = torch.norm(delta.view(1, -1), p=2, dim=1)
            # factor = eps / delta_norms
            # factor = torch.min(factor, torch.ones_like(delta_norms))
            # delta = delta * factor.view(-1, 1, 1, 1)
            adv_image[0] = torch.clamp(image[0] + delta, min=0, max=1).detach()
            # adv_images = torch.clamp(adv_images, min=0, max=1).detach()


            # # add stop
            # result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)  # 将 BGR 转换为 RGB
            # result_tensor = torch.from_numpy(result_rgb).permute(2, 0, 1).float() / 255.0  # 转为 [C, H, W] 格式并归一化

            # # 找到白色区域（白色部分的 RGB 值接近 [255, 255, 255]）
            # threshold = 0.90  # 白色区域的阈值，根据实际需要调整
            # white_mask = (result_tensor[0] > threshold) & (result_tensor[1] > threshold) & (result_tensor[2] > threshold)

            # # 创建一个与 result_tensor 尺寸相同的空白 mask
            # overlay_tensor = result_tensor.clone()

            # # 通过将白色部分设为零来去除白色区域
            # overlay_tensor[:, white_mask] = 0

            # # 将处理后的 result 图像叠加到目标图像上
            # # 假设目标图像的大小与 result 相同
            # combined_tensor = adv_images.clone().cpu()
            # combined_tensor[0, :, ~white_mask] = overlay_tensor[:, ~white_mask]  # 用 result 图像的非白色部分替换目标图像中的对应部分
            # adv_images = combined_tensor.cuda()
            # # # 结果显示（如果需要）
            # # combined_image = combined_tensor.permute(1, 2, 0).numpy() * 255
            # # combined_image = np.clip(combined_image, 0, 255).astype(np.uint8)
            
            # # add stop done
            
            if step == steps-1:
                print("save_PGD_image, index: ", arg.index)
                # print(adv_images - images)
                to_pil = ToPILImage()
                # image = to_pil(x)
                for i in range(len(adv_image)):
                    single_image = adv_image[i]  # 选择第 i 张图像
                    single_image = single_image  # 转换为 (28, 28)
                    image = to_pil(single_image)  # 转换为 PIL 图像
                    # image.save(f"image_{i}.png")  # 保存图像
                    image.save(f"./adv_imgs/robot_cleaner/{arg.index}.jpg")
        

        # self.avg_meters.update({'loss': loss.item()})

        # self.optimizer.zero_grad()
        # loss.backward()
        # self.optimizer.step()

        # return {}
        


    def forward_test(self, sample):  # test
        """给定一个batch的图像, 输出预测的[bounding boxes, labels和scores], 仅在验证和测试时使用"""
        conf_thresh = 0.05
        
        image = sample['image']
        image = list(im.to(opt.device) for im in image)

        batch_bboxes = []
        batch_labels = []
        batch_scores = []

        with torch.no_grad():
            outputs = self.detector(image)

        for b in range(len(outputs)):  #
            output = outputs[b]
            boxes = output['boxes']
            labels = output['labels']
            scores = output['scores']
            boxes = boxes[scores > conf_thresh]
            labels = labels[scores > conf_thresh]
            labels = labels.detach().cpu().numpy()
            # for i in range(len(labels)):
            #     labels[i] = coco_90_to_80_classes(labels[i])

            labels = labels - 1
            scores = scores[scores > conf_thresh]

            batch_bboxes.append(boxes.detach().cpu().numpy())
            batch_labels.append(labels)
            batch_scores.append(scores.detach().cpu().numpy())

        return batch_bboxes, batch_labels, batch_scores
