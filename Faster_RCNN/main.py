import faster_rcnn, torch, fast_rcnn
import torch.optim as optim
import torchvision.transforms as transforms

from PIL import Image
from voc_eval import voc_eval
from torchvision.transforms import ToPILImage

import numpy as np
import cv2
import os


def add_mask_via_polyfill(pos):
    array = np.zeros((360, 640), dtype=np.uint8)

    trapezoid = np.array(pos, dtype=np.float32)

    trapezoid = np.int32(trapezoid)

    cv2.fillPoly(array, [trapezoid], 1)

    array_expanded = np.stack([array] * 3, axis=0)  # 复制到3个通道
    array_expanded = np.expand_dims(array_expanded, axis=0) 

    return array_expanded

class FasterRCNN():
    def __init__(self, RPN_config, FastRCNN_config, TRAIN_config, TEST_config, DEMO_config, gpu_id):
        self.RPN_config = RPN_config
        self.FastRCNN_config = FastRCNN_config
        self.TRAIN_config = TRAIN_config
        self.TEST_config = TEST_config
        self.DEMO_config = DEMO_config
        self.gpu_id = gpu_id
        
        self.model = faster_rcnn.FasterRCNN(RPN_config, FastRCNN_config, gpu_id)
        self.rpn_cls_losses = []
        self.rpn_loc_losses = []
        self.roi_cls_losses = []
        self.roi_loc_losses = []
        self.best_mAP = 0
        
    def train(self, train_loader, test_loader):
        params = []
        for key, value in dict(self.model.named_parameters()).items():
            if value.requires_grad:
                if 'bias' in key: params += [{'params': [value], 
                                              'lr': self.TRAIN_config['lr'] * 2, 
                                              'weight_decay': 0}]
                else: params += [{'params': [value], 
                                  'lr': self.TRAIN_config['lr'], 
                                  'weight_decay': self.TRAIN_config['weight_decay']}]
                    
        optimizer = optim.SGD(params, momentum=self.TRAIN_config['momentum'])
        scheduler = optim.lr_scheduler.MultiStepLR(optimizer, self.TRAIN_config['milestones'])
        
        self.model.train()
        for epoch in range(self.TRAIN_config['epochs']):
            print('Epoch {} Started...'.format(epoch+1))
            for index, (images, labels, bboxs) in enumerate(train_loader):
                images = images.clone().detach().cuda()
                print("targets: ", bboxs)
                # box_restore = restore_box(targets[0], images.shape[-2:])
                # xmin_mask, ymin_mask, xmax_mask, ymax_mask, label = box_restore[0]
                # print("box restore: ", box_restore)
                # for PGD
                alpha= 500
                alpha = 2000
                eps = 1
                # for FGSM
                # alpha = 0.05
                # alpha = 0.2
                steps= 200
                random_start = False
                eps_for_division=1e-10
                adv_images = images.clone().detach()
                print(adv_images.shape)

                # masks = torch.zeros_like(adv_images)
                # masks[:, :, 378:482, 118:490] = 1
                pos = [[199, 219], [443, 219], [550, 330.5], [83.5, 330.5]]
                
                # pos = [[xmin_mask.item(), ymin_mask.item()], [xmax_mask.item(), ymin_mask.item()], 
                    #    [xmax_mask.item(), ymax_mask.item()], [xmin_mask.item(), ymax_mask.item()]]
                mask_array = add_mask_via_polyfill(pos)
                masks = torch.Tensor(mask_array).int().cuda()
                
                if random_start:
                    # Starting at a uniformly random point
                    adv_images = adv_images + masks * torch.empty_like(adv_images).uniform_(
                        -eps, eps
                    )
                    adv_images = torch.clamp(adv_images, min=0, max=1).detach()

                for step in range(steps):

                    # Get adversarial images
                    adv_images.requires_grad = True
                    
                    rpn_cls_loss, rpn_loc_loss, roi_cls_loss, roi_loc_loss, _, _, _ = self.model(adv_images, labels, bboxs)
                    rpn_cls_loss, rpn_loc_loss, roi_cls_loss, roi_loc_loss = rpn_cls_loss * 0.1, rpn_loc_loss * 10, roi_cls_loss * 0.1, roi_loc_loss * 10
                    
                    if roi_loc_loss != None: train_loss = rpn_cls_loss  + rpn_loc_loss + roi_cls_loss+ roi_loc_loss
                    else: train_loss = rpn_cls_loss + rpn_loc_loss + roi_cls_loss 

                    # Update adversarial images
                    if step % 20 == 0:
                        print("Loss: ", train_loss.item())
                    grad = torch.autograd.grad(
                        train_loss, adv_images, retain_graph=False, create_graph=False
                    )[0]
                    grad_norms = (
                        torch.norm(grad.view(1, -1), p=2, dim=1)
                        + eps_for_division
                    )  # nopep8
                    
                    grad = grad / grad_norms.view(1, 1, 1, 1)
                    # print("mask shape", masks.shape)
                    # print(f"{grad.shape}, {masks.shape}")
                    grad = grad * masks
                    # adv_images = adv_images.detach() - alpha * grad
                    adv_images = adv_images.detach() - alpha * grad.sign()

                    delta = adv_images - images
                    delta = torch.clamp(delta, min=-eps, max=eps)
                    # delta_norms = torch.norm(delta.view(1, -1), p=2, dim=1)
                    # factor = eps / delta_norms
                    # factor = torch.min(factor, torch.ones_like(delta_norms))
                    # delta = delta * factor.view(-1, 1, 1, 1)
                    adv_images = torch.clamp(images + delta, min=0, max=1).detach()
                    # adv_images = torch.clamp(adv_images, min=0, max=1).detach()

                    if step == steps-1:
                        print("save_PGD_image, index: ", index)
                        # print(adv_images - images)
                        to_pil = ToPILImage()
                        # image = to_pil(x)
                        for i in range(adv_images.size(0)):
                            single_image = adv_images[i]  # 选择第 i 张图像
                            single_image = single_image.squeeze(0)  # 转换为 (28, 28)
                            image = to_pil(single_image)  # 转换为 PIL 图像
                            # image.save(f"image_{i}.png")  # 保存图像
                            image.save(f"./adv_imgs/robot_cleaner/{index}.jpg")
            os._exit()
            
                    
    def val(self, test_loader):
        self.model.eval()
        with torch.no_grad():
            pred_bboxs, pred_labels, pred_scores = [], [], []
            gt_labels, gt_bboxs = [], []
            
            for images, gt_labels_, gt_bboxs_ in test_loader:
                _, _, _, _, pred_labels_, pred_scores_, pred_detections_ = self.model(images)
                gt_labels.append(gt_labels_.view(-1))
                gt_bboxs.append(gt_bboxs_.view(-1, 4))
                
                pred_labels.append(pred_labels_.view(-1))
                pred_scores.append(pred_scores_.view(-1))
                pred_bboxs.append(pred_detections_.view(-1, 4))
        
        self.model.train()
        mAP = voc_eval(pred_bboxs, pred_labels, pred_scores, gt_bboxs, gt_labels, 
                       self.TEST_config['num_classes'], self.TEST_config['iou_thresh'], self.TEST_config['use_07_metric'])
        return mAP
    
    def demo(self, image_dir):
        self.model.eval()
        with torch.no_grad():
            image = Image.open(image_dir).convert('RGB')
            print("predict image size: ", image.size)
            
            # image = transforms.Resize(size=self.DEMO_config['min_size'])(image)
            image = transforms.Resize(size=(360,640))(image)
            image_tensor = transforms.ToTensor()(image)
            image_norm_tensor = image_tensor
            # image_norm_tensor = transforms.Normalize(mean=self.DEMO_config['mean'], std=self.DEMO_config['std'])(image_tensor)
            print("predict image size: ", image_norm_tensor.shape)
            self.model.FastRCNN.score_thresh = self.DEMO_config['score_thresh']
            _, _, _, _, pred_labels_, pred_scores_, pred_detections_ = self.model(image_norm_tensor[None, :, :, :])
            
        return (image, pred_labels_[0].cpu().numpy(), pred_scores_[0].cpu().numpy(), pred_detections_[0].cpu().numpy())
    
    
    
class FastRCNN():
    def __init__(self, RPN_config, FastRCNN_config, TRAIN_config, TEST_config, DEMO_config, gpu_id):
        self.RPN_config = RPN_config
        self.FastRCNN_config = FastRCNN_config
        self.TRAIN_config = TRAIN_config
        self.TEST_config = TEST_config
        self.DEMO_config = DEMO_config
        self.gpu_id = gpu_id
        
        self.model = fast_rcnn.FastRCNN(RPN_config, FastRCNN_config, gpu_id)
        self.rpn_cls_losses = []
        self.rpn_loc_losses = []
        self.roi_cls_losses = []
        self.roi_loc_losses = []
        self.best_mAP = 0
        
    def train(self, train_loader, test_loader):
        params = []
        for key, value in dict(self.model.named_parameters()).items():
            if value.requires_grad:
                if 'bias' in key: params += [{'params': [value], 
                                              'lr': self.TRAIN_config['lr'] * 2, 
                                              'weight_decay': 0}]
                else: params += [{'params': [value], 
                                  'lr': self.TRAIN_config['lr'], 
                                  'weight_decay': self.TRAIN_config['weight_decay']}]
                    
        optimizer = optim.SGD(params, momentum=self.TRAIN_config['momentum'])
        scheduler = optim.lr_scheduler.MultiStepLR(optimizer, self.TRAIN_config['milestones'])
        
        self.model.train()
        for epoch in range(self.TRAIN_config['epochs']):
            print('Epoch {} Started...'.format(epoch+1))
            for index, (images, labels, bboxs) in enumerate(train_loader):
                images = images.clone().detach().cuda()
                print("targets: ", bboxs)
                # box_restore = restore_box(targets[0], images.shape[-2:])
                # xmin_mask, ymin_mask, xmax_mask, ymax_mask, label = box_restore[0]
                # print("box restore: ", box_restore)
                # for PGD
                alpha= 500
                alpha = 2000
                eps = 1
                # for FGSM
                # alpha = 0.05
                # alpha = 0.2
                steps= 200
                random_start = False
                eps_for_division=1e-10
                adv_images = images.clone().detach()
                print(adv_images.shape)

                # masks = torch.zeros_like(adv_images)
                # masks[:, :, 378:482, 118:490] = 1
                pos = [[199, 219], [443, 219], [550, 330.5], [83.5, 330.5]]
                
                # pos = [[xmin_mask.item(), ymin_mask.item()], [xmax_mask.item(), ymin_mask.item()], 
                    #    [xmax_mask.item(), ymax_mask.item()], [xmin_mask.item(), ymax_mask.item()]]
                mask_array = add_mask_via_polyfill(pos)
                masks = torch.Tensor(mask_array).int().cuda()
                
                if random_start:
                    # Starting at a uniformly random point
                    adv_images = adv_images + masks * torch.empty_like(adv_images).uniform_(
                        -eps, eps
                    )
                    adv_images = torch.clamp(adv_images, min=0, max=1).detach()

                for step in range(steps):

                    # Get adversarial images
                    adv_images.requires_grad = True
                    
                    rpn_cls_loss, rpn_loc_loss, roi_cls_loss, roi_loc_loss, _, _, _ = self.model(adv_images, labels, bboxs)
                    rpn_cls_loss, rpn_loc_loss, roi_cls_loss, roi_loc_loss = rpn_cls_loss * 0.1, rpn_loc_loss * 10, roi_cls_loss * 0.1, roi_loc_loss * 10
                    
                    if roi_loc_loss != None: train_loss = rpn_cls_loss  + rpn_loc_loss + roi_cls_loss+ roi_loc_loss
                    else: train_loss = rpn_cls_loss + rpn_loc_loss + roi_cls_loss 

                    # Update adversarial images
                    if step % 20 == 0:
                        print("Loss: ", train_loss.item())
                    grad = torch.autograd.grad(
                        train_loss, adv_images, retain_graph=False, create_graph=False
                    )[0]
                    grad_norms = (
                        torch.norm(grad.view(1, -1), p=2, dim=1)
                        + eps_for_division
                    )  # nopep8
                    
                    grad = grad / grad_norms.view(1, 1, 1, 1)
                    # print("mask shape", masks.shape)
                    # print(f"{grad.shape}, {masks.shape}")
                    grad = grad * masks
                    # adv_images = adv_images.detach() - alpha * grad
                    adv_images = adv_images.detach() - alpha * grad.sign()

                    delta = adv_images - images
                    delta = torch.clamp(delta, min=-eps, max=eps)
                    # delta_norms = torch.norm(delta.view(1, -1), p=2, dim=1)
                    # factor = eps / delta_norms
                    # factor = torch.min(factor, torch.ones_like(delta_norms))
                    # delta = delta * factor.view(-1, 1, 1, 1)
                    adv_images = torch.clamp(images + delta, min=0, max=1).detach()
                    # adv_images = torch.clamp(adv_images, min=0, max=1).detach()

                    if step == steps-1:
                        print("save_PGD_image, index: ", index)
                        # print(adv_images - images)
                        to_pil = ToPILImage()
                        # image = to_pil(x)
                        for i in range(adv_images.size(0)):
                            single_image = adv_images[i]  # 选择第 i 张图像
                            single_image = single_image.squeeze(0)  # 转换为 (28, 28)
                            image = to_pil(single_image)  # 转换为 PIL 图像
                            # image.save(f"image_{i}.png")  # 保存图像
                            image.save(f"./adv_imgs/robot_cleaner/{index}.jpg")
            os._exit()
            
                    
    def val(self, test_loader):
        self.model.eval()
        with torch.no_grad():
            pred_bboxs, pred_labels, pred_scores = [], [], []
            gt_labels, gt_bboxs = [], []
            
            for images, gt_labels_, gt_bboxs_ in test_loader:
                _, _, _, _, pred_labels_, pred_scores_, pred_detections_ = self.model(images)
                gt_labels.append(gt_labels_.view(-1))
                gt_bboxs.append(gt_bboxs_.view(-1, 4))
                
                pred_labels.append(pred_labels_.view(-1))
                pred_scores.append(pred_scores_.view(-1))
                pred_bboxs.append(pred_detections_.view(-1, 4))
        
        self.model.train()
        mAP = voc_eval(pred_bboxs, pred_labels, pred_scores, gt_bboxs, gt_labels, 
                       self.TEST_config['num_classes'], self.TEST_config['iou_thresh'], self.TEST_config['use_07_metric'])
        return mAP
    
    def demo(self, image_dir):
        self.model.eval()
        with torch.no_grad():
            image = Image.open(image_dir).convert('RGB')
            print("predict image size: ", image.size)
            
            # image = transforms.Resize(size=self.DEMO_config['min_size'])(image)
            image = transforms.Resize(size=(360,640))(image)
            image_tensor = transforms.ToTensor()(image)
            image_norm_tensor = image_tensor
            # image_norm_tensor = transforms.Normalize(mean=self.DEMO_config['mean'], std=self.DEMO_config['std'])(image_tensor)
            print("predict image size: ", image_norm_tensor.shape)
            self.model.FastRCNN.score_thresh = self.DEMO_config['score_thresh']
            _, _, _, _, pred_labels_, pred_scores_, pred_detections_ = self.model(image_norm_tensor[None, :, :, :])
            
        return (image, pred_labels_[0].cpu().numpy(), pred_scores_[0].cpu().numpy(), pred_detections_[0].cpu().numpy())