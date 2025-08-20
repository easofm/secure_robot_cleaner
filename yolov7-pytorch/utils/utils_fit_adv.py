import os

import torch
import torch.nn as nn
from tqdm import tqdm
from torchvision.transforms import ToPILImage
import numpy as np
from utils.utils import get_lr
import cv2


def restore_box(box, input_shape):
    box_restore = torch.zeros_like(box)
    print("input shape", input_shape)
    box_restore[:, [0, 2]] = box[:, [0, 2]] * input_shape[1]  
    box_restore[:, [1, 3]] = box[:, [1, 3]] * input_shape[0]  


    box_restore[:, 0:2] = box_restore[:, 0:2] - box_restore[:, 2:4] / 2 
    box_restore[:, 2:4] = box_restore[:, 0:2] + box_restore[:, 2:4]     

    return box_restore

def add_mask_via_polyfill(pos):
    array = np.zeros((640, 640), dtype=np.uint8)

    trapezoid = np.array(pos, dtype=np.float32)

    trapezoid = np.int32(trapezoid)

    cv2.fillPoly(array, [trapezoid], 1)

    array_expanded = np.stack([array] * 3, axis=0)  # 复制到3个通道
    array_expanded = np.expand_dims(array_expanded, axis=0) 

    return array_expanded

# PGD attack
def fit_one_epoch(model_train, model, ema, yolo_loss, loss_history, eval_callback, optimizer, epoch, epoch_step, epoch_step_val, gen, gen_val, Epoch, cuda, fp16, scaler, save_period, save_dir, local_rank=0):
    loss        = 0
    val_loss    = 0
   
    model_train.eval()
    # get one batch of data
    print(len(gen_val.dataset))
    for index, batch in enumerate(gen_val):
        # if index == 3:
        #     return 0
        images, targets = batch[0], batch[1]
        with torch.no_grad():
            if cuda:
                images  = images.cuda(local_rank)
                targets = targets.cuda(local_rank)
                
        images = images.clone().detach().cuda(local_rank)
        print("targets: ", targets)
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
        eps = 0.3
        # for FGSM
        # alpha = 0.05
        # alpha = 0.2
        steps= 80
        random_start = False
        eps_for_division=1e-10
        loss = nn.CrossEntropyLoss()
        adv_images = images.clone().detach()

        # masks = torch.zeros_like(adv_images)
        # masks[:, :, 378:482, 118:490] = 1
        # perspective transform
        pos = [[200, 359.5], [390, 360.5], [550, 471], [83.5, 471]]
        # pos = [[83.5, 359], [550,359], [550,471], [83.5,471]]
        
        # pos for adv images of rectangle
        # 233, 359.0000, 391.0000, 471.0000
        # pos = [233, 359], [391,359], [391,471], [233, 471]
        
        # pos = [[xmin_mask.item(), ymin_mask.item()], [xmax_mask.item(), ymin_mask.item()], 
            #    [xmax_mask.item(), ymax_mask.item()], [xmin_mask.item(), ymax_mask.item()]]
        mask_array = add_mask_via_polyfill(pos)
        masks = torch.Tensor(mask_array).int().cuda(local_rank)

        if random_start:
                # Starting at a uniformly random point
                adv_images = adv_images + masks * torch.empty_like(adv_images).uniform_(
                    -eps, eps
                )
                adv_images = torch.clamp(adv_images, min=0, max=1).detach()

        for step in range(steps):

            # Get adversarial images
            adv_images.requires_grad = True
            
            # image = adv_images[0].clone().detach().cpu()
            # image = image.numpy() * 255
            # print(image.shape)
            # im = Image.fromarray(image.astype(np.uint8).transpose(1, 2, 0))
            # # file_name = 'pic.png'
            # # im.save(file_name)

            # Calculate loss
            outputs = model_train(adv_images)

            loss_value_all  = 0
            loss_value      = yolo_loss(outputs, targets, adv_images)
            loss_value_all += loss_value
            
            if step % 20 == 0:
                print("Loss: ", loss_value_all.item(), outputs[1].shape)
            grad = torch.autograd.grad(
                loss_value_all, adv_images, retain_graph=False, create_graph=False
            )[0]
            grad_norms = (
                torch.norm(grad.view(1, -1), p=2, dim=1)
                + eps_for_division
            )  # nopep8
            grad = grad / grad_norms.view(1, 1, 1, 1)
            # print("mask shape", masks.shape)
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
                # save_dir = f'./adv_imgs/ablation/rectangle/delta_{eps}/robot_cleaner'
                # save_dir = f'./adv_imgs/ablation/GPatch/delta_{eps}/robot_cleaner'
                save_dir = f'./adv_imgs/ablation/loss/delta_{eps}/robot_cleaner'
                if not os.path.exists(save_dir):
                    os.makedirs(save_dir)
                to_pil = ToPILImage()
                # image = to_pil(x)
                for i in range(adv_images.size(0)):
                    single_image = adv_images[i]  # 选择第 i 张图像
                    single_image = single_image.squeeze(0)  # 转换为 (28, 28)
                    image = to_pil(single_image)  # 转换为 PIL 图像
                    # image.save(f"image_{i}.png")  # 保存图像
                    # image.save(f"./adv_imgs/robot_cleaner/{index}.jpg")
                    image.save(os.path.join(save_dir, f"{index}.jpg"))
            # if index == 10:
                # os._exit(0)
    os._exit(0)