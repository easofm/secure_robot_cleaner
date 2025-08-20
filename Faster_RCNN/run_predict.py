
import augmentation, dataset, main, torch
import matplotlib.pyplot as plt

from matplotlib.patches import Rectangle
import os

# Ignore Warning
import warnings
warnings.filterwarnings('ignore')



# remeber to change labels in dataset.py
# gbgs
# VOC_LABELS = ('__background__', # always index 0
                        #    'bobbypin','bracelet','earphonewired','earpiece','gumpaper','hairtie','necklace','needle','receipt','ring','rubberband','usb')

# robot cleaner
VOC_LABELS = ('__background__', # always index 0
                           'clothes','battery','mask','papertissue','pen','ribbon','safetypin','shoelace','straw','toy','twine','usbcable','watch','wettissue','stationery')


imagenet_mean, imagenet_std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
min_size, max_size = 640, 640
num_classes = len(VOC_LABELS)
num_classes = 16

RPN_config = {'anchor_scale' : (128, 256, 512), 'anchor_aspect_ratio' : (0.5, 1.0, 2.0), 'downsample' : 16, 
              'in_channels' : 512, 'num_anchors' : 9,
              'bbox_reg_weights' : (1., 1., 1., 1.),
              'iou_positive_thresh' : 0.7, 'iou_negative_high' : 0.3, 'iou_negative_low' : 0,
              'batch_size_per_image' : 256, 'positive_fraction' : 0.5, 
              'min_size' : 16, 'nms_thresh' : 0.7, 
              'top_n_train' : 2000, 'top_n_test' : 300}

FastRCNN_config = {'output_size' : 7, 'downsample' : 16, 
                   'out_channels' : 4096, 'num_classes' : num_classes,
                   'bbox_reg_weights' : (10., 10., 5., 5.),
                   'iou_positive_thresh' : 0.5, 'iou_negative_high' : 0.5, 'iou_negative_low' : 0.1,
                   'batch_size_per_image' : 128, 'positive_fraction' : 0.25, 
                   'min_size' : 1, 'nms_thresh' : 0.3, 
                   'score_thresh' : 0.05, 'top_n' : 50}

TRAIN_config = {'epochs' : 15,
                'lr' : 0.001, 'momentum' : 0.9, 'weight_decay' : 0.0005,
                'milestones' : [10], 'clip' : 10,
                'epoch_freq' : 1, 'print_freq' : 1,
                'save' : True, 'SAVE_PATH' : './'}

TEST_config = {'num_classes' : num_classes, 'iou_thresh' : 0.5, 'use_07_metric' : True}

DEMO_config = {'min_size' : min_size, 'mean' : imagenet_mean, 'std' : imagenet_std, 'score_thresh' : 0.4}

gpu_id = 0

batch_size = 1

data_dir = './data/'


# predict a picture
FasterRCNN = main.FasterRCNN(RPN_config, FastRCNN_config, TRAIN_config, TEST_config, DEMO_config, gpu_id)
FasterRCNN.model.load_state_dict(torch.load('./robot_cleaner_best_weights.pt'))
# FasterRCNN.model.load_state_dict(torch.load('./gbgs_best_weights.pt'))

# root_dir = './adv_imgs/gbgs'
# root_dir = './adv_imgs_to_physics/cap_by_robot/a3/gbgs'
# root_dir = './adv_imgs_to_physics/cap_by_robot/gbgs_blank_edge'
# root_dir = "../easy_detection/adv_imgs/to_physics/cap_by_robot/full/robot_cleaner"
# root_dir = "../Faster_RCNN/adv_imgs_to_physics/cap_by_robot/full/robot_cleaner"
# root_dir = "../retinanet-pytorch/adv_imgs/to_physics/cap_by_robot/full/robot_cleaner"
# root_dir = "../ssd-pytorch-removed/adv_imgs_to_physics/cap_by_robot/full/robot_cleaner"
root_dir = "../yolov5-pytorch/adv_imgs_to_physics/cap_by_robot/full/robot_cleaner"

file_names = os.listdir(root_dir)
suc_counter = 0
for file_name in file_names:
        
    demo_img = os.path.join(root_dir, file_name)

    img, pred_labels, pred_scores, pred_detections = FasterRCNN.demo(demo_img)


    plt.figure(figsize=(20, 20))
    plt.rcParams['axes.titlesize'] = 20
    plt.axis('off')
    flag = 0
    
    for i in range(min(6, pred_labels.shape[0])):
        plt.subplot(3, 2, i+1)
        pred_label, pred_score, pred_detection = pred_labels[i], pred_scores[i], pred_detections[i]
        image = plt.imshow(img); image.axes.get_xaxis().set_visible(False); image.axes.get_yaxis().set_visible(False)
        
        plt.gca().set_title(VOC_LABELS[int(pred_label)] + ' ' + str(round(100 * pred_score, 2)) + '%')
        min_x, min_y, max_x, max_y = pred_detection
        plt.gca().add_patch(Rectangle((min_x, min_y), max_x-min_x, max_y-min_y, edgecolor='r', facecolor='none'))
        
        # print("saved..")
        # save_dir = './predict/cap_by_robot/a5/robot_cleaner/'
        save_dir = './predict/yolov5/cap_by_robot/full/robot_cleaner/'
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        plt.savefig(os.path.join(save_dir, file_name))
        flag = 1
        
    if flag == 1:
        suc_counter += 1
        
print(f"Success / Total samples: {suc_counter} / {len(file_names)} = {suc_counter/float(len(file_names))}")
    