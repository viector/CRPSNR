import torch
import numpy as np
import os
import glob
import math
from PIL import Image
from tqdm import tqdm


def find_cluster_inter(cluster_preds_current,cluster_preds_ref,cluster_value_current=None,cluster_value_ref=None):
    reference_cluster_inter_map = torch.zeros_like(cluster_preds_ref).float()
    for idx_class in range(1,27):
        for idx_batch in range(cluster_preds_current.shape[0]):
            cluster_preds_current_batch = cluster_preds_current[idx_batch:idx_batch+1]
            cluster_preds_reference_batch = cluster_preds_ref[idx_batch:idx_batch+1]
            if cluster_value_current is not None:
                cluster_value_current_batch = cluster_value_current[idx_batch:idx_batch+1]
                cluster_value_reference_batch = cluster_value_ref[idx_batch:idx_batch+1]
            if idx_class in cluster_preds_current_batch and idx_class in cluster_preds_reference_batch:
                if cluster_value_current is not None:
                    mean_value_current = cluster_value_current_batch[cluster_preds_current_batch==idx_class].mean()
                    value_ref = cluster_value_reference_batch[cluster_preds_reference_batch==idx_class]
                else:
                    mean_value_current = 1
                    value_ref = 1
                
                reference_cluster_inter_map[idx_batch:idx_batch+1][cluster_preds_reference_batch==idx_class]=mean_value_current * value_ref  


    return reference_cluster_inter_map


def save_cluster_intermap(I_current_rgb,I_reference_rgb,stego):
    
    I_current_rgb = I_current_rgb.cuda(non_blocking=True)
    I_reference_rgb = I_reference_rgb.cuda(non_blocking=True)

    
    _,cluster_preds_current = stego.my_app(I_current_rgb,mode_unsupervised=True)  # 8 256 256
    _,cluster_preds_ref = stego.my_app(I_reference_rgb,mode_unsupervised=True)
    
    cluster_intermap = find_cluster_inter(cluster_preds_current,cluster_preds_ref) * 255. # b 256 256
    
    return cluster_intermap

def compare_psnr_with_intermap(img1,img2,cluster_intermap,data_range=255.):
    # img1 img2 numpy.array
    img1 = img1.astype(np.float32)
    img2 = img2.astype(np.float32)
    square = (img1 - img2)**2 * cluster_intermap # inter class be 1, unrelated region be 0

    sum_cluster_intermap = np.sum(cluster_intermap)
    if sum_cluster_intermap < 1:
        return 0
    else:
        mse = np.sum(square) / sum_cluster_intermap
    if mse < 1e-10:
        print("very low mse, may be wrong")
        return 100
    psnr = 20*math.log10(data_range / math.sqrt(mse))
    return psnr

def get_crpsnr(croped_reference_img_path,predicted_reference_image_path,cluster_intermap_path,special_image=None):

    croped_imgs = sorted(glob.glob(os.path.join(croped_reference_img_path,"*.png"))+glob.glob(os.path.join(croped_reference_img_path,"*.jpg")))
    predicted_imgs = sorted(glob.glob(os.path.join(predicted_reference_image_path,"*.png"))+glob.glob(os.path.join(predicted_reference_image_path,"*.jpg")))
    if cluster_intermap_path:
        cluster_intermaps = sorted(glob.glob(os.path.join(cluster_intermap_path,"*.png"))+glob.glob(os.path.join(cluster_intermap_path,"*.jpg")))
        print("got images:",len(croped_imgs),len(predicted_imgs),len(cluster_intermaps))
        assert len(croped_imgs)==len(predicted_imgs) and len(croped_imgs)==len(cluster_intermaps),"%d,%d,%d"%(len(croped_imgs),len(predicted_imgs),len(cluster_intermaps))
    else:
        print("None intermap mode!")
    psnr = 0
    non_inter_cases=0
    for i in tqdm(range(len(croped_imgs))):
        croped_img = np.array(Image.open(croped_imgs[i]).convert("RGB"))
        predicted_img = Image.open(predicted_imgs[i]).convert("RGB")
        if predicted_img.size[0] != 256:
            predicted_img = predicted_img.resize((256,256),3)
            if i < 1:
                print("resize to 256")
        predicted_img = np.array(predicted_img)
        if cluster_intermap_path:
            cluster_intermap = np.array(Image.open(cluster_intermaps[i]).convert("RGB")) # H W C
            cluster_intermap[cluster_intermap<127.5]=0
            cluster_intermap[cluster_intermap>=127.5]=1
        else:
            cluster_intermap = np.ones_like(croped_img)
        _psnr=compare_psnr_with_intermap(croped_img,predicted_img,cluster_intermap,data_range=255.)
        if special_image is not None and i == special_image:
            print("special image %d in %s CRPSNR: %f"%(special_image,predicted_reference_image_path.split('/')[3],_psnr))
            return _psnr
        if _psnr == 0:
            non_inter_cases+=1
        else:
            psnr+=_psnr

    psnr = psnr / (len(croped_imgs)-non_inter_cases)
    print("psnr:",psnr,"non_inter_cases:",non_inter_cases)
    return psnr

def get_crpsnr_dir(special_image):
    dir_list = [
                "/dataset_to_be_compared"
                ]
    special_image=None # test one distinct image
    for val_output_path_ref in dir_list:
        print("Evaluating:",val_output_path_ref)
        psnr = get_crpsnr("path-to-gt-reference-image",
                        val_output_path_ref,
                        "path-to-cluster-intersecting-mask",
                        special_image=special_image)

if __name__ == "__main__":
    get_crpsnr_dir()
