"""Versioned MaskNet inference shared by validation and the Studio predictor."""
import torch


def run_mask_model(model,inputs,fusion='single'):
    if fusion not in ('single','mean_rgb_rgbd'):raise ValueError('Không nhận dạng cách kết hợp đầu ra MaskNet.')
    count=len(inputs);paired=fusion=='mean_rgb_rgbd'
    if paired:
        if inputs.shape[1]!=7:raise ValueError('Kết hợp RGB/RGB-D cần 7 kênh.')
        rgb=inputs.clone();rgb[:,4:]=0
        inputs=torch.cat((inputs,rgb),0)
    output=model(inputs);logits=output['mask'] if isinstance(output,dict) else output
    probability=logits.sigmoid()
    if paired:probability=(probability[:count]+probability[count:])*.5
    if isinstance(output,dict):output={key:value[:count] for key,value in output.items()}
    return probability,output
