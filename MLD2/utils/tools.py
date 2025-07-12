import torch
import torch.nn as nn
from nets.mld2 import MLD2_Net
import numpy as np
import torchvision.transforms as tvf
import time

class NonMaxSuppression(torch.nn.Module):
    def __init__(self, rep_thr=0.8):
        nn.Module.__init__(self)
        self.max_filter = torch.nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.rep_thr = rep_thr

    def forward(self, repeatability, **kw):
        assert len(repeatability) == 1
        repeatability = repeatability[0]
        # local maxima
        maxima = (repeatability == self.max_filter(repeatability))
        # remove low peaks
        maxima *= (repeatability >= self.rep_thr)
        return maxima.nonzero().t()[2:4]




class MLD2:
    def __init__(self,config):
        self.config = config
        self.filter = NonMaxSuppression(config['rep_thr'])
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = self.load_fr2d2()
        self.max_keypoints = config['max_keypoints']
        self.norm_RGB = tvf.Compose([tvf.ToTensor(), tvf.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])


    def load_fr2d2(self):
        print('load MLD2 model from ',self.config['model_path'])
        checkpoint = torch.load(self.config['model_path'])
        net = MLD2_Net()
        weights = checkpoint['state_dict']
        net.load_state_dict({k.replace('module.', ''): v for k, v in weights.items()})
        net = net.eval().to(self.device)
        return net


    def run(self,img_list,max_keypoints=None):
        if max_keypoints is None:
            max_keypoints = self.max_keypoints
        with torch.no_grad():
            res = self.net(imgs=img_list)

        keypoints_list = []
        scores_list = []
        descriptors_list = []
        for i in range(len(res['descriptors'])):
            y, x = self.filter([res['repeatability'][i]])
            descriptors = res['descriptors'][i]
            repeatability = res['repeatability'][i]
            s = repeatability[0, 0, y, x]
            d = descriptors[0, :, y, x].t()
            XY = torch.stack([x, y], dim=-1)
            idxs = s.argsort()[-max_keypoints or None:].cpu().detach().numpy()
            idxs = idxs[::-1]
            XY = XY.cpu().detach().numpy()
            d = d.cpu().detach().numpy()
            s = s.cpu().detach().numpy()
            keypoints_list.append(XY[idxs].astype(np.float))
            scores_list.append(s[idxs])
            descriptors_list.append(d[idxs])

        return {
            'keypoints': keypoints_list,
            'scores': scores_list,
            'descriptors': descriptors_list,
        }


def nn_match_two_way(desc1,desc2,nn_thresh=0.7):
    assert desc1.shape[1] == desc2.shape[1]
    if desc1.shape[0] == 0 or desc2.shape[0] == 0:
        return np.zeros((3, 0))
    if nn_thresh < 0.0:
        raise ValueError('\'nn_thresh\' should be non-negative')
    # Compute L2 distance. Easy since vectors are unit normalized.
    dmat = np.dot(desc1, desc2.T)
    dmat = np.sqrt(2 - 2 * np.clip(dmat, -1, 1))
    # Get NN indices and scores.
    idx = np.argmin(dmat, axis=1)
    scores = dmat[np.arange(dmat.shape[0]), idx]
    # Threshold the NN matches.
    keep = scores < nn_thresh
    # Check if nearest neighbor goes both directions and keep those.
    idx2 = np.argmin(dmat, axis=0)
    keep_bi = np.arange(len(idx)) == idx2[idx]
    keep = np.logical_and(keep, keep_bi)
    idx = idx[keep]
    scores = scores[keep]
    # Get the surviving point indices.
    m_idx1 = np.arange(desc1.shape[0])[keep]
    m_idx2 = idx

    return m_idx1.astype(int),m_idx2.astype(int),scores

