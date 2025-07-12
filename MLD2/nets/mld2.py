import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as tvf

RGB_mean = [0.485, 0.456, 0.406]
RGB_std = [0.229, 0.224, 0.225]
norm_RGB = tvf.Compose([tvf.ToTensor(), tvf.Normalize(mean=RGB_mean, std=RGB_std)])

class BaseNet(nn.Module):
    def softmax(self, ux):
        if ux.shape[1] == 1:
            x = F.softplus(ux)
            return x / (1 + x)  # for sure in [0,1], much less plateaus than softmax
        elif ux.shape[1] == 2:
            return F.softmax(ux, dim=1)[:, 1:2]

    def normalize(self, x, urepeatability):
        return dict(
                descriptors=F.normalize(x, p=2, dim=1),
                repeatability=self.softmax(urepeatability),
            )

    def forward_one(self, x):
        raise NotImplementedError()

    def forward(self, imgs, **kw):
        res = [self.forward_one(img) for img in imgs]
        # merge all dictionaries into one
        res = {k: [r[k] for r in res if k in r] for k in {k for r in res for k in r}}
        return dict(res, imgs=imgs, **kw)



class PatchNet(BaseNet):

    def __init__(self, inchan=3, dilated=True, dilation=1, bn=True, bn_affine=False):
        BaseNet.__init__(self)
        self.inchan = inchan
        self.curchan = inchan
        self.dilated = dilated
        self.dilation = dilation
        self.bn = bn
        self.bn_affine = bn_affine
        self.ops = nn.ModuleList([])


    def forward_one(self, x):
        assert self.ops, "You need to add convolutions first"
        for n, op in enumerate(self.ops):
            x = op(x)
        return self.normalize(x)



class Fast_Quad_L2Net(PatchNet):

    def __init__(self, dim=128, mchan=4, relu22=False, downsample_factor=2, **kw):
        PatchNet.__init__(self, **kw)
        self.ops_1 = nn.ModuleList([])
        self.ops_2 = nn.ModuleList([])
        self.ops_3 = nn.ModuleList([])

        self.ops.append(nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, dilation=1))
        self.ops.append(nn.ReLU(inplace=True))

        self.ops.append(nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, dilation=1))
        self.ops.append(nn.BatchNorm2d(32, affine=False))
        self.ops.append(nn.ReLU(inplace=True))

        self.ops_1.append(nn.MaxPool2d(kernel_size=2))
        self.ops_1.append(nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, dilation=1))
        self.ops_1.append(nn.ReLU(inplace=True))

        self.ops_1.append(nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, dilation=1))
        self.ops_1.append(nn.BatchNorm2d(64, affine=False))
        self.ops_1.append(nn.ReLU(inplace=True))

        self.ops_2.append(nn.MaxPool2d(kernel_size=2))
        self.ops_2.append(nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, dilation=1))
        self.ops_2.append(nn.ReLU(inplace=True))

        self.ops_2.append(nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=2, dilation=2))
        self.ops_2.append(nn.ReLU(inplace=True))


        self.ops_3.append(nn.Conv2d(64 + 128, 128, kernel_size=2, stride=1, padding=1, dilation=2))
        self.ops_3.append(nn.BatchNorm2d(128, affine=False))
        self.ops_3.append(nn.Conv2d(128, 128, kernel_size=2, stride=1, padding=2, dilation=4))
        self.ops_3.append(nn.BatchNorm2d(128, affine=False))
        self.ops_3.append(nn.Conv2d(128, 128, kernel_size=2, stride=1, padding=4, dilation=8))
        self.ops_3.append(torch.nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False))


        self.upsample = torch.nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.out_dim = dim

class MLD2_Net(Fast_Quad_L2Net):

    def __init__(self, **kw):
        Fast_Quad_L2Net.__init__(self, **kw)
        self.clf = nn.Conv2d(self.out_dim, 2, kernel_size=1)
        self.sal = nn.Conv2d(self.out_dim, 1, kernel_size=1)


    def forward_one(self, x):
        assert self.ops, "You need to add convolutions first"
        for op in self.ops:
            x = op(x)
        x1 = x
        for op in self.ops_1:
            x1 = op(x1)
        x2 = x1
        for op in self.ops_2:
            x2 = op(x2)
        x3 = torch.cat([x1,self.upsample(x2)],dim=1)
        x4 = x3
        for op in self.ops_3:
            x4 = op(x4)
        x = x4

        repeatability = self.sal(x ** 2)

        return self.normalize(x, repeatability)


if __name__ == '__main__':
    from torch.backends import cudnn
    import tqdm
    import numpy as np
    cudnn.benchmark = True
    device = torch.device('cuda')
    repetitions = 300

    # load model
    checkpoint = torch.load(
        '../weights/mld2_v1.pt')
    net = MLD2_Net()
    weights = checkpoint['state_dict']
    net.load_state_dict({k.replace('module.', ''): v for k, v in weights.items()})
    model = net.eval().to(device)
    dummy_input = torch.randn(1, 3, 640, 480).to(device)

    # test model running speed
    print('warm up ...\n')
    with torch.no_grad():
        for _ in range(100):
            _ = model([dummy_input])
    torch.cuda.synchronize()
    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    timings = np.zeros((repetitions, 1))

    print('testing ...\n')
    with torch.no_grad():
        for rep in tqdm.tqdm(range(repetitions)):
            starter.record()
            _ = model([dummy_input])
            ender.record()
            torch.cuda.synchronize()
            curr_time = starter.elapsed_time(ender)
            timings[rep] = curr_time

    avg = timings.sum() / repetitions
    print('\navg={} ms\n'.format(avg))