import numpy as np
import cv2
from utils.tools import MLD2,nn_match_two_way
import copy
import time
import cv2.cuda
import torchvision.transforms as tvf
import torch


class VisualTracker:
    def __init__(self,config,cams=None):
        self.config = config
        self.show_img = config['show_img']
        self.max_trackpoints = config['max_trackpoints']
        self.cams = cams
        # Variables required for model inference
        self.model = MLD2(config)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.mean = torch.tensor([0.485, 0.456, 0.406]).to(self.device)
        self.std = torch.tensor([0.229, 0.224, 0.225]).to(self.device)
        # Variables required by the basic framework
        self.allfeature_cnt = 0
        self.max_match_error = config['max_match_error']
        self.pre_frame_l = {
            'PointID': np.array([], dtype=int),
            'keyPoint': np.zeros((3, 0)),
            'descriptors': np.zeros((128, 0)),
        }
        self.cur_frame_l = {
            'PointID': np.array([], dtype=int),
            'keyPoint': np.zeros((3, 0)),
            'descriptors': np.zeros((128, 0)),
        }
        self.first_frame = True
        self.pre_time = 0
        self.cur_time = 0
        self.pre_img = None
        self.cur_img = None
        self.frame_count = 0
        # Variables required for adaptive matching fusion
        self.pre_position = np.zeros(3)
        self.cur_position = np.zeros(3)
        self.pre_frame = 0
        self.LK_index = []
        self.adp_min_offset = config['adp_min_offset']
        self.adp_max_frame = config['adp_max_frame']
        # Total time, image preprocessing time, optical flow method time, model inference time
        self.time_cost = None


    def readImg(self,img_gray,frame_time=None):
        '''
        Input a frame of image, extract and track features
        :param img_gray: Grayscale picture
        :param frame_time: current timestamp
        :return: [success,img]
        '''
        print('*' * 30)
        self.time_cost = [time.time()]*4

        self.frame_count += 1
        H, W = img_gray.shape[:2]
        H, W = H // self.config['scale'] // 4 * 4, W // self.config['scale'] // 4 * 4
        img_gray = cv2.resize(img_gray, (W, H))
        self.cur_img = img_gray
        self.cur_time = frame_time
        img_bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

        # Model forward inference
        self.time_cost[1] = time.time()
        img_tensor = torch.from_numpy(img_bgr.transpose(2, 0, 1))
        img_tensor = img_tensor.to(self.device) / 255
        img_tensor = tvf.Normalize(mean=self.mean, std=self.std)(img_tensor)
        img_tensor = torch.unsqueeze(img_tensor, dim=0)
        self.time_cost[1] = time.time() - self.time_cost[1]
        self.time_cost[3] = time.time()
        res = self.model.run([img_tensor])
        self.cur_frame_l['keyPoint'] = res['keypoints'][0]
        self.cur_frame_l['descriptors'] = res['descriptors'][0]
        self.time_cost[3] = time.time() - self.time_cost[3]

        # first frame
        if self.first_frame:
            self.first_frame = False
            self.allfeature_cnt = len(self.cur_frame_l['keyPoint'])
            self.cur_frame_l['PointID'] = np.arange(self.allfeature_cnt)
            self.pre_frame_l = self.cur_frame_l.copy()
            self.pre_time = self.cur_time
            self.pre_img = self.cur_img
            return False, img_bgr

        # other frames
        idx1, idx2, scores = nn_match_two_way(
            self.cur_frame_l['descriptors'], self.pre_frame_l['descriptors'])
        keypoints_nums, nn_match = len(self.cur_frame_l['keyPoint']), len(idx1)
        print('Current frame is {}\nPrevious frame has features {}\nCurrent frame extracts features {}\nNN matching has features {}'.format(
            self.frame_count, len(self.pre_frame_l['keyPoint']), keypoints_nums, nn_match
        ))

        # Optical flow matching
        self.time_cost[2] = time.time()
        self.cur_frame_l['PointID'] = np.ones(keypoints_nums, dtype=int) * -1
        p0 = self.pre_frame_l['keyPoint'].astype(np.float32)[idx2]
        p1_NN = self.cur_frame_l['keyPoint'].astype(np.float32)[idx1]
        p1_LK, st, err = cv2.calcOpticalFlowPyrLK(self.pre_img,
                                                  self.cur_img, p0, None,
                                                  winSize=(21, 21), maxLevel=3)
        self.time_cost[2] = time.time() - self.time_cost[2]

        # matching fusion
        LK_NN_match = 0
        kpt_old = []
        kpt_new = []
        for i, s in enumerate(st.reshape((-1))):
            if s == 1:
                kpt2_lk = p1_LK[i]
                kpt2_nn = p1_NN[i]
                if abs((kpt2_lk - kpt2_nn).mean()) < self.max_match_error:
                    self.cur_frame_l['PointID'][idx1[i]] = self.pre_frame_l['PointID'][idx2[i]]
                    LK_NN_match += 1
                    kpt_old.append(p0[i])
                    kpt_new.append(kpt2_nn)
        print('Matching fusion has features {}'.format(LK_NN_match))
        # Adjust the error if too few features match
        if nn_match - LK_NN_match > 30:
            kpt_old = []
            kpt_new = []
            LK_NN_match = 0
            for i, s in enumerate(st.reshape((-1))):
                if s == 1:
                    kpt2_lk = p1_LK[i]
                    kpt2_nn = p1_NN[i]
                    if abs((kpt2_lk - kpt2_nn).mean()) < 25:
                        self.cur_frame_l['PointID'][idx1[i]] = self.pre_frame_l['PointID'][idx2[i]]
                        LK_NN_match += 1
                        kpt_old.append(p0[i])
                        kpt_new.append(kpt2_nn)
            print('After adjusting the error, matching and fusion have features {}'.format(LK_NN_match))

        # Divide features into tracked and emerging
        vecPoint_new = []
        vecPoint_tracked = []
        Descr_new = []
        Descr_tracked = []
        PointID_tracked = []
        for i in range(keypoints_nums):
            if self.cur_frame_l['PointID'][i] == -1:
                vecPoint_new.append(self.cur_frame_l['keyPoint'][i])
                Descr_new.append(self.cur_frame_l['descriptors'][i])
            else:
                vecPoint_tracked.append(self.cur_frame_l['keyPoint'][i])
                PointID_tracked.append(self.cur_frame_l['PointID'][i])
                Descr_tracked.append(self.cur_frame_l['descriptors'][i])
        diff_n = self.max_trackpoints - LK_NN_match
        if diff_n > 0:
            if len(vecPoint_new) >= diff_n:
                vecPoint_tracked += vecPoint_new[:diff_n]
                PointID_tracked += list(range(self.allfeature_cnt,self.allfeature_cnt + diff_n))
                Descr_tracked += Descr_new[:diff_n]
                self.allfeature_cnt += diff_n
            else:
                vecPoint_tracked += vecPoint_new
                PointID_tracked += list(range(self.allfeature_cnt,self.allfeature_cnt + len(vecPoint_new)))
                Descr_tracked += Descr_new
                self.allfeature_cnt += len(vecPoint_new)

        self.cur_frame_l['keyPoint'] = np.concatenate([vecPoint_tracked], axis=0)
        self.cur_frame_l['PointID'] = np.concatenate([PointID_tracked], axis=0)
        self.cur_frame_l['descriptors'] = np.concatenate([Descr_tracked], axis=0)
        self.match_nums = LK_NN_match

        # Plot the results
        out = img_bgr
        if self.show_img:
            kpt_old = np.array(kpt_old,dtype=int)
            kpt_new = np.array(kpt_new,dtype=int)
            for old, new in zip(kpt_old,kpt_new):
                cv2.circle(out, (new[0], new[1]), 2, (0, 255, 0), -1 ,lineType=16)
            cv2.imwrite('imgs/res/{}.jpg'.format(self.frame_count), out)

        # Update parameters
        self.pre_frame_l = self.cur_frame_l.copy()
        self.pre_time = self.cur_time
        self.pre_img = self.cur_img

        # Print Time
        self.time_cost[0] = time.time() - self.time_cost[0]
        print('The current frame takes a total of {:.2f} ms, including preprocessing {:.2f} ms, model inference {:.2f} ms, and KLT {:.2f} ms ,FPS = {}\n'.format(
            1000 * self.time_cost[0], 1000 * self.time_cost[1], 1000 * self.time_cost[3], 1000 * self.time_cost[2] , 1//self.time_cost[0]
        ))
        return True, out


    def readImgAdaptive(self,img_gray,frame_time=None,position=None):
        '''
        Input an image and use adaptive feature fusion to extract and track features
        :param img_gray: Grayscale picture
        :param frame_time: current timestamp
        :param position: Estimated current frame position
        :return: [success,out]
        '''
        self.time_cost = [time.time()] * 3 + [-1]*1

        self.frame_count += 1
        # Input preprocessing
        H, W = img_gray.shape[:2]
        H, W = H // self.config['scale'] // 4 * 4, W // self.config['scale'] // 4 * 4
        img_gray = cv2.resize(img_gray, (W, H))
        self.cur_img = img_gray
        self.cur_time = frame_time
        self.cur_position = position.copy()
        img_bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
        self.time_cost[1] = time.time() - self.time_cost[1]

        k1_b_k2 = abs(self.cur_position - self.pre_position).mean()
        # Determine whether the current frame uses matching fusion
        if k1_b_k2 > self.adp_min_offset \
            or self.frame_count > self.pre_frame + self.adp_max_frame or abs(self.cur_position.sum()) < 0.0001:
            use_model = True
            self.pre_position = self.cur_position.copy()
            print('*' * 15,'use Matching Fusion','*' * 15)
        else:
            use_model = False
            print('-' * 15,'use KLT','-' * 15)

        # Model forward inference
        if use_model or self.first_frame:
            if self.pre_frame + 1 != self.frame_count:
                p0 = self.cur_frame_l['keyPoint'].astype(np.float32)
            img_tensor = torch.from_numpy(img_bgr.transpose(2, 0, 1))
            img_tensor = img_tensor.to(self.device) / 255
            img_tensor = tvf.Normalize(mean=self.mean, std=self.std)(img_tensor)
            img_tensor = torch.unsqueeze(img_tensor, dim=0)
            self.time_cost[1] = time.time() - self.time_cost[0]
            self.time_cost[3] = time.time()
            res = self.model.run([img_tensor])
            self.cur_frame_l['keyPoint'] = res['keypoints'][0]
            self.cur_frame_l['descriptors'] = res['descriptors'][0]
            self.time_cost[3] = time.time() - self.time_cost[3]

        # first frame
        if self.first_frame:
            self.first_frame = False
            self.allfeature_cnt = len(self.cur_frame_l['keyPoint'])
            self.cur_frame_l['PointID'] = np.arange(self.allfeature_cnt)
            self.pre_frame_l = self.cur_frame_l.copy()
            self.pre_time = self.cur_time
            self.pre_img = self.cur_img
            self.pre_frame = self.frame_count
            return False, img_bgr


        # other frames
        if use_model:
            idx1, idx2, scores = nn_match_two_way(
                self.cur_frame_l['descriptors'], self.pre_frame_l['descriptors'])
            keypoints_nums, nn_match = len(self.cur_frame_l['keyPoint']), len(idx1)
            print('Current frame is {}\nPrevious frame has features {}\nCurrent frame extracts features {}\nNN matching has features {}'.format(
                self.frame_count, len(self.pre_frame_l['keyPoint']), keypoints_nums, nn_match
            ))

            # Optical flow matching
            self.time_cost[2] = time.time()
            self.cur_frame_l['PointID'] = np.ones(keypoints_nums, dtype=int) * -1
            if self.pre_frame + 1 == self.frame_count:
                # If fusion matching is used in two consecutive frames
                p0 = self.pre_frame_l['keyPoint'].astype(np.float32)[idx2]
            else:
                # Otherwise, the optical flow method results need to be traced back to the source
                tmp = np.zeros_like(self.pre_frame_l['keyPoint'],dtype=np.float32)
                tmp[self.LK_index] = p0
                p0 = tmp[idx2]

            p1_NN = self.cur_frame_l['keyPoint'].astype(np.float32)[idx1]
            p1_LK, st, err = cv2.calcOpticalFlowPyrLK(self.pre_img,
                                                      self.cur_img, p0, None,
                                                      winSize=(21, 21), maxLevel=3)
            self.time_cost[2] = time.time() - self.time_cost[2]

            # matching fusion
            LK_NN_match = 0
            kpt_old = []
            kpt_new = []
            max_match_error = max(self.max_match_error, k1_b_k2 * 50)
            for i, s in enumerate(st.reshape((-1))):
                if s == 1:
                    kpt2_lk = p1_LK[i]
                    kpt2_nn = p1_NN[i]
                    if abs((kpt2_lk - kpt2_nn).mean()) < max_match_error:
                        self.cur_frame_l['PointID'][idx1[i]] = self.pre_frame_l['PointID'][idx2[i]]
                        LK_NN_match += 1
                        kpt_old.append(p0[i])
                        kpt2_new = (k1_b_k2 * 50 * kpt2_nn + (max(2, k1_b_k2 * 50)-k1_b_k2 * 50) * kpt2_lk)/max(2, k1_b_k2 * 50)
                        kpt_new.append(kpt2_new)

            print('Matching fusion has features {}'.format(LK_NN_match))
            # Adjust the error if too few features match
            if nn_match - LK_NN_match > 30:
                LK_NN_match = 0
                kpt_old = []
                kpt_new = []
                for i, s in enumerate(st.reshape((-1))):
                    if s == 1:
                        kpt2_lk = p1_LK[i]
                        kpt2_nn = p1_NN[i]
                        if abs((kpt2_lk - kpt2_nn).mean()) < 25:
                            self.cur_frame_l['PointID'][idx1[i]] = self.pre_frame_l['PointID'][idx2[i]]
                            LK_NN_match += 1
                            kpt_old.append(p0[i])
                            kpt_new.append(kpt2_nn)
                print('After adjusting the error, matching and fusion have features {}'.format(LK_NN_match))

            # Divide features into tracked and emerging
            vecPoint_new = []
            vecPoint_tracked = []
            Descr_new = []
            Descr_tracked = []
            PointID_tracked = []
            for i in range(keypoints_nums):
                if self.cur_frame_l['PointID'][i] == -1:
                    vecPoint_new.append(self.cur_frame_l['keyPoint'][i])
                    Descr_new.append(self.cur_frame_l['descriptors'][i])
                else:
                    vecPoint_tracked.append(self.cur_frame_l['keyPoint'][i])
                    PointID_tracked.append(self.cur_frame_l['PointID'][i])
                    Descr_tracked.append(self.cur_frame_l['descriptors'][i])
            diff_n = self.max_trackpoints - LK_NN_match
            if diff_n > 0:
                if len(vecPoint_new) >= diff_n:
                    vecPoint_tracked += vecPoint_new[:diff_n]
                    PointID_tracked += list(range(self.allfeature_cnt,self.allfeature_cnt + diff_n))
                    Descr_tracked += Descr_new[:diff_n]
                    self.allfeature_cnt += diff_n
                else:
                    vecPoint_tracked += vecPoint_new
                    PointID_tracked += list(range(self.allfeature_cnt,self.allfeature_cnt + len(vecPoint_new)))
                    Descr_tracked += Descr_new
                    self.allfeature_cnt += len(vecPoint_new)

            self.cur_frame_l['keyPoint'] = np.concatenate([vecPoint_tracked], axis=0)
            self.cur_frame_l['PointID'] = np.concatenate([PointID_tracked], axis=0)
            self.cur_frame_l['descriptors'] = np.concatenate([Descr_tracked], axis=0)
            self.match_nums = LK_NN_match

        else:
            # The current frame does not use fusion matching, only optical flow matching
            self.time_cost[2] = time.time()
            p0 = self.cur_frame_l['keyPoint'].astype(np.float32)
            p1_LK, st, err = cv2.calcOpticalFlowPyrLK(self.pre_img,
                                                      self.cur_img, p0, None,
                                                      winSize=(21, 21), maxLevel=3)
            self.time_cost[2] = time.time() - self.time_cost[2]
            vecPoint_tracked = []
            PointID_tracked = []
            LK_index = []
            LK_match = 0
            kpt_old = []
            kpt_new = []
            for i, s in enumerate(st.reshape((-1))):
                if s == 1:
                    vecPoint_tracked.append(p1_LK[i])
                    PointID_tracked.append(self.cur_frame_l['PointID'][i])
                    LK_index.append(self.LK_index[i])
                    LK_match += 1
                    kpt_old.append(p0[i])
                    kpt_new.append(p1_LK[i])
            self.cur_frame_l['keyPoint'] = np.concatenate([vecPoint_tracked], axis=0)
            self.cur_frame_l['PointID'] = np.concatenate([PointID_tracked], axis=0)
            self.LK_index = LK_index
            self.match_nums = LK_match
            print('Current frame is {}\nPrevious frame has features {}\nNN matching has features {}'.format(
                self.frame_count, len(p0), LK_match))

        # Plot the results
        out = img_bgr
        if self.show_img:
            kpt_old = np.array(kpt_old, dtype=int)
            kpt_new = np.array(kpt_new, dtype=int)
            for old, new in zip(kpt_old, kpt_new):
                cv2.circle(out, (new[0], new[1]), 2, (0, 255, 0), -1 ,lineType=16)

        # Update parameters
        if use_model:
            self.pre_frame_l = self.cur_frame_l.copy()
            self.LK_index = list(range(len(self.pre_frame_l['keyPoint'])))
            self.pre_frame = self.frame_count
        self.pre_time = self.cur_time
        self.pre_img = self.cur_img

        # Print Time
        self.time_cost[0] = time.time() - self.time_cost[0]
        time_str = 'The current frame takes a total of {:.2f} ms, including preprocessing {:.2f} ms, KLT {:.2f} ms'.format(
            1000 * self.time_cost[0], 1000 * self.time_cost[1], 1000 * self.time_cost[2])
        if self.time_cost[-1] != -1:
            time_str += ' ,model inference {:.2f} ms'.format(1000 * self.time_cost[3])
        print(time_str+' ,FPS = {}\n'.format(1//self.time_cost[0]))
        return True, out

    def undistortedLineEndPoints(self):
        '''
        Transform the image coordinate system into a normalized coordinate system
        :return:
        '''
        cur_un_pts = copy.deepcopy(self.cur_frame_l['keyPoint'])
        ids = copy.deepcopy(self.cur_frame_l['PointID'])
        cur_pts = copy.deepcopy(cur_un_pts * self.config['scale'])

        cur_pts = cur_pts[:self.match_nums,:]
        ids = ids[:self.match_nums]

        cur_un_pts = self.cams.liftProjective(cur_pts)

        return cur_un_pts, cur_pts, ids







