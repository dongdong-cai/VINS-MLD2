import rospy
import numpy as np
from sensor_msgs.msg import Image,CompressedImage
from geometry_msgs.msg import Point32
from sensor_msgs.msg import PointCloud
from sensor_msgs.msg import ChannelFloat32
from nav_msgs.msg import Odometry
from visualTracker import VisualTracker
from utils.camera import PinholeCamera,EquidistantCamera
import yaml
import cv2
from cv_bridge import CvBridge
import argparse

frame_pub = False
position_time = 0
position = np.zeros(6,dtype=float)

def img_callback(img_msg, feature_tracker):
    global frame_pub,pub_img

    if not frame_pub:
    # if False:
        frame_pub = True
    else:
        frame_pub = False
        bridge = CvBridge()
        # frame = np.frombuffer(img_msg.data, dtype=np.uint8).reshape(img_msg.height, img_msg.width)

        frame = bridge.imgmsg_to_cv2(img_msg, desired_encoding="mono16")
        frame = cv2.convertScaleAbs(frame, alpha=(255.0 / 65535.0))

        if config['adaptive_call']:
            # Use the uniform velocity model to estimate the current frame position
            dt = img_msg.header.stamp.to_sec() - position_time
            position[0] += position[3] * dt
            position[1] += position[4] * dt
            position[2] += position[5] * dt
            success, out = feature_tracker.readImgAdaptive(frame, frame_time=img_msg.header.stamp.to_sec(),position=position[:3])
        else:
            success, out = feature_tracker.readImg(frame, frame_time=img_msg.header.stamp.to_sec())
        if success:
            feature_points = PointCloud()
            id_of_point = ChannelFloat32()
            u_of_point = ChannelFloat32()
            v_of_point = ChannelFloat32()
            velocity_x_of_point = ChannelFloat32()
            velocity_y_of_point = ChannelFloat32()
            feature_points.header = img_msg.header
            feature_points.header.frame_id = "world"

            cur_un_pts, cur_pts, ids = feature_tracker.undistortedLineEndPoints()

            for j in range(len(ids)):
                un_pts = Point32()
                un_pts.x = cur_un_pts[j, 0]
                un_pts.y = cur_un_pts[j, 1]
                un_pts.z = 1

                feature_points.points.append(un_pts)
                id_of_point.values.append(ids[j])
                u_of_point.values.append(cur_pts[j, 0])
                v_of_point.values.append(cur_pts[j, 1])
                velocity_x_of_point.values.append(0.0)
                velocity_y_of_point.values.append(0.0)

            feature_points.channels.append(id_of_point)
            feature_points.channels.append(u_of_point)
            feature_points.channels.append(v_of_point)
            feature_points.channels.append(velocity_x_of_point)
            feature_points.channels.append(velocity_y_of_point)

            pub_img.publish(feature_points)

            if config['show_img']:
                cv2.imshow('out', out)
                cv2.waitKey(1)


def odometry_callback(msg):
    global position,position_time
    position_time = msg.header.stamp.to_sec()
    position[0] ,position[1],position[2] = msg.pose.pose.position.x , msg.pose.pose.position.y , msg.pose.pose.position.z
    position[3] ,position[4],position[5] = msg.twist.twist.linear.x , msg.twist.twist.linear.y , msg.twist.twist.linear.z





if __name__ == '__main__':
    parser = argparse.ArgumentParser("Feature Tracking")
    parser.add_argument("--mld2", type=str, required=False, help='mld2 config file path', default='./config/EuRoc.yaml')
    args = parser.parse_args()

    rospy.init_node('feature_tracker', anonymous=False)

    with open(args.mld2, 'r') as file:
        config = yaml.load(file, Loader=yaml.CLoader)

    if config['camera_type'] == 'PINHOLE':
        cams = PinholeCamera(
                fx=config['fx'], fy=config['fy'], cx=config['cx'], cy=config['cy'],
                k1=config['k1'], k2=config['k2'], p1=config['p1'], p2=config['p2']
            )
    elif config['camera_type'] == 'KANNALA_BRANDT':
        cams = EquidistantCamera(mu=config['mu'], mv=config['mv'], u0=config['u0'],v0=config['v0'],
                                 k2=config['k2'], k3=config['k3'],k4=config['k4'], k5=config['k5']
            )


    feature_tracker = VisualTracker(config,cams)

    sub_img = rospy.Subscriber(config['image_topic'], Image, img_callback, feature_tracker, queue_size=100)
    pub_img = rospy.Publisher("/feature_tracker/feature", PointCloud, queue_size=1000)
    pub_odometry = rospy.Subscriber("/vins_estimator/odometry", Odometry, odometry_callback, queue_size=100)

    rospy.spin()
