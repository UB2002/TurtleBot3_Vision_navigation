import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from cv_bridge import CvBridge
import os
import csv
import cv2


class DataCollector(Node):

    def __init__(self):
        super().__init__("auto_dataset_collector")

        self.bridge = CvBridge()
        self.image = None
        self.robot_y = 0.0

        self.create_subscription(Image, "/camera/image_raw", self.img_callback, 10)
        self.create_subscription(Odometry, "/odom", self.odom_callback, 10)

        # Ensure dataset directory exists
        os.makedirs("dataset/images", exist_ok=True)

        self.csv_file = open("dataset/labels.csv", "w", newline="")
        self.writer = csv.writer(self.csv_file)
        self.index = 0

        print("Auto Dataset collection started\n---")

    def img_callback(self, msg):
        self.image = self.bridge.imgmsg_to_cv2(msg, "bgr8")

    def odom_callback(self, msg):
        self.robot_y = msg.pose.pose.position.y

    def compute_label(self):
        y = self.robot_y

        # FIXED: Steering correction direction
        if y < -0.15:
            return "right"    # robot is left → turn RIGHT
        elif y > 0.15:
            return "left"     # robot is right → turn LEFT
        else:
            return "center"

    def save_sample(self):
        if self.image is None:
            return

        label = self.compute_label()
        filename = f"{self.index:06d}_{label}.png"

        cv2.imwrite(f"dataset/images/{filename}", self.image)
        self.writer.writerow([filename, label])

        print(f"[saved] {filename} (y={self.robot_y:.3f} → {label})")
        self.index += 1


def main():
    rclpy.init()
    node = DataCollector()

    try:
        while rclpy.ok():
            rclpy.spin_once(node)
            node.save_sample()
    except KeyboardInterrupt:
        print("\nStopping dataset collection...")
    finally:
        node.csv_file.close()
        node.destroy_node()
        rclpy.shutdown()
        print("Dataset collection complete!")


if __name__ == '__main__':
    main()
