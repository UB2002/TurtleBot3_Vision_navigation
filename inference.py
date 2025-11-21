import torch
import cv2
import rclpy
from rclpy.node import Node
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from geometry_msgs.msg import TwistStamped
from train import CNN


class InferenceNode(Node):
    def __init__(self):
        super().__init__("inference_node")

        self.bridge = CvBridge()

        # Load model
        self.model = CNN()
        self.model.load_state_dict(torch.load("turtlebot_cnn.pth", map_location="cpu"))
        self.model.to("cpu")
        self.model.eval()

        print("\n🤖 Inference model loaded. Navigation starting...\n")

        self.create_subscription(Image, "/camera/image_raw", self.on_image, 10)
        self.cmd_pub = self.create_publisher(TwistStamped, "/cmd_vel", 10)

    def on_image(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        img = cv2.resize(img, (84, 84))
        img = img[:, :, ::-1].astype("float32") / 255.0

        img = torch.tensor(img).permute(2, 0, 1).unsqueeze(0).to("cpu")

        with torch.no_grad():
            pred = torch.argmax(self.model(img)).item()

        # Prepare TwistStamped
        cmd = TwistStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.twist.linear.x = 0.15

        if pred == 0:
            cmd.twist.angular.z = 2.0   # LEFT
        elif pred == 1:
            cmd.twist.angular.z = 0.0   # CENTER
        else:
            cmd.twist.angular.z = -2.0  # RIGHT

        self.cmd_pub.publish(cmd)


def main():
    rclpy.init()
    node = InferenceNode()
    rclpy.spin(node)


if __name__ == "__main__":
    main()
