#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <cv_bridge/cv_bridge.h>


#include <opencv2/opencv.hpp>
#include <sophus/se3.hpp>
#include <Eigen/Core>
#include <Eigen/Dense>

#include <vector>
#include <mutex>
#include <chrono>
#include <cmath>
#include <functional>

using std::placeholders::_1;
using std::placeholders::_2;

typedef std::vector<Eigen::Vector2d, Eigen::aligned_allocator<Eigen::Vector2d>> VecVector2d;
typedef Eigen::Matrix<double, 6, 6> Matrix6d;
typedef Eigen::Matrix<double, 2, 6> Matrix26d;
typedef Eigen::Matrix<double, 6, 1> Vector6d;

// Bilinear interpolation
inline float GetPixelValue(const cv::Mat &img, float x, float y) {
    if (x < 0) x = 0;
    if (y < 0) y = 0;
    if (x >= img.cols - 1) x = img.cols - 2;
    if (y >= img.rows - 1) y = img.rows - 2;

    float xx = x - std::floor(x);
    float yy = y - std::floor(y);

    int x0 = int(x), y0 = int(y);
    int x1 = x0 + 1, y1 = y0 + 1;

    return (1 - xx) * (1 - yy) * img.at<uchar>(y0, x0) +
           xx * (1 - yy) * img.at<uchar>(y0, x1) +
           (1 - xx) * yy * img.at<uchar>(y1, x0) +
           xx * yy * img.at<uchar>(y1, x1);
}

class JacobianAccumulator {
public:
    JacobianAccumulator(
        const cv::Mat &img1_,
        const cv::Mat &img2_,
        const VecVector2d &px_ref_,
        const std::vector<double> &depth_ref_,
        Sophus::SE3d &T21_,
        double fx_, double fy_, double cx_, double cy_)
        : img1(img1_), img2(img2_), px_ref(px_ref_), depth_ref(depth_ref_), T21(T21_),
          fx(fx_), fy(fy_), cx(cx_), cy(cy_) {
        projection = VecVector2d(px_ref.size(), Eigen::Vector2d(0, 0));
    }

    void accumulate_jacobian(const cv::Range &range) {
        const int half_patch_size = 1;
        Matrix6d hessian = Matrix6d::Zero();
        Vector6d bias = Vector6d::Zero();
        double cost_tmp = 0;
        int cnt_good = 0;

        for (int i = range.start; i < range.end; ++i) {
            Eigen::Vector3d point_ref(
                (px_ref[i][0] - cx) / fx * depth_ref[i],
                (px_ref[i][1] - cy) / fy * depth_ref[i],
                depth_ref[i]);

            Eigen::Vector3d point_cur = T21 * point_ref;
            if (point_cur[2] <= 0) continue;

            double X = point_cur[0], Y = point_cur[1], Z = point_cur[2];
            double Z2 = Z * Z, Z_inv = 1.0 / Z, Z2_inv = Z_inv * Z_inv;

            float u = fx * X * Z_inv + cx;
            float v = fy * Y * Z_inv + cy;

            if (u < half_patch_size || u >= img2.cols - half_patch_size ||
                v < half_patch_size || v >= img2.rows - half_patch_size) {
                continue;
            }

            projection[i] = Eigen::Vector2d(u, v);
            cnt_good++;

            for (int x = -half_patch_size; x <= half_patch_size; x++) {
                for (int y = -half_patch_size; y <= half_patch_size; y++) {
                    double error = GetPixelValue(img1, px_ref[i][0] + x, px_ref[i][1] + y) -
                                   GetPixelValue(img2, u + x, v + y);

                    Matrix26d J_pixel_xi;
                    J_pixel_xi(0, 0) = fx * Z_inv;
                    J_pixel_xi(0, 1) = 0;
                    J_pixel_xi(0, 2) = -fx * X * Z2_inv;
                    J_pixel_xi(0, 3) = -fx * X * Y * Z2_inv;
                    J_pixel_xi(0, 4) = fx + fx * X * X * Z2_inv;
                    J_pixel_xi(0, 5) = -fx * Y * Z_inv;

                    J_pixel_xi(1, 0) = 0;
                    J_pixel_xi(1, 1) = fy * Z_inv;
                    J_pixel_xi(1, 2) = -fy * Y * Z2_inv;
                    J_pixel_xi(1, 3) = -fy - fy * Y * Y * Z2_inv;
                    J_pixel_xi(1, 4) = fy * X * Y * Z2_inv;
                    J_pixel_xi(1, 5) = fy * X * Z_inv;

                    Eigen::Vector2d J_img_pixel(
                        0.5 * (GetPixelValue(img2, u + 1 + x, v + y) - GetPixelValue(img2, u - 1 + x, v + y)),
                        0.5 * (GetPixelValue(img2, u + x, v + 1 + y) - GetPixelValue(img2, u + x, v - 1 + y))
                    );

                    Vector6d J = -1.0 * (J_img_pixel.transpose() * J_pixel_xi).transpose();

                    hessian += J * J.transpose();
                    bias += -error * J;
                    cost_tmp += error * error;
                }
            }
        }

        if (cnt_good > 0) {
            std::lock_guard<std::mutex> lock(hessian_mutex);
            H += hessian;
            b += bias;
            cost += cost_tmp / cnt_good;
        }
    }

    void reset() {
        H = Matrix6d::Zero();
        b = Vector6d::Zero();
        cost = 0;
    }

    Matrix6d hessian() const { return H; }
    Vector6d bias() const { return b; }
    double cost_func() const { return cost; }
    VecVector2d projected_points() const { return projection; }

private:
    const cv::Mat &img1;
    const cv::Mat &img2;
    const VecVector2d &px_ref;
    const std::vector<double> &depth_ref;
    Sophus::SE3d &T21;
    double fx, fy, cx, cy;

    VecVector2d projection;
    std::mutex hessian_mutex;
    Matrix6d H = Matrix6d::Zero();
    Vector6d b = Vector6d::Zero();
    double cost = 0;
};

class VoDirectMethodNode : public rclcpp::Node {
public:
    VoDirectMethodNode() : Node("vo_direct_method") {
        // Intrinsics 
        fx_ = 613.8200073242188; fy_ = 613.8358764648438; cx_ = 316.4670104980469; cy_ = 237.07778930664062;
        depth_scale_ = 0.001; // RealSense típico: mm -> m

        rgb_sub_.subscribe(this, "/camera/realsense2_camera_node/color/image_raw");
        depth_sub_.subscribe(this, "/camera/realsense2_camera_node/aligned_depth_to_color/image_raw");
        odom_pub_ = this->create_publisher<nav_msgs::msg::Odometry>("/vo/odom", 10);
        path_pub_ = this->create_publisher<nav_msgs::msg::Path>("/vo/path", 10);
        tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

        path_msg_.header.frame_id = "odom";
        T_w_c_ = Sophus::SE3d();  // identidad

        sync_ = std::make_shared<Synchronizer>(SyncPolicy(10), rgb_sub_, depth_sub_);
        sync_->registerCallback(std::bind(&VoDirectMethodNode::imageCallback, this, _1, _2));

        RCLCPP_INFO(this->get_logger(), "VO Direct Method node started.");
    }

private:
    using SyncPolicy = message_filters::sync_policies::ApproximateTime<
        sensor_msgs::msg::Image, sensor_msgs::msg::Image>;
    using Synchronizer = message_filters::Synchronizer<SyncPolicy>;

    message_filters::Subscriber<sensor_msgs::msg::Image> rgb_sub_;
    message_filters::Subscriber<sensor_msgs::msg::Image> depth_sub_;
    std::shared_ptr<Synchronizer> sync_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_;
    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
    nav_msgs::msg::Path path_msg_;

    Sophus::SE3d T_w_c_;  // pose global cámara en odom

    cv::Mat prev_gray_, curr_gray_;
    cv::Mat prev_depth_, curr_depth_;
    bool has_prev_{false};

    Sophus::SE3d T_cur_ref_; // pose relativa estimada frame a frame

    double fx_, fy_, cx_, cy_;
    double depth_scale_;

    int nPoints_ = 2000;
    int border_ = 20;
    cv::RNG rng_;

    std::stringstream ss;
    
    void publishPoseProducts(const rclcpp::Time &stamp) {
        const auto t = T_w_c_.translation();
        Eigen::Quaterniond q(T_w_c_.rotationMatrix());
        q.normalize();

        // 1) Odom
        nav_msgs::msg::Odometry odom;
        odom.header.stamp = stamp;
        odom.header.frame_id = "odom";
        odom.child_frame_id = "d415_link";

        odom.pose.pose.position.x = t.x();
        odom.pose.pose.position.y = t.y();
        odom.pose.pose.position.z = t.z();

        odom.pose.pose.orientation.x = q.x();
        odom.pose.pose.orientation.y = q.y();
        odom.pose.pose.orientation.z = q.z();
        odom.pose.pose.orientation.w = q.w();

        odom_pub_->publish(odom);

        // 2) TF odom -> camera_link
        geometry_msgs::msg::TransformStamped tf_msg;
        tf_msg.header.stamp = stamp;
        tf_msg.header.frame_id = "odom";
        tf_msg.child_frame_id = "d415_link";
        tf_msg.transform.translation.x = t.x();
        tf_msg.transform.translation.y = t.y();
        tf_msg.transform.translation.z = t.z();
        tf_msg.transform.rotation.x = q.x();
        tf_msg.transform.rotation.y = q.y();
        tf_msg.transform.rotation.z = q.z();
        tf_msg.transform.rotation.w = q.w();
        tf_broadcaster_->sendTransform(tf_msg);

        // 3) Path
        geometry_msgs::msg::PoseStamped ps;
        ps.header.stamp = stamp;
        ps.header.frame_id = "odom";
        ps.pose = odom.pose.pose;

        path_msg_.header.stamp = stamp;
        path_msg_.poses.push_back(ps);

        // opcional: limitar tamaño del path
        const size_t max_path_size = 5000;
        if (path_msg_.poses.size() > max_path_size) {
            path_msg_.poses.erase(path_msg_.poses.begin(),
                                  path_msg_.poses.begin() + (path_msg_.poses.size() - max_path_size));
        }

        path_pub_->publish(path_msg_);
    }

    void DirectPoseEstimationSingleLayer(
        const cv::Mat &img1, const cv::Mat &img2,
        const VecVector2d &px_ref, const std::vector<double> &depth_ref,
        Sophus::SE3d &T21) {

        const int iterations = 10;
        double cost = 0, lastCost = 0;
        auto t1 = std::chrono::steady_clock::now();

        JacobianAccumulator jaco_accu(img1, img2, px_ref, depth_ref, T21, fx_, fy_, cx_, cy_);

        for (int iter = 0; iter < iterations; iter++) {
            jaco_accu.reset();
            cv::parallel_for_(cv::Range(0, static_cast<int>(px_ref.size())),
                              std::bind(&JacobianAccumulator::accumulate_jacobian, &jaco_accu, std::placeholders::_1));

            Matrix6d H = jaco_accu.hessian();
            Vector6d b = jaco_accu.bias();

            Vector6d update = H.ldlt().solve(b);
            if (std::isnan(update[0])) break;

            T21 = Sophus::SE3d::exp(update) * T21;
            cost = jaco_accu.cost_func();

            if (iter > 0 && cost > lastCost) break;
            if (update.norm() < 1e-3) break;

            lastCost = cost;
        }

        auto t2 = std::chrono::steady_clock::now();
        auto dt = std::chrono::duration_cast<std::chrono::duration<double>>(t2 - t1).count();
        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                             "SingleLayer dt=%.4f s, cost=%.6f", dt, cost);
    }

    void DirectPoseEstimationMultiLayer(
        const cv::Mat &img1, const cv::Mat &img2,
        const VecVector2d &px_ref, const std::vector<double> &depth_ref,
        Sophus::SE3d &T21) {

        int pyramids = 4;
        double pyramid_scale = 0.5;
        double scales[] = {1.0, 0.5, 0.25, 0.125};

        std::vector<cv::Mat> pyr1, pyr2;
        for (int i = 0; i < pyramids; i++) {
            if (i == 0) {
                pyr1.push_back(img1);
                pyr2.push_back(img2);
            } else {
                cv::Mat img1_pyr, img2_pyr;
                cv::resize(pyr1[i - 1], img1_pyr,
                           cv::Size(int(pyr1[i - 1].cols * pyramid_scale), int(pyr1[i - 1].rows * pyramid_scale)));
                cv::resize(pyr2[i - 1], img2_pyr,
                           cv::Size(int(pyr2[i - 1].cols * pyramid_scale), int(pyr2[i - 1].rows * pyramid_scale)));
                pyr1.push_back(img1_pyr);
                pyr2.push_back(img2_pyr);
            }
        }

        double fx_bak = fx_, fy_bak = fy_, cx_bak = cx_, cy_bak = cy_;
        for (int level = pyramids - 1; level >= 0; --level) {
            VecVector2d px_ref_pyr;
            px_ref_pyr.reserve(px_ref.size());
            for (const auto &px : px_ref) px_ref_pyr.push_back(scales[level] * px);

            fx_ = fx_bak * scales[level];
            fy_ = fy_bak * scales[level];
            cx_ = cx_bak * scales[level];
            cy_ = cy_bak * scales[level];

            DirectPoseEstimationSingleLayer(pyr1[level], pyr2[level], px_ref_pyr, depth_ref, T21);
        }

        fx_ = fx_bak; fy_ = fy_bak; cx_ = cx_bak; cy_ = cy_bak;
    }

    void imageCallback(
        const sensor_msgs::msg::Image::ConstSharedPtr color_msg,
        const sensor_msgs::msg::Image::ConstSharedPtr depth_msg) {
        try {
            auto cv_color = cv_bridge::toCvCopy(color_msg, sensor_msgs::image_encodings::BGR8);
            auto cv_depth = cv_bridge::toCvCopy(depth_msg, sensor_msgs::image_encodings::TYPE_16UC1);

            
            cv::cvtColor(cv_color->image, curr_gray_, cv::COLOR_BGR2GRAY);
            curr_depth_ = cv_depth->image;

            if (has_prev_) {
                VecVector2d px_ref;
                std::vector<double> depth_ref;
                px_ref.reserve(nPoints_);
                depth_ref.reserve(nPoints_);

                for (int i = 0; i < nPoints_; i++) {
                    int x = rng_.uniform(border_, prev_gray_.cols - border_);
                    int y = rng_.uniform(border_, prev_gray_.rows - border_);

                    uint16_t d = prev_depth_.at<uint16_t>(y, x);
                    if (d == 0) continue;

                    double z = static_cast<double>(d) * depth_scale_;
                    if (z < 0.1 || z > 8.0) continue;

                    px_ref.push_back(Eigen::Vector2d(x, y));
                    depth_ref.push_back(z);
                }

                if (px_ref.size() > 100) {
                    Sophus::SE3d T21 = Sophus::SE3d();
                    DirectPoseEstimationMultiLayer(prev_gray_, curr_gray_, px_ref, depth_ref, T21);

                    T_w_c_ = T_w_c_ * T21.inverse();

                    ss << "\n" << T_w_c_.matrix(); 

                    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "SE3 Matrix: %s", ss.str().c_str());

                    // publicar odom/tf/path
                    publishPoseProducts(color_msg->header.stamp);
                    // T_cur_ref_ = T21 * T_cur_ref_;

                    // const auto &t = T_cur_ref_.translation();
                    // RCLCPP_INFO_THROTTLE(
                    //     this->get_logger(), *this->get_clock(), 1000,
                    //     "VO pose t = [%.3f, %.3f, %.3f], used_pts=%zu",
                    //     t.x(), t.y(), t.z(), px_ref.size());
                } else {
                    RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                                         "Too few valid depth points: %zu", px_ref.size());
                }
            }

            prev_gray_ = curr_gray_.clone();
            prev_depth_ = curr_depth_.clone();
            has_prev_ = true;

        } catch (const cv_bridge::Exception &e) {
            RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
        }
    }
};

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<VoDirectMethodNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}


// #include <rclcpp/rclcpp.hpp>
// #include <rclcpp/qos.hpp>
// #include <sensor_msgs/msg/image.hpp>
// #include <sensor_msgs/image_encodings.hpp>
// #include <message_filters/subscriber.h>
// #include <message_filters/synchronizer.h>
// #include <message_filters/sync_policies/approximate_time.h>
// #include <cv_bridge/cv_bridge.h>
// #include <opencv2/opencv.hpp>
// #include <sophus/se3.hpp>
// #include <Eigen/Core>
// #include <Eigen/Dense>

// // BA by g2o
// typedef std::vector<Eigen::Vector2d, Eigen::aligned_allocator<Eigen::Vector2d>> VecVector2d;
// typedef std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>> VecVector3d;

// class voDirectMethod : public rclcpp::Node
// {
// private:
    
//     using SyncPolicy = message_filters::sync_policies::ApproximateTime<sensor_msgs::msg::Image, sensor_msgs::msg::Image>;
//     using Synchronizer = message_filters::Synchronizer<SyncPolicy>;

//     message_filters::Subscriber<sensor_msgs::msg::Image> rgb_image_sub_;
//     message_filters::Subscriber<sensor_msgs::msg::Image> depth_image_sub_;
//     std::shared_ptr<Synchronizer> sync_;

//     cv::Mat actual_color_frame_;
//     cv::Mat prev_color_frame_;
//     cv::Mat actual_depth_frame_;
//     cv::Mat prev_depth_frame_;

//     cv::RNG rng;
//     int nPoints = 2000;
//     int boarder = 20;
//     VecVector2d pixels_ref;
//     std::vector<double> depth_ref;

//     bool has_both_prev_frames_{false};

//     void imageCallback(const sensor_msgs::msg::Image::ConstSharedPtr color_msg, const sensor_msgs::msg::Image::ConstSharedPtr depth_msg){
//         try
//         {
//             auto cv_color_ptr = cv_bridge::toCvCopy(color_msg, sensor_msgs::image_encodings::MONO8);
//             auto cv_depth_ptr = cv_bridge::toCvCopy(depth_msg, sensor_msgs::image_encodings::TYPE_16UC1);
//             actual_color_frame_ = cv_color_ptr->image;
//             actual_depth_frame_ = cv_depth_ptr->image;
//             if (has_both_prev_frames_)
//             {

                
                        
//             }
//             prev_color_frame_ = actual_color_frame_.clone();
//             prev_depth_frame_ = actual_depth_frame_.clone();
//             has_both_prev_frames_ = true;
//         }
//         catch(const cv_bridge::Exception& e)
//         {
//             RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
//         }
        
//     }

   


// public:
//     voDirectMethod():Node("vo_direct_method"){

//         rgb_image_sub_.subscribe(this, "/camera/realsense2_camera_node/color/image_raw");
//         depth_image_sub_.subscribe(this, "/camera/realsense2_camera_node/aligned_depth_to_color/image_raw");
//         // Sync policy (cola 10)
//         sync_ = std::make_shared<Synchronizer>(SyncPolicy(10), rgb_image_sub_, depth_image_sub_);
//         sync_->registerCallback(std::bind(&voDirectMethod::imageCallback, this,std::placeholders::_1, std::placeholders::_2));
    

//     }
// };






// int main(int argc, char *argv[]){
//     rclcpp::init(argc, argv);
//     auto node = std::make_shared<voDirectMethod>();
//     rclcpp::spin(node);
//     rclcpp::shutdown();
//     return 0;
// }