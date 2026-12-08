#include <rclcpp/rclcpp.hpp>
#include <rclcpp/qos.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <chrono>
#include <vector>
#include <algorithm>
#include <sstream>
#include <Eigen/Core>
#include <g2o/core/base_vertex.h>
#include <g2o/core/base_unary_edge.h>
#include <g2o/core/block_solver.h>
#include <g2o/core/optimization_algorithm_levenberg.h>
#include <g2o/solvers/csparse/linear_solver_csparse.h>
#include <g2o/types/sba/types_six_dof_expmap.h>
#include <sophus/se3.hpp>
#include <chrono>

// BA by g2o
typedef std::vector<Eigen::Vector2d, Eigen::aligned_allocator<Eigen::Vector2d>> VecVector2d;
typedef std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>> VecVector3d;

class poseEstimation3d2d : public rclcpp::Node
{
private:
    
    using SyncPolicy = message_filters::sync_policies::ApproximateTime<sensor_msgs::msg::Image, sensor_msgs::msg::Image>;
    using Synchronizer = message_filters::Synchronizer<SyncPolicy>;

    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr camera_frame_keypoints_good_matches_pub_;
    message_filters::Subscriber<sensor_msgs::msg::Image> rgb_image_sub_;
    message_filters::Subscriber<sensor_msgs::msg::Image> depth_image_sub_;
    std::shared_ptr<Synchronizer> sync_;

    cv::Mat actual_color_frame_;
    cv::Mat prev_color_frame_;
    cv::Mat actual_depth_frame_;
    cv::Mat prev_depth_frame_;

    cv::Ptr<cv::FeatureDetector> detector_;
    cv::Ptr<cv::DescriptorExtractor> descriptor_;
    cv::Ptr<cv::DescriptorMatcher> matcher_;


    cv::Mat K_ = (cv::Mat_<double>(3, 3) <<     613.8200073242188,     0,                        316.4670104980469,
                                                                         0,      613.8358764648438, 237.07778930664062,
                                                                         0,             0,                   1);
    cv::Mat R_, r_, t_;
    bool has_both_prev_frames_{false};

    std::chrono::steady_clock::time_point t1,t2;
    std::chrono::duration<double> time_used;

    VecVector3d points_3d_eigen_;
    VecVector2d points_2d_eigen_;
    Sophus::SE3d pose_gn_;
    Sophus::SE3d pose_g2o;


    void imageCallback(const sensor_msgs::msg::Image::ConstSharedPtr color_msg, const sensor_msgs::msg::Image::ConstSharedPtr depth_msg){
        try
        {
            auto cv_color_ptr = cv_bridge::toCvCopy(color_msg, sensor_msgs::image_encodings::BGR8);
            auto cv_depth_ptr = cv_bridge::toCvCopy(depth_msg, sensor_msgs::image_encodings::TYPE_16UC1);
            actual_color_frame_ = cv_color_ptr->image;
            actual_depth_frame_ = cv_depth_ptr->image;
            if (has_both_prev_frames_)
            {
                std::vector<cv::KeyPoint> keypoints_1_, keypoints_2_;
                std::vector<cv::DMatch> matches_, good_matches_;
                cv::Mat descriptors_1_, descriptors_2_;
                // START Feature Matching
                bool is_extract =  extractOrb(prev_color_frame_, actual_color_frame_, keypoints_1_, keypoints_2_, descriptors_1_, descriptors_2_);
                    if(is_extract){
                        bool is_matched = matchOrb(descriptors_1_, descriptors_2_, matches_, good_matches_);
                        if(is_matched){ 
                            if (good_matches_.size() < 8) {
                                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                                                    "Not enough good matches: %zu", good_matches_.size());
                                prev_color_frame_ = actual_color_frame_.clone();
                                prev_depth_frame_ = actual_depth_frame_.clone();
                                has_both_prev_frames_ = true;
                                return;
                            } 
                // END Feature matching                        
                            RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "Total: %zu set of feature points", good_matches_.size());            
                            std::vector<cv::Point3f> points_3d_;
                            std::vector<cv::Point2f> points_2d_;
                            for (cv::DMatch m: good_matches_)
                            {
                                ushort d = prev_depth_frame_.ptr<unsigned short>(int (keypoints_1_[m.queryIdx].pt.y)) [int (keypoints_1_[m.queryIdx].pt.x)];
                                if(d == 0) //bad depth
                                    continue;
                                float dd = d/5000.0;
                                cv::Point2d p1 = pixel2cam (keypoints_1_[m.queryIdx].pt, K_);
                                points_3d_.push_back(cv::Point3f(p1.x*dd, p1.y*dd, dd));
                                points_2d_.push_back(keypoints_2_[m.trainIdx].pt);
                            }
                            RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "3d-2d pairs: %zu", points_3d_.size());  
                            if (points_3d_.size() < 6 || points_2d_.size() < 6) 
                            {
                                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                                                    "Not enough 3D-2D pairs for PnP: %zu", points_3d_.size());
                                return;
                            }
                            cv::solvePnP(points_3d_, points_2d_, K_, cv::Mat(), r_, t_, false);
                            cv::Rodrigues(r_, R_);
                            RCLCPP_INFO_ONCE(this->get_logger(),
                                        "R =\n[%.6f %.6f %.6f;\n %.6f %.6f %.6f;\n %.6f %.6f %.6f]",
                                        R_.at<double>(0,0), R_.at<double>(0,1), R_.at<double>(0,2),
                                        R_.at<double>(1,0), R_.at<double>(1,1), R_.at<double>(1,2),
                                        R_.at<double>(2,0), R_.at<double>(2,1), R_.at<double>(2,2));
                            
                                                        
                            RCLCPP_INFO_ONCE(this->get_logger(),
                                "t = [%.6f, %.6f, %.6f]^T",
                                t_.at<double>(0,0), t_.at<double>(1,0), t_.at<double>(2,0));  
                            std::vector<cv::Point2f> projected;
                            cv::projectPoints(points_3d_, r_, t_, K_, cv::Mat(), projected);

                            double err_sum = 0.0;
                            for (size_t i = 0; i < projected.size(); ++i) {
                                err_sum += cv::norm(projected[i] - points_2d_[i]);
                            }
                            double mean_err = projected.empty() ? 0.0 : err_sum / projected.size();

                            RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                                "Reprojection mean error: %.3f px (N=%zu)", mean_err, projected.size());
                            double tnorm = cv::norm(t_);
                            RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                                "|t|=%.4f", tnorm);

                            
                            
                            for (size_t i = 0; i < points_3d_.size(); ++i) {
                                points_3d_eigen_.push_back(Eigen::Vector3d(points_3d_[i].x, points_3d_[i].y, points_3d_[i].z));
                                points_2d_eigen_.push_back(Eigen::Vector2d(points_2d_[i].x, points_2d_[i].y));
                            }
                            
                            RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "calling bundle adjustment by gauss newton");
                            
                            t1 = std::chrono::steady_clock::now();
                            bundleAdjustmentGaussNewton(points_3d_eigen_, points_2d_eigen_, K_, pose_gn_);
                            t2 = std::chrono::steady_clock::now();
                            time_used = std::chrono::duration_cast<std::chrono::duration<double>>(t2 - t1);
                            RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "solve pnp by gauss newton cost time = %.6f seconds", time_used.count());
                            

                            RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "calling bundle adjustment by g2o");
                            
                            // publishDebugImages(prev_color_frame_, actual_color_frame_, keypoints_1_, keypoints_2_, good_matches_, color_msg->header);
                        }
                    }
            }
            prev_color_frame_ = actual_color_frame_.clone();
            prev_depth_frame_ = actual_depth_frame_.clone();
            has_both_prev_frames_ = true;
        }
        catch(const cv_bridge::Exception& e)
        {
            RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
        }
        
    }

    bool extractOrb(const cv::Mat &prev_frame_, const cv::Mat &actual_frame_, 
                    std::vector<cv::KeyPoint> &keypoints_1_, std::vector<cv::KeyPoint> &keypoints_2_,
                    cv::Mat &descriptors_1_, cv::Mat &descriptors_2_)
    {
        //−− detect Oriented FAST
        auto t1_ = std::chrono::steady_clock::now();
        detector_->detect(prev_frame_, keypoints_1_);
        detector_->detect(actual_frame_, keypoints_2_);

        //−− compute BRIEF descriptor
        descriptor_->compute(prev_frame_, keypoints_1_, descriptors_1_);
        descriptor_->compute(actual_frame_, keypoints_2_, descriptors_2_);
        auto t2_ = std::chrono::steady_clock::now();
        auto time_used_ = std::chrono::duration<double> (t2_ - t1_);
        RCLCPP_INFO_ONCE(this->get_logger(), "extract ORB cost = %.6f seconds", time_used_.count());
                
        return !(descriptors_1_.empty() || descriptors_2_.empty());
        
    }

    bool matchOrb(const cv::Mat &descriptors_1_, const cv::Mat &descriptors_2_,
                  std::vector<cv::DMatch> &matches_, std::vector<cv::DMatch> &good_matches_)
    {
        //−− use Hamming distance to match the features
        auto t1_ = std::chrono::steady_clock::now();
        matcher_->match(descriptors_1_, descriptors_2_, matches_);
        auto t2_ = std::chrono::steady_clock::now();
        auto time_used_ = std::chrono::duration<double> (t2_ - t1_);
        RCLCPP_INFO_ONCE(this->get_logger(), "match ORB cost = %.6f seconds", time_used_.count());
        if (matches_.empty()) {
            return false;
        }

        //−− sort and remove the outliers
        // min and max distance
        auto min_max_ = std::minmax_element(matches_.begin(), matches_.end(),
            [](const cv::DMatch &m1, const cv::DMatch &m2){return m1.distance < m2.distance;});
                
        double min_dist_ = min_max_.first->distance;
        double max_dist_ = min_max_.second->distance;

        RCLCPP_INFO_ONCE(this->get_logger(), "-- Max dist : %f \n", max_dist_);
        RCLCPP_INFO_ONCE(this->get_logger(), "-- Min dist : %f \n", min_dist_);

        //remove bad matching
        for (size_t i = 0; i < matches_.size(); i++){
            if (matches_[i].distance <= std::max(2 * min_dist_, 30.0)){
                good_matches_.push_back(matches_[i]);
            }    
        }
        return true;
    }

    void publishDebugImages(const cv::Mat &prev_frame_, const cv::Mat &actual_frame_, 
                            const std::vector<cv::KeyPoint> &keypoints_1_, const std::vector<cv::KeyPoint> &keypoints_2_,
                            const std::vector<cv::DMatch> &good_matches_, const std_msgs::msg::Header &header_)
    {
        cv::Mat frame_goodmatch_;
        cv::drawMatches(prev_frame_, keypoints_1_, actual_frame_, keypoints_2_, good_matches_, frame_goodmatch_);
        auto good_matches_out_msg = cv_bridge::CvImage(header_, sensor_msgs::image_encodings::BGR8, frame_goodmatch_).toImageMsg();
        camera_frame_keypoints_good_matches_pub_->publish(*good_matches_out_msg);
    }

    cv::Point2d pixel2cam ( const cv::Point2d& p, const cv::Mat& K )
    {
        return cv::Point2d
            (
                ( p.x - K.at<double> ( 0,2 ) ) / K.at<double> ( 0,0 ),
                ( p.y - K.at<double> ( 1,2 ) ) / K.at<double> ( 1,1 )
            );
    }

    void bundleAdjustmentGaussNewton(const VecVector3d &points_3d, const VecVector2d &points_2d,
                                     const cv::Mat &K, Sophus::SE3d &pose)
    {
        typedef Eigen::Matrix<double, 6, 1> Vector6d;
        const int iterations = 10;
        double cost = 0, lastCost = 0;
        double fx = K.at<double>(0, 0);
        double fy = K.at<double>(1, 1);
        double cx = K.at<double>(0, 2);
        double cy = K.at<double>(1, 2);
        for (int iter = 0; iter < iterations; iter++) {
            Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
            Vector6d b = Vector6d::Zero();

            cost = 0;
            // compute cost
            for (long unsigned int i = 0; i < points_3d.size(); i++) {
                Eigen::Vector3d pc = pose * points_3d[i];
                double inv_z = 1.0 / pc[2];
                double inv_z2 = inv_z * inv_z;
                Eigen::Vector2d proj(fx * pc[0] / pc[2] + cx, fy * pc[1] / pc[2] + cy);

                Eigen::Vector2d e = points_2d[i] - proj;

                cost += e.squaredNorm();
                Eigen::Matrix<double, 2, 6> J;
                J << -fx * inv_z,
                    0,
                    fx * pc[0] * inv_z2,
                    fx * pc[0] * pc[1] * inv_z2,
                    -fx - fx * pc[0] * pc[0] * inv_z2,
                    fx * pc[1] * inv_z,
                    0,
                    -fy * inv_z,
                    fy * pc[1] * inv_z2,
                    fy + fy * pc[1] * pc[1] * inv_z2,
                    -fy * pc[0] * pc[1] * inv_z2,
                    -fy * pc[0] * inv_z;

                H += J.transpose() * J;
                b += -J.transpose() * e;
            }

            Vector6d dx;
            dx = H.ldlt().solve(b);

            if (isnan(dx[0])) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                                                    "result is nan!");
            break;
            }

            if (iter > 0 && cost >= lastCost) {
            // cost increase, update is not good
            RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                                "cost: %.4f, last cost: %.4f", cost, lastCost);
            break;
            }

            // update your estimation
            pose = Sophus::SE3d::exp(dx) * pose;
            lastCost = cost;
            RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                                "Iteration: %u, cost: %.4f", iter, cost);
            
            if (dx.norm() < 1e-6) {
            // converge
            break;
            }
        }

        std::ostringstream oss;
        oss << "pose by g-n:\n" << pose.matrix();
        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "%s", oss.str().c_str());
    }


public:
    poseEstimation3d2d():Node("pose_estimation_3d2d"){
        camera_frame_keypoints_good_matches_pub_ = create_publisher<sensor_msgs::msg::Image>
                        ("/good_matched_keypoints", rclcpp::SensorDataQoS());
        rgb_image_sub_.subscribe(this, "/camera/realsense2_camera_node/color/image_raw");
        depth_image_sub_.subscribe(this, "/camera/realsense2_camera_node/aligned_depth_to_color/image_raw");
        // Sync policy (cola 10)
        sync_ = std::make_shared<Synchronizer>(SyncPolicy(10), rgb_image_sub_, depth_image_sub_);
        sync_->registerCallback(std::bind(&poseEstimation3d2d::imageCallback, this,std::placeholders::_1, std::placeholders::_2));
    
        detector_ = cv::ORB::create();
        descriptor_ = cv::ORB::create();
        matcher_ = cv::DescriptorMatcher::create("BruteForce-Hamming");
    }
};






int main(int argc, char *argv[]){
    rclcpp::init(argc, argv);
    auto node = std::make_shared<poseEstimation3d2d>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}