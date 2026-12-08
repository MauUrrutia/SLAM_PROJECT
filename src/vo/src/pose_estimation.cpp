//Feature Matching
#include <rclcpp/rclcpp.hpp>
#include <rclcpp/qos.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <chrono>
#include <vector>
#include <algorithm>
#include <sstream>


using std::placeholders::_1;

class poseEstimation2d2d : public rclcpp::Node
{
private:

    void imageCallback(const sensor_msgs::msg::Image::ConstSharedPtr msg){
        try{
            auto cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
            actual_frame_ = cv_ptr->image;
            if(has_prev_frame_){
                std::vector<cv::KeyPoint> keypoints_1_, keypoints_2_;
                cv::Mat descriptors_1_, descriptors_2_;
                std::vector<cv::DMatch> matches_, good_matches_;
                bool is_extract =  extractOrb(prev_frame_, actual_frame_, keypoints_1_, keypoints_2_, descriptors_1_, descriptors_2_);
                    if(is_extract){
                        bool is_matched = matchOrb(descriptors_1_, descriptors_2_, matches_, good_matches_);
                        if(is_matched){ 
                            if (good_matches_.size() < 8) {
                                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                                                    "Not enough good matches: %zu", good_matches_.size());
                                prev_frame_ = actual_frame_.clone();
                                has_prev_frame_ = true;
                                return;
                            }                         
                            RCLCPP_INFO_ONCE(this->get_logger(), "Total: %zu set of feature points", good_matches_.size());

                            //−− Estimate the motion between two frames
                            cv::Mat R_, t_;
                            poseEstimation2d2dAlgorithm(keypoints_1_, keypoints_2_, good_matches_, R_, t_);
                            
                            //−− Check E=t^R∗scale
                            cv::Mat t_x_=(cv::Mat_<double>(3,3) <<              0,          -t_.at<double>(2, 0),   t_.at<double>(1, 0),
                                                                    t_.at<double>(2, 0),                0,         -t_.at<double>(0,0),
                                                                    -t_.at<double>(1, 0),    t_.at<double>(0, 0),            0);
                            
                            logMat("t^R", t_x_ * R_);

                            //triangulation
                            std::vector<cv::Point3d> points_3d_;
                            triangulatePointFromMatches(keypoints_1_, keypoints_2_, good_matches_, R_, t_, points_3d_);
                            RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                                "Triangulated points: %zu", points_3d_.size());
                            publishDepthDebugImage(prev_frame_, actual_frame_, keypoints_1_, keypoints_2_, good_matches_, points_3d_, R_, t_, msg->header);
                            //−− Check epipolar constraints
                            checkEpipolarConstraints(keypoints_1_, keypoints_2_, good_matches_, R_, t_x_);
                            publishDebugImages(prev_frame_, actual_frame_, keypoints_1_, keypoints_2_, good_matches_, msg->header);

                        }
                    }
            }
            prev_frame_ = actual_frame_.clone();
            has_prev_frame_ = true;
        }
        catch(const cv_bridge::Exception& e){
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

    void poseEstimation2d2dAlgorithm(const std::vector<cv::KeyPoint> &keypoints_1_, const std::vector<cv::KeyPoint> &keypoints_2_, 
                                     const std::vector<cv::DMatch> &matches_, cv::Mat &R, cv::Mat &t){
            //camera intrinsics //change based on camera and cameras resolution
        cv::Mat K_ = (cv::Mat_<double>(3, 3) <<     613.8200073242188,     0,                        316.4670104980469,
                                                                         0,      613.8358764648438, 237.07778930664062,
                                                                         0,             0,                   1);
        std::vector<cv::Point2f> points1_;
        std::vector<cv::Point2f> points2_;    
        for (size_t i = 0; i < matches_.size(); i++)
        {
            points1_.push_back(keypoints_1_[matches_[i].queryIdx].pt);
            points2_.push_back(keypoints_2_[matches_[i].trainIdx].pt);
        }

        //--Calculate fundamental matrix
        cv::Mat fundamental_matrix_;
        fundamental_matrix_ = cv::findFundamentalMat(points1_, points2_, cv::FM_8POINT);
        logMat("fundamental matrix", fundamental_matrix_);

        //−− Calculate essential matrix
        cv::Point2d principal_point_(634.700500488281, 355.61669921875); // camera principal point
        double focal_length_ = (920.753784179688 + 920.72998046875) / 2; // camera focal length
        cv::Mat essential_matrix_;
        essential_matrix_ = cv::findEssentialMat(points1_, points2_, focal_length_, principal_point_);
        logMat("essential matrix", essential_matrix_);
        //−− Calculate homography matrix
        //−− But the scene is not planar, and calculating the homography matrix here is of little significance
        cv::Mat homography_matrix_;
        homography_matrix_ = cv::findHomography(points1_, points2_, cv::RANSAC, 3);
        logMat("homography matrix", homography_matrix_);


        //−− Recover rotation and translation from the essential matrix.
        cv::recoverPose(essential_matrix_, points1_, points2_, R, t, focal_length_, principal_point_);
        // 1) logs de matrices
        logMat("Rotation matrix", R);
        logMat("Translation vector", t);
    }

    cv::Point2d pixel2cam (const cv::Point2d &p, const cv::Mat &K)
    {
        return cv::Point2d
            (
                ( p.x - K.at<double> ( 0,2 ) ) / K.at<double> ( 0,0 ),
                ( p.y - K.at<double> ( 1,2 ) ) / K.at<double> ( 1,1 )
            );
    }

    void logMat(const std::string& name, const cv::Mat& M) {
        std::ostringstream oss;
        oss << M;
        RCLCPP_INFO_ONCE(this->get_logger(), "%s:\n%s", name.c_str(), oss.str().c_str());
    }

    //−− Check epipolar constraints
    void checkEpipolarConstraints(const std::vector<cv::KeyPoint> &keypoints_1_, const std::vector<cv::KeyPoint> &keypoints_2_,
                                  const std::vector<cv::DMatch> &good_matches_, const cv::Mat &R_, const cv::Mat &t_x_){
        cv::Mat K_ = (cv::Mat_<double>(3, 3) <<     613.8200073242188,     0,                        316.4670104980469,
                                                                         0,      613.8358764648438, 237.07778930664062,
                                                                         0,             0,                   1);
        for (const auto &i : good_matches_)
        {
            cv::Point2d pt1 = pixel2cam ( keypoints_1_[ i.queryIdx ].pt, K_ );
            cv::Mat y1 = ( cv::Mat_<double> ( 3,1 ) << pt1.x, pt1.y, 1 );
            cv::Point2d pt2 = pixel2cam ( keypoints_2_[ i.trainIdx ].pt, K_ );
            cv::Mat y2 = ( cv::Mat_<double> ( 3,1 ) << pt2.x, pt2.y, 1 );
            cv::Mat d = y2.t() * t_x_ * R_ * y1;
            double err = d.at<double>(0,0);
            RCLCPP_INFO_ONCE(this->get_logger(), "epipolar constraint = %.6e", err);
        }
    }

    //triangulation
    void triangulatePointFromMatches(const std::vector<cv::KeyPoint> &keypoint_1_, const std::vector<cv::KeyPoint> &keypoint_2_,
                                     const std::vector<cv::DMatch> &good_matches_, const cv::Mat &R_, const cv::Mat &t_, 
                                     std::vector<cv::Point3d> &points_)
    {
        cv::Mat T1_ = (cv::Mat_<double>(3, 4)<< 1, 0, 0, 0,
                                                0, 1, 0, 0,
                                                0, 0, 1, 0);
        cv::Mat T2_ = (cv::Mat_<double>(3, 4)<< R_.at<double>(0, 0), R_.at<double>(0, 1), R_.at<double>(0, 2), t_.at<double>(0, 0),
                                               R_.at<double>(1, 0), R_.at<double>(1, 1), R_.at<double>(1, 2), t_.at<double>(1, 0),
                                               R_.at<double>(2, 0), R_.at<double>(2, 1), R_.at<double>(2, 2), t_.at<double>(2, 0));
        cv::Mat K_ = (cv::Mat_<double>(3, 3) <<     613.8200073242188,     0,                        316.4670104980469,
                                                                         0,      613.8358764648438, 237.07778930664062,
                                                                         0,             0,                   1);
        std::vector<cv::Point2f> pts1_, pts2_;
        for (auto &&i : good_matches_)
        {
            pts1_.push_back(pixel2cam(keypoint_1_[i.queryIdx].pt, K_));
            pts2_.push_back(pixel2cam(keypoint_2_[i.trainIdx].pt, K_));
        }
        
        cv::Mat pts_4d_;
        cv::triangulatePoints(T1_, T2_, pts1_, pts2_, pts_4d_);

        // Convert to non−homogeneous coordinates
        for (size_t i = 0; i < pts_4d_.cols; i++)
        {
            cv::Mat x = pts_4d_.col(i);
            x /= x.at<double>(3, 0); // [] [] []
            cv::Point3d p(
                x.at<double>(0, 0),
                x.at<double>(1, 0),
                x.at<double>(2, 0)
            );
            points_.push_back(p);
        }
    }

    cv::Scalar getColor(float depth) {
        float up_th = 50.0f, low_th = 0.1f;
        float d = std::clamp(depth, low_th, up_th);
        float ratio = (d - low_th) / (up_th - low_th);
        return cv::Scalar(255.0 * ratio, 0.0, 255.0 * (1.0 - ratio)); // BGR
    }

    void publishDepthDebugImage(
        const cv::Mat& prev_frame_,
        const cv::Mat& actual_frame_,
        const std::vector<cv::KeyPoint>& keypoints_1_,
        const std::vector<cv::KeyPoint>& keypoints_2_,
        const std::vector<cv::DMatch>& good_matches_,
        const std::vector<cv::Point3d>& points_3d_,
        const cv::Mat& R_, const cv::Mat& t_,
        const std_msgs::msg::Header& header_)
    {
        cv::Mat img1_plot = prev_frame_.clone();
        cv::Mat img2_plot = actual_frame_.clone();

        size_t n = std::min(good_matches_.size(), points_3d_.size());
        int positive_z1 = 0, positive_z2 = 0;

        for (size_t i = 0; i < n; ++i) {
            const auto& m = good_matches_[i];
            const auto& X = points_3d_[i];

            // depth en cam1
            float depth1 = static_cast<float>(X.z);
            if (depth1 > 0.0f) positive_z1++;

            cv::circle(img1_plot, keypoints_1_[m.queryIdx].pt, 2, getColor(depth1), 2);

            // depth en cam2: X2 = R*X + t
            cv::Mat X1 = (cv::Mat_<double>(3,1) << X.x, X.y, X.z);
            cv::Mat X2 = R_ * X1 + t_;
            float depth2 = static_cast<float>(X2.at<double>(2,0));
            if (depth2 > 0.0f) positive_z2++;

            cv::circle(img2_plot, keypoints_2_[m.trainIdx].pt, 2, getColor(depth2), 2);
        }

        // métricas rápidas
        double ratio1 = (n > 0) ? static_cast<double>(positive_z1) / n : 0.0;
        double ratio2 = (n > 0) ? static_cast<double>(positive_z2) / n : 0.0;
        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
            "Triangulation valid Z+: cam1=%.2f cam2=%.2f (n=%zu)", ratio1, ratio2, n);

        // publica ambas imágenes
        auto msg1 = cv_bridge::CvImage(header_, sensor_msgs::image_encodings::BGR8, img1_plot).toImageMsg();
        auto msg2 = cv_bridge::CvImage(header_, sensor_msgs::image_encodings::BGR8, img2_plot).toImageMsg();

        camera_frame_depth_prev_pub_->publish(*msg1);
        camera_frame_depth_actual_pub_->publish(*msg2);
    }



    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr camera_rgb_image_stream_sub_; 
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr camera_frame_keypoints_good_matches_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr camera_frame_depth_prev_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr camera_frame_depth_actual_pub_;
    
    
    cv::Mat actual_frame_;
    cv::Mat prev_frame_;
    bool has_prev_frame_{false};
    cv::Ptr<cv::FeatureDetector> detector_;
    cv::Ptr<cv::DescriptorExtractor> descriptor_;
    cv::Ptr<cv::DescriptorMatcher> matcher_;

public:
    poseEstimation2d2d(): Node("pose_estimation_2d2d_node"){
        camera_rgb_image_stream_sub_ = create_subscription<sensor_msgs::msg::Image>
                        ("/camera/realsense2_camera_node/color/image_raw", 
            rclcpp::SensorDataQoS(), std::bind(&poseEstimation2d2d::imageCallback, this, _1));

        camera_frame_keypoints_good_matches_pub_ = create_publisher<sensor_msgs::msg::Image>
                        ("/good_matched_keypoints", rclcpp::SensorDataQoS());

        camera_frame_depth_prev_pub_ = create_publisher<sensor_msgs::msg::Image>(
                         "/triangulation_depth_prev", rclcpp::SensorDataQoS());

        camera_frame_depth_actual_pub_ = create_publisher<sensor_msgs::msg::Image>(
                        "/triangulation_depth_actual", rclcpp::SensorDataQoS());

        detector_ = cv::ORB::create();
        descriptor_ = cv::ORB::create();
        matcher_ = cv::DescriptorMatcher::create("BruteForce-Hamming");

    }
    
};

int main(int argc, char *argv[]){
    rclcpp::init(argc, argv);
    auto node = std::make_shared<poseEstimation2d2d>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}