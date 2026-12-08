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

using std::placeholders::_1;

class orbFeaturesRos2 : public rclcpp::Node
{
private:

    void imageCallback(const sensor_msgs::msg::Image::ConstSharedPtr msg){
        
        std::vector<cv::KeyPoint> keypoints_1_, keypoints_2_;
        cv::Mat descriptors_1_, descriptors_2_;
        std::chrono::steady_clock::time_point t1_, t2_;
        std::chrono::duration<double> time_used_;
        try{
            auto cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
            actual_frame_ = cv_ptr->image;
            if(has_prev_frame_){



                //−− detect Oriented FAST
                t1_ = std::chrono::steady_clock::now();
                detector_->detect(prev_frame_, keypoints_1_);
                detector_->detect(actual_frame_, keypoints_2_);

                //−− compute BRIEF descriptor
                descriptor_->compute(prev_frame_, keypoints_1_, descriptors_1_);
                descriptor_->compute(actual_frame_, keypoints_2_, descriptors_2_);
                t2_ = std::chrono::steady_clock::now();
                time_used_ = std::chrono::duration<double> (t2_ - t1_);
                RCLCPP_INFO_ONCE(this->get_logger(), "extract ORB cost = %.6f seconds", time_used_.count());
                cv::Mat out_prev_frame;
                cv::drawKeypoints(prev_frame_, keypoints_1_, out_prev_frame, 
                    cv::Scalar::all(-1), cv::DrawMatchesFlags::DEFAULT);
                // cv::imshow("ORB", out_prev_frame);
                // cv::waitKey(1);


                
                //−− use Hamming distance to match the features
                std::vector<cv::DMatch> matches_;
                
                if (descriptors_1_.empty() || descriptors_2_.empty()) {
                    prev_frame_ = actual_frame_.clone();
                    return;
                }
                t1_ = std::chrono::steady_clock::now();
                matcher_->match(descriptors_1_, descriptors_2_, matches_);
                t2_ = std::chrono::steady_clock::now();
                time_used_ = std::chrono::duration<double> (t2_ - t1_);
                RCLCPP_INFO_ONCE(this->get_logger(), "match ORB cost = %.6f seconds", time_used_.count());
                if (matches_.empty()) {
                    prev_frame_ = actual_frame_.clone();
                    return;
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
                std::vector<cv::DMatch> good_matches;
                for (auto i = 0; i < matches_.size(); i++){
                    if (matches_[i].distance <= std::max(2 * min_dist_, 30.0)){
                        good_matches.push_back(matches_[i]);
                    }
                    
                }
                
                cv::Mat frame_match_;
                cv::Mat frame_goodmatch_;
                cv::drawMatches(prev_frame_, keypoints_1_, actual_frame_, keypoints_2_, matches_, frame_match_);
                cv::drawMatches(prev_frame_, keypoints_1_, actual_frame_, keypoints_2_, good_matches, frame_goodmatch_);
                // cv::imshow("all matches", frame_match_);
                // cv::imshow("good matches", frame_goodmatch_);
                // cv::waitKey(1);

                auto keypoints_out_msg = cv_bridge::CvImage(msg->header, sensor_msgs::image_encodings::BGR8, out_prev_frame).toImageMsg();
                camera_frame_keypoints_pub_->publish(*keypoints_out_msg);
                auto matches_out_msg = cv_bridge::CvImage(msg->header, sensor_msgs::image_encodings::BGR8, frame_match_).toImageMsg();
                camera_frame_keypoints_matches_pub_->publish(*matches_out_msg);
                auto good_matches_out_msg = cv_bridge::CvImage(msg->header, sensor_msgs::image_encodings::BGR8, frame_goodmatch_).toImageMsg();
                camera_frame_keypoints_good_matches_pub_->publish(*good_matches_out_msg);
            }
            prev_frame_ = actual_frame_.clone();
            has_prev_frame_ = true;
        }
        catch(const cv_bridge::Exception& e){
             RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
        }
    }
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr camera_rgb_image_stream_sub_; 
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr camera_frame_keypoints_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr camera_frame_keypoints_matches_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr camera_frame_keypoints_good_matches_pub_;

    cv::Mat actual_frame_;
    cv::Mat prev_frame_;
    bool has_prev_frame_{false};
    cv::Ptr<cv::FeatureDetector> detector_;
    cv::Ptr<cv::DescriptorExtractor> descriptor_;
    cv::Ptr<cv::DescriptorMatcher> matcher_;

public:
    orbFeaturesRos2(): Node("orb_cv_node"){
        camera_rgb_image_stream_sub_ = create_subscription<sensor_msgs::msg::Image>
                        ("/camera/realsense2_camera_node/color/image_raw", 
            rclcpp::SensorDataQoS(), std::bind(&orbFeaturesRos2::imageCallback, this, _1));

        camera_frame_keypoints_pub_ = create_publisher<sensor_msgs::msg::Image>
                        ("/image_keypoints", rclcpp::SensorDataQoS());

        camera_frame_keypoints_matches_pub_ = create_publisher<sensor_msgs::msg::Image>
                        ("/matched_keypoints", rclcpp::SensorDataQoS());


        camera_frame_keypoints_good_matches_pub_ = create_publisher<sensor_msgs::msg::Image>
                        ("/good_matched_keypoints", rclcpp::SensorDataQoS());

        detector_ = cv::ORB::create();
        descriptor_ = cv::ORB::create();
        matcher_ = cv::DescriptorMatcher::create("BruteForce-Hamming");

    }
    
};

int main(int argc, char *argv[]){
    rclcpp::init(argc, argv);
    auto node = std::make_shared<orbFeaturesRos2>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}