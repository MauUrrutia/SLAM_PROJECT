#include <rclcpp/rclcpp.hpp>
#include <rclcpp/qos.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <string>
#include <chrono>
#include <Eigen/Core>
#include <Eigen/Dense>

using std::placeholders::_1;


inline float getPixelValue(const cv::Mat &img, float x, float y){
    // boundary check
    if(x < 0) x = 0;
    if(y < 0) y = 0;
    if(x >= img.cols - 1) x = img.cols - 2;
    if(y >= img.rows - 1) y = img.rows - 2;

    float xx = x - std::floor(x);
    float yy = y - std::floor(y);
    int x_a1 = std::min(img.cols - 1, int(x) + 1);
    int y_a1 = std::min(img.rows - 1, int(y) + 1);


    return   (1 -xx) * (1 - yy) * (img.at<uchar>(y, x))
           + (xx) * (1 - yy) * (img.at<uchar>(y, x_a1))
           + (1 - xx) * (yy) * (img.at<uchar>(y_a1, x))
           + (xx) * (yy) * (img.at<uchar>(y_a1, x_a1));
}


class OpticalFlowTracker
{
private:
    const cv::Mat &img1;
    const cv::Mat &img2;
    const std::vector<cv::KeyPoint> &kp1;
    std::vector<cv::KeyPoint> &kp2;
    std::vector<bool> &success;
    bool inverse = true;
    bool has_initial = false;


public:
    OpticalFlowTracker(const cv::Mat &img1_,
        const cv::Mat &img2_,
        const std::vector<cv::KeyPoint> &kp1_,
        std::vector<cv::KeyPoint> &kp2_,
        std::vector<bool> &success_,
        bool inverse_ = true, bool has_initial_ = false) : 
        img1(img1_), img2(img2_), kp1(kp1_), kp2(kp2_), success(success_), inverse(inverse_),
        has_initial(has_initial_){}

        void calculateOpticalFlow(const cv::Range &range){
            int half_patch_size = 4;
            int iterations = 10;
            for (int i = range.start; i < range.end; i++)
            {
                auto kp = kp1[i];
                double dx{0}, dy{0};
                if (has_initial)
                {
                    dx = kp2[i].pt.x - kp.pt.x;
                    dy = kp2[i].pt.y - kp.pt.y;
                }

                double cost{0}, lastcost{0};
                bool succ = true; //indicate if this point succeeded

                Eigen::Matrix2d H = Eigen::Matrix2d::Zero();    // hessian
                Eigen::Vector2d b = Eigen::Vector2d::Zero();    // bias
                Eigen::Vector2d J; //Jacobian
                for (int iter = 0; iter < iterations; iter++)
                {
                    if(inverse == false)
                    {
                        H = Eigen::Matrix2d::Zero();
                        b = Eigen::Vector2d::Zero();
                    } else {
                        // only reset b
                        b = Eigen::Vector2d::Zero();
                    }

                    cost = 0;

                    for (int x = -half_patch_size; x < half_patch_size; x++)
                    {
                        for (int y = -half_patch_size; y < half_patch_size; y++)
                        {
                            double error = getPixelValue(img1, kp.pt.x + x, kp.pt.y + y) - 
                                           getPixelValue(img2, kp.pt.x + x + dx, kp.pt.y + y + dy); //Jacobian
                            if (inverse == false)
                            {
                                J = -1.0 * Eigen::Vector2d(
                                    0.5  * (getPixelValue(img2, kp.pt.x + dx + x + 1, kp.pt.y + dy + y)-
                                            getPixelValue(img2, kp.pt.x + dx + x - 1, kp.pt.y + dy + y)),
                                    0.5  * (getPixelValue(img2, kp.pt.x + dx + x, kp.pt.y + dy + y + 1)-
                                            getPixelValue(img2, kp.pt.x + dx + x, kp.pt.y + dy + y - 1))
                                );
                            } else if(iter == 0){
                                // in inverse mode, J keeps same for all iterations
                                // NOTE this J does not change when dx, dy is updated, so we can store it and only compute error
                                J = -1.0 * Eigen::Vector2d(
                                    0.5  * (getPixelValue(img1, kp.pt.x + x + 1, kp.pt.y + y)-
                                            getPixelValue(img1, kp.pt.x + x - 1, kp.pt.y + y)),
                                    0.5  * (getPixelValue(img1, kp.pt.x + x, kp.pt.y + y + 1)-
                                            getPixelValue(img1, kp.pt.x + x, kp.pt.y + y - 1))
                                );
                            }
                            // compute H, b and set cost;
                            b += -error * J;
                            cost += error * error;
                            if (inverse == false || iter == 0)
                            {
                                // also update H
                                H += J * J.transpose();

                            }
                        } 
                    }
                    // compute update
                    Eigen::Vector2d update = H.ldlt().solve(b);
                    if (std::isnan(update[0])) 
                    {
                        // sometimes occurred when we have a black or white patch and H is irreversible
                        std::cout << "update is nan" << std::endl; 
                        succ = false;
                        break;
                    }

                    if(iter > 0 && cost > lastcost){
                        break;
                    }
                    dx += update[0];
                    dy += update[1];
                    lastcost = cost;
                    succ = true;
                    
                    if (update.norm() < 1e-2) {
                        // converge
                        break;
                    }
                }
                success[i] = succ;
                // set kp2
                kp2[i].pt = kp.pt + cv::Point2f(dx, dy);
            }
            
        }
    
};





class OpticalFlow: public rclcpp::Node
{
private:
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr rgb_image_sub_; 
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr optical_flow_cv_pub_; 
    // rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr optical_flow_multi_pub_; 
    // rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr optical_flow_single_pub_;  
    
    cv::Mat actual_frame_;
    cv::Mat prev_frame_;
    cv::Ptr<cv::GFTTDetector> detector_;

    std::chrono::steady_clock::time_point t1,t2;
    std::chrono::duration<double> time_used;

    bool has_prev_frame_{false};

    std::vector<cv::KeyPoint> kp1_;


    void imageCallback(const sensor_msgs::msg::Image::ConstSharedPtr msg){
        try{
            auto cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::MONO8);
            actual_frame_ = cv_ptr->image;
            if(has_prev_frame_){
                detector_->detect(prev_frame_, kp1_);

                // now lets track these key points in the second image
                // first use single level LK in the validation picture
                // std::vector<cv::KeyPoint>kp2_single_;
                // std::vector<bool> success_kp_single_;
                // opticalFlowSingleLevel(prev_frame_, actual_frame_, kp1_, kp2_single_, success_kp_single_);

                // // then test multi-level LK
                // std::vector<cv::KeyPoint> kp2_multi_;
                // std::vector<bool> success_kp_multi_;
                // t1 = std::chrono::steady_clock::now();
                // opticalFlowMultiLevel(prev_frame_, actual_frame_, kp1_, kp2_multi_, success_kp_multi_, true);
                // t2 = std::chrono::steady_clock::now();
                // time_used = std::chrono::duration_cast<std::chrono::duration<double>>(t2 - t1);
                // // RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "Optical flow by gauss newton cost time = %.6f seconds", time_used.count());

                // use opencv's flow for validation
                std::vector<cv::Point2f> pt1, pt2;
                for(auto &kp:kp1_) pt1.push_back(kp.pt);
                std::vector<uchar> status;
                std::vector<float> error;
                t1 = std::chrono::steady_clock::now();
                cv::calcOpticalFlowPyrLK(prev_frame_, actual_frame_, pt1, pt2, status, error);
                t2 = std::chrono::steady_clock::now();
                time_used = std::chrono::duration_cast<std::chrono::duration<double>>(t2 - t1);
                // RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "optical flow by opencv cost time = %.6f seconds", time_used.count());

                // plot the differences of those functions
                // cv::Mat actual_frame_single;
                // cv::cvtColor(actual_frame_, actual_frame_single, CV_GRAY2BGR);
                // for (size_t i = 0; i < kp2_single_.size(); i++) {
                //     if (success_kp_single_[i]) {
                //         cv::circle(actual_frame_single, kp2_single_[i].pt, 2, cv::Scalar(0, 250, 0), 2);
                //         cv::line(actual_frame_single, kp1_[i].pt, kp2_single_[i].pt, cv::Scalar(0, 250, 0));
                //     }
                // }
                // cv::Mat actual_frame_multi;
                // cv::cvtColor(actual_frame_, actual_frame_multi, CV_GRAY2BGR);
                // for (size_t i = 0; i < kp2_multi_.size(); i++) {
                //     if (success_kp_multi_[i]) {
                //         cv::circle(actual_frame_multi, kp2_multi_[i].pt, 2, cv::Scalar(0, 250, 0), 2);
                //         cv::line(actual_frame_multi, kp1_[i].pt, kp2_multi_[i].pt, cv::Scalar(0, 250, 0));
                //     }
                // }

                cv::Mat actual_frame_CV;
                cv::cvtColor(actual_frame_, actual_frame_CV, CV_GRAY2BGR);
                for (size_t i = 0; i < pt2.size(); i++) {
                    if (status[i]) {
                        cv::circle(actual_frame_CV, pt2[i], 2, cv::Scalar(0, 250, 0), 2);
                        cv::line(actual_frame_CV, pt1[i], pt2[i], cv::Scalar(0, 250, 0));
                    }
                }
                auto optical_flow_cv = cv_bridge::CvImage(msg->header, sensor_msgs::image_encodings::BGR8, actual_frame_CV).toImageMsg();
                optical_flow_cv_pub_->publish(*optical_flow_cv);
                // auto optical_flow_multi = cv_bridge::CvImage(msg->header, sensor_msgs::image_encodings::BGR8, actual_frame_multi).toImageMsg();
                // optical_flow_multi_pub_->publish(*optical_flow_multi);
                // auto optical_flow_single = cv_bridge::CvImage(msg->header, sensor_msgs::image_encodings::BGR8, actual_frame_single).toImageMsg();
                // optical_flow_single_pub_->publish(*optical_flow_single);
                // cv::imshow("tracked single level", actual_frame_single);
                // cv::imshow("tracked multi level", actual_frame_multi);
                // cv::imshow("tracked by opencv", actual_frame_CV);
                // cv::waitKey(1);


            }
            prev_frame_ = actual_frame_.clone();
            has_prev_frame_ = true;
        }
        catch(const cv_bridge::Exception& e){
             RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
        }
    }

    void opticalFlowSingleLevel(const cv::Mat &prev_frame_, const cv::Mat &actual_frame_, const std::vector<cv::KeyPoint> &kp1_,
                                std::vector<cv::KeyPoint> &kp2_, std::vector<bool> &success_, bool inverse_ = false, bool has_initial_guess_ = false)
    {
        kp2_.resize(kp1_.size());
        success_.resize(kp1_.size());
        OpticalFlowTracker tracker(prev_frame_, actual_frame_, kp1_, kp2_, success_, inverse_, has_initial_guess_);
        parallel_for_(cv::Range(0, kp1_.size()), std::bind(&OpticalFlowTracker::calculateOpticalFlow, &tracker, std::placeholders::_1));
    }

    void opticalFlowMultiLevel(const cv::Mat &prev_frame_, const cv::Mat &actual_frame_, const std::vector<cv::KeyPoint> &kp1_,
                                std::vector<cv::KeyPoint> &kp2_, std::vector<bool> &success_, bool inverse = false)
    {
        int pyramids = 4;
        double pyramid_scale = 0.5;
        double scales[] = {1.0, 0.5, 0.25, 0.125};
        
        //create pyramids
        std::chrono::steady_clock::time_point t1_ = std::chrono::steady_clock::now();
        std::vector<cv::Mat> pyr1, pyr2; //image pyramids
        for (int i = 0; i < pyramids; i++)
        {
            if (i == 0)
            {
                pyr1.push_back(prev_frame_);
                pyr2.push_back(actual_frame_);

            } else {
                cv::Mat prev_frame_pyr, actual_frame_pyr;
                cv::resize(pyr1[i - 1], prev_frame_pyr,
                       cv::Size(pyr1[i - 1].cols * pyramid_scale, pyr1[i - 1].rows * pyramid_scale));
                cv::resize(pyr2[i - 1], actual_frame_pyr,
                       cv::Size(pyr2[i - 1].cols * pyramid_scale, pyr2[i - 1].rows * pyramid_scale));
                pyr1.push_back(prev_frame_pyr);
                pyr2.push_back(actual_frame_pyr);
            }
            
        }
        std::chrono::steady_clock::time_point t2_ = std::chrono::steady_clock::now();
        auto time_used_ = std::chrono::duration_cast<std::chrono::duration<double>>(t2_ - t1_);
        // RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "build pyramid time: %.6f seconds", time_used_.count());
        // coarse-to-fine LK tracking in pyramids

        std::vector<cv::KeyPoint> kp1_pyr, kp2_pyr;
        for(auto &kp:kp1_){
            auto kp_top = kp;
            kp_top.pt *=scales[pyramids - 1];
            kp1_pyr.push_back(kp_top);
            kp2_pyr.push_back(kp_top); 
        }

        for (int level = pyramids - 1; level >= 0; level--)
        {
            // from coarse to fine
            success_.clear();
            t1_ = std::chrono::steady_clock::now();
            opticalFlowSingleLevel(pyr1[level], pyr2[level], kp1_pyr, kp2_pyr, success_, inverse, true);
            t2_ = std::chrono::steady_clock::now();
            time_used_ = std::chrono::duration_cast<std::chrono::duration<double>>(t2_ - t1_);
            // RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "track pyr: %d cost time:%.6f seconds", level, time_used_.count());
            if (level > 0) {
                for (auto &kp: kp1_pyr)
                    kp.pt /= pyramid_scale;
                for (auto &kp: kp2_pyr)
                    kp.pt /= pyramid_scale;
            }
        }
        kp2_ = kp2_pyr;
        // kp2_.clear();
        // for (auto &kp: kp2_pyr)
        // kp2_.push_back(kp);
    }

public:
    OpticalFlow(): Node("optical_flow_ros2"){
        rgb_image_sub_ = create_subscription<sensor_msgs::msg::Image>
                        ("/camera/realsense2_camera_node/color/image_raw", 
            rclcpp::SensorDataQoS(), std::bind(&OpticalFlow::imageCallback, this, _1));
        optical_flow_cv_pub_ = create_publisher<sensor_msgs::msg::Image>
                        ("/optical_flow_cv", rclcpp::SensorDataQoS());
        // optical_flow_multi_pub_ = create_publisher<sensor_msgs::msg::Image>
        //                 ("/optical_flow_multi", rclcpp::SensorDataQoS());
        // optical_flow_single_pub_ = create_publisher<sensor_msgs::msg::Image>
        //                 ("/optical_flow_single", rclcpp::SensorDataQoS());

        detector_ =cv::GFTTDetector::create(500, 0.01, 20); //maximum 500 keypoints
    }
   
};





int main(int argc, char *argv[]){
    rclcpp::init(argc, argv);
    auto node = std::make_shared<OpticalFlow>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}


