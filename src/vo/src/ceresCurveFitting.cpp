#include <iostream>
#include <opencv2/opencv.hpp>
#include <ceres/ceres.h>
#include <chrono>

using namespace std;

struct ceresCurveFittingCost
{
    ceresCurveFittingCost(double x, double y) : x_(x), y_(y){}
    template<typename T>
    bool operator()(const T *const abc /*the estimated variables, 3D vector*/, T *residual) const{
    // y−exp(ax^2+bx+c)
    residual[0] = T(y_) - ceres::exp(abc[0] * T(x_) * T(x_) + abc[1] * T(x_) + abc[2]);
    return true;  
    }
    const double x_, y_;
};



int main(int argc, char *argv[]){
    double ar{1.0}, br{2.0}, cr{1.0};   // ground−truth values
    double ae{2.0}, be{-1.0}, ce{5.0};  // initial estimation
    int N = 100;    // num of data points
    double w_sigma = 1.0; // sigma of the noise
    double inv_sigma = 1.0 / w_sigma; 
    cv::RNG rng;    // Random number generator
    
    vector<double> x_data, y_data; //the data

    for (size_t i = 0; i < N; i++)
    {
        double x = i / 100.0;
        x_data.push_back(x);
        y_data.push_back(exp(ar * x * x + br * x + cr) + rng.gaussian(w_sigma * w_sigma));
    }

    double abc[3]{ae, be, ce};

    //construct the problem in ceres
    ceres::Problem problem;
    for (size_t i = 0; i < N; i++)
    {
        problem.AddResidualBlock(
            /*add i−th residual into the problem
            use auto−diff, template params: redisual type, output dimension, input
            dimension
            shoule be same as the struct written before*/

            new ceres::AutoDiffCostFunction<ceresCurveFittingCost, 1, 3>(new ceresCurveFittingCost(x_data[i], y_data[i])), 
                nullptr, abc );
    }
    
    // set the solver options
    ceres::Solver::Options options; // actually there're lots of params can be adjusted
    options.linear_solver_type = ceres::DENSE_NORMAL_CHOLESKY; // use cholesky to solve the normal equation
    options.minimizer_progress_to_stdout = true;
    
    ceres::Solver::Summary summary;

    chrono::steady_clock::time_point t1 = chrono::steady_clock::now();
    ceres::Solve(options, &problem, &summary); // do optimization!
    chrono::steady_clock::time_point t2 = chrono::steady_clock::now();
    chrono::duration<double> time_used = chrono::duration_cast<chrono::duration<double>> (t2 - t1);
    cout << "solve time cost = " << time_used.count() << " seconds. " << endl;

    // get the outpus
    cout << summary.BriefReport() << endl;
    cout << "estimated a,b,c = ";
    for (auto a:abc) cout << a << " ";
    cout << endl;


    return 0;
}