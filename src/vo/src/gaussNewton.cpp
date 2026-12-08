#include <iostream>
#include <Eigen/Core>
#include <Eigen/Dense>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace Eigen;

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
    
    // start Gauss−Newton iterations
    int iterations = 100;
    double cost = 0, lastCost = 0;
    
    chrono::steady_clock::time_point t1 = chrono::steady_clock::now();

    for (size_t i = 0; i < iterations; i++)
    {
        Matrix3d H = Matrix3d::Zero();  // Hessian = J^T W^{−1} J in Gauss−Newton
        Vector3d b = Vector3d::Zero();  // bias
        cost = 0;

        for (int j = 0; j < N; j++)
        {
            double xi = x_data[j], yi = y_data[j];// the j-th data
            double error = yi - exp(ae * xi * xi + be * xi + ce);
            Vector3d J; //Jacobian
            J[0] = -xi * xi * exp(ae * xi * xi + be * xi + ce);
            J[1] = -xi * exp(ae * xi * xi + be * xi + ce);
            J[2] = -exp(ae * xi * xi + be * xi + ce);

            H += inv_sigma * inv_sigma * J * J.transpose();
            b += -inv_sigma * inv_sigma * error * J;
            cost += error * error;
        }
        //solve Hx = b

        Vector3d dx = H.ldlt().solve(b);
        if (isnan(dx[0])){
            cout << "result is nan!" << endl;
            break;
        }
        if (i > 0 && cost >= lastCost){
            cout << "cost: " << cost << ">= last cost: " << lastCost << ", break." << endl;
            break;
        }
        ae += dx[0];
        be += dx[1];
        ce += dx[2];

        lastCost = cost;
        cout << "total cost: " << cost << ", \t\tupdate: " << dx.transpose() <<
                "\t\testimated params: " << ae << "," << be << "," << ce << endl;
    }
    
    chrono::steady_clock::time_point t2 = chrono::steady_clock::now();
    chrono::duration<double> time_used = chrono::duration_cast<chrono::duration<double>> (t2-t1);

    
    cout << "solve time cost = " << time_used.count() << " seconds. " << endl;
    cout << "estimated abc = " << ae << ", " << be << ", " << ce << endl;
    
    return 0;
}