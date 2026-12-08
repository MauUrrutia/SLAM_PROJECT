#include<iostream>
#include<vector>
#include<algorithm>
#include<Eigen/Core>
#include<Eigen/Geometry>

int main(int argc, char *argv[]){
    //Robot 1
    Eigen::Quaterniond q1{0.35, 0.2, 0.3, 0.1};
    //Quaternions must be normalized before use
    q1.normalize();
    Eigen::Vector3d t1{0.3, 0.1, 0.1};
    //Robot 2
    Eigen::Quaterniond q2{-0.5, 0.4, -0.1, 0.2};
    //Quaternions must be normalized before use
    q2.normalize();
    Eigen::Vector3d t2{-0.1, 0.5, 0.3};

    Eigen::Vector3d p1{0.5, 0, 0.2};

    Eigen::Isometry3d T1w(q1), T2w(q2);
    T1w.pretranslate(t1);
    // T1R1 = T1w 
    T1w.pretranslate(t2);
    // T2R2 = T2w

    Eigen::Vector3d p2 = T2w * T1w.inverse() * p1;
    std::cout << std::endl << p2.transpose() << std::endl;
}