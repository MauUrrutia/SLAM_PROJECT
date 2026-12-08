#include <iostream>
#include <cmath>

#include <Eigen/Core>
#include <Eigen/Dense>


int main(int argc, char *argv[]){

    Eigen::Matrix3d rotation_matrix = Eigen::Matrix3d::Identity(); 

    Eigen::AngleAxisd rotation_vector(M_PI / 4, Eigen::Vector3d(0, 0, 1));
    std::cout.precision(3);
    std::cout << "rotation_matrix = \n" << rotation_vector.matrix() << std::endl;

    rotation_matrix = rotation_vector.toRotationMatrix();

    Eigen::Vector3d v(1, 0, 0);
    Eigen::Vector3d v_rotated = rotation_vector * v;

    std::cout << "(1, 0 ,0) after rotation (by angle axis) = " << v_rotated.transpose() << std::endl;

    //usando la matriz de rotacion
    v_rotated = rotation_matrix * v;
    std::cout << "(1, 0 ,0) after rotation (by matrix) = " << v_rotated.transpose() << std::endl;


    //Angulo de Euler 
    Eigen::Vector3d euler_angles = rotation_matrix.eulerAngles(0, 1, 2); //XYZ -> RPY
    std::cout << "roll, pitch, yaw = " << euler_angles.transpose() << std::endl;

    // Euclidean transformation matrix using Eigen::Isometry
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity(); //AUnque se llama 3d, es esencialmente una matriz 4x4
    T.rotate(rotation_vector);
    T.pretranslate(Eigen::Vector3d(1, 3, 4));

    std::cout << "Transform matrix = \n" << T.matrix() << std::endl;

    // Use the transformation matrix for coordinate transformation
    Eigen::Vector3d v_transformed = T * v;  // Equivalent to R∗v+t
    std::cout << "v_transformed = " << v_transformed.transpose() << std::endl;

    // For affine and projective transformations, use Eigen::Affine3d and Eigen::
    // Projective3d.

    // Quaternion
    // You can assign AngleAxis directly to quaternions, and vice versa

    Eigen::Quaterniond q = Eigen::Quaterniond(rotation_vector);

    std::cout << "quaternion From rotation vector: " << q.coeffs().transpose() << std::endl;
    // Note that the order of coeffs is (x, y, z, w), w is the real part, the first
    // three are the imaginary part
   

    // can also assign a rotation matrix to it
    q = Eigen::Quaterniond(rotation_matrix);
    std::cout << "quaternion from rotation matrix = " <<q.coeffs().transpose() << std::endl;

    // Rotate a vector with a quaternion and use overloaded multiplication
    v_rotated = q*v;  // Note that the math is qvq^{−1}
    std::cout << "(1, 0 ,0) after rotation " << v_rotated.transpose() << std::endl;
    // expressed by regular vector multiplication, it should be calculated as follows
    std::cout << "Shoukd be equal to " << (q * Eigen::Quaterniond(0, 1, 0 ,0) * q.inverse()).coeffs().transpose() << std::endl;

    return 0;
}
