#include <iostream>
#include <ctime>
#include <Eigen/Core>

//Operaciones algbraicas y similares
#include <Eigen/Dense>
#define MATRIX_SIZE 50

int main(int argc, char * argv[]){
// All vectors and matrices in Eigen are Eigen::Matrix, which is a template
// class. Its first three parameters are: data type, row, column Declare a 2∗3
// float matrix
    Eigen::Matrix<float, 2, 3> matrix_23;
    
    Eigen::Vector3d v_3d;
    Eigen::Matrix<float, 3, 1> vd_3d;

    Eigen::Matrix3d matrix_33 = Eigen::Matrix3d::Zero();

    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> matrix_dynamic;
    Eigen::MatrixXd matrix_x;

    matrix_23 << 1, 2, 3, 4, 5, 6;
    std::cout << "matrix 2x3: \n" << matrix_23 << std::endl;

    // Use () to access elements in the matrix
    for(size_t i = 0; i < 2; i++)
    {
        for(size_t j = 0; j < 3; j++)
        {
            std::cout << matrix_23(i ,j) << "\t";
        }
        std::cout << std::endl;
    }

    v_3d << 3, 2, 1;
    vd_3d << 4, 5, 6;

    // In Eigen you can't mix two different types of matrices, like this is
    // wrong Matrix<double, 2, 1> result_wrong_type = matrix_23 ∗ v_3d;
    // It should be explicitly converted
    Eigen::Matrix<double, 2, 1> result = matrix_23.cast<double>() * v_3d;
    std::cout << "[1, 2, 3, 4, 5, 6]*[3, 2, 1]= " << result.transpose() << std:: endl;

    Eigen::Matrix<float, 2, 1> result2 = matrix_23 * vd_3d;
    std::cout << "[1, 2, 3, 4, 5, 6]*[4, 5, 6]= " << result2.transpose() << std::endl;

    //Incompatibilidad en la dimension de la matriz o vector
    // Eigen::Matrix<double, 2, 3> result_wrong_dimension = matrix_23.cast<double>() * v_3d;

    matrix_33 = Eigen::Matrix3d::Random();
    std::cout << "random matrix: \n" << matrix_33 << std::endl;
    std::cout << "transpose: \n" << matrix_33.transpose() << std::endl;
    std::cout << "sum: " << matrix_33.sum() << std::endl;
    std::cout << "trace: " << matrix_33.trace() << std::endl;
    std::cout << "times 10: \n" << 10 * matrix_33 << std::endl;
    std::cout << "inverse: \n" << matrix_33.inverse() << std::endl;
    std::cout << "det: \n" << matrix_33.determinant() << std::endl;

    //Eigenvalues
    //matrices reales simetricas pueden garantizar la correcta diagonalizacion
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen_solver(matrix_33.transpose() * matrix_33);
    std::cout << "eigen valores: \n" << eigen_solver.eigenvalues() << std::endl;
    std::cout << "eigen vectores: \n" << eigen_solver.eigenvectors() << std::endl;

    //Solucion de equaciones usando la forma general Ax = b
    
    Eigen::Matrix<double, MATRIX_SIZE, MATRIX_SIZE> matrix_NN = 
        Eigen::MatrixXd::Random(MATRIX_SIZE, MATRIX_SIZE);
    matrix_NN = 
        matrix_NN * matrix_NN.transpose();
    Eigen::Matrix<double, MATRIX_SIZE, 1> v_Nd = Eigen::MatrixXd::Random(MATRIX_SIZE, 1);
    
    std::clock_t time_stt = clock();
    Eigen::Matrix<double, MATRIX_SIZE, 1> x = matrix_NN.inverse() * v_Nd;

    std::cout << "time of normal inverse is "
              << 1000 * (clock() - time_stt) / (double)CLOCKS_PER_SEC << "ms" << std::endl;

    std::cout << "x = " << x.transpose() << std::endl;

    // Usually solved by matrix decomposition, such as QR decomposition, the speed
    // will be much faster

    time_stt = clock();
    x = matrix_NN.colPivHouseholderQr().solve(v_Nd);

    std::cout << "time of Qr decomposition is "
              << 1000 * (clock() - time_stt) / (double)CLOCKS_PER_SEC << "ms" << std::endl;
    std::cout << "x = " << x.transpose() << std::endl;

    // For positive definite matrices, you can also use cholesky decomposition to
    // solve equations.

    time_stt = clock();
    x = matrix_NN.ldlt().solve(v_Nd);
    std::cout << "time of ldlt decomposition is "
              << 1000 * (clock() - time_stt) / (double)CLOCKS_PER_SEC << "ms" << std::endl;

    std::cout << "x = " <<x.transpose() << std::endl;

    return 0;







}
