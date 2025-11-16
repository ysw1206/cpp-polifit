#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <Eigen/Dense>

namespace py = pybind11;

Eigen::VectorXd polyfit_eigen(const Eigen::VectorXd &x,
                              const Eigen::VectorXd &y,
                              int degree)
{
    int n = x.size();
    degree = std::min(degree, n - 1);

    Eigen::MatrixXd A(n, degree + 1);

    for (int i = 0; i < n; i++) {
        double p = 1.0;
        for (int j = 0; j <= degree; j++) {
            A(i, j) = p;
            p *= x(i);
        }
    }

    // solve using SVD
    Eigen::VectorXd coeffs =
        A.bdcSvd<Eigen::ComputeThinU | Eigen::ComputeThinV>()
         .solve(y);

    return coeffs;
}

py::array_t<double> polyfit(py::array_t<double> x_in,
                            py::array_t<double> y_in,
                            int degree)
{
    // Convert NumPy arrays into Eigen
    py::buffer_info bx = x_in.request();
    py::buffer_info by = y_in.request();

    if (bx.size != by.size)
        throw std::runtime_error("x and y must have same length");

    int n = bx.size;

    Eigen::VectorXd x(n), y(n);
    double *px = (double *)bx.ptr;
    double *py_ = (double *)by.ptr;

    for (int i = 0; i < n; i++) {
        x(i) = px[i];
        y(i) = py_[i];
    }

    Eigen::VectorXd coeffs = polyfit_eigen(x, y, degree);

    // Return as NumPy array - copy data to avoid dangling pointer
    py::array_t<double> result(coeffs.size());
    double* result_ptr = (double*)result.request().ptr;
    for (int i = 0; i < coeffs.size(); i++) {
        result_ptr[i] = coeffs(i);
    }
    return result;
}

PYBIND11_MODULE(polyfit_cpp, m) {
    m.doc() = "C++ polyfit using Eigen + pybind11";
    m.def("polyfit", &polyfit, "Polynomial fit");
}
