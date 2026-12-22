#include <activation/LeakyReLU.h>

namespace dnn {

namespace {

// Small non-zero slope for x < 0, so a unit that goes negative still has a gradient and can
// recover, instead of dying permanently the way plain ReLU's units can.
constexpr double kNegativeSlope = 0.01;

}

double LeakyReLU::activation(double x) {
    return x > 0.0 ? x : kNegativeSlope * x;
}

double LeakyReLU::activationBackwards(double x) {
    return x > 0.0 ? 1.0 : kNegativeSlope;
}

std::string LeakyReLU::getName() const {
    return "leaky_relu";
}

}
