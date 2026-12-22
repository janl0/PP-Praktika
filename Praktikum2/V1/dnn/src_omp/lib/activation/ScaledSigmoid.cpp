#include <activation/ScaledSigmoid.h>

#include <cmath>

namespace dnn {

ScaledSigmoid::ScaledSigmoid(double min, double max) : min(min), max(max) {}

double ScaledSigmoid::activation(double x) {
    const double sigmoid = 1.0 / (1.0 + std::exp(-x));
    return min + (max - min) * sigmoid;
}

double ScaledSigmoid::activationBackwards(double x) {
    const double sigmoid = 1.0 / (1.0 + std::exp(-x));
    return (max - min) * sigmoid * (1.0 - sigmoid);
}

std::string ScaledSigmoid::getName() const {
    return "scaled_sigmoid";
}

double ScaledSigmoid::getMin() const {
    return min;
}

double ScaledSigmoid::getMax() const {
    return max;
}

}
