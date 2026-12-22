#pragma once

#include <vector>
#include <algorithm>
namespace dnn {

double dotProduct(const std::vector<double>& a, const std::vector<double>& b);

double sum(const std::vector<double>& values);

// Encodes value as a one-hot vector of numClasses elements: the element at index value is 1.0
// and every other element is 0.0. Throws std::out_of_range if value is negative or >= numClasses.
std::vector<double> encodeAsOneHot(double value, std::size_t numClasses);

// Divides every value by the largest value in the vector.
template <typename T>
    std::vector<double> normalize(const std::vector<T>& values) {
    const int maxValue = *std::max_element(values.begin(), values.end());

    std::vector<double> normalized(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        normalized[i] = static_cast<double>(values[i]) / maxValue;
    }
    return normalized;
}

// Divides every value by maxValue.
    template <typename T>
std::vector<double> normalize(const std::vector<T>& values, int maxValue) {
        std::vector<double> normalized(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) {
            normalized[i] = static_cast<double>(values[i]) / maxValue;
        }
        return normalized;
    }
}
