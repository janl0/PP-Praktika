#include <loss/BinaryCrossEntropy.h>

#include <MathUtils.h>

#include <algorithm>
#include <cmath>

namespace dnn {

double BinaryCrossEntropy::getCostValue(const std::vector<double>& predictedOutput, const std::vector<double>& actualOutput) const {
    std::vector<double> logPredictedOutput(predictedOutput.size());
    std::vector<double> logOneMinusPredictedOutput(predictedOutput.size());
    std::vector<double> oneMinusActualOutput(actualOutput.size());

    for (std::size_t i = 0; i < predictedOutput.size(); ++i) {
        const double clampedPredictedOutput = clampProbability(predictedOutput[i]);
        logPredictedOutput[i] = std::log(clampedPredictedOutput);
        logOneMinusPredictedOutput[i] = std::log(1.0 - clampedPredictedOutput);
        oneMinusActualOutput[i] = 1.0 - actualOutput[i];
    }

    return -(dotProduct(actualOutput, logPredictedOutput) + dotProduct(oneMinusActualOutput, logOneMinusPredictedOutput))
           / static_cast<double>(predictedOutput.size());
}

double BinaryCrossEntropy::getAccuracyValue(const std::vector<double>& predictedOutput, const std::vector<double>& actualOutput) const {
    std::size_t correct = 0;
    for (std::size_t i = 0; i < predictedOutput.size(); ++i) {
        const double predictedClass = predictedOutput[i] > 0.5 ? 1.0 : 0.0;
        if (predictedClass == actualOutput[i]) {
            ++correct;
        }
    }
    return static_cast<double>(correct) / static_cast<double>(predictedOutput.size());
}

std::vector<double> BinaryCrossEntropy::getGradient(const std::vector<double>& predictedOutput, const std::vector<double>& actualOutput) const {
    std::vector<double> gradient(predictedOutput.size());
    for (std::size_t i = 0; i < predictedOutput.size(); ++i) {
        const double clampedPredictedOutput = clampProbability(predictedOutput[i]);
        gradient[i] = -(actualOutput[i] / clampedPredictedOutput - (1.0 - actualOutput[i]) / (1.0 - clampedPredictedOutput))
                      / static_cast<double>(predictedOutput.size());
    }
    return gradient;
}

std::string BinaryCrossEntropy::getName() const {
    return "binary_cross_entropy";
}

}
