#include <Layer.h>

#include <MathUtils.h>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace dnn {

Layer::Layer(uint64_t id, uint64_t seed, uint64_t layerInputSize, uint64_t layerOutputSize,
             ActivationFunction* activationFunction, std::string  name)
    : id(id), name(std::move(name)), seed(seed), layerInputSize(layerInputSize), layerOutputSize(layerOutputSize),
      activationFunction(activationFunction) {
    accumulatedDWeights.assign(layerOutputSize, std::vector<double>(layerInputSize, 0.0));
    accumulatedDBias.assign(layerOutputSize, 0.0);
}

Layer::~Layer() {
    delete activationFunction;
}

void Layer::init() {
    std::mt19937 randomGenerator(seed);

    // Glorot/Xavier uniform initialization:
    // scales the weight range by fan-in/fan-out so pre-activation variance stays roughly O(1)
    // regardless of layer width, instead of growing with layerInputSize the way a fixed
    // [-1, 1] range does.
    const double limit = std::sqrt(6.0 / static_cast<double>(layerInputSize + layerOutputSize));
    std::uniform_real_distribution<double> distribution(-limit, limit);

    weights.assign(layerOutputSize, std::vector<double>(layerInputSize));
    for (auto& row : weights) {
        for (double& value : row) {
            value = distribution(randomGenerator);
        }
    }

    // Zero-initialized bias
    bias.assign(layerOutputSize, 0.0);
}

void Layer::setParameters(std::vector<std::vector<double>> weights, std::vector<double> bias) {
    this->weights = std::move(weights);
    this->bias = std::move(bias);
}

void Layer::forwardPropagation(const std::vector<double>& previousLayerOutput) {
    preActivationOutput.assign(layerOutputSize, 0.0);

#pragma omp parallel for
    for (uint64_t i = 0; i < layerOutputSize; ++i) {
        preActivationOutput[i] = dotProduct(weights[i], previousLayerOutput) + bias[i];
    }

#pragma omp parallel for
    activationOutput.assign(layerOutputSize, 0.0);
    for (uint64_t i = 0; i < layerOutputSize; ++i) {
        activationOutput[i] = activationFunction->activation(preActivationOutput[i]);
    }
}

void Layer::backwardPropagation(const std::vector<double>& dActivationOutput, const std::vector<double>& previousLayerOutput) {
    if (!activationFunction) {
        throw std::logic_error("No activation Function specified");
    }

    std::vector<double> dPreActivation(layerOutputSize);

#pragma omp parallel for
    for (uint64_t i = 0; i < layerOutputSize; ++i) {
        dPreActivation[i] = dActivationOutput[i] * activationFunction->activationBackwards(preActivationOutput[i]);
    }

    dWeights.assign(layerOutputSize, std::vector<double>(layerInputSize));

#pragma omp parallel for
    for (uint64_t i = 0; i < layerOutputSize; ++i) {
        const double factor = dPreActivation[i];

#pragma omp simd
        for (uint64_t j = 0; j < layerInputSize; ++j) {
            dWeights[i][j] = factor * previousLayerOutput[j];
        }
    }

    dBias = dPreActivation;

#pragma omp parallel for
    for (uint64_t i = 0; i < layerOutputSize; ++i) {
#pragma omp simd
        for (uint64_t j = 0; j < layerInputSize; ++j) {
            accumulatedDWeights[i][j] += dWeights[i][j];
        }
        accumulatedDBias[i] += dBias[i];
    }
    ++numProcessedSamples;

    dPreviousLayerOutput.assign(layerInputSize, 0.0);

#pragma omp parallel for
    for (uint64_t j = 0; j < layerInputSize; ++j) {
        std::vector<double> weightsColumn(layerOutputSize);
        for (uint64_t i = 0; i < layerOutputSize; ++i) {
            weightsColumn[i] = weights[i][j];
        }
        dPreviousLayerOutput[j] = dotProduct(weightsColumn, dPreActivation);
    }
}

void Layer::commitToWeights(double learningRate) {
    if (numProcessedSamples == 0) {
        return;
    }

    const auto sampleCount = static_cast<double>(numProcessedSamples);
    for (auto& row : accumulatedDWeights) {
        for (double& value : row) {
            value /= sampleCount;
        }
    }
    for (double& value : accumulatedDBias) {
        value /= sampleCount;
    }

    updateParameters(accumulatedDWeights, accumulatedDBias, learningRate);

    accumulatedDWeights.assign(layerOutputSize, std::vector<double>(layerInputSize, 0.0));
    accumulatedDBias.assign(layerOutputSize, 0.0);
    numProcessedSamples = 0;
}

void Layer::updateParameters(const std::vector<std::vector<double>>& dWeights, const std::vector<double>& dBias, const double learningRate) {
    for (uint64_t i = 0; i < layerOutputSize; ++i) {
        for (uint64_t j = 0; j < layerInputSize; ++j) {
            weights[i][j] -= learningRate * dWeights[i][j];
        }
        bias[i] -= learningRate * dBias[i];
    }
}

uint64_t Layer::getId() const {
    return id;
}

const std::string& Layer::getName() const {
    return name;
}

const std::vector<double>& Layer::getActivationOutput() const {
    return activationOutput;
}

const std::vector<double>& Layer::getPreActivationOutput() const {
    return preActivationOutput;
}

ActivationFunction* Layer::getActivationFunction() const {
    return activationFunction;
}

const std::vector<std::vector<double>>& Layer::getWeights() const {
    return weights;
}

const std::vector<double>& Layer::getBias() const {
    return bias;
}

const std::vector<double>& Layer::getDPreviousLayerOutput() const {
    return dPreviousLayerOutput;
}

const std::vector<std::vector<double>>& Layer::getDWeights() const {
    return dWeights;
}

const std::vector<double>& Layer::getDBias() const {
    return dBias;
}

}
