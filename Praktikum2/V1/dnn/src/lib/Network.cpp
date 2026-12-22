#include <Network.h>

#include <iostream>
#include <stdexcept>

namespace dnn {

Network::Network(std::vector<std::tuple<std::vector<std::vector<double>>, std::vector<double>, ActivationFunction*>> layerParameters,
                  LossFunction* lossFunction) {
    this->ownedLossFunction = lossFunction;

    for (auto& [weights, bias, activationFunction] : layerParameters) {
        const uint64_t layerOutputSize = weights.size();
        const uint64_t layerInputSize = weights[0].size();
        const uint64_t id = layers.size();

        layers.push_back(new Layer(id, /*seed=*/0, layerInputSize, layerOutputSize, activationFunction));
        layers.back()->setParameters(std::move(weights), std::move(bias));
    }
}

Network::~Network() {
    for (Layer* layer : layers) {
        delete layer;
    }
    delete ownedLossFunction;
}

Network& Network::addLayer(uint64_t inputDim, uint64_t outputDim, ActivationFunction* activationFunction) {
    const uint64_t id = layers.size();
    layers.push_back(new Layer(id, nextSeed++, inputDim, outputDim, activationFunction));
    layers.back()->init();
    return *this;
}

void Network::fullForwardPropagation(const std::vector<double>& input) {
    initialInput = input;
    std::vector<double> aCurr = input;

    for (auto& layer : layers) {
        layer->forwardPropagation(aCurr);
        aCurr = layer->getActivationOutput();
    }
    output = aCurr;
}

void Network::fullBackwardPropagation(const std::vector<double>& predictedOutput, const std::vector<double>& actualOutput) {
    if (!ownedLossFunction) {
        throw std::logic_error("No loss function specified");
    }

    std::vector<double> dACurr = ownedLossFunction->getGradient(predictedOutput, actualOutput);
    for (auto it = layers.rbegin(); it != layers.rend(); ++it) {
        Layer& layer = **it;
        layer.backwardPropagation(dACurr, getLayerInput(layer.getId()));
        dACurr = layer.getDPreviousLayerOutput();
    }
}

void Network::trainBatch(const std::vector<std::vector<double>>& inputs, const std::vector<std::vector<double>>& actualOutputs,
                          const std::size_t batchSize, const int epochs, const double learningRate) {
    if (!ownedLossFunction) {
        throw std::logic_error("No loss function specified");
    }
    if (inputs.empty() || inputs.size() != actualOutputs.size()) {
        throw std::invalid_argument("trainBatch: inputs/actualOutputs must be the same non-zero size");
    }
    if (batchSize == 0) {
        throw std::invalid_argument("trainBatch: batchSize must be non-zero");
    }

    costHistory.clear();
    accuracyHistory.clear();

    for (int epoch = 0; epoch < epochs; ++epoch) {
        if (epoch == 0 || (epoch + 1) % 10 == 0) {
            std::cout<<"Epoch: "<< epoch+1<<"\n";
        }
        double epochCost = 0.0;
        double epochAccuracy = 0.0;

        for (std::size_t s = 0; s < inputs.size(); ++s) {
            fullForwardPropagation(inputs[s]);
            const std::vector<double>& predictedOutput = getOutput();

            epochCost += ownedLossFunction->getCostValue(predictedOutput, actualOutputs[s]);
            epochAccuracy += ownedLossFunction->getAccuracyValue(predictedOutput, actualOutputs[s]);

            fullBackwardPropagation(predictedOutput, actualOutputs[s]);

            if (s % batchSize==0 || s == inputs.size() - 1) {
                for (const auto& layer : layers) {
                    layer->commitToWeights(learningRate);
                }
            }
        }

        const auto datasetSize = static_cast<double>(inputs.size());
        costHistory.push_back(epochCost / datasetSize);
        accuracyHistory.push_back(epochAccuracy / datasetSize);
    }
}

double Network::computeAccuracy(const std::vector<std::vector<double>>& inputs, const std::vector<std::vector<double>>& actualOutputs) {
    if (!ownedLossFunction) {
        throw std::logic_error("No loss function specified");
    }
    if (inputs.empty() || inputs.size() != actualOutputs.size()) {
        throw std::invalid_argument("computeAccuracy: inputs/actualOutputs must be the same non-zero size");
    }

    double totalCorrect = 0.0;
    for (std::size_t s = 0; s < inputs.size(); ++s) {
        fullForwardPropagation(inputs[s]);
        totalCorrect += ownedLossFunction->getAccuracyValue(getOutput(), actualOutputs[s]);
    }

    return totalCorrect / static_cast<double>(inputs.size());
}

void Network::setLossFunction(LossFunction* lossFunction) {
    delete this->ownedLossFunction;
    this->ownedLossFunction = lossFunction;
}

const LossFunction* Network::getLossFunction() const {
    return ownedLossFunction;
}

const std::vector<double>& Network::getOutput() const {
    return output;
}

const std::vector<double>& Network::getLayerInput(uint64_t layerId) const {
    if (layerId == 0) {
        return initialInput;
    }
    return layers[layerId - 1]->getActivationOutput();
}

const std::vector<double>& Network::getCostHistory() const {
    return costHistory;
}

const std::vector<double>& Network::getAccuracyHistory() const {
    return accuracyHistory;
}

const std::vector<Layer*>& Network::getLayers() const {
    return layers;
}

void Network::setLayers(std::vector<Layer*> newLayers) {
    for (Layer* layer : layers) {
        delete layer;
    }
    layers = std::move(newLayers);
    initialInput.clear();
    output.clear();
    costHistory.clear();
    accuracyHistory.clear();
}

}
