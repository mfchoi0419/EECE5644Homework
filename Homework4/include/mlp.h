#pragma once

#include "dataset.h"

#include <vector>
#include <random>
#include <cstddef>

struct MLPConfig
{
    std::size_t hiddenNeurons = 4;

    double learningRate = 0.01;

    int epochs = 500;

    unsigned int seed = 42;
};

struct HiddenNeuron
{
    double w1;
    double w2;
    double bias;

    double outputWeight;
};

class MLPClassifier
{
public:
    explicit MLPClassifier(const MLPConfig& config);

    void train(const Dataset& data);

    double decisionFunction(const Sample& sample) const;

    int predict(const Sample& sample) const;

    double evaluate(const Dataset& data) const;

private:
    MLPConfig config_;

    std::vector<HiddenNeuron> hiddenLayer_;

    double outputBias_ = 0.0;

    std::mt19937 rng_;

    bool trained_ = false;

    void intializeWeights();

    double activation(double z) const;

    double activationDerivative(double z) const;

    double sigmoid(double z) const;

    double forward(
        const Sample& sample,
        std::vector<double>& hiddenZ,
        std::vector<double>& hiddenOutput
    ) const;

    void backpropogate(const Sample& sample);
};