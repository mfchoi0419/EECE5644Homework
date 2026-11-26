#include "mlp.h"

#include <cmath>
#include <algorithm>
#include <stdexcept>

MLPClassifier::MLPClassifier(const MLPConfig& config)
    : config_(config), rng_(config.seed)
{
    if (config_.hiddenNeurons == 0 ||
        config_.learningRate <= 0.0 ||
        config_.epochs <= 0)
    {
        throw std::invalid_argument(
            "Invalid MLP configuration.");
    }
}

void MLPClassifier::intializeWeights()
{
    rng_.seed(config_.seed);

    std::uniform_real_distribution<double>
        distribution(-0.1, 0.1);

    hiddenLayer_.resize(config_.hiddenNeurons);

    for (auto& neuron : hiddenLayer_)
    {
        neuron.w1 = distribution(rng_);
        neuron.w2 = distribution(rng_);

        neuron.bias = 0.0;

        neuron.outputWeight = distribution(rng_);
    }

    outputBias_ = 0.0;
}

double MLPClassifier::activation(double z) const
{
    return z * z;
}

double MLPClassifier::activationDerivative(double z) const
{
    return 2.0 * z;
}

double MLPClassifier::sigmoid(double z) const
{
    if (z >= 0.0)
    {
        return 1.0 / (1.0 + std::exp(-z));
    }

    const double expZ = std::exp(z);

    return expZ / (1.0 + expZ);
}

double MLPClassifier::forward(
    const Sample& sample,
    std::vector<double>& hiddenZ,
    std::vector<double>& hiddenOutputs) const
{
    const std::size_t H = hiddenLayer_.size();

    hiddenZ.resize(H);
    hiddenOutputs.resize(H);

    double outputZ = outputBias_;

    for (std::size_t j = 0; j < H; ++j)
    {
        const auto& neuron = hiddenLayer_[j];

        hiddenZ[j] = 
            neuron.w1 * sample.x1
            + neuron.w2 * sample.x2
            + neuron.bias;

        hiddenOutputs[j] = 
            activation(hiddenZ[j]);

        outputZ += 
            neuron.outputWeight * hiddenOutputs[j];
    }

    return sigmoid(outputZ);
}

void MLPClassifier::backpropogate(
    const Sample& sample)
{
    std::vector<double> hiddenZ;
    std::vector<double> hiddenOutputs;

    const double prediction = forward(
        sample,
        hiddenZ,
        hiddenOutputs
    );

    const double target = 
        (sample.label + 1.0) / 2.0;

    const double outputDelta = 
        prediction - target;

    const double lr = config_.learningRate;

    for (std::size_t j = 0; j < hiddenLayer_.size(); ++j)
    {
        auto& neuron = hiddenLayer_[j];

        const double hiddenDelta = 
            outputDelta
            * neuron.outputWeight
            * activationDerivative(hiddenZ[j]);
        
        neuron.outputWeight -= 
            lr * outputDelta * hiddenOutputs[j];

        neuron.w1 -=
            lr * hiddenDelta * sample.x1;

        neuron.w2 -= 
            lr * hiddenDelta * sample.x2;

        neuron.bias -=
            lr * hiddenDelta;
    }

    outputBias_ -= lr * outputDelta;
}

void MLPClassifier::train(const Dataset& data)
{
    if (data.empty())
    {
        throw std::invalid_argument(
            "Cannot train on an empty dataset.");
    }

    trained_ = false;

    intializeWeights();

    Dataset shuffledData = data;

    for (int epoch = 0; epoch < config_.epochs; ++epoch)
    {
        std::shuffle(
            shuffledData.begin(),
            shuffledData.end(),
            rng_ 
        );

        for (const auto& sample : shuffledData)
        {
            backpropogate(sample);
        }

        for (const auto& neuron : hiddenLayer_)
        {
            if (!std::isfinite(neuron.w1) ||
                !std::isfinite(neuron.w2) ||
                !std::isfinite(neuron.bias) ||
                !std::isfinite(neuron.outputWeight))
            {
                throw std::runtime_error(
                    "MLP training diverged. "
                    "Reduce the learning rate.");
            }
        }

        if (!std::isfinite(outputBias_))
        {
            throw std::runtime_error(
                "MLP output bias diverged.");
        }
    }

    trained_ = true;
}

double MLPClassifier::decisionFunction(
    const Sample& sample) const 
{
    if (!trained_)
    {
        throw std::runtime_error(
            "MLP has not been trained.");
    }

    double outputZ = outputBias_;

    for (const auto& neuron : hiddenLayer_)
    {
        const double z =
            neuron.w1 * sample.x1
            + neuron.w2 * sample.x2 
            + neuron.bias;

        outputZ +=
            neuron.outputWeight * activation(z);
    }

    return outputZ;
}

int MLPClassifier::predict(
    const Sample& sample) const
{
    return decisionFunction(sample) >= 0.0 ? 1 : -1;
}

double MLPClassifier::evaluate(
    const Dataset& data) const 
{
    if (data.empty())
    {
        throw std::invalid_argument(
            "Cannot evaluate an empty dataset.");
    }

    std::size_t incorrect = 0;

    for (const auto& sample : data)
    {
        if (predict(sample) != sample.label)
        {
            ++incorrect;
        }
    }

    return static_cast<double>(incorrect) / data.size();
}