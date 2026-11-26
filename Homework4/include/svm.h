#pragma once

#include "dataset.h"

#include <vector>
#include <cstddef>
#include <random>

struct SVMConfig
{
    double C = 1.0;
    double kernelWidth = 1.0;
    double tolerance = 0.001;

    int maxPasses = 10;
    int maxIterations = 1000;
};

class SVMClassifier
{
public:
    explicit SVMClassifier(const SVMConfig& config);

    void train(const Dataset& data);
    
    double decisionFunction(const Sample& sample) const;

    int predict(const Sample& sample) const;

    double evaluate(const Dataset& data) const;

private:
    SVMConfig config_;

    Dataset trainingData_;

    std::vector<double> alphas_;

    std::vector<std::vector<double>> kernelMatrix_;

    double bias_ = 0.0;

    std::mt19937 rng_;

    double kernel(
        const Sample& a,
        const Sample& b
    ) const;

    void buildKernelMatrix();

    double trainingDecision(std::size_t index) const;

    bool updatePair(std::size_t i, std::size_t j);
};