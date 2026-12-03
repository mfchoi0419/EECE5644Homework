#pragma once

#include "gaussian.h"

#include <vector>
#include <random>
#include <cstddef>

struct GMMConfig
{
    std::size_t numComponents = 3;

    int maxIterations = 100;

    double tolerance = 1e-4;

    unsigned int seed = 42;

    bool verbose = true;
};

struct GaussianComponent
{
    GaussianDistribution distribution;

    double weight = 0.0;
};

class GaussianMixtureModel
{
public:
    explicit GaussianMixtureModel(
        const GMMConfig& config);
    
    void initialize(const FeatureDataset& data);

    double logProbability(
        const FeatureVector& sample) const;
    
    double logLikelihood(
        const FeatureDataset& data) const;
    
    double averageLogLikelihood(
        const FeatureDataset& data) const;
    
    Eigen::VectorXd responsibilities(
        const FeatureVector& sample) const;
    
    int predict(const FeatureVector& sample) const;

    void printSummary() const;

    void train(const FeatureDataset& data);

    const std::vector<double>& getLogLikelihoodHistory() const;

    bool hasConverged() const;

    int getIterations() const;

private:
    GMMConfig config_;

    std::vector<GaussianComponent> components_;

    std::mt19937 rng_;

    bool initialized_ = false;

    double logSumExp(
        const Eigen::VectorXd& values) const;
    
    Eigen::VectorXd componentLogProbabilities(
        const FeatureVector& sample) const;

    std::vector<double> logLikelihoodHistory_;

    bool converged_ = false;

    int iterations_ = 0;

    Eigen::MatrixXd expectationStep(
        const FeatureDataset& data) const;
    
    void maximizationStep(
        const FeatureDataset& data,
        const Eigen::MatrixXd& responsibilityMatrix);
};