#include "gmm.h"

#include <iostream>
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <numeric>

GaussianMixtureModel::GaussianMixtureModel(
    const GMMConfig& config)
    : config_(config), rng_(config.seed)
{
    if (config_.numComponents == 0 ||
        config_.maxIterations <= 0 ||
        config_.tolerance <= 0.0)
    {
        throw std::invalid_argument(
            "Invalid GMM configuration.");
    }
}

void GaussianMixtureModel::initialize(
    const FeatureDataset& data)
{
    if (data.empty() ||
        data.size() < config_.numComponents)
    {
        throw std::invalid_argument(
            "Insufficient data for GMM initialization.");
    }

    initialized_ = false;

    rng_.seed(config_.seed);

    components_.clear();

    components_.resize(config_.numComponents);

    FeatureVector globalMean = 
        FeatureVector::Zero();

    for (const auto& sample : data)
    {
        globalMean += sample;
    }

    globalMean /=
        static_cast<double>(data.size());

    CovarianceMatrix globalCovariance = 
        CovarianceMatrix::Zero();

    for (const auto& sample : data)
    {
        const FeatureVector difference = 
            sample - globalMean;

        globalCovariance +=
            difference * difference.transpose();
    }

    globalCovariance /=
        static_cast<double>(data.size());

    std::vector<std::size_t> indices(data.size());

    std::iota(indices.begin(), indices.end(), 0);

    std::shuffle(
        indices.begin(),
        indices.end(),
        rng_
    );

    const double initialWeight = 
        1.0 / static_cast<double>(
            config_.numComponents);
    
    for (std::size_t k = 0; k < config_.numComponents; ++k)
    {
        components_[k].distribution.setParameters(
            data[indices[k]],
            globalCovariance
        );

        components_[k].weight = initialWeight;
    }

    initialized_ = true;
}

double GaussianMixtureModel::logSumExp(
    const Eigen::VectorXd& values) const
{
    const double maximum = values.maxCoeff();

    return maximum + 
        std::log(
            (values.array() - maximum)
                .exp()
                .sum()
        );
}

Eigen::VectorXd GaussianMixtureModel::componentLogProbabilities(
    const FeatureVector& sample) const
{
    if (!initialized_)
    {
        throw std::runtime_error(
            "GMM has not been initialized.");
    }

    Eigen::VectorXd values(
        components_.size());

    for (std::size_t k = 0; k < components_.size(); ++k)
    {
        values(k) = 
            std::log(components_[k].weight)
            +
            components_[k].distribution.logProbability(sample);
    }

    return values;
}

double GaussianMixtureModel::logProbability(
    const FeatureVector& sample) const
{
    const Eigen::VectorXd values = 
        componentLogProbabilities(sample);

    return logSumExp(values);
}

double GaussianMixtureModel::logLikelihood(
    const FeatureDataset& data) const
{
    if (data.empty())
    {
        throw std::invalid_argument(
            "Dataset cannot be empty.");
    }

    double total = 0.0;

    for (const auto& sample : data)
    {
        total += logProbability(sample);
    }

    return total;
}

double GaussianMixtureModel::averageLogLikelihood(
    const FeatureDataset& data) const
{
    return logLikelihood(data) / 
        static_cast<double>(data.size());
}

Eigen::VectorXd GaussianMixtureModel::responsibilities(
    const FeatureVector& sample) const
{
    const Eigen::VectorXd values = 
        componentLogProbabilities(sample);

    const double denominator = 
        logSumExp(values);

    return (values.array() - denominator).exp().matrix();
}

int GaussianMixtureModel::predict(
    const FeatureVector& sample) const
{
    const Eigen::VectorXd posterior = 
        responsibilities(sample);

    Eigen::Index bestComponent;

    posterior.maxCoeff(&bestComponent);

    return static_cast<int>(bestComponent);
}

void GaussianMixtureModel::printSummary() const
{
    if (!initialized_)
    {
        throw std::runtime_error(
            "GMM has not been initialized.");
    }

    std::cout << "Number of Components: "
              << components_.size() << '\n';

    double totalWeight = 0.0;

    for (std::size_t k = 0; k < components_.size(); ++k)
    {
        std::cout << "\nComponent "
                  << k + 1 << ":\n";

        std::cout << "Weight: "
                  << components_[k].weight
                  << '\n';

        std::cout << "Mean: "
                  << components_[k].distribution   
                                   .getMean()
                                   .transpose()
                  << '\n';

        totalWeight += components_[k].weight;
    }

    std::cout << "\nTotal Mixture Weight: "
              << totalWeight << '\n';
}

Eigen::MatrixXd GaussianMixtureModel::expectationStep(
    const FeatureDataset& data) const
{
    Eigen::MatrixXd responsibilityMatrix(
        data.size(),
        components_.size() 
    );

    for (std::size_t i = 0; i < data.size(); ++i)
    {
        responsibilityMatrix.row(i) = 
            responsibilities(data[i]).transpose();
    }

    return responsibilityMatrix;
}

void GaussianMixtureModel::maximizationStep(
    const FeatureDataset& data,
    const Eigen::MatrixXd& responsibilityMatrix)
{
    const std::size_t N = data.size();

    const std::size_t K = components_.size();

    const double minimumCount = 1e-8;

    for (std::size_t k = 0; k < K; ++k)
    {
        const double Nk = 
            responsibilityMatrix.col(k).sum();

        if (Nk < minimumCount)
        {
            components_[k].weight = 
                minimumCount / static_cast<double>(N);

            continue;
        }

        FeatureVector newMean = 
            FeatureVector::Zero();

        for (std::size_t i = 0; i < N; ++i)
        {
            newMean +=
                responsibilityMatrix(i, k) * data[i];
        }

        newMean /= Nk;

        CovarianceMatrix newCovariance = 
            CovarianceMatrix::Zero();

        for (std::size_t i = 0; i < N; ++i)
        {
            const FeatureVector difference = 
                data[i] - newMean;

            newCovariance +=
                responsibilityMatrix(i, k) * 
                difference * 
                difference.transpose();
        }

        newCovariance /= Nk;

        components_[k].distribution.setParameters(
            newMean,
            newCovariance 
        );

        components_[k].weight = 
            Nk / static_cast<double>(N);
    }

    double totalWeight = 0.0;

    for (const auto& component : components_)
    {
        totalWeight += component.weight;
    }

    for (auto& component : components_)
    {
        component.weight /= totalWeight;
    }
}

void GaussianMixtureModel::train(
    const FeatureDataset& data)
{
    initialize(data);

    logLikelihoodHistory_.clear();

    converged_ = false;

    iterations_ = 0;

    double previousLogLikelihood = 
        averageLogLikelihood(data);

    logLikelihoodHistory_.push_back(
        previousLogLikelihood
    );
    if (config_.verbose)
    {
        std::cout << "Initial Average Log-Likelihood: "
                  << previousLogLikelihood << '\n';
    }

    for (int iteration = 1; iteration <= config_.maxIterations; ++iteration)
    {
        const Eigen::MatrixXd responsibilityMatrix = 
            expectationStep(data);

        maximizationStep(
            data,
            responsibilityMatrix 
        );

        const double currentLogLikelihood = 
            averageLogLikelihood(data);

        if (!std::isfinite(currentLogLikelihood))
        {
            throw std::runtime_error(
                "GMM training produced invalid log-likelihood");
        }

        logLikelihoodHistory_.push_back(
            currentLogLikelihood
        );

        const double difference =
            std::abs(
                currentLogLikelihood - 
                previousLogLikelihood 
            );

        iterations_ = iteration;

        if (config_.verbose)
        {
            std::cout << "Iteration " << iteration 
                  << " | Average Log-Likelihood: "
                  << currentLogLikelihood
                  << " | Change: "
                  << difference
                  << '\n';
        }

        if (difference < config_.tolerance)
        {
            converged_ = true;

            if (config_.verbose)
            {
                std::cout << "EM converged after "
                          << iteration 
                          << " iterations.\n";
            }

            break;
        }

        previousLogLikelihood = 
            currentLogLikelihood;
    }

    if (!converged_ && config_.verbose)
    {
        std::cout << "Maximum number of iterations reached.\n";
    }
}

const std::vector<double>&
GaussianMixtureModel::getLogLikelihoodHistory() const
{
    return logLikelihoodHistory_;
}

bool GaussianMixtureModel::hasConverged() const
{
    return converged_;
}

int GaussianMixtureModel::getIterations() const
{
    return iterations_;
}