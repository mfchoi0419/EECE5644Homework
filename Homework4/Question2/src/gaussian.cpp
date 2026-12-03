#include "gaussian.h"

#include <cmath>
#include <stdexcept>

namespace
{
    const double PI = std::acos(-1.0);

    constexpr double REGULARIZATION = 1e-6;
}

GaussianDistribution::GaussianDistribution()
{
    setParameters(
        FeatureVector::Zero(),
        CovarianceMatrix::Identity()
    );
}

GaussianDistribution::GaussianDistribution(
    const FeatureVector& mean,
    const CovarianceMatrix& covariance)
{
    setParameters(mean, covariance);
}

void GaussianDistribution::setParameters(
    const FeatureVector& mean,
    const CovarianceMatrix& covariance)
{
    if (!mean.allFinite() ||
        !covariance.allFinite())
    {
        throw std::invalid_argument(
            "Invalid Gaussian parameters.");
    }

    mean_ = mean;

    covariance_ = 
        0.5 * (covariance + covariance.transpose());

    covariance_ += REGULARIZATION * CovarianceMatrix::Identity();

    updateCache();
}

void GaussianDistribution::updateCache()
{
    Eigen::LLT<CovarianceMatrix> decomposition(
        covariance_);
    
    if (decomposition.info() != Eigen::Success)
    {
        throw std::runtime_error(
            "Covariance matrix is not positive definite.");
    }

    choleskyL_ = decomposition.matrixL();

    logDeterminant_ = 
        2.0 * choleskyL_.diagonal()
                        .array()
                        .log()
                        .sum();
}

double GaussianDistribution::logProbability(
    const FeatureVector& sample) const
{
    const FeatureVector difference =
        sample - mean_;

    const FeatureVector transformed =
        choleskyL_.triangularView<Eigen::Lower>().solve(difference);

    const double mahalanobisDistanceSquared = 
        transformed.squaredNorm();

    return -0.5 * 
    (
        FEATURE_DIMENSION * std::log(2.0 * PI)
        + logDeterminant_
        + mahalanobisDistanceSquared
    );
}

double GaussianDistribution::probability(
    const FeatureVector& sample) const 
{
    return std::exp(logProbability(sample));
}

const FeatureVector&
GaussianDistribution::getMean() const
{
    return mean_;
}

const CovarianceMatrix&
GaussianDistribution::getCovariance() const
{
    return covariance_;
}