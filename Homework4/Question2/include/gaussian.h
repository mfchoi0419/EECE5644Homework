#pragma once

#include "image_loader.h"
#include <Eigen/Dense>

using CovarianceMatrix = 
    Eigen::Matrix<double,
                        FEATURE_DIMENSION,
                        FEATURE_DIMENSION>;

class GaussianDistribution
{
public:
    GaussianDistribution();

    GaussianDistribution(
        const FeatureVector& mean,
        const CovarianceMatrix& covariance);
    
    void setParameters(
        const FeatureVector& mean,
        const CovarianceMatrix& covariance);
    
    double logProbability(
        const FeatureVector& sample) const;
    
    double probability(
        const FeatureVector& sample) const;
    
    const FeatureVector& getMean() const;

    const CovarianceMatrix& getCovariance() const;

private:
        FeatureVector mean_;
        CovarianceMatrix covariance_;
        CovarianceMatrix choleskyL_;

        double logDeterminant_;

        void updateCache();
};