#pragma once

#include "gmm.h"
#include "cross_validation.h"

#include <vector>
#include <string>
#include <cstddef>

struct GMMResult
{
    GMMConfig config;

    double trainingLogLikelihood;

    double validationLogLikelihood;

    double averageIterations;

    std::size_t convergedFolds;
};

class GMMOptimizer
{
public:
    GMMOptimizer(
        const std::vector<std::size_t>& componentValues,
        int maxIterations = 100,
        double tolerance = 1e-4
    );

    std::vector<GMMResult> gridSearch(
        const std::vector<Fold>& folds
    ) const;

    GMMResult selectBest(
        const std::vector<GMMResult>& results 
    ) const;

    void exportResults(
        const std::vector<GMMResult>& results,
        const std::string& filename
    ) const;

private:
    std::vector<std::size_t> componentValues_;

    int maxIterations_;

    double tolerance_;
};