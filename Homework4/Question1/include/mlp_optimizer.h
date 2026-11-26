#pragma once

#include "mlp.h"
#include "cross_validation.h"

#include <vector>
#include <string>
#include <cstddef>

struct MLPResult
{
    MLPConfig config;

    double trainingError;
    double validationError;
};

class MLPOptimizer
{
public:
    MLPOptimizer(
        const std::vector<std::size_t>& hiddenValues,
        double learningRate = 0.01,
        int epochs = 500);

    std::vector<MLPResult> gridSearch(
        const std::vector<Fold>& folds) const;
    
    MLPResult selectBest(
        const std::vector<MLPResult>& results) const;
    
    void exportResults(
        const std::vector<MLPResult>& results,
        const std::string& filename) const;

private:
    std::vector<std::size_t> hiddenValues_;
    
    double learningRate_;

    int epochs_;
};      