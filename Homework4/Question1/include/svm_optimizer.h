#pragma once

#include "svm.h"
#include "cross_validation.h"

#include <vector>
#include <string>

struct SVMResult
{
    SVMConfig config;

    double trainingError;
    double validationError;
};

class SVMOptimizer
{
public:
    SVMOptimizer(
        const std::vector<double>& cValues,
        const std::vector<double>& kernelWidths);

    std::vector<SVMResult> gridSearch(
        const std::vector<Fold>& folds) const;

    SVMResult selectBest(
        const std::vector<SVMResult>& results) const;
    
    void exportResults(
        const std::vector<SVMResult>& results,
        const std::string& filename) const;

private:
        std::vector<double> cValues_;
        std::vector<double> kernelWidths_;
};