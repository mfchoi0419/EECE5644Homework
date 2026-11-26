#include "svm_optimizer.h"

#include <iostream>
#include <fstream>
#include <stdexcept>
#include <algorithm>
#include <iomanip>

SVMOptimizer::SVMOptimizer(
    const std::vector<double>& cValues,
    const std::vector<double>& kernelWidths)
    : cValues_(cValues), kernelWidths_(kernelWidths)
{
    if (cValues_.empty() || kernelWidths_.empty())
    {
        throw std::invalid_argument(
            "Hyperparameter lists cannot be empty");
    }
}

std::vector<SVMResult> SVMOptimizer::gridSearch(
    const std::vector<Fold>& folds) const 
{
    if (folds.empty())
    {
        throw std::invalid_argument(
            "Cross-validation folds cannot be empty.");
    }

    std::vector<SVMResult> results;

    results.reserve(
        cValues_.size() * kernelWidths_.size()
    );

    for (double C : cValues_)
    {
        for (double width : kernelWidths_)
        {
            SVMConfig config;

            config.C = C;
            config.kernelWidth = width;

            double totalTrainingError = 0.0;
            double totalValidationError = 0.0;

            std::cout << "\nEvaluating C = " << C
                      << ", Width = " << width 
                      << std::endl;

            for (std::size_t i = 0; i < folds.size(); ++i)
            {
                SVMClassifier svm(config);

                svm.train(folds[i].training);

                totalTrainingError += 
                    svm.evaluate(folds[i].training);

                totalValidationError += 
                    svm.evaluate(folds[i].validation);

                std::cout << "Fold " << i + 1
                          << " completed."
                          << std::endl;
            }

            const double averageTrainingError = 
                totalTrainingError / folds.size();

            const double averageValidationError = 
                totalValidationError / folds.size();

            results.push_back({
                config,
                averageTrainingError,
                averageValidationError
            });

            std::cout << "Average Training Error: "
                      << averageTrainingError * 100.0
                      << "%\n";
                
            std::cout << "Average Validation Error: "
                      << averageValidationError * 100.0
                      << "%\n";
        }
    }

    return results;
}

SVMResult SVMOptimizer::selectBest(
    const std::vector<SVMResult>& results) const 
{
    if (results.empty())
    {
        throw std::invalid_argument(
            "No optimization results available.");
    }

    SVMResult best = results[0];

    for (const auto& result : results)
    {
        if (result.validationError <
            best.validationError)
        {
            best = result;
        }
    }

    return best;
}

void SVMOptimizer::exportResults(
    const std::vector<SVMResult>& results,
    const std::string& filename) const 
{
    std::ofstream file(filename);

    if (!file.is_open())
    {
        throw std::runtime_error(
            "Unable to open SVM results file");
    }

    file << "C,KernelWidth,TrainingError,"
         << "ValidationError\n";

    file << std::setprecision(10);

    for (const auto& result : results)
    {
        file << result.config.C << ','
             << result.config.kernelWidth << ','
             << result.trainingError << ','
             << result.validationError << '\n';
    }
}