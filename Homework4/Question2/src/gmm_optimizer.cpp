#include "gmm_optimizer.h"

#include <iostream>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <cmath>

GMMOptimizer::GMMOptimizer(
    const std::vector<std::size_t>& componentValues,
    int maxIterations,
    double tolerance)
    : componentValues_(componentValues),
      maxIterations_(maxIterations),
      tolerance_(tolerance)
{
    if (componentValues_.empty() ||
        maxIterations_ <= 0 ||
        tolerance_ <= 0.0)
    {
        throw std::invalid_argument(
            "Invalid GMM optimizer configuration.");
    }
    
    for (const auto components : componentValues_)
    {
        if (components == 0)
        {
            throw std::invalid_argument(
                "Number of components must be positive.");
        }
    }
}

std::vector<GMMResult> GMMOptimizer::gridSearch(
    const std::vector<Fold>& folds) const
{
    if (folds.empty())
    {
        throw std::invalid_argument(
            "Cross-validation folds cannot be empty.");
    }

    std::vector<GMMResult> results;

    results.reserve(componentValues_.size());

    for (const auto components : componentValues_)
    {
        GMMConfig config;

        config.numComponents = components;

        config.maxIterations = maxIterations_;

        config.tolerance = tolerance_;

        config.seed = 42;

        config.verbose = false;

        double totalTrainingLogLikelihood = 0.0;

        double totalValidationLogLikelihood = 0.0;

        double totalIterations = 0.0;

        std::size_t convergedFolds = 0;

        std::cout << "\n=== Testing K = "
                  << components << " ===\n";

        for (std::size_t i = 0; i < folds.size(); ++i)
        {
            GaussianMixtureModel model(config);

            model.train(folds[i].training);

            const double trainingLogLikelihood =
                model.averageLogLikelihood(
                    folds[i].training
                );

            const double validationLogLikelihood =
                model.averageLogLikelihood(
                    folds[i].validation
                );

            if (!std::isfinite(trainingLogLikelihood) ||
                !std::isfinite(validationLogLikelihood))
            {
                throw std::runtime_error(
                    "Invalid cross-validation log-likelihood.");
            }

            totalTrainingLogLikelihood +=
                trainingLogLikelihood;

            totalValidationLogLikelihood +=
                validationLogLikelihood;

            totalIterations += model.getIterations();

            if (model.hasConverged())
            {
                ++convergedFolds;
            }

            std::cout << "Fold " << i + 1
                      << " | Training LL: "
                      << trainingLogLikelihood
                      << " | Validation LL: "
                      << validationLogLikelihood
                      << " | Iterations: "
                      << model.getIterations()
                      << " | Converged: "
                      << (model.hasConverged() ? "Yes" : "No")
                      << std::endl;
        }

        const double foldCount =
            static_cast<double>(folds.size());

        GMMResult result;

        result.config = config;

        result.trainingLogLikelihood =
            totalTrainingLogLikelihood / foldCount;

        result.validationLogLikelihood =
            totalValidationLogLikelihood / foldCount;

        result.averageIterations =
            totalIterations / foldCount;

        result.convergedFolds = convergedFolds;

        results.push_back(result);

        std::cout << "\nAverage Training Log-Likelihood: "
                  << result.trainingLogLikelihood << '\n';

        std::cout << "Average Validation Log-Likelihood: "
                  << result.validationLogLikelihood << '\n';

        std::cout << "Average Iterations: "
                  << result.averageIterations << '\n';

        std::cout << "Converged Folds: "
                  << result.convergedFolds
                  << "/" << folds.size() << '\n';
    }

    return results;
}

GMMResult GMMOptimizer::selectBest(
    const std::vector<GMMResult>& results) const 
{
    if (results.empty())
    {
        throw std::invalid_argument(
            "No GMM results available.");
    }

    GMMResult best = results.front();

    for (const auto& result : results)
    {
        if (result.validationLogLikelihood >
            best.validationLogLikelihood)
        {
            best = result;
        }
    }

    return best;
}

void GMMOptimizer::exportResults(
    const std::vector<GMMResult>& results,
    const std::string& filename) const
{
    std::ofstream file(filename);

    if (!file)
    {
        throw std::runtime_error(
            "Unable to export GMM results.");
    }

    file << "Components,"
         << "TrainingLogLikelihood,"
         << "ValidationLogLikelihood,"
         << "AverageIterations,"
         << "ConvergedFolds\n";

    file << std::setprecision(10);

    for (const auto& result : results)
    {
        file << result.config.numComponents << ","
             << result.trainingLogLikelihood << ","
             << result.validationLogLikelihood << ","
             << result.averageIterations << ","
             << result.convergedFolds << '\n';
    }
}