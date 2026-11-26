#include "mlp_optimizer.h"

#include <iostream>
#include <fstream>
#include <stdexcept>
#include <iomanip>

MLPOptimizer::MLPOptimizer(
    const std::vector<std::size_t>& hiddenValues,
    double learningRate,
    int epochs)
    : hiddenValues_(hiddenValues),
      learningRate_(learningRate),
      epochs_(epochs)
{
    if (hiddenValues_.empty() ||
        learningRate_ <= 0.0 ||
        epochs_ <= 0)
    {
        throw std::invalid_argument(
            "Invalid MLP optimizer configuration.");
    }

    for (std::size_t H : hiddenValues_)
    {
        if (H == 0)
        {
            throw std::invalid_argument(
                "Hidden neuron count must be positive.");
        }
    }
}

std::vector<MLPResult> MLPOptimizer::gridSearch(
    const std::vector<Fold>& folds) const 
{
    if (folds.empty())
    {
        throw std::invalid_argument(
            "Cross-validation folds cannot be empty.");
    }

    std::vector<MLPResult> results;

    results.reserve(hiddenValues_.size());
    
    for (std::size_t H : hiddenValues_)
    {
        MLPConfig config;

        config.hiddenNeurons = H;
        config.learningRate = learningRate_;
        config.epochs = epochs_;

        double totalTrainingError = 0.0;
        double totalValidationError = 0.0;

        std::cout << "\nEvaluating Hidden Neurons = "
                  << H << std::endl;

        for (std::size_t i = 0; i < folds.size(); ++i)
        {
            MLPClassifier mlp(config);

            mlp.train(folds[i].training);

            const double trainingError = 
                mlp.evaluate(folds[i].training);

            const double validationError = 
                mlp.evaluate(folds[i].validation);

            totalTrainingError += trainingError;

            totalValidationError += validationError;

            std::cout << "Fold " << i + 1
                      << " | Training Error: "
                      << trainingError * 100.0
                      << "% | Validation Error: "
                      << validationError * 100.0
                      << "%" << std::endl;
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

    return results;
}

MLPResult MLPOptimizer::selectBest(
    const std::vector<MLPResult>& results) const 
{
    if (results.empty())
    {
        throw std::invalid_argument(
            "No MLP optimization results available.");
    }

    MLPResult best = results[0];

    for (const auto& result : results)
    {
        if (result.validationError < best.validationError)
        {
            best = result;
        }
    }

    return best;
}

void MLPOptimizer::exportResults(
    const std::vector<MLPResult>& results,
    const std::string& filename) const 
{
    std::ofstream file(filename);

    if (!file.is_open())
    {
        throw std::runtime_error(
            "Unable to open MLP results file.");
    }

    file << "HiddenNeurons,TrainingError"
         << "ValidationError\n";

    file << std::setprecision(10);

    for (const auto& result : results)
    {
        file << result.config.hiddenNeurons << ','
             << result.trainingError << ','
             << result.validationError << '\n';
    }
}