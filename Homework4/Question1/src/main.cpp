#include "dataset.h"
#include "cross_validation.h"
#include "svm.h"
#include "svm_optimizer.h"
#include "visualization.h"
#include "mlp.h"
#include "mlp_optimizer.h"

#include <iostream>
#include <filesystem>
#include <exception>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

int main()
{
    try
    {
        std::filesystem::create_directories("data");

        DataGenerator generator(42);

        const Dataset trainingData = generator.generate(1000);
        const Dataset testData = generator.generate(10000);

        std::cout << "=== Training Dataset ===\n";
        printDatasetSummary(trainingData);

        std::cout << "\n=== Testing Dataset ===\n";
        printDatasetSummary(testData);

        exportDataset(trainingData,  "data/training.csv");
        exportDataset(testData, "data/testing.csv");

        std::cout << "\nDataset generation completed.\n";

        CrossValidator validator(10, 42);

        const auto folds = validator.split(trainingData);

        std::cout << "\n=== Cross-Validation Folds ===\n";

        for (std::size_t i = 0; i < folds.size(); ++i)
        {
            std::cout << "Fold " << i + 1 
                      << " | Training: " << folds[i].training.size()
                      << " | Validation: " << folds[i].validation.size()
                      << '\n';
        }

        std::cout << "\n=== SVM Hyperparameter Optimization ===\n";

        const std::vector<double> cValues = 
        {
            0.01, 0.1, 1.0, 10.0, 100.0 
        };

        const std::vector<double> kernelWidths = 
        {
            0.1, 0.5, 1.0, 2.0, 5.0
        };

        SVMOptimizer optimizer(cValues, kernelWidths);

        const auto svmResults = 
            optimizer.gridSearch(folds);

        const SVMResult bestSVM = 
            optimizer.selectBest(svmResults);

        optimizer.exportResults(
            svmResults,
            "data/svm_cv_results.csv"
        );

        std::cout << "\n=== Optimal SVM Configuration ===\n";

        std::cout << "Optimal C: "
                  << bestSVM.config.C << '\n';

        std::cout << "Optimal Kernel Width: "
                  << bestSVM.config.kernelWidth << '\n';

        std::cout << "Average Training Error: "
                  << bestSVM.trainingError * 100.0
                  << "%\n";

        std::cout << "Average Validation Error: "
                  << bestSVM.validationError * 100.0
                  << "%\n";

        std::cout << "\n=== Final SVM Training ===\n";

        SVMClassifier finalSVM(bestSVM.config);

        finalSVM.train(trainingData);

        const double finalSVMTrainingError =
            finalSVM.evaluate(trainingData);

        const double finalSVMTestingError =
            finalSVM.evaluate(testData);

        std::cout << "Training Samples: "
                << trainingData.size() << '\n';

        std::cout << "Testing Samples: "
                << testData.size() << '\n';

        std::cout << "Final Training Error: "
                << finalSVMTrainingError * 100.0
                << "%\n";

        std::cout << "Final Testing Error: "
                << finalSVMTestingError * 100.0
                << "%\n";

        std::cout << "Final Testing Accuracy: "
                << (1.0 - finalSVMTestingError) * 100.0
                << "%\n";

        std::cout << "\n=== Exporting SVM Results ===\n";

        Visualizer::exportDecisionBoundary(
            [&finalSVM](const Sample& sample)
            {
                return finalSVM.decisionFunction(sample);
            },
            "data/svm_boundary.csv"
        );

        Visualizer::exportPredictions(
            testData,
            [&finalSVM](const Sample& sample)
            {
                return finalSVM.predict(sample);
            },
            "data/svm_predictions.csv"
        );

        std::cout << "SVM results exported successfully.\n";

        std::cout << "\n=== MLP Hyperparameter Optimization ===\n";

        const std::vector<std::size_t> hiddenValues =
        {
            1, 2, 4, 8, 16, 32, 64
        };

        MLPOptimizer mlpOptimizer(
            hiddenValues,
            0.001,
            500
        );

        const auto mlpResults =
            mlpOptimizer.gridSearch(folds);

        const MLPResult bestMLP =
            mlpOptimizer.selectBest(mlpResults);

        mlpOptimizer.exportResults(
            mlpResults,
            "data/mlp_cv_results.csv"
        );

        std::cout << "\n=== Optimal MLP Configuration ===\n";

        std::cout << "Optimal Hidden Neurons: "
                << bestMLP.config.hiddenNeurons << '\n';

        std::cout << "Learning Rate: "
                << bestMLP.config.learningRate << '\n';

        std::cout << "Epochs: "
                << bestMLP.config.epochs << '\n';

        std::cout << "Average Training Error: "
                << bestMLP.trainingError * 100.0
                << "%\n";

        std::cout << "Average Validation Error: "
                << bestMLP.validationError * 100.0
                << "%\n";        

        std::cout << "\n=== Final MLP Training ===\n";

        MLPClassifier finalMLP(bestMLP.config);

        finalMLP.train(trainingData);

        const double finalMLPTrainingError =
            finalMLP.evaluate(trainingData);

        const double finalMLPTestingError =
            finalMLP.evaluate(testData);

        std::cout << "Training Samples: "
                << trainingData.size() << '\n';

        std::cout << "Testing Samples: "
                << testData.size() << '\n';

        std::cout << "Final Training Error: "
                << finalMLPTrainingError * 100.0
                << "%\n";

        std::cout << "Final Testing Error: "
                << finalMLPTestingError * 100.0
                << "%\n";

        std::cout << "Final Testing Accuracy: "
                << (1.0 - finalMLPTestingError) * 100.0
                << "%\n";

        std::cout << "\n=== Exporting MLP Results ===\n";

        Visualizer::exportDecisionBoundary(
            [&finalMLP](const Sample& sample)
            {
                return finalMLP.decisionFunction(sample);
            },
            "data/mlp_boundary.csv"
        );

        Visualizer::exportPredictions(
            testData,
            [&finalMLP](const Sample& sample)
            {
                return finalMLP.predict(sample);
            },
            "data/mlp_predictions.csv"
        );

        std::cout << "MLP results exported successfully.\n";

        std::cout << "\n=== Final Classifier Comparison ===\n";

        std::ofstream comparisonFile("data/model_comparison.csv");

        if (!comparisonFile.is_open())
        {
            throw std::runtime_error(
                "Unable to open comparison file.");
        }

        comparisonFile << "Model,CVTrainingError,"
                    << "CVValidationError,"
                    << "FinalTrainingError,"
                    << "FinalTestingError,"
                    << "FinalTestingAccuracy\n";

        comparisonFile << std::setprecision(10);

        comparisonFile << "SVM,"
                    << bestSVM.trainingError << ','
                    << bestSVM.validationError << ','
                    << finalSVMTrainingError << ','
                    << finalSVMTestingError << ','
                    << 1.0 - finalSVMTestingError << '\n';

        comparisonFile << "MLP,"
                    << bestMLP.trainingError << ','
                    << bestMLP.validationError << ','
                    << finalMLPTrainingError << ','
                    << finalMLPTestingError << ','
                    << 1.0 - finalMLPTestingError << '\n';

        comparisonFile.close();

        std::cout << "Model comparison exported successfully.\n";

        std::cout << std::fixed << std::setprecision(2);

        std::cout << std::left
                << std::setw(30) << "Metric"
                << std::setw(15) << "SVM"
                << std::setw(15) << "MLP"
                << '\n';

        std::cout << std::string(60, '-') << '\n';

        std::cout << std::setw(30) << "CV Training Error (%)"
                << std::setw(15) << bestSVM.trainingError * 100.0
                << std::setw(15) << bestMLP.trainingError * 100.0
                << '\n';

        std::cout << std::setw(30) << "CV Validation Error (%)"
                << std::setw(15) << bestSVM.validationError * 100.0
                << std::setw(15) << bestMLP.validationError * 100.0
                << '\n';

        std::cout << std::setw(30) << "Final Training Error (%)"
                << std::setw(15) << finalSVMTrainingError * 100.0
                << std::setw(15) << finalMLPTrainingError * 100.0
                << '\n';

        std::cout << std::setw(30) << "Final Testing Error (%)"
                << std::setw(15) << finalSVMTestingError * 100.0
                << std::setw(15) << finalMLPTestingError * 100.0
                << '\n';

        std::cout << std::setw(30) << "Final Testing Accuracy (%)"
                << std::setw(15) << (1.0 - finalSVMTestingError) * 100.0
                << std::setw(15) << (1.0 - finalMLPTestingError) * 100.0
                << '\n';

        if (finalSVMTestingError < finalMLPTestingError)
        {
            std::cout << "\nSVM achieved the lowest testing error.\n";
        }
        else if (finalMLPTestingError < finalSVMTestingError)
        {
            std::cout << "\nMLP achieved the lowest testing error.\n";
        }
        else
        {
            std::cout << "\nBoth classifiers achieved equal testing error.\n";
        }
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}