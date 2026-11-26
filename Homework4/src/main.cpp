#include "dataset.h"
#include "cross_validation.h"
#include "svm.h"
#include "svm_optimizer.h"
#include "visualization.h"
#include "mlp.h"

#include <iostream>
#include <filesystem>
#include <exception>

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

        std::cout << "\n=== Initial MLP Test ===\n";

        MLPConfig mlpConfig;

        mlpConfig.hiddenNeurons = 4;
        mlpConfig.learningRate = 0.01;
        mlpConfig.epochs = 500;

        MLPClassifier mlp(mlpConfig);

        mlp.train(folds[0].training);

        const double mlpTrainingError =
            mlp.evaluate(folds[0].training);

        const double mlpValidationError =
            mlp.evaluate(folds[0].validation);

        std::cout << "Hidden Neurons: "
                << mlpConfig.hiddenNeurons << '\n';

        std::cout << "Learning Rate: "
                << mlpConfig.learningRate << '\n';

        std::cout << "Epochs: "
                << mlpConfig.epochs << '\n';

        std::cout << "Training Error: "
                << mlpTrainingError * 100.0
                << "%\n";

        std::cout << "Validation Error: "
                << mlpValidationError * 100.0
                << "%\n";
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}